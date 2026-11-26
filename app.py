"""Flask backend: PUBLIC complaint form (/) and OFFICER dashboard (/officer).
Run:  python app.py        (public page: http://127.0.0.1:5000   officer page: http://127.0.0.1:5000/officer)
Needs: pip install flask pandas numpy scikit-learn pymoo
"""
import hmac
import io
import json
import os
import re
import secrets
import shutil
import tempfile
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import wraps
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, session

from preprocessing import clean_problems, clean_wards, VALID_TYPES, SYNONYMS
from urgency import add_urgency, WEIGHTS
from optimizer import optimize, summarize, pick_three_plans
from explain import explain
import explain as rag
from werkzeug.utils import secure_filename
import db

os.chdir(os.path.dirname(os.path.abspath(__file__)))     # always work from the project folder, wherever it is started from

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")      # set a long random value when deploying
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                  MAX_CONTENT_LENGTH=(rag.KB_MAX_MB + 1) * 1024 * 1024)      # biggest upload accepted
STATE = {}          # holds the current city's cleaned data (fine for a hackathon demo)
CACHE = {}          # remembers answers so repeated clicks are instant

PROBLEM_COLS = ["problem_id", "ward_id", "type", "repair_cost", "days_open",
                "people_affected", "danger_level"]
WARD_COLS = ["ward_id", "name", "population", "poverty_level"]


# ---------------------------------------------------------------- errors: always answer API calls with JSON
@app.errorhandler(413)
def too_big(e):
    return jsonify(error=f"The file is too big. The limit is {rag.KB_MAX_MB} MB."), 413


@app.errorhandler(Exception)
def on_error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        if request.path.startswith("/api/"):
            return jsonify(error=e.description or e.name), e.code
        return e
    app.logger.exception("Unhandled error on %s", request.path)    # the full traceback appears in the Flask window
    if request.path.startswith("/api/"):
        return jsonify(error=f"Server error ({type(e).__name__}). The details are in the Flask window."), 500
    raise e                                                        # normal pages: show the debugger page while developing


# ---------------------------------------------------------------- officer login (public pages need none)
def officer_required(f):
    """If OFFICER_PASSWORD is set, only logged-in officers get through. If it is not set (local testing), everything is open."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if os.environ.get("OFFICER_PASSWORD") and not session.get("officer"):
            if request.path.startswith("/api/"):
                return jsonify(error="officer login required"), 401
            return redirect("/officer/login")
        return f(*args, **kwargs)
    return wrapper


HITS = defaultdict(deque)


def too_many(key, limit, window_seconds):
    """Simple in-memory rate limit: more than `limit` hits in the window -> True."""
    now, q = time.time(), HITS[key]
    while q and now - q[0] > window_seconds:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False


# ---------------------------------------------------------------- public complaint inbox (waits for an officer)
PEOPLE_LEVELS = {"small": 0.25, "medium": 0.50, "large": 0.75}     # -> percentile of people_affected in the data
DANGER_LEVELS = {"minor": 2, "risky": 4, "urgent": 5}             # -> danger_level 1..5
MAX_PENDING = 500


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- loading data
def load_city(problems_raw, wards_raw):
    """Clean both tables and keep a report so the officer can see what changed."""
    problems = clean_problems(problems_raw)
    wards = clean_wards(wards_raw)
    problems = problems[problems.ward_id.isin(wards.ward_id)].reset_index(drop=True)
    STATE["problems"], STATE["wards"] = problems, wards
    STATE["raw_problems"] = problems_raw.copy()      # kept so new complaints can be added and re-cleaned
    STATE["report"] = {
        "problem_rows_in": int(len(problems_raw)),
        "problem_rows_out": int(len(problems)),
        "problem_rows_dropped": int(len(problems_raw) - len(problems)),
        "missing_cells_filled": int(problems_raw[PROBLEM_COLS].isna().sum().sum()),
        "wards": int(len(wards)),
    }
    CACHE.clear()


def need_columns(df, cols, label):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} file is missing columns: {missing}")


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return jsonify(status="ok", data_loaded="problems" in STATE)


@app.get("/api/data")
@officer_required
def data():
    """Ward-by-ward summary: what is waiting to be fixed."""
    p, w = STATE["problems"], STATE["wards"]
    g = p.groupby("ward_id").agg(problems=("problem_id", "count"), total_cost=("repair_cost", "sum"),
                                 avg_danger=("danger_level", "mean"),
                                 people_affected=("people_affected", "sum")).round(2).reset_index()
    wards = w.merge(g, on="ward_id", how="left").fillna(0)
    return jsonify(report=STATE["report"], default_weights=WEIGHTS,
                   total_cost_to_fix_all=int(p.repair_cost.sum()),
                   wards=wards.to_dict(orient="records"))


class PlanError(Exception):
    pass


def compute_plans(body):
    """Shared by /api/optimize and /api/explain. Returns (result, scored_table)."""
    try:
        budget = float(body.get("budget", 5000))
        weights = {k: float((body.get("weights") or {}).get(k, WEIGHTS[k])) for k in WEIGHTS}
        generations = int(min(max(body.get("generations", 200), 50), 300))
    except (TypeError, ValueError):
        raise PlanError("budget and weights must be numbers")
    if budget <= 0:
        raise PlanError("budget must be more than 0")
    if any(v < 0 for v in weights.values()) or sum(weights.values()) == 0:
        raise PlanError("weights must be 0 or more, and not all zero")
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}          # sliders need not add to 100

    key = (budget, tuple(sorted(weights.items())), generations)
    if key in CACHE:
        return CACHE[key]

    scored = add_urgency(STATE["problems"], STATE["wards"], weights)
    if budget < scored.repair_cost.min():
        raise PlanError(f"budget is below the cheapest repair ({int(scored.repair_cost.min())})")

    problem, res = optimize(scored, budget, generations=generations)
    if res.X is None:
        raise PlanError("no plan fits this budget, try a larger one")
    X, F = np.atleast_2d(res.X), np.atleast_2d(res.F)
    res.X, res.F = X, F

    plans = {}
    for name, i in pick_three_plans(res).items():
        fixed = X[i].astype(bool)
        chosen = scored[fixed]
        by_ward = (chosen.groupby("ward_id").agg(fixed=("problem_id", "count"), spent=("repair_cost", "sum"),
                                                 urgency_fixed=("urgency", "sum")).reset_index())
        total_urg = scored.groupby("ward_id")["urgency"].sum().rename("urgency_total").reset_index()
        by_ward = total_urg.merge(by_ward, on="ward_id", how="left").fillna(0)
        by_ward["coverage"] = (by_ward.urgency_fixed / by_ward.urgency_total).round(2)
        plans[name] = {
            "summary": summarize(problem, X[i]),
            "problem_ids": chosen.problem_id.tolist(),
            "by_ward": by_ward[["ward_id", "fixed", "spent", "coverage"]].to_dict(orient="records"),
        }
    out = {"budget": budget, "weights_used": {k: round(v, 3) for k, v in weights.items()},
           "plans_found": int(len(X)), "plans": plans}
    CACHE[key] = (out, scored)
    return out, scored


@app.post("/api/optimize")
@officer_required
def run_optimizer():
    """Body: {"budget": 5000, "weights": {"danger":0.4,"people":0.3,"waiting":0.2,"poverty":0.1}}"""
    try:
        out, _ = compute_plans(request.get_json(silent=True) or {})
    except PlanError as e:
        return jsonify(error=str(e)), 400
    return jsonify(out)


@app.post("/api/explain")
@officer_required
def explain_route():
    """Body: same as optimize, plus {"question": "Why did Ward 7 get less?", "plan": "Fairest"}"""
    body = request.get_json(silent=True) or {}
    question = str(body.get("question", "")).strip()[:300]
    if not question:
        return jsonify(error="ask a question first"), 400
    try:
        out, scored = compute_plans(body)
    except PlanError as e:
        return jsonify(error=str(e)), 400
    plan_name = body.get("plan") if body.get("plan") in out["plans"] else "Balanced"
    result = explain(question, scored, STATE["wards"], plan_name, out["plans"][plan_name],
                     out["weights_used"], out["budget"])
    return jsonify(result)


def normalize_type(t):
    t = re.sub(r"[\s\-]+", "_", str(t).strip().lower())
    t = SYNONYMS.get(t, t)
    return t if t in VALID_TYPES else None


def optional_number(body, name):
    v = body.get(name)
    if v is None or str(v).strip() == "":
        return None
    return float(str(v).replace(",", ""))


class ComplaintError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def ingest_complaint(ward_id, ptype, cost=None, people=None, danger=None, days=None, budget=5000.0,
                     log_source=None, note=""):
    """Add ONE complaint to the repair data and re-run the plan. Used by n8n and by officer approval."""
    try:
        before, _ = compute_plans({"budget": budget})      # also checks the budget is usable, before we change anything
    except PlanError as e:
        raise ComplaintError(str(e))
    cur = STATE["problems"]
    same_type = cur[cur.type == ptype]
    same_ward = cur[cur.ward_id == ward_id]
    estimated = []
    if cost is None:
        cost = float(same_type.repair_cost.median()); estimated.append("repair_cost")
    if people is None:
        people = float((same_ward if len(same_ward) else cur).people_affected.median()); estimated.append("people_affected")
    if danger is None:
        danger = float(same_type.danger_level.median()); estimated.append("danger_level")
    if days is None:
        days = 0.0                                              # brand new complaint
    new_id = int(cur.problem_id.max()) + 1
    row = {"problem_id": new_id, "ward_id": ward_id, "type": ptype, "repair_cost": round(cost),
           "days_open": round(days), "people_affected": round(people), "danger_level": round(danger)}
    db.save_added_problem(row)
    tracking_code = None
    if log_source:                                              # trusted source (n8n): keep an audit record with a tracking code
        tracking_code = db.add_trusted(ward_id, ptype, new_id, {**row, "estimated_fields": estimated}, note, log_source)
    load_city(pd.concat([STATE["raw_problems"], pd.DataFrame([row])], ignore_index=True), STATE["wards"])

    after, scored = compute_plans({"budget": budget})
    plan = after["plans"]["Balanced"]
    after_ids = set(plan["problem_ids"])
    ranked = scored.sort_values("urgency", ascending=False).reset_index(drop=True)
    pos = int(ranked.index[ranked.problem_id == new_id][0])
    w = STATE["wards"].set_index("ward_id").loc[ward_id]
    cov = next(r["coverage"] for r in plan["by_ward"] if r["ward_id"] == ward_id)
    return dict(
        tracking_code=tracking_code,
        added={"problem_id": new_id, "type": ptype, "urgency": float(ranked.loc[pos, "urgency"]),
               "urgency_rank": pos + 1, "total_problems": int(len(scored)), "estimated_fields": estimated},
        ward={"ward_id": ward_id, "name": str(w["name"]), "coverage_after": cov},
        plan={"name": "Balanced", "budget": budget, "budget_lakh": round(budget / 100, 1),
              "includes_new_problem": new_id in after_ids,
              "before": before["plans"]["Balanced"]["summary"], "after": plan["summary"]})


@app.post("/api/complaints")
def add_complaint():
    """TRUSTED intake for n8n (call centre, WhatsApp bot...). Goes straight into the data. Body example:
    {"ward_id": 7, "type": "drain blockage", "people_affected": 3200, "danger_level": 5, "budget": 5000}"""
    key = os.environ.get("API_KEY")
    if key:
        if request.headers.get("X-API-Key") != key:
            return jsonify(error="wrong or missing API key"), 401
    elif os.environ.get("OFFICER_PASSWORD"):
        return jsonify(error="API_KEY is not set on the server, so this route is switched off"), 503
    body = request.get_json(silent=True) or {}
    try:
        ward_id = int(body["ward_id"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="ward_id is required and must be a number"), 400
    if ward_id not in set(STATE["wards"].ward_id):
        return jsonify(error=f"unknown ward_id {ward_id}"), 400
    ptype = normalize_type(body.get("type", ""))
    if ptype is None:
        return jsonify(error=f"type must be one of {VALID_TYPES}"), 400
    try:
        cost = optional_number(body, "repair_cost")
        people = optional_number(body, "people_affected")
        danger = optional_number(body, "danger_level")
        days = optional_number(body, "days_open")
        budget = float(body.get("budget", 5000))
    except ValueError:
        return jsonify(error="repair_cost, people_affected, danger_level, days_open and budget must be numbers"), 400
    if danger is not None and not 1 <= danger <= 5:
        return jsonify(error="danger_level must be between 1 and 5"), 400
    if any(v is not None and v < 0 for v in (cost, people, days)) or (cost is not None and cost == 0):
        return jsonify(error="numbers cannot be negative, and repair_cost cannot be 0"), 400
    try:
        note = " ".join(str(body.get("text", "")).split())[:300]
        return jsonify(ingest_complaint(ward_id, ptype, cost, people, danger, days, budget,
                                        log_source="n8n", note=note))
    except ComplaintError as e:
        return jsonify(error=str(e)), e.status


# ---------------------------------------------------------------- PUBLIC routes (no login)
@app.get("/api/public/wards")
def public_wards():
    w = STATE["wards"]
    return jsonify([{"ward_id": int(r.ward_id), "name": str(r["name"])} for _, r in w.iterrows()])


@app.post("/api/public/complaints")
def public_submit():
    """A citizen reports a problem. It goes to a waiting list; it does NOT change the plan until an officer approves."""
    body = request.get_json(silent=True) or {}
    if str(body.get("website", "")).strip():                    # hidden trap field: only bots fill it
        return jsonify(code="R-000000", message="Thank you. Your report was received.")
    try:
        ward_id = int(body.get("ward_id"))
    except (TypeError, ValueError):
        return jsonify(error="Please choose your ward."), 400
    if ward_id not in set(STATE["wards"].ward_id):
        return jsonify(error="Please choose your ward."), 400
    ptype = normalize_type(body.get("type", ""))
    if ptype is None:
        return jsonify(error="Please choose what the problem is."), 400
    people, danger = body.get("people_level"), body.get("danger_level")
    if people not in PEOPLE_LEVELS or danger not in DANGER_LEVELS:
        return jsonify(error="Please answer how many people it affects and how dangerous it is."), 400
    if too_many("submit:" + str(request.remote_addr), 5, 600):
        return jsonify(error="Too many reports from this device. Please try again in a few minutes."), 429
    if db.pending_count() >= MAX_PENDING:
        return jsonify(error="The system is very busy. Please try again later."), 503
    text = " ".join(str(body.get("text", "")).split())[:300]
    code = db.add_complaint(ward_id, ptype, people, danger, text)
    return jsonify(code=code, message="Thank you. Your report was received. Keep this code to check progress.")


@app.get("/api/public/status/<code>")
def public_status(code):
    if too_many("status:" + str(request.remote_addr), 30, 600):
        return jsonify(error="Too many checks. Please try again in a few minutes."), 429
    item = db.get_complaint(code.strip().upper())
    if item is None:
        return jsonify(error="No report found with this code."), 404
    text = {"pending": "Received. Waiting for an officer to review it.",
            "approved": "Accepted. It has been added to the city's repair priority list.",
            "rejected": "Closed. It was a duplicate or could not be verified."}[item["status"]]
    return jsonify(code=item["code"], status=item["status"], message=text, type=item["type"],
                   ward=str(STATE["wards"].set_index("ward_id").loc[item["ward_id"], "name"]), created=item["created"])


# ---------------------------------------------------------------- OFFICER inbox
@app.get("/api/officer/inbox")
@officer_required
def officer_inbox():
    names = STATE["wards"].set_index("ward_id")["name"]
    pending = db.pending_list()
    out = []
    for i in pending:
        same = sum(1 for j in pending if j is not i and j["ward_id"] == i["ward_id"] and j["type"] == i["type"])
        out.append({**i, "ward": str(names[i["ward_id"]]), "similar_waiting": same})
    counts = db.counts()
    return jsonify(pending=out, counts=counts)


def find_item(code):
    return db.get_complaint(code)


@app.post("/api/officer/inbox/<code>/approve")
@officer_required
def inbox_approve(code):
    item = find_item(code)
    if item is None:
        return jsonify(error="not found"), 404
    if item["status"] != "pending":
        return jsonify(error=f"already {item['status']}"), 409
    body = request.get_json(silent=True) or {}
    try:
        budget = float(body.get("budget", 5000))
    except (TypeError, ValueError):
        return jsonify(error="budget must be a number"), 400
    people = float(STATE["problems"].people_affected.quantile(PEOPLE_LEVELS[item["people_level"]]))
    try:
        result = ingest_complaint(item["ward_id"], item["type"], people=people,
                                  danger=float(DANGER_LEVELS[item["danger_level"]]), budget=budget)
    except ComplaintError as e:
        return jsonify(error=str(e)), e.status
    db.decide(code, "approved", problem_id=result["added"]["problem_id"])
    return jsonify(result)


@app.post("/api/officer/inbox/<code>/reject")
@officer_required
def inbox_reject(code):
    item = find_item(code)
    if item is None:
        return jsonify(error="not found"), 404
    if item["status"] != "pending":
        return jsonify(error=f"already {item['status']}"), 409
    db.decide(code, "rejected")
    return jsonify(ok=True)


# ---------------------------------------------------------------- OFFICER: documents the explainer can read
def knowledge_listing():
    kb = rag.kb_load()
    files = [{"name": n, "size_kb": max(1, i["size"] // 1024), "chunks": i["chunks"], "pages": i["pages"],
              "readable": i["readable"], "note": kb["notes"].get(n, "")} for n, i in kb["files"].items()]
    return {"files": files, "index": rag.index_status(), "chunk_size": chunking_settings()[0], "overlap": chunking_settings()[1]}


def chunking_settings():
    from chunking import CHUNK_OVERLAP, CHUNK_SIZE
    return CHUNK_SIZE, CHUNK_OVERLAP


@app.get("/api/officer/knowledge")
@officer_required
def knowledge_list():
    return jsonify(knowledge_listing())


@app.post("/api/officer/knowledge")
@officer_required
def knowledge_upload():
    """Add a PDF, .md or .txt file to the knowledge folder. It is checked before it is kept."""
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="choose a file first"), 400
    stem, ext = os.path.splitext(f.filename or "")
    safe_stem = secure_filename(stem) or "document-" + secrets.token_hex(2)   # Urdu or other non-English names become document-xxxx
    name = safe_stem + re.sub(r"[^a-z0-9.]", "", ext.lower())      # folders and odd characters are removed
    if not name.lower().endswith(rag.KB_EXTENSIONS):
        return jsonify(error="only PDF, .md and .txt files are accepted"), 400
    data = f.read()
    if name.lower().endswith(".pdf") and not data.startswith(b"%PDF-"):
        return jsonify(error="this is not a real PDF file"), 400
    os.makedirs(rag.KNOWLEDGE_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:                   # check the file in a scratch folder first
        scratch = os.path.join(tmpdir, name)                        # same name and extension, so it is read as a PDF
        with open(scratch, "wb") as out:
            out.write(data)
        doc, note = rag.read_knowledge_file(scratch)
        if doc is None:
            return jsonify(error=f"{name} was not added: {note}"), 400
        shutil.move(scratch, os.path.join(rag.KNOWLEDGE_DIR, name))   # only a readable file reaches the knowledge folder
    rag.start_indexing()
    return jsonify(knowledge_listing())


@app.delete("/api/officer/knowledge/<name>")
@officer_required
def knowledge_delete(name):
    name = secure_filename(name)
    path = os.path.join(rag.KNOWLEDGE_DIR, name)
    if not name or not os.path.isfile(path) or not name.lower().endswith(rag.KB_EXTENSIONS):
        return jsonify(error="not found"), 404
    os.remove(path)
    return jsonify(knowledge_listing())


@app.post("/api/upload")
@officer_required
def upload():
    """Upload another city's CSVs: form fields 'problems' (required) and 'wards' (optional)."""
    try:
        pf = request.files.get("problems")
        if pf is None:
            return jsonify(error="send a 'problems' CSV file"), 400
        problems_raw = pd.read_csv(io.BytesIO(pf.read()))
        need_columns(problems_raw, PROBLEM_COLS, "problems")
        wf = request.files.get("wards")
        wards_raw = pd.read_csv(io.BytesIO(wf.read())) if wf else STATE["wards"]
        need_columns(wards_raw, WARD_COLS, "wards")
        load_city(problems_raw, wards_raw)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:                                   # bad CSV, wrong encoding, etc.
        return jsonify(error=f"could not read the file: {e}"), 400
    return jsonify(message="data loaded", report=STATE["report"])


@app.get("/")
def public_page():
    return render_template("public.html")


@app.get("/officer")
@officer_required
def officer_page():
    return render_template("index.html")


@app.route("/officer/login", methods=["GET", "POST"])
def officer_login():
    pw = os.environ.get("OFFICER_PASSWORD")
    if not pw:
        return render_template("login.html", error="Officer password is not configured. Set OFFICER_PASSWORD and restart the app.")
    error = ""
    if request.method == "POST":
        if too_many("login:" + str(request.remote_addr), 10, 600):
            error = "Too many attempts. Wait a few minutes."
        elif hmac.compare_digest(request.form.get("password", "").encode(), pw.encode()):
            session["officer"] = True
            return redirect("/officer")
        else:
            error = "Wrong password."
    return render_template("login.html", error=error)


@app.get("/officer/logout")
def officer_logout():
    session.clear()
    return redirect("/officer/login")


@app.get("/api")
def api_index():
    return jsonify(message="Ward Fund Allocator API",
                   routes=["GET /api/health", "GET /api/data", "POST /api/optimize", "POST /api/explain", "POST /api/complaints", "POST /api/upload"])


# load the sample city when the app starts
db.init_db()
_raw = pd.read_csv("problems.csv")
_added = db.load_added_problems()
if _added:
    _raw = pd.concat([_raw, pd.DataFrame(_added)[list(_raw.columns)]], ignore_index=True)
load_city(_raw, pd.read_csv("wards.csv"))

if __name__ == "__main__":
    # HOST=0.0.0.0 lets n8n running in Docker reach this app (see the guide); default is this computer only
    print("Public form  : http://127.0.0.1:5000")
    print("Officer page : http://127.0.0.1:5000/officer")
    print("Database     :", os.path.abspath(db.db_path()))
    print("Vector store :", os.path.abspath(os.environ.get("CHROMA_DIR", "chroma_db")))
    print("Documents    :", os.path.abspath(rag.KNOWLEDGE_DIR))
    print("AI model     :", rag.OLLAMA_MODEL, "| embeddings:", rag.EMBED_MODEL)
    app.run(host=os.environ.get("HOST", "127.0.0.1"), debug=True)
