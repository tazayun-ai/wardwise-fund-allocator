"""One command to check the WHOLE project.   Run:  python check_all.py
Run it from the project folder (the one that has app.py). It changes no files."""
import os
import sys
import tempfile
import urllib.request

os.environ["DB_FILE"] = os.path.join(tempfile.mkdtemp(), "test.db")   # tests never touch your real database
os.environ["CHROMA_DIR"] = os.path.join(tempfile.mkdtemp(), "chroma")    # ...or your real vector database
os.environ.pop("OFFICER_PASSWORD", None)                                  # tests run without the login


# ---------- a tiny PDF writer, only used by the PDF check below (no extra package needed) ----------
def make_test_pdf(pages):
    """pages: list of lists of text lines -> bytes of a simple PDF with real text."""
    esc = lambda t: t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, lines in enumerate(pages):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>".encode())
        ops = ["BT", "/F1 10 Tf", "50 750 Td", "12 TL"] + [f"({esc(l)}) Tj T*" for l in lines] + ["ET"]
        stream = "\n".join(ops).encode("latin-1")
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offsets:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _setup_test_knowledge():
    import shutil, textwrap
    folder = os.path.join(tempfile.mkdtemp(), "knowledge")           # tests never touch your real knowledge folder
    os.makedirs(folder)
    if os.path.exists(os.path.join("knowledge", "methodology.md")):
        shutil.copy(os.path.join("knowledge", "methodology.md"), folder)
    rule = "Special rule: any drain blockage near a hospital must be inspected within 24 hours by the zonal engineer."
    paras = [f"Section {i}. Routine procedure {i} covers record keeping and the monthly review of open works." for i in range(1, 50)]
    paras[30] = rule
    lines = []
    for p in paras:
        lines += textwrap.wrap(p, 88) + ["x"]
    pages = [lines[i:i + 40] for i in range(0, len(lines), 40)]
    with open(os.path.join(folder, "test-rules.pdf"), "wb") as f:
        f.write(make_test_pdf(pages))
    os.environ["KNOWLEDGE_DIR"] = folder
    return folder

KNOWLEDGE_TEST_DIR = _setup_test_knowledge()

results = []

def check(name, fn):
    try:
        detail = fn()
        results.append((True, name, detail or ""))
    except Exception as e:                                   # any failure is shown, never hidden
        results.append((False, name, f"{type(e).__name__}: {e}"))

def ping(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status

# ---------- 1. files and packages ----------
FILES = ["wards.csv", "problems.csv", "preprocessing.py", "urgency.py", "optimizer.py",
         "explain.py", "db.py", "chunking.py", "vectorstore.py", "index_knowledge.py", "app.py", os.path.join("templates", "index.html"),
         os.path.join("knowledge", "methodology.md")]
def files():
    missing = [f for f in FILES if not os.path.exists(f)]
    if missing:
        raise RuntimeError(f"missing: {missing}  (run from the project folder; index.html must be inside 'templates')")
    return f"{len(FILES)} files found"
check("1. Project files", files)

def packages():
    from importlib.metadata import version
    names = ["flask", "pandas", "numpy", "scikit-learn", "pymoo", "pypdf"]
    return ", ".join(f"{n} {version(n)}" for n in names)
check("2. Python packages", packages)

if not all(ok for ok, _, _ in results):
    for ok, n, d in results:
        print(("PASS" if ok else "FAIL"), n, "-", d)
    sys.exit("\nFix the FAIL lines above first (pip install -r requirements.txt), then run again.")

import pandas as pd

# ---------- 2. each building block ----------
def cleaning():
    from preprocessing import clean_problems, make_messy
    orig = pd.read_csv("problems.csv")
    clean = clean_problems(make_messy(orig))
    assert clean.isna().sum().sum() == 0 and clean.danger_level.between(1, 5).all()
    return f"messy {len(orig) + 10} rows -> clean {len(clean)} rows, 0 missing"
check("3. Cleaning pipeline", cleaning)

def urgency():
    from urgency import add_urgency
    s = add_urgency(pd.read_csv("problems.csv"), pd.read_csv("wards.csv"))
    assert s.urgency.between(0, 100).all()
    return f"scores {s.urgency.min():.0f} to {s.urgency.max():.0f}"
check("4. Urgency score", urgency)

def optimizer():
    from urgency import add_urgency
    from optimizer import optimize, summarize, pick_three_plans
    s = add_urgency(pd.read_csv("problems.csv"), pd.read_csv("wards.csv"))
    p, res = optimize(s, 5000, generations=100)
    picks = pick_three_plans(res)
    costs = [summarize(p, res.X[i])["cost"] for i in picks.values()]
    assert max(costs) <= 5000, "a plan went over budget"
    return f"{len(res.X)} plans found, all within budget"
check("5. NSGA-III optimizer", optimizer)

# ---------- 3. the web app (tested in-process, no server needed) ----------
def api():
    from app import app
    c = app.test_client()
    assert c.get("/officer").status_code == 200, "officer page not found (is index.html inside 'templates'?)"
    assert c.get("/").status_code == 200, "public page not found (is public.html inside 'templates'?)"
    assert c.get("/api/health").get_json()["status"] == "ok"
    d = c.get("/api/data").get_json()
    o = c.post("/api/optimize", json={"budget": 5000}).get_json()
    assert set(o["plans"]) == {"Most people", "Fairest", "Balanced"}
    assert c.post("/api/optimize", json={"budget": -1}).status_code == 400
    return f"dashboard OK, {len(d['wards'])} wards, 3 plans returned"
check("6. Flask app and dashboard page", api)

def explainer():
    from app import app
    r = app.test_client().post("/api/explain", json={"budget": 5000, "question": "Why did Ward 7 get less?", "plan": "Fairest"}).get_json()
    assert "ward-7" in r["sources"]
    import db
    assert db.stats()["qa_log"] >= 1 and db.stats()["rag_runs"] >= 1, "explainer did not write to the database"
    return f"answer mode = {r['mode']} ('facts' is fine; 'ai' means Ollama answered)"
check("7. RAG explainer", explainer)

def complaints():
    from app import app
    h = {"X-API-Key": os.environ["API_KEY"]} if os.environ.get("API_KEY") else {}
    r = app.test_client().post("/api/complaints", headers=h, json={"ward_id": 7, "type": "drain blockage", "danger_level": 5})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["tracking_code"].startswith("T-"), "n8n complaint was not logged in the database"
    a = r.get_json()["added"]
    return f"new complaint scored {a['urgency']} (rank {a['urgency_rank']} of {a['total_problems']})"
check("8. New-complaint route (for n8n)", complaints)


def public_flow():
    from app import app, STATE
    c = app.test_client()
    sub = {"ward_id": 7, "type": "drain_blockage", "danger_level": "urgent", "people_level": "large", "text": "test"}
    code = c.post("/api/public/complaints", json=sub).get_json()["code"]
    assert c.get(f"/api/public/status/{code}").get_json()["status"] == "pending"
    n = len(STATE["problems"])
    assert c.get("/api/officer/inbox").get_json()["counts"]["pending"] >= 1
    assert len(STATE["problems"]) == n, "public complaint must NOT change the plan before approval"
    assert c.post("/api/public/complaints", json={**sub, "ward_id": 99}).status_code == 400
    r = c.post(f"/api/officer/inbox/{code}/approve", json={"budget": 5000})
    assert r.status_code == 200 and len(STATE["problems"]) == n + 1
    assert c.get(f"/api/public/status/{code}").get_json()["status"] == "approved"
    os.environ["OFFICER_PASSWORD"] = "x"
    try:
        assert c.get("/api/data").status_code == 401 and c.get("/api/public/wards").status_code == 200
    finally:
        os.environ.pop("OFFICER_PASSWORD")
    return "submit -> waits -> officer approves -> plan updated; officer routes locked when a password is set"
check("9. Public form, inbox and login", public_flow)

def database():
    import db
    from app import app
    db.init_db()
    s = db.stats()
    return (f"complaints={s['complaints']}, approved problems={s['added_problems']}, "
            f"fact sets={s['rag_runs']}, questions logged={s['qa_log']}")
check("9b. SQLite database", database)

def chunking_check():
    from chunking import RecursiveSplitter, chunk_documents
    text = open(os.path.join("knowledge", "methodology.md"), encoding="utf-8").read()
    docs = chunk_documents([{"id": "kb-test", "text": text}], 2000, 200)
    assert len(docs) >= 2, "methodology.md should be longer than one chunk"
    assert max(len(d["text"]) for d in docs) <= 2000, "a chunk is bigger than 2000 characters"
    import random
    random.seed(1)
    plain = "".join(random.choice("abcdefghij") for _ in range(5000))     # no breaks at all: pure 2000 / 200 behaviour
    parts = RecursiveSplitter(2000, 200).split_text(plain)
    assert max(len(p) for p in parts) <= 2000
    assert all(parts[i][-200:] == parts[i + 1][:200] for i in range(len(parts) - 1)), "overlap is not 200"
    pieces = RecursiveSplitter(2000, 200).split_text(text)
    def shared(a, b):
        return next((k for k in range(min(len(a), len(b)), 0, -1) if a.endswith(b[:k])), 0)
    overlaps = [shared(pieces[i], pieces[i + 1]) for i in range(len(pieces) - 1)]
    assert all(100 <= o <= 200 for o in overlaps), f"overlap between chunks should be about 200, got {overlaps}"
    return f"methodology.md ({len(text)} characters) -> {len(pieces)} chunks, largest {max(len(p) for p in pieces)}, overlaps {overlaps}"
check("9c. Recursive chunking (2000 / 200)", chunking_check)

def pdf_check():
    import io
    import explain
    kb = explain.kb_load()
    info = kb["files"]["test-rules.pdf"]
    assert info["readable"] and info["chunks"] >= 2, f"test PDF was not read: {kb['notes']}"
    hit = [c for c in kb["chunks"] if "hospital" in c["text"] and c.get("source") == "test-rules.pdf"]
    assert hit and hit[0].get("pages"), "the rule was not found in a chunk with a page number"
    assert max(len(c["text"]) for c in kb["chunks"]) <= 2000
    from app import app
    cl = app.test_client()
    def up(name, data):
        return cl.post("/api/officer/knowledge", data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")
    assert up("scan.pdf", make_test_pdf([[""]])).status_code == 400, "a PDF with no text must be refused"
    assert up("fake.pdf", b"not a pdf").status_code == 400, "a fake PDF must be refused"
    assert up("tool.exe", b"MZ").status_code == 400, "only PDF, md and txt are allowed"
    ok = up("more-rules.pdf", make_test_pdf([["Bridges must be audited every year by a certified engineer."] * 3]))
    assert ok.status_code == 200, ok.get_json()
    assert cl.delete("/api/officer/knowledge/more-rules.pdf").status_code == 200
    return f"test PDF -> {info['chunks']} chunks, rule found on page {hit[0]['pages']}; scanned, fake and wrong-type files refused"
check("9d. PDF knowledge documents", pdf_check)


# ---------- 4. things that run outside Python (optional) ----------
def live(label, url):
    def f():
        ping(url)
        return "running"
    check(label, f)
live("10. Flask server running (python app.py)", "http://127.0.0.1:5000/api/health")
live("11. n8n running", "http://127.0.0.1:5678/healthz")
live("12. Ollama running (optional)", "http://127.0.0.1:11434/api/tags")

def has_model(name):
    def f():
        import json
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.loads(r.read())["models"]]
        if not any(n.startswith(name) for n in names):
            raise RuntimeError(f"not installed. Run:  ollama pull {name}")
        return "installed"
    return f
check("13. nomic-embed-text installed (optional, for meaning search)", has_model("nomic-embed-text"))

def chroma():
    import vectorstore
    if not vectorstore.available():
        raise RuntimeError("not installed. Run:  pip install chromadb")
    col = vectorstore.collection("check-test")
    vectorstore.add(col, ["a", "b"], [[1.0, 0.0], [0.0, 1.0]], ["A", "B"], [{"h": "a"}, {"h": "b"}])
    best = vectorstore.nearest(col, [0.9, 0.1], ["a", "b"], 2)[0][0]
    assert best == "a", "nearest-vector search gave the wrong answer"
    return "installed, stores vectors and finds the nearest one"
check("14. Chroma vector database (optional, for meaning search)", chroma)

# ---------- report ----------
print()
for ok, name, detail in results:
    print(("PASS  " if ok else "FAIL  ") + name + (" - " + detail if detail else ""))
core = results[:12]
print()
if all(ok for ok, _, _ in core):
    print("CORE APP: all good. Items 10 to 14 only need to say 'running' when you do the full demo.")
else:
    print("CORE APP: fix the first FAIL above, then run this file again.")
