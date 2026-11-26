"""SQLite database for the Ward Fund Allocator. Nothing to install: SQLite comes with Python.

Tables (meaning-vectors are NOT here: they live in the Chroma database, see vectorstore.py)
  complaints      citizen reports waiting for an officer, and the officer's decision
  added_problems  approved complaints that became real repair problems (kept across restarts)
  rag_runs        one row per fact set the explainer used
  rag_fts_v2      the facts themselves, searchable with full-text search (FTS5 + BM25 ranking, with stemming)
  qa_log          every question asked and the answer given

The file is set by the DB_FILE environment variable (default: allocator.db).
"""
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS complaints (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    code         TEXT UNIQUE NOT NULL,
    ward_id      INTEGER NOT NULL,
    type         TEXT NOT NULL,
    people_level TEXT NOT NULL,
    danger_level TEXT NOT NULL,
    text         TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL DEFAULT 'public',
    status       TEXT NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'approved', 'rejected')),
    problem_id   INTEGER,
    created      TEXT NOT NULL,
    decided      TEXT,
    details      TEXT
);
CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status);

CREATE TABLE IF NOT EXISTS added_problems (
    problem_id      INTEGER PRIMARY KEY,
    ward_id         INTEGER NOT NULL,
    type            TEXT NOT NULL,
    repair_cost     REAL NOT NULL,
    days_open       REAL NOT NULL,
    people_affected REAL NOT NULL,
    danger_level    REAL NOT NULL,
    created         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_runs (
    run_id  TEXT PRIMARY KEY,
    plan    TEXT NOT NULL,
    budget  REAL NOT NULL,
    weights TEXT NOT NULL,
    created TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts_v2 USING fts5(
    doc_id UNINDEXED, run_id UNINDEXED, name, text, meta UNINDEXED,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS qa_log (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    plan     TEXT NOT NULL,
    sources  TEXT NOT NULL,
    mode     TEXT NOT NULL,
    answer   TEXT NOT NULL,
    created  TEXT NOT NULL
);
"""


def db_path():
    return os.environ.get("DB_FILE", "allocator.db")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect():
    folder = os.path.dirname(db_path())
    if folder:
        os.makedirs(folder, exist_ok=True)               # e.g. a data folder outside OneDrive
    conn = sqlite3.connect(db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")       # lets the web app read while a write happens
    return conn


@contextmanager
def db_session():
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create the tables. If an old inbox.json exists and the database has no complaints yet, import it."""
    with db_session() as c:
        c.executescript(SCHEMA)
        c.execute("DROP TABLE IF EXISTS rag_fts")            # old keyword index without stemming; it is rebuilt automatically
        cols = {r["name"] for r in c.execute("PRAGMA table_info(complaints)")}
        if "details" not in cols:                              # database made by an older version of this project
            c.execute("ALTER TABLE complaints ADD COLUMN details TEXT")
    if os.path.exists("inbox.json"):
        with db_session() as c:
            if c.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] == 0:
                try:
                    with open("inbox.json", encoding="utf-8") as f:
                        old = json.load(f)
                except ValueError:
                    old = []
                for i in old:
                    c.execute("INSERT OR IGNORE INTO complaints (code, ward_id, type, people_level, danger_level, "
                              "text, source, status, problem_id, created, decided) "
                              "VALUES (?,?,?,?,?,?,'public',?,?,?,?)",
                              (i["code"], i["ward_id"], i["type"], i["people_level"], i["danger_level"],
                               i.get("text", ""), i.get("status", "pending"), i.get("problem_id"),
                               i.get("created", now()), i.get("decided")))


# ---------------------------------------------------------------- complaints
def add_complaint(ward_id, ptype, people_level, danger_level, text):
    with db_session() as c:
        for _ in range(5):                                   # retry in the very rare case a code repeats
            code = "R-" + secrets.token_hex(3).upper()
            try:
                c.execute("INSERT INTO complaints (code, ward_id, type, people_level, danger_level, text, "
                          "status, created) VALUES (?,?,?,?,?,?,'pending',?)",
                          (code, ward_id, ptype, people_level, danger_level, text, now()))
                return code
            except sqlite3.IntegrityError:
                continue
    raise RuntimeError("could not create a unique tracking code")


def add_trusted(ward_id, ptype, problem_id, details, text="", source="n8n"):
    """Record a complaint from a TRUSTED source (n8n). It is already accepted, so it has a tracking code and an audit row."""
    with db_session() as c:
        for _ in range(5):
            code = "T-" + secrets.token_hex(3).upper()
            try:
                c.execute("INSERT INTO complaints (code, ward_id, type, people_level, danger_level, text, source, "
                          "status, problem_id, created, decided, details) "
                          "VALUES (?,?,?,'n/a','n/a',?,?,'approved',?,?,?,?)",
                          (code, ward_id, ptype, text, source, problem_id, now(), now(), json.dumps(details)))
                return code
            except sqlite3.IntegrityError:
                continue
    raise RuntimeError("could not create a unique tracking code")


def get_complaint(code):
    with db_session() as c:
        row = c.execute("SELECT * FROM complaints WHERE code = ?", (code,)).fetchone()
    return dict(row) if row else None


def pending_list():
    with db_session() as c:
        rows = c.execute("SELECT * FROM complaints WHERE status = 'pending' ORDER BY created, id").fetchall()
    return [dict(r) for r in rows]


def pending_count():
    with db_session() as c:
        return c.execute("SELECT COUNT(*) FROM complaints WHERE status = 'pending'").fetchone()[0]


def counts():
    out = {"pending": 0, "approved": 0, "rejected": 0}
    with db_session() as c:
        for status, n in c.execute("SELECT status, COUNT(*) FROM complaints GROUP BY status"):
            out[status] = n
    return out


def decide(code, status, problem_id=None):
    with db_session() as c:
        c.execute("UPDATE complaints SET status = ?, problem_id = ?, decided = ? WHERE code = ?",
                  (status, problem_id, now(), code))


# ---------------------------------------------------------------- approved problems
def save_added_problem(row):
    with db_session() as c:
        c.execute("INSERT OR REPLACE INTO added_problems (problem_id, ward_id, type, repair_cost, days_open, "
                  "people_affected, danger_level, created) VALUES (?,?,?,?,?,?,?,?)",
                  (row["problem_id"], row["ward_id"], row["type"], row["repair_cost"], row["days_open"],
                   row["people_affected"], row["danger_level"], now()))


def load_added_problems():
    with db_session() as c:
        rows = c.execute("SELECT problem_id, ward_id, type, repair_cost, days_open, people_affected, "
                         "danger_level FROM added_problems ORDER BY problem_id").fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------- RAG knowledge base
def store_rag_run(run_id, plan, budget, weights, docs):
    """Save a fact set once. If this exact text was saved before, nothing is written again."""
    with db_session() as c:
        if c.execute("SELECT 1 FROM rag_fts_v2 WHERE run_id = ? LIMIT 1", (run_id,)).fetchone():
            return
        c.execute("INSERT OR IGNORE INTO rag_runs (run_id, plan, budget, weights, created) VALUES (?,?,?,?,?)",
                  (run_id, plan, float(budget), json.dumps(weights), now()))
        for d in docs:
            meta = {k: v for k, v in d.items() if k not in ("id", "text", "name")}
            c.execute("INSERT INTO rag_fts_v2 (doc_id, run_id, name, text, meta) VALUES (?,?,?,?,?)",
                      (d["id"], run_id, d.get("name", ""), d["text"], json.dumps(meta)))


def search_rag(run_ids, terms, k=4):
    """Full-text search inside one or more fact sets (the plan's facts + the knowledge documents). Best matches first (BM25)."""
    if isinstance(run_ids, str):
        run_ids = [run_ids]
    run_ids = [r for r in run_ids if r]
    if not terms or not run_ids:
        return []
    match = " OR ".join(f'"{t}"' for t in terms)          # terms are plain letters and digits only
    marks = ",".join("?" * len(run_ids))
    with db_session() as c:
        rows = c.execute(f"SELECT doc_id, text, meta FROM rag_fts_v2 WHERE rag_fts_v2 MATCH ? AND run_id IN ({marks}) "
                         "ORDER BY bm25(rag_fts_v2) LIMIT ?", (match, *run_ids, k)).fetchall()
    return [{"id": r["doc_id"], "text": r["text"], **json.loads(r["meta"] or "{}")} for r in rows]


def log_qa(question, plan, sources, mode, answer):
    with db_session() as c:
        c.execute("INSERT INTO qa_log (question, plan, sources, mode, answer, created) VALUES (?,?,?,?,?,?)",
                  (question, plan, json.dumps(sources), mode, answer, now()))


def stats():
    queries = {"complaints": "SELECT COUNT(*) FROM complaints",
               "added_problems": "SELECT COUNT(*) FROM added_problems",
               "rag_runs": "SELECT COUNT(*) FROM rag_runs",
               "qa_log": "SELECT COUNT(*) FROM qa_log"}
    with db_session() as c:
        return {k: c.execute(q).fetchone()[0] for k, q in queries.items()}
