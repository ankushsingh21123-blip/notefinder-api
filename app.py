"""NoteFinder API: small document search engine (Flask + SQLite, pure Python).

Documents are stored in SQLite. Search ranks them with TF-IDF vectors and cosine
similarity (built from scratch, no ML libraries), and a similar-documents
endpoint finds near neighbours. Synthetic data only. AI-assisted practice project.
"""
import math
import os
import re
import sqlite3
from collections import Counter
from flask import Flask, g, jsonify, request

STOP = set("a an the and or of to in on for with is are was were be it this that at by from as".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def build_index(docs):
    """docs: list of (id, title, body). Returns idf dict and per-doc normalized tf-idf vectors."""
    n = len(docs)
    df = Counter()
    toks = {}
    for did, title, body in docs:
        t = tokens(title + " " + title + " " + body)
        toks[did] = Counter(t)
        df.update(set(t))
    idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
    vecs = {}
    for did, c in toks.items():
        v = {w: (1 + math.log(f)) * idf[w] for w, f in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs[did] = {w: x / norm for w, x in v.items()}
    return idf, vecs


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def create_app(db_path=None):
    app = Flask(__name__)
    app.config["DB_PATH"] = db_path or os.environ.get("NOTEFINDER_DB", "/tmp/notefinder.db")

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"])
            g.db.row_factory = sqlite3.Row
            g.db.execute("CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL)")
        return g.db

    @app.teardown_appcontext
    def close(_e):
        c = g.pop("db", None)
        if c is not None:
            c.close()

    def err(m, code=400):
        return jsonify({"error": m}), code

    def index():
        docs = [(r["id"], r["title"], r["body"]) for r in db().execute("SELECT * FROM docs")]
        return docs, *build_index(docs)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "service": "notefinder-api"})

    @app.post("/api/docs")
    def add_doc():
        d = request.get_json(silent=True)
        if not isinstance(d, dict) or not all(isinstance(d.get(key), str) for key in ("title", "body")):
            return err("title and body must be strings")
        title, body = d["title"].strip(), d["body"].strip()
        if not title or len(title) > 120 or not body or len(body) > 5000:
            return err("title (max 120) and body (max 5000) required")
        cur = db().execute("INSERT INTO docs(title,body) VALUES (?,?)", (title, body))
        db().commit()
        return jsonify({"id": cur.lastrowid}), 201

    @app.get("/api/docs")
    def list_docs():
        return jsonify([{"id": r["id"], "title": r["title"]} for r in db().execute("SELECT id,title FROM docs ORDER BY id")])

    @app.get("/api/search")
    def search():
        q = request.args.get("q", "").strip()
        qt = tokens(q)
        if not qt:
            return err("q needed (at least one meaningful word)")
        docs, idf, vecs = index()
        if not docs:
            return jsonify([])
        qc = Counter(qt)
        qv = {w: (1 + math.log(f)) * idf[w] for w, f in qc.items() if w in idf}
        norm = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        qv = {w: x / norm for w, x in qv.items()}
        titles = {d[0]: d[1] for d in docs}
        scored = sorted(((cosine(qv, v), did) for did, v in vecs.items()), reverse=True)
        return jsonify([{"id": did, "title": titles[did], "score": round(s, 4)} for s, did in scored if s > 0][:10])

    @app.get("/api/docs/<int:did>/similar")
    def similar(did):
        docs, idf, vecs = index()
        if did not in vecs:
            return err("not found", 404)
        titles = {d[0]: d[1] for d in docs}
        scored = sorted(((cosine(vecs[did], v), o) for o, v in vecs.items() if o != did), reverse=True)
        return jsonify([{"id": o, "title": titles[o], "score": round(s, 4)} for s, o in scored if s > 0][:5])

    return app


app = create_app()

if __name__ == "__main__":
    app.run()
