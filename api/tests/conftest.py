"""
Pytest fixtures.

We build a tiny in-memory SQLite from the same schema as build_db.py and
hand it to FastAPI's TestClient via env-var override. Real corpus data
isn't needed — we synthesise a few documents and paragraphs so the
endpoints exercise the full code path without dragging the 218 MB
production DB into CI.

The full-build smoke test is separate (run_smoke.sh) and uses the real
unhrdb.sqlite3 when available.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest


# Make the api/ package importable when pytest runs from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# IMPORTANT: set env vars BEFORE importing main, because main reads them
# at import time. Use a temp dir that the test session cleans up.
_TMP = tempfile.mkdtemp(prefix="unhrdb-test-")
_DB_PATH = os.path.join(_TMP, "test.sqlite3")
_FB_PATH = os.path.join(_TMP, "feedback")
os.makedirs(_FB_PATH, exist_ok=True)
os.environ["UNHRDB_DB_PATH"] = _DB_PATH
os.environ["UNHRDB_FEEDBACK_DIR"] = _FB_PATH


SCHEMA = """
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY, type TEXT NOT NULL, treaty TEXT, committee TEXT,
    mandate TEXT, name TEXT, name_short TEXT, signature TEXT, country TEXT,
    year INTEGER, communication_year INTEGER, adoption_date TEXT, outcome TEXT, decision_type TEXT, link TEXT,
    paragraph_count INTEGER, case_labels TEXT, abstract TEXT, status TEXT,
    superseded_by TEXT, report_type TEXT, presented TEXT, articles_cited TEXT,
    last_verified TEXT, word_count INTEGER, label_count INTEGER,
    name_es TEXT, name_short_es TEXT, es_alignment TEXT
);
CREATE TABLE paragraphs (
    rowid INTEGER PRIMARY KEY, para_id TEXT NOT NULL UNIQUE,
    doc_id TEXT NOT NULL, idx INTEGER, n TEXT, section TEXT,
    text TEXT NOT NULL, title TEXT, treaty_committee TEXT,
    footnotes_text TEXT, footnotes_json TEXT
);
CREATE VIRTUAL TABLE paragraphs_fts USING fts5(
    title, treaty_committee, text, footnotes_text,
    content='paragraphs', content_rowid='rowid', tokenize='unicode61'
);
CREATE TRIGGER paragraphs_ai AFTER INSERT ON paragraphs BEGIN
    INSERT INTO paragraphs_fts(rowid, title, treaty_committee, text, footnotes_text)
        VALUES (new.rowid, new.title, new.treaty_committee, new.text, new.footnotes_text);
END;
CREATE TABLE paragraphs_es (
    rowid INTEGER PRIMARY KEY, para_id TEXT NOT NULL UNIQUE, section TEXT,
    text TEXT NOT NULL, title TEXT, treaty_committee TEXT,
    footnotes_text TEXT, footnotes_json TEXT
);
CREATE VIRTUAL TABLE paragraphs_fts_es USING fts5(
    title, treaty_committee, text, footnotes_text,
    content='paragraphs_es', content_rowid='rowid', tokenize='unicode61'
);
CREATE TRIGGER paragraphs_es_ai AFTER INSERT ON paragraphs_es BEGIN
    INSERT INTO paragraphs_fts_es(rowid, title, treaty_committee, text, footnotes_text)
        VALUES (new.rowid, new.title, new.treaty_committee, new.text, new.footnotes_text);
END;
CREATE TABLE paragraph_label (rowid INTEGER, value TEXT);
CREATE TABLE paragraph_redirect (old_id TEXT PRIMARY KEY, new_id TEXT, doc_id TEXT);
INSERT INTO paragraph_redirect VALUES
    ('crpd-c-34-d-103-2022-0002', 'crpd-c-34-d-103-2022:2', 'crpd-c-34-d-103-2022'),
    ('crpd-c-34-d-103-2022:25', NULL, 'crpd-c-34-d-103-2022');
CREATE TABLE document_alias (alias TEXT, doc_id TEXT);
INSERT INTO document_alias VALUES
    ('crpd-gc6', 'crpd-c-gc-6'),
    ('a-1-1', 'crpd-c-gc-6'), ('a-1-1', 'crpd-c-34-d-103-2022');
CREATE TABLE document_committee (doc_id TEXT, value TEXT);
CREATE TABLE document_issue (doc_id TEXT, kind TEXT, value TEXT);
CREATE TABLE document_article (doc_id TEXT, value TEXT);
"""

# Minimal corpus: one of each scope type with a couple of paragraphs.
DOCS = [
    dict(doc_id="crpd-c-gc-6", type="gc", treaty="CRPD", committee="CRPD",
         name="General Comment No. 6 (2018) on equality and non-discrimination",
         name_short="GC6: equality and non-discrimination", signature="CRPD/C/GC/6",
         year=2018, adoption_date="26 April 2018", paragraph_count=2,
         name_es="Observación general núm. 6 (2018) sobre la igualdad y la no discriminación",
         name_short_es="OG6: Igualdad y no discriminación", es_alignment="partial"),
    dict(doc_id="crpd-c-34-d-103-2022", type="jur", treaty="CRPD", committee="CRPD",
         country="Spain", outcome="violation_found",
         name="Communication No. 103/2022", name_short="103/2022",
         signature="CRPD/C/34/D/103/2022", year=2024, communication_year=2022,
         adoption_date="29 August 2024", decision_type="Views", paragraph_count=2),
    dict(doc_id="a-76-380", type="sp", mandate="SR Freedom of Religion or Belief",
         name="The Freedom of Thought", name_short="Freedom of Thought",
         signature="A/76/380", year=2021, paragraph_count=1),
]
PARAS = [
    ("crpd-c-gc-6-0001", "crpd-c-gc-6", 1, "1", None,
     "Reasonable accommodation is required to secure equality. The right to hold opinions is protected. For these reasons, safeguards matter."),
    ("crpd-c-gc-6-0002", "crpd-c-gc-6", 2, "2", None,
     "Discrimination on grounds of disability includes denial of reasonable accommodation."),
    ("crpd-c-34-d-103-2022:1", "crpd-c-34-d-103-2022", 1, "1", None,
     "The author argues that Spain failed to provide reasonable accommodation under article 12."),
    ("crpd-c-34-d-103-2022:2", "crpd-c-34-d-103-2022", 2, "2", None,
     "The Committee finds a violation of article 12 of the Convention.[[fn:3]]"),
    ("a-76-380-0001", "a-76-380", 1, "1", None,
     "The right to freedom of thought has long been overlooked in algorithmic discrimination contexts. The right to hold opinions includes forming them by way of reasoning."),
]


# Spanish text of one GC paragraph (the other stays English, as a partial document does).
PARAS_ES = {
    "crpd-c-gc-6-0002": ("La discriminación por motivos de discapacidad incluye la denegación de ajustes "
                         "razonables y la discriminación múltiple.[[fn:7]]",
                         '[{"n": 7, "text": "Véase el artículo 2 de la Convención."}]'),
}


FOOTNOTES = {
    "crpd-c-34-d-103-2022:2": '[{"n": 3, "text": "See general comment No. 6 (2018), para. 24."}]',
}


@pytest.fixture(scope="session")
def fixture_db():
    conn = sqlite3.connect(_DB_PATH)
    conn.executescript(SCHEMA)
    cur = conn.cursor()
    for d in DOCS:
        cols = ",".join(d.keys())
        ph   = ",".join("?" for _ in d)
        cur.execute(f"INSERT INTO documents ({cols}) VALUES ({ph})", tuple(d.values()))
    for para_id, doc_id, idx, n, section, text in PARAS:
        doc = next(x for x in DOCS if x["doc_id"] == doc_id)
        cur.execute(
            "INSERT INTO paragraphs (para_id, doc_id, idx, n, section, text, title, treaty_committee, footnotes_text, footnotes_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (para_id, doc_id, idx, n, section, text,
             doc["name_short"], f"{doc.get('treaty') or doc.get('mandate')} · {doc['signature']}", "",
             FOOTNOTES.get(para_id)),
        )
    for para_id, (text, notes) in PARAS_ES.items():
        rowid = cur.execute("SELECT rowid FROM paragraphs WHERE para_id = ?", (para_id,)).fetchone()[0]
        cur.execute(
            "INSERT INTO paragraphs_es (rowid, para_id, text, title, treaty_committee, footnotes_text, footnotes_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (rowid, para_id, text, "OG6: Igualdad y no discriminación", "CRPD · CRPD/C/GC/6", "", notes),
        )
    cur.executemany(
        "INSERT INTO document_issue (doc_id, kind, value) VALUES (?,?,?)",
        [("crpd-c-34-d-103-2022", "substantive", "Equal recognition before the law"),
         ("crpd-c-34-d-103-2022", "procedural", "Exhaustion of domestic remedies")],
    )
    cur.execute(
        "INSERT INTO document_article (doc_id, value) VALUES (?,?)",
        ("crpd-c-34-d-103-2022", "Art. 12"),
    )
    conn.commit()
    conn.close()
    yield _DB_PATH


@pytest.fixture(scope="session")
def client(fixture_db):
    from fastapi.testclient import TestClient
    import importlib

    # Late-import so env vars are honoured.
    import main as main_module
    importlib.reload(main_module)
    return TestClient(main_module.app)
