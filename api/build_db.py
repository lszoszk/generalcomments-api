#!/usr/bin/env python3
"""
Build the unhrdb.sqlite3 database from the static-frontend corpus.

Reads:
  ../../generalcomments-repo/docs/documents.json     (GC + SP doc metadata)
  ../../generalcomments-repo/docs/corpus.json        (GC + SP paragraph bodies)
  ../../generalcomments-repo/docs/jur/documents.json (JUR case metadata)
  ../../generalcomments-repo/docs/jur/shards/*.json  (JUR paragraph shards)

Writes:
  ../data/unhrdb.sqlite3
  ../data/manifest.json   {builtAt, version, counts, source_sha}

Schema mirrors VM_DEPLOY_PLAN.md §"Target architecture" — three columns
in the FTS5 virtual table (title, treaty_committee, text) so BM25F can
weight them differently at query time.

Usage:
  python3 build_db.py                    # default paths
  python3 build_db.py --src ../../generalcomments-repo/docs --out ../data
  python3 build_db.py --pretty           # pretty-print manifest.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Schema  (kept in this file so deployment is self-contained — no separate
# .sql migrations to ship; the DB is rebuilt from the source-of-truth JSON
# on every deploy anyway).
# ---------------------------------------------------------------------------
SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    type            TEXT NOT NULL,        -- 'gc' | 'jur' | 'sp'
    treaty          TEXT,                 -- CRPD, CEDAW, CCPR, …
    committee       TEXT,                 -- "CAT", "CRC" or "SR Freedom of …"
    mandate         TEXT,                 -- SP only — mandate-holder name
    name            TEXT,                 -- full title
    name_short      TEXT,                 -- catalogue-row title
    signature       TEXT,                 -- UN doc symbol (CRPD/C/GC/6, A/76/380…)
    country         TEXT,                 -- JUR only — respondent state
    year            INTEGER,              -- adoption/decision year for JUR
    communication_year INTEGER,            -- JUR communication number year
    adoption_date   TEXT,                 -- "21 Nov 1997" or YYYY where unknown
    outcome         TEXT,                 -- JUR only (violation, inadmissible…)
    decision_type   TEXT,                 -- JUR only — juris.ohchr.org type of decision
    link            TEXT,                 -- canonical un.org / ohchr.org URL
    paragraph_count INTEGER,
    case_labels     TEXT,                 -- JSON array (JUR concerned groups)
    abstract        TEXT,                 -- short summary if present
    status          TEXT,                 -- "final" | "superseded" | "revised"
    superseded_by   TEXT,
    report_type     TEXT,                 -- SP only (annual, thematic…)
    presented       TEXT,                 -- SP only (GA session string)
    articles_cited  TEXT,                 -- JSON array
    last_verified   TEXT,                 -- YYYY-MM-DD
    word_count      INTEGER,
    label_count     INTEGER,
    name_es         TEXT,                 -- GC only — official Spanish title
    name_short_es   TEXT,                 -- GC only — Spanish catalogue-row title ("OG36: ...")
    es_alignment    TEXT                  -- GC only — 'full' | 'partial' | 'none' (corpus.es.json)
);

CREATE TABLE IF NOT EXISTS paragraphs (
    rowid              INTEGER PRIMARY KEY,
    para_id            TEXT NOT NULL UNIQUE,    -- "<doc_id>-NNNN"
    doc_id             TEXT NOT NULL REFERENCES documents(doc_id),
    idx                INTEGER,                  -- order within doc (1-based)
    n                  TEXT,                     -- displayed paragraph number ("12", "12(a)")
    section            TEXT,                     -- sectional heading if any
    text               TEXT NOT NULL,
    -- Denormalised columns powering FTS5 BM25F:
    title              TEXT,                     -- copy of documents.name_short
    treaty_committee   TEXT,                     -- "CRPD · GC6" / "CEDAW · 103/2022"
    footnotes_text     TEXT,                     -- concatenated footnote bodies (FTS only; never returned)
    footnotes_json     TEXT                      -- JSON [{n, text}] for display; not indexed
);

-- FTS5 virtual table — four columns ranked by built-in BM25 with
-- column weights set at query time via bm25(title=8, treaty=4, text=1,
-- footnotes=0.3). footnotes_text is a low-weight column so footnote-only
-- hits surface but always rank beneath body matches.
CREATE VIRTUAL TABLE IF NOT EXISTS paragraphs_fts USING fts5(
    title,
    treaty_committee,
    text,
    footnotes_text,
    content       = 'paragraphs',
    content_rowid = 'rowid',
    tokenize      = 'unicode61'
);

-- Trigger pair: keep paragraphs_fts in sync with the underlying table.
-- (We rebuild the DB from scratch each deploy, so the after-update trigger
-- isn't strictly needed; the after-insert/delete pair is what matters
-- when we later move to incremental updates.)
CREATE TRIGGER IF NOT EXISTS paragraphs_ai AFTER INSERT ON paragraphs BEGIN
  INSERT INTO paragraphs_fts(rowid, title, treaty_committee, text, footnotes_text)
       VALUES (new.rowid, new.title, new.treaty_committee, new.text, new.footnotes_text);
END;
CREATE TRIGGER IF NOT EXISTS paragraphs_ad AFTER DELETE ON paragraphs BEGIN
  INSERT INTO paragraphs_fts(paragraphs_fts, rowid, title, treaty_committee, text, footnotes_text)
       VALUES ('delete', old.rowid, old.title, old.treaty_committee, old.text, old.footnotes_text);
END;
CREATE TRIGGER IF NOT EXISTS paragraphs_au AFTER UPDATE ON paragraphs BEGIN
  INSERT INTO paragraphs_fts(paragraphs_fts, rowid, title, treaty_committee, text, footnotes_text)
       VALUES ('delete', old.rowid, old.title, old.treaty_committee, old.text, old.footnotes_text);
  INSERT INTO paragraphs_fts(rowid, title, treaty_committee, text, footnotes_text)
       VALUES (new.rowid, new.title, new.treaty_committee, new.text, new.footnotes_text);
END;

-- Official Spanish text of General Comment paragraphs (docs/corpus.es.json).
-- rowid = the English paragraph's rowid, so labels, document filters and the
-- bm25 column weights apply unchanged; same four FTS columns as paragraphs_fts.
CREATE TABLE IF NOT EXISTS paragraphs_es (
    rowid              INTEGER PRIMARY KEY,
    para_id            TEXT NOT NULL UNIQUE REFERENCES paragraphs(para_id),
    section            TEXT,
    text               TEXT NOT NULL,
    title              TEXT,                     -- documents.name_short_es
    treaty_committee   TEXT,
    footnotes_text     TEXT,
    footnotes_json     TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS paragraphs_fts_es USING fts5(
    title,
    treaty_committee,
    text,
    footnotes_text,
    content       = 'paragraphs_es',
    content_rowid = 'rowid',
    tokenize      = 'unicode61'
);
CREATE TRIGGER IF NOT EXISTS paragraphs_es_ai AFTER INSERT ON paragraphs_es BEGIN
  INSERT INTO paragraphs_fts_es(rowid, title, treaty_committee, text, footnotes_text)
       VALUES (new.rowid, new.title, new.treaty_committee, new.text, new.footnotes_text);
END;
CREATE TRIGGER IF NOT EXISTS paragraphs_es_ad AFTER DELETE ON paragraphs_es BEGIN
  INSERT INTO paragraphs_fts_es(paragraphs_fts_es, rowid, title, treaty_committee, text, footnotes_text)
       VALUES ('delete', old.rowid, old.title, old.treaty_committee, old.text, old.footnotes_text);
END;

-- Many-to-many lookups for filter chips.
CREATE TABLE IF NOT EXISTS paragraph_label (
    rowid  INTEGER NOT NULL REFERENCES paragraphs(rowid) ON DELETE CASCADE,
    value  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_committee (
    doc_id  TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    value   TEXT NOT NULL
);

-- JUR only: every communication decided in the document ("825/1998"), in the
-- order of communicationNumbers. Not served by the API; read by the shared
-- search, which otherwise sees only the numbers in the symbol.
CREATE TABLE IF NOT EXISTS document_communication (
    doc_id  TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    value   TEXT NOT NULL
);

-- Jurisprudence paragraph ids are label-based ("<doc_id>:8.2"); every id
-- published before (positional "<doc_id>-0037", or an earlier label)
-- resolves here. new_id NULL: the old record was not a paragraph of the
-- decision and is gone; doc_id still names its document.
CREATE TABLE IF NOT EXISTS paragraph_redirect (
    old_id  TEXT PRIMARY KEY,
    new_id  TEXT,
    doc_id  TEXT
);

-- Other ways a document is cited, as slugs like doc_id itself: see
-- document_aliases(). One alias may belong to several documents (seven General
-- Recommendations share A/48/18); /api/document then names them all.
CREATE TABLE IF NOT EXISTS document_alias (
    alias   TEXT NOT NULL,
    doc_id  TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_document_alias        ON document_alias(alias);

-- Indexes that match the common WHERE clauses in /api/search.
CREATE INDEX IF NOT EXISTS idx_paragraphs_doc_id     ON paragraphs(doc_id);
CREATE INDEX IF NOT EXISTS idx_documents_type        ON documents(type);
CREATE INDEX IF NOT EXISTS idx_documents_year        ON documents(year);
CREATE INDEX IF NOT EXISTS idx_documents_committee   ON documents(committee);
CREATE INDEX IF NOT EXISTS idx_documents_treaty      ON documents(treaty);
CREATE INDEX IF NOT EXISTS idx_documents_country     ON documents(country);
CREATE INDEX IF NOT EXISTS idx_documents_outcome     ON documents(outcome);
CREATE INDEX IF NOT EXISTS idx_label_value           ON paragraph_label(value, rowid);
CREATE INDEX IF NOT EXISTS idx_doc_committee_value   ON document_committee(value, doc_id);

-- JUR document-level taxonomy (juris.ohchr.org substantive/procedural issues)
-- and articles cited, as filterable rows so /api/search can narrow by them.
CREATE TABLE IF NOT EXISTS document_issue (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    kind   TEXT NOT NULL,                 -- 'substantive' | 'procedural'
    value  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document_article (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    value  TEXT NOT NULL                  -- "Art. 7" (articlesCited)
);
CREATE INDEX IF NOT EXISTS idx_documents_decision_type ON documents(decision_type);
CREATE INDEX IF NOT EXISTS idx_doc_issue_value      ON document_issue(kind, value, doc_id);
CREATE INDEX IF NOT EXISTS idx_doc_article_value    ON document_article(value, doc_id);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def sniff_doc_committee_string(d: dict) -> str:
    """One-line label that goes into paragraphs.treaty_committee — the FTS5
    column boosted moderately for BM25F. Format mirrors the v16 result-row
    headline so the index "agrees" with what users see in result cards."""
    if d.get("type") == "jur":
        return f"{d.get('treaty') or d.get('committee') or ''} · {d.get('signature', '')}"
    if d.get("type") == "sp":
        # Mandate is the salient signal for SP rows.
        return f"{d.get('mandate', '')} · {d.get('signature', '')}".strip(" ·")
    return f"{d.get('committee') or ''} · {d.get('signature', '')}"


def year_from_date(value) -> int | None:
    matches = re.findall(r"\b(?:19|20)\d{2}\b", str(value or ""))
    return int(matches[-1]) if matches else None


def plausible_decision_year(value) -> int | None:
    try:
        year = int(value)
    except (TypeError, ValueError):
        return None
    return year if 1900 <= year <= datetime.now(timezone.utc).year else None


def document_research_year(d: dict) -> int | None:
    if d.get("type") == "jur":
        return (
            plausible_decision_year(year_from_date(d.get("jurisDecisionDate")))
            or plausible_decision_year(d.get("adoptionYear"))
            or plausible_decision_year(year_from_date(d.get("adoptionDate")))
            or d.get("year")
        )
    return d.get("year") or d.get("adoptionYear")


def document_adoption_date(d: dict) -> str | None:
    if d.get("type") == "jur":
        for value in (d.get("jurisDecisionDate"), d.get("adoptionDate")):
            year = year_from_date(value)
            if value and (year is None or plausible_decision_year(year)):
                return value
        return None
    return d.get("adoptionDate")


def insert_document(cur, d: dict):
    cur.execute(
        """INSERT OR REPLACE INTO documents (
            doc_id, type, treaty, committee, mandate, name, name_short, signature,
            country, year, communication_year, adoption_date, outcome, decision_type, link, paragraph_count,
            case_labels, abstract, status, superseded_by, report_type, presented,
            articles_cited, last_verified, word_count, label_count,
            name_es, name_short_es, es_alignment
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            d.get("docId"),
            d.get("type"),
            d.get("treaty"),
            d.get("committee"),
            d.get("mandate"),
            d.get("name"),
            d.get("nameShort"),
            d.get("signature") or d.get("symbol"),
            d.get("country"),
            document_research_year(d),
            (d.get("communicationYear") or d.get("year")) if d.get("type") == "jur" else None,
            document_adoption_date(d),
            d.get("outcome"),
            d.get("jurisDecisionType"),
            d.get("link"),
            d.get("paragraphCount"),
            json.dumps(d.get("caseLabels") or [], ensure_ascii=False) if d.get("caseLabels") else None,
            d.get("abstract"),
            d.get("status"),
            d.get("supersededBy"),
            d.get("reportType"),
            d.get("presented"),
            json.dumps(d.get("articlesCited") or [], ensure_ascii=False) if d.get("articlesCited") else None,
            d.get("lastVerifiedAt"),
            d.get("wordCount"),
            d.get("labelCount"),
            d.get("nameEs"),
            d.get("nameShortEs"),
            d.get("esAlignment"),
        ),
    )
    # JUR taxonomy + cited articles as filterable rows (see /api/search).
    if d.get("type") == "jur":
        cur.execute("DELETE FROM document_issue WHERE doc_id = ?", (d.get("docId"),))
        cur.execute("DELETE FROM document_article WHERE doc_id = ?", (d.get("docId"),))
        for kind, key in (("substantive", "jurisSubstantiveIssues"), ("procedural", "jurisProceduralIssues")):
            for v in (d.get(key) or []):
                if v:
                    cur.execute("INSERT INTO document_issue (doc_id, kind, value) VALUES (?,?,?)", (d.get("docId"), kind, str(v)))
        for v in (d.get("articlesCited") or []):
            if v:
                cur.execute("INSERT INTO document_article (doc_id, value) VALUES (?,?)", (d.get("docId"), str(v)))
        cur.execute("DELETE FROM document_communication WHERE doc_id = ?", (d.get("docId"),))
        for v in (d.get("communicationNumbers") or []):
            if v:
                cur.execute("INSERT INTO document_communication (doc_id, value) VALUES (?,?)", (d.get("docId"), str(v)))
    # Many-to-many committee list (mainly defensive — most docs have a
    # single committee, but SP can have e.g. ["SR Privacy", "SR Religion"]).
    for committee in d.get("committees") or []:
        cur.execute(
            "INSERT INTO document_committee (doc_id, value) VALUES (?, ?)",
            (d.get("docId"), committee),
        )


def flatten_footnotes(p: dict) -> str:
    """Concatenate a paragraph's footnote bodies into one searchable string.

    Footnotes arrive as a list of {text: …} objects (corpus.json / shards),
    occasionally as bare strings. We join with a newline so two adjacent
    footnotes don't produce a spurious cross-footnote phrase match. The
    result feeds the FTS-only `footnotes_text` column; it is never returned
    as paragraph text, so the displayed paragraph stays verbatim body."""
    fns = p.get("footnotes")
    if not fns:
        return ""
    if isinstance(fns, str):
        return fns
    parts = []
    for f in fns:
        if isinstance(f, dict):
            t = f.get("text") or f.get("body") or f.get("content") or ""
        else:
            t = str(f)
        if t:
            parts.append(t)
    return " \n ".join(parts)


def footnotes_json(p: dict) -> str | None:
    """The paragraph's footnotes as JSON [{n, text}], for /api/document.

    n is the number the [[fn:N]] markers in the text use. PDF notes may add
    `mark` (the printed mark, "a/") and `anchored: false` (a note no legible
    reference points to, kept on the decision's last paragraph). Bare-string
    footnotes (no number) keep n = null."""
    fns = p.get("footnotes")
    if not fns or isinstance(fns, str):
        return None
    out = []
    for f in fns:
        if isinstance(f, dict):
            t = f.get("text") or f.get("body") or f.get("content") or ""
            item = {"n": f.get("n"), "text": t}
            item.update({k: f[k] for k in ("mark", "anchored") if k in f})
        else:
            t, item = str(f), {"n": None, "text": str(f)}
        if t:
            out.append(item)
    return json.dumps(out, ensure_ascii=False) if out else None


def redirect_doc_id(old_id: str, new_id: str | None) -> str:
    """The document an old paragraph id belongs to."""
    for pid in (new_id, old_id):
        if pid and ":" in pid:
            return pid.split(":", 1)[0]
    return re.sub(r"-\d{4}$", "", old_id)


def insert_paragraph(cur, p: dict, doc: dict):
    """Insert one paragraph + its labels. Returns rowid."""
    # Some shards carry `section` as a string (per-paragraph heading) and
    # some carry it as a list of heading levels (CESCR jurisprudence). Coerce
    # to a single " > "-joined string for SQLite binding compatibility.
    section_val = p.get("section")
    if isinstance(section_val, list):
        section_val = " > ".join(str(x) for x in section_val if x)
    elif section_val is not None and not isinstance(section_val, str):
        section_val = str(section_val)
    cur.execute(
        """INSERT INTO paragraphs (
            para_id, doc_id, idx, n, section, text, title, treaty_committee, footnotes_text,
            footnotes_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            p.get("id") or p.get("paragraphId"),
            p.get("docId"),
            p.get("idx"),
            None if p.get("n") is None else str(p.get("n")),
            section_val,
            p.get("text") or "",
            doc.get("nameShort") or doc.get("name") or doc.get("docId"),
            sniff_doc_committee_string(doc),
            flatten_footnotes(p),
            footnotes_json(p),
        ),
    )
    rowid = cur.lastrowid
    for label in p.get("labels") or []:
        cur.execute(
            "INSERT INTO paragraph_label (rowid, value) VALUES (?, ?)",
            (rowid, label),
        )
    return rowid


# ---------------------------------------------------------------------------
# Build pipeline
# ---------------------------------------------------------------------------
def slug(symbol: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", symbol.lower()).strip("-")


TREATY_OF = {"CCPR": "ICCPR", "CESCR": "ICESCR", "CERD": "ICERD"}


def document_aliases(d: dict) -> set[str]:
    """Slugs of every other symbol or short name this document is cited by."""
    signature = d.get("signature") or ""
    # Joint documents list several symbols: "CRC/C/GC/22, CMW/C/GC/3".
    symbols = [s for field in (signature, d.get("symbol") or "")
               for s in re.split(r"(?:,\s*|–)(?=[A-Z]+/)", field)]
    out = {slug(s) for s in symbols} | set(d.get("alternativeIds") or [])
    # CRC/C/GC/7/Rev.1 is cited without the revision, too.
    out |= {re.sub(r"(-(rev|corr)-\d+)+$", "", a) for a in out}
    if d.get("type") == "jur":
        # A joint decision answers to each communication it decides:
        # "323/1988", "130&131/1999" or a full symbol.
        prefix = re.match(r".+?/D/", signature)
        for number in d.get("communicationNumbers") or []:
            if "/D/" in number:
                out.add(slug(number))
            elif prefix and (m := re.fullmatch(r"(\d+(?:\s*&\s*\d+)*)/(\d{4})", number)):
                out |= {slug(f"{prefix[0]}{n}/{m[2]}") for n in m[1].split("&")}
    if d.get("type") == "gc":
        # "ICCPR GC34", "CEDAW General Recommendation No. 19"
        named = (re.findall(r"\b([A-Z]+)/C/GC/(\d+)(?!\d|/Add)", signature)
                 or re.findall(r"^(?:([A-Z]+) )?G[CR]:?(\d+)\b(?!/Add)", d.get("nameShort") or ""))
        for body, number in named:
            body = body or d["committee"]
            for b in {body, TREATY_OF.get(body, body)}:
                for form in ("GC", "GC ", "GR", "GR ", "General Comment ", "General Comment No ",
                             "General Recommendation ", "General Recommendation No "):
                    out.add(slug(f"{b} {form}{int(number)}"))
    return out - {""}


def build(src: Path, out_db: Path) -> dict:
    """Build the SQLite database. Returns counts dict for the manifest."""
    if out_db.exists():
        out_db.unlink()
    out_db.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(out_db)
    conn.executescript(SCHEMA)
    cur = conn.cursor()

    # 1) GC + SP documents
    print("[build] reading documents.json …")
    gc_sp_docs = read_json(src / "documents.json")
    docs_by_id: dict[str, dict] = {}
    for d in gc_sp_docs:
        if not d.get("docId"):
            continue
        docs_by_id[d["docId"]] = d
        insert_document(cur, d)

    # 2) JUR documents
    jur_docs_path = src / "jur" / "documents.json"
    if jur_docs_path.exists():
        print(f"[build] reading {jur_docs_path.relative_to(src)} …")
        for d in read_json(jur_docs_path):
            if not d.get("docId"):
                continue
            d.setdefault("type", "jur")
            docs_by_id[d["docId"]] = d
            insert_document(cur, d)

    # 2b) Other symbols and short names. A document's own id always wins.
    for d in docs_by_id.values():
        cur.executemany("INSERT INTO document_alias (alias, doc_id) VALUES (?, ?)",
                        [(a, d["docId"]) for a in sorted(document_aliases(d)) if a not in docs_by_id])

    # 3) GC + SP paragraphs. corpus.json is GC-only. SP used to live in
    #    sp-corpus.json, but is now split across 46 mandate shards.
    print("[build] reading corpus.json …")
    inserted_paragraphs = 0
    inserted_sp_paragraphs = 0
    for p in read_json(src / "corpus.json"):
        doc = docs_by_id.get(p.get("docId"))
        if not doc:
            continue
        insert_paragraph(cur, p, doc)
        inserted_paragraphs += 1
        if doc.get("type") == "sp":
            inserted_sp_paragraphs += 1
        if inserted_paragraphs % 5000 == 0:
            print(f"  …inserted {inserted_paragraphs} paragraphs")

    # Backward-compatible flat file first; current builds use mandate shards.
    if inserted_sp_paragraphs == 0:
        sp_corpus_path = src / "sp-corpus.json"
        sp_shards_dir = src / "sp" / "shards"
        if sp_corpus_path.exists():
            sp_sources = [sp_corpus_path]
            print("[build] reading sp-corpus.json …")
        elif sp_shards_dir.exists():
            sp_sources = sorted(sp_shards_dir.glob("*.json"))
            print(f"[build] reading {len(sp_sources)} Special Procedures shards …")
        else:
            sp_sources = []

        for source_path in sp_sources:
            payload = read_json(source_path)
            paragraphs = payload if isinstance(payload, list) else payload.get("paragraphs", [])
            for p in paragraphs:
                doc = docs_by_id.get(p.get("docId"))
                if not doc:
                    continue
                insert_paragraph(cur, p, doc)
                inserted_paragraphs += 1
                inserted_sp_paragraphs += 1
            if len(sp_sources) > 1:
                print(f"  {source_path.name}: {inserted_sp_paragraphs} SP paragraphs total")

    # 4) JUR paragraphs (one shard at a time so memory stays flat)
    jur_shards_dir = src / "jur" / "shards"
    if jur_shards_dir.exists():
        shard_paths = sorted(jur_shards_dir.glob("*.json"))
        print(f"[build] reading {len(shard_paths)} jurisprudence shards …")
        for shard_path in shard_paths:
            shard = read_json(shard_path)
            for p in shard.get("paragraphs", []):
                doc = docs_by_id.get(p.get("docId"))
                if not doc:
                    continue
                # JUR paragraphs in shards don't carry doc-level fields; the
                # insert_paragraph helper denormalises from `doc` so the FTS5
                # title/treaty columns get filled correctly.
                insert_paragraph(cur, p, doc)
                inserted_paragraphs += 1
            print(f"  {shard_path.name}: {inserted_paragraphs} paragraphs total")

    # 4b) Spanish text of General Comment paragraphs, on the English rowids.
    inserted_es = 0
    es_path = src / "corpus.es.json"
    if es_path.exists():
        print("[build] reading corpus.es.json …")
        for p in read_json(es_path):
            row = cur.execute("SELECT rowid, doc_id, treaty_committee FROM paragraphs WHERE para_id = ?",
                              (p.get("id"),)).fetchone()
            if not row:
                continue
            doc = docs_by_id.get(row[1]) or {}
            section_val = p.get("section")
            if isinstance(section_val, list):
                section_val = " > ".join(str(x) for x in section_val if x)
            cur.execute(
                "INSERT INTO paragraphs_es (rowid, para_id, section, text, title, treaty_committee, "
                "footnotes_text, footnotes_json) VALUES (?,?,?,?,?,?,?,?)",
                (row[0], p["id"], section_val, p.get("text") or "",
                 doc.get("nameShortEs") or doc.get("nameShort") or row[1], row[2],
                 flatten_footnotes(p), footnotes_json(p)),
            )
            inserted_es += 1
        print(f"[build] {inserted_es} Spanish paragraphs")

    # 5) Old jurisprudence paragraph ids -> current ones.
    redirects_path = src / "jur" / "paragraph-redirects.json"
    inserted_redirects = 0
    if redirects_path.exists():
        for old_id, new_id in read_json(redirects_path).get("redirects", {}).items():
            cur.execute(
                "INSERT INTO paragraph_redirect (old_id, new_id, doc_id) VALUES (?, ?, ?)",
                (old_id, new_id, redirect_doc_id(old_id, new_id)),
            )
            inserted_redirects += 1
        print(f"[build] {inserted_redirects} paragraph redirects")

    conn.commit()

    expected_sp = sum(
        int(d.get("paragraphCount") or 0)
        for d in docs_by_id.values()
        if d.get("type") == "sp"
    )
    if expected_sp and inserted_sp_paragraphs != expected_sp:
        raise RuntimeError(
            "Special Procedures corpus incomplete: "
            f"inserted {inserted_sp_paragraphs:,} of {expected_sp:,} expected paragraphs"
        )

    # 5) Optimise. The FTS5 'optimize' command merges segments — slower
    # writes after this, but read latency drops by 30-50 % on big corpora.
    print("[build] optimising FTS5 index …")
    cur.execute("INSERT INTO paragraphs_fts(paragraphs_fts) VALUES('optimize')")
    cur.execute("INSERT INTO paragraphs_fts_es(paragraphs_fts_es) VALUES('optimize')")
    cur.execute("ANALYZE")
    conn.commit()
    conn.close()

    return {
        "documents": len(docs_by_id),
        "paragraphs": inserted_paragraphs,
        "paragraphsEs": inserted_es,
        "size_bytes": out_db.stat().st_size,
    }


def write_manifest(out_dir: Path, counts: dict, db_path: Path, *, pretty: bool):
    manifest = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "builtAt": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "schema": "1.3",
        "tokenizer": "unicode61",
        "fts_columns": ["title", "treaty_committee", "text", "footnotes_text"],
        "counts": counts,
        "files": {
            "unhrdb.sqlite3": {
                "sha": sha256_file(db_path),
                "bytes": db_path.stat().st_size,
            }
        },
    }
    target = out_dir / "manifest.json"
    with target.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2 if pretty else None, ensure_ascii=False)
    return manifest


def main() -> int:
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=here.parent / "generalcomments-repo" / "docs",
        help="Path to generalcomments-repo/docs (the static frontend's data root).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=here / "data",
        help="Output directory; unhrdb.sqlite3 + manifest.json will land here.",
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print manifest.json")
    args = parser.parse_args()

    if not args.src.exists():
        print(f"❌ src not found: {args.src}", file=sys.stderr)
        return 2

    out_db = args.out / "unhrdb.sqlite3"
    print(f"[build] src = {args.src}")
    print(f"[build] out = {out_db}")
    counts = build(args.src, out_db)
    manifest = write_manifest(args.out, counts, out_db, pretty=args.pretty)

    print()
    print("✓ build complete")
    print(f"  documents:  {counts['documents']:>7,}")
    print(f"  paragraphs: {counts['paragraphs']:>7,}")
    print(f"  size:       {counts['size_bytes']/1024/1024:>7.1f} MB")
    print(f"  built at:   {manifest['builtAt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
