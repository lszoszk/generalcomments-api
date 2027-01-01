"""
unhrdb-api — FastAPI service powering the UN Human Rights Database.

Read-only HTTP/JSON over a SQLite + FTS5 corpus. Mirrors the route
shape of the sibling echr-api / uhri-dataset-api on the same VM.

  GET /health                           liveness probe (used by docker)
  GET /api/stats                        corpus counts + freshness
  GET /api/facets                       filter chips (treaties, mandates, …)
  GET /api/search                       paragraph-level full-text search
  GET /api/document/{doc_id}            full document (all paragraphs)
  GET /api/paragraph/{para_id}          single paragraph + parent doc
  GET /api/browse                       paginated catalogue list
  POST /api/feedback                    write-side: report a problem

CORS is permissive for the GH-Pages origin
(https://lszoszk.github.io). Tighten / parameterise if we ever expose
this anywhere else.

Environment:
  UNHRDB_DB_PATH       default /data/unhrdb.sqlite3
  UNHRDB_FEEDBACK_DIR  default /feedback
  UNHRDB_VERSION       tag string surfaced in /health and /api/stats

Note: we deliberately do NOT use `from __future__ import annotations`
in this file. FastAPI + pydantic 2 + slowapi together cannot resolve
ForwardRef'd type hints when the limiter wraps the function, even when
the class is declared earlier in the module. Keeping annotations
evaluated eagerly side-steps the issue cleanly.
"""

import json
import os
import re
import sqlite3
import sys
import time
from contextlib import contextmanager
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from ranking import build_fts_query, column_weights, parse_csv
from synonyms import lookup_synonyms

# Per-endpoint Cache-Control max-age in seconds. The DB is rebuilt per
# deploy, so a few minutes of staleness is fine for everything except
# /health.  Search results don't carry user-specific data, so a public
# cache is safe — nginx in front will benefit from this too.
CACHE_HEADERS = {
    "/health":           "no-cache",
    "/api/stats":        "public, max-age=300",
    "/api/facets":       "public, max-age=600",
    "/api/search":       "public, max-age=120",
    "/api/document":     "public, max-age=600",
    "/api/paragraph":    "public, max-age=600",
    "/api/browse":       "public, max-age=300",
}


def _set_cache(response: Response, key: str) -> None:
    """Stamp the appropriate Cache-Control header on the response."""
    if response is None:
        return
    response.headers["Cache-Control"] = CACHE_HEADERS.get(key, "no-cache")


DB_PATH = os.getenv("UNHRDB_DB_PATH", "/data/unhrdb.sqlite3")
FEEDBACK_DIR = os.getenv("UNHRDB_FEEDBACK_DIR", "/feedback")
APP_VERSION = os.getenv("UNHRDB_VERSION", "v18-sprint2")

# v19.14: GitHub Issues forwarding for /api/feedback. Set both env vars
# to enable; with either missing, feedback persists to the jsonl log
# only and the response says so. Kept optional so local-dev runs (no
# token) continue to work.
GITHUB_TOKEN = os.getenv("GITHUB_FEEDBACK_TOKEN", "").strip()
GITHUB_REPO  = os.getenv("GITHUB_FEEDBACK_REPO", "lszoszk/generalcomments-feedback").strip()

# Category → readable label + GitHub label slug. Six items per the
# v19.14 UX spec; "other" is the catch-all. Anything outside this set
# is silently bucketed as "other".
FEEDBACK_CATEGORIES = {
    "wrong-text":  ("Wrong text / typo",                "wrong-text"),
    "wrong-fn":    ("Missing or wrong footnote",        "wrong-footnote"),
    "wrong-label": ("Wrong concerned-group label",      "wrong-label"),
    "wrong-meta":  ("Wrong metadata",                   "wrong-metadata"),
    "wrong-link":  ("Wrong link to OHCHR original",     "wrong-link"),
    "other":       ("Other",                            "other"),
}

# Pydantic body model for /api/feedback. Declared at module top so
# FastAPI can fully resolve the type when it builds the OpenAPI schema
# (a ForwardRef to a class declared further down breaks pydantic 2's
# strict schema-building, even with Body() annotation).
class FeedbackBody(BaseModel):
    # v19.14: 6-category taxonomy plus optional message + auto-captured
    # browser context. Older clients still post {kind, message, paraId,
    # docId, contact} — we accept both shapes (extra fields ignored).
    kind: str = Field(..., max_length=32)
    paraId: Optional[str] = Field(None, max_length=200)
    docId: Optional[str] = Field(None, max_length=200)
    signature: Optional[str] = Field(None, max_length=200)
    message: Optional[str] = Field(None, max_length=2000)
    contact: Optional[str] = Field(None, max_length=120)
    view: Optional[str] = Field(None, max_length=32)
    url: Optional[str] = Field(None, max_length=500)
    query: Optional[str] = Field(None, max_length=300)
    scope: Optional[str] = Field(None, max_length=32)
    excerpt: Optional[str] = Field(None, max_length=400)


app = FastAPI(
    title="UN Human Rights Database API",
    version=APP_VERSION,
    description="Paragraph-level FTS5 over treaty-body General Comments, "
    "jurisprudence and Special Procedures reports.",
)

# Sprint 2: rate limit, keyed on the real client IP. The app ALWAYS runs
# behind the trusted local nginx (bound to 127.0.0.1:8002, never exposed
# directly), so request.client.host is always 127.0.0.1 -- using slowapi's
# get_remote_address would collapse every client into one global bucket.
#
# We key on X-Real-IP, which nginx sets from $remote_addr (the real TCP
# peer) and OVERWRITES on every request, so a client cannot spoof it. We
# deliberately do NOT trust the left-most X-Forwarded-For entry: nginx uses
# $proxy_add_x_forwarded_for, which APPENDS the real IP to any client-sent
# value, leaving the left-most token attacker-controlled (it could be
# rotated to evade the limit). The right-most XFF entry is the one nginx
# itself appended, so we fall back to that, then to get_remote_address.
#
# This trust model is valid ONLY because nginx is the sole front door; if
# the app is ever exposed directly, these headers become spoofable again.
def client_ip(request: Request) -> str:
    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[-1].strip()
    return get_remote_address(request)


limiter = Limiter(key_func=client_ip)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(GZipMiddleware, minimum_size=512)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://lszoszk.github.io",
        "http://localhost:8765",          # local dev mirror of static site
        "http://127.0.0.1:8765",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    max_age=3600,
)


# ---------------------------------------------------------------------------
# DB connection (per-request, autocommit, read-only).
# ---------------------------------------------------------------------------
# Do NOT "optimise" this into a pooled or long-lived connection. That was
# tried (2026-07) on the theory that closing the connection discarded
# SQLite's page cache and made every request cold. Measured on the VM
# itself, 3 rounds x 8 queries, both arms warmed identically:
#
#     connect-per-request   p50 107.4 ms   p95 193.8 ms
#     pooled, 32 MiB cache  p50 113.4 ms   p95 201.0 ms
#
# i.e. no difference. The related theory that the container was starved
# by mem_limit was wrong too: unhrdb-api sits at ~44 MiB of its 512 MiB
# and the host reports no memory pressure at all (avg10=0.00).
#
# Where /api/search's ~330-517 ms actually goes, measured on the VM
# against the deployed 518 MB DB, warm:
#     count + breakdown aggregates    65-169 ms   <- the expensive half
#     page slice (bm25 + snippet)       ~116 ms
#     ------------------------------------------
#     SQL total                      181-285 ms
#     remainder (framework/serialise) ~100-230 ms
#
# The one large lever found: the exact count is what costs. Capping it
# (SELECT 1 ... LIMIT 10001) drops that half to 25-43 ms — but it turns
# "15,297 ¶" into "10,000+ ¶", so it is a product decision, not a free
# win. The hardware is simply ~10x slower per query than a dev laptop:
# the identical count is 12 ms locally and 148 ms here.
@contextmanager
def db_cursor():
    # Read-only via URI mode=ro AND immutable=1.
    # ─ mode=ro alone fails on a :ro bind mount because SQLite still
    #   tries to create -shm / -wal side files for WAL bookkeeping
    #   (the DB was built with journal_mode=WAL, leaving a WAL marker
    #    in the file even after a clean close).
    # ─ immutable=1 tells SQLite the file will never change during the
    #   connection's lifetime, so it skips all WAL/SHM management. This
    #   is exactly true for our deploy model (we rebuild the DB locally
    #   and rsync it; the container is restarted).
    conn = sqlite3.connect(
        f"file:{DB_PATH}?mode=ro&immutable=1",
        uri=True, check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    try:
        yield conn.cursor()
    finally:
        conn.close()


def row_to_dict(row: sqlite3.Row) -> dict:
    return {k: row[k] for k in row.keys()}


def with_footnotes(para: dict) -> dict:
    """Replace the stored footnotes_json with a decoded `footnotes` list.

    Each item is {n, text}; n is the printed number the [[fn:N]] markers in
    the text refer to."""
    raw = para.pop("footnotes_json", None)
    para["footnotes"] = json.loads(raw) if raw else []
    return para


# Hoisted out of search() so the schema probe below can test the EXACT
# column list the endpoint depends on, rather than a hand-maintained copy
# that would drift.
SEARCH_SELECT_COLS = (
    "p.rowid, p.para_id, p.doc_id, p.idx, p.n, p.section, p.text, "
    "d.type, d.treaty, d.committee, d.mandate, d.country, d.year, d.communication_year, "
    "d.adoption_date, d.signature, d.outcome, d.name, d.name_short, d.link"
)

# lang=es: the official Spanish text of General Comment paragraphs
# (paragraphs_es, same rowid as the English paragraph). Paragraphs without one
# come back in English; every paragraph says which with `lang`. Footnotes
# follow the text: a Spanish paragraph never shows the English notes, whose
# [[fn:N]] markers it does not carry.
LANG_QUERY = Query("en", pattern="^(en|es)$", description=(
    "en (default) or es. es: General Comment paragraphs in their official Spanish text where "
    "UNHRDB has it (search then matches the Spanish text); others stay English, marked lang='en'."))
ES_JOIN = "LEFT JOIN paragraphs_es pe ON pe.rowid = p.rowid"
ES_TEXT_COLS = (
    "COALESCE(pe.section, p.section) AS section, COALESCE(pe.text, p.text) AS text, "
    "CASE WHEN pe.rowid IS NULL THEN 'en' ELSE 'es' END AS lang"
)
ES_FOOTNOTES_COL = "CASE WHEN pe.rowid IS NULL THEN p.footnotes_json ELSE pe.footnotes_json END AS footnotes_json"

_schema_error: Optional[str] = None
_schema_checked = False


def schema_error() -> Optional[str]:
    """Describe any mismatch between this build and the DB it was given.

    The API and the database are a matched pair: build_db.py adds columns
    (communication_year, link, …) that the endpoints then select. Ship the
    code without rsyncing a rebuilt DB and every /api/search and
    /api/paragraph 500s on "no such column" — silently, one request at a
    time, which is exactly how it went unnoticed on the VM: the deployed
    DB was built 2026-07-13 and predates the columns this build selects.

    Probing with LIMIT 0 costs nothing and is self-maintaining — it
    exercises whatever SEARCH_SELECT_COLS currently names, so a column
    added later is covered without touching this function. Result is
    memoised: the DB is opened immutable and cannot change under us.
    """
    global _schema_error, _schema_checked
    if _schema_checked:
        return _schema_error
    try:
        with db_cursor() as cur:
            cur.execute(
                f"SELECT {SEARCH_SELECT_COLS}, p.footnotes_json FROM paragraphs p "
                "JOIN documents d ON d.doc_id = p.doc_id LIMIT 0"
            )
            cur.execute("SELECT old_id, new_id, doc_id FROM paragraph_redirect LIMIT 0")
            cur.execute("SELECT alias, doc_id FROM document_alias LIMIT 0")
            cur.execute("SELECT pe.rowid, pe.text, pe.section, pe.footnotes_json, d.name_es, d.name_short_es "
                        "FROM paragraphs_es pe JOIN paragraphs p ON p.rowid = pe.rowid "
                        "JOIN documents d ON d.doc_id = p.doc_id LIMIT 0")
        _schema_error = None
    except sqlite3.OperationalError as exc:
        _schema_error = (
            f"DB schema is older than this build of the API ({exc}). "
            "Rebuild with build_db.py and rsync data/unhrdb.sqlite3 — code and "
            "DB must be deployed together."
        )
    except Exception as exc:  # DB missing/unreadable — /health reports it anyway
        _schema_error = f"schema probe failed: {exc}"
    _schema_checked = True
    return _schema_error


def manifest_path() -> str:
    return os.path.join(os.path.dirname(DB_PATH), "manifest.json")


def load_manifest() -> dict:
    try:
        with open(manifest_path(), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def doc_label(d: dict) -> str:
    """Headline text for a document — mirrors v16 frontend formatting so
    the API's snippet/result view matches the static-site cards."""
    if d.get("type") == "jur":
        return f"{d.get('treaty') or d.get('committee') or ''} · {d.get('signature', '')} · {d.get('country', '')}".strip(" ·")
    if d.get("type") == "sp":
        return f"{d.get('mandate', '')} · {d.get('name_short') or d.get('name', '')}".strip(" ·")
    return f"{d.get('committee', '')} · {d.get('name_short') or d.get('name', '')}".strip(" ·")


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
@app.get("/health")
def health(response: Response):
    _set_cache(response, "/health")
    try:
        with db_cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM paragraphs LIMIT 1")
            n = cur.fetchone()["n"]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"DB unavailable: {exc}")
    # Counting paragraphs proves the file opens, not that it matches this
    # build — a DB one rebuild behind passes that check and then 500s on
    # every search. Fail the healthcheck instead, so a bad deploy shows up
    # as an unhealthy container within 30s rather than as user-facing
    # errors nobody is watching for.
    err = schema_error()
    if err:
        raise HTTPException(status_code=503, detail=err)
    return {"status": "ok", "version": APP_VERSION, "paragraphs": n}


# ---------------------------------------------------------------------------
# /api/stats — used by the freshness card on the About page.
# ---------------------------------------------------------------------------
@app.get("/api/stats")
def stats(response: Response):
    _set_cache(response, "/api/stats")
    with db_cursor() as cur:
        cur.execute(
            "SELECT type, count(*) AS n_docs, sum(paragraph_count) AS n_paras "
            "FROM documents GROUP BY type"
        )
        per_type = [row_to_dict(r) for r in cur.fetchall()]
        cur.execute("SELECT count(*) AS n FROM paragraphs")
        total_paras = cur.fetchone()["n"]
    manifest = load_manifest()
    return {
        "version": APP_VERSION,
        "manifest": manifest,
        "totalParagraphs": total_paras,
        "byType": {row["type"]: {"documents": row["n_docs"], "paragraphs": row["n_paras"]} for row in per_type},
    }


# ---------------------------------------------------------------------------
# /api/facets — populates the left-rail filter chips on the SPA.
# ---------------------------------------------------------------------------
@app.get("/api/facets")
def facets(response: Response, scope: str = Query("all", pattern="^(all|gc|jur|sp)$")):
    _set_cache(response, "/api/facets")
    type_filter, params = _scope_clause(scope)
    with db_cursor() as cur:
        # Treaties (JUR + GC scopes both use it; SP has no treaty)
        cur.execute(
            f"SELECT treaty AS value, count(*) AS count FROM documents "
            f"WHERE treaty IS NOT NULL {type_filter} GROUP BY treaty ORDER BY count DESC",
            params,
        )
        treaties = [row_to_dict(r) for r in cur.fetchall()]

        cur.execute(
            f"SELECT committee AS value, count(*) AS count FROM documents "
            f"WHERE committee IS NOT NULL {type_filter} GROUP BY committee ORDER BY count DESC",
            params,
        )
        committees = [row_to_dict(r) for r in cur.fetchall()]

        cur.execute(
            f"SELECT mandate AS value, count(*) AS count FROM documents "
            f"WHERE mandate IS NOT NULL {type_filter} GROUP BY mandate ORDER BY count DESC",
            params,
        )
        mandates = [row_to_dict(r) for r in cur.fetchall()]

        cur.execute(
            f"SELECT country AS value, count(*) AS count FROM documents "
            f"WHERE country IS NOT NULL {type_filter} GROUP BY country ORDER BY count DESC",
            params,
        )
        countries = [row_to_dict(r) for r in cur.fetchall()]

        cur.execute(
            f"SELECT outcome AS value, count(*) AS count FROM documents "
            f"WHERE outcome IS NOT NULL {type_filter} GROUP BY outcome ORDER BY count DESC",
            params,
        )
        outcomes = [row_to_dict(r) for r in cur.fetchall()]

        cur.execute(
            f"SELECT decision_type AS value, count(*) AS count FROM documents "
            f"WHERE decision_type IS NOT NULL {type_filter} GROUP BY decision_type ORDER BY count DESC",
            params,
        )
        decision_types = [row_to_dict(r) for r in cur.fetchall()]

        doc_filter = type_filter.replace("AND type", "AND d.type")
        cur.execute(
            f"SELECT di.kind, di.value, count(*) AS count FROM document_issue di "
            f"JOIN documents d ON d.doc_id = di.doc_id WHERE 1=1 {doc_filter} "
            f"GROUP BY di.kind, di.value ORDER BY count DESC",
            params,
        )
        issue_rows = [row_to_dict(r) for r in cur.fetchall()]
        substantive_issues = [{"value": r["value"], "count": r["count"]} for r in issue_rows if r["kind"] == "substantive"]
        procedural_issues = [{"value": r["value"], "count": r["count"]} for r in issue_rows if r["kind"] == "procedural"]

        cur.execute(
            f"SELECT da.value, count(*) AS count FROM document_article da "
            f"JOIN documents d ON d.doc_id = da.doc_id WHERE 1=1 {doc_filter} "
            f"GROUP BY da.value ORDER BY count DESC",
            params,
        )
        articles = [row_to_dict(r) for r in cur.fetchall()]

        cur.execute(
            f"SELECT pl.value, count(*) AS count "
            f"FROM paragraph_label pl JOIN paragraphs p ON p.rowid = pl.rowid "
            f"JOIN documents d ON d.doc_id = p.doc_id "
            f"WHERE 1=1 {type_filter.replace('AND type', 'AND d.type')} "
            f"GROUP BY pl.value ORDER BY count DESC",
            params,
        )
        labels = [row_to_dict(r) for r in cur.fetchall()]

        cur.execute(
            f"SELECT year, count(*) AS count FROM documents "
            f"WHERE year IS NOT NULL {type_filter} GROUP BY year ORDER BY year ASC",
            params,
        )
        year_rows = [row_to_dict(r) for r in cur.fetchall()]
        years = {
            "min": year_rows[0]["year"] if year_rows else None,
            "max": year_rows[-1]["year"] if year_rows else None,
            "histogram": year_rows,
        }

    return {
        "treaties": treaties,
        "committees": committees,
        "mandates": mandates,
        "countries": countries,
        "outcomes": outcomes,
        "decisionTypes": decision_types,
        "substantiveIssues": substantive_issues,
        "proceduralIssues": procedural_issues,
        "articles": articles,
        "labels": labels,
        "years": years,
    }


def _scope_clause(scope: str) -> tuple[str, list[Any]]:
    """Return ('AND type IN (?, ?)', [...]) for the documents table."""
    if scope == "all":
        return "", []
    return "AND type = ?", [scope]


# ---------------------------------------------------------------------------
# /api/search — the workhorse.
# ---------------------------------------------------------------------------
@app.get("/api/search")
@limiter.limit("120/minute")
def search(
    request: Request,
    response: Response,
    q: str = Query("", description="Free-text query (FTS5 syntax allowed)"),
    scope: str = Query("all", pattern="^(all|gc|jur|sp)$"),
    body: Optional[str] = Query(
        None,
        description="Treaty body / committee / mandate union — matches when ANY "
        "of documents.treaty, documents.committee, or documents.mandate is in "
        "the comma-separated list. Use this for the frontend's filter chips "
        "where the same value (e.g. 'CRPD') maps to GC committee + JUR treaty.",
    ),
    treaties: Optional[str] = None,
    committees: Optional[str] = None,
    mandates: Optional[str] = None,
    countries: Optional[str] = None,
    outcomes: Optional[str] = None,
    decision_types: Optional[str] = Query(None, description="Pipe-separated juris.ohchr.org decision types (values may contain commas)"),
    substantive_issues: Optional[str] = Query(None, description="Pipe-separated substantive issues (juris.ohchr.org taxonomy); ANY match"),
    procedural_issues: Optional[str] = Query(None, description="Pipe-separated procedural issues; ANY match"),
    articles: Optional[str] = Query(None, description="Pipe-separated cited articles ('Art. 7'); ANY match"),
    labels: Optional[str] = None,
    labels_mode: str = Query(
        "any",
        pattern="^(any|all)$",
        description=(
            "How to combine the values in `labels`. 'any' (default) returns "
            "paragraphs tagged with at least one of them; 'all' returns "
            "paragraphs tagged with every one."
        ),
    ),
    year_from: Optional[int] = Query(None, ge=1900, le=2100),
    year_to: Optional[int] = Query(None, ge=1900, le=2100),
    sort: str = Query("relevance", pattern="^(relevance|date_desc|date_asc)$"),
    footnotes: bool = Query(
        False,
        description=(
            "Include footnote text in the match. Default false (body only). "
            "The FTS MATCH is column-filtered to the paragraph text (plus "
            "footnotes_text when true): the document title and the body name "
            "stay in the index for ranking but never make a paragraph match."
        ),
    ),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    lang: str = LANG_QUERY,
):
    _set_cache(response, "/api/search")
    t0 = time.perf_counter()

    fts_expr = build_fts_query(q) if q else None
    body_list = parse_csv(body)
    treaty_list = parse_csv(treaties)
    committee_list = parse_csv(committees)
    mandate_list = parse_csv(mandates)
    # A leading "|" switches the list to pipe mode: joint communications
    # carry comma-joined respondent States ("Afghanistan,Sweden").
    country_list = ([v.strip() for v in countries[1:].split("|") if v.strip()]
                    if countries and countries.startswith("|") else parse_csv(countries))
    outcome_list = parse_csv(outcomes)
    label_list = parse_csv(labels)
    parse_pipe = lambda s: [v.strip() for v in (s or "").split("|") if v.strip()]
    decision_type_list = parse_pipe(decision_types)
    substantive_issue_list = parse_pipe(substantive_issues)
    procedural_issue_list = parse_pipe(procedural_issues)
    article_list = parse_pipe(articles)

    # Build dynamic SQL. We start with a join over documents so all
    # filter chips work whether or not `q` is set.
    select_cols = SEARCH_SELECT_COLS
    joins = ["JOIN documents d ON d.doc_id = p.doc_id"]
    where: list[str] = []
    params: list[Any] = []
    fts = "paragraphs_fts"
    if lang == "es":
        fts = "paragraphs_fts_es"
        select_cols = (SEARCH_SELECT_COLS.replace("p.section, p.text, ", "")
                       + ", d.name_es, d.name_short_es, " + ES_TEXT_COLS)
        joins.append(ES_JOIN)

    if fts_expr:
        joins.append(f"JOIN {fts} ON {fts}.rowid = p.rowid")
        where.append(f"{fts} MATCH ?")
        # The match is the paragraph's own words. Until 2026-09-08 the title
        # and treaty_committee columns were in the filter, so every paragraph
        # of a report whose TITLE carried the query terms matched ("children
        # AND trafficking" returned all 55 paragraphs of A/72/164, headings
        # included, with nothing to highlight). Footnote search is opt-in:
        # footnotes_text joins the filter only when requested.
        params.append(
            f"{{text footnotes_text}} : ({fts_expr})" if footnotes
            else f"{{text}} : ({fts_expr})"
        )

    if scope != "all":
        where.append("d.type = ?")
        params.append(scope)

    def in_clause(col: str, values: list[str]):
        ph = ",".join("?" for _ in values)
        where.append(f"{col} IN ({ph})")
        params.extend(values)

    # The `body=` union: matches when ANY of treaty/committee/mandate is in
    # the supplied list. The strict per-column slots below stack on TOP
    # of this with AND, so power users can still narrow further if they
    # want to.
    if body_list:
        ph = ",".join("?" for _ in body_list)
        where.append(
            f"(d.treaty IN ({ph}) OR d.committee IN ({ph}) OR d.mandate IN ({ph}))"
        )
        # Same list bound three times for the three IN clauses.
        params.extend(body_list)
        params.extend(body_list)
        params.extend(body_list)

    if treaty_list:    in_clause("d.treaty", treaty_list)
    if committee_list: in_clause("d.committee", committee_list)
    if mandate_list:   in_clause("d.mandate", mandate_list)
    if country_list:   in_clause("d.country", country_list)
    if outcome_list:   in_clause("d.outcome", outcome_list)
    if decision_type_list: in_clause("d.decision_type", decision_type_list)
    # Document-level taxonomies: EXISTS keeps one row per paragraph even when
    # several selected values match the same case.
    for kind, values in (("substantive", substantive_issue_list), ("procedural", procedural_issue_list)):
        if values:
            ph = ",".join("?" for _ in values)
            where.append(f"EXISTS (SELECT 1 FROM document_issue di WHERE di.doc_id = d.doc_id AND di.kind = ? AND di.value IN ({ph}))")
            params.append(kind); params.extend(values)
    if article_list:
        ph = ",".join("?" for _ in article_list)
        where.append(f"EXISTS (SELECT 1 FROM document_article da WHERE da.doc_id = d.doc_id AND da.value IN ({ph}))")
        params.extend(article_list)
    if year_from is not None:
        where.append("d.year >= ?"); params.append(year_from)
    if year_to is not None:
        where.append("d.year <= ?"); params.append(year_to)
    if label_list:
        # Use correlated EXISTS subqueries rather than a JOIN so that
        # paragraphs tagged with multiple matching labels are never
        # counted (or returned) more than once. The old JOIN approach
        # produced N rows per paragraph when N labels matched, causing
        # COUNT(*) and the per-type breakdown to be overcounted.
        if labels_mode == "all":
            # Paragraph must carry EVERY selected label — one EXISTS
            # per value, AND-ed together.
            for value in label_list:
                where.append(
                    "EXISTS (SELECT 1 FROM paragraph_label pl"
                    " WHERE pl.rowid = p.rowid AND pl.value = ?)"
                )
                params.append(value)
        else:
            # ANY mode (default): a single EXISTS with IN(...) — paragraph
            # carries at least one of the selected labels.
            ph = ",".join("?" for _ in label_list)
            where.append(
                f"EXISTS (SELECT 1 FROM paragraph_label pl"
                f" WHERE pl.rowid = p.rowid AND pl.value IN ({ph}))"
            )
            params.extend(label_list)

    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    join_sql = " " + " ".join(joins)

    # Sorting. For relevance we use the FTS5 bm25() function with our
    # column weights; date_desc / date_asc fall back to documents.year.
    if sort == "relevance" and fts_expr:
        order_sql = f" ORDER BY bm25({fts}, {column_weights()}) ASC"
    elif sort == "date_asc":
        order_sql = " ORDER BY d.year ASC, p.idx ASC"
    else:
        order_sql = " ORDER BY d.year DESC, p.idx ASC"

    offset = (page - 1) * page_size

    # Sprint 2 optimisation: collapse count + breakdown into one query
    # (was three separate queries in Sprint 1). Page slice still runs
    # separately because FTS5's bm25() / snippet() auxiliary functions
    # can't share a SELECT with window functions. So 2 FTS scans total
    # instead of 3 — drops the worst-case JUR query from ~900 ms to
    # ~600 ms.
    with db_cursor() as cur:
        # 1) Count + per-scope breakdown — single scan, no bm25/snippet.
        count_sql = (
            f"SELECT count(*) AS total, "
            f"sum(CASE WHEN d.type='gc'  THEN 1 ELSE 0 END) AS gc, "
            f"sum(CASE WHEN d.type='jur' THEN 1 ELSE 0 END) AS jur, "
            f"sum(CASE WHEN d.type='sp'  THEN 1 ELSE 0 END) AS sp "
            f"FROM paragraphs p{join_sql}{where_sql}"
        )
        cur.execute(count_sql, params)
        c = cur.fetchone()
        total = c["total"] or 0
        breakdown = {"gc": c["gc"] or 0, "jur": c["jur"] or 0, "sp": c["sp"] or 0}

        # 2) Page slice. SELECT shape differs depending on whether FTS5
        # is involved (snippet() + bm25() are only valid when MATCH ran).
        if fts_expr:
            page_sql = (
                f"SELECT {select_cols}, "
                f"snippet({fts}, 2, '<mark>', '</mark>', '…', 24) AS snippet, "
                f"bm25({fts}, {column_weights()}) AS score "
                f"FROM paragraphs p{join_sql}{where_sql}{order_sql} LIMIT ? OFFSET ?"
            )
        else:
            page_sql = (
                f"SELECT {select_cols}, NULL AS snippet, NULL AS score "
                f"FROM paragraphs p{join_sql}{where_sql}{order_sql} LIMIT ? OFFSET ?"
            )
        cur.execute(page_sql, params + [page_size, offset])
        rows = [row_to_dict(r) for r in cur.fetchall()]

    # Sprint 2: surface synonym suggestions when the query returned zero
    # hits. Keeps the cost zero on the happy path (lookup is dict-of-strings).
    also_try: list[str] = []
    if total == 0 and q:
        also_try = lookup_synonyms(q)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "query": q,
        "lang": lang,
        "ftsExpr": fts_expr,
        "scope": scope,
        "total": total,
        "page": page,
        "pageSize": page_size,
        "tookMs": elapsed_ms,
        "breakdown": breakdown,
        "hits": rows,
        "alsoTry": also_try,
    }


# ---------------------------------------------------------------------------
# /api/document/{doc_id}
# ---------------------------------------------------------------------------
@app.get("/api/document/{doc_id}")
def get_document(doc_id: str, response: Response, lang: str = LANG_QUERY):
    _set_cache(response, "/api/document")
    with db_cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        d = cur.fetchone()
        if not d:
            # Not an id: another symbol or short name of a document, perhaps of several.
            cur.execute("SELECT d.* FROM document_alias a JOIN documents d ON d.doc_id = a.doc_id "
                        "WHERE a.alias = ? ORDER BY d.doc_id", (doc_id,))
            found = cur.fetchall()
            if not found:
                raise HTTPException(status_code=404, detail=f"Unknown doc_id: {doc_id}")
            if len(found) > 1:
                raise HTTPException(status_code=404, detail="Several documents carry this symbol: " + "; ".join(
                    f"{r['doc_id']} ({r['name_short'] or r['name']})" for r in found))
            d = found[0]
            doc_id = d["doc_id"]
        doc = row_to_dict(d)
        # Hydrate JSON columns
        for k in ("case_labels", "articles_cited"):
            if doc.get(k):
                try: doc[k] = json.loads(doc[k])
                except Exception: pass

        if lang == "es":
            cur.execute(
                f"SELECT p.para_id, p.idx, p.n, {ES_TEXT_COLS}, {ES_FOOTNOTES_COL} "
                f"FROM paragraphs p {ES_JOIN} WHERE p.doc_id = ? ORDER BY p.idx ASC",
                (doc_id,),
            )
        else:
            cur.execute(
                "SELECT para_id, idx, n, section, text, footnotes_json FROM paragraphs WHERE doc_id = ? ORDER BY idx ASC",
                (doc_id,),
            )
        paragraphs = [with_footnotes(row_to_dict(r)) for r in cur.fetchall()]

        cur.execute(
            "SELECT DISTINCT pl.value FROM paragraph_label pl "
            "JOIN paragraphs p ON p.rowid = pl.rowid WHERE p.doc_id = ?",
            (doc_id,),
        )
        labels = [r["value"] for r in cur.fetchall()]

    return {"document": doc, "paragraphs": paragraphs, "labels": labels}


# ---------------------------------------------------------------------------
# /api/paragraph/{para_id}
# ---------------------------------------------------------------------------
@app.get("/api/paragraph/{para_id}")
def get_paragraph(para_id: str, response: Response, lang: str = LANG_QUERY):
    """One paragraph. An old jurisprudence id (positional "<doc_id>-0037" or
    an earlier label) answers with the current paragraph and
    `redirected_from`; one whose record was dropped answers 404 with the
    document's id and `removed: true`."""
    _set_cache(response, "/api/paragraph")
    redirected_from = None
    with db_cursor() as cur:
        cur.execute("SELECT 1 FROM paragraphs WHERE para_id = ?", (para_id,))
        if not cur.fetchone():
            cur.execute("SELECT new_id, doc_id FROM paragraph_redirect WHERE old_id = ?", (para_id,))
            hit = cur.fetchone()
            if hit and hit["new_id"] is None:
                return JSONResponse(status_code=404, content={
                    "detail": f"Paragraph {para_id} was removed: it was not a paragraph of the decision",
                    "doc_id": hit["doc_id"],
                    "removed": True,
                })
            if hit:
                redirected_from, para_id = para_id, hit["new_id"]

        cur.execute(
            "SELECT p.*, d.type, d.treaty, d.committee, d.mandate, d.country, "
            "       d.year, d.communication_year, d.adoption_date, d.signature, "
            "       d.name, d.name_short, d.outcome, d.link, d.name_es, d.name_short_es "
            "FROM paragraphs p JOIN documents d ON d.doc_id = p.doc_id "
            "WHERE p.para_id = ?",
            (para_id,),
        )
        r = cur.fetchone()
        if not r:
            raise HTTPException(status_code=404, detail=f"Unknown para_id: {para_id}")
        para = row_to_dict(r)
        if lang == "es":
            cur.execute("SELECT section, text, footnotes_json FROM paragraphs_es WHERE para_id = ?", (para_id,))
            es = cur.fetchone()
            para["lang"] = "es" if es else "en"
            if es:
                para.update(text=es["text"], footnotes_json=es["footnotes_json"],
                            section=es["section"] or para.get("section"))
        para = with_footnotes(para)

        cur.execute(
            "SELECT value FROM paragraph_label WHERE rowid = (SELECT rowid FROM paragraphs WHERE para_id = ?)",
            (para_id,),
        )
        para["labels"] = [row["value"] for row in cur.fetchall()]
    if redirected_from:
        para["redirected_from"] = redirected_from
    return para


# ---------------------------------------------------------------------------
# /api/browse — catalogue list, no FTS, server-side filters.
# ---------------------------------------------------------------------------
@app.get("/api/browse")
def browse(
    response: Response,
    scope: str = Query("all", pattern="^(all|gc|jur|sp)$"),
    treaty: Optional[str] = None,
    committee: Optional[str] = None,
    country: Optional[str] = None,
    year_from: Optional[int] = Query(None, ge=1900, le=2100),
    year_to: Optional[int] = Query(None, ge=1900, le=2100),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    sort: str = Query("year_desc", pattern="^(year_desc|year_asc|name_asc|signature_asc)$"),
):
    _set_cache(response, "/api/browse")
    where: list[str] = []
    params: list[Any] = []
    if scope != "all":
        where.append("type = ?"); params.append(scope)
    if treaty:    where.append("treaty = ?"); params.append(treaty)
    if committee: where.append("committee = ?"); params.append(committee)
    if country:   where.append("country = ?"); params.append(country)
    if year_from is not None: where.append("year >= ?"); params.append(year_from)
    if year_to   is not None: where.append("year <= ?"); params.append(year_to)
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    order_map = {
        "year_desc": "year DESC, signature ASC",
        "year_asc":  "year ASC, signature ASC",
        "name_asc":  "name_short ASC",
        "signature_asc": "signature ASC",
    }
    order_sql = f" ORDER BY {order_map[sort]}"

    offset = (page - 1) * page_size
    with db_cursor() as cur:
        cur.execute(f"SELECT count(*) AS n FROM documents{where_sql}", params)
        total = cur.fetchone()["n"]
        cur.execute(
            f"SELECT * FROM documents{where_sql}{order_sql} LIMIT ? OFFSET ?",
            params + [page_size, offset],
        )
        docs = [row_to_dict(r) for r in cur.fetchall()]

    return {"total": total, "page": page, "pageSize": page_size, "documents": docs}


# ---------------------------------------------------------------------------
# /api/feedback — minimal write endpoint for the "report a problem" flow.
# Persists to a single jsonl file in the writable mount. Tight rate
# limit (5/hour/IP) because write paths are abuse-prone. The Pydantic
# body model is declared at the top of this file so OpenAPI schema
# resolution doesn't choke on ForwardRef.
# ---------------------------------------------------------------------------
@app.post("/api/feedback")
@limiter.limit("10/hour")
def post_feedback(request: Request, body: FeedbackBody = Body(...)):
    # `Body(...)` is required because slowapi wraps the handler in
    # functools.wraps before FastAPI introspects the signature; without
    # it FastAPI reads `body` as a query parameter and rejects the JSON.
    os.makedirs(FEEDBACK_DIR, exist_ok=True)
    cat_key = body.kind if body.kind in FEEDBACK_CATEGORIES else "other"
    cat_label, cat_slug = FEEDBACK_CATEGORIES[cat_key]
    record = {
        "ts":        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ip":        client_ip(request),
        "agent":     request.headers.get("user-agent", "")[:200],
        "kind":      cat_key,
        "paraId":    body.paraId,
        "docId":     body.docId,
        "signature": body.signature,
        "view":      body.view,
        "url":       body.url,
        "query":     body.query,
        "scope":     body.scope,
        "excerpt":   body.excerpt,
        "message":   body.message,
        "contact":   body.contact,
    }
    try:
        with open(os.path.join(FEEDBACK_DIR, "feedback.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        # Don't leak the host path to the client.
        raise HTTPException(status_code=500, detail="Failed to record feedback.") from exc

    # Best-effort GitHub Issue creation. Failure to file an issue does not
    # fail the whole request — the local jsonl record is the durable
    # store, the GitHub copy is for triage convenience.
    issue_number = None
    issue_url = None
    if GITHUB_TOKEN and GITHUB_REPO:
        issue_number, issue_url = _file_github_issue(record, cat_label, cat_slug)
    return {
        "ok": True,
        "ts": record["ts"],
        "issueNumber": issue_number,
        "issueUrl": issue_url,
    }


def _file_github_issue(record: dict, cat_label: str, cat_slug: str):
    """Create an issue at $GITHUB_FEEDBACK_REPO. Returns (number, url) or
    (None, None) on any failure. We do NOT raise — the user already saw
    their feedback persisted to the durable jsonl log."""
    sig = record.get("signature") or record.get("docId") or "?"
    paraN = ""
    if record.get("paraId"):
        # Pull the trailing 4-digit zero-padded paragraph index off, e.g.
        # "ccpr-c-gc-35-0033" → "¶33".
        m = re.search(r"-(\d+)$", record["paraId"])
        if m:
            paraN = f" ¶{int(m.group(1))}"
    msg = (record.get("message") or "").strip()
    msg_first = (msg.split("\n", 1)[0])[:60] if msg else "(no comment)"
    title = f"[{cat_slug}] {sig}{paraN} — {msg_first}".strip()
    if len(title) > 250:
        title = title[:247] + "…"

    body_md_lines = []
    if msg:
        body_md_lines.append(msg)
        body_md_lines.append("")
    body_md_lines.append("<details><summary>Submission context</summary>")
    body_md_lines.append("")
    body_md_lines.append(f"- **Category:** {cat_label} (`{record['kind']}`)")
    body_md_lines.append(f"- **Document:** `{record.get('signature') or record.get('docId') or '—'}`")
    body_md_lines.append(f"- **Paragraph ID:** `{record.get('paraId') or '—'}`")
    body_md_lines.append(f"- **View:** `{record.get('view') or '—'}`")
    body_md_lines.append(f"- **Scope:** `{record.get('scope') or '—'}`")
    if record.get("query"):
        body_md_lines.append(f"- **Search query at submission:** `{record['query']}`")
    if record.get("url"):
        body_md_lines.append(f"- **URL:** {record['url']}")
    if record.get("excerpt"):
        body_md_lines.append("")
        body_md_lines.append("> " + record["excerpt"].replace("\n", " ")[:400])
    if record.get("contact"):
        body_md_lines.append("")
        body_md_lines.append(f"_Reply-to:_ {record['contact']}")
    body_md_lines.append("")
    body_md_lines.append(f"_Submitted at {record['ts']} UTC_")
    body_md_lines.append("</details>")

    payload = {
        "title": title,
        "body":  "\n".join(body_md_lines),
        "labels": ["feedback", "auto-filed", cat_slug],
    }
    try:
        import urllib.request
        req = urllib.request.Request(
            f"https://api.github.com/repos/{GITHUB_REPO}/issues",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"token {GITHUB_TOKEN}",
                "Accept":        "application/vnd.github+json",
                "User-Agent":    "unhrdb-feedback-bot/1.0",
                "Content-Type":  "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("number"), data.get("html_url")
    except Exception as exc:
        # Log to stderr so VM operator can see it, but don't fail the call.
        sys.stderr.write(f"[feedback] github file failed: {exc}\n")
        return None, None


# Optional dev-mode entry point — production runs uvicorn directly via Docker.
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)
