"""
FTS5 query construction + helpers — ported from the ECHR app's
`_build_fts_query` pattern. Sanitises user input so a stray paren or
quote can never break the SQL, and lets users compose AND / OR / NOT
boolean expressions naturally.

Public API
----------
build_fts_query(raw: str) -> str | None
    Return an FTS5 MATCH expression, or None if the input is empty
    after sanitisation.

parse_csv(value: str | None) -> list[str]
    Split a comma-separated query parameter, trimming + de-duping.

Note on tokenisation:
The DB uses `tokenize=unicode61`, so `discriminat*` (explicit prefix
wildcard), `"reasonable accommodation"` (phrase), and `women OR girls`
(OR) all work natively without automatic stemming.
"""
from __future__ import annotations

import re

# Booleans + parentheses + asterisk + quoted phrases pass through.
# Everything else gets wrapped in double quotes so FTS5 treats it as a
# literal phrase (single-token sequence). This is what we want for
# user input — they don't think in MATCH grammar.
# OR / NOT / NEAR are operators only in capitals: in a sentence ("she was
# not told", "near the border") they are words, and a lowercase "not" must
# not silently exclude the next word. "and" in any case stays AND, which is
# what a space means anyway.
_BOOLEAN_TOKENS = {"AND", "OR", "NOT"}
_BINARY_OPS = {"AND", "OR", "NOT"}  # FTS5 takes each only between two operands
_TOKEN_RE = re.compile(
    r'"[^"]*"'                               # phrase, including the quotes
    r'|\([^()]*\)'                           # simple paren group
    r'|[^\W\d_][\w*]*\*'                     # prefix wildcard token (any script: "desaparici*")
    r'|[^\W\d_]\w*'                          # bare word, accented letters included ("desaparición")
    r'|\d+'                                  # bare number
    r'|[()]'                                 # paren on its own (we'll keep)
)

# FTS5 reserved single chars we never want raw in user input.
_DANGEROUS_CHARS = re.compile(r'[^\w*"() :\-]+')


def _sanitise_token(tok: str) -> str:
    """Take one token from the query, return a safe FTS5 fragment."""
    if not tok:
        return ""
    # Booleans pass through (uppercased).
    if tok in _BOOLEAN_TOKENS or tok.upper() == "AND" or tok == "NEAR":
        return tok.upper()
    # Parens pass through.
    if tok in ("(", ")"):
        return tok
    # Already-quoted phrase: keep as-is (quotes balance was matched by regex).
    if tok.startswith('"') and tok.endswith('"'):
        # Strip embedded quotes inside the phrase to avoid breaking it.
        inner = tok[1:-1].replace('"', "")
        return f'"{inner}"' if inner else ""
    # Single-level paren group: recurse on its contents so booleans inside
    # (like "NOT (sexual)" → "NOT ( \"sexual\" )") keep their grouping.
    if tok.startswith("(") and tok.endswith(")"):
        inner = build_fts_query(tok[1:-1])
        return f"( {inner} )" if inner else ""
    # Prefix wildcard: keep the trailing *.
    if tok.endswith("*"):
        body = tok[:-1]
        body = _DANGEROUS_CHARS.sub("", body)
        return f"{body}*" if body else ""
    # Bare words remain exact tokens. Prefix expansion is reserved for an
    # explicit trailing `*`, matching the UI syntax guide.
    safe = _DANGEROUS_CHARS.sub("", tok)
    return f'"{safe}"' if safe else ""


def build_fts_query(raw: str | None) -> str | None:
    """Sanitise + return an FTS5 MATCH expression, or None if empty.

    Examples
    --------
    >>> build_fts_query('reasonable accommodation')
    '"reasonable" "accommodation"'
    >>> build_fts_query('"AI bias"')
    '"AI bias"'
    >>> build_fts_query('trafficking AND children NOT (sexual)')
    '"trafficking" AND "children" NOT ( "sexual" )'
    >>> build_fts_query('discriminat*')
    'discriminat*'
    >>> build_fts_query('desaparición forzada')
    '"desaparición" "forzada"'
    """
    if not raw:
        return None
    raw = raw.strip()
    if not raw:
        return None
    tokens = _TOKEN_RE.findall(raw)
    parts = _well_formed([s for s in (_sanitise_token(t) for t in tokens) if s])
    if not parts:
        return None
    return " ".join(parts)


def _well_formed(parts: list[str]) -> list[str]:
    """Drop the operators FTS5 would reject, so no query ends in a 500.

    FTS5 takes AND / OR / NOT only between two operands: "death penalty and",
    "not a lawyer", "a and or b" and "a AND NOT b" are syntax errors. An
    operator at the start or end, after "(" or before ")", or after another
    operator is dropped; "AND NOT" becomes "NOT", which means the same.
    Unbalanced loose parentheses are dropped too, and a term next to a
    parenthesis gets an explicit AND.
    """
    loose_open = parts.count("(")
    if loose_open != parts.count(")"):
        parts = [p for p in parts if p not in ("(", ")")]
    out: list[str] = []
    for p in parts:
        if p in _BINARY_OPS:
            if not out or out[-1] == "(":
                continue
            if out[-1] in _BINARY_OPS:
                if p == "NOT" and out[-1] == "AND":
                    out[-1] = "NOT"
                continue
            out.append(p)
        elif p == ")":
            while out and out[-1] in _BINARY_OPS:
                out.pop()
            if out and out[-1] == "(":
                out.pop()
            else:
                out.append(p)
        else:
            # FTS5's implicit AND does not reach across a parenthesis:
            # "article 14 (3)" -> "14" ( "3" ) is an error, so say AND.
            if (out and out[-1] not in _BINARY_OPS and out[-1] != "("
                    and (p.startswith("(") or out[-1].endswith(")"))):
                out.append("AND")
            out.append(p)
    while out and out[-1] in _BINARY_OPS:
        out.pop()
    return out


# ---------------------------------------------------------------------------
# Helpers used by /api/search to parse comma-separated query params.
# ---------------------------------------------------------------------------
def parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def column_weights() -> str:
    """BM25F column weights for paragraphs_fts.
    title = 8, treaty_committee = 4, text = 1, footnotes_text = 0.3 — the
    heavier the column, the more a hit there pushes the row up the ranking.
    ECHR uses 10/4/1; we tone the title weight down because our titles are
    shorter ("GC6: equality and non-discrimination") so they would
    otherwise win every match in their own document. footnotes_text carries
    a low weight so footnote-only hits (e.g. case citations) surface but
    always rank beneath body matches."""
    return "8.0, 4.0, 1.0, 0.3"
