"""build_fts_query must never hand FTS5 an expression it rejects (that was a 500)."""
import sqlite3

import pytest

from ranking import build_fts_query

_DB = sqlite3.connect(":memory:")
_DB.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
_DB.execute("INSERT INTO t VALUES ('death penalty and torture'), ('women and girls')")


def _valid(expr):
    _DB.execute("SELECT count(*) FROM t WHERE t MATCH ?", (expr,)).fetchone()


@pytest.mark.parametrize("raw", [
    "death penalty and",
    "and death penalty",
    "not a lawyer",
    "she had no access to a lawyer and there was no prosecutor",
    "cannot be construed as not",
    "a and or b",
    "a AND NOT b",
    "a OR NOT b",
    "a NOT NOT b",
    "(and death)",
    "(death or)",
    "children (",
    ") torture",
    "near the border",
    "AND",
    "or not and",
    "article 14 (3) of the Covenant",
    "the Committee’s (e)), that another",
    "(a) torture (b) ill-treatment",
])
def test_every_query_is_valid_fts5(raw):
    expr = build_fts_query(raw)
    if expr is not None:
        _valid(expr)


def test_operators_between_operands_are_kept():
    assert build_fts_query("women OR girls") == '"women" OR "girls"'
    assert build_fts_query("trafficking AND children NOT (sexual)") == '"trafficking" AND "children" NOT ( "sexual" )'


def test_dangling_operators_are_dropped():
    assert build_fts_query("death penalty and") == '"death" "penalty"'
    assert build_fts_query("NOT a lawyer") == '"a" "lawyer"'
    assert build_fts_query("a AND NOT b") == '"a" NOT "b"'


def test_lowercase_or_and_not_are_words():
    assert build_fts_query("women or girls") == '"women" "or" "girls"'
    assert build_fts_query("she was not told") == '"she" "was" "not" "told"'
    assert build_fts_query("torture and ill-treatment") == '"torture" AND "ill" "treatment"'


def test_term_next_to_a_group_gets_an_explicit_and():
    assert build_fts_query("article 14 (3)") == '"article" "14" AND ( "3" )'


def test_lowercase_near_is_a_word():
    assert build_fts_query("near the border") == '"near" "the" "border"'
    assert build_fts_query("only operators: AND OR NOT") == '"only" "operators"'
