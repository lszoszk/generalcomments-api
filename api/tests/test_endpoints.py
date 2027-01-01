"""Happy-path tests for every public endpoint."""
from __future__ import annotations

import pytest


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["paragraphs"] == 5         # fixture has 5 paragraphs
    assert r.headers["cache-control"] == "no-cache"


def test_stats_returns_per_type(client):
    r = client.get("/api/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["totalParagraphs"] == 5
    assert body["byType"]["gc"]["paragraphs"]  == 2
    assert body["byType"]["jur"]["paragraphs"] == 2
    assert body["byType"]["sp"]["paragraphs"]  == 1
    assert "max-age=300" in r.headers["cache-control"]


def test_facets_filtered_by_scope(client):
    r = client.get("/api/facets?scope=jur")
    assert r.status_code == 200
    body = r.json()
    treaties = [t["value"] for t in body["treaties"]]
    assert "CRPD" in treaties
    assert any(c["value"] == "Spain" for c in body["countries"])
    assert any(o["value"] == "violation_found" for o in body["outcomes"])



def test_facets_include_juris_taxonomies(client):
    body = client.get("/api/facets?scope=jur").json()
    assert body["decisionTypes"] == [{"value": "Views", "count": 1}]
    assert body["substantiveIssues"] == [{"value": "Equal recognition before the law", "count": 1}]
    assert body["proceduralIssues"] == [{"value": "Exhaustion of domestic remedies", "count": 1}]
    assert body["articles"] == [{"value": "Art. 12", "count": 1}]
    gc_only = client.get("/api/facets?scope=gc").json()
    assert gc_only["decisionTypes"] == gc_only["articles"] == []


@pytest.mark.parametrize("params", [
    {"decision_types": "Views"},
    {"substantive_issues": "Other issue|Equal recognition before the law"},
    {"procedural_issues": "Exhaustion of domestic remedies"},
    {"articles": "Art. 12"},
    {"countries": "|Spain|Afghanistan,Sweden"},
])
def test_search_juris_filters_match(client, params):
    body = client.get("/api/search", params={"q": "violation", **params}).json()
    assert body["total"] >= 1
    assert {h["doc_id"] for h in body["hits"]} == {"crpd-c-34-d-103-2022"}


@pytest.mark.parametrize("params", [
    {"decision_types": "Inadmissibility decision"},
    # kind matters: a substantive value under procedural_issues does not match
    {"procedural_issues": "Equal recognition before the law"},
    {"articles": "Art. 5"},
])
def test_search_juris_filters_exclude(client, params):
    body = client.get("/api/search", params={"q": "violation", **params}).json()
    assert body["total"] == 0


def test_search_does_not_match_on_title_alone(client):
    """'GC6' appears only in the document title, never in paragraph text."""
    body = client.get("/api/search", params={"q": "GC6"}).json()
    assert body["total"] == 0

def test_search_keyword(client):
    r = client.get("/api/search?q=reasonable+accommodation")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] >= 2
    assert all("<mark>" in (h["snippet"] or "") for h in body["hits"])
    assert body["breakdown"]["gc"] >= 1
    assert body["breakdown"]["jur"] >= 1
    assert all("link" in h for h in body["hits"])


def test_search_boolean(client):
    r = client.get("/api/search?q=reasonable AND accommodation NOT (Spain)")
    body = r.json()
    assert body["ftsExpr"].startswith('"reasonable"')
    assert "( " in body["ftsExpr"]                 # paren group preserved
    # The Spain paragraph should be excluded.
    ids = [h["para_id"] for h in body["hits"]]
    assert "crpd-c-34-d-103-2022:1" not in ids


def test_search_does_not_stem_bare_words(client):
    """Bare `reasoning` is exact; only explicit `reason*` expands it."""
    strict = client.get(
        "/api/search",
        params={"q": '"hold opinions" AND reasoning'},
    ).json()
    assert strict["total"] == 1
    assert [hit["para_id"] for hit in strict["hits"]] == ["a-76-380-0001"]
    assert strict["ftsExpr"].endswith('"reasoning"')

    expanded = client.get(
        "/api/search",
        params={"q": '"hold opinions" AND reason*'},
    ).json()
    assert expanded["total"] == 2


def test_search_scope_filter(client):
    r = client.get("/api/search?q=violation&scope=jur")
    body = r.json()
    assert body["total"] >= 1
    assert body["breakdown"]["gc"] == 0
    assert body["breakdown"]["sp"] == 0
    assert all(h["type"] == "jur" for h in body["hits"])


def test_search_year_filter(client):
    r = client.get("/api/search?q=accommodation&year_from=2018&year_to=2018")
    body = r.json()
    assert body["total"] >= 1
    assert all(h["year"] == 2018 for h in body["hits"])


def test_jurisprudence_year_is_decision_year(client):
    adopted = client.get("/api/search?q=violation&scope=jur&year_from=2024&year_to=2024").json()
    assert adopted["total"] == 1
    assert adopted["hits"][0]["year"] == 2024
    assert adopted["hits"][0]["communication_year"] == 2022

    communication_number_year = client.get(
        "/api/search?q=violation&scope=jur&year_from=2022&year_to=2022"
    ).json()
    assert communication_number_year["total"] == 0


def test_search_body_union_filter(client):
    """body=CRPD should match BOTH the GC doc (committee=CRPD) and the
    JUR doc (treaty=CRPD) — the per-column slots OR'd together. This is
    the bug v19.4 fixes: lumping the value into committees+treaties+
    mandates as separate AND'd IN clauses leaves the JUR row out
    because mandate is NULL."""
    r = client.get("/api/search?q=accommodation&body=CRPD")
    body = r.json()
    # Fixture has: GC ¶1+¶2 (CRPD/committee=CRPD) + JUR ¶1 (CRPD/treaty=CRPD)
    # all mention "accommodation". Total should be ≥ 3.
    assert body["total"] >= 3
    types = {h["type"] for h in body["hits"]}
    assert "gc" in types
    assert "jur" in types


def test_search_body_union_only_one_kind(client):
    """body=Spain hits nothing on treaty/committee/mandate — return zero."""
    r = client.get("/api/search?q=accommodation&body=Spain")
    assert r.json()["total"] == 0


def test_search_labels_any_vs_all(client):
    """labels_mode controls multi-label combination.

    ANY (default): paragraph carries at least one of the values.
    ALL:           paragraph carries every value.
    Total breakdown must satisfy gc + jur + sp == total in both modes,
    and ALL ⊆ ANY so its total is never larger.
    """
    pair = "Women/girls,Children"
    any_body = client.get(f"/api/search?labels={pair}").json()
    all_body = client.get(f"/api/search?labels={pair}&labels_mode=all").json()

    for body in (any_body, all_body):
        bd = body["breakdown"]
        assert bd["gc"] + bd["jur"] + bd["sp"] == body["total"]

    assert all_body["total"] <= any_body["total"]
    # If we only have one label, mode must not matter.
    one_any = client.get("/api/search?labels=Women/girls").json()
    one_all = client.get("/api/search?labels=Women/girls&labels_mode=all").json()
    assert one_any["total"] == one_all["total"]


def test_search_labels_mode_validates(client):
    r = client.get("/api/search?labels=Women/girls&labels_mode=both")
    assert r.status_code == 422


def test_search_synonyms_when_no_hits(client):
    r = client.get("/api/search?q=AI+bias")
    body = r.json()
    assert body["total"] == 0
    assert body["alsoTry"]                         # not empty
    assert "algorithmic discrimination" in body["alsoTry"]


def test_document_full(client):
    r = client.get("/api/document/crpd-c-gc-6")
    assert r.status_code == 200
    body = r.json()
    assert body["document"]["doc_id"] == "crpd-c-gc-6"
    assert len(body["paragraphs"]) == 2
    assert body["paragraphs"][0]["idx"] == 1


def test_document_returns_footnotes(client):
    body = client.get("/api/document/crpd-c-34-d-103-2022").json()
    first, second = body["paragraphs"]
    assert first["footnotes"] == []
    assert second["footnotes"] == [{"n": 3, "text": "See general comment No. 6 (2018), para. 24."}]
    assert "[[fn:3]]" in second["text"]
    assert "footnotes_json" not in second


def test_paragraph_returns_footnotes(client):
    body = client.get("/api/paragraph/crpd-c-34-d-103-2022:2").json()
    assert body["footnotes"][0]["n"] == 3
    assert "footnotes_json" not in body
    assert "redirected_from" not in body


def test_old_paragraph_id_resolves_to_the_current_one(client):
    r = client.get("/api/paragraph/crpd-c-34-d-103-2022-0002")
    assert r.status_code == 200
    body = r.json()
    assert body["para_id"] == "crpd-c-34-d-103-2022:2"
    assert body["redirected_from"] == "crpd-c-34-d-103-2022-0002"
    assert body["text"].startswith("The Committee finds a violation")


def test_removed_paragraph_id_names_its_document(client):
    r = client.get("/api/paragraph/crpd-c-34-d-103-2022:25")
    assert r.status_code == 404
    assert r.json() == {
        "detail": "Paragraph crpd-c-34-d-103-2022:25 was removed: it was not a paragraph of the decision",
        "doc_id": "crpd-c-34-d-103-2022",
        "removed": True,
    }


def test_document_404(client):
    r = client.get("/api/document/does-not-exist")
    assert r.status_code == 404


def test_document_by_another_symbol(client):
    body = client.get("/api/document/crpd-gc6").json()
    assert body["document"]["doc_id"] == "crpd-c-gc-6"
    assert len(body["paragraphs"]) == 2


def test_symbol_shared_by_several_documents_names_them(client):
    r = client.get("/api/document/a-1-1")
    assert r.status_code == 404
    assert r.json()["detail"].startswith("Several documents carry this symbol: crpd-c-34-d-103-2022 (")
    assert "; crpd-c-gc-6 (" in r.json()["detail"]


def test_paragraph_lookup(client):
    r = client.get("/api/paragraph/crpd-c-gc-6-0002")
    assert r.status_code == 200
    body = r.json()
    assert body["doc_id"] == "crpd-c-gc-6"
    assert body["text"].startswith("Discrimination")


def test_browse_by_scope(client):
    r = client.get("/api/browse?scope=gc")
    body = r.json()
    assert body["total"] == 1
    assert body["documents"][0]["doc_id"] == "crpd-c-gc-6"


def test_feedback_writes(client, tmp_path, monkeypatch):
    r = client.post(
        "/api/feedback",
        json={"kind": "wrong-text", "message": "Cite button missing on mobile"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    # v19.14: response carries github issueNumber+issueUrl when the env
    # token is configured. In tests no token → both are None.
    assert "issueNumber" in body
    assert "issueUrl" in body


def test_feedback_accepts_paragraph_only(client):
    # v19.14: comment is optional; a paragraph-scoped report with just a
    # category is enough signal for the curator to investigate.
    r = client.post(
        "/api/feedback",
        json={
            "kind": "wrong-fn",
            "paraId": "ccpr-c-gc-35-0033",
            "docId":  "ccpr-c-gc-35",
            "signature": "CCPR/C/GC/35",
        },
    )
    assert r.status_code == 200


def test_feedback_validates(client):
    # message too long is rejected
    r = client.post("/api/feedback", json={"kind": "other", "message": "x" * 2001})
    assert r.status_code == 422


def test_feedback_unknown_category_buckets_other(client):
    # Categories outside the v19.14 set fall back to "other" silently.
    r = client.post("/api/feedback", json={"kind": "made-up-cat"})
    assert r.status_code == 200


# ---------------------------------------------------------------------------
# lang=es — official Spanish text of General Comment paragraphs
# ---------------------------------------------------------------------------
def test_search_es_matches_spanish_text_accent_insensitively(client):
    r = client.get("/api/search", params={"q": "discriminacion multiple", "lang": "es"}).json()
    assert r["lang"] == "es" and r["total"] == 1
    hit = r["hits"][0]
    assert hit["para_id"] == "crpd-c-gc-6-0002" and hit["lang"] == "es"
    assert hit["text"].startswith("La discriminación") and "<mark>" in hit["snippet"]
    assert hit["name_short_es"] == "OG6: Igualdad y no discriminación"


def test_search_keeps_accented_words_whole(client):
    # "discriminación" used to split into "discriminaci" + "n" (ASCII-only tokenizer).
    r = client.get("/api/search", params={"q": "discriminación múltiple", "lang": "es"}).json()
    assert r["ftsExpr"] == '"discriminación" "múltiple"' and r["total"] == 1
    assert client.get("/api/search", params={"q": "discriminaci*", "lang": "es"}).json()["total"] == 1


def test_search_es_does_not_match_english_words(client):
    assert client.get("/api/search", params={"q": "accommodation", "lang": "es"}).json()["total"] == 0


def test_search_default_stays_english(client):
    r = client.get("/api/search", params={"q": "reasonable accommodation"}).json()
    assert r["total"] >= 1 and all("lang" not in h for h in r["hits"])


def test_search_es_without_query_falls_back_to_english(client):
    r = client.get("/api/search", params={"scope": "gc", "lang": "es"}).json()
    by_id = {h["para_id"]: h for h in r["hits"]}
    assert by_id["crpd-c-gc-6-0002"]["lang"] == "es"
    assert by_id["crpd-c-gc-6-0001"]["lang"] == "en"
    assert by_id["crpd-c-gc-6-0001"]["text"].startswith("Reasonable accommodation")


def test_document_es_mixes_languages_and_keeps_notes_with_their_text(client):
    r = client.get("/api/document/crpd-c-gc-6", params={"lang": "es"}).json()
    p1, p2 = r["paragraphs"]
    assert (p1["lang"], p2["lang"]) == ("en", "es")
    assert p2["footnotes"] == [{"n": 7, "text": "Véase el artículo 2 de la Convención."}]
    assert r["document"]["name_short_es"] == "OG6: Igualdad y no discriminación"


def test_paragraph_es(client):
    r = client.get("/api/paragraph/crpd-c-gc-6-0002", params={"lang": "es"}).json()
    assert r["lang"] == "es" and r["text"].startswith("La discriminación")
    assert r["footnotes"][0]["n"] == 7 and r["name_es"].startswith("Observación general")
    jur = client.get("/api/paragraph/crpd-c-34-d-103-2022:2", params={"lang": "es"}).json()
    assert jur["lang"] == "en" and jur["footnotes"][0]["n"] == 3


def test_lang_validates(client):
    assert client.get("/api/search", params={"q": "x", "lang": "fr"}).status_code == 422
