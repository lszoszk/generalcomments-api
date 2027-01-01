from __future__ import annotations

import json
import sqlite3

from build_db import SCHEMA, build, document_aliases, insert_document, insert_paragraph, redirect_doc_id


def test_footnotes_are_stored_for_display():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    insert_document(conn.cursor(), {"docId": "x", "type": "jur", "name": "X"})
    insert_paragraph(
        conn.cursor(),
        {"id": "x-0001", "docId": "x", "idx": 1, "n": "8.2", "text": "Body.[[fn:8]]",
         "footnotes": [{"n": 8, "text": "See general comment No. 16 (1988), para. 4."}]},
        {"docId": "x", "name": "X"},
    )
    stored, flat = conn.execute("SELECT footnotes_json, footnotes_text FROM paragraphs").fetchone()
    assert json.loads(stored) == [{"n": 8, "text": "See general comment No. 16 (1988), para. 4."}]
    assert flat == "See general comment No. 16 (1988), para. 4."


def test_jurisprudence_insert_uses_adoption_year():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    insert_document(
        conn.cursor(),
        {
            "docId": "crpd-c-31-d-94-2021",
            "type": "jur",
            "signature": "CRPD/C/31/D/94/2021",
            "year": 2021,
            "communicationYear": 2021,
            "adoptionYear": 2024,
            "adoptionDate": "29 August 2024",
        },
    )

    row = conn.execute(
        "SELECT year, communication_year, adoption_date FROM documents"
    ).fetchone()
    assert row == (2024, 2021, "29 August 2024")


def test_ohchr_juris_date_overrides_bad_extracted_date():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    insert_document(
        conn.cursor(),
        {
            "docId": "ccpr-c-139-d-2933-2017",
            "type": "jur",
            "year": 2017,
            "communicationYear": 2017,
            "adoptionYear": 2027,
            "adoptionDate": "31 Oct 2027",
            "jurisDecisionDate": "31 Oct 2023",
        },
    )

    row = conn.execute(
        "SELECT year, communication_year, adoption_date FROM documents"
    ).fetchone()
    assert row == (2023, 2017, "31 Oct 2023")


def test_future_adoption_year_falls_back_to_plausible_full_date():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    insert_document(
        conn.cursor(),
        {
            "docId": "ccpr-c-140-d-3011-2018",
            "type": "jur",
            "year": 2018,
            "communicationYear": 2018,
            "adoptionYear": 2029,
            "adoptionDate": "18 March 2024",
        },
    )

    row = conn.execute(
        "SELECT year, communication_year, adoption_date FROM documents"
    ).fetchone()
    assert row == (2024, 2018, "18 March 2024")


def test_build_reads_special_procedures_shards(tmp_path):
    src = tmp_path / "docs"
    shards = src / "sp" / "shards"
    shards.mkdir(parents=True)
    (src / "documents.json").write_text(
        json.dumps(
            [
                {
                    "docId": "a-73-348",
                    "type": "sp",
                    "name": "Artificial intelligence and freedom of opinion",
                    "nameShort": "Artificial intelligence",
                    "signature": "A/73/348",
                    "paragraphCount": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    (src / "corpus.json").write_text("[]", encoding="utf-8")
    (shards / "sp_SR_Freedom_of_Expression.json").write_text(
        json.dumps(
            [
                {
                    "id": "a-73-348-0023",
                    "docId": "a-73-348",
                    "idx": 23,
                    "n": 23,
                    "text": "The right to form an opinion includes reasoning.",
                    "type": "sp",
                }
            ]
        ),
        encoding="utf-8",
    )

    out_db = tmp_path / "unhrdb.sqlite3"
    counts = build(src, out_db)
    assert counts["paragraphs"] == 1
    with sqlite3.connect(out_db) as conn:
        assert conn.execute("SELECT count(*) FROM paragraphs").fetchone()[0] == 1


def test_jurisprudence_taxonomies_become_filter_rows():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    doc = {
        "docId": "crpd-c-31-d-94-2021",
        "type": "jur",
        "year": 2024,
        "jurisDecisionType": "Views",
        "jurisSubstantiveIssues": ["Equal recognition before the law", ""],
        "jurisProceduralIssues": ["Exhaustion of domestic remedies"],
        "articlesCited": ["Art. 12", "Art. 13"],
    }
    insert_document(conn.cursor(), doc)
    # Re-inserting the same document replaces its rows rather than doubling them.
    insert_document(conn.cursor(), doc)

    assert conn.execute("SELECT decision_type FROM documents").fetchone() == ("Views",)
    assert conn.execute(
        "SELECT kind, value FROM document_issue ORDER BY kind"
    ).fetchall() == [
        ("procedural", "Exhaustion of domestic remedies"),
        ("substantive", "Equal recognition before the law"),
    ]
    assert conn.execute(
        "SELECT value FROM document_article ORDER BY value"
    ).fetchall() == [("Art. 12",), ("Art. 13",)]


def test_joint_communication_numbers_are_kept_in_order():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    doc = {"docId": "ccpr-c-130-d-2572-2015", "type": "jur", "signature": "CCPR/C/130/D/2572/2015",
           "communicationNumbers": ["2572/2015", "2573/2015"]}
    insert_document(conn.cursor(), doc)
    insert_document(conn.cursor(), doc)  # a second insert replaces the list
    insert_document(conn.cursor(), {"docId": "ccpr-c-gc-36", "type": "gc"})
    assert conn.execute("SELECT doc_id, value FROM document_communication ORDER BY rowid").fetchall() == [
        ("ccpr-c-130-d-2572-2015", "2572/2015"), ("ccpr-c-130-d-2572-2015", "2573/2015")]


def test_redirect_doc_id():
    assert redirect_doc_id("ccpr-c-50-d-488-1992-0037", "ccpr-c-50-d-488-1992:8.3") == "ccpr-c-50-d-488-1992"
    assert redirect_doc_id("ccpr-c-50-d-488-1992:25", None) == "ccpr-c-50-d-488-1992"
    assert redirect_doc_id("ccpr-c-50-d-488-1992-0001", None) == "ccpr-c-50-d-488-1992"


def test_pdf_footnote_marks_are_kept():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    insert_document(conn.cursor(), {"docId": "x", "type": "jur", "name": "X"})
    insert_paragraph(
        conn.cursor(),
        {"id": "x:9", "docId": "x", "idx": 1, "n": "9", "text": "Body.",
         "footnotes": [{"n": 1, "text": "An opposition movement.", "mark": "a/", "anchored": False}]},
        {"docId": "x", "name": "X"},
    )
    stored = conn.execute("SELECT footnotes_json FROM paragraphs").fetchone()[0]
    assert json.loads(stored) == [{"n": 1, "text": "An opposition movement.", "mark": "a/", "anchored": False}]


def test_document_aliases():
    jur = {"type": "jur", "docId": "ccpr-c-120-d-2326-2014", "signature": "CCPR/C/120/D/2362/2014",
           "alternativeIds": ["ccpr-c-120-d-2326-2014-old"]}
    assert document_aliases(jur) == {"ccpr-c-120-d-2362-2014", "ccpr-c-120-d-2326-2014-old"}

    joint = {"type": "jur", "signature": "CAT/C/24/D/130&131/1999", "communicationNumbers": ["130&131/1999"]}
    assert {"cat-c-24-d-130-1999", "cat-c-24-d-131-1999"} <= document_aliases(joint)
    joint = {"type": "jur", "signature": "CRC/C/86/D/57/2018-CRC/C/86/D/58/2018",
             "communicationNumbers": ["57/2018", "CRC/C/86/D/58/2018"]}
    assert {"crc-c-86-d-57-2018", "crc-c-86-d-58-2018"} <= document_aliases(joint)

    revised = {"type": "gc", "committee": "CRC", "signature": "CRC/C/GC/7/Rev.1", "nameShort": "GC7: Early childhood"}
    assert {"crc-c-gc-7", "crc-c-gc-7-rev-1", "crc-gc7", "crc-general-comment-no-7"} <= document_aliases(revised)
    two = {"type": "gc", "committee": "CRC", "signature": "CRC/C/GC/22, CMW/C/GC/3", "nameShort": "GC22: Migration"}
    assert {"crc-c-gc-22", "cmw-c-gc-3", "crc-gc22", "cmw-gc3"} <= document_aliases(two)
    assert "crc-gc3" not in document_aliases(two)
    old = {"type": "gc", "committee": "CCPR", "signature": "HRI/GEN/1/Rev.9 (Vol. I) p. 181", "nameShort": "GC10: article 19"}
    assert {"ccpr-gc10", "iccpr-gc10"} <= document_aliases(old)
    addendum = {"type": "gc", "committee": "CEDAW", "signature": "CEDAW/C/GC/30/Add.1", "nameShort": "CEDAW GR30/Add.1: Women"}
    assert document_aliases(addendum) == {"cedaw-c-gc-30-add-1"}


def test_build_skips_an_alias_that_is_another_documents_id(tmp_path):
    (tmp_path / "jur").mkdir()
    (tmp_path / "documents.json").write_text("[]")
    (tmp_path / "corpus.json").write_text("[]")
    (tmp_path / "jur" / "documents.json").write_text(json.dumps([
        {"docId": "ccpr-c-91-d-1385-2005", "signature": "CCPR/C/91/D/1385/2005"},
        {"docId": "ccpr-c-91-d-1385-2005-corr-1", "signature": "CCPR/C/91/D/1385/2005/Corr.1"},
        {"docId": "ccpr-c-9-d-1-2000-rev-1", "signature": "CCPR/C/9/D/1/2000/Rev.1"}]))
    build(tmp_path, tmp_path / "x.sqlite3")
    rows = sqlite3.connect(tmp_path / "x.sqlite3").execute("SELECT alias, doc_id FROM document_alias").fetchall()
    assert rows == [("ccpr-c-9-d-1-2000", "ccpr-c-9-d-1-2000-rev-1")]
