"""Splitter tests on made-up documents, so they do not need the real PDFs."""

import pymupdf
import pytest

from timerag.ingest.quotes import clean, hide_quotes, quoted_spans
from timerag.ingest.split import read_pdf, split_lines


def split(text):
    return split_lines("doc", [(1, line) for line in clean(text).splitlines()])


NESTED = """
NOTIFICATION
Delhi, the 5th July, 2022
In exercise of powers, the Board hereby makes the following rules to amend the
Hostel Rules, 2017, namely: -
1. Short title. -(1) These may be called the Amendment Rules.
(2) They shall come into force on the date of their publication.
2. In the said rules, in rule 5, -
(a) in sub-rule (1), -
(i) in clause (b), for the word ―ten‖, the word ―twelve‖ shall be substituted;
(ii) after clause (b), the following clause shall be inserted, namely: -
―(c) a list of -
(i) names; and
(ii) rooms.‖;
(b) sub-rule (3) shall be omitted;
3. In the said rules, rule 9 shall be omitted.
[F. No. 1/2022]
Note: The principal rules were last amended by notification No. 1/2021.
"""


def test_nested_labels_and_quoted_numbering():
    clauses = split(NESTED)
    assert [c.label for c in clauses] == ["1", "2(a)(i)", "2(a)(ii)", "2(b)", "3"]
    assert "(ii) rooms" in clauses[2].text


def test_clause_carries_its_surroundings():
    clause = split(NESTED)[1]
    assert "in rule 5" in clause.context and "in sub-rule (1)" in clause.context
    assert "Hostel Rules" in clause.preamble
    assert "date of their publication" in clause.commencement


def test_footer_is_not_a_clause():
    assert all("last amended" not in c.text for c in split(NESTED))


def test_unnumbered_first_paragraph_is_clause_1():
    clauses = split(
        "Delhi, the 5th July, 2022\nThe Board hereby makes the following change, namely:-\n"
        "(i) for “a”, “b” shall be substituted;\n(ii) for “c”, “d” shall be substituted.\n"
        "2. This shall be deemed to have come into force on the 1st July, 2022.\n"
    )
    assert [c.label for c in clauses] == ["1(i)", "1(ii)", "2"]


def test_list_whose_verb_comes_at_the_end_stays_together():
    clauses = split(
        "Delhi, the 5th July, 2022\nThe Board makes these changes, namely:-\n"
        "1. In the Table, -\n(a) against serial numbers, -\n(I) 1 and 2,\n"
        "(II) 3 and 4,\nfor “x”, “y” shall be substituted;\n(b) entry 5 shall be omitted.\n"
    )
    assert [c.label for c in clauses] == ["1(a)", "1(b)"]


def test_no_list_means_one_clause():
    clauses = split("Delhi, the 5th July, 2022\nThe Board hereby rescinds notification 1/2020.\n")
    assert [c.label for c in clauses] == ["1"]
    assert "rescinds" in clauses[0].text


def test_quotes():
    text = clean("for ‗a ―b‖ c‘ the bank‘s word ―d‖ applies")
    assert [text[start:end] for start, end in quoted_spans(text)] == ["‘a “b” c’", "“d”"]
    assert hide_quotes(text) == "for “” the bank’s word “” applies"


def test_reads_document_details_from_a_pdf(tmp_path):
    path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    lines = ["NOTIFICATION", "No. 07/2023 - Central Tax", "Delhi, the 5th July, 2022", "",
             "The Board hereby makes this change, namely:-",
             "1. Rule 9 shall be omitted."]  # fmt: skip
    pdf.new_page().insert_text((50, 72), lines)
    pdf.save(path)
    document, clauses = read_pdf(path)
    assert document.doc_id == "7-2023-central-tax"
    assert document.published_on.isoformat() == "2022-07-05"
    assert clauses[0].clause_id == "7-2023-central-tax#1"


def test_pdf_without_text_is_an_error(tmp_path):
    path = tmp_path / "scan.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(path)
    with pytest.raises(ValueError, match="no text"):
        read_pdf(path)
