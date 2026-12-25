from datetime import date

from timerag.extract.regex_extractor import extract
from timerag.models import Clause

PUBLISHED = date(2023, 7, 17)


def make_clause(text, commencement=None):
    return Clause(
        clause_id="d#1", doc_id="d", label="1", page=1, text=text, commencement=commencement,
        preamble="hereby makes rules to amend the Student Hostel Rules, 2017, namely:-",
    )  # fmt: skip


def test_substitution_with_retroactive_commencement():
    clause = make_clause(
        "in rule 5, for the word “ten” the word “twelve” shall be substituted;",
        "2. This shall be deemed to have come into force from the 30th day of June, 2023.",
    )
    [row] = extract(clause, PUBLISHED)
    assert (row.relation, row.new_text) == ("substitute", "twelve")
    assert row.target_provision_id == "sh-rules/rule-5"
    assert (row.in_force_on, row.applies_from) == (None, date(2023, 6, 30))


def test_date_in_the_clause_beats_the_commencement_clause():
    clause = make_clause(
        "rule 95A shall be deemed to have been omitted with effect from the 1st July, 2019;",
        "They shall come into force on the date of their publication.",
    )
    [row] = extract(clause, PUBLISHED)
    assert (row.relation, row.new_text, row.applies_from) == ("omit", None, date(2019, 7, 1))


def test_dates_and_verbs_inside_quotes_are_ignored():
    text = "for “2018”, read “2018, with effect from the 1st day of October, 2022, as inserted”."
    [row] = extract(make_clause(text), PUBLISHED)
    assert row.relation == "correct"
    assert row.applies_from is None


def test_commencement_clause_gives_no_amendment():
    assert extract(make_clause("2. This shall come into force on 1st July, 2023."), PUBLISHED) == []


def test_evidence_is_an_exact_part_of_the_clause():
    clause = make_clause("after rule 5, the following rule shall be inserted: “6. New rule.”")
    [row] = extract(clause, PUBLISHED)
    assert row.evidence_quote in clause.text
