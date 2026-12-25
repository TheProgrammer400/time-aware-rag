"""Scoring tests on made-up rows. These are not gold labels."""

from datetime import date

from timerag.evaluate.compare import match_rows, score
from timerag.models import Amendment


def row(clause="d#1", target="law/rule-1", run="regex", **fields):
    values = {"relation": "omit", "applies_from": date(2023, 1, 1)} | fields
    return Amendment(
        amendment_id="x", run_id=run, source_clause_id=clause, target_provision_id=target, **values
    )


def test_rows_match_by_clause_then_target():
    gold = [row(target="law/rule-1"), row(target="law/rule-2")]
    predicted = [row(target="law/rule-2"), row(target="law/rule-1")]
    pairs, missed, extra = match_rows(gold, predicted)
    assert [(g.target_provision_id, p.target_provision_id) for g, p in pairs] == [
        ("law/rule-1", "law/rule-1"),
        ("law/rule-2", "law/rule-2"),
    ]
    assert (missed, extra) == ([], [])


def test_wrong_target_in_same_clause_is_a_wrong_field_not_a_miss():
    result = score([row(target="law/rule-1")], [row(target="law/rule-9")])
    assert (result["missed"], result["extra"]) == (0, 0)
    assert result["fields"]["target_provision_id"]["matched_correct"] == 0
    assert result["fields"]["relation"]["matched_correct"] == 1


def test_missed_and_extra_rows():
    result = score([row("d#1"), row("d#2")], [row("d#1"), row("d#3")])
    assert (result["gold_rows"], result["matched"]) == (2, 1)
    assert (result["missed"], result["extra"]) == (1, 1)


def test_null_answers_do_not_hide_a_field_that_is_never_found():
    gold = [row("d#1"), row("d#2", applies_until=date(2024, 1, 1))]
    field = score(gold, [row("d#1"), row("d#2")])["fields"]["applies_until"]
    assert (field["matched_correct"], field["matched_total"]) == (1, 2)
    assert (field["stated_correct"], field["stated_total"]) == (0, 1)


def test_text_ignores_spacing_and_case_but_not_words():
    def correct(a, b):
        return score([row(new_text=a)], [row(new_text=b)])["fields"]["new_text"]["matched_correct"]

    assert correct("Ten  days", "“ten\ndays”;") == 1
    assert correct("ten days", "twelve days") == 0
