"""The attendance example from PLAN.md section 5, plus edge cases.

Every case goes through SQLite, so the tables and the date rule are tested together.
"""

from datetime import date

import pytest

from timerag.db import connect, load_known, save_amendments, save_links
from timerag.models import FROM_THE_START, Amendment, Link
from timerag.resolve.date_rule import resolve

RULE = "college/attendance"


def day(text):
    if text == FROM_THE_START:
        return text
    return date.fromisoformat(text) if text else None


def row(name, published, start, value=None, relation="substitute", **more):
    more = {
        key: day(v) if key in ("in_force_on", "applies_until") else v for key, v in more.items()
    }
    return Amendment(
        amendment_id=name, run_id="test", source_clause_id=f"{name}#1", target_provision_id=RULE,
        relation=relation, new_text=value, published_on=day(published), applies_from=day(start),
        **more,
    )  # fmt: skip


def ask(rows, links, valid_at, known_at, who="undergraduate"):
    db = connect(":memory:")
    save_amendments(db, rows)
    save_links(db, [Link(run_id="test", source_id=a, target_id=b) for a, b in links])
    known, known_links = load_known(db, "test", RULE, day(known_at))
    return resolve(known, known_links, day(valid_at), day(known_at), who)


D1 = row("D1", "2026-01-01", "2026-01-01", "75%", "insert")
D2 = row("D2", "2026-03-01", "2026-03-01", "80%")
D3 = row("D3", "2026-04-01", "2026-02-01", "80%", "correct")
D4 = row("D4", "2026-05-01", "2026-05-01", relation="exempt", scope="research scholar")
ATTENDANCE = [D1, D2, D3, D4]
LINKS = [("D2", "D1"), ("D3", "D2"), ("D4", "D2"), ("D4", "D3")]


@pytest.mark.parametrize(
    ("valid_at", "known_at", "who", "expected"),
    [
        ("2026-01-15", "2026-06-01", "undergraduate", "75%"),
        ("2026-02-15", "2026-02-15", "undergraduate", "75%"),
        ("2026-02-15", "2026-03-15", "undergraduate", "75%"),
        ("2026-02-15", "2026-04-15", "undergraduate", "80%"),
        ("2026-05-15", "2026-05-15", "undergraduate", "80%"),
        ("2026-04-15", "2026-04-15", "research scholar", "80%"),
        ("2026-05-15", "2026-05-15", "research scholar", "exempt"),
    ],
)
def test_attendance_example(valid_at, known_at, who, expected):
    result = ask(ATTENDANCE, LINKS, valid_at, known_at, who)
    assert (result.status, result.value) == ("answer", expected)


def test_first_day_counts_and_end_day_does_not():
    temporary = row("T", "2026-02-01", "2026-03-01", "60%", applies_until="2026-04-01")
    for valid_at, expected in [
        ("2026-02-28", "75%"),
        ("2026-03-01", "60%"),
        ("2026-03-31", "60%"),
        ("2026-04-01", "75%"),
    ]:
        assert ask([D1, temporary], [("T", "D1")], valid_at, "2026-06-01").value == expected


def test_notice_is_known_on_the_day_it_is_published():
    assert ask([D1, D2], [("D2", "D1")], "2026-03-05", "2026-03-01").value == "80%"
    assert ask([D1, D2], [("D2", "D1")], "2026-03-05", "2026-02-28").value == "75%"


def test_later_in_force_date_delays_a_change():
    late = row("L", "2026-02-01", "2026-01-10", "90%", in_force_on="2026-07-01")
    links = [("L", "D1")]
    assert ask([D1, late], links, "2026-01-15", "2026-06-30").value == "75%"
    assert ask([D1, late], links, "2026-01-15", "2026-07-01").value == "90%"


def test_correction_to_a_later_start_removes_the_early_days():
    correction = row("C", "2026-03-10", "2026-04-01", relation="correct")
    rows, links = [D1, D2, correction], [("D2", "D1"), ("C", "D2")]
    assert ask(rows, links, "2026-03-15", "2026-03-05").value == "80%"
    assert ask(rows, links, "2026-03-15", "2026-03-20").value == "75%"
    # The correction only mentions the date, so the value still comes from D2.
    assert ask(rows, links, "2026-04-15", "2026-04-15").value == "80%"


def test_change_to_the_old_version_also_beats_its_correction():
    newer = row("N", "2026-06-01", "2026-06-01", "90%")
    links = [*LINKS[:2], ("N", "D2")]
    assert ask([D1, D2, D3, newer], links, "2026-06-15", "2026-06-15").value == "90%"


def test_no_link_means_not_sure_even_if_one_is_newer():
    result = ask([D1, D2], [], "2026-03-15", "2026-03-15")
    assert (result.status, result.value) == ("not_sure", None)
    assert "D1" in result.reason and "D2" in result.reason


def test_link_loop_is_not_sure():
    result = ask([D1, D2], [("D1", "D2"), ("D2", "D1")], "2026-03-15", "2026-03-15")
    assert result.status == "not_sure" and "loop" in result.reason


def test_correction_without_a_target_is_not_sure():
    lost = row("C", "2026-04-01", "2026-02-01", relation="correct")
    assert ask([D1, lost], [], "2026-02-15", "2026-04-15").status == "not_sure"


def test_unknown_start_date_is_not_sure_unless_it_is_already_beaten():
    unknown = row("U", "2026-02-01", None, "50%")
    assert ask([D1, unknown], [("U", "D1")], "2026-02-15", "2026-02-15").status == "not_sure"
    rows, links = [D1, unknown, D2], [("U", "D1"), ("D2", "U")]
    assert ask(rows, links, "2026-03-15", "2026-03-15").value == "80%"


def test_unknown_publication_date_is_never_used():
    unpublished = row("X", None, "2026-01-01", "10%")
    assert ask([D1, unpublished], [("X", "D1")], "2026-02-15", "2026-06-01").value == "75%"


def test_other_scope_is_ignored():
    assert ask([D4], [], "2026-05-15", "2026-05-15").status == "no_rule"


def test_day_before_any_rule_and_removed_rule_give_no_rule():
    removed = row("R", "2026-02-01", "2026-02-01", relation="omit")
    assert ask([D1], [], "2025-12-31", "2026-06-01").status == "no_rule"
    assert ask([D1, removed], [("R", "D1")], "2026-02-15", "2026-02-15").status == "no_rule"


# --- Withdrawals: the library fine goes from Rs 5 to Rs 10, then the Rs 10 notice is withdrawn.

FINE_5 = row("F5", "2026-01-01", "2026-01-01", "Rs 5", "insert")
FINE_10 = row("F10", "2026-02-01", "2026-02-01", "Rs 10")
FINE_LINKS = [("F10", "F5"), ("W", "F10")]


def withdrawal(applies_from, published="2026-03-01"):
    return row("W", published, applies_from, relation="withdraw")


def fine(applies_from, valid_at, known_at):
    rows = [FINE_5, FINE_10, withdrawal(applies_from)]
    return ask(rows, FINE_LINKS, valid_at, known_at).value


def test_plain_withdrawal_ends_the_notice_on_the_day_it_is_published():
    assert fine("2026-03-01", "2026-01-15", "2026-06-01") == "Rs 5"
    assert fine("2026-03-01", "2026-02-15", "2026-06-01") == "Rs 10"  # the month still counts
    assert fine("2026-03-01", "2026-02-28", "2026-06-01") == "Rs 10"
    assert fine("2026-03-01", "2026-03-01", "2026-06-01") == "Rs 5"


def test_withdrawal_with_its_own_later_date_uses_that_date():
    assert fine("2026-04-01", "2026-03-31", "2026-06-01") == "Rs 10"
    assert fine("2026-04-01", "2026-04-01", "2026-06-01") == "Rs 5"


def test_withdrawal_from_the_start_cancels_every_day_but_only_once_it_is_known():
    assert fine(FROM_THE_START, "2026-02-15", "2026-02-28") == "Rs 10"  # not published yet
    assert fine(FROM_THE_START, "2026-02-15", "2026-03-01") == "Rs 5"
    assert fine(FROM_THE_START, "2026-04-15", "2026-06-01") == "Rs 5"


def test_withdrawal_from_an_earlier_date_cancels_from_that_date_once_known():
    assert fine("2026-02-10", "2026-02-15", "2026-02-28") == "Rs 10"  # not published yet
    assert fine("2026-02-10", "2026-02-15", "2026-03-01") == "Rs 5"
    assert fine("2026-02-10", "2026-02-09", "2026-03-01") == "Rs 10"


def test_withdrawn_notice_is_never_deleted():
    db = connect(":memory:")
    save_amendments(db, [FINE_5, FINE_10, withdrawal(FROM_THE_START)])
    save_links(db, [Link(run_id="test", source_id=a, target_id=b) for a, b in FINE_LINKS])
    rows, links = load_known(db, "test", RULE, day("2026-06-01"))
    resolve(rows, links, day("2026-02-15"), day("2026-06-01"), "undergraduate")
    after, _ = load_known(db, "test", RULE, day("2026-06-01"))
    assert FINE_10 in after and after == rows


def test_withdrawal_cannot_make_a_temporary_notice_last_longer():
    temporary = row("T", "2026-02-01", "2026-02-01", "Rs 2", applies_until="2026-02-20")
    rows = [FINE_5, temporary, withdrawal("2026-03-01")]
    assert ask(rows, [("T", "F5"), ("W", "T")], "2026-02-25", "2026-06-01").value == "Rs 5"


def test_chain_survives_when_its_middle_notice_is_withdrawn():
    newer = row("N", "2026-02-20", "2026-02-20", "Rs 20")
    rows, links = [FINE_5, FINE_10, newer, withdrawal("2026-03-01")], [*FINE_LINKS, ("N", "F10")]
    assert ask(rows, links, "2026-04-15", "2026-04-15").value == "Rs 20"


def test_withdrawing_a_corrected_notice_ends_the_correction_too():
    rows = [D1, D2, D3, withdrawal("2026-05-01", published="2026-05-01")]
    links = [*LINKS[:2], ("W", "D2")]
    assert ask(rows, links, "2026-04-30", "2026-05-15").value == "80%"
    assert ask(rows, links, "2026-05-15", "2026-05-15").value == "75%"


def test_correcting_the_date_of_a_withdrawal_moves_it():
    correction = row("C", "2026-03-10", "2026-04-01", relation="correct")
    rows = [FINE_5, FINE_10, withdrawal("2026-03-01"), correction]
    links = [*FINE_LINKS, ("C", "W")]
    assert ask(rows, links, "2026-03-15", "2026-06-01").value == "Rs 10"
    assert ask(rows, links, "2026-04-15", "2026-06-01").value == "Rs 5"


def test_withdrawal_without_a_target_is_not_sure_from_its_date_on():
    rows, links = [FINE_5, FINE_10, withdrawal("2026-03-01")], [("F10", "F5")]
    result = ask(rows, links, "2026-03-15", "2026-06-01")
    assert result.status == "not_sure" and "W" in result.reason
    # It cannot matter for a day before it takes effect.
    assert ask(rows, links, "2026-02-15", "2026-06-01").value == "Rs 10"


def test_withdrawal_with_an_unknown_date_is_not_sure():
    rows = [FINE_5, FINE_10, withdrawal(None)]
    assert ask(rows, FINE_LINKS, "2026-02-15", "2026-06-01").status == "not_sure"


def test_notice_with_unknown_start_is_out_once_it_is_withdrawn():
    unknown = row("U", "2026-02-01", None, "Rs 10")
    rows, links = [FINE_5, unknown, withdrawal("2026-03-01")], [("U", "F5"), ("W", "U")]
    assert ask(rows, links, "2026-02-15", "2026-06-01").status == "not_sure"
    assert ask(rows, links, "2026-03-15", "2026-06-01").value == "Rs 5"
