"""The attendance example from PLAN.md section 5, plus edge cases.

Every case goes through SQLite, so the tables and the date rule are tested together.
"""

from datetime import date

import pytest

from timerag.db import connect, load_known, save_amendments, save_links
from timerag.models import Amendment, Link
from timerag.resolve.date_rule import resolve

RULE = "college/attendance"


def day(text):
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


def test_withdrawn_notice_counts_as_never_issued_once_that_is_published():
    withdrawal = row("W", "2026-04-01", None, relation="withdraw")
    rows, links = [D1, D2, withdrawal], [("D2", "D1"), ("W", "D2")]
    assert ask(rows, links, "2026-03-15", "2026-03-20").value == "80%"
    assert ask(rows, links, "2026-03-15", "2026-04-01").value == "75%"


def test_chain_survives_when_its_middle_notice_is_withdrawn():
    newer = row("N", "2026-03-20", "2026-03-20", "90%")
    withdrawal = row("W", "2026-04-01", None, relation="withdraw")
    links = [("D2", "D1"), ("N", "D2"), ("W", "D2")]
    assert ask([D1, D2, newer, withdrawal], links, "2026-04-15", "2026-04-15").value == "90%"


def test_withdrawing_a_corrected_notice_removes_the_correction_too():
    withdrawal = row("W", "2026-05-01", None, relation="withdraw")
    links = [*LINKS[:2], ("W", "D2")]
    assert ask([D1, D2, D3, withdrawal], links, "2026-05-15", "2026-05-15").value == "75%"


def test_withdrawal_without_a_target_is_not_sure():
    withdrawal = row("W", "2026-04-01", None, relation="withdraw")
    result = ask([D1, D2, withdrawal], [("D2", "D1")], "2026-03-15", "2026-04-15")
    assert result.status == "not_sure" and "W" in result.reason
