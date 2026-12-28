"""Up to 3 possible histories. The library fine again: Rs 5, Rs 10, Rs 15, then a withdrawal."""

from datetime import date
from itertools import product
from math import prod

import pytest

from timerag.db import connect, save_amendments
from timerag.extract.links import weigh_all
from timerag.models import FROM_THE_START, Amendment, LinkChoice
from timerag.resolve.possible_histories import likely_histories, many_histories

JAN, FEB, MAR, APR = (date(2026, month, 1) for month in (1, 2, 3, 4))


def amendment(name, published, value, relation="substitute", start=None):
    return Amendment(amendment_id=name, run_id="r", source_clause_id=f"{name}#1",
                     target_provision_id="fine", relation=relation, new_text=value,
                     published_on=published, applies_from=start or published)  # fmt: skip


def choice(source, target, group, basis):
    return LinkChoice(run_id="r", source_id=source, target_id=target, group=group, basis=basis)


ROWS = [
    amendment("F5", JAN, "Rs 5", "insert"),
    amendment("F10", FEB, "Rs 10"),
    amendment("F15", MAR, "Rs 15"),
    amendment("W", APR, None, "withdraw", FROM_THE_START),  # does not say which notice
]
CHOICES = [
    choice("F5", None, "change", "first"),
    choice("F10", "F5", "change", "named"),
    choice("F15", "F10", "change", "named"),
    choice("W", "F10", "withdrawal", "older"),
    choice("W", "F15", "withdrawal", "latest"),
]
TABLE = {"change|first": 1, "change|named": 1, "withdrawal|older": 0.4, "withdrawal|latest": 0.6}


def ask(valid_at, known_at, max_disagreement=0.3, rows=ROWS, choices=CHOICES, table=TABLE):
    db = connect(":memory:")
    save_amendments(db, rows)
    weighed = weigh_all(choices, table)
    return many_histories(
        db, weighed, "r", "fine", valid_at, known_at, "anyone", max_disagreement
    )  # fmt: skip


def test_not_sure_when_the_histories_disagree():
    result, agreement = ask(date(2026, 4, 15), APR)
    assert result.status == "not_sure"
    assert "Rs 10 (60%)" in result.reason and "Rs 15 (40%)" in result.reason
    assert agreement == pytest.approx(0.6)


def test_it_answers_when_the_unclear_link_does_not_matter():
    # Whichever notice was withdrawn, January was always Rs 5.
    result, agreement = ask(date(2026, 1, 15), APR)
    assert (result.value, result.amendment_id) == ("Rs 5", "F5")
    assert agreement == pytest.approx(1)


def test_a_later_unclear_notice_is_not_used_before_it_was_published():
    result, agreement = ask(date(2026, 3, 15), date(2026, 3, 20))
    assert (result.value, agreement) == ("Rs 15", pytest.approx(1))


def test_the_limit_decides_how_much_disagreement_is_allowed():
    day = date(2026, 4, 15)
    assert ask(day, APR, max_disagreement=0.5)[0].value == "Rs 10"
    assert ask(day, APR, max_disagreement=1.0)[0].value == "Rs 10"
    assert ask(day, APR, max_disagreement=0.4)[0].status == "not_sure"  # must be BELOW the limit


def test_the_same_value_from_two_notices_counts_as_disagreeing():
    rows = [row.model_copy(update={"new_text": "Rs 10"}) if row.amendment_id == "F15" else row
            for row in ROWS]  # fmt: skip
    assert ask(date(2026, 4, 15), APR, rows=rows)[0].status == "not_sure"


def test_a_history_that_cannot_decide_counts_as_disagreeing():
    # "No link" leaves the withdrawal hanging, so that history is itself "not sure".
    choices = [*CHOICES[:3], choice("W", "F15", "withdrawal", "latest"),
               choice("W", None, "withdrawal", "no link")]  # fmt: skip
    table = {**TABLE, "withdrawal|no link": 0.4}
    result, agreement = ask(date(2026, 4, 15), APR, choices=choices, table=table)
    assert result.status == "not_sure" and "no clear rule (40%)" in result.reason
    assert agreement == pytest.approx(0.6)


def test_when_no_history_can_decide_its_own_reason_is_given():
    choices = [*CHOICES[:3], choice("W", None, "withdrawal", "no link")]
    result, _ = ask(date(2026, 4, 15), APR, choices=choices,
                    table={**TABLE, "withdrawal|no link": 1})  # fmt: skip
    assert result.status == "not_sure" and "unclear which notice" in result.reason


def test_histories_that_were_not_kept_count_as_disagreeing():
    # Five equally likely links for a notice that starts later, so all of them say Rs 5 today.
    # Only 3 are worked out: they agree, but they hold just 60% of the probability.
    first = amendment("F5", JAN, "Rs 5", "insert")
    later = amendment("L", FEB, "Rs 9", start=date(2027, 1, 1))
    options = [choice("L", f"old{number}", "change", "older") for number in range(5)]
    rows, choices = [first, later], [CHOICES[0], *options]
    table = {"change|first": 1, "change|older": 0.2}
    result, agreement = ask(MAR, MAR, 0.3, rows, choices, table)
    assert agreement == pytest.approx(0.6)
    assert result.status == "not_sure" and "not worked out (40%)" in result.reason
    assert ask(MAR, MAR, 0.5, rows, choices, table)[0].value == "Rs 5"


def test_the_three_most_likely_histories_are_kept():
    """Compared with the slow way: list every combination and sort."""
    shares = {"A": [0.5, 0.3, 0.2], "B": [0.7, 0.3], "C": [0.45, 0.35, 0.2]}
    weighed = {
        source: [
            choice(source, f"{source}{number}", "change", "older").model_copy(
                update={"confidence": share}
            )
            for number, share in enumerate(parts)
        ]
        for source, parts in shares.items()
    }
    slow = sorted((prod(parts) for parts in product(*shares.values())), reverse=True)[:3]
    histories = likely_histories(list(shares), weighed)
    assert [history.probability for history in histories] == pytest.approx(slow)
    assert [link.target_id for link in histories[0].links] == ["A0", "B0", "C0"]


def test_a_rule_with_one_notice_has_one_history():
    histories = likely_histories(["F5"], weigh_all(CHOICES, TABLE))
    assert len(histories) == 1 and histories[0].links == []
    assert histories[0].probability == 1
