"""Step 6: the intervals, the link variants and the "test only once" lock. No Ollama needed."""

import pytest

from timerag.evaluate.bootstrap import both_right, difference, draw_families, interval, right, wrong
from timerag.evaluate.experiments import (
    always_the_latest,
    check_test_is_unused,
    score_cell,
    true_choices,
)
from timerag.models import Link, LinkChoice


def row(family, is_right, pair="p", kind="changed", status="answer"):
    return {"family_id": family, "right_notice": is_right, "pair_id": f"{family}-{pair}",
            "pair_kind": kind, "status": status, "link_matters": False, "leak": False}  # fmt: skip


MIXED = [row(f"f{n}", n % 2 == 0) for n in range(10)]


def test_counts():
    rows = [row("a", True), row("a", False), row("b", True), row("b", True),
            row("b", False, "x", "exempt"), row("c", False, "y", status="not_sure")]  # fmt: skip
    assert right(rows) == (3, 6)
    assert wrong(rows) == (2, 5)  # "not sure" is not a wrong answer
    assert both_right(rows) == (1, 3)  # exempt pairs are left out


def test_families_are_drawn_whole_and_the_same_way_every_time():
    draws = draw_families(["a", "b", "c"], seed=1, times=50)
    assert draws == draw_families(["a", "b", "c"], seed=1, times=50)
    assert len(draws) == 50 and all(len(draw) == 3 for draw in draws)
    assert any(len(set(draw)) < 3 for draw in draws)  # a family can be drawn twice


def test_the_interval_is_around_the_score():
    draws = draw_families([row["family_id"] for row in MIXED], seed=1)
    low, high = interval(MIXED, right, draws)
    assert 0 < low < 0.5 < high < 1


def test_no_spread_when_all_families_are_alike():
    rows = [row(name, is_right) for name in "abc" for is_right in (True, False)]
    assert interval(rows, right, draw_families(list("abc"), seed=1)) == (0.5, 0.5)


def test_a_method_that_never_answers_has_no_error_rate():
    rows = [row(name, False, status="not_sure") for name in "abc"]
    low, high = interval(rows, wrong, draw_families(list("abc"), seed=1))
    assert (low, high) == (None, None)
    count, total = wrong(rows)
    assert score_cell({"count": count, "total": total, "low": low, "high": high}) == "n/a"


def test_a_difference_compares_both_methods_on_the_same_families():
    draws = draw_families([row["family_id"] for row in MIXED], seed=1)
    assert difference(MIXED, MIXED, right, draws) == (0, 0, 0)
    better = [{**row, "right_notice": True} for row in MIXED]
    middle, low, high = difference(better, MIXED, right, draws)
    assert middle == 0.5 and 0 < low < high


def choice(source, target, basis="older"):
    return LinkChoice(run_id="r", source_id=source, target_id=target, group="change", basis=basis)


CHOICES = [choice("B", "A"), choice("B", None), choice("C", "A"), choice("C", "B"),
           choice("C", None), choice("A", None, "first")]  # fmt: skip


def test_true_links_replace_every_guess():
    links = [Link(run_id="truth", source_id="B", target_id="A"),
             Link(run_id="truth", source_id="C", target_id="A")]  # fmt: skip
    weighed = true_choices(["A", "B", "C"], links, "r")
    assert {name: [(o.target_id, o.confidence) for o in options]
            for name, options in weighed.items()} == {
        "A": [(None, 1)], "B": [("A", 1)], "C": [("A", 1)],
    }  # fmt: skip


def test_a_true_link_to_a_notice_that_was_not_read_is_left_out():
    links = [Link(run_id="truth", source_id="B", target_id="A")]
    assert true_choices(["B"], links, "r")["B"][0].target_id is None


def test_without_links_every_notice_acts_on_the_one_before_it():
    weighed = always_the_latest(CHOICES)
    assert {name: options[0].target_id for name, options in weighed.items()} == {
        "A": None, "B": "A", "C": "B",
    }  # fmt: skip
    assert all(len(options) == 1 and options[0].confidence == 1 for options in weighed.values())


def test_the_test_split_can_be_scored_only_once(tmp_path):
    check_test_is_unused(tmp_path, uncommitted=False)
    with pytest.raises(SystemExit, match="Commit"):
        check_test_is_unused(tmp_path, uncommitted=True)
    (tmp_path / "2027-01-01_000000_step6_test").mkdir()
    with pytest.raises(SystemExit, match="already"):
        check_test_is_unused(tmp_path, uncommitted=False)
