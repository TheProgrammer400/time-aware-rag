"""Scoring tests on made-up rows."""

import pytest

from timerag.evaluate.score_notices import fit_table, score_fields, score_links
from timerag.models import Amendment, LinkChoice


def row(doc, value="80%"):
    return Amendment(amendment_id=doc, run_id="r", source_clause_id=f"{doc}#1",
                     relation="substitute", new_text=value)  # fmt: skip


def choices(doc, **bases):
    return [
        LinkChoice(run_id="r", source_id=doc, target_id=None if t == "none" else t,
                   group="change", basis=basis)
        for t, basis in bases.items()
    ]  # fmt: skip


def test_a_notice_that_was_not_read_counts_as_wrong():
    result = score_fields([row("a"), row("b")], [row("a", " 80% ")])
    assert result["new_text"] == {"correct": 1, "total": 2, "stated_correct": 1, "stated_total": 2}


def test_table_is_the_smoothed_share_of_right_choices():
    links = {"x": choices("x", a="older", b="latest", none="no link"),
             "y": choices("y", a="older", b="latest", none="no link")}  # fmt: skip
    table = fit_table(links, {"x": "b", "y": "b"})
    assert table["change|latest"] == pytest.approx(3 / 4)  # (2 + 1) / (2 + 2)
    assert table["change|older"] == pytest.approx(1 / 4)
    assert table["correction|latest"] == pytest.approx(1 / 2)  # never seen


def test_link_score_never_learns_from_the_family_it_scores():
    links = {"x": choices("x", a="older", b="latest"), "y": choices("y", a="older", b="latest")}
    truth, families = {"x": "a", "y": "b"}, {"x": "f1", "y": "f2"}
    # Each family sees only the other one, which teaches it the wrong habit.
    scored = score_links(links, truth, families)
    assert [item["right"] for item in scored] == [False, False]
    assert all(item["possible"] for item in scored)


def test_links_of_an_unread_notice_are_wrong():
    [item] = score_links({}, {"x": "a"}, {"x": "f1"})
    assert (item["right"], item["possible"]) == (False, False)
