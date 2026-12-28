"""The risk-coverage curve and the rule that picks a limit from it."""

import pytest

from timerag.evaluate.risk_coverage import Point, area, best_limit, curve


def row(confidence, right, status="answer"):
    return {"confidence": confidence, "right_notice": right, "status": status}


ROWS = [row(0.9, True), row(0.9, True), row(0.6, False), row(0.4, True),
        row(0.8, False, "not_sure")]  # fmt: skip


def test_one_point_for_each_different_confidence():
    # The refused question never counts as answered, but it stays in the total.
    assert curve(ROWS) == [Point(0.9, 2, 0, 5), Point(0.6, 3, 1, 5), Point(0.4, 4, 1, 5)]


def test_no_rule_is_an_answer_that_can_be_wrong():
    assert curve([row(1.0, False, "no_rule")]) == [Point(1.0, 1, 1, 1)]


def test_area_is_the_mean_error_rate_up_to_a_shared_coverage():
    # The first answered question is right, the second wrong: error rates 0 and 1/2.
    points = curve([row(0.9, True), row(0.5, False)])
    assert area(points, 2) == pytest.approx(0.25)
    assert area(points, 1) == 0
    assert area(points, 3) is None  # it never answers that many


def test_questions_with_equal_confidence_share_their_mistakes():
    # Two tied questions with one mistake: neither may be put first. Error rates 1/2 and 1/2.
    assert area(curve([row(1.0, True), row(1.0, False)]), 2) == pytest.approx(0.5)


def test_the_limit_answers_most_while_mistakes_stay_low_enough():
    assert best_limit(curve(ROWS), 0.25) == Point(0.4, 4, 1, 5)
    assert best_limit(curve(ROWS), 0.10) == Point(0.9, 2, 0, 5)
    assert best_limit(curve([row(0.9, False)]), 0.10) is None
