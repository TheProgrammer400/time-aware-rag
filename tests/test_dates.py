from datetime import date

import pytest

from timerag.extract.dates import decide_dates, find_dates

PUBLISHED = date(2023, 7, 17)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the 30 th day of June, 2023", date(2023, 6, 30)),
        ("the 1stday of July, 2019", date(2019, 7, 1)),
        ("the 1st July, 2017", date(2017, 7, 1)),
        ("the 13thOctober, 2017", date(2017, 10, 13)),
        ("thirty-first day of July, 2023", date(2023, 7, 31)),
        ("first day of April, 2023", date(2023, 4, 1)),
        ("2023-04-01", date(2023, 4, 1)),
        ("01.04.2023", date(2023, 4, 1)),
    ],
)
def test_reads_one_date(text, expected):
    assert find_dates(text) == [expected]


def test_impossible_date_is_not_guessed():
    assert find_dates("the 31st day of June, 2023") == []


def test_past_start_fills_only_applies_from():
    result = decide_dates("with effect from the 30th day of June, 2023", None, PUBLISHED)
    assert result.applies_from == date(2023, 6, 30)
    assert result.in_force_on is None
    assert "in_force_on" in result.note


def test_start_on_or_after_publication_fills_both():
    for text, day in [
        ("on the 17th July, 2023", PUBLISHED),
        ("on the 1st day of October, 2023", date(2023, 10, 1)),
    ]:
        result = decide_dates(text, None, PUBLISHED)
        assert (result.in_force_on, result.applies_from) == (day, day)


def test_date_of_publication_uses_published_on():
    result = decide_dates("on the date of their publication in the Gazette", None, PUBLISHED)
    assert (result.in_force_on, result.applies_from) == (PUBLISHED, PUBLISHED)


def test_missing_start_stays_null_with_reason():
    result = decide_dates(None, None, PUBLISHED)
    assert result.in_force_on is None and result.applies_from is None
    assert "applies_from: not stated" in result.note


def test_two_different_dates_stay_null():
    result = decide_dates("1st July, 2017 or 1st July, 2018", None, PUBLISHED)
    assert result.applies_from is None
    assert "more than one date" in result.note


def test_unknown_publication_date_leaves_in_force_null():
    result = decide_dates("on the 1st day of October, 2023", None, None)
    assert result.applies_from == date(2023, 10, 1)
    assert result.in_force_on is None


def test_last_day_becomes_exclusive_end():
    # "till 31 May" includes 31 May, so the first day NOT covered is 1 June.
    result = decide_dates(None, "till the thirty-first day of May, 2023", PUBLISHED)
    assert result.applies_until == date(2023, 6, 1)


def test_before_is_already_exclusive():
    result = decide_dates(None, "before the 1st day of June, 2023", PUBLISHED)
    assert result.applies_until == date(2023, 6, 1)
