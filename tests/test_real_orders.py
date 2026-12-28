"""Step 7: cleaning the scanned text and splitting the checked question sheet."""

from datetime import date

import pytest

from timerag.evaluate.real_orders import load_questions
from timerag.ingest.orders import clean, short_number


@pytest.mark.parametrize(
    ("scanned", "cleaned"),
    [
        ("with effect from 1* July, 2025", "with effect from 1 July, 2025"),
        ("with effect from 1° January, 2025", "with effect from 1 January, 2025"),
        ("from 1st July, 2021", "from 1st July, 2021"),  # already readable
        ("from 55% to 58% of the Basic Pay", "from 55% to 58% of the Basic Pay"),
        ("effective from 01.07.2025", "effective from 01.07.2025"),
    ],
)
def test_only_a_broken_day_is_cleaned(scanned, cleaned):
    assert clean(scanned) == cleaned


def test_order_numbers_are_shortened_when_possible():
    assert short_number("1/4/2021-E-II (B)") == "4/2021"
    assert short_number("1/4(i)/2025-E.II(B)") == "1/4(i)/2025-E.II(B)"


def test_the_system_never_gets_the_answer_with_the_question():
    row = {"question_id": "da01", "text": "What was the rate?", "valid_at": "2022-01-30",
           "known_at": "2022-03-24", "pair_id": "changed-1", "pair_kind": "changed",
           "expected_value": "31%", "expected_doc_id": "da-2021-10-25"}  # fmt: skip
    [question], keys = load_questions([row])
    assert question.valid_at == date(2022, 1, 30)
    assert "31" not in question.model_dump_json().replace(question.question_id, "")
    assert keys["da01"].expected_doc_id == "da-2021-10-25"
