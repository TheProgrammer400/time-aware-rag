"""Question to answer, with replies made up in the test. No Ollama needed."""

import json
from datetime import date

import pytest

from timerag.answer.pick import build_prompt, pick
from timerag.answer.question import read_question
from timerag.answer.write import write_answer
from timerag.db import connect
from timerag.evaluate.run_methods import check, same_value, summarise
from timerag.extract.llm import LLM
from timerag.extract.notices import Notice
from timerag.generate.questions import Answer, Question
from timerag.models import FROM_THE_START, Amendment, LinkChoice
from timerag.resolve.date_rule import Result
from timerag.resolve.single_history import best_links, one_history, save_history

SETTINGS = {"model": "test", "url": "http://unused", "temperature": 0,
            "num_ctx": 100, "max_reply_tokens": 100, "timeout_seconds": 1}  # fmt: skip


@pytest.fixture
def llm(tmp_path, monkeypatch):
    made = LLM(SETTINGS, tmp_path)
    made.reply = {}
    monkeypatch.setattr(made, "_send", lambda body: json.dumps(made.reply))
    return made


# --- One history: the library fine, Rs 5, then Rs 10, then withdrawn from the start. --------

JAN, FEB, MAR = (date(2026, month, 1) for month in (1, 2, 3))


def amendment(name, published, start, value, relation):
    return Amendment(amendment_id=name, run_id="r", source_clause_id=f"{name}#1",
                     target_provision_id="fine", relation=relation, new_text=value,
                     published_on=published, applies_from=start)  # fmt: skip


def choice(source, target, group, basis):
    return LinkChoice(run_id="r", source_id=source, target_id=target, group=group, basis=basis)


ROWS = [
    amendment("F5", JAN, JAN, "Rs 5", "insert"),
    amendment("F10", FEB, FEB, "Rs 10", "substitute"),
    amendment("W", MAR, FROM_THE_START, None, "withdraw"),
]
CHOICES = [
    choice("F5", None, "change", "first"),
    choice("F10", "F5", "change", "latest"), choice("F10", None, "change", "no link"),
    choice("W", "F5", "withdrawal", "older"), choice("W", "F10", "withdrawal", "latest"),
    choice("W", None, "withdrawal", "no link"),
]  # fmt: skip
TABLE = {"change|first": 0.9, "change|latest": 0.8, "change|no link": 0.2,
         "withdrawal|older": 0.2, "withdrawal|latest": 0.6, "withdrawal|no link": 0.2}  # fmt: skip


def history(known_at, min_confidence=0.0):
    db = connect(":memory:")
    best = best_links(CHOICES, TABLE)
    save_history(db, ROWS, best)
    return one_history(db, best, "r", "fine", date(2026, 2, 15), known_at, "anyone", min_confidence)


def test_the_most_likely_link_of_each_notice_is_kept():
    best = best_links(CHOICES, TABLE)
    assert {source: link.target_id for source, link in best.items()} == {
        "F5": None, "F10": "F5", "W": "F10",
    }  # fmt: skip


def test_one_history_uses_only_what_was_known():
    result, confidence = history(date(2026, 2, 28))
    assert (result.value, result.amendment_id) == ("Rs 10", "F10")
    assert confidence == pytest.approx(0.8)
    result, confidence = history(MAR)
    assert (result.value, result.amendment_id) == ("Rs 5", "F5")
    assert confidence == pytest.approx(0.8 * 0.6)  # both links must be right


def test_one_history_refuses_below_the_wanted_confidence():
    result, _ = history(MAR, min_confidence=0.5)
    assert result.status == "not_sure" and "48%" in result.reason
    assert history(date(2026, 2, 28), min_confidence=0.5)[0].status == "answer"


# --- Reading the question. ------------------------------------------------------------------

TODAY = date(2026, 12, 27)


def test_python_turns_the_copied_words_into_dates(llm):
    text = "Going by the notices up to 3 June 2022, what was the fine for trainees on 1 May 2022?"
    llm.reply = {"known_phrase": "up to 3 June 2022", "day_phrase": "on 1 May 2022",
                 "group": "trainees"}  # fmt: skip
    asked = read_question(text, llm, TODAY)
    assert (asked.valid_at, asked.known_at) == (date(2022, 5, 1), date(2022, 6, 3))
    assert asked.who == "trainees"


def test_missing_dates_mean_today_and_invented_words_are_ignored(llm):
    llm.reply = {"known_phrase": "up to 1 May 1999", "day_phrase": "", "group": "pilots"}
    asked = read_question("What is the library fine?", llm, TODAY)
    assert (asked.valid_at, asked.known_at, asked.who) == (TODAY, TODAY, "everyone")


def test_a_day_that_cannot_be_read_is_an_error_not_a_guess(llm):
    llm.reply = {"known_phrase": "", "day_phrase": "last summer", "group": ""}
    with pytest.raises(ValueError, match="last summer"):
        read_question("What was the fine last summer?", llm, TODAY)


# --- llama picks (M1 and M2 only). ------------------------------------------------------------


def notice(doc_id, text, published=JAN):
    return Notice(doc_id=doc_id, number="1/2026", provision="fine", published_on=published,
                  text=text)  # fmt: skip


NOTICES = [notice("F5", "The fine is Rs 5."), notice("F10", "The fine is Rs 10.", FEB)]


def test_llama_picks_one_of_the_notices_it_was_shown(llm):
    llm.reply = {"notice": "B", "value": "Rs 10"}
    assert pick("What was the fine?", NOTICES, llm) == Result("answer", "Rs 10", "F10")
    prompt = build_prompt("What was the fine?", NOTICES)
    assert "Notice A:\nThe fine is Rs 5." in prompt and "Notice B:\nThe fine is Rs 10." in prompt


def test_llama_may_say_none_and_a_letter_that_was_not_shown_is_refused(llm):
    llm.reply = {"notice": "none", "value": ""}
    assert pick("What was the fee?", NOTICES, llm).status == "not_sure"
    llm.reply = {"notice": "E", "value": "Rs 10"}
    assert pick("What was the pay?", NOTICES, llm).status == "not_sure"
    assert pick("?", [], llm).status == "no_rule"


# --- Writing the answer. ----------------------------------------------------------------------


def test_the_answer_names_its_source(llm):
    llm.reply = {"sentence": "The fine was Rs 10."}
    text = write_answer("What was the fine?", Result("answer", "Rs 10", "F10"), NOTICES, llm)
    assert text == "The fine was Rs 10.\nSource: Notice No. 1/2026 dated 1 February 2026 (F10)"


def test_a_sentence_that_changes_the_value_is_replaced(llm):
    for number, sentence in enumerate(["The fine was Rs 100.", "It was Rs 10, up from Rs 7."]):
        llm.reply = {"sentence": sentence}
        text = write_answer(f"Fine {'?' * number}", Result("answer", "Rs 10", "F10"), NOTICES, llm)
        assert text.startswith("The answer is: Rs 10.")


def test_not_sure_gives_the_reason_and_never_asks_llama():
    text = write_answer("?", Result("not_sure", reason="no link decides"), NOTICES, None)
    assert text == "Not sure: no link decides."


# --- Scoring. ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "expected", "right"),
    [
        ("Rs 400 per month", "Rs 400 per month", True),
        ("400", "Rs 400 per month", True),
        ("16 per km", "Rs 16 per km", True),
        ("₹5,000", "Rs 5000 per month", True),
        ("75 percent", "75%", True),
        ("500", "Rs 400 per month", False),
        ("40", "Rs 400 per month", False),
        ("Rs 400 per day", "Rs 400 per month", False),  # a wrong unit is a wrong answer
        ("Rs 400 or Rs 500", "Rs 400", False),
        ("Rs per month", "Rs 400 per month", False),
        ("Trainees are exempt", "exempt", True),
        ("not exempt", "exempt", False),
        ("Rs 400", "exempt", False),
        ("exempt", "Rs 400", False),
        (None, "Rs 400", False),
    ],
)
def test_a_value_may_leave_out_its_unit_but_not_change_it(said, expected, right):
    assert same_value(said, expected) == right


def test_refusals_are_counted_apart_from_mistakes():
    published = {"F5": JAN, "F10": FEB}
    results = [Result("answer", "rs 10", "F10"), Result("answer", "Rs 10", "F5"),
               Result("not_sure")]  # fmt: skip
    rows = []
    for number, result in enumerate(results):
        question = Question(question_id=f"q{number}", text="?", known_at=JAN, valid_at=JAN,
                            who="anyone")  # fmt: skip
        key = Answer(question_id=f"q{number}", pair_id=f"p{number}", family_id="f",
                     pair_kind="same", hardest_link="clear", link_matters=False,
                     expected_value="Rs 10", expected_doc_id="F10")  # fmt: skip
        rows.append(check(question, key, result, None, published))
    scores = summarise(rows)
    assert scores["right notice"] == [1, 3]
    assert scores["right value"] == [2, 3]
    assert scores["answered"] == [2, 3]
    assert scores["right notice, of those answered"] == [1, 2]
    assert scores["used a future notice"] == [1, 3]
