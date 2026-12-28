"""Search and the M1/M2 baselines. The embeddings are made up, so no Ollama is needed."""

from dataclasses import replace
from datetime import date

import pytest

from timerag.config import folder, load_config
from timerag.extract.notices import Notice
from timerag.extract.read_notices import load_notices
from timerag.generate.questions import Question
from timerag.models import read_csv
from timerag.search import baselines
from timerag.search.baselines import find_rule, m1, m2
from timerag.search.embed import Embedder
from timerag.search.hybrid import fuse, rank_by_meaning, rank_by_words

SETTINGS = {"model": "test", "url": "http://unused", "timeout_seconds": 1,
            "document_label": "doc: ", "question_label": "ask: "}  # fmt: skip


def notice(doc_id, published, text):
    return Notice(doc_id=doc_id, number="", provision="p", text=text,
                  published_on=date.fromisoformat(published) if published else None)  # fmt: skip


FINE_5 = notice("F5", "2026-01-01", "The library fine shall be Rs 5 per day.")
FINE_10 = notice("F10", "2026-02-01", "The library fine shall be Rs 10 per day.")
WITHDRAWAL = notice("W", "2026-03-01", "The library fine notice is withdrawn: library fine.")
HOSTEL = notice("H", "2026-01-05", "The hostel fee shall be Rs 3000 per month.")
NOTICES = [FINE_5, FINE_10, WITHDRAWAL, HOSTEL]


@pytest.fixture
def embedder(tmp_path, monkeypatch):
    """Two numbers per text: does it mention a library, does it mention a hostel."""
    made = Embedder(SETTINGS, tmp_path)
    made.sent = []

    def send(texts):
        made.sent += texts
        return [[1.0 + ("library" in t.lower()), 1.0 + ("hostel" in t.lower())] for t in texts]

    monkeypatch.setattr(made, "_send", send)
    return made


def test_words_and_meaning_both_find_the_subject(embedder):
    assert rank_by_words("What was the hostel fee?", NOTICES)[0] == "H"
    assert rank_by_meaning("What was the hostel fee?", NOTICES, embedder)[0] == "H"


def test_word_search_works_in_a_tiny_collection():
    assert rank_by_words("hostel fee", [FINE_5, HOSTEL])[0] == "H"


def test_fusion_adds_the_points_of_both_lists():
    assert fuse([["a", "b", "c"], ["b", "c", "a"]]) == ["b", "a", "c"]
    assert fuse([["b", "a"], ["a", "b"]]) == ["a", "b"]  # a tie is settled by id


def test_each_text_is_sent_once_with_the_right_label(embedder):
    for _ in range(2):
        embedder.embed_documents(["x", "y", "x"])
        embedder.embed_question("x")
    assert embedder.sent == ["doc: x", "doc: y", "ask: x"]


def test_m1_can_use_a_later_notice_and_m2_cannot(embedder):
    known_at = date(2026, 2, 15)
    assert "W" in m1("library fine", known_at, NOTICES, embedder)
    assert set(m2("library fine", known_at, NOTICES, embedder)) == {"F5", "F10", "H"}


def test_m2_includes_the_publication_day_and_skips_unknown_dates(embedder):
    unknown = notice("U", None, "The library fine shall be Rs 99 per day.")
    hits = m2("library fine", date(2026, 3, 1), [*NOTICES, unknown], embedder)
    assert "W" in hits and "U" not in hits


def test_m2_before_any_notice_finds_nothing(embedder):
    assert m2("library fine", date(2025, 1, 1), NOTICES, embedder) == []


def test_m2_filters_before_the_search_for_every_dev_question(monkeypatch):
    """Look at what the search itself receives: no later notice may ever get that far."""
    config = load_config()
    notices = load_notices(config, "dev")
    received = []
    monkeypatch.setattr(baselines, "search", lambda q, given, e: received.append(given) or [])
    questions = read_csv(folder(config, "generated") / "dev" / "questions.csv", Question)
    for question in questions:
        m2(question.text, question.known_at, notices, None)
    assert len(received) == len(questions) > 0
    for question, given in zip(questions, received, strict=True):
        assert all(n.published_on <= question.known_at for n in given)
        assert len(given) == sum(n.published_on <= question.known_at for n in notices)


def test_later_notices_do_not_change_what_m2_answers(embedder):
    known_at = date(2026, 2, 15)
    early = [n for n in NOTICES if n.published_on <= known_at]
    assert m2("library fine", known_at, NOTICES, embedder) == m2(
        "library fine", known_at, early, embedder
    )


# --- M3 and Ours look for the rule by its title. ---------------------------------------------

FINE = replace(FINE_10, provision="city-library-fine")
# This notice shares the date and the words "regular members" with the question below.
FEE = replace(HOSTEL, provision="city-hostel-fee",
              text="Hostel. From 3 February 2026 regular members pay Rs 9.")  # fmt: skip
ASKED = "What was the library fine at City for regular members on 3 February 2026?"


def test_the_rule_is_found_by_its_title_not_by_shared_dates(embedder):
    assert rank_by_words(ASKED, [FINE, FEE])[0] == "H"  # the notice text misleads
    assert find_rule(ASKED, date(2026, 3, 1), [FINE, FEE], embedder) == "city-library-fine"


def test_a_rule_is_unknown_before_its_first_notice(embedder):
    assert find_rule(ASKED, date(2026, 1, 10), [FINE, FEE], embedder) == "city-hostel-fee"
    assert find_rule(ASKED, date(2025, 1, 1), [FINE, FEE], embedder) is None


def test_the_rule_search_never_receives_a_later_notice(monkeypatch):
    received = []
    monkeypatch.setattr(baselines, "search", lambda q, given, e: received.append(given) or [])
    find_rule(ASKED, date(2026, 1, 10), [FINE, FEE], None)
    assert [n.doc_id for n in received[0]] == ["city-hostel-fee"]
