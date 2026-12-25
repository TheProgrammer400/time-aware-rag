"""These tests never contact Ollama: the network call is replaced or the cache is used."""

import json
from datetime import date
from pathlib import Path

import pytest

from timerag.extract.llama_extractor import Reply, extract
from timerag.extract.llm import LLM
from timerag.models import Clause

SAVED_REPLY = (Path(__file__).parent / "saved_replies" / "omit_rule.json").read_text()
SETTINGS = {
    "model": "test", "url": "http://unused", "temperature": 0,
    "num_ctx": 100, "max_reply_tokens": 100, "timeout_seconds": 1,
}  # fmt: skip
CLAUSE = Clause(
    clause_id="d#9", doc_id="d", label="9", page=1,
    preamble="hereby makes rules to amend the Student Hostel Rules, 2017, namely:-",
    text="9. Rule 5 shall be deemed to have been omitted with effect from the 1st July, 2019;",
)  # fmt: skip


def make_llm(tmp_path, monkeypatch, reply):
    calls = []
    llm = LLM(SETTINGS, tmp_path)
    monkeypatch.setattr(llm, "_send", lambda body: calls.append(body) or reply)
    return llm, calls


def test_python_builds_the_id_and_dates_from_copied_words(tmp_path, monkeypatch):
    llm, _ = make_llm(tmp_path, monkeypatch, SAVED_REPLY)
    [row] = extract(CLAUSE, date(2022, 7, 5), llm, "llama3.2")
    assert (row.run_id, row.relation) == ("llama3.2", "omit")
    assert row.target_provision_id == "sh-rules/rule-5"
    assert (row.in_force_on, row.applies_from) == (None, date(2019, 7, 1))


def test_second_question_uses_the_disk_cache(tmp_path, monkeypatch):
    llm, calls = make_llm(tmp_path, monkeypatch, SAVED_REPLY)
    assert llm.ask("same", Reply) == llm.ask("same", Reply)
    assert len(calls) == 1


def test_reply_that_does_not_fit_is_an_error_not_a_guess(tmp_path, monkeypatch):
    llm, _ = make_llm(tmp_path, monkeypatch, json.dumps({"amendments": [{"relation": "maybe"}]}))
    with pytest.raises(ValueError):
        llm.ask("x", Reply)
