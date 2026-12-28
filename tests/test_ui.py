"""The demo page, with a made-up system. No Ollama and no browser needed."""

from datetime import date
from types import SimpleNamespace
from urllib.error import URLError

import pytest
from streamlit.testing.v1 import AppTest

from timerag import ui
from timerag.answer import methods, write
from timerag.config import ROOT
from timerag.db import connect, save_amendments
from timerag.extract.notices import Notice
from timerag.models import FROM_THE_START, Amendment, LinkChoice
from timerag.resolve.date_rule import Result

JAN, FEB, MAR = (date(2026, month, 1) for month in (1, 2, 3))


def amendment(name, published, value, relation, start):
    return Amendment(amendment_id=name, run_id="r", source_clause_id=f"{name}#1",
                     target_provision_id="fine", relation=relation, new_text=value,
                     published_on=published, applies_from=start)  # fmt: skip


class FakeSystem:
    result = Result("answer", "Rs 10", "F10")
    asked = None

    def __init__(self, config, split, reader):
        self.reader, self.llm = "r", None
        rows = [
            amendment("F5", JAN, "Rs 5", "insert", JAN),
            amendment("F10", FEB, "Rs 10", "substitute", None),
            amendment("W", MAR, None, "withdraw", FROM_THE_START),
        ]
        self.db = connect(":memory:")
        save_amendments(self.db, rows)
        self.notices = [Notice(row.amendment_id, f"{number}/2026", "fine", row.published_on, "Text")
                        for number, row in enumerate(rows, 1)]  # fmt: skip
        self.by_id = {notice.doc_id: notice for notice in self.notices}
        targets = {"F5": None, "F10": "F5", "W": "F10"}
        self.best = {s: LinkChoice(run_id="r", source_id=s, target_id=t, group="change",
                                   basis="latest", confidence=0.8)
                     for s, t in targets.items()}  # fmt: skip

    def search(self, method, question, known_at):
        return "fine"

    def answer(self, method, question, valid_at, known_at, who):
        if isinstance(self.result, Exception):
            raise self.result
        FakeSystem.asked = (method, valid_at, known_at, who)
        return self.result, 0.9


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(methods, "System", FakeSystem)
    llm = SimpleNamespace(ask=lambda prompt, schema: schema(sentence="It was Rs 10."))
    monkeypatch.setattr(FakeSystem, "llm", llm, raising=False)
    real = write.write_answer
    monkeypatch.setattr(write, "write_answer", lambda q, r, n, _: real(q, r, n, llm))
    return AppTest.from_file(str(ROOT / "src/timerag/ui.py"), default_timeout=30)


def ask(page, known_at=FEB):
    page.run()
    page.date_input[1].set_value(known_at)
    page.button[0].click().run()
    assert not page.exception
    return page


def test_it_shows_the_answer_its_source_and_only_known_notices(page):
    ask(page)
    assert page.success[0].value == "It was Rs 10."
    assert "Notice No. 2/2026" in page.caption[0].value
    table = page.dataframe[0].value
    assert list(table["Published"]) == ["2026-01-01", "2026-02-01"]  # the March one is hidden
    assert list(table["Used"]) == ["", "➜"]
    assert table["Starts from"][1] == "could not read"
    assert table["Probably acts on"][1] == "1/2026 (80%)"
    assert FakeSystem.asked[0] == "Ours" and FakeSystem.asked[2:] == (FEB, "everyone")


def test_not_sure_shows_the_reason(page, monkeypatch):
    monkeypatch.setattr(FakeSystem, "result", Result("not_sure", reason="two answers fit"))
    ask(page, MAR)
    assert page.warning[0].value == "Not sure: two answers fit." and not page.success
    assert page.dataframe[0].value["Starts from"][2] == "from the very start"


def test_a_missing_ollama_gives_a_friendly_message(page, monkeypatch):
    monkeypatch.setattr(FakeSystem, "result", URLError("refused"))
    ask(page)
    assert "Ollama did not answer" in page.error[0].value


def test_each_set_of_notices_has_its_own_example(page):
    page.run()
    page.selectbox[0].select("Real Dearness Allowance orders").run()
    assert "dearness allowance" in page.text_input[0].value
    assert page.date_input[0].value == date(2023, 1, 31)


def test_real_orders_show_their_full_number():
    notice = SimpleNamespace(number="1/2023")
    order = {"published_on": date(2023, 4, 3), "number": "1/1/2023-E-II (B)"}
    system = SimpleNamespace(by_id={"da-2023-04-03": notice})
    ui.use_full_numbers(system, {"orders": {"files": [order]}})
    assert notice.number == "1/1/2023-E-II (B)"
