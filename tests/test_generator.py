import ast
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from timerag.config import load_config
from timerag.evaluate.true_rows import true_rows
from timerag.generate.notices import write_day
from timerag.generate.run import build
from timerag.generate.timeline import (
    EVERYONE_ELSE,
    Event,
    Family,
    link_matters,
    make_families,
    possible_targets,
    true_answer,
)
from timerag.models import FROM_THE_START
from timerag.resolve.date_rule import resolve

SETTINGS = load_config()["generate"]
SOURCE = Path(__file__).parents[1] / "src" / "timerag"


@pytest.fixture(scope="module")
def dev():
    return build("dev", SETTINGS)


def test_answer_key_on_a_history_worked_out_by_hand():
    """The attendance example again, this time for the generator's own answer code."""
    jan, feb, mar, apr, may = (date(2026, month, 1) for month in range(1, 6))
    events = [
        Event(kind="first", published_on=jan, starts_on=jan, value="75%", doc_id="D1"),
        Event(kind="change", published_on=mar, starts_on=mar, value="80%", acts_on=0, doc_id="D2"),
        Event(kind="correction", published_on=apr, starts_on=feb, acts_on=1, doc_id="D3"),
        Event(kind="exception", published_on=may, starts_on=may, group="research scholar",
              acts_on=1, doc_id="D4"),
    ]  # fmt: skip
    family = Family(family_id="f", organisation="College", topic="attendance", events=events)
    for valid_at, known_at, who, value, doc_id in [
        ("2026-01-15", "2026-06-01", "undergraduate", "75%", "D1"),
        ("2026-02-15", "2026-02-15", "undergraduate", "75%", "D1"),
        ("2026-02-15", "2026-03-15", "undergraduate", "75%", "D1"),
        ("2026-02-15", "2026-04-15", "undergraduate", "80%", "D3"),
        ("2026-05-15", "2026-05-15", "undergraduate", "80%", "D3"),
        ("2026-04-15", "2026-04-15", "research scholar", "80%", "D3"),
        ("2026-05-15", "2026-05-15", "research scholar", "exempt", "D4"),
    ]:
        days = date.fromisoformat(valid_at), date.fromisoformat(known_at)
        truth = true_answer(family, *days, who)
        assert (truth.value, truth.doc_id) == (value, doc_id)


def fine_answers(withdrawn_from, questions):
    """The library fine: Rs 5, then Rs 10 from February, withdrawn by a notice of 1 March."""
    jan, feb, mar = (date(2026, month, 1) for month in (1, 2, 3))
    events = [
        Event(kind="first", published_on=jan, starts_on=jan, value="Rs 5", doc_id="F5"),
        Event(kind="change", published_on=feb, starts_on=feb, value="Rs 10", acts_on=0,
              doc_id="F10"),
        Event(kind="withdrawal", published_on=mar, starts_on=withdrawn_from, acts_on=1,
              doc_id="W"),
    ]  # fmt: skip
    family = Family(family_id="f", organisation="College", topic="library fine", events=events)
    return [
        true_answer(family, date.fromisoformat(valid), date.fromisoformat(known), "anyone").value
        for valid, known in questions
    ]


def test_answer_key_for_a_plain_withdrawal():
    questions = [("2026-02-15", "2026-06-01"), ("2026-02-28", "2026-06-01"),
                 ("2026-03-01", "2026-06-01")]  # fmt: skip
    assert fine_answers(date(2026, 3, 1), questions) == ["Rs 10", "Rs 10", "Rs 5"]


def test_answer_key_for_a_withdrawal_with_a_later_date():
    questions = [("2026-03-31", "2026-06-01"), ("2026-04-01", "2026-06-01")]
    assert fine_answers(date(2026, 4, 1), questions) == ["Rs 10", "Rs 5"]


def test_answer_key_for_a_withdrawal_that_reaches_back():
    # The same February day, asked before and after the withdrawal was published.
    questions = [("2026-02-15", "2026-02-28"), ("2026-02-15", "2026-03-01")]
    assert fine_answers(FROM_THE_START, questions) == ["Rs 10", "Rs 5"]
    assert fine_answers(date(2026, 2, 10), questions) == ["Rs 10", "Rs 5"]
    assert fine_answers(date(2026, 2, 10), [("2026-02-09", "2026-06-01")]) == ["Rs 10"]


def test_every_kind_of_withdrawal_is_generated_and_worded_correctly(dev):
    families, texts, *_ = dev
    seen = set()
    for event in (event for family in families for event in family.events):
        if event.kind != "withdrawal":
            continue
        text = texts[event.doc_id]
        from_start = "from the start" in text or "never issued" in text
        assert from_start == (event.starts_on == FROM_THE_START)
        if from_start:
            seen.add("from the start")
        elif event.starts_on == event.published_on:
            seen.add("plain")
            assert "with effect from" not in text
        else:
            seen.add("later" if event.starts_on > event.published_on else "earlier")
            assert f"with effect from {write_day(event.starts_on)}" in text
    assert seen == {"plain", "later", "earlier", "from the start"}


def test_same_seed_gives_the_same_data_and_another_seed_does_not(dev):
    assert build("dev", SETTINGS) == dev
    assert build("dev", SETTINGS | {"seed": 1}) != dev


def test_date_rule_with_true_links_agrees_with_the_answer_key(dev):
    """Two separate pieces of code must agree on random days, for many random histories."""
    rng = random.Random(0)
    families = list(dev[0])
    for seed in range(20):  # extra histories, made only for this test
        families += make_families("dev", SETTINGS | {"seed": f"check-{seed}"})
    for family in families:
        rows, links = true_rows(family)
        first = family.events[0].published_on
        groups = [EVERYONE_ELSE, *(e.group for e in family.events if e.group)]
        for _ in range(60):
            valid_at = first + timedelta(days=rng.randint(0, 900))
            known_at = first + timedelta(days=rng.randint(0, 900))
            who = rng.choice(groups)
            truth = true_answer(family, valid_at, known_at, who)
            result = resolve(rows, links, valid_at, known_at, who)
            assert (result.value, result.amendment_id) == (truth.value, truth.doc_id), (
                family.family_id, valid_at, known_at, who, result.reason,
            )  # fmt: skip


def test_unclear_fixes_could_mean_several_notices(dev):
    """The puzzle must be real: at least two targets are possible, and not always the latest."""
    unclear, not_latest = 0, 0
    for family in dev[0]:
        for position, event in enumerate(family.events):
            if event.kind in ("correction", "withdrawal"):
                possible = possible_targets(family.events[:position])
                assert event.acts_on in possible and len(possible) >= 2
                if event.link_type != "clear":
                    unclear += 1
                    not_latest += event.acts_on != possible[-1]
    assert unclear >= 15 and not_latest >= 5


def test_link_matters_only_when_another_target_changes_the_answer():
    jan, mar, may, jun = (date(2026, month, 1) for month in (1, 3, 5, 6))
    events = [
        Event(kind="first", published_on=jan, starts_on=jan, value="75%", doc_id="D1"),
        Event(kind="change", published_on=mar, starts_on=mar, value="80%", acts_on=0, doc_id="D2"),
        Event(kind="change", published_on=may, starts_on=may, value="85%", acts_on=1, doc_id="D3"),
        Event(kind="withdrawal", published_on=jun, starts_on=FROM_THE_START, acts_on=1,
              link_type="vague", doc_id="W"),
    ]  # fmt: skip
    family = Family(family_id="f", organisation="College", topic="attendance", events=events)
    # March: 75% if D2 was withdrawn, 80% if D3 was. January: 75% either way.
    assert link_matters(family, date(2026, 3, 15), jun, EVERYONE_ELSE)
    assert not link_matters(family, date(2026, 1, 15), jun, EVERYONE_ELSE)
    assert not link_matters(family, date(2026, 3, 15), may, EVERYONE_ELSE)  # not yet published


def test_pairs_share_valid_at_and_differ_in_known_at(dev):
    _, _, _, questions, answers = dev
    by_id = {question.question_id: question for question in questions}
    pairs = {}
    for answer in answers:
        if answer.pair_kind != "exempt":
            pairs.setdefault(answer.pair_id, []).append(answer)
    assert len(pairs) == 15 * 5
    for pair in pairs.values():
        a, b = (by_id[answer.question_id] for answer in pair)
        assert (a.valid_at, a.who) == (b.valid_at, b.who)
        assert a.known_at != b.known_at
        same = pair[0].expected_value == pair[1].expected_value
        assert same == (pair[0].pair_kind == "same")


def test_exempt_pairs_ask_the_same_day_for_two_groups(dev):
    families, _, _, questions, answers = dev
    by_id = {question.question_id: question for question in questions}
    pairs = {}
    for answer in answers:
        if answer.pair_kind == "exempt":
            pairs.setdefault(answer.pair_id, []).append(answer)
    exceptions = [e for f in families for e in f.events if e.kind == "exception"]
    assert len(pairs) == len(exceptions) * SETTINGS["exempt_pairs_per_exception"] > 0
    for pair in pairs.values():
        a, b = (by_id[answer.question_id] for answer in pair)
        assert (a.valid_at, a.known_at) == (b.valid_at, b.known_at)
        assert a.valid_at <= a.known_at
        values = {by_id[x.question_id].who: x.expected_value for x in pair}
        assert values.pop(EVERYONE_ELSE) != "exempt"
        assert list(values.values()) == ["exempt"]


def test_exempt_questions_come_last_so_the_others_never_change(dev):
    *_, questions, answers = dev
    without = build("dev", SETTINGS | {"exempt_pairs_per_exception": 0})
    assert questions[:150] == without[3] and answers[:150] == without[4]
    assert all(answer.pair_kind == "exempt" for answer in answers[150:])


def test_expected_notice_was_already_published(dev):
    _, _, documents, questions, answers = dev
    published = {document.doc_id: document.published_on for document in documents}
    for question, answer in zip(questions, answers, strict=True):
        assert published[answer.expected_doc_id] <= question.known_at


def test_link_wording_matches_the_link_type(dev):
    families, texts, *_ = dev
    seen = set()
    for family in families:
        for event in family.events:
            text = texts[event.doc_id]
            seen.add(event.link_type)
            if event.link_type == "clear":
                assert f"Notice No. {family.events[event.acts_on].number} dated" in text
            else:
                assert "Notice No." not in text
            has_vague_words = "earlier notice" in text or "issued previously" in text
            assert has_vague_words == (event.link_type == "vague")
    assert seen == {"none", "clear", "vague", "missing"}


def test_dev_and_test_share_no_organisation():
    dev, test = make_families("dev", SETTINGS), make_families("test", SETTINGS)
    assert not {f.organisation for f in dev} & {f.organisation for f in test}


def _imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
    return found


def test_generator_does_not_import_the_resolver():
    for path in (SOURCE / "generate").glob("*.py"):
        assert not any("resolve" in name for name in _imports(path)), path.name


def test_system_code_never_touches_the_hidden_side():
    """Only generate/ and evaluate/ may use the generator or name the hidden folder."""
    for path in SOURCE.rglob("*.py"):
        if path.relative_to(SOURCE).parts[0] in ("generate", "evaluate"):
            continue
        assert not any(
            part in name for name in _imports(path) for part in ("generate", "evaluate")
        ), path.name
        strings = [n.value for n in ast.walk(ast.parse(path.read_text()))
                   if isinstance(n, ast.Constant) and isinstance(n.value, str)]  # fmt: skip
        assert not any("hidden" in text for text in strings), path.name
