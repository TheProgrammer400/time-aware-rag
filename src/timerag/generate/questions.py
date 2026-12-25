"""Makes question pairs: the same day asked about, seen from two different days."""

import random
from datetime import date, timedelta

from timerag.generate.notices import write_day
from timerag.generate.timeline import EVERYONE_ELSE, Family, link_matters, true_answer
from timerag.models import Row

LINK_ORDER = ["none", "clear", "vague", "missing"]  # from easiest to hardest


class Question(Row):
    """What the system may see."""

    question_id: str
    text: str
    valid_at: date
    known_at: date
    who: str


class Answer(Row):
    """What only the scoring code may see."""

    question_id: str
    pair_id: str
    family_id: str
    pair_kind: str  # "changed" or "same"
    hardest_link: str  # hardest link type among the notices published by known_at
    link_matters: bool  # misreading an unclear correction or withdrawal changes the answer
    expected_value: str
    expected_doc_id: str


def write_question(family: Family, valid_at: date, known_at: date, who: str) -> str:
    return (
        f"Going by the notices published up to {write_day(known_at)}, what was the "
        f"{family.topic} at {family.organisation} for {who} on {write_day(valid_at)}?"
    )


def _random_pair(rng: random.Random, family: Family) -> tuple[date, date, date, str]:
    """valid_at, an earlier and a later known_at with new notices between them, and who."""
    published = [event.published_on for event in family.events]
    published.append(published[-1] + timedelta(days=60))
    first, second = sorted(rng.sample(range(len(family.events)), 2))
    known = []
    for i in (first, second):
        gap = (published[i + 1] - published[i]).days
        known.append(published[i] + timedelta(days=rng.randrange(gap)))
    start = family.events[0].starts_on
    # The day asked about has already passed on both known_at days.
    valid_at = start + timedelta(days=rng.randint(0, (known[0] - start).days))
    groups = [event.group for event in family.events[: second + 1] if event.group]
    return valid_at, known[0], known[1], rng.choice([EVERYONE_ELSE, *groups])


def make_pairs(
    rng: random.Random, family: Family, wanted: dict[str, int]
) -> list[tuple[Question, Answer]]:
    """`wanted` says how many "changed" and "same" pairs to make."""
    found: dict[str, list] = {"changed": [], "same": []}
    for _ in range(5000):
        if all(len(found[kind]) == wanted[kind] for kind in found):
            break
        valid_at, *known, who = _random_pair(rng, family)
        truths = [true_answer(family, valid_at, known_at, who) for known_at in known]
        kind = "same" if truths[0].value == truths[1].value else "changed"
        if len(found[kind]) < wanted[kind]:
            found[kind].append((valid_at, known, who, truths))
    else:
        raise ValueError(f"{family.family_id}: could not make enough question pairs")

    rows = []
    for kind, pairs in found.items():
        for number, (valid_at, known, who, truths) in enumerate(pairs, start=1):
            for known_at, truth in zip(known, truths, strict=True):
                seen = [e.link_type for e in family.events if e.published_on <= known_at]
                question = Question(
                    question_id="to be numbered",
                    text=write_question(family, valid_at, known_at, who),
                    valid_at=valid_at,
                    known_at=known_at,
                    who=who,
                )
                answer = Answer(
                    question_id="to be numbered",
                    pair_id=f"{family.family_id}-{kind}-{number}",
                    family_id=family.family_id,
                    pair_kind=kind,
                    hardest_link=max(seen, key=LINK_ORDER.index),
                    link_matters=link_matters(family, valid_at, known_at, who),
                    expected_value=truth.value,
                    expected_doc_id=truth.doc_id,
                )
                rows.append((question, answer))
    return rows


def make_questions(
    rng: random.Random, families: list[Family], wanted: dict[str, int]
) -> tuple[list[Question], list[Answer]]:
    rows = [row for family in families for row in make_pairs(rng, family, wanted)]
    rng.shuffle(rows)  # so the question number does not reveal which two form a pair
    for number, (question, answer) in enumerate(rows, start=1):
        question.question_id = answer.question_id = f"q{number:04}"
    return [question for question, _ in rows], [answer for _, answer in rows]
