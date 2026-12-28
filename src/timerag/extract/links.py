"""Lists which earlier notices a notice could act on, and how likely each one is.

A clear notice gives a number. For the others we do not guess one target: we keep every
possible target, plus "no link", so that later steps can compare the possible histories.
"""

import re
from itertools import groupby

from timerag.extract.notices import Notice
from timerag.models import LinkChoice

NUMBER = re.compile(r"\b(\d+/\d{4})\b")


def named_target(notice: Notice, reference: str, earlier: list[Notice]) -> str | None:
    """The earlier notice whose number is written in the reference, if there is exactly one."""
    numbers = set(NUMBER.findall(reference))
    matches = [old.doc_id for old in earlier if old.number in numbers]
    return matches[0] if len(matches) == 1 else None


def link_choices(
    notice: Notice,
    reference: str,
    relation: str,
    earlier: list[Notice],
    run_id: str,
    checks_agree: bool = True,
) -> list[LinkChoice]:
    """`earlier`: older notices that set a value for the same rule, oldest first."""
    group = {"correct": "correction", "withdraw": "withdrawal"}.get(relation, "change")

    def choice(target_id: str | None, basis: str) -> LinkChoice:
        return LinkChoice(
            run_id=run_id, source_id=notice.doc_id, target_id=target_id, group=group, basis=basis
        )

    if not earlier:
        return [choice(None, "first")]
    named = named_target(notice, reference, earlier)
    if named:
        label = "named" if checks_agree else "named, doubtful"
        choices = [choice(o.doc_id, label if o.doc_id == named else "not named") for o in earlier]
        return [*choices, choice(None, "not named")]
    choices = [choice(old.doc_id, "older") for old in earlier[:-1]]
    return [*choices, choice(earlier[-1].doc_id, "latest"), choice(None, "no link")]


def weigh(choices: list[LinkChoice], table: dict[str, float]) -> list[LinkChoice]:
    """Give the choices of ONE notice confidences that add up to 1, most likely first.

    `table` says how often each kind of choice was right on dev (evaluate/fit_confidence.py).
    """
    scores = [table[f"{choice.group}|{choice.basis}"] for choice in choices]
    weighed = [
        choice.model_copy(update={"confidence": score / sum(scores)})
        for choice, score in zip(choices, scores, strict=True)
    ]
    return sorted(weighed, key=lambda choice: -choice.confidence)


def weigh_all(choices: list[LinkChoice], table: dict[str, float]) -> dict[str, list[LinkChoice]]:
    """For every notice: its possible targets with confidences, most likely first."""
    ordered = sorted(choices, key=lambda choice: choice.source_id)
    return {
        source: weigh(list(group), table)
        for source, group in groupby(ordered, key=lambda choice: choice.source_id)
    }
