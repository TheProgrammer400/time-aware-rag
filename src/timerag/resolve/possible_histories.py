"""Ours: keep the 3 most likely histories, resolve each, and answer only if they mostly agree.

A history is one choice of link for every notice. Its probability is the product of the
confidences of its links. The date rule itself is the same code that M3 uses.
"""

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from timerag.db import load_known
from timerag.models import Link, LinkChoice
from timerag.resolve.date_rule import Result, resolve

KEEP = 3


@dataclass
class History:
    probability: float
    links: list[Link]


def likely_histories(sources: list[str], weighed: dict[str, list[LinkChoice]]) -> list[History]:
    """The 3 most likely histories, best first.

    Notices are added one by one, and only the best 3 are kept each time. This is safe: every
    history is multiplied by the same new numbers, so one that is behind 3 others stays behind.
    """
    histories = [History(1.0, [])]
    for source in sources:
        longer = []
        for history in histories:
            for option in weighed[source]:
                links = history.links
                if option.target_id is not None:
                    link = Link(run_id=option.run_id, source_id=source, target_id=option.target_id)
                    links = [*links, link]
                longer.append(History(history.probability * option.confidence, links))
        histories = sorted(longer, key=lambda history: -history.probability)[:KEEP]
    return histories


def compare(results: list[tuple[Result, float]], max_disagreement: float) -> tuple[Result, float]:
    """Return the answer with the largest share, or "not sure", and that share.

    Shares are out of ALL possible histories, which add up to 1. The ones that were not kept
    might say anything, so they count as disagreeing. Two histories agree only if they pick the
    same notice AND the same value, because a corrected notice can carry either value.
    """
    shares: dict[tuple, float] = defaultdict(float)
    example: dict[tuple, Result] = {}
    for result, probability in results:
        answer = (result.status, result.amendment_id, result.value)
        shares[answer] += probability
        example.setdefault(answer, result)
    ranked = sorted(shares, key=lambda answer: -shares[answer])
    best, agreement = example[ranked[0]], shares[ranked[0]]
    if best.status == "not_sure" or 1 - agreement < max_disagreement:
        return best, agreement
    names = {"no_rule": "no rule", "not_sure": "no clear rule"}
    said = [
        f"{example[answer].value or names[example[answer].status]} ({shares[answer]:.0%})"
        for answer in ranked
    ]
    unseen = 1 - sum(shares.values())
    if unseen >= 0.005:
        said.append(f"less likely histories that were not worked out ({unseen:.0%})")
    reason = f"the possible histories may disagree: {' or '.join(said)}"
    return Result("not_sure", reason=reason), agreement


def many_histories(
    db: sqlite3.Connection, weighed: dict[str, list[LinkChoice]], run_id: str, provision: str,
    valid_at: date, known_at: date, who: str, max_disagreement: float,
) -> tuple[Result, float]:  # fmt: skip
    # The links saved in the database are M3's single guess, so they are not used here.
    rows, _ = load_known(db, run_id, provision, known_at)
    histories = likely_histories([row.amendment_id for row in rows], weighed)
    results = [
        (resolve(rows, history.links, valid_at, known_at, who), history.probability)
        for history in histories
    ]
    return compare(results, max_disagreement)
