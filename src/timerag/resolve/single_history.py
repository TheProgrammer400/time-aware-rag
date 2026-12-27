"""M3: believe the most likely link of every notice, then apply the date rule once."""

import sqlite3
from datetime import date
from itertools import groupby
from math import prod

from timerag.db import load_known, save_amendments, save_links
from timerag.extract.links import weigh
from timerag.models import Amendment, Link, LinkChoice
from timerag.resolve.date_rule import Result, resolve

BestLinks = dict[str, LinkChoice]  # notice -> its most likely target


def best_links(choices: list[LinkChoice], table: dict[str, float]) -> BestLinks:
    """`table`: how often each kind of link was right on dev (see links.weigh)."""
    ordered = sorted(choices, key=lambda choice: choice.source_id)
    return {
        source: weigh(list(group), table)[0]
        for source, group in groupby(ordered, key=lambda choice: choice.source_id)
    }


def save_history(db: sqlite3.Connection, rows: list[Amendment], best: BestLinks) -> None:
    save_amendments(db, rows)
    save_links(db, [
        Link(run_id=link.run_id, source_id=source, target_id=link.target_id)
        for source, link in best.items()
        if link.target_id is not None
    ])  # fmt: skip


def one_history(
    db: sqlite3.Connection, best: BestLinks, run_id: str, provision: str,
    valid_at: date, known_at: date, who: str, min_confidence: float = 0.0,
) -> tuple[Result, float]:  # fmt: skip
    """The rule, and how likely it is that EVERY link of this history is right."""
    rows, links = load_known(db, run_id, provision, known_at)
    # The first notice of a rule acts on nothing, so it cannot have a wrong link.
    confidence = prod(
        best[row.amendment_id].confidence for row in rows if best[row.amendment_id].basis != "first"
    )
    if confidence < min_confidence:
        reason = f"the links are only {confidence:.0%} likely to be right"
        return Result("not_sure", reason=reason), confidence
    return resolve(rows, links, valid_at, known_at, who), confidence
