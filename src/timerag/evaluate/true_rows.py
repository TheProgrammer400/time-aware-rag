"""Turns a hidden timeline into perfect amendment rows and links.

Scoring code only: it shows how a method does when extraction makes no mistakes.
"""

from timerag.generate.timeline import Family
from timerag.models import Amendment, Link

RUN_ID = "truth"
RELATIONS = {
    "first": "insert", "change": "substitute", "temporary": "substitute",
    "exception": "exempt", "correction": "correct", "withdrawal": "withdraw",
}  # fmt: skip


def true_rows(family: Family) -> tuple[list[Amendment], list[Link]]:
    rows, links = [], []
    for event in family.events:
        starts_later = event.starts_on is not None and event.starts_on >= event.published_on
        rows.append(
            Amendment(
                amendment_id=event.doc_id,
                run_id=RUN_ID,
                source_clause_id=f"{event.doc_id}#1",
                target_provision_id=family.family_id,
                relation=RELATIONS[event.kind],
                new_text=event.value,
                scope=event.group,
                published_on=event.published_on,
                in_force_on=event.starts_on if starts_later else None,
                applies_from=event.starts_on,
                applies_until=event.ends_on,
            )
        )
        if event.acts_on is not None:
            target = family.events[event.acts_on].doc_id
            links.append(Link(run_id=RUN_ID, source_id=event.doc_id, target_id=target))
    return rows, links
