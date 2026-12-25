"""Decides which version of a rule applied, for one set of links (PLAN.md section 5).

Three steps: apply corrections and withdrawals, keep the notices whose dates and scope fit,
then let the links decide which one wins. If the links cannot decide, say "not sure".
"""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from timerag.models import Amendment, Link


@dataclass
class Result:
    status: Literal["answer", "no_rule", "not_sure"]
    value: str | None = None
    amendment_id: str | None = None
    reason: str = ""


Graph = dict[str, set[str]]  # notice -> the notices it acts on


def reachable(graph: Graph, start: str) -> set[str]:
    """Every notice that `start` acts on, directly or through a chain."""
    found, to_visit = set(), list(graph.get(start, ()))
    while to_visit:
        current = to_visit.pop()
        if current not in found:
            found.add(current)
            to_visit += graph.get(current, ())
    return found


def scope_matches(amendment: Amendment, who: str) -> bool:
    """A notice without a scope covers everyone."""
    return amendment.scope is None or amendment.scope.strip().lower() == who.strip().lower()


def in_force(amendment: Amendment, valid_at: date, known_at: date) -> bool:
    """Published, and legally operating by the later of the two question dates."""
    if amendment.published_on is None or amendment.published_on > known_at:
        return False
    return (amendment.in_force_on or amendment.published_on) <= max(known_at, valid_at)


def covers(amendment: Amendment, valid_at: date) -> bool:
    """The start day is included, the end day is not."""
    if amendment.applies_from is None or amendment.applies_from > valid_at:
        return False
    return amendment.applies_until is None or valid_at < amendment.applies_until


def merge(old: Amendment, correction: Amendment) -> Amendment:
    """The corrected notice: what the correction does not mention stays as it was."""
    merged = old.model_copy(
        update={
            "amendment_id": correction.amendment_id,
            "source_clause_id": correction.source_clause_id,
            "published_on": correction.published_on,
        }
    )
    for name in ("new_text", "scope", "applies_until"):
        if getattr(correction, name) is not None:
            setattr(merged, name, getattr(correction, name))
    if correction.applies_from is not None:  # a new start date replaces both old start dates
        merged.applies_from = correction.applies_from
        merged.in_force_on = correction.in_force_on
    return merged


def apply_fixes(rows: dict[str, Amendment], graph: Graph) -> None:
    """Put corrections in place and take withdrawn notices out. Changes both arguments.

    A fix whose target is unclear is left in `rows`, so that resolve() can notice it.
    """
    fixes = [row for row in rows.values() if row.relation in ("correct", "withdraw")]
    # Oldest first, so a fix of an already corrected notice builds on the earlier fix.
    for fix in sorted(fixes, key=lambda row: (row.published_on, row.amendment_id)):
        new_id = fix.amendment_id
        targets = graph[new_id] & rows.keys()
        if len(targets) != 1:
            continue
        old_id = targets.pop()
        old = rows.pop(old_id)
        old_targets = graph.pop(old_id)
        if fix.relation == "correct":
            rows[new_id] = merge(old, fix)
            graph[new_id] = old_targets  # it now acts on what the old version acted on
            replacement = {new_id}
        else:
            del rows[new_id], graph[new_id]
            replacement = old_targets  # the chain closes over the gap
        for others in graph.values():
            if old_id in others:
                others.remove(old_id)
                others |= replacement


def resolve(
    amendments: list[Amendment], links: list[Link], valid_at: date, known_at: date, who: str
) -> Result:
    """The rule for `who` on `valid_at`, using only what was published by `known_at`."""
    rows = {
        row.amendment_id: row
        for row in amendments
        if row.published_on is not None and row.published_on <= known_at
    }
    graph: Graph = {name: set() for name in rows}
    for link in links:
        if link.source_id in rows and link.target_id in rows:
            graph[link.source_id].add(link.target_id)
    if any(name in reachable(graph, name) for name in graph):
        return Result("not_sure", reason="the links form a loop")

    apply_fixes(rows, graph)
    relevant = [
        row
        for row in rows.values()
        if scope_matches(row, who) and in_force(row, valid_at, known_at)
    ]
    lost = [row.amendment_id for row in relevant if row.relation in ("correct", "withdraw")]
    if lost:
        return Result("not_sure", reason=f"unclear which notice this acts on: {', '.join(lost)}")

    # A notice with no known start date stays in the running, because it might apply.
    candidates = [row for row in relevant if covers(row, valid_at) or row.applies_from is None]
    beaten: set[str] = set()
    for row in candidates:
        if row.applies_from is not None:
            beaten |= reachable(graph, row.amendment_id)
    winners = [row for row in candidates if row.amendment_id not in beaten]

    if not winners:
        return Result("no_rule", reason="no published rule covers this day")
    if len(winners) > 1:
        names = ", ".join(row.amendment_id for row in winners)
        return Result("not_sure", reason=f"no link decides between: {names}")
    winner = winners[0]
    if winner.applies_from is None:
        return Result("not_sure", reason=f"unknown start date: {winner.amendment_id}")
    if winner.relation == "omit":
        return Result("no_rule", None, winner.amendment_id, "the rule was removed")
    value = "exempt" if winner.relation == "exempt" else winner.new_text
    if value is None:
        return Result("not_sure", reason=f"unknown value: {winner.amendment_id}")
    return Result("answer", value, winner.amendment_id)
