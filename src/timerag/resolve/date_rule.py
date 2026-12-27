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


def might_cover(amendment: Amendment, valid_at: date) -> bool:
    """The start day is included, the end day is not. An unknown start might cover the day."""
    if amendment.applies_until is not None and valid_at >= amendment.applies_until:
        return False
    return amendment.applies_from is None or amendment.applies_from <= valid_at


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
    """Put corrections in place, then end withdrawn notices. Changes both arguments.

    A fix that is unclear is left in `rows`, so that resolve() can notice it.
    """
    apply_corrections(rows, graph)
    apply_withdrawals(rows, graph)


def oldest_first(rows: dict[str, Amendment], relation: str) -> list[Amendment]:
    chosen = [row for row in rows.values() if row.relation == relation]
    return sorted(chosen, key=lambda row: (row.published_on, row.amendment_id))


def apply_corrections(rows: dict[str, Amendment], graph: Graph) -> None:
    # Oldest first, so a correction of an already corrected notice builds on the earlier one.
    for fix in oldest_first(rows, "correct"):
        new_id = fix.amendment_id
        targets = graph[new_id] & rows.keys()
        if len(targets) != 1:
            continue
        old_id = targets.pop()
        rows[new_id] = merge(rows.pop(old_id), fix)
        graph[new_id] = graph.pop(old_id)  # it now acts on what the old version acted on
        for others in graph.values():
            if old_id in others:
                others.remove(old_id)
                others.add(new_id)


def apply_withdrawals(rows: dict[str, Amendment], graph: Graph) -> None:
    """A withdrawn notice stays, but it ends on the day the withdrawal counts from.

    Its links stay too, so a chain that runs through it still holds.
    """
    for withdrawal in oldest_first(rows, "withdraw"):
        targets = graph[withdrawal.amendment_id] & rows.keys()
        if len(targets) != 1 or withdrawal.applies_from is None:
            continue
        old = rows[targets.pop()]
        ends = [day for day in (old.applies_until, withdrawal.applies_from) if day is not None]
        # A changed copy: the caller's own rows are never altered.
        rows[old.amendment_id] = old.model_copy(update={"applies_until": min(ends)})
        del rows[withdrawal.amendment_id], graph[withdrawal.amendment_id]


def is_unclear_fix(row: Amendment, valid_at: date) -> bool:
    """A fix that could not be applied. A withdrawal only matters from its own date on."""
    if row.relation == "withdraw":
        return might_cover(row, valid_at)
    return row.relation == "correct"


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
    lost = [row.amendment_id for row in relevant if is_unclear_fix(row, valid_at)]
    if lost:
        names = ", ".join(lost)
        return Result("not_sure", reason=f"unclear which notice or day this acts on: {names}")

    # A notice with no known start date stays in the running, because it might apply.
    candidates = [row for row in relevant if might_cover(row, valid_at)]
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
