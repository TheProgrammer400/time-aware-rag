"""Invents the hidden history of a rule, and reads the true answer from it.

This file must never import timerag.resolve. It finds answers in a different way:
it paints the notices onto a calendar in order, and later paint covers earlier paint.
"""

import random
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel

from timerag.models import FROM_THE_START

Kind = Literal["first", "change", "temporary", "exception", "correction", "withdrawal"]
LinkType = Literal["none", "clear", "vague", "missing"]

# topic: (how a value is written, possible values)
TOPICS = {
    "minimum attendance": ("{}%", range(50, 95, 5)),
    "library fine": ("Rs {} per day", range(2, 20, 2)),
    "hostel fee": ("Rs {} per month", range(3000, 7500, 500)),
    "travel allowance": ("Rs {} per km", range(8, 26, 2)),
    "daily allowance": ("Rs {} per day", range(300, 750, 50)),
    "late registration fee": ("Rs {}", range(200, 1100, 100)),
    "parking charge": ("Rs {} per month", range(100, 550, 50)),
    "resignation notice period": ("{} days", range(15, 105, 10)),
}
# Dev and test never share an organisation.
ORGANISATIONS = {
    "dev": ["Northfield College", "Lakeview Institute", "Harbour Transport Office"],
    "test": ["Eastgate University", "Riverside Polytechnic", "Hilltop Research Centre",
             "Meadow Public Works", "Sunrise Training Academy"],
}  # fmt: skip
GROUPS = ["research scholars", "part-time staff", "visiting members", "trainees"]
EVERYONE_ELSE = "regular members"


class Event(BaseModel):
    """One notice, as it really is. The notice text may say less than this."""

    kind: Kind
    published_on: date
    starts_on: date | None = None  # null if only the value is corrected
    ends_on: date | None = None  # first day no longer covered
    value: str | None = None  # null in a withdrawal, or if only the date is corrected
    group: str | None = None  # only for an exception
    acts_on: int | None = None  # position of the earlier event in the family
    link_type: LinkType = "none"
    number: str = ""  # filled in by number_notices
    doc_id: str = ""


class Family(BaseModel):
    family_id: str
    organisation: str
    topic: str
    events: list[Event]  # in order of publication


class Truth(BaseModel):
    value: str
    doc_id: str


def days(rng: random.Random, low: int, high: int) -> timedelta:
    return timedelta(days=rng.randint(low, high))


def current_rules(events: list[Event]) -> list[int]:
    """Positions of the notices that set a value and have not been withdrawn."""
    withdrawn = {event.acts_on for event in events if event.kind == "withdrawal"}
    return [
        position
        for position, event in enumerate(events)
        if event.kind in ("first", "change", "temporary") and position not in withdrawn
    ]


def possible_targets(events: list[Event]) -> list[int]:
    """What a correction or withdrawal could mean: any current rule except the first notice."""
    return [position for position in current_rules(events) if position != 0]


def _event_kinds(rng: random.Random) -> list[str]:
    """The order of events. At least one change always reaches into the past."""
    changes = ["past change"] + [
        rng.choice(["past change", "change"]) for _ in range(rng.randint(1, 3))
    ]
    rng.shuffle(changes)
    if rng.random() < 0.4:
        changes.append("temporary")
    if rng.random() < 0.4:
        changes.append("exception")
    # One to three fixes, each after at least two changes, so there is something to mix up.
    for _ in range(rng.randint(1, 3)):
        changes.insert(rng.randint(2, len(changes)), rng.choice(["correction", "withdrawal"]))
    return ["first", *changes]


def _earliest_start(events: list[Event]) -> date:
    """A new rule starts after the first one, and never before an earlier withdrawal counts.

    Otherwise a new notice and a withdrawn one could cover the same day with no link between them.
    """
    days_after = [e.starts_on for e in events if e.kind == "withdrawal"]
    return max([events[0].starts_on + timedelta(days=1), *days_after])


def _withdrawal_day(rng: random.Random, published: date, target: Event) -> date:
    """The day the withdrawn notice stops counting. The four kinds are equally common."""
    kind = rng.choice(["plain", "later", "earlier", "from the start"])
    if kind == "plain":
        return published
    if kind == "later":
        return published + days(rng, 5, 35)  # before the next notice comes out
    if kind == "earlier":
        return max(target.starts_on, published - days(rng, 10, 60))
    return FROM_THE_START


def _make_fix(rng: random.Random, events: list[Event], kind: str, new_value: str) -> Event:
    """A correction or withdrawal of ANY earlier change, not only the latest one."""
    target = rng.choice(possible_targets(events))
    fix = Event(kind=kind, published_on=events[-1].published_on, acts_on=target)
    if kind == "correction" and rng.random() < 0.5:
        fix.value = new_value
    elif kind == "correction":
        shift = days(rng, 10, 28) * rng.choice([-1, 1])  # shorter than any temporary rule
        old_start = events[target].starts_on
        if old_start + shift < _earliest_start(events[:target]):
            shift = abs(shift)
        fix.starts_on = old_start + shift
    return fix


def _pick_link(rng: random.Random, shares: dict[str, float]) -> str:
    return rng.choices(list(shares), weights=list(shares.values()))[0]


def make_family(
    rng: random.Random, family_id: str, organisation: str, topic: str, settings: dict
) -> Family:
    pattern, numbers = TOPICS[topic]
    values = [pattern.format(n) for n in rng.sample(list(numbers), k=len(numbers))]
    published = date(rng.randint(2019, 2022), 1, 1) + days(rng, 0, 364)
    events = [Event(kind="first", published_on=published, starts_on=published, value=values.pop())]

    for kind in _event_kinds(rng)[1:]:
        if kind in ("correction", "withdrawal"):
            if len(possible_targets(events)) < 2:
                continue  # earlier withdrawals left only one target, so it would be no puzzle
            event = _make_fix(rng, events, kind, values[-1])
            event.link_type = _pick_link(rng, settings["fix_links"])
            if kind == "withdrawal" and event.link_type == "missing":
                event.link_type = "vague"  # a withdrawal always mentions some notice
        else:
            event = Event(
                kind="change",
                published_on=published,
                acts_on=current_rules(events)[-1],
                link_type=_pick_link(rng, settings["change_links"]),
            )
        published += days(rng, 40, 160)
        event.published_on = published

        if kind == "withdrawal":
            event.starts_on = _withdrawal_day(rng, published, events[event.acts_on])
        if kind == "past change":
            event.starts_on = max(_earliest_start(events), published - days(rng, 20, 120))
        elif kind in ("change", "temporary", "exception"):
            event.starts_on = published + days(rng, 0, 45)
        if kind == "temporary":
            event.kind = "temporary"
            event.ends_on = event.starts_on + days(rng, 30, 90)
        if kind == "exception":
            event.kind = "exception"
            event.group = rng.choice(GROUPS)
        if event.kind in ("change", "temporary"):
            event.value = values[-1]
        if event.value:
            values.pop()  # never use the same value twice in a family
        events.append(event)
    return Family(family_id=family_id, organisation=organisation, topic=topic, events=events)


def number_notices(families: list[Family]) -> None:
    """Number the notices of each organisation in order of publication, per year."""
    counters: dict[tuple[str, int], int] = {}
    everything = [
        (event.published_on, f.family_id, f, event) for f in families for event in f.events
    ]
    for published, _, family, event in sorted(everything, key=lambda item: item[:2]):
        key = (family.organisation, published.year)
        counters[key] = counters.get(key, 0) + 1
        event.number = f"{counters[key]}/{published.year}"
        name = family.organisation.lower().replace(" ", "-")
        event.doc_id = f"{name}-{counters[key]}-{published.year}"


def make_families(split: str, settings: dict) -> list[Family]:
    rng = random.Random(f"{settings['seed']}-{split}")
    count = settings[f"{split}_families"]
    pairs = [(org, topic) for org in ORGANISATIONS[split] for topic in TOPICS]
    if count > len(pairs):
        raise ValueError(f"only {len(pairs)} different {split} families are possible")
    families = [
        make_family(rng, f"{split}-{i:02}", org, topic, settings)
        for i, (org, topic) in enumerate(rng.sample(pairs, count), start=1)
    ]
    number_notices(families)
    return families


def true_answer(family: Family, valid_at: date, known_at: date, who: str) -> Truth | None:
    """What the notices published by known_at really said about valid_at."""
    layers: dict[int, Event] = {}  # one layer of paint per notice, in order
    for position, event in enumerate(family.events):
        if event.published_on > known_at:
            break
        if event.kind == "correction":  # repaint the old layer, in its old place
            changes = {"doc_id": event.doc_id}
            if event.starts_on:
                changes["starts_on"] = event.starts_on
            if event.value:
                changes["value"] = event.value
            layers[event.acts_on] = layers[event.acts_on].model_copy(update=changes)
        elif event.kind == "withdrawal":  # scrape the layer off from that day on
            old = layers[event.acts_on]
            end = min(old.ends_on or date.max, event.starts_on)
            layers[event.acts_on] = old.model_copy(update={"ends_on": end})
        else:
            layers[position] = event

    answer = None
    for layer in layers.values():
        covers_day = layer.starts_on <= valid_at and (
            layer.ends_on is None or valid_at < layer.ends_on
        )
        if covers_day and layer.group in (None, who):
            answer = Truth(value=layer.value or "exempt", doc_id=layer.doc_id)
    return answer


def link_matters(family: Family, valid_at: date, known_at: date, who: str) -> bool:
    """True if misunderstanding ONE unclear correction or withdrawal changes the answer."""
    truth = true_answer(family, valid_at, known_at, who)
    for position, event in enumerate(family.events):
        if event.published_on > known_at:
            break
        if event.kind not in ("correction", "withdrawal") or event.link_type == "clear":
            continue
        for other in possible_targets(family.events[:position]):
            events = list(family.events)
            events[position] = event.model_copy(update={"acts_on": other})
            # A later notice may act on `other`; skip readings that contradict themselves.
            later_fixes = [e.acts_on for e in events[position + 1 :]
                           if e.kind in ("correction", "withdrawal")]  # fmt: skip
            if event.kind == "withdrawal" and other in later_fixes:
                continue
            misread = family.model_copy(update={"events": events})
            if true_answer(misread, valid_at, known_at, who).value != truth.value:
                return True
    return False
