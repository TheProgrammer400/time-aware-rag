"""Invents the hidden history of a rule, and reads the true answer from it.

This file must never import timerag.resolve. It finds answers in a different way:
it paints the notices onto a calendar in order, and later paint covers earlier paint.
"""

import random
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel

Kind = Literal["first", "change", "temporary", "exception", "correction"]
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
    starts_on: date | None = None  # null in a correction that only changes the value
    ends_on: date | None = None  # first day no longer covered
    value: str | None = None  # null in a correction that only changes the start date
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


def _event_kinds(rng: random.Random) -> list[str]:
    """The order of events. At least one change always reaches into the past."""
    changes = ["past change"] + [rng.choice(["past change", "change"]) for _ in range(2)]
    changes = changes[: rng.randint(2, 3)]
    rng.shuffle(changes)
    if rng.random() < 0.4:
        changes.append("temporary")
    if rng.random() < 0.4:
        changes.append("exception")
    if rng.random() < 0.6:
        # After two changes, so that a vague correction could mean either of them.
        changes.insert(rng.randint(2, len(changes)), "correction")
    return ["first", *changes]


def make_family(
    rng: random.Random, family_id: str, organisation: str, topic: str, link_shares: dict
) -> Family:
    pattern, numbers = TOPICS[topic]
    values = [pattern.format(n) for n in rng.sample(list(numbers), k=len(numbers))]
    published = date(rng.randint(2019, 2022), 1, 1) + days(rng, 0, 364)
    events: list[Event] = []

    for kind in _event_kinds(rng):
        if kind == "first":
            events.append(
                Event(kind="first", published_on=published, starts_on=published, value=values.pop())
            )
            continue
        published += days(rng, 40, 160)
        first_start = events[0].starts_on
        main = [i for i, e in enumerate(events) if e.kind in ("first", "change", "temporary")]
        event = Event(
            kind="change",
            published_on=published,
            starts_on=published + days(rng, 0, 45),
            acts_on=main[-1],
            link_type=rng.choices(list(link_shares), weights=list(link_shares.values()))[0],
        )
        if kind == "past change":
            event.starts_on = max(first_start + timedelta(days=1), published - days(rng, 20, 120))
        if kind == "temporary":
            event.kind = "temporary"
            event.ends_on = event.starts_on + days(rng, 30, 90)
        if kind == "exception":
            event.kind = "exception"
            event.group = rng.choice(GROUPS)
        if kind == "correction":
            event.kind = "correction"
            event.acts_on = rng.choice(main[1:])  # never the first notice
            old = events[event.acts_on]
            if rng.random() < 0.5:
                event.starts_on = None  # corrects the value
            else:
                shift = days(rng, 10, 28) * rng.choice([-1, 1])  # shorter than any temporary rule
                event.starts_on = max(first_start + timedelta(days=1), old.starts_on + shift)
        if event.kind in ("change", "temporary") or (
            event.kind == "correction" and event.starts_on is None
        ):
            event.value = values.pop()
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
    shares = {name: settings[name] for name in ("clear", "vague", "missing")}
    families = [
        make_family(rng, f"{split}-{i:02}", org, topic, shares)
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
