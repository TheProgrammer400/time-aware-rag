"""Writes the text of each notice from the hidden timeline."""

import random
from datetime import date, timedelta

from timerag.generate.timeline import Event, Family
from timerag.models import FROM_THE_START

# Test uses different sentences from dev, so patterns tuned on dev cannot simply be reused.
WORDINGS = {
    "dev": {
        "refer": ["In partial modification of {ref}, ", "With reference to {ref}, "],
        "vague": ["the earlier notice on this subject", "the notice issued previously"],
        "rule": ["the {topic} shall be {value}.", "the {topic} is fixed at {value}."],
        "start": ["This shall apply with effect from {day}.", "This comes into force on {day}."],
        "end": ["This is temporary and applies up to and including {day}."],
        "exception": ["{group} are exempt from the {topic}."],
        "correct_start": ["the date of effect shall be read as {day}."],
        "correct_value": ["the {topic} shall be read as {value}."],
        "withdraw": ["{ref} is withdrawn."],
        "withdraw_on": ["{ref} is withdrawn with effect from {day}."],
        "withdraw_from_start": ["{ref} is withdrawn from the start.",
                                "{ref} is withdrawn and shall be treated as never issued."],
    },
    "test": {
        "refer": ["Further to {ref}, ", "In amendment of {ref}, "],
        "vague": ["a previous communication in this matter", "the orders already in circulation"],
        "rule": ["the {topic} stands revised to {value}.", "the {topic} will now be {value}."],
        "start": ["The effective date is {day}.", "It is applicable from {day}."],
        "end": ["This arrangement will last until the end of {day}."],
        "exception": ["the {topic} does not apply to {group}."],
        "correct_start": ["the effective date was misprinted; the correct date is {day}."],
        "correct_value": ["the {topic} was misprinted; the correct figure is {value}."],
        "withdraw": ["{ref} stands cancelled."],
        "withdraw_on": ["{ref} stands cancelled as of {day}."],
        "withdraw_from_start": ["{ref} stands cancelled, as if it had never been made."],
    },
}  # fmt: skip


def write_day(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def write_notice(rng: random.Random, split: str, family: Family, event: Event) -> str:
    wordings = WORDINGS[split]

    def pick(name: str, **values) -> str:
        return rng.choice(wordings[name]).format(topic=family.topic, **values)

    reference = ""
    if event.link_type == "clear":
        old = family.events[event.acts_on]
        reference = f"Notice No. {old.number} dated {write_day(old.published_on)}"
    elif event.link_type == "vague":
        reference = pick("vague")

    if event.kind == "withdrawal" and event.starts_on == FROM_THE_START:
        main = pick("withdraw_from_start", ref=reference)
    elif event.kind == "withdrawal" and event.starts_on == event.published_on:
        main = pick("withdraw", ref=reference)  # no date: it counts from its publication
    elif event.kind == "withdrawal":
        main = pick("withdraw_on", ref=reference, day=write_day(event.starts_on))
    elif event.kind == "exception":
        main = pick("exception", group=event.group)
    elif event.kind == "correction" and event.starts_on:
        main = pick("correct_start", day=write_day(event.starts_on))
    elif event.kind == "correction":
        main = pick("correct_value", value=event.value)
    else:
        main = pick("rule", value=event.value)
    if reference and event.kind != "withdrawal":
        main = pick("refer", ref=reference) + main
    # For a missing link nothing is added: the notice stays silent about the earlier one.

    paragraphs = [main[0].upper() + main[1:]]
    if event.kind not in ("correction", "withdrawal"):
        paragraphs.append(pick("start", day=write_day(event.starts_on)))
    if event.ends_on:
        paragraphs.append(pick("end", day=write_day(event.ends_on - timedelta(days=1))))

    lines = [
        family.organisation.upper(),
        "CORRIGENDUM" if event.kind == "correction" else "NOTICE",
        f"No. {event.number}",
        f"Dated: {write_day(event.published_on)}",
        f"Subject: {family.topic.capitalize()}",
        "",
        *(f"{number}. {text}" for number, text in enumerate(paragraphs, start=1)),
    ]
    return "\n".join(lines) + "\n"
