"""Turns date wording into dates. Python decides every date; the LLM never does."""

import re
from dataclasses import dataclass
from datetime import date, timedelta

from timerag.models import FROM_THE_START

MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]  # fmt: skip
UNITS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"]
TEENS = [
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth",
    "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
]  # fmt: skip

DAY_WORDS = {word: day for day, word in enumerate(UNITS + TEENS, start=1)}
DAY_WORDS |= {"twentieth": 20, "thirtieth": 30, "thirty-first": 31}
DAY_WORDS |= {f"twenty-{word}": 20 + day for day, word in enumerate(UNITS, start=1)}

# Longest words first, so "twenty-first" is tried before "first".
_words = "|".join(sorted(DAY_WORDS, key=len, reverse=True))
WRITTEN_DATE = re.compile(
    rf"\b(?:(\d{{1,2}})\s*(?:st|nd|rd|th)?|({_words}))\s*(?:day\s+of\s+)?"
    rf"({'|'.join(MONTHS)})\s*,?\s*(\d{{4}})\b",
    re.IGNORECASE,
)
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DOTTED_DATE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b")  # day first


def find_dates(text: str) -> list[date]:
    """All real dates in the text, in order. Impossible dates are skipped, not repaired."""
    found = []
    for match in WRITTEN_DATE.finditer(text):
        number, word, month, year = match.groups()
        day = int(number) if number else DAY_WORDS[word.lower()]
        found.append((match.start(), int(year), MONTHS.index(month.lower()) + 1, day))
    for match in ISO_DATE.finditer(text):
        found.append((match.start(), *map(int, match.groups())))
    for match in DOTTED_DATE.finditer(text):
        day, month, year = map(int, match.groups())
        found.append((match.start(), year, month, day))

    dates = []
    for _, year, month, day in sorted(found):
        try:
            dates.append(date(year, month, day))
        except ValueError:
            continue
    return dates


@dataclass
class DateDecision:
    in_force_on: date | None
    applies_from: date | None
    applies_until: date | None
    note: str | None


def _single_date(phrase: str | None, published_on: date | None) -> tuple[date | None, str]:
    """Return (date, reason). The reason is only used when the date is null."""
    if not phrase:
        return None, "not stated"
    dates = set(find_dates(phrase))
    if len(dates) == 1:
        return dates.pop(), ""
    if len(dates) > 1:
        return None, "more than one date in the wording"
    if re.search(r"\bpublication\b", phrase, re.IGNORECASE):
        return published_on, "publication date unknown"
    return None, "wording has no readable date"


def decide_dates(
    start_phrase: str | None, end_phrase: str | None, published_on: date | None
) -> DateDecision:
    """Apply the project's date convention.

    A start date before publication is retroactive: it fills applies_from only.
    A start date on or after publication fills both in_force_on and applies_from.
    """
    notes = []

    applies_from, reason = _single_date(start_phrase, published_on)
    if applies_from is None:
        in_force_on = None
        notes += [f"in_force_on: {reason}", f"applies_from: {reason}"]
    elif published_on is None:
        in_force_on = None
        notes.append("in_force_on: publication date unknown")
    elif applies_from < published_on:
        in_force_on = None
        notes.append("in_force_on: not stated separately (retroactive)")
    else:
        in_force_on = applies_from

    applies_until, reason = _single_date(end_phrase, published_on)
    if applies_until is None:
        notes.append(f"applies_until: {reason}")
    elif not re.search(r"\bbefore\b", end_phrase, re.IGNORECASE):
        applies_until += timedelta(days=1)  # "till 31 May" still covers 31 May

    return DateDecision(in_force_on, applies_from, applies_until, "; ".join(notes) or None)


WITHDRAWN_FROM_START = re.compile(
    r"\bfrom the (?:very )?(?:start|beginning)\b|\bnever\b|\bab initio\b", re.IGNORECASE
)


def decide_withdrawal_dates(phrase: str | None, published_on: date | None) -> DateDecision:
    """No date given: the withdrawal counts from its publication. An unreadable one stays null."""
    if not phrase:
        note = "applies_from: not stated, so the publication date is used"
        return DateDecision(published_on, published_on, None, note)
    if WITHDRAWN_FROM_START.search(phrase):
        return DateDecision(None, FROM_THE_START, None, "applies_from: withdrawn from the start")
    return decide_dates(phrase, None, published_on)
