"""Reads a question: which day, known by when, and for whom.

llama only copies the words. Python turns them into dates.
"""

import json
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel

from timerag.extract.dates import find_dates
from timerag.extract.llm import LLM


@dataclass
class Asked:
    valid_at: date  # the day the question is about
    known_at: date  # only notices published by this day may be used
    who: str


class CopiedWords(BaseModel):
    """An empty string means "not stated"."""

    known_phrase: str
    day_phrase: str
    group: str


PROMPT = """Copy words out of a question about an office rule. Copy the exact words.
Never invent anything. Use "" when something is not stated. Do not answer the question.

- known_phrase: the words that say up to which date notices may be used
- day_phrase: the words with the day the person wants to know the rule for
- group: the people the question is about

Example question:
Using notices issued until 9 June 2014, what was the canteen price at Hill Office for guests on
2 May 2013?
Example reply:
{{"known_phrase": "until 9 June 2014", "day_phrase": "on 2 May 2013", "group": "guests"}}

Example question:
What was the canteen price at Hill Office on 7 March 2012?
Example reply:
{{"known_phrase": "", "day_phrase": "on 7 March 2012", "group": ""}}

Reply with JSON that fits this schema:
{schema}

Question:
{text}"""


def _plain(text: str) -> str:
    return " ".join(text.split()).lower()


def _one_date(phrase: str, default: date) -> date:
    if not phrase:
        return default
    dates = set(find_dates(phrase))
    if len(dates) != 1:
        raise ValueError(f"cannot read one date from the words {phrase!r}")
    return dates.pop()


def read_question(text: str, llm: LLM, today: date) -> Asked:
    """Without a date the question is about today. Raises ValueError if a date is unreadable."""
    prompt = PROMPT.format(schema=json.dumps(CopiedWords.model_json_schema()), text=text)
    copied = llm.ask(prompt, CopiedWords)
    # Words that are not really in the question were invented, so they are thrown away.
    known, day, group = (
        words if _plain(words) in _plain(text) else ""
        for words in (copied.known_phrase, copied.day_phrase, copied.group)
    )
    known_at = _one_date(known, today)
    return Asked(_one_date(day, known_at), known_at, group or "everyone")
