"""Extractor 1: fixed patterns, no AI. Gives the same Amendment rows as the LLM one."""

import re
from datetime import date

from timerag.extract.dates import decide_dates, find_dates
from timerag.extract.target import target_ids
from timerag.ingest.quotes import hide_quotes, quoted_spans
from timerag.models import Amendment, Clause

RUN_ID = "regex"

# Tried in this order. Each pattern is searched outside quoted text only.
RELATIONS = [
    ("insert", r"\b(?:inserted|added)\b"),
    ("substitute", r"\bsubstituted\b"),
    ("omit", r"\b(?:omitted|deleted)\b"),
    ("supersede", r"\b(?:supersession|supersedes?|superseded|rescinds?|rescinded)\b"),
    ("exempt", r"\bexempt(?:s|ed)?\b"),
    ("correct", r"\bread\b"),
]
START = re.compile(r"\b(?:with effect from|into force|into effect)\b[^;“”]*", re.I)
END = re.compile(r"\b(?:till|until|up ?to|before)\b[^;“”]*", re.I)
SCOPE = re.compile(r"\b(?:in respect of|in relation to|in the case of)\b[^,;“”]*", re.I)


def _find(pattern: re.Pattern, text: str) -> str | None:
    match = pattern.search(text)
    return match[0].strip() if match else None


def _new_text(text: str, relation: str) -> str | None:
    """The last quoted passage is the new wording; the first is the old wording."""
    spans = quoted_spans(text)
    if relation in ("omit", "supersede") or not spans:
        return None
    start, end = spans[-1]
    return text[start:end].strip("“”‘’")


def _evidence(text: str, pattern: str) -> str:
    """The clause up to its instruction word, copied exactly."""
    spans = quoted_spans(text)
    for match in re.finditer(pattern, text, re.I):
        if not any(start <= match.start() < end for start, end in spans):
            return text[: match.end()]
    return text


def extract(clause: Clause, published_on: date | None) -> list[Amendment]:
    outside = hide_quotes(clause.text)
    found = next(((r, p) for r, p in RELATIONS if re.search(p, outside, re.I)), None)
    if not found:
        return []
    relation, pattern = found

    # A date in the clause (or its parents) beats the general commencement clause.
    own_words = " ".join(f"{hide_quotes(clause.context or '')}\n{outside}".split())
    start = _find(START, own_words)
    if not start or not find_dates(start):
        start = _find(START, " ".join((clause.commencement or "").split()))
    end = _find(END, own_words)
    if end and not find_dates(end):
        end = None
    dates = decide_dates(start, end, published_on)

    targets = target_ids(clause.preamble or "", clause.context or "", clause.text, relation)
    return [
        Amendment(
            amendment_id=f"{RUN_ID}:{clause.clause_id}:{number}",
            run_id=RUN_ID,
            source_clause_id=clause.clause_id,
            target_provision_id=target,
            relation=relation,
            new_text=_new_text(clause.text, relation),
            scope=_find(SCOPE, own_words),
            published_on=published_on,
            in_force_on=dates.in_force_on,
            applies_from=dates.applies_from,
            applies_until=dates.applies_until,
            date_note=dates.note,
            evidence_quote=_evidence(clause.text, pattern),
        )
        for number, target in enumerate(targets, start=1)
    ]
