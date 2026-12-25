"""Builds the ID of the provision being changed, e.g. cgst-rules/rule-96/sub-rule-4.

Both extractors use this file, so their IDs are always written the same way.
data/templates/LABELLING.md describes the same format for hand labels.
"""

import re
from dataclasses import dataclass

from timerag.ingest.quotes import hide_quotes, quoted_spans
from timerag.ingest.split import DOC_NUMBER, number_id, slug

ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"]
TOP_KINDS = {"rule", "section", "form", "page"}  # always written first in an ID

NAMED_LAW = re.compile(r"((?:[A-Z][a-z]+(?: and| of)? )+)(Rules|Act|Regulations|Order)\b")
LABELLED = (
    r"(?P<kind>sub-rule|sub-section|sub-clause|sub-item|rule|section|clause|item|paragraph"
    r"|Explanation|Statement|page|line|column|serial (?:numbers?|no\.?))s?[\s-]*"
    r"(?:\((?P<bracket>[0-9A-Za-z]{1,5})\)|(?P<plain>\d+[A-Z]*(?:\.\d+)*)\b)"
)
FORM = r"FORM[\s-]+(?P<form>[A-Z]+(?:[\s–-]+[A-Z0-9]+)*)"
PROVISO = rf"(?:(?P<ordinal>{'|'.join(ORDINALS)}) )?(?P<proviso>proviso)\b"
UNIT = re.compile(rf"{FORM}|(?i:{LABELLED}|{PROVISO}|(?P<bare>Explanation|Table)\b)")
NEW_UNIT = re.compile(
    r"\bfollowing (sub-rule|sub-section|sub-clause|rule|section|clause|paragraph|proviso"
    r"|Explanation|form|statement)s?\b",
    re.I,
)
NEW_LABEL = re.compile(r"^[“‘]?(?:\((\d*[A-Za-z]*)\)|(\d+[A-Z]*(?:\.\d+)*)\.? )", re.M)


@dataclass
class Unit:
    kind: str
    label: str
    is_anchor: bool = False  # only says where to insert ("after clause (r)")

    @property
    def id(self) -> str:
        return slug(f"{self.kind} {self.label}")


def instrument_id(preamble: str, text: str) -> str | None:
    """ID of the document being changed: a numbered notification or a named law."""
    # The part before "hereby" only names the power being used.
    opening = re.split(r"\bhereby\b", preamble)[-1]
    for source in (opening, hide_quotes(text)):
        source = " ".join(source.split())
        if number := DOC_NUMBER.search(source):
            return number_id(number)
        if law := NAMED_LAW.search(source):
            initials = "".join(word[0] for word in law[1].split() if word[0].isupper())
            return slug(f"{initials} {law[2]}")
    return None


def find_units(text: str) -> list[Unit]:
    """Every provision named outside quotes, in reading order."""
    text = " ".join(hide_quotes(text).split())
    units = []
    for match in UNIT.finditer(text):
        if match["form"]:
            kind, label = "form", match["form"]
        elif match["proviso"]:
            word = (match["ordinal"] or "").lower()
            kind, label = "proviso", str(ORDINALS.index(word) + 1) if word else ""
        elif match["bare"]:
            kind, label = match["bare"].lower(), ""
        else:
            kind = match["kind"].lower()
            kind = "serial" if kind.startswith("serial") else kind
            label = match["bracket"] or match["plain"]
        before = text[: match.start()]
        if re.search(r"following $", before, re.I):
            continue  # "the following proviso" is new, not an existing place
        units.append(Unit(kind, label, bool(re.search(r"\bafter (the )?$", before, re.I))))
    return units


def _follows(previous: str, label: str) -> bool:
    """True for (6)->(7), (5A)->(5B) and (ia)->(ib)."""
    if previous.isdigit() and label.isdigit():
        return int(label) == int(previous) + 1
    return previous[:-1] == label[:-1] and ord(label[-1]) == ord(previous[-1]) + 1


def _new_units(text: str, units: list[Unit]) -> list[Unit]:
    """The provisions created by an insertion, read from the start of the quoted text."""
    named = NEW_UNIT.search(hide_quotes(text))
    if not named:
        return []
    kind = named[1].lower()
    if kind == "explanation":
        return [Unit(kind, "")]
    if kind == "proviso":
        anchor = next((u for u in units if u.is_anchor and u.kind == "proviso"), None)
        return [Unit(kind, str(int(anchor.label or 1) + 1) if anchor else "")]

    spans = quoted_spans(text)
    if not spans:
        return []
    quote = text[slice(*spans[-1])]
    if kind in ("form", "statement"):
        name = re.match(r"[“‘](?:FORM|Statement)[\s-]*([A-Z0-9 –-]+)", quote)
        return [Unit(kind, name[1])] if name else []
    labels: list[str] = []
    for match in NEW_LABEL.finditer(quote):
        label = match[1] or match[2]
        if label and (
            (not labels and match.start() == 0) or (labels and _follows(labels[-1], label))
        ):
            labels.append(label)
    return [Unit(kind, label) for label in labels]


def join_id(instrument: str | None, units: list[Unit]) -> str | None:
    if instrument is None:
        return None  # never guess which document is meant
    ordered = sorted(units, key=lambda unit: unit.kind not in TOP_KINDS)  # stable sort
    parts = list(dict.fromkeys(unit.id for unit in ordered))
    return "/".join([instrument, *parts])


def target_ids(preamble: str, context: str, text: str, relation: str) -> list[str | None]:
    """One ID per provision changed by the clause."""
    instrument = instrument_id(preamble, f"{context}\n{text}")
    units = find_units(f"{context}\n{text}")
    fixed = [unit for unit in units if not unit.is_anchor]

    if relation == "insert":
        new = _new_units(text, units)
        if new:
            return [join_id(instrument, [*fixed, unit]) for unit in new]
    if relation == "omit" and fixed:
        same_kind = [unit for unit in fixed if unit.kind == fixed[-1].kind]
        rest = [unit for unit in fixed if unit.kind != fixed[-1].kind]
        return [join_id(instrument, [*rest, unit]) for unit in same_kind]
    return [join_id(instrument, fixed)]
