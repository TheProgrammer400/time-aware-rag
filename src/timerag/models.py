"""The data models from PLAN.md section 5, plus helpers to save them as CSV."""

import csv
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

Relation = Literal["insert", "substitute", "omit", "correct", "supersede", "exempt", "withdraw"]

# applies_from of a withdrawal that says "from the start": earlier than any real day.
FROM_THE_START = date.min


class Row(BaseModel):
    """Base for anything stored as a CSV row. An empty cell means null."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def empty_is_null(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value


class Document(Row):
    doc_id: str
    number: str | None = None
    kind: str
    title: str | None = None
    published_on: date | None = None
    source_url: str | None = None
    sha256: str
    filename: str


class Clause(Row):
    clause_id: str
    doc_id: str
    label: str
    page: int
    text: str
    # Extra text a reader needs to understand the clause on its own:
    preamble: str | None = None  # opening paragraph, names the document being changed
    context: str | None = None  # opening lines of the parent clauses
    commencement: str | None = None  # the document's "shall come into force" clause


class Amendment(Row):
    amendment_id: str
    run_id: str
    source_clause_id: str
    target_provision_id: str | None = None
    relation: Relation
    new_text: str | None = None
    scope: str | None = None
    published_on: date | None = None
    in_force_on: date | None = None
    applies_from: date | None = None
    applies_until: date | None = None
    date_note: str | None = None  # why a date is null
    evidence_quote: str | None = None
    confidence: float | None = None


class Link(Row):
    """The source amendment changes, corrects or makes an exception to the target."""

    run_id: str
    source_id: str
    target_id: str


class LinkChoice(Row):
    """One possible target for a notice. target_id is null for "acts on no earlier notice"."""

    run_id: str
    source_id: str
    target_id: str | None = None
    group: str  # "change", "correction" or "withdrawal"
    basis: str  # why this target is possible, e.g. "named" or "latest"
    confidence: float | None = None


def write_csv(path: Path, model: type[Row], rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(model.model_fields))
        writer.writeheader()
        writer.writerows(row.model_dump(mode="json") for row in rows)


def read_csv(path: Path, model: type[Row]) -> list:
    """Read rows, and say which line is wrong if one does not fit the model."""
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for number, record in enumerate(csv.DictReader(file), start=1):
            try:
                rows.append(model.model_validate(record))
            except ValueError as error:
                raise ValueError(f"{path.name}, data row {number}: {error}") from error
    return rows
