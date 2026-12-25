"""The SQLite tables, and the few queries the system needs.

Dates are stored as text like 2026-03-01, so comparing the text also compares the dates.
"""

import sqlite3
from datetime import date
from pathlib import Path

from timerag.models import Amendment, Clause, Document, Link, Row

TABLES = """
CREATE TABLE IF NOT EXISTS document (
    doc_id TEXT PRIMARY KEY, number TEXT, kind TEXT NOT NULL, title TEXT,
    published_on TEXT, source_url TEXT, sha256 TEXT NOT NULL, filename TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clause (
    clause_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES document(doc_id),
    label TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL,
    preamble TEXT, context TEXT, commencement TEXT
);
CREATE TABLE IF NOT EXISTS amendment (
    amendment_id TEXT NOT NULL, run_id TEXT NOT NULL, source_clause_id TEXT NOT NULL,
    target_provision_id TEXT, relation TEXT NOT NULL, new_text TEXT, scope TEXT,
    published_on TEXT, in_force_on TEXT, applies_from TEXT, applies_until TEXT,
    date_note TEXT, evidence_quote TEXT, confidence REAL,
    PRIMARY KEY (run_id, amendment_id)
);
CREATE TABLE IF NOT EXISTS link (
    run_id TEXT NOT NULL, source_id TEXT NOT NULL, target_id TEXT NOT NULL,
    PRIMARY KEY (run_id, source_id, target_id),
    FOREIGN KEY (run_id, source_id) REFERENCES amendment(run_id, amendment_id),
    FOREIGN KEY (run_id, target_id) REFERENCES amendment(run_id, amendment_id)
);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(TABLES)
    return db


def _save(db: sqlite3.Connection, table: str, rows: list[Row]) -> None:
    with db:  # save all rows or none
        for row in rows:
            values = row.model_dump(mode="json")
            names, marks = ", ".join(values), ", ".join("?" * len(values))
            db.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", list(values.values()))


def save_documents(db: sqlite3.Connection, rows: list[Document]) -> None:
    _save(db, "document", rows)


def save_clauses(db: sqlite3.Connection, rows: list[Clause]) -> None:
    _save(db, "clause", rows)


def save_amendments(db: sqlite3.Connection, rows: list[Amendment]) -> None:
    _save(db, "amendment", rows)


def save_links(db: sqlite3.Connection, rows: list[Link]) -> None:
    _save(db, "link", rows)


def load_known(
    db: sqlite3.Connection, run_id: str, provision_id: str, known_at: date
) -> tuple[list[Amendment], list[Link]]:
    """Everything about one rule that was already published on known_at.

    Later notices never leave the database. A notice with no publication date is left
    out too, because we cannot show that anyone could have read it.
    """
    rows = db.execute(
        "SELECT * FROM amendment WHERE run_id = ? AND target_provision_id = ? "
        "AND published_on <= ? ORDER BY published_on, amendment_id",
        (run_id, provision_id, known_at.isoformat()),
    )
    known = [Amendment.model_validate(dict(row)) for row in rows]
    ids = {amendment.amendment_id for amendment in known}
    rows = db.execute("SELECT * FROM link WHERE run_id = ?", (run_id,))
    links = [Link.model_validate(dict(row)) for row in rows]
    return known, [link for link in links if link.source_id in ids and link.target_id in ids]
