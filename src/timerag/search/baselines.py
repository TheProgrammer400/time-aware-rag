"""The search half of M1 and M2 (PLAN.md section 7): with and without the date filter."""

from datetime import date

from timerag.extract.notices import Notice
from timerag.search.embed import Embedder
from timerag.search.hybrid import search


def published_by(notices: list[Notice], known_at: date) -> list[Notice]:
    """Only what could be read on known_at. An unknown publication date is left out."""
    return [n for n in notices if n.published_on is not None and n.published_on <= known_at]


def m1(question: str, known_at: date, notices: list[Notice], embedder: Embedder) -> list[str]:
    """Normal RAG: searches everything and ignores known_at."""
    return search(question, notices, embedder)


def m2(question: str, known_at: date, notices: list[Notice], embedder: Embedder) -> list[str]:
    """The filter comes BEFORE the search, so a later notice cannot even affect the ranking."""
    return search(question, published_by(notices, known_at), embedder)
