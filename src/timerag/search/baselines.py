"""The search of every method (PLAN.md section 7): with and without the date filter."""

from dataclasses import replace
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


def find_rule(
    question: str, known_at: date, notices: list[Notice], embedder: Embedder
) -> str | None:
    """M3 and Ours: which rule the question is about. None if nothing was published yet.

    Only the titles of the rules are searched. The dates and amounts inside a notice can make
    a notice about another rule look like a better match.
    """
    titles = {}
    for notice in published_by(notices, known_at):
        title = notice.provision.replace("-", " ")
        titles[notice.provision] = replace(notice, doc_id=notice.provision, text=title)
    best = search(question, list(titles.values()), embedder)
    return best[0] if best else None
