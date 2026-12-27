"""Finds the notices that fit a question: by words, by meaning, then both lists combined."""

import re

import numpy as np
from rank_bm25 import BM25Plus

from timerag.extract.notices import Notice
from timerag.search.embed import Embedder

RANK_CONSTANT = 60  # the usual value for rank fusion; it softens the lead of the first place


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ranked(notices: list[Notice], scores) -> list[str]:
    """Notice ids, best score first. Equal scores are ordered by id, so runs are repeatable."""
    pairs = zip(notices, scores, strict=True)
    return [n.doc_id for n, _ in sorted(pairs, key=lambda pair: (-pair[1], pair[0].doc_id))]


def rank_by_words(question: str, notices: list[Notice]) -> list[str]:
    # BM25Plus, because plain BM25 gives common words a negative weight in a small collection.
    return ranked(notices, BM25Plus([words(n.text) for n in notices]).get_scores(words(question)))


def rank_by_meaning(question: str, notices: list[Notice], embedder: Embedder) -> list[str]:
    """Cosine similarity: how much the two lists of numbers point the same way."""
    documents = np.array(embedder.embed_documents([n.text for n in notices]))
    query = np.array(embedder.embed_question(question))
    lengths = np.linalg.norm(documents, axis=1) * np.linalg.norm(query)
    return ranked(notices, documents @ query / lengths)


def fuse(rankings: list[list[str]]) -> list[str]:
    """Rank fusion: each list gives a notice 1 / (60 + its place), and the points are added."""
    points: dict[str, float] = {}
    for ranking in rankings:
        for place, doc_id in enumerate(ranking, start=1):
            points[doc_id] = points.get(doc_id, 0) + 1 / (RANK_CONSTANT + place)
    return sorted(points, key=lambda doc_id: (-points[doc_id], doc_id))


def search(question: str, notices: list[Notice], embedder: Embedder) -> list[str]:
    """All given notices, best match first."""
    if not notices:
        return []
    return fuse([rank_by_words(question, notices), rank_by_meaning(question, notices, embedder)])
