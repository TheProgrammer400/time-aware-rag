"""Runs one method on one question. The command line and the scoring code both use this."""

import json
from datetime import date

from timerag.answer.pick import pick
from timerag.config import folder
from timerag.db import connect
from timerag.extract.links import weigh_all
from timerag.extract.llm import LLM
from timerag.extract.read_notices import load_notices
from timerag.models import Amendment, LinkChoice, read_csv
from timerag.resolve.date_rule import Result
from timerag.resolve.possible_histories import many_histories
from timerag.resolve.single_history import one_history, save_history
from timerag.search.baselines import find_rule, m1, m2
from timerag.search.embed import Embedder


class System:
    """Everything the methods need, loaded once. `reader` says whose readings M3 and Ours use."""

    def __init__(self, config: dict, split: str, reader: str):
        processed = folder(config, "processed")
        self.reader = reader
        self.min_confidence = config["answer"]["min_confidence"]
        self.max_disagreement = config["answer"]["max_disagreement"]
        self.notices = load_notices(config, split)
        self.by_id = {notice.doc_id: notice for notice in self.notices}
        self.llm = LLM(config["llm"], processed / "llm_cache")
        self.embedder = Embedder(config["embedding"], processed / "embedding_cache")

        readings = processed / "notices" / split
        self.rows = read_csv(readings / f"{reader}_amendments.csv", Amendment)
        self.choices = read_csv(readings / f"{reader}_links.csv", LinkChoice)
        tables = json.loads((folder(config, "tuned") / "link_confidence.json").read_text())
        self.hits = {}  # searches already done, because several methods share the same search
        self.use_links(weigh_all(self.choices, tables[reader]))

    def use_links(self, weighed: dict[str, list[LinkChoice]]) -> None:
        """Set the possible links of every notice, most likely first. M3 uses only the first."""
        self.weighed = weighed
        self.best = {source: options[0] for source, options in weighed.items()}
        self.db = connect(":memory:")
        save_history(self.db, self.rows, self.best)

    def search(self, method: str, question: str, known_at: date) -> list[str] | str | None:
        """M1 and M2 get notices, best first. M3 and Ours get the rule the question is about.

        Only M1 searches everything. The others search what was published by known_at.
        """
        rank = {"M1": m1, "M2": m2}.get(method, find_rule)
        key = (rank, question, known_at)
        if key not in self.hits:
            self.hits[key] = rank(question, known_at, self.notices, self.embedder)
        return self.hits[key]

    def answer(
        self, method: str, question: str, valid_at: date, known_at: date, who: str
    ) -> tuple[Result, float | None]:
        """Return the result, and for M3 and Ours also how sure the method is."""
        found = self.search(method, question, known_at)
        if method in ("M1", "M2"):
            return pick(question, [self.by_id[doc_id] for doc_id in found], self.llm), None
        if found is None:
            return Result("no_rule", reason="nothing was published by then"), None
        # Search only says WHICH rule the question is about. The date rule does the rest.
        if method == "Ours":
            return many_histories(self.db, self.weighed, self.reader, found, valid_at, known_at,
                                  who, self.max_disagreement)  # fmt: skip
        return one_history(self.db, self.best, self.reader, found, valid_at, known_at, who,
                           self.min_confidence)  # fmt: skip
