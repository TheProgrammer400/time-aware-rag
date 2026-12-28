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
from timerag.resolve.single_history import best_links, one_history, save_history
from timerag.search.baselines import m1, m2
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
        rows = read_csv(readings / f"{reader}_amendments.csv", Amendment)
        choices = read_csv(readings / f"{reader}_links.csv", LinkChoice)
        tables = json.loads((folder(config, "tuned") / "link_confidence.json").read_text())
        self.best = best_links(choices, tables[reader])
        self.weighed = weigh_all(choices, tables[reader])
        self.db = connect(":memory:")
        save_history(self.db, rows, self.best)

    def answer(
        self, method: str, question: str, valid_at: date, known_at: date, who: str
    ) -> tuple[Result, float | None]:
        """Return the result, and for M3 and Ours also how sure the method is."""
        search = m1 if method == "M1" else m2  # M3 and Ours also search only known notices
        hits = search(question, known_at, self.notices, self.embedder)
        if method in ("M1", "M2"):
            return pick(question, [self.by_id[doc_id] for doc_id in hits], self.llm), None
        if not hits:
            return Result("no_rule", reason="nothing was published by then"), None
        # Search only says WHICH rule the question is about. The date rule does the rest.
        provision = self.by_id[hits[0]].provision
        if method == "Ours":
            return many_histories(self.db, self.weighed, self.reader, provision, valid_at, known_at,
                                  who, self.max_disagreement)  # fmt: skip
        return one_history(self.db, self.best, self.reader, provision, valid_at, known_at, who,
                           self.min_confidence)  # fmt: skip
