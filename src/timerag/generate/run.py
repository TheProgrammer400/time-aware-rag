"""Writes the whole generated dataset.

Run: uv run python -m timerag.generate.run
Same seed and settings, same files.
"""

import hashlib
import json
import random
import shutil

from timerag.config import folder, load_config
from timerag.generate.notices import write_notice
from timerag.generate.questions import Answer, Question, make_questions
from timerag.generate.timeline import Family, make_families
from timerag.models import Document, write_csv


def build(split: str, settings: dict):
    """Return (families, {doc_id: text}, documents, questions, answers) for one split."""
    families = make_families(split, settings)
    rng = random.Random(f"{settings['seed']}-{split}-text")
    texts, documents = {}, []
    for family in families:
        for event in family.events:
            text = write_notice(rng, split, family, event)
            texts[event.doc_id] = text
            documents.append(_document(family, event, text))
    documents.sort(key=lambda document: (document.published_on, document.doc_id))
    wanted = {"changed": settings["changed_pairs_per_family"],
              "same": settings["same_pairs_per_family"]}  # fmt: skip
    exempt_rng = random.Random(f"{settings['seed']}-{split}-exempt")
    questions, answers = make_questions(
        rng, families, wanted, exempt_rng, settings["exempt_pairs_per_exception"]
    )
    return families, texts, documents, questions, answers


def _document(family: Family, event, text: str) -> Document:
    """Only facts printed on the notice. The true kind and link stay hidden."""
    return Document(
        doc_id=event.doc_id,
        number=event.number,
        kind="corrigendum" if event.kind == "correction" else "notice",
        title=f"{family.organisation}: {family.topic}",
        published_on=event.published_on,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        filename=f"{event.doc_id}.txt",
    )


def main() -> None:
    config = load_config()
    for split in ("dev", "test"):
        families, texts, documents, questions, answers = build(split, config["generate"])
        visible = folder(config, "generated") / split
        hidden = folder(config, "hidden") / split
        for old in (visible, hidden):  # both folders hold only files made by this script
            shutil.rmtree(old, ignore_errors=True)
        (visible / "notices").mkdir(parents=True)
        for doc_id, text in texts.items():
            (visible / "notices" / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        write_csv(visible / "documents.csv", Document, documents)
        write_csv(visible / "questions.csv", Question, questions)
        write_csv(hidden / "answers.csv", Answer, answers)
        timelines = [family.model_dump(mode="json") for family in families]
        (hidden / "timelines.json").write_text(json.dumps(timelines, indent=1))
        print(
            f"{split}: {len(families)} families, {len(texts)} notices, {len(questions)} questions"
        )


if __name__ == "__main__":
    main()
