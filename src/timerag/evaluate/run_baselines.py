"""Runs M1 and M2 on the dev questions, prints their scores and saves everything.

Run: uv run python -m timerag.evaluate.run_baselines
Dev only, on purpose: the test split is opened once, in Step 6.
"""

import csv
import json
import shutil
from collections import defaultdict
from datetime import datetime

from timerag.config import CONFIG_FILE, folder, load_config
from timerag.evaluate.compare import git, percent
from timerag.extract.read_notices import load_notices
from timerag.generate.questions import LINK_ORDER, Answer, Question
from timerag.models import read_csv
from timerag.search.baselines import m1, m2
from timerag.search.embed import Embedder

METHODS = {"M1": m1, "M2": m2}
TOP = 5  # how many hits a normal RAG system would read


def check(question: Question, answer: Answer, hits: list[str], published: dict) -> dict:
    """One output row: what was picked for this question, and whether it was right."""
    late = [doc_id for doc_id in hits[:TOP] if published[doc_id] > question.known_at]
    return {
        "question_id": question.question_id,
        "pair_id": answer.pair_id,
        "pair_kind": answer.pair_kind,
        "hardest_link": answer.hardest_link,
        "link_matters": answer.link_matters,
        "expected": answer.expected_doc_id,
        "picked": hits[0] if hits else "",
        "right": bool(hits) and hits[0] == answer.expected_doc_id,
        "in_top": answer.expected_doc_id in hits[:TOP],
        "leak": bool(hits) and hits[0] in late,
        "leak_in_top": bool(late),
        "top": " ".join(hits[:TOP]),
    }


def count(rows: list[dict], name: str) -> list[int]:
    return [sum(row[name] for row in rows), len(rows)]


def summarise(rows: list[dict]) -> dict[str, list[int]]:
    """Every score as [how many, out of how many]."""
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row["right"])
    scores = {
        "correct version": count(rows, "right"),
        "both of a pair correct": [sum(all(pair) for pair in pairs.values()), len(pairs)],
        f"right notice in top {TOP}": count(rows, "in_top"),
        "future leak, picked": count(rows, "leak"),
        f"future leak, in top {TOP}": count(rows, "leak_in_top"),
    }
    for link_type in LINK_ORDER:
        group = [row for row in rows if row["hardest_link"] == link_type]
        scores[f"correct, hardest link {link_type}"] = count(group, "right")
    for matters in (True, False):
        group = [row for row in rows if row["link_matters"] == matters]
        name = "correct, link matters" if matters else "correct, link does not matter"
        scores[name] = count(group, "right")
    return scores


def main() -> None:
    commit = {"commit": git("rev-parse", "HEAD") or None,
              "uncommitted_changes": bool(git("status", "--porcelain"))}  # fmt: skip
    config = load_config()
    notices = load_notices(config, "dev")
    published = {notice.doc_id: notice.published_on for notice in notices}
    questions = read_csv(folder(config, "generated") / "dev" / "questions.csv", Question)
    answers = read_csv(folder(config, "hidden") / "dev" / "answers.csv", Answer)
    key = {answer.question_id: answer for answer in answers}
    embedder = Embedder(config["embedding"], folder(config, "processed") / "embedding_cache")

    outputs, metrics = {}, {}
    for name, method in METHODS.items():
        outputs[name] = [
            check(q, key[q.question_id], method(q.text, q.known_at, notices, embedder), published)
            for q in questions
        ]
        metrics[name] = summarise(outputs[name])

    lines = [f"Dev split, {len(questions)} questions, {len(notices)} notices", ""]
    lines.append(f"{'':<32}" + "".join(f"{name:<18}" for name in METHODS))
    for score in metrics["M1"]:
        cells = "".join(f"{percent(*metrics[name][score]):<18}" for name in METHODS)
        lines.append(f"{score:<32}{cells}")
    text = "\n".join(lines)
    print(text)

    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_step3_dev"
    run_folder.mkdir(parents=True)
    for name, rows in outputs.items():
        with (run_folder / f"{name}_outputs.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    shutil.copy(CONFIG_FILE, run_folder)
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")
    if commit["commit"] is None or commit["uncommitted_changes"]:
        print("Warning: the code is not fully committed, so this run cannot be traced exactly.")


if __name__ == "__main__":
    main()
