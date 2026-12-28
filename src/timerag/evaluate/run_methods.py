"""Runs the methods on the dev questions, prints their scores and saves everything.

Run: uv run python -m timerag.evaluate.run_methods
Dev only, on purpose: the test split is opened once, in Step 6.
All methods get the two dates and the group as given, so only the methods are compared.
How well llama reads these from the question text is scored separately, on the last lines.
"""

import csv
import json
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

from timerag.answer.methods import System
from timerag.answer.question import read_question
from timerag.config import CONFIG_FILE, folder, load_config
from timerag.evaluate.compare import git, normal, percent
from timerag.generate.questions import LINK_ORDER, Answer, Question
from timerag.models import read_csv
from timerag.resolve.date_rule import Result


def same_value(said: str | None, expected: str) -> bool:
    """The numbers must be equal. A unit may be left out, but a different unit is wrong."""

    def parts(text: str | None) -> tuple[list[str], set[str]]:
        text = (text or "").lower().replace(",", "").replace("₹", "rs ")
        text = re.sub(r"per ?cent\b", "%", text)
        return re.findall(r"\d+", text), set(re.findall(r"[a-z]+|%", text))

    numbers, units = parts(said)
    right_numbers, right_units = parts(expected)
    if expected == "exempt":
        return "exempt" in units and "not" not in units and not numbers
    return numbers == right_numbers and units <= right_units


def check(
    question: Question, key: Answer, result: Result, confidence: float | None, published: dict
) -> dict:
    """One output row: what the method said, and whether it was right."""
    picked = result.amendment_id
    return {
        "question_id": question.question_id,
        "family_id": key.family_id,
        "pair_id": key.pair_id,
        "pair_kind": key.pair_kind,
        "hardest_link": key.hardest_link,
        "link_matters": key.link_matters,
        "status": result.status,
        "expected_notice": key.expected_doc_id,
        "picked_notice": picked,
        "expected_value": key.expected_value,
        "value": result.value,
        "confidence": confidence,
        "right_notice": picked == key.expected_doc_id,
        "right_value": same_value(result.value, key.expected_value),
        "leak": picked is not None and published[picked] > question.known_at,
        "reason": result.reason,
    }


def summarise(rows: list[dict]) -> dict[str, list[int]]:
    """Every score as [how many, out of how many]."""

    def count(name: str, group: list[dict]) -> list[int]:
        return [sum(row[name] for row in group), len(group)]

    pairs = defaultdict(list)
    for row in rows:
        if row["pair_kind"] != "exempt":  # those pairs differ in the group, not in known_at
            pairs[row["pair_id"]].append(row["right_notice"])
    answered = [row for row in rows if row["status"] == "answer"]
    scores = {
        "right notice": count("right_notice", rows),
        "right value": count("right_value", rows),
        "both of a pair right": [sum(all(pair) for pair in pairs.values()), len(pairs)],
        "answered": [len(answered), len(rows)],
        "right notice, of those answered": count("right_notice", answered),
        "used a future notice": count("leak", rows),
    }
    for link in LINK_ORDER:
        group = [row for row in rows if row["hardest_link"] == link]
        scores[f"right notice, link {link}"] = count("right_notice", group)
    exempt = [row for row in rows if row["pair_kind"] == "exempt"]
    for name, wanted in [("exempt group", True), ("same day, others", False)]:
        group = [row for row in exempt if (row["expected_value"] == "exempt") == wanted]
        scores[f"right notice, {name}"] = count("right_notice", group)
    for matters in (True, False):
        group = [row for row in rows if row["link_matters"] == matters]
        name = "link matters" if matters else "link does not matter"
        scores[f"right notice, {name}"] = count("right_notice", group)
    return scores


def run(system: System, method: str, questions: list[Question], keys: dict) -> list[dict]:
    """Ask one method all the questions. `keys` holds the right answers, by question id."""
    published = {notice.doc_id: notice.published_on for notice in system.notices}

    def ask(question: Question) -> tuple[Result, float | None]:
        try:
            return system.answer(
                method, question.text, question.valid_at, question.known_at, question.who
            )
        except ValueError as error:  # llama's reply did not fit the schema
            return Result("not_sure", reason=f"failed reply: {error}"), None

    if method in ("M3", "Ours"):  # no llama needed, and SQLite must stay in one thread
        results = [ask(question) for question in questions]
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(ask, questions))
    return [
        check(question, keys[question.question_id], *result, published)
        for question, result in zip(questions, results, strict=True)
    ]


def score_question_reader(questions: list[Question], llm) -> dict[str, list[int]]:
    """How often llama copied the right words. An unreadable question counts as wrong."""

    def read(question: Question) -> dict[str, bool]:
        try:
            asked = read_question(question.text, llm, date.today())
        except ValueError:
            return dict.fromkeys(["valid_at", "known_at", "who"], False)
        return {
            "valid_at": asked.valid_at == question.valid_at,
            "known_at": asked.known_at == question.known_at,
            "who": normal(asked.who) == normal(question.who),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(read, questions))
    return {name: [sum(row[name] for row in found), len(found)] for name in found[0]}


def main() -> None:
    commit = {"commit": git("rev-parse", "HEAD") or None,
              "uncommitted_changes": bool(git("status", "--porcelain"))}  # fmt: skip
    config = load_config()
    llama = config["llm"]["run_id"]
    systems = {reader: System(config, "dev", reader) for reader in (llama, "regex")}
    runs = {"M1": ("M1", llama), "M2": ("M2", llama),
            "M3": ("M3", llama), "Ours": ("Ours", llama),
            "M3 (regex)": ("M3", "regex"), "Ours (regex)": ("Ours", "regex")}  # fmt: skip
    questions = read_csv(folder(config, "generated") / "dev" / "questions.csv", Question)
    answers = read_csv(folder(config, "hidden") / "dev" / "answers.csv", Answer)
    keys = {answer.question_id: answer for answer in answers}

    # All embeddings first: a small graphics card cannot hold both models at the same time.
    for question in questions:
        systems[llama].embedder.embed_question(question.text)

    outputs, metrics = {}, {}
    for name, (method, reader) in runs.items():
        outputs[name] = run(systems[reader], method, questions, keys)
        metrics[name] = summarise(outputs[name])
        print(f"{name} done", flush=True)

    lines = [f"\nDev split, {len(questions)} questions, {len(systems[llama].notices)} notices", ""]
    lines.append(f"{'':<36}" + "".join(f"{name:<18}" for name in runs))
    for score in metrics["M1"]:
        cells = "".join(f"{percent(*metrics[name][score]):<18}" for name in runs)
        lines.append(f"{score:<36}{cells}")
    reader_scores = score_question_reader(questions, systems[llama].llm)
    metrics["question reader"] = reader_scores
    lines.append("\nllama reading the question text:")
    lines += [f"{name:<36}{percent(*score)}" for name, score in reader_scores.items()]
    text = "\n".join(lines)
    print(text)

    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_step5_dev"
    run_folder.mkdir(parents=True)
    for name, rows in outputs.items():
        file_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        with (run_folder / f"{file_name}_outputs.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    shutil.copy(CONFIG_FILE, run_folder)
    shutil.copy(folder(config, "tuned") / "link_confidence.json", run_folder)
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")
    if commit["commit"] is None or commit["uncommitted_changes"]:
        print("Warning: the code is not fully committed, so this run cannot be traced exactly.")


if __name__ == "__main__":
    main()
