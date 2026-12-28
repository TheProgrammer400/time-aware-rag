"""Step 7: all four methods on the real orders, scored against the labels Shrey checked.

Run: uv run python -m timerag.ingest.orders
     uv run python -m timerag.extract.read_notices llama --split da
     uv run python -m timerag.evaluate.real_orders
Only data/gold/ is used for scoring. Results are counts, because 11 orders are a small check.
"""

import csv
import json
import shutil
from datetime import date, datetime

from timerag.answer.methods import System
from timerag.config import CONFIG_FILE, folder, load_config
from timerag.evaluate.bootstrap import both_right, right, wrong
from timerag.evaluate.compare import git
from timerag.evaluate.risk_coverage import save_table
from timerag.evaluate.run_methods import run, same_value
from timerag.generate.questions import Answer, Question
from timerag.models import Amendment, Link, read_csv

METHODS = ("M1", "M2", "M3", "Ours")
WHO = "Central Government employees"


def load_questions(rows: list[dict]) -> tuple[list[Question], dict[str, Answer]]:
    """Split the checked sheet into what the system may see and what only the scoring may see."""
    questions, keys = [], {}
    for row in rows:
        questions.append(
            Question(
                question_id=row["question_id"], text=row["text"], who=WHO,
                valid_at=date.fromisoformat(row["valid_at"]),
                known_at=date.fromisoformat(row["known_at"]),
            )
        )  # fmt: skip
        # Every order names the one before it, so the link type is the same for all.
        keys[row["question_id"]] = Answer(
            question_id=row["question_id"], pair_id=row["pair_id"], family_id="da",
            pair_kind=row["pair_kind"], hardest_link="clear", link_matters=False,
            expected_value=f"{row['expected_value']} of the Basic Pay",
            expected_doc_id=row["expected_doc_id"],
        )  # fmt: skip
    return questions, keys


def reading_rows(system: System, gold: list[Amendment], links: list[Link]) -> list[dict]:
    """For every order: was the rate, the start date and the changed order read correctly?"""
    found = {row.amendment_id: row for row in system.rows}
    targets = {link.source_id: link.target_id for link in links}
    rows = []
    for label in gold:
        name, row = label.amendment_id, found.get(label.amendment_id)
        rows.append({
            "order": name,
            "rate": row.new_text if row else None,
            "start_date": row.applies_from if row else None,
            "rate_right": row is not None and same_value(row.new_text, label.new_text),
            "start_right": row is not None and row.applies_from == label.applies_from,
            "link_right": row is not None and system.best[name].target_id == targets.get(name),
        })  # fmt: skip
    return rows


def of(counts: tuple[int, int]) -> str:
    return f"{counts[0]} of {counts[1]}"


def main() -> None:
    commit = {"commit": git("rev-parse", "HEAD") or None,
              "uncommitted_changes": bool(git("status", "--porcelain"))}  # fmt: skip
    config = load_config()
    gold = folder(config, "gold")
    with (gold / "da_questions.csv").open(newline="", encoding="utf-8-sig") as file:
        questions, keys = load_questions(list(csv.DictReader(file)))
    system = System(config, "da", config["llm"]["run_id"])
    for question in questions:  # first, so that the graphics card switches models only once
        system.embedder.embed_question(question.text)
    outputs = {method: run(system, method, questions, keys) for method in METHODS}
    reading = reading_rows(system, read_csv(gold / "da_amendments.csv", Amendment),
                           read_csv(gold / "da_links.csv", Link))  # fmt: skip

    lines = [f"Real orders: {len(system.notices)} orders, {len(questions)} questions", "",
             f"{'':<8}{'right order':<16}{'right rate':<16}{'both of a pair':<18}"
             f"{'wrong, of given':<18}used a future order"]  # fmt: skip
    for method, rows in outputs.items():
        rates = sum(row["right_value"] for row in rows), len(rows)
        leaks = sum(row["leak"] for row in rows), len(rows)
        lines.append(f"{method:<8}{of(right(rows)):<16}{of(rates):<16}{of(both_right(rows)):<18}"
                     f"{of(wrong(rows)):<18}{of(leaks)}")  # fmt: skip
    lines += ["", "Reading the orders:"]
    for name in ("rate_right", "start_right", "link_right"):
        lines.append(f"{name:<14}{of((sum(row[name] for row in reading), len(reading)))}")
    lines += ["", "The labels were drafted by an AI and checked by Shrey."]
    text = "\n".join(lines)
    print(text)

    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_step7_da"
    for method, rows in outputs.items():
        save_table(run_folder / f"{method}_outputs.csv", rows)
    save_table(run_folder / "reading.csv", reading)
    shutil.copytree(folder(config, "processed") / "da", run_folder / "orders")
    shutil.copytree(folder(config, "processed") / "notices" / "da", run_folder / "readings")
    shutil.copy(CONFIG_FILE, run_folder)
    shutil.copy(folder(config, "tuned") / "link_confidence.json", run_folder)
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")
    if commit["commit"] is None or commit["uncommitted_changes"]:
        print("Warning: the code is not fully committed, so this run cannot be traced exactly.")


if __name__ == "__main__":
    main()
