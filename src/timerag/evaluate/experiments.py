"""Step 6: every table of the report, made by one script.

Run: uv run python -m timerag.evaluate.experiments
The test split needs `--split test`. It is scored once, and never before Shrey says so.

1. All 4 methods, with the links the system read and with the true links.
2. Ours with one part removed at a time.
3. The same scores per link type, the risk-coverage curves and the reading scores.
"""

import argparse
import copy
import json
import shutil
from datetime import date, datetime
from itertools import groupby
from pathlib import Path

from timerag.answer.methods import System
from timerag.config import CONFIG_FILE, folder, load_config
from timerag.evaluate.bootstrap import (
    both_right,
    difference,
    draw_families,
    interval,
    right,
    wrong,
)
from timerag.evaluate.compare import git, percent
from timerag.evaluate.risk_coverage import area, curve, draw, save_table
from timerag.evaluate.run_methods import run, summarise
from timerag.evaluate.score_notices import (
    load_truth,
    report_run,
    score_links,
    score_links_with,
)
from timerag.evaluate.true_rows import RUN_ID
from timerag.generate.questions import Answer, Question
from timerag.models import Link, LinkChoice, read_csv

METRICS = {"right notice": right, "both of a pair right": both_right, "wrong, of given": wrong}
Weighed = dict[str, list[LinkChoice]]


def certain(source: str, target: str | None, run_id: str, basis: str) -> list[LinkChoice]:
    """A list with a single link that nobody doubts."""
    return [LinkChoice(run_id=run_id, source_id=source, target_id=target, group="change",
                       basis=basis, confidence=1)]  # fmt: skip


def true_choices(read: list[str], links: list[Link], run_id: str) -> Weighed:
    """The true link of every notice in `read`. Dates and values stay as the system read them."""
    targets = {link.source_id: link.target_id for link in links if link.target_id in read}
    return {source: certain(source, targets.get(source), run_id, "true") for source in read}


def always_the_latest(choices: list[LinkChoice]) -> Weighed:
    """Links removed: every notice is taken to act on the one just before it.

    So the newest notice that covers the day wins. `choices` lists older notices oldest first.
    """
    weighed = {}
    for source, group in groupby(choices, key=lambda choice: choice.source_id):
        options = list(group)
        targets = [option.target_id for option in options if option.target_id is not None]
        latest = targets[-1] if targets else None
        weighed[source] = certain(source, latest, options[0].run_id, "latest")
    return weighed


def check_test_is_unused(results: Path, uncommitted: bool) -> None:
    if list(results.glob("*_step6_test")):
        raise SystemExit("The test split was already scored. It may be scored only once.")
    if uncommitted:
        raise SystemExit("Commit everything first, so the test run can be traced to its code.")


def variant(system: System, weighed: Weighed | None = None, never_refuse: bool = False) -> System:
    """A copy of the system with other links, or without "not sure" for doubtful links."""
    changed = copy.copy(system)
    if weighed is not None:
        changed.use_links(weighed)
    if never_refuse:
        changed.min_confidence, changed.max_disagreement = 0.0, 1.0
    return changed


def without_known_at(questions: list[Question], last_day: date) -> list[Question]:
    """The same questions, but the system may use every notice, also later ones."""
    return [question.model_copy(update={"known_at": last_day}) for question in questions]


def run_all(systems: dict[str, System], llama: str, questions, keys, true_links) -> dict:
    """Run name -> its output rows. "Ours, neither" has no known_at and is never not sure."""
    system = systems[llama]
    read = [row.amendment_id for row in system.rows]
    with_truth = variant(system, true_choices(read, true_links, llama))
    open_system = variant(system, never_refuse=True)
    outputs = {
        "M1": run(system, "M1", questions, keys),
        "M2": run(system, "M2", questions, keys),
        "M3": run(system, "M3", questions, keys),
        "Ours": run(system, "Ours", questions, keys),
        "M3, true links": run(with_truth, "M3", questions, keys),
        "Ours, true links": run(with_truth, "Ours", questions, keys),
        "Ours, no links": run(variant(system, always_the_latest(system.choices)), "Ours",
                              questions, keys),
        "Ours, never not sure": run(open_system, "Ours", questions, keys),
        "M3, never not sure": run(open_system, "M3", questions, keys),
        "M3, regex": run(systems["regex"], "M3", questions, keys),
        "Ours, regex": run(systems["regex"], "Ours", questions, keys),
    }  # fmt: skip
    last_day = max(notice.published_on for notice in system.notices)
    later_questions = without_known_at(questions, last_day)
    published = {notice.doc_id: notice.published_on for notice in system.notices}
    known_at = {question.question_id: question.known_at for question in questions}
    for name, used in [("Ours, no known_at", system),
                       ("Ours, neither", open_system)]:  # fmt: skip
        outputs[name] = run(used, "Ours", later_questions, keys)
        for row in outputs[name]:  # a leak is judged by the day in the real question
            picked = row["picked_notice"]
            row["leak"] = picked is not None and published[picked] > known_at[row["question_id"]]
    return outputs


COMPARED = [
    ("M2", "M1"), ("M3", "M2"), ("Ours", "M2"), ("Ours", "M3"),
    ("Ours, never not sure", "M3, never not sure"), ("Ours, true links", "Ours"),
    ("Ours", "Ours, no known_at"), ("Ours", "Ours, never not sure"),
    # Removing links or known_at also changes how often it refuses. Here neither side refuses.
    ("Ours, never not sure", "Ours, no links"), ("Ours, never not sure", "Ours, neither"),
]  # fmt: skip


def score_tables(outputs: dict, draws: list[list[str]]) -> tuple[list[dict], list[dict]]:
    """Table 1: every score with its interval. Table 2: differences between two runs."""
    scores, gaps = [], []
    for name, rows in outputs.items():
        for title, metric in METRICS.items():
            count, total = metric(rows)
            low, high = interval(rows, metric, draws)
            scores.append({"run": name, "score": title, "count": count, "total": total,
                           "low": low, "high": high})  # fmt: skip
    for first, second in COMPARED:
        for title, metric in METRICS.items():
            gap, low, high = difference(outputs[first], outputs[second], metric, draws)
            gaps.append({"first": first, "second": second, "score": title, "difference": gap,
                         "low": low, "high": high, "could_be_luck": low <= 0 <= high})  # fmt: skip
    return scores, gaps


def score_cell(row: dict) -> str:
    text = percent(row["count"], row["total"])
    return text if row["low"] is None else f"{text} [{row['low']:.0%} to {row['high']:.0%}]"


def score_lines(scores: list[dict], gaps: list[dict]) -> list[str]:
    lines = ["", "SCORES, with 95% intervals", f"{'':<24}" + "".join(f"{t:<34}" for t in METRICS)]
    for name, group in groupby(scores, key=lambda row: row["run"]):
        lines.append(f"{name:<24}" + "".join(f"{score_cell(row):<34}" for row in group))
    lines += ["", "DIFFERENCES in points (first minus second). * = not explained by luck alone"]
    lines.append(f"{'':<46}" + "".join(f"{title:<26}" for title in METRICS))
    for (first, second), group in groupby(gaps, key=lambda row: (row["first"], row["second"])):
        cells = [f"{100 * r['difference']:+.1f} [{100 * r['low']:+.1f}, {100 * r['high']:+.1f}]"
                 f"{'' if r['could_be_luck'] else ' *'}" for r in group]  # fmt: skip
        lines.append(f"{first + ' - ' + second:<46}" + "".join(f"{cell:<26}" for cell in cells))
    return lines


def group_table(outputs: dict) -> list[dict]:
    """The scores without intervals, also per link type. One line per run and score."""
    return [
        {"run": name, "score": score, "count": count, "total": total}
        for name, rows in outputs.items()
        for score, (count, total) in summarise(rows).items()
    ]


def group_lines(table: list[dict]) -> list[str]:
    wanted = ["answered", "used a future notice", "right notice, link none",
              "right notice, link clear", "right notice, link vague", "right notice, link missing",
              "right notice, link matters", "right notice, exempt group"]  # fmt: skip
    short = [name.removeprefix("right notice, ") for name in wanted]
    lines = ["", "RIGHT NOTICE PER GROUP", f"{'':<24}" + "".join(f"{s:<22}" for s in short)]
    for name, group in groupby(table, key=lambda row: row["run"]):
        found = {row["score"]: percent(row["count"], row["total"]) for row in group}
        lines.append(f"{name:<24}" + "".join(f"{found[score]:<22}" for score in wanted))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split
    config = load_config()
    commit = {"commit": git("rev-parse", "HEAD") or None,
              "uncommitted_changes": bool(git("status", "--porcelain"))}  # fmt: skip
    if split == "test":
        check_test_is_unused(folder(config, "results"), commit["uncommitted_changes"])

    llama = config["llm"]["run_id"]
    systems = {reader: System(config, split, reader) for reader in (llama, "regex")}
    systems["regex"].hits = systems[llama].hits  # both search the same notices
    questions = read_csv(folder(config, "generated") / split / "questions.csv", Question)
    answers = read_csv(folder(config, "hidden") / split / "answers.csv", Answer)
    keys = {answer.question_id: answer for answer in answers}
    truth_rows, truth, families, link_types = load_truth(config, split)
    true_links = [Link(run_id=RUN_ID, source_id=source, target_id=target)
                  for source, target in truth.items() if target is not None]  # fmt: skip
    # All embeddings first: a small graphics card cannot hold both models at the same time.
    for question in questions:
        systems[llama].embedder.embed_question(question.text)

    outputs = run_all(systems, llama, questions, keys, true_links)
    draws = draw_families(sorted(set(families.values())), config["generate"]["seed"])
    scores, gaps = score_tables(outputs, draws)
    groups = group_table(outputs)
    lines = [f"{split} split: {len(questions)} questions, {len(truth_rows)} notices, "
             f"{len(set(families.values()))} families. Notices read by {llama}, unless it says "
             "regex."]  # fmt: skip
    lines += score_lines(scores, gaps) + group_lines(groups)

    curves = {name: curve(outputs[f"{name}, never not sure"]) for name in ("M3", "Ours")}
    shared = min(points[-1].answered for points in curves.values())
    lines += ["", f"RISK-COVERAGE: mean error rate over the first {shared} answers"]
    lines += [f"{name:<24}{area(points, shared):.1%}" for name, points in curves.items()]

    lines += ["", "READING THE NOTICES"]
    tables = json.loads((folder(config, "tuned") / "link_confidence.json").read_text())
    reading = {}
    for reader, system in systems.items():
        links = {s: list(g) for s, g in groupby(system.choices, key=lambda c: c.source_id)}
        if split == "dev":  # the table was learned here, so each family is scored without itself
            scored = score_links(links, truth, families)
        else:
            scored = score_links_with(links, truth, tables[reader])
        more, reading[reader] = report_run(reader, truth_rows, system.rows, scored, link_types)
        lines += more

    text = "\n".join(lines)
    print(text)
    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_step6_{split}"
    run_folder.mkdir(parents=True)
    for name, rows in outputs.items():
        file_name = name.replace(", ", "_").replace(" ", "_")
        save_table(run_folder / "outputs" / f"{file_name}.csv", rows)
    save_table(run_folder / "scores.csv", scores)
    save_table(run_folder / "differences.csv", gaps)
    save_table(run_folder / "groups.csv", groups)
    draw(curves, f"Risk and coverage on {split}, notices read by {llama}", run_folder / "curve.svg")
    (run_folder / "reading.json").write_text(json.dumps(reading, indent=1))
    shutil.copytree(folder(config, "processed") / "notices" / split, run_folder / "readings")
    shutil.copy(CONFIG_FILE, run_folder)
    shutil.copy(folder(config, "tuned") / "link_confidence.json", run_folder)
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")
    if commit["commit"] is None or commit["uncommitted_changes"]:
        print("Warning: the code is not fully committed, so this run cannot be traced exactly.")


if __name__ == "__main__":
    main()
