"""Scores what the readers found in the dev notices, and learns the link confidences.

Run: uv run python -m timerag.evaluate.score_notices
Dev only, on purpose: the confidence table is tuned here.
"""

import json
import shutil
from datetime import datetime
from itertools import groupby

from timerag.config import CONFIG_FILE, folder, load_config
from timerag.evaluate.compare import git, normal, percent
from timerag.evaluate.true_rows import true_rows
from timerag.extract.links import weigh
from timerag.generate.timeline import Family
from timerag.models import Amendment, LinkChoice, read_csv

FIELDS = ["relation", "new_text", "scope", "in_force_on", "applies_from", "applies_until"]
LINK_TYPES = ["none", "clear", "vague", "missing"]
GROUPS = ["change", "correction", "withdrawal"]
BASES = ["first", "named", "named, doubtful", "not named", "latest", "older", "no link"]

Links = dict[str, list[LinkChoice]]  # notice -> its possible targets


def score_fields(truth: list[Amendment], found: list[Amendment]) -> dict:
    """Per field: all notices, and only those where the true value is not empty."""
    by_id = {row.amendment_id: row for row in found}
    result = {}
    for name in FIELDS:
        checks = []
        for row in truth:
            other = by_id.get(row.amendment_id)
            expected = normal(getattr(row, name))
            right = other is not None and normal(getattr(other, name)) == expected
            checks.append((right, expected is not None))
        result[name] = {
            "correct": sum(right for right, _ in checks),
            "total": len(checks),
            "stated_correct": sum(right for right, stated in checks if stated),
            "stated_total": sum(stated for _, stated in checks),
        }
    return result


def fit_table(links: Links, truth: dict[str, str | None]) -> dict[str, float]:
    """How often each kind of choice was right: (right + 1) / (seen + 2).

    The +1 and +2 stop a few examples from giving a confidence of exactly 0 or 1.
    """
    right = {f"{group}|{basis}": 0 for group in GROUPS for basis in BASES}
    seen = dict(right)
    for source, choices in links.items():
        for choice in choices:
            key = f"{choice.group}|{choice.basis}"
            seen[key] += 1
            right[key] += choice.target_id == truth[source]
    return {key: (right[key] + 1) / (seen[key] + 2) for key in seen}


def score_links(
    links: Links, truth: dict[str, str | None], families: dict[str, str], tables: dict | None = None
) -> list[dict]:
    """Score the most likely target of each notice.

    The table for a family is learned from the OTHER families, so no notice helps to
    grade itself. `tables` (one per family) can replace that.
    """
    tables = tables or {
        family: fit_table({s: c for s, c in links.items() if families[s] != family}, truth)
        for family in set(families.values())
    }
    scored = []
    for source, target in truth.items():
        choices = links.get(source, [])
        best = weigh(choices, tables[families[source]])[0] if choices else None
        scored.append(
            {
                "source_id": source,
                "right": best is not None and best.target_id == target,
                "possible": any(choice.target_id == target for choice in choices),
                "confidence": best.confidence if best else None,
            }
        )
    return scored


def score_links_with(links: Links, truth: dict[str, str | None], table: dict) -> list[dict]:
    """The same score with one fixed table. Used on test, where nothing may be learned."""
    return score_links(links, truth, dict.fromkeys(truth, "all"), {"all": table})


def load_truth(config: dict, split: str) -> tuple[list[Amendment], dict, dict, dict]:
    """The true rows, and for every notice its true target, its family and its link type."""
    timelines = json.loads((folder(config, "hidden") / split / "timelines.json").read_text())
    truth_rows, truth, families, link_types = [], {}, {}, {}
    for family in map(Family.model_validate, timelines):
        rows, links = true_rows(family)
        truth_rows += rows
        targets = {link.source_id: link.target_id for link in links}
        for event in family.events:
            truth[event.doc_id] = targets.get(event.doc_id)
            families[event.doc_id] = family.family_id
            link_types[event.doc_id] = event.link_type
    return truth_rows, truth, families, link_types


def load_links(path) -> Links:
    rows = read_csv(path, LinkChoice)
    return {source: list(group) for source, group in groupby(rows, key=lambda c: c.source_id)}


def report_run(run_id, truth_rows, found, scored, link_types) -> tuple[list[str], dict]:
    lines, metrics = [f"\n=== {run_id} ==="], {"fields": {}, "links": {}, "confidence": {}}
    lines.append(f"{'field':<15}" + "".join(f"{name:<17}" for name in ["all", *LINK_TYPES]))
    by_type = {"all": truth_rows} | {
        name: [row for row in truth_rows if link_types[row.amendment_id] == name]
        for name in LINK_TYPES
    }
    scores = {name: score_fields(rows, found) for name, rows in by_type.items()}
    metrics["fields"] = scores
    for field in FIELDS:
        cells = [percent(s[field]["correct"], s[field]["total"]) for s in scores.values()]
        lines.append(f"{field:<15}" + "".join(f"{cell:<17}" for cell in cells))
    for key, label in [("right", "link: best"), ("possible", "link: in list")]:
        cells = []
        for name in by_type:
            items = [s for s in scored if name in ("all", link_types[s["source_id"]])]
            count = sum(item[key] for item in items)
            metrics["links"].setdefault(name, {})[key] = [count, len(items)]
            cells.append(percent(count, len(items)))
        lines.append(f"{label:<15}" + "".join(f"{cell:<17}" for cell in cells))

    lines.append("\nSame fields, only where the true value is not empty:")
    for field in FIELDS:
        score = scores["all"][field]
        lines.append(f"{field:<15}{percent(score['stated_correct'], score['stated_total'])}")

    lines.append("\nIs the link confidence honest? (without the first notices)")
    items = [s for s in scored if s["confidence"] and link_types[s["source_id"]] != "none"]
    for low, high in [(0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        group = [s for s in items if low <= s["confidence"] < high]
        if group:
            mean = sum(s["confidence"] for s in group) / len(group)
            right = sum(s["right"] for s in group)
            metrics["confidence"][f"{low}-{min(high, 1)}"] = [mean, right, len(group)]
            lines.append(f"  said {100 * mean:.0f}% sure, was right {percent(right, len(group))}")
    return lines, metrics


def main() -> None:
    config = load_config()
    truth_rows, truth, families, link_types = load_truth(config, "dev")
    source = folder(config, "processed") / "notices" / "dev"
    report, metrics, tables = [f"Dev split, {len(truth_rows)} notices"], {}, {}
    for run_id in ["regex", config["llm"]["run_id"]]:
        if not (source / f"{run_id}_amendments.csv").exists():
            report.append(f"\n{run_id}: not run yet")
            continue
        found = read_csv(source / f"{run_id}_amendments.csv", Amendment)
        links = load_links(source / f"{run_id}_links.csv")
        scored = score_links(links, truth, families)
        lines, metrics[run_id] = report_run(run_id, truth_rows, found, scored, link_types)
        report += lines
        tables[run_id] = fit_table(links, truth)  # the saved table uses all dev families

    text = "\n".join(report)
    print(text)
    tuned = folder(config, "tuned")
    tuned.mkdir(parents=True, exist_ok=True)
    (tuned / "link_confidence.json").write_text(json.dumps(tables, indent=1))

    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_step2_dev"
    shutil.copytree(source, run_folder / "outputs")
    shutil.copy(CONFIG_FILE, run_folder)
    shutil.copy(tuned / "link_confidence.json", run_folder)
    commit = {"commit": git("rev-parse", "HEAD") or None,
              "uncommitted_changes": bool(git("status", "--porcelain"))}  # fmt: skip
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")
    if commit["commit"] is None or commit["uncommitted_changes"]:
        print("Warning: the code is not fully committed, so this run cannot be traced exactly.")


if __name__ == "__main__":
    main()
