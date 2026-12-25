"""Compares each extractor with the hand labels and prints accuracy per field.

Run: uv run python -m timerag.evaluate.compare
It only reads data/gold. It never writes there.
"""

import json
import shutil
import subprocess
from datetime import datetime

from timerag.config import CONFIG_FILE, ROOT, folder, load_config
from timerag.models import Amendment, Clause, Document, read_csv

FIELDS = [
    "relation", "target_provision_id", "new_text", "scope",
    "published_on", "in_force_on", "applies_from", "applies_until",
]  # fmt: skip


def normal(value):
    """Ignore spacing, case, outer quote marks and end punctuation in text."""
    if isinstance(value, str):
        return " ".join(value.split()).lower().strip(" “”‘’\"';.,") or None
    return value


def match_rows(gold: list[Amendment], predicted: list[Amendment]):
    """Pair rows from the same clause: equal targets first, then whatever is left, in order."""
    pairs, unmatched_gold, left = [], [], list(predicted)

    def take(gold_row, same_target):
        for candidate in left:
            if candidate.source_clause_id != gold_row.source_clause_id:
                continue
            targets = (normal(gold_row.target_provision_id), normal(candidate.target_provision_id))
            if not same_target or targets[0] == targets[1]:
                left.remove(candidate)
                pairs.append((gold_row, candidate))
                return True
        return False

    for gold_row in gold:
        if not take(gold_row, same_target=True):
            unmatched_gold.append(gold_row)
    missed = [gold_row for gold_row in unmatched_gold if not take(gold_row, same_target=False)]
    return pairs, missed, left


def score(gold: list[Amendment], predicted: list[Amendment]) -> dict:
    pairs, missed, extra = match_rows(gold, predicted)
    fields = {}
    for name in FIELDS:
        results = [
            (normal(getattr(g, name)), normal(getattr(g, name)) == normal(getattr(p, name)))
            for g, p in pairs
        ]
        stated = [correct for value, correct in results if value is not None]
        fields[name] = {
            "matched_correct": sum(correct for _, correct in results),
            "matched_total": len(results),
            "stated_correct": sum(stated),
            "stated_total": len(stated),
        }
    return {
        "gold_rows": len(gold),
        "matched": len(pairs),
        "missed": len(missed),
        "extra": len(extra),
        "fields": fields,
    }


def percent(correct: int, total: int) -> str:
    return f"{100 * correct / total:5.1f}% ({correct}/{total})" if total else "n/a"


def format_score(title: str, result: dict) -> str:
    lines = [
        f"\n{title}",
        f"  gold rows {result['gold_rows']}, matched {result['matched']}, "
        f"missed {result['missed']}, extra {result['extra']}",
        f"  {'field':<21}{'matched rows':<19}{'gold not null':<19}{'all gold rows':<19}",
    ]
    for name, field in result["fields"].items():
        lines.append(
            f"  {name:<21}"
            f"{percent(field['matched_correct'], field['matched_total']):<19}"
            f"{percent(field['stated_correct'], field['stated_total']):<19}"
            # Here a missed row counts as wrong, so this is the strictest number.
            f"{percent(field['matched_correct'], result['gold_rows']):<19}"
        )
    return "\n".join(lines)


def quotes_found(rows: list[Amendment], clauses: dict[str, str]) -> int:
    """How many evidence quotes really occur in their clause."""
    return sum(
        bool(normal(row.evidence_quote))
        and normal(row.evidence_quote) in " ".join(clauses[row.source_clause_id].split()).lower()
        for row in rows
    )


def git(*arguments: str) -> str:
    result = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def main() -> None:
    config = load_config()
    gold_folder = folder(config, "gold")
    gold_files = sorted(gold_folder.glob("*.csv")) if gold_folder.exists() else []
    gold = [row for path in gold_files for row in read_csv(path, Amendment)]
    if not gold:
        raise SystemExit("No gold labels found in data/gold, so there is nothing to score.")

    processed = folder(config, "processed")
    documents = {d.doc_id: d.filename for d in read_csv(processed / "documents.csv", Document)}
    clauses = {c.clause_id: c.text for c in read_csv(processed / "clauses.csv", Clause)}
    unknown = sorted({row.source_clause_id for row in gold} - clauses.keys())
    if unknown:
        raise SystemExit(f"Gold rows name clauses that do not exist: {', '.join(unknown)}")
    if any(row.run_id != "gold" for row in gold):
        raise SystemExit("Every row in data/gold must have run_id = gold.")

    def doc_of(row: Amendment) -> str:
        return row.source_clause_id.split("#")[0]

    tuning_files = config["evaluate"]["tuning_files"]
    labelled = {doc_of(row) for row in gold}  # only labelled documents are scored
    tuning = {doc for doc in labelled if documents[doc] in tuning_files}
    groups = {"OTHER documents (use these)": labelled - tuning,
              "TUNING documents (too optimistic)": tuning}  # fmt: skip

    metrics, report, outputs = {}, [], []
    for run_id in ["regex", config["llm"]["run_id"]]:
        path = processed / "extracted" / f"{run_id}.csv"
        if not path.exists():
            report.append(f"\n{run_id}: no output yet, not scored")
            continue
        rows = read_csv(path, Amendment)
        failures_file = path.with_name(f"{run_id}.failures.json")
        outputs += [path, failures_file]
        metrics[run_id] = {}
        for title, docs in groups.items():
            if not docs:
                continue
            predicted = [row for row in rows if doc_of(row) in docs]
            result = score([row for row in gold if doc_of(row) in docs], predicted)
            result["documents"] = len(docs)
            result["quotes_found"] = quotes_found(predicted, clauses)
            result["predicted_rows"] = len(predicted)
            metrics[run_id][title] = result
            report.append(format_score(f"{run_id} | {title}: {len(docs)}", result))
            report.append(
                f"  evidence quotes found in clause: "
                f"{percent(result['quotes_found'], result['predicted_rows'])}"
            )
        report.append(
            f"  failed replies (all documents): {len(json.loads(failures_file.read_text()))}"
        )

    text = "\n".join(report)
    print(text)

    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_phase0"
    run_folder.mkdir(parents=True)
    shutil.copy(CONFIG_FILE, run_folder)
    for path in [*outputs, processed / "clauses.csv", *gold_files]:
        prefix = "gold_" if path in gold_files else ""
        shutil.copy(path, run_folder / f"{prefix}{path.name}")
    commit = {
        "commit": git("rev-parse", "HEAD") or None,
        "uncommitted_changes": bool(git("status", "--porcelain")),
    }
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")
    if commit["commit"] is None or commit["uncommitted_changes"]:
        print("Warning: the code is not fully committed, so this run cannot be traced exactly.")


if __name__ == "__main__":
    main()
