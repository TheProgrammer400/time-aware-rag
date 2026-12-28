"""Draws the risk-coverage curve of M3 and Ours on dev, and picks the limit for each.

Run: uv run python -m timerag.evaluate.risk_coverage
Coverage is the share of questions answered. Risk is the share of those answers that is wrong.
A good method makes few mistakes when it answers only the questions it is surest about.
"""

import copy
import csv
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from pathlib import Path

from timerag.answer.methods import System
from timerag.config import CONFIG_FILE, folder, load_config
from timerag.evaluate.compare import git
from timerag.evaluate.run_methods import check
from timerag.generate.questions import Answer, Question
from timerag.models import read_csv

COLOURS = {"M3": "#257de0", "Ours": "#f47230"}


@dataclass
class Point:
    """What happens if the method answers only when it is at least this sure."""

    limit: float
    answered: int
    wrong: int
    total: int


def curve(rows: list[dict]) -> list[Point]:
    """One point per different confidence, surest first. "No rule" is an answer too."""
    given = [row for row in rows if row["status"] != "not_sure"]

    def sureness(row: dict) -> float:
        return round(row["confidence"], 9)  # so that rounding noise does not split equal values

    points, answered, wrong = [], 0, 0
    for limit, group in groupby(sorted(given, key=sureness, reverse=True), key=sureness):
        rights = [row["right_notice"] for row in group]
        answered += len(rights)
        wrong += rights.count(False)
        points.append(Point(limit, answered, wrong, len(rows)))
    return points


def area(points: list[Point], up_to: int) -> float | None:
    """The mean error rate over the first 1, 2, ... `up_to` answers. Lower is better.

    Questions with equal confidence have no order, so their mistakes are spread evenly.
    None if the method never answers that many.
    """
    rates, before, mistakes = [], 0, 0
    for point in points:
        share = (point.wrong - mistakes) / (point.answered - before)
        for number in range(before + 1, point.answered + 1):
            rates.append((mistakes + share * (number - before)) / number)
        before, mistakes = point.answered, point.wrong
    return sum(rates[:up_to]) / up_to if len(rates) >= up_to else None


def best_limit(points: list[Point], max_wrong_share: float) -> Point | None:
    """The point that answers the most questions while mistakes stay at or below the share."""
    allowed = [point for point in points if point.wrong / point.answered <= max_wrong_share]
    return max(allowed, key=lambda point: point.answered, default=None)


def draw(curves: dict[str, list[Point]], title: str, path: Path) -> None:
    """A small SVG picture, written by hand so that no plotting library is needed."""
    left, top, width, height = 70, 60, 520, 300
    most = max(point.wrong / point.answered for points in curves.values() for point in points)
    ceiling = max(0.05, -(-most // 0.05) * 0.05)  # the next multiple of 5%

    def x(share: float) -> float:
        return left + share * width

    def y(risk: float) -> float:
        return top + height - risk / ceiling * height

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 430" font-family="sans-serif" '
        'font-size="13" fill="#666666"><rect width="660" height="430" fill="#ffffff"/>',
        f'<text x="{left}" y="24" font-size="16" fill="#191919">{title}</text>',
        f'<text x="{left}" y="{top - 14}">Wrong answers, share of those given</text>',
        f'<text x="{left + width / 2}" y="{top + height + 44}" text-anchor="middle">'
        "Questions answered, share of all</text>",
    ]
    for step in range(6):
        risk, share = ceiling * step / 5, step / 5
        parts.append(f'<path d="M{left} {y(risk):.1f}h{width}" stroke="#e4e4e4"/>')
        parts.append(f'<text x="{left - 8}" y="{y(risk) + 4:.1f}" text-anchor="end">{risk:.0%}'
                     "</text>")  # fmt: skip
        parts.append(f'<text x="{x(share):.1f}" y="{top + height + 20}" text-anchor="middle">'
                     f"{share:.0%}</text>")  # fmt: skip
    for number, (name, points) in enumerate(curves.items()):
        colour, places = COLOURS[name], []
        for point in points:
            risk = point.wrong / point.answered
            places.append(f"{x(point.answered / point.total):.1f},{y(risk):.1f}")
        parts.append(f'<polyline points="{" ".join(places)}" fill="none" stroke="{colour}" '
                     'stroke-width="2"/>')  # fmt: skip
        for place, point in zip(places, points, strict=True):
            across, down = place.split(",")
            parts.append(f'<circle cx="{across}" cy="{down}" r="4" fill="{colour}" '
                         f'stroke="#ffffff"><title>{name}: {point.wrong} wrong of '
                         f"{point.answered} answered</title></circle>")  # fmt: skip
        parts.append(f'<circle cx="{left + 400 + 60 * number}" cy="20" r="5" fill="{colour}"/>'
                     f'<text x="{left + 410 + 60 * number}" y="24" fill="#191919">'
                     f"{name}</text>")  # fmt: skip
    path.write_text("\n".join([*parts, "</svg>"]))


def save_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    commit = {"commit": git("rev-parse", "HEAD") or None,
              "uncommitted_changes": bool(git("status", "--porcelain"))}  # fmt: skip
    config = load_config()
    max_wrong = config["evaluate"]["max_wrong_share"]
    open_config = copy.deepcopy(config)  # both limits off, so that every answer is seen
    open_config["answer"] = {"min_confidence": 0.0, "max_disagreement": 1.0}
    questions = read_csv(folder(config, "generated") / "dev" / "questions.csv", Question)
    keys = {a.question_id: a for a in read_csv(folder(config, "hidden") / "dev" / "answers.csv",
                                               Answer)}  # fmt: skip
    run_folder = folder(config, "results") / f"{datetime.now():%Y-%m-%d_%H%M%S}_risk_coverage_dev"
    run_folder.mkdir(parents=True)

    lines = [f"Dev split, {len(questions)} questions. Limits: at most {max_wrong:.0%} wrong."]
    for reader in (config["llm"]["run_id"], "regex"):
        system = System(open_config, "dev", reader)
        published = {notice.doc_id: notice.published_on for notice in system.notices}
        curves = {}
        for method in COLOURS:
            outputs = []
            for q in questions:
                answer = system.answer(method, q.text, q.valid_at, q.known_at, q.who)
                outputs.append(check(q, keys[q.question_id], *answer, published))
            curves[method] = curve(outputs)
            save_table(run_folder / f"{method}_{reader}_outputs.csv", outputs)
            save_table(run_folder / f"{method}_{reader}_curve.csv",
                       [vars(point) for point in curves[method]])  # fmt: skip
        draw(curves, f"Risk and coverage on dev, notices read by {reader}",
             run_folder / f"curve_{reader}.svg")  # fmt: skip

        shared = min(points[-1].answered for points in curves.values())
        lines += ["", f"Notices read by {reader}"]
        for method, points in curves.items():
            last, chosen = points[-1], best_limit(points, max_wrong)
            lines.append(f"  {method}: never refusing, {last.wrong} wrong of {last.answered}")
            lines.append(f"    mean error rate over the first {shared}: {area(points, shared):.1%}")
            if chosen is None:
                lines.append("    no limit keeps the mistakes that low")
                continue
            below = [point.limit for point in points if point.limit < chosen.limit]
            lines.append(f"    best limit: answer from {chosen.limit:.4f} up (next lower value: "
                         f"{max(below, default=0):.4f})")  # fmt: skip
            lines.append(f"    then {chosen.wrong} wrong of {chosen.answered} answered")
    text = "\n".join(lines)
    print(text)
    shutil.copy(CONFIG_FILE, run_folder)
    shutil.copy(folder(config, "tuned") / "link_confidence.json", run_folder)
    (run_folder / "git.json").write_text(json.dumps(commit, indent=1))
    (run_folder / "report.txt").write_text(text)
    print(f"\nSaved to {run_folder}")


if __name__ == "__main__":
    main()
