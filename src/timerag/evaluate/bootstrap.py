"""How much could a score change by luck? (95% bootstrap intervals)

We pretend to repeat the experiment 2000 times. Each time we draw as many families as we have,
at random, and a family may be drawn twice. The middle 95% of those 2000 scores is the interval.
Whole families are drawn, because the questions about one family are not independent.
"""

import random
from collections import defaultdict
from collections.abc import Callable
from statistics import quantiles

Rows = list[dict]
Metric = Callable[[Rows], tuple[int, int]]  # rows -> how many, out of how many


def right(rows: Rows) -> tuple[int, int]:
    """The main score: picked the right notice. "Not sure" does not count as right."""
    return sum(row["right_notice"] for row in rows), len(rows)


def wrong(rows: Rows) -> tuple[int, int]:
    """Wrong answers, out of the answers given."""
    given = [row for row in rows if row["status"] != "not_sure"]
    return sum(not row["right_notice"] for row in given), len(given)


def both_right(rows: Rows) -> tuple[int, int]:
    """Pairs with both questions right. Exempt pairs differ in the group, so they are left out."""
    pairs = defaultdict(list)
    for row in rows:
        if row["pair_kind"] != "exempt":
            pairs[row["pair_id"]].append(row["right_notice"])
    return sum(all(pair) for pair in pairs.values()), len(pairs)


def draw_families(families: list[str], seed: int, times: int = 2000) -> list[list[str]]:
    rng = random.Random(seed)
    return [rng.choices(families, k=len(families)) for _ in range(times)]


def _rates(rows: Rows, metric: Metric, draws: list[list[str]]) -> list[float | None]:
    """The score of every draw. None if a draw has nothing to count."""
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family_id"]].append(row)
    counts = {family: metric(group) for family, group in by_family.items()}
    rates = []
    for draw in draws:
        count = sum(counts[family][0] for family in draw)
        total = sum(counts[family][1] for family in draw)
        rates.append(count / total if total else None)
    return rates


def _middle_95(values: list[float]) -> tuple[float, float]:
    cuts = quantiles(values, n=40)  # cuts at 2.5%, 5%, ... 97.5%
    return cuts[0], cuts[-1]


def interval(
    rows: Rows, metric: Metric, draws: list[list[str]]
) -> tuple[float, float] | tuple[None, None]:
    """(None, None) if there is nothing to count, e.g. a method that never gave an answer."""
    rates = [rate for rate in _rates(rows, metric, draws) if rate is not None]
    return _middle_95(rates) if len(rates) > 1 else (None, None)


def difference(
    first: Rows, second: Rows, metric: Metric, draws: list[list[str]]
) -> tuple[float, float, float]:
    """First minus second, and its interval. Both are scored on the same drawn families.

    If the interval contains 0, the difference could be luck.
    """
    pairs = zip(_rates(first, metric, draws), _rates(second, metric, draws), strict=True)
    gaps = [a - b for a, b in pairs if a is not None and b is not None]
    (count_a, total_a), (count_b, total_b) = metric(first), metric(second)
    return count_a / total_a - count_b / total_b, *_middle_95(gaps)
