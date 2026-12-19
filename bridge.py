"""Exact bridge probabilities. Python standard library only."""

from collections import defaultdict
from math import comb
from fractions import Fraction
from pathlib import Path
import csv


def distribution(h, odds):
    assert h >= 2 and h % 2 == 0
    state = {(1, 1, 1): 1, (-1, 0, -1): 1}
    for i in range(2, h + 1):
        nxt = defaultdict(int)
        for (d, m, s), w in state.items():
            for t in (-1, 1):
                if abs(d + t) <= h - i:
                    nxt[d + t, max(m, d + t), t] += w * (odds if t == s else 1)
        state = nxt
    counts = [0] * (1 + h // 2)
    for (d, m, s), w in state.items():
        assert d == 0
        counts[m] += w
    if odds == 1:
        for k in range(len(counts)):
            assert sum(counts[k:]) == comb(h, h // 2 + k)
    return [Fraction(c, sum(counts)) for c in counts]


def bridge(h, odds):
    pmf = distribution(h, odds)
    m = next(i for i in range(len(pmf)) if sum(pmf[: i + 1]) >= Fraction(1, 2))
    risk = lambda a: sum(p * abs(i - a) for i, p in enumerate(pmf))
    vals = (sum(pmf[h // 4 :]), risk(0), risk(h // 4), risk(m))
    return [h, odds / (odds + 1), m] + [f"{float(x):.10f}" for x in vals]


if __name__ == "__main__":
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    with (dest / "bridge.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "h,persistence,median,probability,endpoint_mae,midpoint_mae,median_mae".split(
                ","
            )
        )
        for h in (8, 16, 32, 64):
            for odds in (1, 9):
                row = bridge(h, odds)
                w.writerow(row)
                print(*row)
