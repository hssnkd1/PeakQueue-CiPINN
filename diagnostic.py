"""Joint experiment and initialization variability, and deterministic threshold checks."""

import numpy as np
import pandas as pd
from pathlib import Path
from run import dataset
from model import GAPS, SEEDS, envelope
from bridge import distribution
from itertools import product, accumulate
from fractions import Fraction
from collections import Counter


def paired_resampling(x, h, draws=10000):
    """Resample both axes of the paired experiment x seed table independently."""
    s = x[(x.split == "test") & (x.h == h)]
    mats = [
        s[s.method == m]
        .pivot(index="run", columns="seed", values="mae")
        .sort_index()
        .loc[:, list(SEEDS)]
        for m in ["CiPINN", "PINN"]
    ]
    d = (mats[0] - mats[1]).to_numpy()
    assert d.shape == (16, 5) and np.isfinite(d).all()
    g = np.random.default_rng(16600 + h)
    row = g.integers(16, size=(draws, 16, 1))
    col = g.integers(5, size=(draws, 1, 5))
    lo, hi = np.quantile(d[row, col].mean(axis=(1, 2)), [0.025, 0.975])
    return dict(
        h=h,
        delta=d.mean(),
        joint_lo=lo,
        joint_hi=hi,
        run_wins=int((d.mean(1) < 0).sum()),
        seed_wins=int((d.mean(0) < 0).sum()),
        min_seed=d.mean(0).min(),
        max_seed=d.mean(0).max(),
    )


def threshold_checks(a, y, grp, h):
    l, u, c = envelope(a[:, 1], a[:, 2], h)
    t = np.repeat([r[1] for r in grp], len(a) // len(grp))
    pk = y.max(axis=1)
    e = np.maximum(np.abs(np.diff(y, axis=1)) - c[:, None], 0.0).sum(axis=1)
    assert (pk <= u + e + 1e-4).all()
    ambiguous = (l < t) & (u >= t)
    return dict(
        n=len(pk),
        observed=(l >= t).sum(),
        below=(u < t).sum(),
        ambiguous=ambiguous.sum(),
        hidden_in_ambiguous=(ambiguous & (pk >= t)).sum(),
        missed_above_u=((pk >= t) & (u < t)).sum(),
        max_excess=np.maximum(pk - u, 0).max(),
    )


def check_exact():
    count = 0
    for h in (2, 4, 6, 8, 10, 12):
        for odds in (1, 9):
            weights = Counter()
            for path in product((-1, 1), repeat=h):
                if sum(path) != 0:
                    continue
                w = odds ** sum(a == b for a, b in zip(path, path[1:]))
                weights[max(accumulate(path, initial=0))] += w
                count += 1
            assert distribution(h, odds) == [
                Fraction(weights[m], sum(weights.values())) for m in range(h // 2 + 1)
            ]
    return count


def main():
    print("Verified", check_exact(), "weighted paths from independent enumeration.")
    out = Path("results")
    x = pd.read_csv(out / "scores.csv")
    pd.DataFrame([paired_resampling(x, h) for h in GAPS]).to_csv(
        out / "joint.csv", index=False, float_format="%.10g"
    )
    rows = []
    for split in ["test", "cubic", "ns3"]:
        for h in GAPS:
            res = threshold_checks(*dataset(Path("data"), h, split), h)
            rows.append(dict(split=split, h=h, **res))
    pd.DataFrame(rows).to_csv(out / "ambiguity.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
