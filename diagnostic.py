"""Joint experiment and initialization variability, and deterministic threshold checks."""

import numpy as np
import pandas as pd
from pathlib import Path
from run import dataset
from model import GAPS, SEEDS, UNIT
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


def threshold_checks(a, y, grp, h, unit=1):
    """Use the native grid for all comparisons, including U = T.

    A neural depth unit represents 114 hardware cells or one simulated packet.
    With the endpoint relaxation, an interval steeper than one unit per
    record has U = L. Otherwise both affine bounds lie on the native grid.
    The test threshold is exactly four fifths of the configured setting.
    """
    unit = int(unit)
    if unit < 1:
        raise ValueError("The size of a native unit must be positive")
    native = np.rint(y.astype(np.float64) * unit).astype(np.int64)
    x, z = np.rint(a[:, 1:3].astype(np.float64) * unit).astype(np.int64).T
    assert np.array_equal(native[:, 0], x) and np.array_equal(native[:, -1], z)
    lower = np.maximum(x, z)
    # Evaluate the two integer indices bracketing the affine intersection.
    k = np.clip((h * unit + z - x) // (2 * unit), 0, h)
    envelope_at = lambda j: np.minimum(x + unit * j, z + unit * (h - j))
    upper = np.maximum(
        lower, np.maximum(envelope_at(k), envelope_at(np.minimum(k + 1, h)))
    )
    # The excess bound in Eq. (9) also holds for relaxed fractional slopes.
    # Scale changes by h to retain integer arithmetic throughout.
    scaled_cap = np.maximum(h * unit, np.abs(z - x))
    excess = np.maximum(
        h * np.abs(np.diff(native, axis=1)) - scaled_cap[:, None], 0
    ).sum(1)
    peak = native.max(axis=1)
    assert (h * peak <= h * upper + excess).all()
    threshold5 = np.repeat([round(5 * unit * r[1]) for r in grp], len(a) // len(grp))
    observed = 5 * lower >= threshold5
    below = 5 * upper < threshold5
    ambiguous = ~observed & ~below
    hit = 5 * peak >= threshold5
    return dict(
        n=len(peak),
        observed=observed.sum(),
        below=below.sum(),
        ambiguous=ambiguous.sum(),
        hidden_in_ambiguous=(ambiguous & hit).sum(),
        missed_above_u=(hit & below).sum(),
        max_excess=np.maximum(peak - upper, 0).max() / unit,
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
            res = threshold_checks(
                *dataset(Path("data"), h, split), h, unit=1 if split == "ns3" else UNIT
            )
            rows.append(dict(split=split, h=h, **res))
    pd.DataFrame(rows).to_csv(out / "ambiguity.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
