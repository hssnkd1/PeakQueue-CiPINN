"""Check the supplied results offline. Use --compare results for a full rerun."""

import argparse
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from bridge import bridge


def verify(folder):
    read = lambda name: pd.read_csv(folder / (name + ".csv"))
    raw = read("scores")
    assert len(raw) == 8448
    keys = ["split", "h", "method"]
    assert not raw.duplicated(keys + ["run", "seed"]).any()
    assert (raw.n == 65536 // raw.h - 2).all()
    assert (raw.hidden_detected <= raw.hidden_events).all()
    assert (raw.tp <= raw.alarms).all()
    sm = read("summary").set_index(keys).sort_index()
    by = raw.groupby(keys)
    assert len(sm) == 144
    for col in ["mae", "bias", "p95", "excess", "path_mae"]:
        np.testing.assert_allclose(by[col].mean(), sm[col], equal_nan=True, atol=1e-7)
    np.testing.assert_allclose(
        by.hidden_detected.sum() / by.hidden_events.sum(),
        sm.hidden_recall,
        equal_nan=True,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        (by.alarms.sum() - by.tp.sum()) / (by.n.sum() - by.true_events.sum()),
        sm.fp_rate,
        atol=1e-7,
    )
    events = read("events").sort_values(["split", "h"])
    amb = read("ambiguity").sort_values(["split", "h"])
    assert (amb.observed + amb.below + amb.ambiguous == amb.n).all()
    np.testing.assert_array_equal(
        amb.hidden_in_ambiguous + amb.missed_above_u, events.hidden_events
    )
    assert (events.loc[events.split == "ns3", "exceeded"] == 0).all()
    pairs = (
        read("paired")
        .query("split=='test' and method=='CiPINN' and reference=='PINN'")
        .sort_values("h")
    )
    joint = read("joint").sort_values("h")
    np.testing.assert_allclose(pairs.delta, joint.delta, atol=1e-8)
    np.testing.assert_allclose(
        read("bridge").values.astype(float),
        np.array([bridge(h, o) for h in (8, 16, 32, 64) for o in (1, 9)], dtype=float),
        atol=1e-10,
    )
    assert len(read("sensitivity_scores")) == 960
    assert len(read("models")) == 160
    print(
        "Checked all 8,448 primary evaluations, 960 sensitivity evaluations and exact path probabilities."
    )
    return sm


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    base = Path("reported")
    verify(base)
    if args.compare:
        verify(args.compare)
        identical = 0
        files = sorted(base.glob("*.csv"))
        for src in files:
            dst = args.compare / src.name
            if sha256(src.read_bytes()).digest() == sha256(dst.read_bytes()).digest():
                identical += 1
            else:
                pd.testing.assert_frame_equal(
                    pd.read_csv(src), pd.read_csv(dst), rtol=1.0e-5, atol=1.0e-7
                )
                print("Within tolerance but different bytes:", src.name)
        print(f"{identical} of {len(files)} CSV files identical byte for byte.")
