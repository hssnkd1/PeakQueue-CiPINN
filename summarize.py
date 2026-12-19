"""Aggregate by experiment first. Average seed metrics, never predictions."""

import numpy as np, pandas as pd
from pathlib import Path
from model import GAPS, SEEDS

OUT = Path("results")


def combine(pattern):
    paths = sorted(Path("_fits").glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def metrics(g):
    r = g.mean(numeric_only=True)
    nz = lambda n, d: n / d if d > 0 else np.nan
    return dict(
        mae=r.mae,
        rmse=np.sqrt(r.mse),
        p95=r.p95,
        bias=r.bias,
        raw_mae=r.raw_mae,
        hidden_mae=nz(r.hidden_ae, r.hidden),
        recall=nz(r.tp, r.true_events),
        hidden_recall=nz(r.hidden_detected, r.hidden_events),
        fp_rate=nz(r.alarms - r.tp, r.n - r.true_events),
        precision=nz(r.tp, r.alarms),
        path_mae=r.path_mae,
        excess=r.excess,
        projection=nz(r.moved, r.n),
        mean_width=r.mean_width,
        over_one=nz(r.over_one, r.n),
    )


def aggregate(x):
    keys = ["split", "h", "method"]
    rows = []
    for (s, h, m), g in x.groupby(keys):
        r = metrics(g)
        pr = g.groupby("run").mae.mean()
        rows.append(
            dict(
                split=s,
                h=h,
                method=m,
                runs=len(pr),
                seeds=g.seed.nunique(),
                count=int(g.n.sum() / g.seed.nunique()),
                mae_between_run_sd=pr.std(),
                mae_between_seed_sd=g.groupby("seed").mae.mean().std(),
                **r
            )
        )
    return pd.DataFrame(rows)


def bootstrap(pr):
    pairs = [
        ("CiPINN", "PINN"),
        ("CiPINN", "CiMLP"),
        ("PINN", "MLP"),
        ("CiPINN", "Endpoints"),
        ("PINN", "Endpoints"),
        ("CiPINN", "Boosting"),
        ("CiPINN", "Transformer"),
        ("CiPINN", "LSTM"),
        ("PINN", "Boosting"),
        ("PINN", "Direct"),
        ("CiPINN", "CiDirect"),
    ]
    rows = []
    for (s, h), v in pr.groupby(["split", "h"]):
        z = v.pivot(index="run", columns="method", values="mae")
        rng = np.random.default_rng(90100 + h)
        index = rng.integers(0, len(z), size=(10000, len(z)))
        for m, b in pairs:
            d = (z[m] - z[b]).values
            l, r = np.quantile(d[index].mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=s,
                    h=h,
                    method=m,
                    reference=b,
                    delta=d.mean(),
                    lo=l,
                    hi=r,
                    wins=int((d < 0).sum()),
                    runs=len(d),
                )
            )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    x = combine("scores_*.csv")
    keys = ["split", "h", "run", "method"]
    assert len(x) == (16 + 8 + 24) * 4 * (4 + 8 * len(SEEDS))
    assert not x.duplicated(keys + ["seed"]).any()
    assert (x[x.split == "ns3"].exceeded == 0).all()
    assert x.mae.notna().all()
    pr = x.groupby(keys, as_index=False).mean(numeric_only=True).drop(columns="seed")

    def save(frame, name):
        frame.to_csv(OUT / name, index=False, float_format="%.9g")

    save(x, "scores.csv")
    save(pr, "per_run.csv")
    save(
        x.groupby(["split", "h", "method", "seed"], as_index=False).mae.mean(),
        "seed_mae.csv",
    )
    save(aggregate(x), "summary.csv")
    save(bootstrap(pr), "paired.csv")
    save(
        x[x.method == "Endpoints"]
        .groupby(["split", "h"], as_index=False)[
            [
                "n",
                "hidden",
                "true_events",
                "hidden_events",
                "exceeded",
                "relaxed",
                "step_violation",
            ]
        ]
        .sum(),
        "events.csv",
    )
    save(combine("fit_*.csv"), "models.csv")
    save(
        combine("curves_*.csv")
        .groupby(["method", "h", "epoch"], as_index=False)
        .val_mae.mean(),
        "validation.csv",
    )
    save(combine("sensitivity_*.csv"), "sensitivity_scores.csv")
    z = pd.concat(
        [
            combine("sensitivity_*.csv"),
            x[(x.h == 32) & x.method.isin(["CiPINN", "CiMLP"])],
        ]
    )
    save(aggregate(z), "sensitivity.csv")
    print("Verified", len(x), "per-run records before averaging over training seeds.")


if __name__ == "__main__":
    main()
