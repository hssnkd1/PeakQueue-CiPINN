"""Validation-calibrated upper screening rule. This is a descriptive study."""

from run import (
    dataset,
    inputs,
    torch,
    predict,
    envelope,
    np,
    pd,
    Path,
    BalanceNet,
    GAPS,
    SEEDS,
    features,
    HistGradientBoostingRegressor,
)


def apply_rule(a, y, groups, raw, delta):
    l, u, _ = envelope(a[:, 1], a[:, 2], y.shape[1] - 1)
    point = np.clip(raw, l, u)
    gt = y.max(1)
    cutoff = np.repeat([g[1] for g in groups], len(a) // len(groups))
    actual = gt >= cutoff
    hidden = actual & (l < cutoff)
    v = np.minimum(u, point + delta)
    alarm = v >= cutoff
    return dict(
        offset=delta,
        coverage=(v >= gt - 1e-5).mean(),
        hidden_recall=alarm[hidden].mean(),
        false_positive=alarm[~actual].mean(),
        precision=actual[alarm].mean(),
        recall=alarm[actual].mean(),
        fp=np.sum(alarm & ~actual),
        found=np.sum(alarm & hidden),
    )


def main():
    Path("results").mkdir(exist_ok=True)
    path = Path("data")
    results = []
    for h in GAPS:
        va, vq, vg = dataset(path, h, "validation")
        data = {k: dataset(path, h, k) for k in ("test", "cubic", "ns3")}
        lo, up, _ = envelope(va[:, 1], va[:, 2], h)
        for name in ["Endpoints", "PINN", "CiPINN"]:
            for seed in (SEEDS if name != "Endpoints" else [0]):
                if name != "Endpoints":
                    net = BalanceNet(h, name == "CiPINN")
                    net.load_state_dict(
                        torch.load(
                            f"_fits/{name}_{h}_{seed}.pt",
                            map_location="cpu",
                            weights_only=True,
                        )
                    )

                def estimator(a):
                    if name == "Endpoints":
                        return a[:, 1:3].max(1)
                    return predict(
                        net, inputs(a, h, name == "CiPINN"), torch.tensor(a)
                    ).max(1)

                val = np.clip(estimator(va), lo, up)
                d = max(0.0, float(np.quantile(vq.max(1) - val, 0.95, method="higher")))
                for split, (a, y, groups) in data.items():
                    raw = estimator(a)
                    for rule, delta in [("point", 0.0), ("upper", d)]:
                        results.append(
                            dict(
                                h=h,
                                method=name,
                                seed=seed,
                                split=split,
                                rule=rule,
                                **apply_rule(a, y, groups, raw, delta),
                            )
                        )
    pd.DataFrame(results).groupby(
        ["split", "h", "method", "rule"], as_index=False
    ).mean(numeric_only=True).drop(columns="seed").to_csv(
        "results/screen.csv", index=False, float_format="%.9g"
    )


if __name__ == "__main__":
    main()
