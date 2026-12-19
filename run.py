"""Reproducible experiments. Work is partitioned by (spacing, network)."""

import os

for k in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import argparse, time, copy, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor
from model import (
    BalanceNet,
    Sequence,
    features,
    inputs,
    windows,
    envelope,
    GAPS,
    SEEDS,
    UNIT,
)

torch.set_num_threads(1)
METHODS = [
    "baselines",
    "PINN",
    "CiPINN",
    "MLP",
    "CiMLP",
    "LSTM",
    "Transformer",
    "Direct",
    "CiDirect",
]
EPOCHS = 24
BATCH = 768


def dataset(path, h, split):
    rng = np.random.default_rng(50000 + h + (split == "validation"))
    meta = pd.read_csv(path / "runs.csv")
    samples = []
    if split == "ns3":
        for i, q in enumerate(np.load(path / "ns3.npz")["depth"]):
            samples.append(
                (f"sim{i:02d}", q.astype("float32"), 0.8 * (32 if i < 12 else 128))
            )
    else:
        with np.load(path / "depths.npz") as f:
            for r in meta[meta.split == split].itertuples():
                samples.append(
                    (
                        r.id,
                        f[r.id].astype("float32") / UNIT,
                        0.8 * r.setting_cells / UNIT,
                    )
                )
    blocks = []
    for name, q, threshold in samples:
        ids = None
        if split in ["train", "validation"]:
            ids = np.sort(
                rng.choice(
                    np.arange(1, (len(q) - 1) // h - 1),
                    768 if split == "train" else 256,
                    replace=False,
                )
            )
        a, b, ids = windows(q, h, ids)
        blocks.append((a, b, name, threshold))
    a = np.concatenate([g[0] for g in blocks])
    b = np.concatenate([g[1] for g in blocks])
    return a, b, [(g[2], g[3]) for g in blocks]


def predict(net, X, A, withpaths=False):
    net.eval()
    with torch.no_grad():
        paths = []
        for x, a in zip(X.split(4096), A.split(4096)):
            paths.append(
                net(x, a)[0] if isinstance(net, BalanceNet) else net(x, a)[:, None]
            )
        return torch.cat(paths).numpy()


def evaluate(a, b, groups, pred, split, h, method, seed):
    target = b.max(1)
    l, u, c = envelope(a[:, 1], a[:, 2], h)
    raw = pred.max(1)
    values = np.clip(raw, l, u)
    n = len(a) // len(groups)
    rows = []
    for j, (name, t) in enumerate(groups):
        sl = slice(j * n, (j + 1) * n)
        p = values[sl]
        gt = target[sl]
        lo = l[sl]
        up = u[sl]
        unc = raw[sl]
        err = p - gt
        ae = np.abs(err)
        hidden = gt > lo + 1e-5
        pos = gt >= t
        alarm = p >= t
        hiddenpos = pos & (lo < t)
        out = dict(
            split=split,
            run=name,
            h=h,
            method=method,
            seed=seed,
            n=n,
            mae=ae.mean(),
            mse=np.mean(err**2),
            bias=err.mean(),
            p95=np.quantile(ae, 0.95),
            raw_mae=np.mean(np.abs(unc - gt)),
            moved=np.sum(np.abs(p - unc) > 1e-5),
            hidden=hidden.sum(),
            hidden_ae=ae[hidden].sum(),
            true_events=pos.sum(),
            alarms=alarm.sum(),
            tp=np.sum(alarm & pos),
            hidden_events=hiddenpos.sum(),
            hidden_detected=(alarm & hiddenpos).sum(),
            exceeded=(gt > up + 1e-4).sum(),
            relaxed=(c[sl] > 1 + 1e-5).sum(),
            step_violation=(np.abs(np.diff(b[sl], axis=1)) > 1.0001).sum(),
            mean_width=np.mean(up - lo),
            over_one=(ae > 1).sum(),
        )
        if pred.shape[1] == h + 1:
            out.update(
                path_mae=np.abs(b[sl, 1:-1] - pred[sl, 1:-1]).mean(),
                excess=np.maximum(
                    np.abs(np.diff(pred[sl], axis=1)) - c[sl, None], 0
                ).mean(),
            )
        rows.append(out)
    return rows


def task(args):
    h, method, path, out, seeds, epochs = args
    tag = f"{method}_{h}"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    train, b, _ = dataset(path, h, "train")
    val, v, _ = dataset(path, h, "validation")
    data = {s: dataset(path, h, s) for s in ["test", "cubic", "ns3"]}
    rows = []
    curves = []
    info = []
    if method == "baselines":
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.08,
            max_iter=150,
            max_leaf_nodes=23,
            min_samples_leaf=35,
            l2_regularization=0.1,
            random_state=301,
            early_stopping=False,
        )
        trainpeak = b.max(1) - train[:, 1:3].max(1)
        model.fit(features(train, h), trainpeak)
        for split, (a, y, grp) in data.items():
            l, u, _ = envelope(a[:, 1], a[:, 2], h)
            for label, p in [
                ("Endpoints", l),
                ("Midrange", (l + u) / 2),
                ("Median", l + np.median(trainpeak)),
                ("Boosting", l + model.predict(features(a, h))),
            ]:
                rows.extend(evaluate(a, y, grp, p[:, None], split, h, label, 0))
    else:
        circ = method.startswith("Ci")
        x, tx, ty = inputs(train, h, circ), torch.tensor(train), torch.tensor(b)
        z, vx = inputs(val, h, circ), torch.tensor(val)
        wt = 0.5 if method in ("PINN", "CiPINN", "Direct", "CiDirect") else 0.0
        for seed in seeds:
            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(seed + 510)
            net = (
                Sequence(method)
                if method in ["LSTM", "Transformer"]
                else BalanceNet(h, circ, direct=method.endswith("Direct"))
            )
            opt = torch.optim.Adam(net.parameters(), lr=0.003)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=epochs, eta_min=0.0002
            )
            best = float("inf")
            for epoch in range(1, epochs + 1):
                net.train()
                for i in torch.randperm(len(tx), generator=g).split(BATCH):
                    opt.zero_grad(set_to_none=True)
                    loss = net.objective(x[i], tx[i], ty[i], wt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sch.step()
                pred = predict(net, z, vx)
                error = np.abs(pred.max(1) - v.max(1)).mean()
                curves.append(
                    dict(method=method, h=h, seed=seed, epoch=epoch, val_mae=error)
                )
                if error < best:
                    best = error
                    choice = epoch
                    state = copy.deepcopy(net.state_dict())
            net.load_state_dict(state)
            info.append(
                dict(
                    method=method,
                    h=h,
                    seed=seed,
                    params=sum(t.numel() for t in net.parameters()),
                    epoch=choice,
                    val_mae=best,
                )
            )
            torch.save(state, out / f"{tag}_{seed}.pt")
            for split, (a, y, grp) in data.items():
                p = predict(net, inputs(a, h, circ), torch.tensor(a))
                rows.extend(evaluate(a, y, grp, p, split, h, method, seed))
            print(
                tag,
                seed,
                round(best, 4),
                round(time.time() - start, 1),
                "s",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(out / f"scores_{tag}.csv", index=False)
    if curves:
        pd.DataFrame(curves).to_csv(out / f"curves_{tag}.csv", index=False)
        pd.DataFrame(info).to_csv(out / f"fit_{tag}.csv", index=False)
    return tag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("_fits"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--models", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--gaps", type=int, nargs="+", default=list(GAPS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--epochs", type=int, default=EPOCHS)
    a = p.parse_args()
    jobs = [(h, m, a.data, a.out, a.seeds, a.epochs) for m in a.models for h in a.gaps]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(task, jobs))
    else:
        for args in jobs:
            task(args)


if __name__ == "__main__":
    main()
