"""One-at-a-time sensitivity at h=32. No test-informed model selection."""

from run import *
from functools import partial


def one(setting):
    label, coef, radius = setting
    h = 32
    path = Path("data")
    train, b, _ = dataset(path, h, "train")
    val, v, _ = dataset(path, h, "validation")
    x, tx, ty = inputs(train, h, True, radius), torch.tensor(train), torch.tensor(b)
    z, vx = inputs(val, h, True, radius), torch.tensor(val)
    data = {s: dataset(path, h, s) for s in ["test", "cubic", "ns3"]}
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed + 510)
        net = BalanceNet(h, True)
        opt = torch.optim.Adam(net.parameters(), lr=0.003)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=EPOCHS, eta_min=0.0002
        )
        best = float("inf")
        for epoch in range(1, EPOCHS + 1):
            net.train()
            for i in torch.randperm(len(tx), generator=g).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss = net.objective(x[i], tx[i], ty[i], coef)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sch.step()
            error = np.abs(predict(net, z, vx).max(1) - v.max(1)).mean()
            if error < best:
                best = error
                state = copy.deepcopy(net.state_dict())
        net.load_state_dict(state)
        for split, (a, y, grp) in data.items():
            p = predict(net, inputs(a, h, True, radius), torch.tensor(a))
            rows.extend(evaluate(a, y, grp, p, split, h, label, seed))
        print(label, seed, flush=True)
    pd.DataFrame(rows).to_csv(Path("_fits") / f"sensitivity_{label}.csv", index=False)


if __name__ == "__main__":
    Path("_fits").mkdir(exist_ok=True)
    settings = [
        ("w0.1", 0.1, 0.95),
        ("w2", 2.0, 0.95),
        ("r0.6", 0.5, 0.6),
        ("r1.3", 0.5, 1.3),
    ]
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(one, settings))
