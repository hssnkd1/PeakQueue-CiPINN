import unittest, itertools
from pathlib import Path
import hashlib
import torch, numpy as np, pandas as pd
from model import envelope, windows, inputs, radial, BalanceNet, parameter_count, GAPS


class QueueTests(unittest.TestCase):
    def test_exact_discrete_bounds(self):
        for h in range(1, 7):
            for x in range(5):
                m = {}
                for d in itertools.product([-1, 0, 1], repeat=h):
                    q = x + np.cumsum((0,) + d)
                    if q.min() < 0:
                        continue
                    m.setdefault(q[-1], []).append(q.max())
                for y, peaks in m.items():
                    lo, hi, c = envelope(float(x), float(y), h)
                    self.assertEqual((lo, hi, c), (min(peaks), max(peaks), 1))

    def test_gap_relaxation(self):
        lo, hi, c = envelope(1.0, 17.0, 8)
        self.assertEqual((lo, hi, c), (17, 17, 2))

    def test_no_interior_leakage(self):
        for h in GAPS:
            q = np.zeros(4 * h + 1)
            a, b, idx = windows(q, h)
            q[1::h] = 300
            anew, bnew, _ = windows(q, h)
            np.testing.assert_array_equal(a, anew)
            self.assertTrue(np.all(bnew.max(1) > b.max(1)))
            torch.testing.assert_close(inputs(a, h, True), inputs(anew, h, True))

    def test_support(self):
        z = radial(torch.tensor([[0.9, 0.9], [2.0, 2.0]]))
        self.assertAlmostEqual(z[0, -1].item(), 1.0)
        self.assertEqual(z[-1].sum(), 0)

    def test_architecture(self):
        for h, c in itertools.product(GAPS, [False, True]):
            net = BalanceNet(h, c)
            a = np.arange(20, dtype="float32").reshape(-1, 4)
            f = inputs(a, h, c)
            q, u = net(f, torch.tensor(a))
            np.testing.assert_allclose(q.detach().numpy()[:, [0, -1]], a[:, 1:3])
            self.assertGreaterEqual(q.min().item(), 0)
            self.assertLessEqual(u.abs().max().item(), 1)
            self.assertLess(
                abs(
                    sum(p.numel() for p in net.parameters()) / parameter_count(64, 7, h)
                    - 1
                ),
                0.02,
            )
            net.objective(f, torch.tensor(a), torch.ones(5, h + 1), 0.5).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    @unittest.skipUnless(Path("data/depths.npz").exists(), "rebuild data first")
    def test_splits_and_hashes(self):
        d = pd.read_csv("data/runs.csv")
        x = d[d.split != "excluded"]
        self.assertEqual(d.n.sum(), 12565672)
        self.assertEqual(d.id.nunique(), 94)
        self.assertEqual(x.crop_sha256.nunique(), 90)
        self.assertEqual(
            x.split.value_counts().to_dict(),
            dict(train=50, validation=16, test=16, cubic=8),
        )
        self.assertTrue(((x.tcp == "cubic") == (x.split == "cubic")).all())
        self.assertEqual(
            x.groupby(["tcp", "action", "setting_cells", "flows"])
            .split.nunique()
            .max(),
            1,
        )
        with np.load("data/depths.npz") as z:
            for row in x.itertuples():
                self.assertEqual(
                    hashlib.sha256(z[row.id].tobytes()).hexdigest(), row.crop_sha256
                )
                self.assertEqual(len(z[row.id]), 65537)

    @unittest.skipUnless(Path("data/ns3.npz").exists(), "rebuild data first")
    def test_simulation(self):
        q = np.load("data/ns3.npz")["depth"].astype(int)
        self.assertEqual(q.shape, (24, 65537))
        self.assertLessEqual(np.abs(np.diff(q, axis=1)).max(), 1)

    @unittest.skipUnless(Path("results/summary.csv").exists(), "rebuild scores first")
    def test_public_scores(self):
        pr = pd.read_csv("results/per_run.csv")
        sm = pd.read_csv("results/summary.csv")
        self.assertEqual(len(pr), 2304)
        self.assertEqual(len(sm), 144)
        for a in sm.itertuples():
            g = pr[(pr.method == a.method) & (pr.split == a.split) & (pr.h == a.h)]
            self.assertAlmostEqual(g.mae.mean(), a.mae, 6)
            self.assertEqual(g.n.sum(), a.count)
            self.assertTrue((g.hidden_detected <= g.hidden_events).all())
            if a.split == "ns3":
                self.assertEqual(g.exceeded.sum(), 0)


if __name__ == "__main__":
    unittest.main()
