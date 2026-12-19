"""Check the analytical controls independently of the raw trace files."""

import unittest
from pathlib import Path
import numpy as np
import torch
import pandas as pd
from model import BalanceNet, inputs, envelope
from diagnostic import check_exact, paired_resampling
from verify import verify


class AnalysisTests(unittest.TestCase):
    def test_bridge_enumeration(self):
        self.assertEqual(check_exact(), 2548)

    def test_direct_control(self):
        a = np.array([[0, 8, 4, 5], [9, 15, 3, 8]], dtype=np.float32)
        ref = torch.zeros((2, 9))
        obs = torch.from_numpy(a)
        for circular in [True, False]:
            model = BalanceNet(8, circular, True)
            x = inputs(a, 8, circular)
            path, _ = model(x, obs)
            cap = torch.tensor([[1.0], [1.5]])
            delta = path.diff(dim=1)
            projected = torch.minimum(cap, torch.maximum(-cap, delta))
            loss = model.objective(x, obs, ref, 0.5)
            expected = (
                path.amax(1).mean()
                + 0.2 * path[:, 1:-1].mean()
                + 0.5 * ((delta - projected) ** 2).mean()
            )
            torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertEqual(
                torch.count_nonzero(model.seq[-1].weight.grad[7:]).item(), 0
            )

    def test_excess_bound(self):
        g = np.random.default_rng(17)
        for h in (7, 8, 13, 64):
            q = np.abs(g.normal(0, 4, (256, h + 1)).cumsum(1))
            l, u, c = envelope(q[:, 0], q[:, -1], h)
            e = np.maximum(np.abs(np.diff(q)) - c[:, None], 0).sum(1)
            self.assertTrue(np.all(q.max(1) <= u + e + 1e-8))
            self.assertTrue(np.all(l <= u + 1e-8))

    def test_reported(self):
        verify(Path("reported"))
        scores = pd.read_csv("reported/scores.csv")
        for row in pd.read_csv("reported/joint.csv").to_dict("records"):
            derived = paired_resampling(scores, row["h"])
            for name, val in row.items():
                self.assertAlmostEqual(val, derived[name], places=8)
