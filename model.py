"""Sparse queue context, feasible envelope, and discrete physics-informed models."""

import math
import numpy as np
import torch
from torch import nn

UNIT = 114.0
GAPS = (8, 16, 32, 64)
SEEDS = (11, 29, 47, 71, 101)


def windows(q, h, idx=None):
    """Use one preceding and one following sample. No peak is an input."""
    anchors = q[::h]
    if idx is None:
        idx = np.arange(1, len(anchors) - 2)
    a = anchors[idx[:, None] + np.arange(-1, 3)]
    dense = q[idx[:, None] * h + np.arange(h + 1)]
    return a.astype("float32"), dense.astype("float32"), idx


def envelope(x, y, h):
    cap = np.maximum(1.0, np.abs(y - x) / h)
    center = np.clip(np.rint((h + (y - x) / cap) / 2), 0, h)
    return (
        np.maximum(x, y),
        np.maximum(
            np.maximum(x, y), np.minimum(x + cap * center, y + cap * (h - center))
        ),
        cap,
    )


def features(a, h):
    return np.column_stack(
        (np.arcsinh(a / 16) / 3, np.clip(np.diff(a, axis=1) / h, -2, 2))
    ).astype("float32")


def radial(z, radius=0.95):
    """C4 Wendland functions on 16 disks in the slope plane."""
    c = torch.linspace(-0.9, 0.9, 4, device=z.device, dtype=z.dtype)
    centers = torch.cartesian_prod(c, c)
    r = torch.linalg.vector_norm(z[:, None, :] - centers[None, :, :], dim=2) / radius
    return torch.relu(1 - r) ** 6 * (1 + 6 * r + (35 / 3) * r**2)


def inputs(a, h, circular=False, radius=0.95):
    f = torch.as_tensor(features(a, h))
    if circular:
        z = torch.stack((f[:, 5], (f[:, 4] - f[:, 6]) / 2), 1)
        f = torch.cat((f, radial(z, radius)), dim=1)
    return f


def parameter_count(w, d, h):
    return (d + 1) * w + (w + 1) * w + (w + 1) * (2 * h - 1)


class BalanceNet(nn.Module):
    def __init__(self, h, circular, direct=False):
        self.direct = direct
        super().__init__()
        d = 23 if circular else 7
        w = min(
            range(40, 80),
            key=lambda v: abs(parameter_count(v, d, h) - parameter_count(64, 7, h)),
        )
        self.seq = nn.Sequential(
            nn.Linear(d, w),
            nn.Tanh(),
            nn.Linear(w, w),
            nn.Tanh(),
            nn.Linear(w, 2 * h - 1),
        )
        self.h = h
        self.register_buffer("s", torch.arange(1, h) / h)

    def forward(self, f, a):
        h = self.h
        x = a[:, 1:2]
        y = a[:, 2:3]
        z = self.seq(f)
        cap = ((y - x).abs() / h).clamp_min(1.0)
        q = (
            x
            + (y - x) * self.s
            + math.sqrt(h) * 4 * self.s * (1 - self.s) * z[:, : h - 1]
        )
        path = torch.cat([x, q.relu(), y], dim=1)
        flux = cap * torch.tanh(z[:, h - 1 :])
        return path, flux

    def objective(self, f, a, q, weight):
        p, flux = self(f, a)
        peak = (p.amax(1) - q.amax(1)).abs().mean()
        shape = (p[:, 1:-1] - q[:, 1:-1]).abs().mean()
        if self.direct:
            # Same initialization and path output. Eliminate the free flux analytically.
            cap = ((a[:, 2:3] - a[:, 1:2]).abs() / self.h).clamp_min(1.0)
            mismatch = (torch.diff(p, dim=1).abs() - cap).relu().square().mean()
        else:
            mismatch = (torch.diff(p, dim=1) - flux).square().mean()
        return peak + 0.20 * shape + weight * mismatch


class Sequence(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "LSTM":
            self.encoder = nn.LSTM(2, 32, batch_first=True)
            self.head = nn.Linear(32, 1)
        else:
            self.lin = nn.Linear(2, 24)
            self.pos = nn.Parameter(torch.randn(1, 4, 24) * 0.10)
            self.encoder = nn.TransformerEncoderLayer(
                24, 4, 48, dropout=0.0, batch_first=True
            )
            self.head = nn.Linear(24, 1)

    def forward(self, f, a):
        z = torch.stack([f[:, :4], torch.nn.functional.pad(f[:, 4:7], (1, 0))], dim=2)
        if self.name == "LSTM":
            y = self.encoder(z)[0][:, -1]
        else:
            y = self.encoder(self.lin(z) + self.pos).mean(1)
        return a[:, 1:3].amax(1) + torch.nn.functional.softplus(self.head(y).flatten())

    def objective(self, f, a, q, weight):
        return (self(f, a) - q.amax(1)).abs().mean()
