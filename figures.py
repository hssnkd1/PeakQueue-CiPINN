"""Recreate the four manuscript figures without the original packet records."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#94a3b0",
        "axes.labelcolor": "#1c3044",
        "text.color": "#1c3044",
        "xtick.color": "#364a5b",
        "ytick.color": "#364a5b",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
ink, blue, teal, gold, gray = "#162f4a", "#315dab", "#007664", "#b3501d", "#6f7882"


def save(fig, n, out):
    for ext in ["pdf", "png"]:
        fig.savefig(
            out / f"fig{n}.{ext}", dpi=350, bbox_inches="tight", pad_inches=0.06
        )
    plt.close(fig)


def draw(src, out):
    out.mkdir(exist_ok=True, parents=True)
    read = lambda name: pd.read_csv(src / (name + ".csv"))
    sm = read("summary").query("split=='test'").set_index(["method", "h"])
    fig, ax = plt.subplots(figsize=(7, 2.65), layout="constrained")
    j = np.arange(9)
    high = 4 + np.minimum(j, 8 - j)
    ax.grid(axis="y", color="#e7ebef")
    ax.plot(j, high, "o-", color=teal, lw=2.1, ms=5)
    ax.plot(j, j * 0 + 4, "s-", color=blue, lw=1.7, ms=4, mfc="white")
    ax.axhline(6, color=gold, lw=1.4, ls="--")
    ax.text(6.4, 6.19, "Threshold = 6", color=gold)
    ax.text(4, 8.18, "Peak = 8", ha="center", color=teal)
    ax.text(4, 4.21, "Peak = 4", ha="center", color=blue)
    ax.scatter([0, 8], [4, 4], s=48, color=ink, zorder=10)
    ax.set(
        xlabel="Record index",
        ylabel="Queue depth",
        xticks=j,
        yticks=range(4, 9),
        ylim=(3.7, 8.7),
        xlim=(-0.25, 8.25),
    )
    save(fig, 1, out)
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(7.35, 3.25),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1]},
    )
    hs = [8, 16, 32, 64]
    x = np.arange(4)
    ax = axs[0]
    ax.grid(axis="y", color="#e7ebef")
    for m, l, c, mark in [
        ("Endpoints", "Endpoint", gray, "s"),
        ("PINN", "Standard PINN", blue, "o"),
        ("CiPINN", "Circular PINN", teal, "x"),
        ("Boosting", "Boosting", gold, "^"),
    ]:
        ax.plot(
            x,
            [sm.loc[(m, h), "mae"] for h in hs],
            label=l,
            color=c,
            marker=mark,
            ms=6,
            mfc="white",
            lw=1.6,
            ls="--" if m == "CiPINN" else "-",
        )
    ax.set(
        xticks=x,
        xticklabels=hs,
        xlabel="Spacing (records)",
        ylabel="Peak MAE (depth units)",
        ylim=(0, 3.7),
    )
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title(
        "(a)   Error of the maximum", loc="left", fontsize=10, fontweight="bold"
    )
    p = (
        read("paired")
        .query("split=='test' and method=='CiPINN' and reference=='PINN'")
        .sort_values("h")
    )
    q = read("joint").sort_values("h")
    ax = axs[1]
    ax.axvline(0, color=gray, lw=1, ls="--")
    ax.grid(axis="x", color="#e7ebef")
    for offset, lo, hi, c, l in [
        (-0.11, p.lo, p.hi, blue, "Runs"),
        (0.11, q.joint_lo, q.joint_hi, teal, "Runs and seeds"),
    ]:
        ax.errorbar(
            q.delta.to_numpy(),
            x + offset,
            xerr=[
                q.delta.to_numpy() - lo.to_numpy(),
                hi.to_numpy() - q.delta.to_numpy(),
            ],
            fmt="o",
            ms=4,
            capsize=3,
            color=c,
            label=l,
            lw=1.6,
        )
    ax.set(
        yticks=x,
        yticklabels=hs,
        ylim=(4.6, -0.55),
        ylabel="Spacing (records)",
        xlabel="MAE difference (depth units)",
        xticks=[-0.02, 0, 0.02, 0.04],
    )
    ax.legend(
        loc="lower center",
        frameon=False,
        fontsize=8,
        ncol=2,
        handlelength=1.1,
        columnspacing=1.1,
    )
    ax.set_title(
        "(b)   Circular minus standard", loc="left", fontsize=10, fontweight="bold"
    )
    save(fig, 2, out)
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.04), layout="constrained")
    for ax, typ in zip(axes, ["excess", "mae"]):
        for models, c, label, marker in [
            (["MLP", "Direct", "PINN"], blue, "Standard", "o"),
            (["CiMLP", "CiDirect", "CiPINN"], teal, "Circular", "s"),
        ]:
            y = [sm.loc[(m, 16), typ] for m in models]
            ax.plot(range(3), y, marker=marker, ms=5, color=c, label=label, lw=1.6)
        ax.set(
            xticks=[0, 1, 2],
            xticklabels=["None", "Direct", "Balance"],
            xlabel="Penalty",
        )
        ax.grid(axis="y", color="#e7ebef")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.003, 0.11)
    axes[0].set_yticks(
        [0.004, 0.01, 0.02, 0.04, 0.1], ["0.004", "0.01", "0.02", "0.04", "0.10"]
    )
    axes[0].set_ylabel("Excess per transition (log scale)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(ylabel="Peak MAE (depth units)", ylim=(0.965, 0.976))
    axes[0].set_title(
        "(a)   Increment excess", loc="left", fontweight="bold", fontsize=10
    )
    axes[1].set_title("(b)   Peak error", loc="left", fontweight="bold", fontsize=10)
    save(fig, 3, out)
    fig, axes = plt.subplots(
        1, 2, figsize=(7.35, 3.06), sharey=True, layout="constrained"
    )
    sc = read("screen").query("split=='test'")
    for ax, h in zip(axes, [16, 64]):
        for m, c, mark, label in [
            ("Endpoints", gray, "^", "Endpoint"),
            ("PINN", blue, "o", "Standard PINN"),
            ("CiPINN", teal, "s", "Circular PINN"),
        ]:
            d = sc[(sc.method == m) & (sc.h == h)].sort_values("rule")
            xp, yp = d.false_positive.values * 100, d.hidden_recall.values * 100
            ax.plot(xp, yp, lw=1.2, ls="--", color=c)
            ax.scatter(xp[0], yp[0], marker=mark, s=46, color=c, label=label)
            ax.scatter(
                xp[1], yp[1], marker=mark, s=49, edgecolor=c, lw=1.5, facecolor="none"
            )
        ax.set(
            xlabel="False positive rate (%)",
            xlim=(-0.35, 8.5),
            ylim=(-5, 106),
            xticks=[0, 2, 4, 6, 8],
        )
        ax.grid(color="#e7ebef")
        ax.set_title(
            f'({("a" if h==16 else "b")})   Spacing of {h} records',
            loc="left",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylabel("Hidden crossings detected (%)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, 4, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("reported"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    a = p.parse_args()
    draw(a.source, a.out)
