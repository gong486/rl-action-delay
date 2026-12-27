"""Render the README plot and standalone seed explorer from episode logs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import jitter
from analysis import summarize
from blocks import SIZES, schedule
from expanded import ALL, METHODS
from run import ROOT

COLORS = ["#566c87", "#007a74", "#93589a", "#c14b23"]
LABELS = ["Base", "State", "Velocity", "Memory"]


def figure(rows, out):
    ink = "#172e43"
    plt.rcParams.update(
        {
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#cddae2",
            "axes.labelcolor": ink,
            "font.size": 11,
            "ytick.major.size": 0,
        }
    )
    fig = plt.figure(figsize=(11.5, 5.1))
    fig.text(0.06, 0.89, "Same delay count, different timing", weight="bold", size=19)
    fig.text(
        0.06,
        0.816,
        "HalfCheetah-v5    /    500 delayed steps per 1,000    /    8 training seeds × 20 resets",
        color="#50657c",
    )
    fig.text(0.06, 0.69, "01    Execution schedule", weight="bold", size=13)
    fig.text(0.56, 0.69, "02    Mean episode return", weight="bold", size=13)
    ax = fig.add_axes([0.105, 0.21, 0.34, 0.425])
    ax.imshow(
        [schedule(94001, n) for n in SIZES],
        interpolation="nearest",
        cmap=ListedColormap(["#dae6eb", "#007a74"]),
        aspect="auto",
    )
    for i in range(1, len(SIZES)):
        ax.axhline(i - 0.5, color="white", lw=7)
    ax.set(
        yticks=range(5),
        yticklabels=SIZES,
        xticks=[0, 499, 999],
        xticklabels=[1, 500, 1000],
        ylabel="Block size (steps)",
        xlabel="Time step   /   reset 94001",
    )
    ax.text(0.03, -0.43, "■  Immediate", color="#70889c", transform=ax.transAxes)
    ax.text(0.52, -0.43, "■  One step late", color=COLORS[1], transform=ax.transAxes)
    ax = fig.add_axes([0.565, 0.21, 0.388, 0.425])
    ax.grid(axis="y", color="#dfe7eb", lw=0.85)
    vals = {
        (r["method"], r["condition"]): r["mean"] for r in rows if r["study"] == "blocks"
    }
    for m, c, label, mark in zip(METHODS, COLORS, LABELS, ["o", "s", "^", "D"]):
        y = [vals[m, n] for n in SIZES]
        ax.plot(range(5), y, label=label, color=c, marker=mark, lw=2, ms=6)
    ax.set(
        xticks=range(5),
        xticklabels=SIZES,
        ylim=(800, 2650),
        yticks=[1000, 1500, 2000, 2500],
        xlabel="Block size (steps)",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=4,
        columnspacing=1.1,
        handlelength=1.4,
        frameon=False,
        fontsize=10,
    )
    fig.savefig(out / "timing.png", dpi=170)
    plt.close(fig)


def viewer(details, out):
    payload = {}
    for r in details:
        if r["study"] == "original":
            continue
        key = "blocks" if r["study"] == "blocks" else r["task"]
        payload.setdefault(key, {}).setdefault(r["method"], {}).setdefault(
            r["condition"], []
        ).append(round(r["score"], 6))
    masks = {s: schedule(94001, s).astype(int).tolist() for s in SIZES}
    page = (ROOT / "viewer.html").read_text(encoding="utf8")
    info = {
        "results": payload,
        "seeds": ALL,
        "masks": {
            "blocks": masks,
            "jitter": {
                p: jitter.schedule(94001, p).astype(int).tolist() for p in jitter.RATES
            },
        },
        "colors": COLORS,
    }
    (out / "explorer.html").write_text(
        page.replace("/*RESULTS*/{}", json.dumps(info, separators=(",", ":"))),
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    args = p.parse_args()
    means, details, _ = summarize(args.data, args.out)
    figure(means, args.out)
    viewer(details, args.out)
