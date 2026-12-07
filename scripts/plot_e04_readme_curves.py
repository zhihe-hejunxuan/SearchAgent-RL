#!/usr/bin/env python
"""Render a clean E04 training-curves figure for the README.

Three panels only (drop the loss subplots from the full concat figure):
  1. score (train-batch EM)
  2. entropy
  3. step time (s)

Each phase is drawn as its own coloured segment; save-checkpoint steps are
marked on the timing panel. Data: outputs/e04/figures/e04_concat_step_curves_1-104.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE_COLORS = {
    "6gpu_1-40": "#3b82f6",       # blue
    "5gpu_r40_1-15": "#f59e0b",   # amber
    "5gpu_r55": "#10b981",        # green
}
PHASE_LABELS = {
    "6gpu_1-40": "6-GPU · steps 1–40",
    "5gpu_r40_1-15": "5-GPU r40 · steps 41–55",
    "5gpu_r55": "5-GPU r55 · steps 56–104",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/e04/figures/e04_concat_step_curves_1-104.csv")
    ap.add_argument("--out", default="assets/e04_training_curves.png")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).sort_values("global_step").reset_index(drop=True)
    phases = [p for p in PHASE_COLORS if p in set(df["phase"])]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True)
    gs = df["global_step"].to_numpy()

    def draw_phases(ax, col, **kw):
        for p in phases:
            sub = df[df["phase"] == p]
            ax.plot(sub["global_step"], sub[col], color=PHASE_COLORS[p], **kw)

    # ---- panel 1: score ----
    ax = axes[0]
    draw_phases(ax, "score", lw=1.0, alpha=0.35)
    for p in phases:
        sub = df[df["phase"] == p]
        roll = sub["score"].rolling(window=7, center=True, min_periods=1).mean()
        ax.plot(sub["global_step"], roll, color=PHASE_COLORS[p], lw=2.2,
                label=PHASE_LABELS[p])
    ax.set_ylabel("score\n(train-batch EM)")
    ax.set_ylim(0, 0.6)
    ax.grid(True, axis="y")

    # ---- panel 2: entropy ----
    ax = axes[1]
    draw_phases(ax, "entropy", lw=1.4)
    ax.set_ylabel("entropy")
    ax.grid(True, axis="y")

    # ---- panel 3: step time ----
    ax = axes[2]
    draw_phases(ax, "step_s", lw=1.4)
    for p in phases:
        sub = df[df["phase"] == p]
        mean_s = sub["step_s"].mean()
        ax.axhline(mean_s, color=PHASE_COLORS[p], lw=1.0, ls="--", alpha=0.7)
        ax.annotate(f"{mean_s:.0f}s", xy=(sub["global_step"].max(), mean_s),
                    xytext=(3, 3), textcoords="offset points",
                    color=PHASE_COLORS[p], fontsize=8, va="bottom")
    save = df[df["save_s"] > 0]
    ax.scatter(save["global_step"], save["step_s"], marker="|", s=90,
               color="#ef4444", linewidths=1.4, label="save checkpoint", zorder=5)
    ax.set_ylabel("step time (s)")
    ax.set_xlabel("global step")
    ax.grid(True, axis="y")

    # phase boundaries + legend
    for b in (40.5, 55.5):
        for ax in axes:
            ax.axvline(b, color="#bbbbbb", lw=0.9, ls=":", zorder=0)
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=1)

    axes[0].legend(loc="upper left", fontsize=8, frameon=False)

    fig.suptitle("E04 · Search-R1 + GRPO (Qwen2.5-3B-Instruct) — training curves",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
