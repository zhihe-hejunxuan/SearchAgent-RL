#!/usr/bin/env python
"""Render a clean E05 training-curves figure for the README.

Same 3-panel style as the E04 figure (assets/e04_training_curves.png):
  1. score (train-batch EM)   -- raw + rolling mean
  2. entropy
  3. step time (s)            -- mean annotation + save-checkpoint markers

E05 is a single phase (Similarity GiGPO, 200 steps).
Data: outputs/e05/figures/e05_concat_step_curves_1-200.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLOR = "#059669"  # emerald


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/e05/figures/e05_concat_step_curves_1-200.csv")
    ap.add_argument("--out", default="assets/e05_training_curves.png")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).sort_values("global_step").reset_index(drop=True)
    gs = df["global_step"].to_numpy()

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

    # ---- panel 1: score ----
    ax = axes[0]
    ax.plot(gs, df["score"], color=COLOR, lw=1.0, alpha=0.35)
    roll = df["score"].rolling(window=7, center=True, min_periods=1).mean()
    ax.plot(gs, roll, color=COLOR, lw=2.2, label="score (train-batch EM)")
    ax.set_ylabel("score\n(train-batch EM)")
    ax.set_ylim(0, 0.6)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    # ---- panel 2: entropy ----
    ax = axes[1]
    ax.plot(gs, df["entropy"], color=COLOR, lw=1.4)
    ax.set_ylabel("entropy")
    ax.grid(True, axis="y")

    # ---- panel 3: step time ----
    ax = axes[2]
    ax.plot(gs, df["step_s"], color=COLOR, lw=1.4)
    mean_s = df["step_s"].mean()
    ax.axhline(mean_s, color="#555555", lw=1.0, ls="--", alpha=0.7)
    ax.annotate(f"mean {mean_s:.0f}s", xy=(0.99, 0.9), xycoords="axes fraction",
                ha="right", fontsize=9, color="#555555")
    save = df[df["save_s"] > 0]
    ax.scatter(save["global_step"], save["step_s"], marker="|", s=90,
               color="#ef4444", linewidths=1.4, label="save checkpoint", zorder=5)
    ax.set_ylabel("step time (s)")
    ax.set_xlabel("global step")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    fig.suptitle("E05 · Search-R1 + Similarity GiGPO (Qwen2.5-3B-Instruct) — training curves",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
