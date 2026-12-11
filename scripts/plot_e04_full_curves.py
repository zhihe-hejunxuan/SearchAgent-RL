#!/usr/bin/env python
"""Render the FULL E04 training curve (all phases incl. the divergence) for the README.

Unlike plot_e04_readme_curves.py (early 3-phase snapshot), this parses every E04
Search-R1 veRL log (r55 + resume1..5) and shows the whole trajectory:
  - score (train-batch EM): rises -> plateaus -> collapses (length-hack divergence)
  - entropy
  - step time
Overlays the 6 evaluated checkpoints' test EM (star = best, g180).

Data:
  base 1-104 CSV + logs/e04_r55_resume*.out  (resume offsets 100/135/180/225/245)
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#3b82f6"
RED = "#ef4444"

RESUME_LOGS = [
    ("logs/e04_r55_resume_nohup.out", "resume1", 100),
    ("logs/e04_r55_resume2_nohup.out", "resume2", 135),
    ("logs/e04_r55_resume3_nohup.out", "resume3", 180),
    ("logs/e04_r55_resume4_nohup.out", "resume4", 225),
    ("logs/e04_r55_resume5_nohup.out", "resume5", 245),
]

# 6 evaluated checkpoints (global_step, test EM%)
EVAL_POINTS = [
    (100, 32.81), (135, 34.38), (180, 38.28), (200, 37.50), (225, 38.28), (245, 29.69),
]
BEST = 180


def parse_log(path, phase, offset):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            m = re.search(r"step:(\d+)\s*-\s*(.*)$", line)
            if not m:
                continue
            local = int(m.group(1))
            d = {}
            for tok in m.group(2).split(" - "):
                if ":" in tok:
                    k, _, v = tok.partition(":")
                    try:
                        d[k.strip()] = float(v.strip())
                    except ValueError:
                        pass
            rows.append({
                "global_step": offset + local,
                "local_step": local,
                "phase": phase,
                "step_s": d.get("timing_s/step", 0.0),
                "score": d.get("critic/score/mean", float("nan")),
                "entropy": d.get("actor/entropy_loss", float("nan")),
                "save_s": d.get("timing_s/save_checkpoint", 0.0),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-csv", default="outputs/e04/figures/e04_concat_step_curves_1-104.csv")
    ap.add_argument("--out", default="assets/e04_training_curves.png")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    base = pd.read_csv(args.base_csv)[
        ["global_step", "local_step", "phase", "step_s", "score", "entropy", "save_s"]
    ]
    frames = [base]
    for log, phase, offset in RESUME_LOGS:
        df = parse_log(log, phase, offset)
        frames.append(df[["global_step", "local_step", "phase", "step_s", "score", "entropy", "save_s"]])
    full = pd.concat(frames, ignore_index=True)
    # resume phases draw last (cover the r55/resume overlap tail)
    full["order"] = full["phase"].map(
        {p: i for i, p in enumerate(["6gpu_1-40", "5gpu_r40_1-15", "5gpu_r55",
                                     "resume1", "resume2", "resume3", "resume4", "resume5"])}
    )
    full = full.sort_values(["order", "global_step"]).reset_index(drop=True)
    full["diverged"] = full["phase"] == "resume5"
    gs = full["global_step"].to_numpy()

    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10,
        "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8,
        "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True)

    def draw(ax, col):
        normal = full[~full["diverged"]]
        div = full[full["diverged"]]
        ax.plot(normal["global_step"], normal[col], color=BLUE, lw=1.0, alpha=0.35)
        if len(div):
            ax.plot(div["global_step"], div[col], color=RED, lw=1.0, alpha=0.5)

    # ---- panel 1: score (with rolling mean + eval points) ----
    ax = axes[0]
    draw(ax, "score")
    for subset, color in [(full[~full["diverged"]], BLUE), (full[full["diverged"]], RED)]:
        if len(subset) == 0:
            continue
        roll = subset["score"].rolling(7, center=True, min_periods=1).mean()
        ax.plot(subset["global_step"], roll, color=color, lw=2.2,
                label="train-batch EM" if color == BLUE else "diverged")
    # eval EM points (test set)
    ax.scatter([p[0] for p in EVAL_POINTS], [p[1] / 100 for p in EVAL_POINTS],
               marker="o", s=38, facecolor="white", edgecolor="#111", linewidth=1.2,
               zorder=6, label="test EM (eval)")
    best_x, best_y = next(p for p in EVAL_POINTS if p[0] == BEST)
    ax.scatter([best_x], [best_y / 100], marker="*", s=260, color="#f59e0b",
               edgecolor="black", linewidth=0.6, zorder=7, label=f"best g{BEST}")
    ax.annotate(f"{best_y:.1f}%", xy=(best_x, best_y / 100), xytext=(4, 8),
                textcoords="offset points", fontsize=8, color="#b45309")
    ax.set_ylabel("score\n(train-batch EM)"); ax.set_ylim(0, 0.6); ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=1)

    # ---- panel 2: entropy ----
    ax = axes[1]
    draw(ax, "entropy")
    roll = full["entropy"].rolling(7, center=True, min_periods=1).mean()
    ax.set_ylabel("entropy"); ax.grid(True, axis="y")

    # ---- panel 3: step time ----
    ax = axes[2]
    draw(ax, "step_s")
    save = full[full["save_s"] > 0]
    ax.scatter(save["global_step"], save["step_s"], marker="|", s=80,
               color="#ef4444", linewidths=1.2, label="save ckpt", zorder=5)
    ax.set_ylabel("step time (s)"); ax.set_xlabel("global step"); ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)

    # divergence boundary
    div_start = full[full["diverged"]]["global_step"].min() if full["diverged"].any() else None
    if div_start is not None:
        for ax in axes:
            ax.axvline(div_start, color="#ef4444", lw=1.0, ls="--", alpha=0.7, zorder=0)
        axes[0].text(div_start + 1, 0.56, "length-hack divergence", color="#dc2626",
                     fontsize=8, rotation=90, va="top")

    fig.suptitle("E04 · Search-R1 + GRPO (Qwen2.5-3B-Instruct) — full training curve",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out} ({len(full)} rows)")


if __name__ == "__main__":
    main()
