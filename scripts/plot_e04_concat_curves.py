#!/usr/bin/env python
"""Build the full E04 concat curve (all phases incl. r55 resume) and plot it.

Phases:
  6gpu_1-40          -> global 1-40
  5gpu_r40_1-15      -> global 41-55
  5gpu_r55           -> global 56-104
  5gpu_r55_resume    -> global 101-135  (resumed from global 100)

Reads the existing 1-104 CSV and parses the resume Search-R1 veRL log for the
extra phase. Plots score / entropy / step-time (3 panels, phase-coloured).
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PHASES = [
    ("6gpu_1-40", "#3b82f6", "6-GPU · 1–40"),
    ("5gpu_r40_1-15", "#f59e0b", "5-GPU r40 · 41–55"),
    ("5gpu_r55", "#10b981", "5-GPU r55 · 56–104"),
    ("5gpu_r55_resume", "#8b5cf6", "5-GPU r55 resume · 101–135"),
]


def parse_searchr1_log(path, phase, global_offset):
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
                "global_step": global_offset + local,
                "local_step": local,
                "phase": phase,
                "step_s": d.get("timing_s/step", 0.0),
                "gen_s": d.get("timing_s/gen", 0.0),
                "ref_s": d.get("timing_s/ref", 0.0),
                "upd_s": d.get("timing_s/update_actor", 0.0),
                "save_s": d.get("timing_s/save_checkpoint", 0.0),
                "score": d.get("critic/score/mean", float("nan")),
                "entropy": d.get("actor/entropy_loss", float("nan")),
                "pg_loss": d.get("actor/pg_loss", float("nan")),
                "kl_loss": d.get("actor/kl_loss", float("nan")),
                "ppo_kl": d.get("actor/ppo_kl", float("nan")),
                "grad_norm": d.get("actor/grad_norm", float("nan")),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-csv", default="outputs/e04/figures/e04_concat_step_curves_1-104.csv")
    ap.add_argument("--resume-log", default="logs/e04_r55_resume_nohup.out")
    ap.add_argument("--resume-offset", type=int, default=100)
    ap.add_argument("--out-csv", default="outputs/e04/figures/e04_concat_step_curves_latest.csv")
    ap.add_argument("--out-png", default="outputs/e04/figures/e04_concat_step_curves_latest.png")
    ap.add_argument("--dpi", type=int, default=160)
    args = ap.parse_args()

    base = pd.read_csv(args.base_csv)
    resume = parse_searchr1_log(args.resume_log, "5gpu_r55_resume", args.resume_offset)
    df = pd.concat([base, resume], ignore_index=True).sort_values(
        ["phase", "local_step"]
    ).reset_index(drop=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[concat] {len(df)} rows -> {args.out_csv} (resume: {len(resume)} steps)")

    colors = {p: c for p, c, _ in PHASES}
    labels = {p: l for p, _, l in PHASES}
    phases = [p for p, _, _ in PHASES if p in set(df["phase"])]

    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10,
        "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8,
        "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True)
    gs = df["global_step"].to_numpy()

    def draw(ax, col, **kw):
        for p in phases:
            sub = df[df["phase"] == p]
            ax.plot(sub["global_step"], sub[col], color=colors[p], **kw)

    # score
    ax = axes[0]
    draw(ax, "score", lw=1.0, alpha=0.35)
    for p in phases:
        sub = df[df["phase"] == p]
        roll = sub["score"].rolling(7, center=True, min_periods=1).mean()
        ax.plot(sub["global_step"], roll, color=colors[p], lw=2.2, label=labels[p])
    ax.set_ylabel("score\n(train-batch EM)"); ax.set_ylim(0, 0.6); ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7, frameon=False)

    # entropy
    ax = axes[1]
    draw(ax, "entropy", lw=1.4)
    ax.set_ylabel("entropy"); ax.grid(True, axis="y")

    # step time
    ax = axes[2]
    draw(ax, "step_s", lw=1.4)
    for p in phases:
        sub = df[df["phase"] == p]
        ax.axhline(sub["step_s"].mean(), color=colors[p], lw=1.0, ls="--", alpha=0.6)
    save = df[df["save_s"] > 0]
    ax.scatter(save["global_step"], save["step_s"], marker="|", s=90,
               color="#ef4444", linewidths=1.4, label="save ckpt", zorder=5)
    ax.set_ylabel("step time (s)"); ax.set_xlabel("global step"); ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=7, frameon=False)

    fig.suptitle("E04 · Search-R1 + GRPO (Qwen2.5-3B-Instruct) — training curves",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(args.out_png, dpi=args.dpi)
    print(f"[concat] wrote {args.out_png}")


if __name__ == "__main__":
    main()
