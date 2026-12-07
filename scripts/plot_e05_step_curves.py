#!/usr/bin/env python
"""Parse e05 training log and render a "concat step curves" figure.

Mimics outputs/e04/figures/e04_concat_step_curves_1-104.png layout:
  - shared x axis = global step
  - panels (top -> bottom):
      1. score / mean (train-batch EM)
      2. actor/pg_loss
      3. actor/kl_loss
      4. entropy
      5. step time (s)   (+ save-checkpoint markers, mean annotation)
  - each run/phase is drawn as its own coloured line segment.

Usage:
  python scripts/plot_e05_step_curves.py \
      --log logs/e05_train_fa2_4gpu.log \
      --out outputs/e05/figures \
      --phase e05_gigpo_aligned
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METRIC_LINE = re.compile(r"step:\s*(\d+)\s*-\s*(.*)$")


def parse_metric_line(tail: str):
    """tail is the part after 'step:N - '."""
    out = {}
    for token in tail.split(" - "):
        token = token.strip()
        if not token or ":" not in token:
            continue
        key, _, value = token.partition(":")
        key = key.strip()
        value = value.strip()
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = value
    return out


def parse_log(path: str, phase: str):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            # strip ANSI colour codes
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            m = METRIC_LINE.search(line)
            if not m:
                continue
            local_step = int(m.group(1))
            d = parse_metric_line(m.group(2))
            gs = d.get("training/global_step")
            if gs is None:
                continue
            rows.append(
                {
                    "global_step": int(gs),
                    "local_step": local_step,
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
                    # extra, useful for monitoring
                    "reward": d.get("episode/reward/mean", float("nan")),
                    "success_rate": d.get("episode/success_rate", float("nan")),
                    "hotpotqa": d.get("episode/hotpotqa_success_rate", float("nan")),
                    "nq": d.get("episode/nq_success_rate", float("nan")),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No 'step:N - ...' metric lines found in log.")
    df = df.sort_values("global_step").drop_duplicates("global_step", keep="last").reset_index(drop=True)
    return df


def plot(df: pd.DataFrame, phase: str, out_dir: str, tag: str):
    os.makedirs(out_dir, exist_ok=True)

    n = len(df)
    gs = df["global_step"].to_numpy()
    gmin, gmax = int(gs.min()), int(gs.max())

    fig, axes = plt.subplots(5, 1, figsize=(12, 9.6), sharex=True)
    color = "#1f77b4"
    save_color = "#d62728"

    # 1. score
    ax = axes[0]
    ax.plot(gs, df["score"], color=color, lw=1.2, label=f"{phase} (1-{gmax})")
    ax.set_ylabel("score / mean (train-batch EM)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    # 2. pg_loss
    ax = axes[1]
    ax.plot(gs, df["pg_loss"], color=color, lw=1.2)
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_ylabel("actor/pg_loss")
    ax.grid(True, ls=":", alpha=0.5)

    # 3. kl_loss
    ax = axes[2]
    ax.plot(gs, df["kl_loss"], color=color, lw=1.2)
    ax.set_ylabel("actor/kl_loss")
    ax.grid(True, ls=":", alpha=0.5)

    # 4. entropy
    ax = axes[3]
    ax.plot(gs, df["entropy"], color=color, lw=1.2)
    ax.set_ylabel("entropy")
    ax.grid(True, ls=":", alpha=0.5)

    # 5. step time
    ax = axes[4]
    ax.plot(gs, df["step_s"], color=color, lw=1.2, label="step_s")
    save_mask = df["save_s"] > 0
    if save_mask.any():
        ax.scatter(gs[save_mask], df["step_s"][save_mask],
                   marker="|", s=80, color=save_color, label="save_ckpt")
    mean_step = df["step_s"].mean()
    ax.axhline(mean_step, color="k", lw=0.8, ls="--", alpha=0.6)
    ax.annotate(f"mean {phase}={mean_step:.0f}s", xy=(0.99, 0.9), xycoords="axes fraction",
                ha="right", fontsize=9, color="k")
    ax.set_ylabel("step time (s)")
    ax.set_xlabel("global step")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    ax.set_xlim(gmin - 0.5, gmax + 0.5)

    fig.suptitle(f"e05 {phase} — training curves (step {gmin}–{gmax})", fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))

    base = os.path.join(out_dir, f"e05_concat_step_curves_{tag}")
    fig.savefig(base + ".png", dpi=160)
    fig.savefig(base + ".pdf")
    print(f"wrote {base}.png / .pdf")

    # CSV with the same core columns as e04 concat csv
    core = df[["global_step", "local_step", "phase", "step_s", "gen_s", "ref_s", "upd_s",
               "save_s", "score", "entropy", "pg_loss", "kl_loss", "ppo_kl", "grad_norm"]]
    core.to_csv(base + ".csv", index=False)
    # richer csv with extra monitoring metrics
    df.to_csv(os.path.join(out_dir, f"e05_step_metrics_{tag}.csv"), index=False)
    print(f"wrote {base}.csv ({n} steps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/e05_train_fa2_4gpu.log")
    ap.add_argument("--out", default="outputs/e05/figures")
    ap.add_argument("--phase", default="e05_gigpo_aligned")
    ap.add_argument("--tag", default=None, help="suffix for output filenames (default: 1-<max_step>)")
    args = ap.parse_args()

    df = parse_log(args.log, args.phase)
    tag = args.tag or f"1-{int(df['global_step'].max())}"
    plot(df, args.phase, args.out, tag)

    last = df.iloc[-1]
    print("\n=== latest step ===")
    print(f"global_step={last['global_step']}  score={last['score']:.3f}  "
          f"reward={last['reward']:.3f}  success_rate={last['success_rate']:.3f}")
    print(f"entropy={last['entropy']:.3f}  pg_loss={last['pg_loss']:.3f}  "
          f"kl_loss={last['kl_loss']:.3f}  grad_norm={last['grad_norm']:.3f}")


if __name__ == "__main__":
    main()
