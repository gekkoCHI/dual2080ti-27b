"""Summarise per-call timings from data/virtualfed_calls_timing.csv and draw the README figures.

    python scripts/analyze_timing.py

Each row is one chat-completion call to LM Studio (single stream, one request at a time).
`secs` is wall-clock time for the whole request (prompt processing + generation), so
tokens_per_sec here is END-TO-END generation throughput, a slight underestimate of pure decode speed.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/virtualfed_calls_timing.csv")
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

tps = df.tokens_per_sec
q = tps.quantile([0.05, 0.5, 0.95])
agg = df.completion_tokens.sum() / df.secs.sum()
bins = pd.cut(df.completion_tokens, [0, 1000, 2000, 4000, 8000, 40000],
              labels=["<1k", "1k-2k", "2k-4k", "4k-8k", "8k+"])
by_len = df.groupby(bins, observed=True).agg(calls=("secs", "size"),
                                             median_tps=("tokens_per_sec", "median"),
                                             median_secs=("secs", "median"))

lines = ["| Metric | Value |", "|---|---|",
         f"| Calls measured | {len(df):,} |",
         f"| Tokens generated | {df.completion_tokens.sum() / 1e6:.2f} M |",
         f"| Wall-clock GPU time | {df.secs.sum() / 3600:.1f} h |",
         f"| Throughput, median per call | **{q[0.5]:.1f} tok/s** |",
         f"| Throughput, 5th-95th percentile | {q[0.05]:.1f} - {q[0.95]:.1f} tok/s |",
         f"| Throughput, aggregate (all tokens / all time) | {agg:.1f} tok/s |",
         f"| Output length, median (max) | {df.completion_tokens.median():,.0f} ({df.completion_tokens.max():,}) tokens |",
         f"| Calls cut at the 32,768-token cap | {(df.finish_reason == 'length').sum()} |",
         "", "| Output length | Calls | Median tok/s | Median seconds |", "|---|---|---|---|"]
lines += [f"| {k} | {int(r.calls):,} | {r.median_tps:.1f} | {r.median_secs:.0f} |" for k, r in by_len.iterrows()]
(ROOT / "figures/summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

# 1. distribution of per-call throughput
fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
ax.hist(tps, bins=np.arange(np.floor(tps.min()), np.ceil(tps.max()) + 0.5, 0.5), color=BLUE,
        edgecolor="white", linewidth=1)
ax.axvline(q[0.5], color=INK, linewidth=1.5, linestyle="--")
ax.set_xlim(tps.quantile(0.001) - 0.5, tps.max() + 0.5)
ax.text(q[0.5] + 0.35, ax.get_ylim()[1] * 0.92, f"median {q[0.5]:.1f} tok/s", color=INK, fontsize=10)
ax.set_xlabel("End-to-end generation throughput per call (tokens / second)")
ax.set_ylabel("Calls")
ax.set_title(f"Qwen3.8-27B Q4_K_M on 2x RTX 2080 Ti: {len(df):,} calls", loc="left", fontsize=12)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "throughput_hist.png")

# 2. time vs output length: a straight line = constant speed even at long outputs
fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
ax.scatter(df.completion_tokens / 1000, df.secs / 60, s=9, color=BLUE, alpha=0.35, linewidths=0)
x = np.linspace(0, df.completion_tokens.max(), 50)
ax.plot(x / 1000, x / agg / 60, color=INK, linewidth=1.5, linestyle="--")
ax.text(x[-1] / 1000 * 0.62, x[-1] / agg / 60 * 0.75, f"{agg:.1f} tok/s", color=INK, fontsize=10)
ax.set_xlabel("Tokens generated in the call (thousands)")
ax.set_ylabel("Wall-clock time (minutes)")
ax.set_title("Time per call grows linearly with output length", loc="left", fontsize=12)
ax.grid(color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "time_vs_tokens.png")
print("wrote figures/throughput_hist.png, figures/time_vs_tokens.png, figures/summary.md")
