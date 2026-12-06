"""
make_figure.py — LAPTOP. Clean main figure from results/main_table.csv (written by eval.py).

One panel per dataset: F1 (95% CI) vs mean reader tokens per question.
Gray dashed line = "compress less" (rate 0.2 -> 0.33 -> full context).
Points above that line beat simply compressing less at the same cost.

    python make_figure.py
  -> results/main_figure_clean.png and .pdf
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SHOW = [  # (condition, legend label, color, marker)
    ("compressed_only@0.2", "Compressed only (rate 0.2)", "#555555", "o"),
    ("compressed_only@0.33", "Compressed only (rate 0.33)", "#999999", "o"),
    ("full@1", "Full context", "black", "s"),
    ("always_fine@0.2/B600", "Always restore, word-level, B=600", "#1f77b4", "^"),
    ("always_fine@0.2/B1200", "Always restore, word-level, B=1200", "#1f77b4", "v"),
    ("always_chunk@0.2/B1200", "Always restore, chunk-level, B=1200", "#17becf", "D"),
    ("drop_gated_fine@0.2/B1200", "Drop-aware gate + restore, B=1200", "#d62728", "*"),
    ("random_fine@0.2/B1200", "Random gate + restore, B=1200", "#9467bd", "X"),
    ("selfcheck_fine@0.2/B600", "LLM self-check + restore, B=600", "#2ca02c", "P"),
]
TITLES = {"hotpotqa": "HotpotQA", "musique": "MuSiQue", "narrativeqa": "NarrativeQA"}


def main():
    t = pd.read_csv("results/main_table.csv")
    dss = [d for d in TITLES if d in set(t.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(4.6 * len(dss), 4.2), squeeze=False)
    handles = {}
    for ax, ds in zip(axes[0], dss):
        g = t[t.dataset == ds].set_index("condition")
        line = [c for c in ("compressed_only@0.2", "compressed_only@0.33", "full@1") if c in g.index]
        ax.plot(g.loc[line, "tokens"], g.loc[line, "F1"], "--", color="#bbbbbb", lw=1.2, zorder=1)
        for cond, label, color, marker in SHOW:
            if cond not in g.index:
                continue
            r = g.loc[cond]
            h = ax.errorbar(r.tokens, r.F1, yerr=[[r.F1 - r.CI_lo], [r.CI_hi - r.F1]], fmt=marker, color=color,
                            ms=11 if marker == "*" else 7, capsize=2, elinewidth=0.8, alpha=0.9, zorder=3)
            handles[label] = h
        ax.set_xscale("log")
        ax.set_title(TITLES[ds], fontsize=12)
        ax.set_xlabel("Mean reader tokens per question (log scale)")
        ax.grid(alpha=0.25, which="both")
    axes[0][0].set_ylabel("F1 (95% CI)")
    line_handle = plt.Line2D([], [], ls="--", color="#bbbbbb", label="Compress less (0.2 → 0.33 → full)")
    fig.legend([line_handle] + list(handles.values()), ["Compress less (0.2 → 0.33 → full)"] + list(handles),
               loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    fig.savefig("results/main_figure_clean.png", dpi=250, bbox_inches="tight")
    fig.savefig("results/main_figure_clean.pdf", bbox_inches="tight")
    print("-> results/main_figure_clean.png / .pdf")


if __name__ == "__main__":
    main()
