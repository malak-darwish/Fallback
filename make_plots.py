"""
make_plots.py — LAPTOP. Extra figures for the paper, from files you already have.
Each plot is skipped (with a message) if its input file is missing.

  fig_gate_replay      F1 vs share of questions restored: single signals vs random vs oracle
  fig_gate_auroc       AUROC of every gate signal ("restoring helps"), chance line at 0.5
  fig_survival_rate    answer survival at rate 0.33 vs 0.2, per dataset (RQ1)
  fig_restore_budget   lost answers recovered vs restore budget: word-level vs chunk-level (pilot 4, test)
  fig_cost_over_k      NarrativeQA: total reader tokens for K questions on one story
  fig_failures         where lost answers go: recovered / gate silent / not restored / reader wrong

    python make_plots.py
  -> results/fig_*.png and .pdf
"""

import glob
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = "results"
DS = {"hotpotqa": "HotpotQA", "musique": "MuSiQue", "narrativeqa": "NarrativeQA"}
COL = {"hotpotqa": "#1f77b4", "musique": "#ff7f0e", "narrativeqa": "#2ca02c"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{R}/{name}.png", dpi=250, bbox_inches="tight")
    fig.savefig(f"{R}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {R}/{name}.png")


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(s).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ------------------------------------------------------------------ 1 + 2: gates
SIGNALS = {"drop": "Drop-aware (mine)", "cmp": "Compressed-only check", "unconf_mean": "Reader unconfidence (mean)",
           "unconf_min": "Reader unconfidence (min)", "abstain": "LLM self-check", "ungrounded": "Answer not grounded",
           "hedging": "Answer hedges", "type_miss": "Answer-type mismatch", "ans_len": "Answer length"}


def gate_plots():
    path = f"{R}/gate_study_features.csv"
    if not os.path.exists(path):
        print(f"skip gate plots: {path} missing (run gate_study.py)")
        return
    d = pd.read_csv(path)
    gain = (d.f1_rest - d.f1_comp).values
    rates = np.linspace(0, 1, 21)

    def curve(score):
        score = np.asarray(score, float)
        order = np.lexsort((np.random.default_rng(0).random(len(score)), -score))
        out = []
        for fr in rates:
            fire = np.zeros(len(d), bool)
            fire[order[: int(round(fr * len(d)))]] = True
            out.append(100 * np.where(fire, d.f1_rest, d.f1_comp).mean())
        return out

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    rand = [100 * (fr * d.f1_rest + (1 - fr) * d.f1_comp).mean() for fr in rates]
    ax.plot(rates * 100, curve(gain), color="black", lw=2, label="Oracle (hindsight)")
    ax.plot(rates * 100, rand, "--", color="gray", lw=2, label="Random gate")
    for col, c in (("drop", "#d62728"), ("unconf_min", "#1f77b4"), ("cmp", "#9467bd"), ("ungrounded", "#8c564b")):
        if col in d:
            ax.plot(rates * 100, curve(d[col].fillna(d[col].median())), color=c, lw=1.4, label=SIGNALS[col])
    if "abstain" in d and d.abstain.notna().any():
        fr = d.abstain.mean()
        ax.scatter([100 * fr], [100 * np.where(d.abstain > 0, d.f1_rest, d.f1_comp).mean()], marker="P", s=90,
                   color="#2ca02c", zorder=5, label="LLM self-check (its own abstain rate)")
    ax.set_xlabel("Questions restored (%)")
    ax.set_ylabel("F1")
    ax.set_title("Deciding when to restore: no signal beats random")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save(fig, "fig_gate_replay")

    rows = [(lab, auroc(d[c].fillna(d[c].median()), d.helps)) for c, lab in SIGNALS.items() if c in d]
    rows.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.barh([r[0] for r in rows], [r[1] for r in rows],
            color=["#d62728" if "mine" in r[0] else "#7f7f7f" for r in rows])
    ax.axvline(0.5, color="black", ls="--", lw=1)
    ax.text(0.502, -0.6, "chance", fontsize=8)
    ax.set_xlim(0.4, 0.75)
    ax.set_xlabel("AUROC for 'restoring helps' (dev + test)")
    ax.set_title("Gate signals")
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.003, i, f"{r[1]:.2f}", va="center", fontsize=8)
    save(fig, "fig_gate_auroc")


# ------------------------------------------------------------------ 3: survival vs rate
def survival_plot():
    vals = {}
    for ds in DS:
        for rate in (0.33, 0.2):
            p = f"cache/store/{ds}_r{rate}_window.pkl"
            if not os.path.exists(p):
                continue
            lab = pickle.load(open(p, "rb"))["labels"]
            found = [l for l in lab.values() if l["in_original"]]
            if found:
                surv = 1 - np.mean([l["lost"] for l in found])
                se = np.sqrt(surv * (1 - surv) / len(found))
                vals[(ds, rate)] = (100 * surv, 196 * se)
    if not vals:
        print("skip survival plot: cache/store/*.pkl missing")
        return
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    x = np.arange(len(DS))
    for k, (rate, shade) in enumerate(((0.33, 0.45), (0.2, 0.9))):
        m = [vals.get((ds, rate), (np.nan, 0))[0] for ds in DS]
        e = [vals.get((ds, rate), (np.nan, 0))[1] for ds in DS]
        ax.bar(x + (k - 0.5) * 0.38, m, 0.38, yerr=e, capsize=3, color=[COL[d] for d in DS], alpha=shade,
               label=f"rate {rate} (≈{1 / rate:.0f}× compression)")
        for xi, mi in zip(x, m):
            ax.text(xi + (k - 0.5) * 0.38, mi + 2, f"{mi:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x, list(DS.values()))
    ax.set_ylabel("Answer survival (%)")
    ax.set_ylim(50, 105)
    ax.set_title("Share of answers still in the compressed text")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_survival_rate")


# ------------------------------------------------------------------ 4: restore budget
def budget_plot():
    files = sorted(glob.glob(f"{R}/pilot4_*_r0.2.csv"))
    if not files:
        print("skip budget plot: results/pilot4_*_r0.2.csv missing")
        return
    df = pd.read_csv(files[-1])
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for s, lab, c, mk in (("chunk", "Whole chunks", "#17becf", "D"), ("win25+fill", "Word-level (±25 words)", "#1f77b4", "^")):
        g = df[df.strategy == s].groupby("budget").recovered.agg(["mean", "count"])
        se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"])
        ax.errorbar(g.index, 100 * g["mean"], yerr=196 * se, marker=mk, color=c, capsize=3, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks([300, 600, 1200, 2400], ["300", "600", "1200", "2400"])
    ax.set_xlabel("Restore budget (extra reader tokens)")
    ax.set_ylabel("Lost answers back in context (%)")
    ax.set_title(f"Where to restore (n = {int(g['count'].iloc[0])} lost answers)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save(fig, "fig_restore_budget")


# ------------------------------------------------------------------ 5: cost over K
def cost_plot():
    p = f"{R}/main_table.csv"
    if not os.path.exists(p):
        print("skip cost plot: results/main_table.csv missing")
        return
    t = pd.read_csv(p)
    t = t[t.dataset == "narrativeqa"].set_index("condition")
    K = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    for cond, lab, c, ls in (("full@1", "Full context", "black", "-"),
                             ("compressed_only@0.33", "Compress less (0.33)", "#999999", "-"),
                             ("always_fine@0.2/B600", "Compress 0.2 + restore 600", "#1f77b4", "-"),
                             ("compressed_only@0.2", "Compress 0.2, no restore", "#555555", "--")):
        if cond in t.index:
            r = t.loc[cond]
            ax.plot(K, K * r.tokens / 1000, ls, color=c, marker="o", ms=3, label=f"{lab}  (F1 {r.F1:.1f})")
    ax.set_xlabel("Questions asked about the same story (K)")
    ax.set_ylabel("Total reader tokens (thousands)")
    ax.set_title("NarrativeQA: compress once, ask many")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    save(fig, "fig_cost_over_k")


# ------------------------------------------------------------------ 6: failures
def failure_plot():
    p = f"{R}/failure_categories.csv"
    if not os.path.exists(p):
        print("skip failure plot: results/failure_categories.csv missing")
        return
    f = pd.read_csv(p, index_col=0)
    cats = [("lost: RECOVERED", "Recovered", "#2ca02c"), ("lost: gate did not fire", "Gate did not fire", "#d62728"),
            ("lost: fired, answer not restored", "Fired, answer not restored", "#ff7f0e"),
            ("lost: restored, reader still wrong", "Restored, reader still wrong", "#9467bd")]
    cols = [c for c in DS if c in f.columns]
    tot = sum(f.loc[c[0], cols] for c in cats if c[0] in f.index)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    bottom = np.zeros(len(cols))
    for key, lab, c in cats:
        if key not in f.index:
            continue
        v = 100 * f.loc[key, cols].values / tot.values
        ax.bar([DS[x] for x in cols], v, bottom=bottom, color=c, label=lab)
        for i, (b, vi) in enumerate(zip(bottom, v)):
            if vi > 6:
                ax.text(i, b + vi / 2, f"{vi:.0f}%", ha="center", va="center", fontsize=8, color="white")
        bottom += v
    for i, n in enumerate(tot.values):
        ax.text(i, 101, f"n={int(n)}", ha="center", fontsize=8)
    ax.set_ylabel("Share of lost answers (%)")
    ax.set_ylim(0, 108)
    ax.set_title("What happened to answers removed by compression")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    save(fig, "fig_failures")


def main():
    os.makedirs(R, exist_ok=True)
    gate_plots()
    survival_plot()
    budget_plot()
    cost_plot()
    failure_plot()


if __name__ == "__main__":
    main()