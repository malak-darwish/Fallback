"""
eval.py — LAPTOP. Turns the reader's answers into every table and figure of the paper.

Inputs:  prompts/runs.jsonl, prompts/prompts.jsonl, preds*.jsonl (put preds_0/preds_1 in this folder)
Outputs: results/  (CSV tables, PNG figures, failures.jsonl) + a printed summary

    python eval.py
    python eval.py --preds_dir path/to/folder/with/preds

Sections:
 1. main table      F1 (LongBench qa_f1) + 95% bootstrap CI, mean reader tokens, fire rate
 2. paired tests    my method vs each control, paired bootstrap CI of the F1 difference
 3. recovery        share of the full-vs-compressed F1 gap won back
 4. main figure     F1 vs tokens per dataset ("compress less" line vs restore methods)
 5. gate analysis   reader-based labels; AUROC of drop score / reader confidence / combined;
                    offline gate replay at matched fire rates (tuned on DEV, reported on TEST)
 6. cost over K     NarrativeQA: one compression, ten questions
 7. failures        why the method misses: categories + examples
Bootstrap: resample DOCUMENTS (cluster bootstrap), so NarrativeQA's 10 questions per story
are not treated as independent. For 1-question-per-doc datasets this equals resampling questions.
"""

import argparse
import glob
import json
import os
import re
import string
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

MAIN = "drop_gated_fine"
RATE, BUDGET = 0.2, 1200
B_BOOT = 2000


# ------------------------------------------------------------------ LongBench metric (metrics.py)
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_tokens(pred, gold):
    common = Counter(pred) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(pred), same / len(gold)
    return 2 * p * r / (p + r)


def qa_f1(pred, answers):
    pt = normalize_answer(pred).split()
    return max(f1_tokens(pt, normalize_answer(a).split()) for a in answers) if answers else 0.0


# ------------------------------------------------------------------ bootstrap helpers
def cluster_boot(df, value, cluster="doc_id", n=B_BOOT, seed=0):
    """Mean of `value` with a 95% CI, resampling clusters (documents)."""
    g = df.groupby(cluster)[value].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(s).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ------------------------------------------------------------------ load
def load(args):
    rows = []
    for fn in sorted(glob.glob(f"{args.prompts_dir}/runs*.jsonl")):
        rows += [json.loads(l) for l in open(fn)]
    runs = pd.DataFrame(rows)
    preds = {}
    for fn in sorted(glob.glob(f"{args.preds_dir}/preds*.jsonl")):
        for l in open(fn):
            p = json.loads(l)
            preds[p["pid"]] = p
    runs["has_pred"] = runs.pid.isin(preds)
    missing = (~runs.has_pred).sum()
    if missing:
        print(f"WARNING: {missing}/{len(runs)} runs have no answer yet (they are left out).")
    runs = runs[runs.has_pred].copy()
    runs["pred"] = runs.pid.map(lambda x: preds[x]["pred"])
    for k in ("lp_first", "lp_mean", "lp_min"):
        runs[k] = runs.pid.map(lambda x: preds[x].get(k))
    runs["f1"] = [qa_f1(p, a) for p, a in zip(runs.pred, runs.answers)]
    if "split" not in runs:
        runs["split"] = "test"
    runs = add_selfcheck(runs)
    runs["cond"] = [f"{m}@{r:g}" + (f"/B{b}" if b else "") for m, r, b in zip(runs.method, runs.rate, runs.budget)]
    return runs


def add_selfcheck(runs):
    """LLM self-check gate: the reader answers from the compressed context or says NOT ENOUGH INFO.
    If it abstains -> use the restored answer (always_fine, same budget) and pay for BOTH prompts."""
    sc = runs[runs.method == "selfcheck"].set_index("qid")
    if sc.empty:
        return runs
    sc = sc[~sc.index.duplicated()]
    new = []
    for B in sorted(runs[runs.method == "always_fine"].budget.unique()):
        rest = runs[(runs.method == "always_fine") & (runs.budget == B) & (runs.rate == RATE)].set_index("qid")
        for qid in sc.index.intersection(rest.index):
            s_, r_ = sc.loc[qid], rest.loc[qid]
            abstain = "NOT ENOUGH INFO" in str(s_.pred).upper()
            row = r_.to_dict() if abstain else s_.to_dict()
            row.update({"qid": qid, "method": "selfcheck_fine", "budget": int(B), "fired": abstain,
                        "n_tokens": s_.n_tokens + (r_.n_tokens if abstain else 0)})
            new.append(row)
    print(f"self-check: abstained on {np.mean([r['fired'] for r in new]):.0%} of questions")
    return pd.concat([runs, pd.DataFrame(new)], ignore_index=True)


# ------------------------------------------------------------------ 1-3: tables
def main_table(test):
    rows = []
    for (ds, cond), g in test.groupby(["dataset", "cond"]):
        m, lo, hi = cluster_boot(g, "f1")
        rows.append({"dataset": ds, "condition": cond, "n": len(g), "F1": 100 * m, "CI_lo": 100 * lo,
                     "CI_hi": 100 * hi, "tokens": g.n_tokens.mean(), "fire_rate": g.fired.mean()})
    return pd.DataFrame(rows).sort_values(["dataset", "tokens"])


def paired(test, a, b):
    """F1(a) - F1(b) on the same questions, cluster bootstrap CI."""
    out = []
    for ds, g in test.groupby("dataset"):
        A = g[g.cond == a].set_index("qid")
        Bq = g[g.cond == b].set_index("qid")
        common = A.index.intersection(Bq.index)
        if not len(common):
            continue
        d = pd.DataFrame({"doc_id": A.loc[common, "doc_id"], "diff": A.loc[common, "f1"] - Bq.loc[common, "f1"]})
        m, lo, hi = cluster_boot(d, "diff")
        out.append({"dataset": ds, "A": a, "B": b, "dF1": 100 * m, "CI_lo": 100 * lo, "CI_hi": 100 * hi,
                    "significant": lo > 0 or hi < 0, "n": len(common)})
    return out


def recovery(table):
    rows = []
    for ds, g in table.groupby("dataset"):
        f = g.set_index("condition").F1
        full, comp = f.get("full@1"), f.get(f"compressed_only@{RATE:g}")
        if full is None or comp is None:
            continue
        for cond, v in f.items():
            if cond.startswith(("full", "compressed_only")):
                continue
            rows.append({"dataset": ds, "condition": cond,
                         "recovery": (v - comp) / (full - comp) if full != comp else np.nan,
                         "gap_full_minus_comp": full - comp})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 4: figure
def figure(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dss = sorted(table.dataset.unique())
    fig, axes = plt.subplots(1, len(dss), figsize=(5 * len(dss), 4), squeeze=False)
    style = {"full": ("black", "s"), "compressed_only": ("gray", "o"), MAIN: ("tab:red", "*"),
             "always_fine": ("tab:blue", "^"), "always_chunk": ("tab:cyan", "v"),
             "drop_gated_chunk": ("tab:orange", "D"), "random_fine": ("tab:purple", "x"),
             "cmp_gated_fine": ("tab:green", "P")}
    for ax, ds in zip(axes[0], dss):
        g = table[table.dataset == ds]
        base = g[g.condition.str.startswith(("compressed_only", "full"))].sort_values("tokens")
        ax.plot(base.tokens, base.F1, "--", color="gray", lw=1, label="compress less (0.2 → 0.33 → full)")
        for _, r in g.iterrows():
            m = r.condition.split("@")[0]
            c, mk = style.get(m, ("k", "."))
            ax.errorbar(r.tokens, r.F1, yerr=[[r.F1 - r.CI_lo], [r.CI_hi - r.F1]], fmt=mk, color=c,
                        ms=12 if m == MAIN else 7, capsize=2)
            ax.annotate(r.condition.replace("@", " ").replace("/B", " B"), (r.tokens, r.F1), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("mean reader tokens per question (log)")
        ax.set_ylabel("F1")
        ax.set_title(ds)
    axes[0][0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)


# ------------------------------------------------------------------ 5: gate analysis
def gate_frame(runs, split):
    """One row per question at RATE: compressed answer, restored answer, scores, labels."""
    r = runs[runs.split == split]
    comp = r[(r.method == "compressed_only") & (r.rate == RATE)].set_index("qid")
    rest = r[(r.method == "always_fine") & (r.rate == RATE) & (r.budget == BUDGET)].set_index("qid")
    full = r[r.method == "full"].set_index("qid")
    q = comp.index.intersection(rest.index).intersection(full.index)
    if not len(q):
        return pd.DataFrame()
    g = pd.DataFrame({
        "dataset": comp.loc[q, "dataset"], "doc_id": comp.loc[q, "doc_id"],
        "f1_comp": comp.loc[q, "f1"], "f1_rest": rest.loc[q, "f1"], "f1_full": full.loc[q, "f1"],
        "tok_comp": comp.loc[q, "n_tokens"], "tok_rest": rest.loc[q, "n_tokens"],
        "drop": comp.loc[q, "gate_score"].astype(float), "cmp": comp.loc[q, "cmp_score"].astype(float),
        "unconf_mean": -comp.loc[q, "lp_mean"].astype(float), "unconf_min": -comp.loc[q, "lp_min"].astype(float),
    })
    sc = r[r.method == "selfcheck"].drop_duplicates("qid").set_index("qid")
    if len(sc):
        g["selfcheck"] = [float("NOT ENOUGH INFO" in str(sc.loc[x, "pred"]).upper()) if x in sc.index else np.nan
                          for x in g.index]
    g["harmed"] = (g.f1_full >= 0.5) & (g.f1_comp < 0.5)          # compression broke the answer
    g["helps"] = g.f1_rest > g.f1_comp                              # restoring improves F1
    return g


def gate_analysis(runs, outdir):
    dev, test = gate_frame(runs, "dev"), gate_frame(runs, "test")
    if dev.empty or test.empty:
        print("gate analysis skipped (needs dev + test answers for compressed_only and always_fine)")
        return None, None
    feats = ["drop", "unconf_mean", "unconf_min"]
    mu, sd = dev[feats].mean(), dev[feats].std().replace(0, 1)
    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1.0, class_weight="balanced").fit(((dev[feats] - mu) / sd).fillna(0), dev.helps)
        for d in (dev, test):
            d["combined"] = lr.decision_function(((d[feats] - mu) / sd).fillna(0))
    except Exception as e:                      # sklearn missing -> simple z-score sum
        print(f"(logistic regression unavailable: {e}; using z-score sum)")
        for d in (dev, test):
            d["combined"] = ((d[feats] - mu) / sd).fillna(0).sum(1)

    scores = {"drop-aware (mine)": "drop", "compressed-only check (RQ4)": "cmp",
              "reader confidence (mean)": "unconf_mean", "reader confidence (min)": "unconf_min",
              "combined: drop + confidence": "combined"}
    if "selfcheck" in test and test.selfcheck.notna().any():
        scores["LLM self-check (abstain)"] = "selfcheck"
    au = []
    for name, col in scores.items():
        for lab in ("harmed", "helps"):
            au.append({"score": name, "label": lab, "AUROC_dev": auroc(dev[col], dev[lab]),
                       "AUROC_test": auroc(test[col], test[lab])})
    au = pd.DataFrame(au)

    # offline replay: threshold from DEV quantile -> fire on TEST
    rep = []
    for fr in (0.3, 0.5, 0.7):
        for name, col in scores.items():
            if col == "selfcheck":          # binary, fixed fire rate -> reported as its own condition instead
                continue
            thr = np.quantile(dev[col].dropna(), 1 - fr)
            fire = (test[col] > thr).values
            f1 = np.where(fire, test.f1_rest, test.f1_comp)
            tok = np.where(fire, test.tok_rest, test.tok_comp)
            d = test.assign(f1g=f1)
            m, lo, hi = cluster_boot(d, "f1g")
            rep.append({"target_fire": fr, "gate": name, "test_fire": fire.mean(), "F1": 100 * m,
                        "CI_lo": 100 * lo, "CI_hi": 100 * hi, "tokens": tok.mean()})
        # random gate (expected value) and oracle (upper bound) at the same rate
        rep.append({"target_fire": fr, "gate": "random (expected)", "test_fire": fr,
                    "F1": 100 * (fr * test.f1_rest + (1 - fr) * test.f1_comp).mean(), "CI_lo": np.nan,
                    "CI_hi": np.nan, "tokens": (fr * test.tok_rest + (1 - fr) * test.tok_comp).mean()})
        gain = (test.f1_rest - test.f1_comp).values
        k = int(round(fr * len(test)))
        top = np.argsort(-gain)[:k]
        f1o = test.f1_comp.values.copy()
        f1o[top] = test.f1_rest.values[top]
        rep.append({"target_fire": fr, "gate": "oracle (upper bound)", "test_fire": fr, "F1": 100 * f1o.mean(),
                    "CI_lo": np.nan, "CI_hi": np.nan, "tokens": np.nan})
    rep = pd.DataFrame(rep)
    rep = pd.concat([rep, pd.DataFrame([
        {"target_fire": 0.0, "gate": "never restore", "test_fire": 0, "F1": 100 * test.f1_comp.mean(),
         "tokens": test.tok_comp.mean()},
        {"target_fire": 1.0, "gate": "always restore", "test_fire": 1, "F1": 100 * test.f1_rest.mean(),
         "tokens": test.tok_rest.mean()}])], ignore_index=True)
    au.to_csv(f"{outdir}/gate_auroc.csv", index=False)
    rep.to_csv(f"{outdir}/gate_replay.csv", index=False)
    return au, rep


# ------------------------------------------------------------------ 6: cost over K (NarrativeQA)
def cost_over_k(test):
    g = test[test.dataset == "narrativeqa"]
    if g.empty:
        return None
    rows = []
    for cond, h in g.groupby("cond"):
        per_doc = h.groupby("doc_id").agg(q=("qid", "count"), tokens=("n_tokens", "sum"), f1=("f1", "mean"))
        rows.append({"condition": cond, "questions_per_doc": per_doc.q.mean(),
                     "reader_tokens_per_doc": per_doc.tokens.mean(), "F1": 100 * h.f1.mean()})
    return pd.DataFrame(rows).sort_values("reader_tokens_per_doc")


# ------------------------------------------------------------------ 7: failures
def failures(runs, prompts_path, outdir):
    import pickle
    from data import answer_present, norm_tokens

    test = runs[(runs.split == "test")]
    meth = test[(test.method == MAIN) & (test.rate == RATE) & (test.budget == BUDGET)].set_index("qid")
    full = test[test.method == "full"].set_index("qid")
    if meth.empty:
        return None
    need = set(meth.pid)
    ptxt = {}
    for l in open(prompts_path):
        p = json.loads(l)
        if p["pid"] in need:
            ptxt[p["pid"]] = p["prompt"]
    labels = {}
    for ds in meth.dataset.unique():
        path = f"cache/store/{ds}_r{RATE}_window.pkl"
        if os.path.exists(path):
            labels.update(pickle.load(open(path, "rb"))["labels"])
    rows, examples = [], []
    for qid, r in meth.iterrows():
        lab = labels.get(qid)
        if lab is None or not lab["in_original"]:
            continue
        in_ctx = answer_present(norm_tokens(ptxt.get(r.pid, "")), r.answers) is not None
        ok = r.f1 >= 0.5
        full_ok = qid in full.index and full.loc[qid, "f1"] >= 0.5
        if lab["lost"]:
            cat = ("lost: gate did not fire" if not r.fired else
                   "lost: fired, answer not restored" if not in_ctx else
                   "lost: restored, reader still wrong" if not ok else "lost: RECOVERED")
        else:
            cat = ("kept: reader correct" if ok else
                   "kept: reader wrong, but right with full context" if full_ok else
                   "kept: reader wrong even with full context")
        rows.append({"dataset": r.dataset, "category": cat})
        if len([e for e in examples if e["category"] == cat]) < 5:
            examples.append({"category": cat, "qid": qid, "dataset": r.dataset, "answers": r.answers,
                             "pred": r.pred, "f1": round(r.f1, 3), "fired": bool(r.fired)})
    with open(f"{outdir}/failures.jsonl", "w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")
    return pd.DataFrame(rows).groupby(["dataset", "category"]).size().unstack(0).fillna(0).astype(int)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts_dir", default="prompts")
    ap.add_argument("--preds_dir", default=".")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 200)

    runs = load(args)
    test = runs[runs.split == "test"]

    print("\n=== 1. MAIN TABLE (test) — F1 with 95% CI, mean reader tokens ===")
    table = main_table(test)
    table.to_csv(f"{args.out}/main_table.csv", index=False)
    print(table.round(2).to_string(index=False))

    print("\n=== 2. PAIRED DIFFERENCES — my method minus each control (same questions) ===")
    me = f"{MAIN}@{RATE:g}/B{BUDGET}"
    pairs = []
    for other in [f"compressed_only@{RATE:g}", f"always_fine@{RATE:g}/B{BUDGET}",
                  f"always_chunk@{RATE:g}/B{BUDGET}", f"random_fine@{RATE:g}/B{BUDGET}",
                  f"cmp_gated_fine@{RATE:g}/B{BUDGET}", f"drop_gated_chunk@{RATE:g}/B{BUDGET}",
                  "compressed_only@0.33", "full@1"]:
        pairs += paired(test, me, other)
    pairs += paired(test, f"always_fine@{RATE:g}/B{BUDGET}", f"always_chunk@{RATE:g}/B{BUDGET}")
    for B in (600, 1200):
        sc = f"selfcheck_fine@{RATE:g}/B{B}"
        for other in (f"always_fine@{RATE:g}/B{B}", f"compressed_only@{RATE:g}", f"drop_gated_fine@{RATE:g}/B{B}",
                      "compressed_only@0.33"):
            pairs += paired(test, sc, other)
    # "compress hard + restore" vs "compress less" (similar or fewer tokens) and vs no restore
    for B in (600, 1200):
        for m in ("always_fine", "always_chunk"):
            pairs += paired(test, f"{m}@{RATE:g}/B{B}", "compressed_only@0.33")
            pairs += paired(test, f"{m}@{RATE:g}/B{B}", f"compressed_only@{RATE:g}")
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(f"{args.out}/paired.csv", index=False)
    if len(pairs):
        print(pairs.round(2).to_string(index=False))

    print("\n=== 3. RECOVERY of the full-vs-compressed gap (rate 0.2) ===")
    rec = recovery(table)
    rec.to_csv(f"{args.out}/recovery.csv", index=False)
    if len(rec):
        print(rec.round(3).to_string(index=False))

    figure(table, f"{args.out}/main_figure.png")
    print(f"\n=== 4. FIGURE -> {args.out}/main_figure.png ===")

    print("\n=== 5. GATE ANALYSIS (labels from the reader; tuned on dev, reported on test) ===")
    au, rep = gate_analysis(runs, args.out)
    if au is not None:
        print(au.round(3).to_string(index=False))
        print("\nOffline gate replay on TEST (restore = always_fine B1200 when the gate fires):")
        print(rep.round(2).to_string(index=False))

    print("\n=== 6. COST OVER K QUESTIONS PER DOCUMENT (NarrativeQA) ===")
    ck = cost_over_k(test)
    if ck is not None:
        ck.to_csv(f"{args.out}/cost_over_k.csv", index=False)
        print(ck.round(1).to_string(index=False))

    print("\n=== 7. FAILURE CATEGORIES (my method, test, answer in document) ===")
    fc = failures(runs, f"{args.prompts_dir}/prompts.jsonl", args.out)
    if fc is not None:
        fc.to_csv(f"{args.out}/failure_categories.csv")
        print(fc.to_string())
        print(f"examples -> {args.out}/failures.jsonl")


if __name__ == "__main__":
    main()
