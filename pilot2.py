"""
pilot2.py — second pilot (still no reader, no GPU): the relevance-gated v2 check.

1. AUROC of each question-level score for predicting "answer lost" (threshold-free):
     v1  : max drop score of the original A-D rule
     v2  : max anchor-loss over the k most relevant chunks (several k / w / type_bonus)
     cmp : compressed-only check (important question terms missing from the compressed text; RQ4)
2. For the best v2 setting: sweep delta -> fire rate / recall / chunk recall, at two budgets,
   next to always-restore (similarity only, no check) at the same budget.

    python add_words.py          # once, if your stores were built before v2
    python pilot2.py --dataset hotpotqa musique narrativeqa --rate 0.2
"""

import argparse
import itertools
import json
import os
import pickle

import numpy as np
import pandas as pd

from fallback import (CheckConfig, CheckConfigV2, compute_signals, drop_score, phi_terms,
                      restore_within_budget, v2_scores, _sim_order)


def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or not y.any():
        return np.nan
    ranks = pd.Series(s).rank().values                      # average ranks handle ties
    n1, n0 = y.sum(), (~y).sum()
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cmp_score(store, q):
    Q = phi_terms(q)
    kept = set().union(*(phi_terms(c.kept) for c in store.chunks))
    return sum(store.idf.get(t, 1.0) for t in Q - kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--selection", default="window")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--budgets", nargs="+", type=int, default=[600, 1200])
    args = ap.parse_args()

    items = []
    for name in args.dataset:
        blob = pickle.load(open(f"cache/store/{name}_r{args.rate}_{args.selection}.pkl", "rb"))
        assert getattr(blob["stores"][next(iter(blob["stores"]))].chunks[0], "words", None), \
            "stores have no word records -> run: python add_words.py"
        for l in open(f"data/{name}.jsonl"):
            r = json.loads(l)
            lab = blob["labels"][r["id"]]
            if r["split"] == args.split and lab["in_original"]:
                items.append((blob["stores"][r["doc_id"]], r["question"], blob["q_emb"].get(r["id"]), lab))
    y = np.array([it[3]["lost"] for it in items])
    tag = "+".join(args.dataset)
    print(f"{tag} rate={args.rate} {args.selection} [{args.split}]: {len(items)} questions with the answer "
          f"in the document, {y.sum()} lost ({y.mean():.0%})\n")

    # ---------------- 1. AUROC (higher = the score separates lost from not-lost questions)
    rows = []
    v1 = [drop_score(compute_signals(s, q, e), CheckConfig(3.0, 0.05)).max() for s, q, e, _ in items]
    rows.append({"score": "v1 max drop score (A-D)", "auroc": auroc(v1, y)})
    rows.append({"score": "cmp: missing terms in compressed text", "auroc": auroc([cmp_score(s, q) for s, q, _, _ in items], y)})
    v2_cache = {}
    for k, w, tb in itertools.product([1, 3, 5], [10, 20], [0.0, 0.5]):
        cfg = CheckConfigV2(k=k, w=w, type_bonus=tb)
        sc = [v2_scores(s, q, cfg, e)[0].max() for s, q, e, _ in items]
        v2_cache[(k, w, tb)] = sc
        rows.append({"score": f"v2 k={k} w={w} type_bonus={tb}", "auroc": auroc(sc, y)})
    au = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    print("AUROC for predicting a lost answer (0.5 = chance):")
    print(au.to_string(index=False), "\n")

    best = max(v2_cache, key=lambda key: auroc(v2_cache[key], y))
    k, w, tb = best
    sc = np.array(v2_cache[best])
    print(f"Best v2: k={k} w={w} type_bonus={tb}\n")

    # ---------------- 2. delta sweep at fixed budgets, vs always-restore
    out = []
    for B in args.budgets:
        always_hit, always_by_q = [], {}
        for idx, (s, q, e, lab) in enumerate(items):
            if lab["lost"]:
                R = set(restore_within_budget(s, _sim_order(s, q, e), B))
                always_hit.append(bool(R & set(lab["lost_chunks"])))
                always_by_q[idx] = always_hit[-1]
        for delta in np.quantile(sc, [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]):
            cfg = CheckConfigV2(k=k, w=w, delta=float(delta), type_bonus=tb)
            fired, hit, gated_hit = [], [], []
            for idx, ((s, q, e, lab), m) in enumerate(zip(items, sc)):
                f = m > delta
                fired.append(f)
                if lab["lost"]:
                    gated_hit.append(bool(f) and always_by_q[idx])
                    if f:
                        loss, _, top = v2_scores(s, q, cfg, e)
                        order = sorted([j for j in top if loss[j] > delta], key=lambda j: -loss[j])
                        R = set(restore_within_budget(s, order, B))
                        hit.append(bool(R & set(lab["lost_chunks"])))
                    else:
                        hit.append(False)
            fired = np.array(fired)
            out.append({"budget": B, "delta": round(float(delta), 3), "fire_rate": fired.mean(),
                        "recall": fired[y].mean(), "precision": y[fired].mean() if fired.any() else np.nan,
                        "chunk_recall": np.mean(hit), "gated_sim_chunk_recall": np.mean(gated_hit),
                        "always_restore_chunk_recall": np.mean(always_hit)})
    df = pd.DataFrame(out)
    print(df.round(3).to_string(index=False))
    os.makedirs("results", exist_ok=True)
    au.to_csv(f"results/pilot2_auroc_{tag}_r{args.rate}_{args.selection}.csv", index=False)
    df.to_csv(f"results/pilot2_sweep_{tag}_r{args.rate}_{args.selection}.csv", index=False)
    print("\nchunk_recall = lost answers whose chunk got restored (0 if the check did not fire).")
    print("gated_sim_chunk_recall = v3: same gate, but restore by similarity (drop_gated).")
    print("always_restore_chunk_recall = same budget, restores top chunks by similarity for EVERY question.")


if __name__ == "__main__":
    main()