"""
pilot.py — the week-2 decision, with NO reader / NO GPU.

On the DEV split, measures how well the rule-based check detects questions whose answer
was removed by compression, as the thresholds are swept:
    recall      = P(fired | answer lost)              target >= 0.75
    fire rate   = P(fired)                            target <= 0.30
    chunk recall= P(a lost answer chunk is restored within budget B | answer lost)
Also prints the A/B/C/D signal ablation at the chosen thresholds.

    python pilot.py --dataset hotpotqa musique narrativeqa --rate 0.2      (pooled dev set)
  -> results/pilot_<dataset>_r<rate>_<sel>.csv
"""

import argparse
import itertools
import os
import pickle

import numpy as np
import pandas as pd

from fallback import CheckConfig, compute_signals, drop_score, flag, restore_within_budget


def evaluate(items, cfg, budget):
    fired, lost, chunk_hit = [], [], []
    for store, q, qe, lab in items:
        sig = compute_signals(store, q, qe)
        f = flag(sig, cfg)
        fired.append(bool(f.any()))
        lost.append(lab["lost"])
        if lab["lost"]:
            order = [j for j in np.argsort(-drop_score(sig, cfg)) if f[j]]
            R = set(restore_within_budget(store, order, budget))
            chunk_hit.append(bool(R & set(lab["lost_chunks"])))
    fired, lost = np.array(fired), np.array(lost)
    return {
        "fire_rate": fired.mean(),
        "recall": fired[lost].mean() if lost.any() else np.nan,
        "precision": lost[fired].mean() if fired.any() else np.nan,
        "chunk_recall": np.mean(chunk_hit) if chunk_hit else np.nan,
        "n_lost": int(lost.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["hotpotqa"], help="several = pooled")
    ap.add_argument("--rate", type=float, default=0.33)
    ap.add_argument("--selection", default="window")
    ap.add_argument("--budget", type=int, default=600, help="extra reader tokens allowed for restoring")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--store", default="cache/store")
    args = ap.parse_args()

    import json
    items = []
    for name in args.dataset:
        blob = pickle.load(open(f"{args.store}/{name}_r{args.rate}_{args.selection}.pkl", "rb"))
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        items += [(blob["stores"][r["doc_id"]], r["question"], blob["q_emb"].get(r["id"]), blob["labels"][r["id"]])
                  for r in rows if r["split"] == args.split]
    tag = "+".join(args.dataset)

    found = [i for i in items if i[3]["in_original"]]
    lost = [i for i in found if i[3]["lost"]]
    print(f"{tag} rate={args.rate} {args.selection} [{args.split}]: {len(items)} questions, "
          f"answer in original {len(found)}, answer survival {1 - len(lost) / max(len(found), 1):.0%}, "
          f"lost {len(lost)}")
    if not lost:
        print("No lost answers in this split -> nothing to detect at this rate. Try a lower --rate.")
        return
    # the detector is only meaningful where the answer is in the document
    items = found

    has_sem = items[0][2] is not None and items[0][0].chunks[0].emb_orig is not None
    d_lex_grid = [0.5, 1, 2, 3, 4, 6, 8, 1e9]
    d_sem_grid = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 1e9] if has_sem else [1e9]
    rows_out = []
    for dl, ds in itertools.product(d_lex_grid, d_sem_grid):
        m = evaluate(items, CheckConfig(dl, ds), args.budget)
        rows_out.append({"d_lex": dl, "d_sem": ds, **m})
    df = pd.DataFrame(rows_out).sort_values(["recall", "fire_rate"], ascending=[False, True])
    os.makedirs("results", exist_ok=True)
    out = f"results/pilot_{tag}_r{args.rate}_{args.selection}.csv"
    df.to_csv(out, index=False)

    ok = df[df.fire_rate <= 0.30]
    best = (ok if len(ok) else df).iloc[0]
    print(df.replace(1e9, np.inf).head(10).to_string(index=False))      # inf = signal switched off
    print(f"\nBest {'with fire rate <= 30%' if len(ok) else '(NO setting fires on <= 30%)'}: "
          f"d_lex={best.d_lex:g} d_sem={best.d_sem:g} "
          f"recall={best.recall:.2f} fire={best.fire_rate:.2f} chunk_recall={best.chunk_recall:.2f}")
    print("DECISION:", "keep the rules" if best.recall >= 0.75 and best.fire_rate <= 0.30
          else "rules below target -> consider the cross-encoder (or report honestly)")

    print("\nSignal ablation at those thresholds:")
    for use in [("lex",), ("typ",), ("neg",), ("sem",), ("lex", "typ"), ("lex", "typ", "neg"),
                ("lex", "typ", "neg", "sem")]:
        if "sem" in use and not has_sem:
            continue
        m = evaluate(items, CheckConfig(best.d_lex, best.d_sem, use), args.budget)
        print(f"  {'+'.join(use):18s} recall {m['recall']:.2f}  fire {m['fire_rate']:.2f}  "
              f"chunk_recall {m['chunk_recall']:.2f}")
    print(f"\nfull table -> {out}")


if __name__ == "__main__":
    main()