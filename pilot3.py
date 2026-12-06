"""
pilot3.py — fix the WHERE (no reader, no GPU, ~2 min).

Pilot 2 showed the gate (WHEN) is above chance, but restoring by embedding similarity
finds the answer chunk only ~30% of the time. This compares restore strategies by
ANSWER-CHUNK RECALL within budget B: did a chunk containing the gold answer get restored?

Measured on all dev questions whose answer is in the document (~120, not just the 22
lost ones, so the numbers are much less noisy), and separately on the lost ones.

Strategies (all use only the question + stored originals + the drop record, no LLM):
  emb        embedding similarity on original chunks (current)
  lex        idf-weighted term overlap on original chunks (BM25-like)
  hybrid     reciprocal-rank fusion of emb + lex
  hyb+drop   fusion of emb + lex + anchor-loss (drop record) over all chunks
  hyb+nbr    hybrid, each picked chunk followed by its neighbours (j-1, j+1)
  hyb+hop    hybrid top-1, then a second hop: chunks sharing a rare capitalised term
             (bridge entity) with it that the question doesn't mention   [plan §6.5]

    python pilot3.py --dataset hotpotqa musique narrativeqa --rate 0.2
"""

import argparse
import json
import pickle
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from fallback import (STOPWORDS, anchor_loss, phi_terms, restore_within_budget)


def rrf(*orders, k=60):
    score = defaultdict(float)
    for order in orders:
        for r, j in enumerate(order):
            score[int(j)] += 1.0 / (k + r + 1)
    return [j for j, _ in sorted(score.items(), key=lambda x: -x[1])]


def caps(chunk):
    """Capitalised, non-sentence-initial-ish tokens as a cheap entity proxy."""
    out = set()
    for w, *_ in chunk.words:
        t = re.sub(r"[^\w]", "", w)
        if len(t) > 2 and t[:1].isupper() and t.lower() not in STOPWORDS:
            out.add(t.lower())
    return out


def orders_for(store, q, qe):
    n = len(store.chunks)
    Q = phi_terms(q)
    if qe is not None and store.chunks[0].emb_orig is not None:
        emb = list(np.argsort(-np.array([float(qe @ c.emb_orig) for c in store.chunks])))
    else:
        emb = list(range(n))
    lex = list(np.argsort(-np.array([sum(store.idf.get(t, 0) for t in Q & c.terms) for c in store.chunks])))
    hyb = rrf(emb, lex)
    loss = [anchor_loss(c, Q, store.idf, None, 10)[0] for c in store.chunks]
    drop = list(np.argsort(-np.array(loss)))
    hyb_drop = rrf(emb, lex, drop)

    nbr = []
    for j in hyb:
        for x in (j, j - 1, j + 1):
            if 0 <= x < n and x not in nbr:
                nbr.append(x)

    # second hop via bridge entities of the top chunk
    top = hyb[0]
    df = defaultdict(int)
    ent = [caps(c) for c in store.chunks]
    for e in ent:
        for t in e:
            df[t] += 1
    bridge = {t for t in ent[top] if t not in Q and df[t] <= max(2, n // 10)}
    hop2 = [j for j in hyb if j != top and ent[j] & bridge]
    hop = [top]
    for a, b in zip(hop2 + [None] * n, [j for j in hyb if j != top]):   # interleave hop and hybrid
        for x in (a, b):
            if x is not None and x not in hop:
                hop.append(x)

    return {"emb": emb, "lex": lex, "hybrid": hyb, "hyb+drop": hyb_drop, "hyb+nbr": nbr, "hyb+hop": hop}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--selection", default="window")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--budgets", nargs="+", type=int, default=[600, 1200, 2400])
    args = ap.parse_args()

    rows = []
    for name in args.dataset:
        blob = pickle.load(open(f"cache/store/{name}_r{args.rate}_{args.selection}.pkl", "rb"))
        for l in open(f"data/{name}.jsonl"):
            r = json.loads(l)
            lab = blob["labels"][r["id"]]
            if r["split"] != args.split or not lab["in_original"] or not lab["answer_chunks"]:
                continue
            st = blob["stores"][r["doc_id"]]
            ords = orders_for(st, r["question"], blob["q_emb"].get(r["id"]))
            for B in args.budgets:
                for m, order in ords.items():
                    R = set(restore_within_budget(st, order, B))
                    rows.append({"dataset": name, "budget": B, "strategy": m, "lost": lab["lost"],
                                 "hit_answer": bool(R & set(lab["answer_chunks"])),
                                 "hit_lost": bool(R & set(lab["lost_chunks"])) if lab["lost"] else np.nan})
    df = pd.DataFrame(rows)
    n_all = df[(df.budget == args.budgets[0]) & (df.strategy == "emb")].shape[0]
    n_lost = int(df[(df.budget == args.budgets[0]) & (df.strategy == "emb")].lost.sum())

    print(f"Answer-chunk recall, all {n_all} dev questions with the answer in the document:")
    print(df.pivot_table(index="strategy", columns="budget", values="hit_answer").round(3).to_string())
    print(f"\nLost-chunk recall, the {n_lost} lost-answer questions:")
    print(df[df.lost].pivot_table(index="strategy", columns="budget", values="hit_lost").round(3).to_string())
    print(f"\nPer dataset, budget {args.budgets[1]} (answer-chunk recall):")
    print(df[df.budget == args.budgets[1]].pivot_table(index="strategy", columns="dataset",
                                                       values="hit_answer").round(3).to_string())
    df.to_csv(f"results/pilot3_{'+'.join(args.dataset)}_r{args.rate}.csv", index=False)


if __name__ == "__main__":
    main()
