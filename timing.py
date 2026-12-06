"""
timing.py — LAPTOP. Latency of the per-question steps of the fallback (CPU, no model).

For every TEST question at rate 0.2 it times:
  select       applying the compression rate to the cached scores (once per document in practice)
  gate         drop-aware gate (v2 scores)
  restore600   word-level restore plan + context building, budget 600
  restore1200  same, budget 1200
  chunk1200    whole-chunk restore (similarity order) + context, budget 1200

    python timing.py
  -> results/timing.csv  (+ printed table: mean / median / p95 in milliseconds)
Compression itself (the BERT pass) was timed on the Kaggle T4 by score_docs.py (s/doc in its log).
"""

import json
import pickle
import time

import numpy as np
import pandas as pd
import tiktoken

import fallback as fb
from build_store import select
from compressor import ScoredDoc

RATE = 0.2


def ms(f, reps=3):
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return 1000 * best


def main():
    enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
    count = lambda s: len(enc.encode(s))
    cfg = fb.CheckConfigV2(k=1, w=10, delta=0.6, type_bonus=0.0)
    rows = []
    for ds in ("hotpotqa", "musique", "narrativeqa"):
        blob = pickle.load(open(f"cache/store/{ds}_r{RATE}_window.pkl", "rb"))
        S, E = blob["stores"], blob["q_emb"]
        qs = [json.loads(l) for l in open(f"data/{ds}.jsonl")]
        qs = [q for q in qs if q["split"] == "test"]
        timed_docs = set()
        for q in qs:
            st, qe, question = S[q["doc_id"]], E.get(q["id"]), q["question"]
            r = {"dataset": ds, "n_chunks": len(st.chunks)}
            if q["doc_id"] not in timed_docs:            # once per document
                sd = ScoredDoc.from_dict(json.load(open(f"cache/scores/{q['doc_id']}.json")))
                r["select"] = ms(lambda: select(sd, RATE, "window", count), reps=1)
                timed_docs.add(q["doc_id"])
            r["gate"] = ms(lambda: fb.v2_scores(st, question, cfg, qe))
            r["restore600"] = ms(lambda: fb.fine_restore(st, question, 600, qe, **fb.FINE))
            r["restore1200"] = ms(lambda: fb.fine_restore(st, question, 1200, qe, **fb.FINE))
            r["chunk1200"] = ms(lambda: fb.always_restore(st, question, 1200, qe))
            rows.append(r)
        print(f"{ds}: {len(qs)} questions timed")
    df = pd.DataFrame(rows)
    df.to_csv("results/timing.csv", index=False)
    steps = ["select", "gate", "restore600", "restore1200", "chunk1200"]
    out = []
    for ds, g in df.groupby("dataset"):
        for s in steps:
            v = g[s].dropna()
            out.append({"dataset": ds, "step": s, "per": "document" if s == "select" else "question",
                        "mean_ms": v.mean(), "median_ms": v.median(), "p95_ms": v.quantile(0.95), "n": len(v),
                        "chunks_per_doc": g.n_chunks.mean()})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()