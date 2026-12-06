"""
survival.py — LAPTOP. Downstream test of the retrained compressors without any reader:
ANSWER SURVIVAL = among test questions whose gold answer is in the document, the share whose
answer is still in the compressed text. Higher = the compressor keeps what matters.

    python survival.py --models released=cache/scores lemma_filtered=cache/scores_lemma_filtered \\
                        surface_filtered=cache/scores_surface_filtered lemma_unfiltered=cache/scores_lemma_unfiltered
Paired differences vs the first model, cluster bootstrap by document.
"""
import argparse
import json

import numpy as np
import pandas as pd
import tiktoken

from build_store import select
from compressor import ScoredDoc
from data import answer_present, norm_tokens
import eval as ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=scores_dir")
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--rates", nargs="+", type=float, default=[0.2, 0.33])
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
    count = lambda s: len(enc.encode(s))
    models = [m.split("=", 1) for m in args.models]

    rows = []
    for ds in args.datasets:
        qs = [json.loads(l) for l in open(f"data/{ds}.jsonl")]
        qs = [q for q in qs if q["split"] == args.split]
        cache = {}
        for name, path in models:
            for q in qs:
                key = (name, q["doc_id"])
                if key not in cache:
                    cache[key] = ScoredDoc.from_dict(json.load(open(f"{path}/{q['doc_id']}.json")))
        for q in qs:
            orig = norm_tokens(q["context"])
            if not answer_present(orig, q["answers"]):
                continue
            for rate in args.rates:
                for name, _ in models:
                    res = select(cache[(name, q["doc_id"])], rate, "window", count)
                    kept = norm_tokens(" ".join(w.text for w in res.words if w.keep))
                    rows.append({"dataset": ds, "rate": rate, "model": name, "qid": q["id"], "doc_id": q["doc_id"],
                                 "survived": float(answer_present(kept, q["answers"]) is not None),
                                 "keep_share": np.mean([w.keep for w in res.words])})
    df = pd.DataFrame(rows)
    out = []
    base = models[0][0]
    for (ds, rate), g in df.groupby(["dataset", "rate"]):
        b = g[g.model == base].set_index("qid")
        for name, _ in models:
            m = g[g.model == name].set_index("qid")
            mean, lo, hi = ev.cluster_boot(m.reset_index(), "survived")
            d = pd.DataFrame({"doc_id": m.doc_id, "diff": m.survived - b.loc[m.index, "survived"]})
            dm, dlo, dhi = ev.cluster_boot(d, "diff")
            out.append({"dataset": ds, "rate": rate, "model": name, "n": len(m), "survival": 100 * mean,
                        "CI": f"[{100 * lo:.1f}, {100 * hi:.1f}]", f"diff_vs_{base}": 100 * dm,
                        "diff_CI": f"[{100 * dlo:.1f}, {100 * dhi:.1f}]", "sig": dlo > 0 or dhi < 0})
    out = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(out.round(2).to_string(index=False))
    out.to_csv("results/survival_retrained.csv", index=False)


if __name__ == "__main__":
    main()
