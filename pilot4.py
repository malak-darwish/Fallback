"""
pilot4.py — WHERE at word level vs chunk level (laptop, no GPU).

Metric: ANSWER RECOVERY = among dev questions whose answer was removed by compression,
the share whose gold answer is back in the final context X' — against the extra tokens spent.
(Closer to what the reader needs than "was the right chunk restored".)

Strategies (no gate; every question gets restored, so this measures WHERE only):
  chunk          whole chunks, hybrid order (current always_restore)
  win10 / win25  dropped words within +-10 / +-25 words of each question-term anchor
  sent           dropped words of sentences that contain an anchor
  sent+next      ... plus the following sentence (answers often come right after)
  ...+fill       after the anchor pass, leftover budget restores whole chunks (hybrid order)

    python add_words.py      # once: adds p_keep to the word records
    python pilot4.py --dataset hotpotqa musique narrativeqa --rate 0.2
"""

import argparse
import json
import pickle

import numpy as np
import pandas as pd

import fallback as fb
from data import answer_present, norm_tokens

STRATS = {
    "chunk": None,
    "win10": dict(unit="window", w=10, next_sent=False, fill=False),
    "win25": dict(unit="window", w=25, next_sent=False, fill=False),
    "sent": dict(unit="sentence", next_sent=False, fill=False),
    "sent+next": dict(unit="sentence", next_sent=True, fill=False),
    "win25+fill": dict(unit="window", w=25, next_sent=False, fill=True),
    "sent+next+fill": dict(unit="sentence", next_sent=True, fill=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--selection", default="window")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--budgets", nargs="+", type=int, default=[300, 600, 1200, 2400])
    args = ap.parse_args()

    rows = []
    for name in args.dataset:
        blob = pickle.load(open(f"cache/store/{name}_r{args.rate}_{args.selection}.pkl", "rb"))
        first = blob["stores"][next(iter(blob["stores"]))].chunks[0]
        assert first.words and len(first.words[0]) == 3, "run: python add_words.py"
        for l in open(f"data/{name}.jsonl"):
            r = json.loads(l)
            lab = blob["labels"][r["id"]]
            if r["split"] != args.split or not lab["lost"]:
                continue
            st, qe = blob["stores"][r["doc_id"]], blob["q_emb"].get(r["id"])
            for B in args.budgets:
                for s, kw in STRATS.items():
                    if kw is None:
                        d = fb.always_restore(st, r["question"], B, qe)
                    else:
                        d = fb.fine_restore(st, r["question"], B, qe, **kw)
                    rec = answer_present(norm_tokens(d.context), r["answers"]) is not None
                    rows.append({"dataset": name, "budget": B, "strategy": s, "recovered": rec,
                                 "extra_tokens": d.n_tokens - st.n_compressed, "n_chunks": len(d.restored)})
    df = pd.DataFrame(rows)
    n = len(df) // (len(STRATS) * len(args.budgets))
    print(f"{'+'.join(args.dataset)} rate={args.rate} [{args.split}]: {n} lost-answer questions\n")
    print("ANSWER RECOVERY (share of lost answers back in the context):")
    print(df.pivot_table(index="strategy", columns="budget", values="recovered").round(3).to_string())
    print("\nExtra tokens actually spent (mean):")
    print(df.pivot_table(index="strategy", columns="budget", values="extra_tokens").round(0).to_string())
    print("\nChunks touched (mean):")
    print(df.pivot_table(index="strategy", columns="budget", values="n_chunks").round(1).to_string())
    B = args.budgets[2] if len(args.budgets) > 2 else args.budgets[-1]
    print(f"\nPer dataset, budget {B}:")
    print(df[df.budget == B].pivot_table(index="strategy", columns="dataset", values="recovered").round(3).to_string())
    df.to_csv(f"results/pilot4_{'+'.join(args.dataset)}_r{args.rate}.csv", index=False)


if __name__ == "__main__":
    main()
