"""
score_docs.py — run the LLMLingua-2 classifier ONCE per unique document and cache it.
After this, every rate / window-vs-global / chunking choice is computed without the model.

    python score_docs.py --datasets hotpotqa musique narrativeqa      # Kaggle GPU: minutes
  -> cache/scores/<doc_id>.json   (skips docs already done, so it is safe to re-run)
"""

import argparse
import json
import os
import time

from compressor import LLMLingua2Compressor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="cache/scores")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default=None, help="path of a retrained checkpoint (default: Microsoft's)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    comp = LLMLingua2Compressor(args.model, device=args.device) if args.model else LLMLingua2Compressor(device=args.device)
    for name in args.datasets:
        docs = {}
        with open(f"{args.data}/{name}.jsonl") as f:
            for line in f:
                r = json.loads(line)
                docs[r["doc_id"]] = r["context"]
        todo = [d for d in docs if not os.path.exists(f"{args.out}/{d}.json")]
        print(f"{name}: {len(docs)} docs, {len(todo)} to score")
        t0 = time.time()
        for i, d in enumerate(todo):
            sd = comp.score(docs[d])
            with open(f"{args.out}/{d}.json", "w") as f:
                json.dump(sd.to_dict(), f)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(todo)}  {(time.time() - t0) / (i + 1):.1f}s/doc")


if __name__ == "__main__":
    main()
