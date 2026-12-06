"""
make_prompts.py — LAPTOP. Builds every reader prompt for every condition, so Kaggle only generates.

Frozen settings (chosen on the dev split, pilot 2):
    v3 gate: k=1, w=10, type_bonus=0, delta = median of dev scores (fires on ~50% of dev)
    budget B = 1200 extra reader tokens (600 as an ablation); restore = word level, win25+fill (pilot 4)

Conditions per (dataset, rate), TEST split:
    compressed_only    lower bound
    drop_gated_fine    MY METHOD: drop-aware gate + word-level restore (+-25 words around anchors, then fill)
    always_fine        no gate, same restore                      -> does the gate help?
    always_chunk       no gate, whole-chunk restore               -> word- vs chunk-level
    drop_gated_chunk   gate + whole-chunk restore                 -> ablation
    random_fine        random gate at the SAME fire rate          -> is the gate better than chance?
    cmp_gated_fine     gate that sees only the compressed text    -> RQ4: does the drop record matter?
    full               upper bound (original context, LongBench middle truncation)

    python make_prompts.py --rates 0.2 0.33
  -> prompts/prompts.jsonl   UNIQUE prompts (upload this to Kaggle)
  -> prompts/runs.jsonl      one row per (question, condition) -> which prompt, tokens, fired...
"""

import argparse
import hashlib
import json
import os
import pickle

import numpy as np

import fallback as fb
from data import MAX_GEN, build_prompt, truncate_middle

READER = "Qwen/Qwen2.5-7B-Instruct"
MAX_PROMPT = 31500          # LongBench's limit for 32k-context models


def pid_of(prompt):
    return hashlib.md5(prompt.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--rates", nargs="+", type=float, default=[0.2, 0.33])
    ap.add_argument("--selection", default="window")
    ap.add_argument("--budgets", nargs="+", type=int, default=[1200, 600])
    ap.add_argument("--baseline_only_rates", nargs="*", type=float, default=[0.33],
                    help="rates that only get compressed_only (the 'compress less' baseline)")
    ap.add_argument("--dev_fire", type=float, default=0.5, help="gate fires on this share of dev")
    ap.add_argument("--reader_tokenizer", default=READER)
    ap.add_argument("--out", default="prompts")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.reader_tokenizer)
    tok.model_max_length = int(1e9)

    prompts, runs, settings = {}, [], {}

    def add(r, rate, method, budget, d, extra=None):
        p = build_prompt(r["dataset"], d.context, r["question"])
        pid = pid_of(p)
        prompts.setdefault(pid, {"pid": pid, "prompt": p, "dataset": r["dataset"],
                                 "max_new_tokens": MAX_GEN[r["dataset"]]})
        runs.append({"qid": r["id"], "doc_id": r["doc_id"], "dataset": r["dataset"], "rate": rate,
                     "method": method, "budget": budget, "pid": pid, "n_tokens": d.n_tokens,
                     "fired": d.fired, "restored": d.restored, "answers": r["answers"],
                     "split": r["split"], **(extra or {})})

    cfg2 = fb.CheckConfigV2(k=1, w=10, type_bonus=0.0)
    for name in args.datasets:
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        test = [r for r in rows if r["split"] == "test"]
        dev = [r for r in rows if r["split"] == "dev"]

        # full context: once per question (independent of rate); dev too (reader-based labels for tuning)
        for r in test + dev:
            p = truncate_middle(build_prompt(name, r["context"], r["question"]), tok, MAX_PROMPT)
            n = len(tok(p, add_special_tokens=False).input_ids)
            pid = pid_of(p)
            prompts.setdefault(pid, {"pid": pid, "prompt": p, "dataset": name, "max_new_tokens": MAX_GEN[name]})
            runs.append({"qid": r["id"], "doc_id": r["doc_id"], "dataset": name, "rate": 1.0, "method": "full",
                         "budget": 0, "pid": pid, "n_tokens": n, "fired": False, "restored": [],
                         "answers": r["answers"], "split": r["split"]})

        for rate in args.rates:
            blob = pickle.load(open(f"cache/store/{name}_r{rate}_{args.selection}.pkl", "rb"))
            S, E = blob["stores"], blob["q_emb"]

            # freeze delta on DEV
            dev_scores = [fb.v2_scores(S[r["doc_id"]], r["question"], cfg2, E.get(r["id"]))[0].max() for r in dev]
            delta = float(np.quantile(dev_scores, 1 - args.dev_fire))
            cfg = fb.CheckConfigV2(k=1, w=10, delta=delta, type_bonus=0.0)

            test_scores = [fb.v2_scores(S[r["doc_id"]], r["question"], cfg, E.get(r["id"]))[0].max() for r in test]
            fire = float(np.mean(np.array(test_scores) > delta))
            cmp = [fb.cmp_missing(S[r["doc_id"]], r["question"]) for r in test]
            cmp_thr = float(np.quantile(cmp, 1 - fire)) if fire > 0 else float("inf")
            settings[f"{name}_r{rate}"] = {"delta": delta, "test_fire_rate": fire, "cmp_threshold": cmp_thr}
            print(f"{name} rate={rate}: delta={delta:.3f} (dev fire {args.dev_fire:.0%}), test fire {fire:.0%}")

            only_base = rate in args.baseline_only_rates
            for r in test:
                st, qe, q = S[r["doc_id"]], E.get(r["id"]), r["question"]
                add(r, rate, "compressed_only", 0, fb.compressed_only(st),
                    {"gate_score": float(fb.v2_scores(st, q, cfg, qe)[0].max()),
                     "cmp_score": float(fb.cmp_missing(st, q))})
                for B in ([] if only_base else args.budgets):
                    # MY METHOD: drop-aware gate + word-level restore (+-25 words around anchors, then fill)
                    add(r, rate, "drop_gated_fine", B, fb.drop_gated_fine(st, q, B, cfg, qe, **fb.FINE))
                    # control: no gate, always restore (word level) -> tests the gate
                    add(r, rate, "always_fine", B, fb.fine_restore(st, q, B, qe, **fb.FINE))
                    # control: always restore whole chunks -> tests word- vs chunk-level
                    add(r, rate, "always_chunk", B, fb.always_restore(st, q, B, qe))
                    if B == args.budgets[0]:
                        add(r, rate, "drop_gated_chunk", B, fb.drop_gated(st, q, B, cfg, qe))
                        add(r, rate, "random_fine", B, fb.random_fine(st, q, B, fire, qe))
                        add(r, rate, "cmp_gated_fine", B, fb.cmp_gated_fine(st, q, B, cmp_thr, qe))

            # DEV: only what is needed to tune gates offline on reader-based labels
            for r in ([] if only_base else dev):
                st, qe, q = S[r["doc_id"]], E.get(r["id"]), r["question"]
                add(r, rate, "compressed_only", 0, fb.compressed_only(st),
                    {"gate_score": float(fb.v2_scores(st, q, cfg, qe)[0].max()),
                     "cmp_score": float(fb.cmp_missing(st, q))})
                for B in args.budgets:
                    add(r, rate, "always_fine", B, fb.fine_restore(st, q, B, qe, **fb.FINE))

    with open(f"{args.out}/prompts.jsonl", "w") as f:
        for p in sorted(prompts.values(), key=lambda x: len(x["prompt"])):
            f.write(json.dumps(p) + "\n")
    with open(f"{args.out}/runs.jsonl", "w") as f:
        for r in runs:
            f.write(json.dumps(r) + "\n")
    json.dump(settings, open(f"{args.out}/settings.json", "w"), indent=1)
    lens = [len(tok(p["prompt"], add_special_tokens=False).input_ids) for p in prompts.values()]
    print(f"\n{len(runs)} runs -> {len(prompts)} UNIQUE prompts "
          f"(total {sum(lens) / 1e6:.1f}M prompt tokens, longest {max(lens)})")


if __name__ == "__main__":
    main()
