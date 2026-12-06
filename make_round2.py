"""
make_round2.py — LAPTOP. Builds the second (small) Kaggle job:
  1. LLM self-check prompts: the compressed (rate 0.2) prompt of every dev + test question, with one
     extra instruction: answer, or reply exactly "NOT ENOUGH INFO" if the context is not enough.
  2. Every prompt from round 1 that still has no answer (the ~15 longest full-context prompts).

    python make_round2.py
  -> prompts/prompts_round2.jsonl   (upload this to Kaggle)
  -> prompts/runs_selfcheck.jsonl   (keep on the laptop; eval.py reads it)
"""

import glob
import hashlib
import json

ABSTAIN = ("If the text above does not contain enough information to answer the question, "
           "reply only: NOT ENOUGH INFO.\n\n")


def pid_of(prompt):
    return hashlib.md5(prompt.encode()).hexdigest()[:16]


def add_abstain(prompt):
    """Insert the abstain instruction right before the final 'Question:' line."""
    i = prompt.rfind("Question:")
    assert i > 0, "prompt has no 'Question:'"
    return prompt[:i] + ABSTAIN + prompt[i:]


def main():
    prompts = {json.loads(l)["pid"]: json.loads(l) for l in open("prompts/prompts.jsonl")}
    runs = [json.loads(l) for l in open("prompts/runs.jsonl")]
    answered = set()
    for fn in glob.glob("preds*.jsonl"):
        answered |= {json.loads(l)["pid"] for l in open(fn)}

    out, sc_runs = {}, []
    # 1. self-check prompts
    for r in runs:
        if r["method"] == "compressed_only" and r["rate"] == 0.2:
            p = prompts[r["pid"]]
            new = add_abstain(p["prompt"])
            pid = pid_of(new)
            out[pid] = {"pid": pid, "prompt": new, "dataset": p["dataset"], "max_new_tokens": p["max_new_tokens"]}
            sc_runs.append({**r, "method": "selfcheck", "pid": pid,
                            "n_tokens": r["n_tokens"] + 25})          # ~25 tokens of extra instruction
    # 2. leftovers from round 1
    missing = {r["pid"] for r in runs} - answered
    for pid in missing:
        out[pid] = prompts[pid]

    with open("prompts/prompts_round2.jsonl", "w") as f:
        for p in sorted(out.values(), key=lambda x: len(x["prompt"])):
            f.write(json.dumps(p) + "\n")
    with open("prompts/runs_selfcheck.jsonl", "w") as f:
        for r in sc_runs:
            f.write(json.dumps(r) + "\n")
    print(f"self-check prompts: {len(sc_runs)}  |  round-1 leftovers: {len(missing)}  |  "
          f"total to upload: {len(out)}  ({sum(len(p['prompt']) for p in out.values()) / 4e6:.1f}M tokens approx.)")


if __name__ == "__main__":
    main()
