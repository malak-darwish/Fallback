"""
data.py — LongBench loading, dev/test split, and lost-answer labels.

Prompts, max generation lengths and answer normalisation are copied from the official
LongBench repo (config/dataset2prompt.json, config/dataset2maxlen.json, metrics.py).

Usage (laptop or Kaggle):
    python data.py --datasets hotpotqa musique narrativeqa --n 200
  -> data/<dataset>.jsonl          questions (id, doc_id, question, answers, context)
  -> prints how many questions share a document (compress-once, ask-many check)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import string
import zipfile
from collections import defaultdict
from typing import Dict, List, Sequence

# ---------------------------------------------------------------- LongBench config
PROMPTS = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
}
PROMPTS["2wikimqa"] = PROMPTS["hotpotqa"]
MAX_GEN = {"narrativeqa": 128, "hotpotqa": 32, "musique": 32, "2wikimqa": 32}


# ---------------------------------------------------------------- loading
def _from_zip(name: str, cache_dir: str = "data/raw") -> List[dict]:
    """New `datasets` versions can't run LongBench's loading script, so read data.zip directly."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset", cache_dir=cache_dir)
    with zipfile.ZipFile(path) as z:
        member = next(m for m in z.namelist() if m.endswith(f"/{name}.jsonl") or m == f"{name}.jsonl")
        return [json.loads(l) for l in z.read(member).decode("utf-8").splitlines() if l.strip()]


def load_longbench(name: str) -> List[dict]:
    try:
        rows = _from_zip(name)
    except Exception as e:                                   # older datasets: script still works
        print(f"zip load failed ({e}); trying datasets.load_dataset")
        from datasets import load_dataset
        rows = list(load_dataset("THUDM/LongBench", name, split="test", trust_remote_code=True))
    out = []
    for r in rows:
        ctx = r["context"]
        out.append({
            "id": r.get("_id") or hashlib.md5((name + r["input"]).encode()).hexdigest()[:12],
            "dataset": name,
            "doc_id": hashlib.md5(ctx.encode()).hexdigest()[:12],   # same context -> same doc
            "question": r["input"],
            "answers": r["answers"],
            "context": ctx,
            "length": r.get("length"),
        })
    return out


def sample(rows: List[dict], n: int, seed: int = 0) -> List[dict]:
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


def dev_test_split(rows: List[dict], n_dev: int = 50, seed: int = 0):
    """Split by DOCUMENT, so no context appears in both dev (threshold tuning) and test."""
    docs = defaultdict(list)
    for r in rows:
        docs[r["doc_id"]].append(r)
    ids = sorted(docs)
    random.Random(seed).shuffle(ids)
    dev, test = [], []
    for d in ids:
        (dev if len(dev) < n_dev else test).extend(docs[d])
    return dev, test


def build_prompt(dataset: str, context: str, question: str) -> str:
    return PROMPTS[dataset].format(context=context, input=question)


def truncate_middle(prompt: str, tokenizer, max_len: int) -> str:
    """LongBench's rule: keep the first and last max_len/2 tokens (pred.py)."""
    ids = tokenizer(prompt, truncation=False, add_special_tokens=False).input_ids
    if len(ids) <= max_len:
        return prompt
    half = max_len // 2
    return tokenizer.decode(ids[:half], skip_special_tokens=True) + tokenizer.decode(ids[-half:], skip_special_tokens=True)


# ---------------------------------------------------------------- answer matching
def normalize_answer(s: str) -> str:
    """LongBench metrics.py normalisation: lower, strip punctuation and articles, fix spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def norm_tokens(s: str) -> List[str]:
    """Tokens for MATCHING (not scoring). Punctuation becomes a separator, so 'U.S.' in the
    original and 'U . S .' in the compressed text give the same tokens ['u', 's']."""
    s = re.sub(r"[^\w\s]", " ", s.lower())
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


STOP = set("""of in on at to for and or is was were be been by with from as that this it its his her their
he she they we you i not no""".split())


def contains(hay: List[str], needle: List[str]) -> bool:
    if not needle:
        return False
    return f" {' '.join(needle)} " in f" {' '.join(hay)} "


def coverage(hay: List[str], needle: List[str]) -> float:
    """Share of the answer's content words that appear anywhere in hay (for free-form answers)."""
    content = [t for t in needle if t not in STOP] or needle
    hs = set(hay)
    return sum(t in hs for t in content) / max(len(content), 1)


def answer_present(text_tokens: List[str], answers: Sequence[str], fuzzy: float = 0.8):
    """Returns 'exact', 'fuzzy' or None."""
    toks = [norm_tokens(a) for a in answers]
    if any(contains(text_tokens, a) for a in toks):
        return "exact"
    if fuzzy and any(len(a) > 1 and coverage(text_tokens, a) >= fuzzy for a in toks):
        return "fuzzy"
    return None


# ---------------------------------------------------------------- lost-answer labels
def label_question(res, chunks, answers: Sequence[str], fuzzy: float = 0.8) -> Dict:
    """
    res    : CompressionResult with words already assigned to chunks (compressor.assign_chunks)
    chunks : list of (start, end) char spans

    Document level:
      in_original   gold answer appears in the original context
      in_compressed gold answer appears in the compressed context
      lost          in_original and not in_compressed      (RQ1 'answer removed')
    Chunk level:
      answer_chunks chunks whose ORIGINAL text contains the answer
      lost_chunks   answer chunks whose KEPT text no longer contains it  (detector ground truth)
    """
    orig_tok = norm_tokens(res.original)
    kept_tok = norm_tokens(" ".join(w.text for w in res.words if w.keep))
    in_orig = answer_present(orig_tok, answers, fuzzy)
    in_comp = answer_present(kept_tok, answers, fuzzy) if in_orig else None

    by_chunk_all, by_chunk_kept = defaultdict(list), defaultdict(list)
    for w in res.words:
        by_chunk_all[w.chunk].append(w.text)
        if w.keep:
            by_chunk_kept[w.chunk].append(w.text)
    answer_chunks, lost_chunks = [], []
    for j, (s, e) in enumerate(chunks):
        if answer_present(norm_tokens(res.original[s:e]), answers, fuzzy):
            answer_chunks.append(j)
            if not answer_present(norm_tokens(" ".join(by_chunk_kept[j])), answers, fuzzy):
                lost_chunks.append(j)

    return {
        "in_original": in_orig,              # 'exact' / 'fuzzy' / None
        "in_compressed": in_comp,
        "lost": bool(in_orig) and not in_comp,
        "answer_chunks": answer_chunks,
        "lost_chunks": lost_chunks,
    }


# ---------------------------------------------------------------- CLI
def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for name in args.datasets:
        rows = sample(load_longbench(name), args.n)
        dev, test = dev_test_split(rows)
        for r in dev:
            r["split"] = "dev"
        for r in test:
            r["split"] = "test"
        with open(f"{args.out}/{name}.jsonl", "w") as f:
            for r in dev + test:
                f.write(json.dumps(r) + "\n")
        n_docs = len({r["doc_id"] for r in rows})
        words = sorted(len(r["context"].split()) for r in rows)
        print(f"{name}: {len(rows)} questions, {n_docs} unique docs "
              f"({len(rows) / n_docs:.2f} q/doc), dev {len(dev)} / test {len(test)}, "
              f"context words median {words[len(words) // 2]} max {words[-1]}")


if __name__ == "__main__":
    main()