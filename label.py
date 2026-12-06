"""
label.py — LAPTOP (CPU). My reimplementation of LLMLingua-2's data annotation:
Algorithm 1 (word labeling by sliding-window alignment) + the two quality filters.

Faithful to the official code (experiments/llmlingua2/data_collection/label_word.py + filter.py):
  * texts are split with spaCy; each token is represented by its LEMMA; lemma "," is dropped
  * every word of the GPT-4 compression is matched (case-insensitive) to the nearest unlabeled
    original word, searching forward then backward from the last match, within window_size (400);
    the window may advance at most window_size/2 per step
  * variation rate  VR = share of compressed words that do not occur in the original at all
    alignment gap   AG = hitting rate - matching rate  (hitting = found words / original words,
                                                        matching = labeled words / original words)
  * filter: drop chunks with VR >= 90th percentile; then, among the rest, AG >= 90th percentile

My ablation (not in the paper): --form surface keeps the SAME alignment and labels, but stores
the original surface words (token.text) instead of lemmas, so the classifier is trained on the
same kind of text it sees at inference.

    pip install spacy datasets && python -m spacy download en_core_web_sm
    python label.py --max_meetings 1000          # ~15-30 min CPU
  -> labels/annot.pkl   (all chunks, both forms, metrics, meeting id)
  -> prints label statistics and how many chunks each filter removes
"""

import argparse
import os
import pickle
import time

import numpy as np


def align(origin_lemmas, comp_lemmas, window_size=400):
    """Algorithm 1. Returns (labels, num_find)."""
    n = len(origin_lemmas)
    origin_set = set(origin_lemmas) | {t.lower() for t in origin_lemmas}
    labels = [False] * n
    num_find, prev = 0, 0
    if n == 0:
        return labels, 0
    for tok in comp_lemmas:
        if tok in origin_set or tok.lower() in origin_set:
            num_find += 1
        tl = tok.lower()
        for i in range(window_size):
            j = min(prev + i, n - 1)                              # look forward
            if origin_lemmas[j].lower() == tl and not labels[j]:
                labels[j] = True
                prev = prev + window_size // 2 if j - prev > window_size // 2 else j
                break
            j = max(prev - i, 0)                                  # look backward
            if origin_lemmas[j].lower() == tl and not labels[j]:
                labels[j] = True
                prev = j
                break
    return labels, num_find


def metrics(labels, num_find, n_origin, n_comp):
    find_rate = num_find / n_comp if n_comp else 0.0
    hitting = num_find / n_origin if n_origin else 0.0
    matching = sum(labels) / len(labels) if labels else 0.0
    return {"comp_rate": n_comp / n_origin if n_origin else 0.0, "variation_rate": 1 - find_rate,
            "hitting_rate": hitting, "matching_rate": matching, "alignment_gap": hitting - matching}


def split(doc, ignore=(",",)):
    """Return (lemmas, surface words) of a spaCy doc, dropping tokens whose lemma is ','."""
    lem, surf = [], []
    for t in doc:
        if t.lemma_ not in ignore:
            lem.append(t.lemma_)
            surf.append(t.text)
    return lem, surf


def apply_filters(rows, vr_pct=90, ag_pct=90):
    """Official filter.py: VR >= 90th pct out, then AG >= 90th pct (of the remainder) out."""
    def cut(rs, key, pct):
        v = np.array([r[key] for r in rs])
        t = np.percentile(v, pct)
        if t <= v.min():            # >=pct% of values tied at the minimum: official code would drop ALL;
            print(f"  note: {key} threshold equals its minimum ({t:.4f}); keeping values <= threshold")
            return [r for r in rs if r[key] <= t], t
        return [r for r in rs if r[key] < t], t

    keep1, t1 = cut(rows, "variation_rate", vr_pct)
    keep2, t2 = cut(keep1, "alignment_gap", ag_pct)
    return keep2, t1, t2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_meetings", type=int, default=1000, help="0 = all")
    ap.add_argument("--window_size", type=int, default=400)
    ap.add_argument("--out", default="labels/annot.pkl")
    ap.add_argument("--n_process", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    import spacy
    from datasets import load_dataset

    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    data = load_dataset("microsoft/MeetingBank-LLMCompressed", split="train")
    origins, comps, meeting = [], [], []
    skipped = 0
    for i, s in enumerate(data):
        if args.max_meetings and i >= args.max_meetings:
            break
        if len(s["prompt_list"]) != len(s["compressed_prompt_list"]):
            skipped += 1
            continue
        origins += s["prompt_list"]
        comps += s["compressed_prompt_list"]
        meeting += [i] * len(s["prompt_list"])
    print(f"{len(origins)} chunks from {len(set(meeting))} meetings ({skipped} meetings skipped: chunk counts differ)")

    t0 = time.time()
    o_docs = nlp.pipe(origins, batch_size=64, n_process=args.n_process)
    c_docs = nlp.pipe(comps, batch_size=64, n_process=args.n_process)
    rows = []
    for k, (od, cd) in enumerate(zip(o_docs, c_docs)):
        o_lem, o_surf = split(od)
        c_lem, _ = split(cd)
        labels, nf = align(o_lem, c_lem, args.window_size)
        rows.append({"meeting": meeting[k], "origin": origins[k], "comp": comps[k],
                     "lemmas": o_lem, "surface": o_surf, "labels": labels,
                     **metrics(labels, nf, len(o_lem), len(c_lem))})
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(origins)}  {(time.time() - t0) / 60:.1f} min")

    kept, t_vr, t_ag = apply_filters(rows)
    keep_ids = {id(r) for r in kept}
    for r in rows:
        r["kept"] = id(r) in keep_ids
    pickle.dump(rows, open(args.out, "wb"))

    keep_share = np.mean([np.mean(r["labels"]) for r in rows if r["labels"]])
    print(f"\nwindow {args.window_size} | mean share of words labeled KEEP {keep_share:.3f} | "
          f"comp rate {np.mean([r['comp_rate'] for r in rows]):.3f}")
    print(f"VR filter: threshold {t_vr:.3f} | AG filter: threshold {t_ag:.3f} | "
          f"kept {len(kept)}/{len(rows)} chunks ({len(kept) / len(rows):.0%})")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
