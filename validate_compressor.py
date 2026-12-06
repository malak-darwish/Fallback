"""
validate_compressor.py — compare my compressor with the official LLMLingua-2 library.

Run (laptop CPU is fine for ~50 texts; Kaggle CPU/GPU for more):
    pip install llmlingua transformers torch tiktoken datasets
    python validate_compressor.py --n 50 --rate 0.33

Metric: per text, Jaccard overlap between the positions of words I keep and the
positions the official library keeps, plus exact-label agreement. Target ~99-100%.
"""

import argparse
import json

import numpy as np

from compressor.compressor import DEFAULT_MODEL, LLMLingua2Compressor

WORD_SEP, LABEL_SEP = "\t\t|\t\t", " "


def official_labels(pc, text, rate):
    res = pc.compress_prompt_llmlingua2([text], rate=rate, return_word_label=True,
                                       word_sep=WORD_SEP, label_sep=LABEL_SEP)
    pairs = [x.rsplit(LABEL_SEP, 1) for x in res["fn_labeled_original_prompt"].split(WORD_SEP)]
    return [w for w, _ in pairs], [int(l) for _, l in pairs], res["compressed_prompt"]


def load_texts(n, source):
    if source == "meetingbank":
        from datasets import load_dataset
        ds = load_dataset("microsoft/MeetingBank-LLMCompressed", split="train")
        return [ds[i]["prompt"] for i in range(n)]
    with open(source) as f:                      # or a .jsonl with {"text": ...}
        return [json.loads(l)["text"] for l in f][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--rate", type=float, default=0.33)
    ap.add_argument("--source", default="meetingbank")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from llmlingua import PromptCompressor
    pc = PromptCompressor(model_name=args.model, use_llmlingua2=True, device_map=args.device)
    mine = LLMLingua2Compressor(args.model, device=args.device)

    jac, agree, same_text, report = [], [], 0, []
    for i, text in enumerate(load_texts(args.n, args.source)):
        o_words, o_lab, o_comp = official_labels(pc, text, args.rate)
        r = mine.compress(text, rate=args.rate, selection="window")
        m_words, m_lab = [w.text for w in r.words], r.labels
        if o_words != m_words:
            print(f"[{i}] WORD LISTS DIFFER: official {len(o_words)} vs mine {len(m_words)}")
            report.append({"i": i, "issue": "word list mismatch"})
            continue
        A = {k for k, l in enumerate(o_lab) if l}
        B = {k for k, l in enumerate(m_lab) if l}
        jac.append(len(A & B) / max(len(A | B), 1))
        agree.append(np.mean([a == b for a, b in zip(o_lab, m_lab)]))
        same_text += int(o_comp == r.compressed_text)
        if jac[-1] < 0.99:
            diff = [(k, m_words[k], o_lab[k], m_lab[k]) for k in range(len(o_lab)) if o_lab[k] != m_lab[k]]
            report.append({"i": i, "jaccard": jac[-1], "diffs": diff[:20]})

    print(f"texts compared: {len(jac)}/{args.n}")
    print(f"Jaccard  mean {np.mean(jac):.4f}  min {np.min(jac):.4f}")
    print(f"label agreement mean {np.mean(agree):.4f}")
    print(f"identical compressed string: {same_text}/{len(jac)}")
    with open("validation_report.json", "w") as f:
        json.dump(report, f, indent=1)
    print("differences -> validation_report.json")


if __name__ == "__main__":
    main()