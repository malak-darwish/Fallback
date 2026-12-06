"""
build_store.py — offline step of the fallback (laptop CPU).

For every dataset x rate x selection: compress from the cached scores (no model needed),
chunk, compute lost terms / removed entities / negations / embeddings, and the
lost-answer labels for every question.

    pip install spacy sentence-transformers && python -m spacy download en_core_web_sm
    python build_store.py --rates 0.33 0.2 --selection window global

  -> cache/store/<dataset>_r<rate>_<selection>.pkl
     {"stores": {doc_id: DocStore}, "labels": {qid: {...}}, "q_emb": {qid: vec}, "meta": {...}}

Entities and original-chunk embeddings don't depend on the rate, so they are memoised.
Flags: --no-spacy / --no-embed to skip signals B(person/place) / D if something won't install.
"""

import argparse
import json
import os
import pickle
import time

import numpy as np

import fallback
from compressor import CompressionResult, ScoredDoc, Word
from data import label_question

READER = "Qwen/Qwen2.5-7B-Instruct"
EMBEDDER = "BAAI/bge-small-en-v1.5"
BGE_QUERY = "Represent this sentence for searching relevant passages: "


def select(doc: ScoredDoc, rate: float, selection: str, counter) -> CompressionResult:
    """Same selection rule as LLMLingua2Compressor.select, without loading the model."""
    import numpy as np

    by_win = [[] for _ in range(doc.n_windows)]
    for i, w in enumerate(doc.words):
        by_win[w.window].append(i)

    def thr(idx):
        weighted = [doc.words[i].prob for i in idx for _ in range(counter(doc.words[i].text))]
        return 1.0 if not weighted else float(np.percentile(weighted, int(100 * (1 - rate) + 1)))

    if selection == "global":
        t = thr(range(len(doc.words)))
        th = [t] * doc.n_windows
    else:
        th = [thr(idx) for idx in by_win]
    words = [Word(w.text, w.prob, (w.prob > th[w.window]) or (th[w.window] == 1.0 and w.prob == 1.0),
                  w.window, w.span) for w in doc.words]
    return CompressionResult(doc.original, words, rate, selection, "", th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique", "narrativeqa"])
    ap.add_argument("--rates", nargs="+", type=float, default=[0.33, 0.2])
    ap.add_argument("--selection", nargs="+", default=["window", "global"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--scores", default="cache/scores")
    ap.add_argument("--out", default="cache/store")
    ap.add_argument("--reader_tokenizer", default=READER)
    ap.add_argument("--chunk_tokens", type=int, default=275)
    ap.add_argument("--no-spacy", action="store_true")
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import tiktoken
    from transformers import AutoTokenizer

    gpt = tiktoken.encoding_for_model("gpt-3.5-turbo")
    gpt_count = lambda s: len(gpt.encode(s))                       # for the percentile (as official)
    rtok = AutoTokenizer.from_pretrained(args.reader_tokenizer)
    rtok.model_max_length = int(1e9)
    count = lambda s: len(rtok(s, add_special_tokens=False).input_ids)   # reader tokens (budgets)

    nlp = None
    if not args.no_spacy:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "tagger", "attribute_ruler"])
        nlp.max_length = 2_000_000
        ent_memo = {}
        orig_extract = fallback.extract_entities

        def memo_extract(text, nlp_=None):
            if text not in ent_memo:
                ent_memo[text] = orig_extract(text, nlp_)
            return ent_memo[text]
        fallback.extract_entities = memo_extract

    embed, embed_q = None, None
    if not args.no_embed:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(EMBEDDER)
        emb_memo = {}

        def embed(texts):
            todo = [t for t in dict.fromkeys(texts) if t not in emb_memo]
            if todo:
                for t, v in zip(todo, st.encode(todo, batch_size=64, normalize_embeddings=True)):
                    emb_memo[t] = v.astype(np.float32)
            return [emb_memo[t] for t in texts]

        def embed_q(qs):
            return st.encode([BGE_QUERY + q for q in qs], batch_size=64, normalize_embeddings=True)

    for name in args.datasets:
        rows = [json.loads(l) for l in open(f"{args.data}/{name}.jsonl")]
        scored = {}
        for r in rows:
            if r["doc_id"] not in scored:
                with open(f"{args.scores}/{r['doc_id']}.json") as f:
                    scored[r["doc_id"]] = ScoredDoc.from_dict(json.load(f))
        q_emb = dict(zip([r["id"] for r in rows], embed_q([r["question"] for r in rows]))) if embed_q else {}

        for rate in args.rates:
            for sel in args.selection:
                t0 = time.time()
                stores, results = {}, {}
                for d, sd in scored.items():
                    res = select(sd, rate, sel, gpt_count)
                    stores[d] = fallback.build_doc_store(d, res, count, nlp, embed, args.chunk_tokens)
                    results[d] = res                            # words now carry chunk ids
                labels = {}
                for r in rows:
                    spans = [c.span for c in stores[r["doc_id"]].chunks]
                    labels[r["id"]] = label_question(results[r["doc_id"]], spans, r["answers"])
                    labels[r["id"]]["split"] = r["split"]
                meta = {"dataset": name, "rate": rate, "selection": sel, "chunk_tokens": args.chunk_tokens,
                        "reader_tokenizer": args.reader_tokenizer, "spacy": nlp is not None,
                        "embed": embed is not None}
                path = f"{args.out}/{name}_r{rate}_{sel}.pkl"
                with open(path, "wb") as f:
                    pickle.dump({"stores": stores, "labels": labels, "q_emb": q_emb, "meta": meta}, f)
                n_orig = sum(s.n_original for s in stores.values())
                n_comp = sum(s.n_compressed for s in stores.values())
                found = [l for l in labels.values() if l["in_original"]]
                lost = sum(l["lost"] for l in found)
                print(f"{name} rate={rate} {sel}: {n_orig / max(n_comp, 1):.1f}x  "
                      f"answer in original {len(found)}/{len(labels)}  lost {lost} "
                      f"({lost / max(len(found), 1):.0%})  [{time.time() - t0:.0f}s] -> {path}")


if __name__ == "__main__":
    main()
