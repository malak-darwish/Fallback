"""
add_words.py — add the per-chunk word records (needed by the v2 check) to stores that were
built before v2 existed. Fast: no spaCy, no embeddings.

    python add_words.py            # updates every cache/store/*.pkl in place
"""
import glob
import json
import pickle

from build_store import select
from compressor import ScoredDoc, assign_chunks


def main():
    import tiktoken
    gpt = tiktoken.encoding_for_model("gpt-3.5-turbo")
    count = lambda s: len(gpt.encode(s))
    scores = {}
    for path in sorted(glob.glob("cache/store/*.pkl")):
        blob = pickle.load(open(path, "rb"))
        rate, sel = blob["meta"]["rate"], blob["meta"]["selection"]
        for d, store in blob["stores"].items():
            if d not in scores:
                scores[d] = ScoredDoc.from_dict(json.load(open(f"cache/scores/{d}.json")))
            res = select(scores[d], rate, sel, count)
            spans = [c.span for c in store.chunks]
            assign_chunks(res, spans)
            by = [[] for _ in spans]
            for w in res.words:
                if 0 <= w.chunk < len(spans):
                    by[w.chunk].append((w.text, bool(w.keep), float(w.prob)))
            for c, ws in zip(store.chunks, by):
                c.words = ws
        pickle.dump(blob, open(path, "wb"))
        print("updated", path)


if __name__ == "__main__":
    main()
