"""
fallback.py — drop-aware fallback (the contribution) + matched-budget controls.

Offline, once per (document, rate, selection):  build_doc_store()
    chunks c_j (paragraph-based, ~275 reader tokens), kept text ~c_j, lost terms L_j,
    entities of c_j and which of them were removed, negation counts, (optional) embeddings.
Online, per question:  check() -> flagged chunks;  restore() -> context X' within budget B.

No LLM call anywhere in this file.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from compressor import CompressionResult, assign_chunks, paragraph_chunks
from data import norm_tokens

# ------------------------------------------------------------------ term sets
STOPWORDS = set("""a an the of in on at to for and or but is are was were be been being by with from as that
this these those it its his her their them they he she we you i me my our your what which who whom whose when
where why how did do does done has have had will would can could should may might must shall into over under
about after before than then so such there here also just only very more most other some any each both all
one if while during up down out off again further once same own too s t don""".split())
NEGATIONS = {"not", "no", "never", "none", "nor", "neither", "nobody", "nothing", "nowhere", "without",
             "cannot", "n't", "dont", "didnt", "doesnt", "isnt", "wasnt", "werent", "wont", "cant"}


def phi_terms(text: str) -> set:
    """T(s): lowercased, punctuation-stripped, stopword-free term set."""
    return {t for t in norm_tokens(text) if t not in STOPWORDS and len(t) > 1}


def neg_count(text: str) -> int:
    return sum(t in NEGATIONS for t in re.findall(r"[a-z']+", text.lower().replace("’", "'")))


def join_words(words: List[str]) -> str:
    """Readable kept text: words joined by spaces, no space before closing punctuation."""
    s = " ".join(words)
    s = re.sub(r" ([.,;:!?)\]}%'])", r"\1", re.sub(r"([(\[{$]) ", r"\1", s))
    return re.sub(r"(\d)([.,]) (\d)", r"\1\2\3", s)          # "4. 2" -> "4.2", "1, 000" -> "1,000"


# ------------------------------------------------------------------ answer type (signal B)
TYPE_PATTERNS = [
    ("NUM", r"\bhow (many|much|old|long|far|tall|big|large)\b|\bwhat (number|percentage|amount|population)\b"),
    ("DATE", r"\bwhen\b|\b(what|which|in what) (year|date|month|decade|century)\b"),
    ("PERSON", r"\bwho\b|\bwhom\b|\bwhose\b"),
    ("PLACE", r"\bwhere\b|\b(what|which) (country|city|state|town|place|county|region|continent)\b"),
]
MONTHS = r"(january|february|march|april|may|june|july|august|september|october|november|december)"
MONTH_SET = set(MONTHS.strip("()").split("|"))
NUM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
DATE_RE = re.compile(rf"\b(1[0-9]\d\d|20\d\d)s?\b|\b{MONTHS}\b", re.I)


def answer_type(question: str) -> Optional[str]:
    q = question.lower()
    for t, pat in TYPE_PATTERNS:
        if re.search(pat, q):
            return t
    return None


def extract_entities(text: str, nlp=None) -> Dict[str, List[str]]:
    """Ent_tau(c_j) on the ORIGINAL chunk. Numbers/dates by regex, people/places by spaCy if given."""
    ents = {"NUM": NUM_RE.findall(text), "DATE": [m.group(0) for m in DATE_RE.finditer(text)],
            "PERSON": [], "PLACE": []}
    if nlp is not None:
        for e in nlp(text).ents:
            if e.label_ == "PERSON":
                ents["PERSON"].append(e.text)
            elif e.label_ in ("GPE", "LOC", "FAC"):
                ents["PLACE"].append(e.text)
    return {k: sorted(set(v)) for k, v in ents.items()}


# ------------------------------------------------------------------ offline store
@dataclass
class Chunk:
    id: int
    original: str
    kept: str
    n_orig: int                  # reader tokens of original
    n_kept: int                  # reader tokens of kept text
    terms: set                   # T(c_j)
    lost_terms: set              # L_j = T(c_j) \ T(~c_j)
    removed_ents: Dict[str, List[str]]   # entities of c_j that did not survive in ~c_j
    neg_lost: bool               # #neg(c_j) > #neg(~c_j)
    span: tuple = (0, 0)         # (start, end) char offsets in the original document
    emb_orig: Optional[np.ndarray] = None
    emb_kept: Optional[np.ndarray] = None
    words: List[tuple] = field(default_factory=list)   # [(word, kept, p_keep)] in order

    @property
    def delta(self) -> int:      # cost of restoring this chunk
        return max(self.n_orig - self.n_kept, 0)


@dataclass
class DocStore:
    doc_id: str
    chunks: List[Chunk]
    idf: Dict[str, float]
    rate: float
    selection: str

    @property
    def n_compressed(self) -> int:
        return sum(c.n_kept for c in self.chunks)

    @property
    def n_original(self) -> int:
        return sum(c.n_orig for c in self.chunks)


def build_doc_store(doc_id: str, res: CompressionResult, count: Callable[[str], int],
                    nlp=None, embed: Optional[Callable[[List[str]], np.ndarray]] = None,
                    chunk_tokens: int = 275) -> DocStore:
    spans = paragraph_chunks(res.original, count, chunk_tokens)
    assign_chunks(res, spans)
    words_by = [[] for _ in spans]
    all_by = [[] for _ in spans]
    for w in res.words:
        if 0 <= w.chunk < len(spans):
            all_by[w.chunk].append((w.text, bool(w.keep), float(w.prob)))
            if w.keep:
                words_by[w.chunk].append(w.text)

    chunks = []
    for j, (s, e) in enumerate(spans):
        orig = res.original[s:e]
        kept = join_words(words_by[j])
        T, Tk = phi_terms(orig), phi_terms(kept)
        kept_tok = set(norm_tokens(kept))
        removed = {}
        for typ, vals in extract_entities(orig, nlp).items():
            gone = [v for v in vals if not set(norm_tokens(v)) <= kept_tok]
            if gone:
                removed[typ] = gone
        chunks.append(Chunk(j, orig, kept, count(orig), count(kept) if kept else 0, T, T - Tk,
                            removed, neg_count(orig) > neg_count(kept), (s, e), words=all_by[j]))

    if embed is not None and chunks:
        eo = embed([c.original for c in chunks])
        ek = embed([c.kept or " " for c in chunks])
        for c, a, b in zip(chunks, eo, ek):
            c.emb_orig, c.emb_kept = a, b

    n = len(chunks)
    df: Dict[str, int] = {}
    for c in chunks:
        for t in c.terms:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}
    return DocStore(doc_id, chunks, idf, res.rate, res.selection)


# ------------------------------------------------------------------ online check (signals A-D)
@dataclass
class Signals:
    lex: np.ndarray      # A
    typ: np.ndarray      # B (0/1)
    neg: np.ndarray      # C (0/1)
    sem: np.ndarray      # D (zeros if no embeddings)


def compute_signals(store: DocStore, question: str, q_emb: Optional[np.ndarray] = None) -> Signals:
    Q = phi_terms(question)
    tau = answer_type(question)
    n = len(store.chunks)
    lex, typ, neg, sem = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for j, c in enumerate(store.chunks):
        lex[j] = sum(store.idf.get(t, 0.0) for t in Q & c.lost_terms)
        touches = bool(Q & c.terms)
        if touches and tau and tau in c.removed_ents:
            typ[j] = 1
        if touches and c.neg_lost:
            neg[j] = 1
        if q_emb is not None and c.emb_orig is not None:
            sem[j] = float(q_emb @ c.emb_orig - q_emb @ c.emb_kept)    # embeddings are L2-normalised
    return Signals(lex, typ, neg, sem)


@dataclass
class CheckConfig:
    d_lex: float = 3.0
    d_sem: float = 0.05
    use: Sequence[str] = ("lex", "typ", "neg", "sem")    # for the A/B/C/D ablation


def flag(sig: Signals, cfg: CheckConfig) -> np.ndarray:
    f = np.zeros(len(sig.lex), dtype=bool)
    if "lex" in cfg.use:
        f |= sig.lex > cfg.d_lex
    if "typ" in cfg.use:
        f |= sig.typ > 0
    if "neg" in cfg.use:
        f |= sig.neg > 0
    if "sem" in cfg.use:
        f |= sig.sem > cfg.d_sem
    return f


def drop_score(sig: Signals, cfg: CheckConfig) -> np.ndarray:
    s = np.zeros(len(sig.lex))
    if "lex" in cfg.use:
        s += sig.lex / max(cfg.d_lex, 1e-9)
    if "typ" in cfg.use:
        s += sig.typ
    if "neg" in cfg.use:
        s += sig.neg
    if "sem" in cfg.use:
        s += sig.sem / max(cfg.d_sem, 1e-9)
    return s


# ------------------------------------------------------------------ restore + context
def restore_within_budget(store: DocStore, order: Sequence[int], budget: int) -> List[int]:
    R, spent = [], 0
    for j in order:
        d = store.chunks[j].delta
        if d == 0:
            continue
        if spent + d <= budget:
            R.append(int(j))
            spent += d
    return R


def _kept_text(c: "Chunk") -> str:
    return join_words([x for x, k, *_ in c.words if k]) if c.words else c.kept


def build_context(store: DocStore, restored: Sequence[int], sep: str = "\n") -> str:
    """Restored chunks = original text; others = kept words (same rendering as the word-level path)."""
    R = set(restored)
    parts = [c.original.strip() if c.id in R else _kept_text(c) for c in store.chunks]
    return sep.join(p for p in parts if p)


@dataclass
class Decision:
    method: str
    fired: bool
    restored: List[int]
    context: str
    n_tokens: int
    extra: Dict = field(default_factory=dict)


def _decision(method, store, R, extra=None):
    n = store.n_compressed + sum(store.chunks[j].delta for j in R)
    return Decision(method, bool(R), list(R), build_context(store, R), n, extra or {})


def drop_aware(store: DocStore, question: str, budget: int, cfg: CheckConfig,
               q_emb=None, **_) -> Decision:
    """MY METHOD: flag chunks that lost question-relevant content, restore the top ones."""
    sig = compute_signals(store, question, q_emb)
    f = flag(sig, cfg)
    if not f.any():
        return _decision("drop_aware", store, [], {"n_flagged": 0})
    score = drop_score(sig, cfg)
    order = [j for j in np.argsort(-score) if f[j]]
    R = restore_within_budget(store, order, budget)
    return _decision("drop_aware", store, R, {"n_flagged": int(f.sum())})


# ------------------------------------------------------------------ controls (same budget B)
def compressed_only(store: DocStore, *_, **__) -> Decision:
    return _decision("compressed_only", store, [])


def full_context(store: DocStore, *_, **__) -> Decision:
    return _decision("full", store, [c.id for c in store.chunks])


def _sim_order(store: DocStore, question: str, q_emb=None) -> List[int]:
    """Question-chunk ranking on ORIGINAL chunks: reciprocal-rank fusion of embedding similarity
    and idf-weighted term overlap ("hybrid"; pilot 3 picked it on dev, all strategies were close)."""
    Q = phi_terms(question)
    lex = np.array([sum(store.idf.get(t, 0) for t in Q & c.terms) for c in store.chunks])
    orders = [list(np.argsort(-lex))]
    if q_emb is not None and store.chunks and store.chunks[0].emb_orig is not None:
        orders.append(list(np.argsort(-np.array([float(q_emb @ c.emb_orig) for c in store.chunks]))))
    score: Dict[int, float] = {}
    for order in orders:
        for r, j in enumerate(order):
            score[int(j)] = score.get(int(j), 0.0) + 1.0 / (60 + r + 1)
    return [j for j, _ in sorted(score.items(), key=lambda x: -x[1])]


def always_restore(store: DocStore, question: str, budget: int, q_emb=None, **__) -> Decision:
    """Control 3: no check, always restore top chunks by similarity."""
    return _decision("always_restore", store, restore_within_budget(store, _sim_order(store, question, q_emb), budget))


def random_restore(store: DocStore, question: str, budget: int, fire_rate: float,
                   seed: int = 0, **__) -> Decision:
    """Control 4: fire with the same probability as my check; restore random chunks."""
    rng = random.Random(f"{seed}-{store.doc_id}-{question}")
    if rng.random() >= fire_rate:
        return _decision("random_restore", store, [])
    order = list(range(len(store.chunks)))
    rng.shuffle(order)
    return _decision("random_restore", store, restore_within_budget(store, order, budget))


def compressed_check_sim(store: DocStore, question: str, budget: int, cfg: CheckConfig,
                         q_emb=None, **__) -> Decision:
    """Control 5 (RQ4): the check sees ONLY the compressed text (no record of what was removed).
    Fires if important question terms are missing from the whole compressed context, then
    retrieves by similarity."""
    Q = phi_terms(question)
    kept_terms = set().union(*(phi_terms(c.kept) for c in store.chunks)) if store.chunks else set()
    missing = sum(store.idf.get(t, 1.0) for t in Q - kept_terms)
    if missing <= cfg.d_lex:
        return _decision("compressed_check_sim", store, [], {"missing": missing})
    return _decision("compressed_check_sim", store,
                     restore_within_budget(store, _sim_order(store, question, q_emb), budget), {"missing": missing})


METHODS = {
    "full": full_context,
    "compressed_only": compressed_only,
    "drop_aware": drop_aware,
    "always_restore": always_restore,
    "random_restore": random_restore,
    "compressed_check_sim": compressed_check_sim,
}


# ================================================================== v2: relevance-gated check
# Pilot finding (v1): with ~50 chunks per document, "flag if ANY chunk lost a question term /
# negation / typed entity" fires on ~99% of questions, and ranking by lost question terms picks
# the wrong chunks (in lost-answer cases the question terms usually SURVIVE; the answer next to
# them is what gets dropped). v2 therefore:
#   1. finds the k chunks most relevant to the question using their ORIGINAL text (stored);
#   2. inside those chunks, looks at the words around question-term occurrences ("anchors")
#      and measures how much of that neighbourhood was dropped (signal E), and whether a word
#      of the expected answer type was dropped there (signal B, localised);
#   3. fires if the loss score of a relevant chunk exceeds delta; restores those chunks.

def _tok(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def _is_type(word: str, tau: Optional[str]) -> bool:
    if tau == "NUM":
        return bool(re.search(r"\d", word))
    if tau == "DATE":
        return bool(re.fullmatch(r"(1[0-9]\d\d|20\d\d)s?", word)) or word.lower() in MONTH_SET
    if tau in ("PERSON", "PLACE"):
        return word[:1].isupper() and _tok(word) not in STOPWORDS
    return False


def relevance(store: DocStore, question: str, q_emb=None) -> np.ndarray:
    if q_emb is not None and store.chunks and store.chunks[0].emb_orig is not None:
        return np.array([float(q_emb @ c.emb_orig) for c in store.chunks])
    Q = phi_terms(question)
    return np.array([sum(store.idf.get(t, 0) for t in Q & c.terms) for c in store.chunks])


def anchor_loss(chunk: Chunk, Q: set, idf: Dict[str, float], tau: Optional[str], w: int = 15):
    """Returns (frac_dropped_near_anchors, typed_word_dropped_near_anchors, n_anchors)."""
    toks = [(_tok(x), k, x) for x, k, *_ in chunk.words]
    anchors = [i for i, (t, _, _) in enumerate(toks) if t in Q]
    if not anchors:
        return 0.0, 0, 0
    win = set()
    for a in anchors:
        win.update(range(max(0, a - w), min(len(toks), a + w + 1)))
    win -= set(anchors)
    max_idf = max(idf.values()) if idf else 1.0
    tot = drop = 0.0
    typed = 0
    for i in win:
        t, kept, raw = toks[i]
        if not t or t in STOPWORDS:
            continue
        wt = idf.get(t, max_idf)
        tot += wt
        if not kept:
            drop += wt
            if _is_type(raw, tau):
                typed = 1
    return (drop / tot if tot else 0.0), typed, len(anchors)


@dataclass
class CheckConfigV2:
    k: int = 3              # how many relevant chunks to inspect
    w: int = 15             # anchor window (words each side)
    delta: float = 0.6      # fire if loss score of a relevant chunk > delta
    type_bonus: float = 0.5 # added to the loss score when a typed word was dropped near an anchor


def v2_scores(store: DocStore, question: str, cfg: CheckConfigV2, q_emb=None):
    """Per-chunk loss scores for the k most relevant chunks (others = -inf), plus relevance."""
    Q = phi_terms(question)
    tau = answer_type(question)
    rel = relevance(store, question, q_emb)
    top = list(np.argsort(-rel)[: cfg.k])
    loss = np.full(len(store.chunks), -np.inf)
    for j in top:
        frac, typed, _ = anchor_loss(store.chunks[j], Q, store.idf, tau, cfg.w)
        loss[j] = frac + cfg.type_bonus * typed
    return loss, rel, top


def drop_aware_v2(store: DocStore, question: str, budget: int, cfg2: CheckConfigV2,
                  q_emb=None, **_) -> Decision:
    loss, rel, top = v2_scores(store, question, cfg2, q_emb)
    flagged = [j for j in top if loss[j] > cfg2.delta]
    if not flagged:
        return _decision("drop_aware_v2", store, [], {"max_loss": float(loss.max())})
    order = sorted(flagged, key=lambda j: -loss[j])
    return _decision("drop_aware_v2", store, restore_within_budget(store, order, budget),
                     {"max_loss": float(loss.max())})


METHODS["drop_aware_v2"] = drop_aware_v2


# ================================================================== v3: drop-aware WHEN, similarity WHERE
# Pilot 2 finding: the anchor-loss score carries some signal about WHETHER the answer was lost
# (best AUROC ~0.63), but ranking chunks by it finds the lost chunk less often than plain
# question-chunk similarity. v3 keeps the drop-aware score only as the gate and restores by
# similarity on the original chunks.

def drop_gated(store: DocStore, question: str, budget: int, cfg2: CheckConfigV2,
               q_emb=None, **_) -> Decision:
    loss, _, _ = v2_scores(store, question, cfg2, q_emb)
    if not (loss.max() > cfg2.delta):
        return _decision("drop_gated", store, [], {"max_loss": float(loss.max())})
    return _decision("drop_gated", store,
                     restore_within_budget(store, _sim_order(store, question, q_emb), budget),
                     {"max_loss": float(loss.max())})


METHODS["drop_gated"] = drop_gated


# ------------------------------------------------------------------ RQ4 control with an explicit threshold
def cmp_missing(store: DocStore, question: str) -> float:
    """Gate score that sees ONLY the compressed text: idf mass of question terms missing from it."""
    Q = phi_terms(question)
    kept = set().union(*(phi_terms(c.kept) for c in store.chunks)) if store.chunks else set()
    return sum(store.idf.get(t, 1.0) for t in Q - kept)


def compressed_check_sim_thr(store: DocStore, question: str, budget: int, thr: float,
                             q_emb=None, **_) -> Decision:
    """Control 5 with its threshold set so it fires at the same rate as drop_gated."""
    m = cmp_missing(store, question)
    if not m > thr:
        return _decision("compressed_check_sim", store, [], {"missing": m})
    return _decision("compressed_check_sim", store,
                     restore_within_budget(store, _sim_order(store, question, q_emb), budget), {"missing": m})


# ================================================================== fine-grained restore (word level)
# Restore only the DROPPED words of the sentences (or windows) around question-term anchors,
# instead of whole chunks. Uses the drop record at word level; costs ~20-60 tokens per spot
# instead of ~220 per chunk, so the same budget reaches many more places.

SENT_END = {".", "!", "?"}


def _sentences(words) -> List[tuple]:
    """(start, end) word-index spans of sentences inside a chunk."""
    spans, st = [], 0
    for i, (x, *_) in enumerate(words):
        if x in SENT_END:
            spans.append((st, i + 1))
            st = i + 1
    if st < len(words):
        spans.append((st, len(words)))
    return spans


def _units(chunk: Chunk, Q: set, idf: Dict[str, float], unit: str, w: int, next_sent: bool):
    """Candidate restore units in this chunk: (importance, set of word indices)."""
    toks = [_tok(x) for x, *_ in chunk.words]
    anchors = [i for i, t in enumerate(toks) if t in Q]
    if not anchors:
        return []
    out = []
    if unit == "window":
        for a in anchors:
            out.append((idf.get(toks[a], 1.0), set(range(max(0, a - w), min(len(toks), a + w + 1)))))
    else:
        sents = _sentences(chunk.words)
        for k, (s, e) in enumerate(sents):
            hit = [i for i in anchors if s <= i < e]
            if not hit:
                continue
            idx = set(range(s, e))
            if next_sent and k + 1 < len(sents):
                idx |= set(range(*sents[k + 1]))
            out.append((sum(idf.get(toks[i], 1.0) for i in set(hit)), idx))
    out.sort(key=lambda x: -x[0])
    return out


def fine_restore_plan(store: DocStore, question: str, budget: int, q_emb=None,
                      unit: str = "sentence", w: int = 20, next_sent: bool = False, fill: bool = True):
    """Returns ({chunk_id: set(word idx to restore)}, extra_tokens).
    Pass 1: anchor sentences/windows in every chunk (hybrid order).
    Pass 2 (fill): leftover budget restores whole chunks, hybrid order."""
    Q = phi_terms(question)
    plan: Dict[int, set] = {}
    spent = 0.0
    order = _sim_order(store, question, q_emb)
    for j in order:
        c = store.chunks[j]
        dropped = [i for i, (_, k, *_) in enumerate(c.words) if not k]
        if not dropped:
            continue
        tpw = c.delta / len(dropped)                # reader tokens per dropped word in this chunk
        have = plan.get(j, set())
        for _, idx in _units(c, Q, store.idf, unit, w, next_sent):
            new = {i for i in idx if not c.words[i][1]} - have
            cost = len(new) * tpw
            if not new or spent + cost > budget:
                continue
            have |= new
            spent += cost
        if have:
            plan[j] = have
        if spent >= budget:
            break
    if fill:
        for j in order:
            c = store.chunks[j]
            dropped = {i for i, (_, k, *_) in enumerate(c.words) if not k}
            if not dropped:
                continue
            new = dropped - plan.get(j, set())
            cost = len(new) * c.delta / len(dropped)
            if new and spent + cost <= budget:
                plan[j] = plan.get(j, set()) | new
                spent += cost
    return plan, int(round(spent))


def build_context_fine(store: DocStore, plan: Dict[int, set], sep: str = "\n") -> str:
    parts = []
    for c in store.chunks:
        R = plan.get(c.id, set())
        ws = [x for i, (x, k, *_) in enumerate(c.words) if k or i in R]
        if ws:
            parts.append(join_words(ws))
    return sep.join(parts)


def fine_restore(store: DocStore, question: str, budget: int, q_emb=None,
                 unit: str = "sentence", w: int = 20, next_sent: bool = True, fill: bool = True,
                 **_) -> Decision:
    """Always restore, word level (control for the gated version)."""
    plan, extra = fine_restore_plan(store, question, budget, q_emb, unit, w, next_sent, fill)
    return Decision("fine_restore", bool(plan), sorted(plan), build_context_fine(store, plan),
                    store.n_compressed + extra, {"unit": unit})


def drop_gated_fine(store: DocStore, question: str, budget: int, cfg2: "CheckConfigV2",
                    q_emb=None, unit: str = "sentence", w: int = 20, next_sent: bool = True,
                    fill: bool = True, **_) -> Decision:
    """MY METHOD v4: drop-aware gate (when) + word-level restore around anchors (where)."""
    loss, _, _ = v2_scores(store, question, cfg2, q_emb)
    if not (loss.max() > cfg2.delta):
        return Decision("drop_gated_fine", False, [], build_context_fine(store, {}), store.n_compressed,
                        {"max_loss": float(loss.max())})
    plan, extra = fine_restore_plan(store, question, budget, q_emb, unit, w, next_sent, fill)
    return Decision("drop_gated_fine", bool(plan), sorted(plan), build_context_fine(store, plan),
                    store.n_compressed + extra, {"max_loss": float(loss.max())})


METHODS["fine_restore"] = fine_restore
METHODS["drop_gated_fine"] = drop_gated_fine


# ------------------------------------------------------------------ controls with word-level restore
FINE = dict(unit="window", w=25, next_sent=False, fill=True)     # chosen on dev (pilot 4)


def _no_restore(store, method):
    return Decision(method, False, [], build_context_fine(store, {}), store.n_compressed)


def random_fine(store: DocStore, question: str, budget: int, fire_rate: float = 0.0,
                q_emb=None, seed: int = 0, **_) -> Decision:
    """Control 4: random gate at the same fire rate, same word-level restore."""
    rng = random.Random(f"{seed}-{store.doc_id}-{question}")
    if rng.random() >= fire_rate:
        return _no_restore(store, "random_fine")
    d = fine_restore(store, question, budget, q_emb, **FINE)
    d.method = "random_fine"
    return d


def cmp_gated_fine(store: DocStore, question: str, budget: int, thr: float, q_emb=None, **_) -> Decision:
    """Control 5 (RQ4): gate sees only the compressed text; same word-level restore."""
    if not cmp_missing(store, question) > thr:
        return _no_restore(store, "cmp_gated_fine")
    d = fine_restore(store, question, budget, q_emb, **FINE)
    d.method = "cmp_gated_fine"
    return d