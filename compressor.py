"""
compressor.py — my reimplementation of LLMLingua-2 inference (Pan et al., 2024).

Uses Microsoft's released token classifier as the scorer, but everything around it
(windowing, subword->word merging, threshold selection, output) is written here,
so that I can (a) validate it against the official library and (b) keep the full
record of what was kept and what was dropped, which the drop-aware fallback needs.

Behaviour of the official code (llmlingua/prompt_compressor.py, compress_prompt_llmlingua2)
that this file reproduces in selection="window" mode:
  1. Tokenize the whole text with the mBERT tokenizer; cut into windows of <= 510 tokens,
     moving each cut back to the last "." so windows end on a sentence.        (__chunk_context)
  2. Each window string is re-tokenized, wrapped in [CLS]/[SEP], padded to 512.  (TokenClfDataset)
  3. p_keep(token) = softmax(logits)[:, 1].
  4. Subwords ("##xx") are merged into words; word prob = MEAN of its subword probs.
     Special tokens ([CLS], [SEP], [PAD], [UNK], [MASK]) are skipped.          (__merge_token_to_word)
  5. Each word's prob is repeated once per GPT-3.5 (tiktoken) token in the word, and the
     threshold is np.percentile(those, int(100*(1-rate) + 1)).
     A word is kept iff prob > threshold.  THE THRESHOLD IS PER 512-TOKEN WINDOW.  (__compress)
  6. Kept words of a window are joined with spaces; windows are concatenated with "".

selection="global" (my change, for the fallback): same scores, but ONE threshold over the
whole document, so the keep rate is spent where the classifier is most confident.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer

DEFAULT_MODEL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
MAX_SEQ_LEN = 512


def default_token_counter() -> Callable[[str], int]:
    """GPT-3.5 tokenizer, as in the official code (only used to weight the percentile)."""
    import tiktoken

    enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
    return lambda s: len(enc.encode(s))


@dataclass
class Word:
    text: str                 # merged wordpieces, e.g. "compression"
    prob: float               # mean p_keep over its subwords
    keep: bool                # final decision
    window: int               # index of the 512-token window it was scored in
    span: Optional[Tuple[int, int]] = None   # (start, end) char offsets in the original text
    chunk: int = -1           # fallback chunk id (filled by assign_chunks)
    forced: bool = False      # kept because it is a force token


@dataclass
class CompressionResult:
    original: str
    words: List[Word]
    rate: float
    selection: str
    compressed_text: str      # official-style output (tokenizer.convert_tokens_to_string of kept words)
    thresholds: List[float] = field(default_factory=list)

    # ---- convenience views -------------------------------------------------
    @property
    def labels(self) -> List[int]:
        return [int(w.keep) for w in self.words]

    @property
    def kept_words(self) -> List[str]:
        return [w.text for w in self.words if w.keep]

    @property
    def dropped_words(self) -> List[str]:
        return [w.text for w in self.words if not w.keep]

    def actual_keep_rate(self, count: Callable[[str], int]) -> float:
        n_all = sum(count(w.text) for w in self.words)
        n_keep = sum(count(w.text) for w in self.words if w.keep)
        return n_keep / max(n_all, 1)


@dataclass
class ScoredDoc:
    """Classifier output for one document. Cache this: it is the only GPU step."""
    original: str
    words: List[Word]          # keep=False placeholders; probs, windows and spans filled
    n_windows: int

    def to_dict(self):
        return {"original": self.original, "n_windows": self.n_windows,
                "words": [[w.text, w.prob, w.window, list(w.span) if w.span else None] for w in self.words]}

    @staticmethod
    def from_dict(d):
        return ScoredDoc(d["original"], [Word(t, p, False, k, tuple(sp) if sp else None)
                                         for t, p, k, sp in d["words"]], d["n_windows"])


class LLMLingua2Compressor:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        batch_size: int = 50,
        token_counter: Optional[Callable[[str], int]] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # We tokenize whole documents (then cut them into <=512 windows ourselves), so silence
        # the harmless "sequence length is longer than 512" warning. Nothing >512 reaches the model.
        self.tokenizer.model_max_length = int(1e9)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name).to(self.device).eval()
        self.batch_size = batch_size
        self.count = token_counter or default_token_counter()
        tm = self.tokenizer.special_tokens_map
        self.special = {v for k, v in tm.items() if k != "additional_special_tokens" and isinstance(v, str)}
        self.cls, self.sep, self.pad = self.tokenizer.cls_token, self.tokenizer.sep_token, self.tokenizer.pad_token

    # ---- step 1: windows -----------------------------------------------------
    def make_windows(self, text: str, end_tokens: Sequence[str] = (".", "\n")) -> List[str]:
        max_len = MAX_SEQ_LEN - 2
        toks = self.tokenizer.tokenize(text)
        n, st, out = len(toks), 0, []
        end_tokens = set(end_tokens)
        while st < n:
            if st + max_len > n - 1:
                out.append(self.tokenizer.convert_tokens_to_string(toks[st:n]))
                break
            ed = st + max_len
            for j in range(ed - st):
                if toks[ed - j] in end_tokens:
                    ed = ed - j
                    break
            out.append(self.tokenizer.convert_tokens_to_string(toks[st: ed + 1]))
            st = ed + 1
        return out

    # ---- steps 2-4: score words in each window -------------------------------
    @torch.no_grad()
    def score_windows(self, windows: List[str]) -> List[Tuple[List[str], List[float]]]:
        """Returns, for each window, (words, word_probs)."""
        results = []
        for b in range(0, len(windows), self.batch_size):
            batch_tokens = []
            for w in windows[b: b + self.batch_size]:
                t = [self.cls] + self.tokenizer.tokenize(w) + [self.sep]
                t = t[:MAX_SEQ_LEN] + [self.pad] * max(0, MAX_SEQ_LEN - len(t))
                batch_tokens.append(t)
            ids = torch.tensor([self.tokenizer.convert_tokens_to_ids(t) for t in batch_tokens], device=self.device)
            mask = torch.tensor([[tok != self.pad for tok in t] for t in batch_tokens], device=self.device)
            probs = F.softmax(self.model(input_ids=ids, attention_mask=mask.long()).logits, dim=-1)[..., 1]
            probs_np = probs.cpu().numpy()            # keep float32, like the official code
            for j, toks in enumerate(batch_tokens):
                active = [(tok, probs_np[j, k]) for k, (tok, m) in enumerate(zip(toks, mask[j].tolist())) if m]
                results.append(self._merge(active))
        return results

    def _merge(self, tok_probs: List[Tuple[str, float]]) -> Tuple[List[str], List[float]]:
        words, groups = [], []
        for tok, p in tok_probs:
            if tok in self.special:
                continue
            if not tok.startswith("##") or not words:
                words.append(tok)
                groups.append([p])
            else:
                words[-1] += tok[2:]
                groups[-1].append(p)
        # mean merge (official default); float32 arithmetic to match ties exactly
        return words, [float(sum(g) / len(g)) for g in groups]

    # ---- step 5: select -------------------------------------------------------
    def _threshold(self, words: List[str], probs: List[float], rate: float) -> float:
        weighted = [p for w, p in zip(words, probs) for _ in range(self.count(w))]
        if not weighted:
            return 1.0
        return float(np.percentile(weighted, int(100 * (1 - rate) + 1)))

    @staticmethod
    def _keep(p: float, thr: float) -> bool:
        return p > thr or (thr == 1.0 and p == thr)

    def score(self, text: str) -> "ScoredDoc":
        """Run the classifier once. Everything after this (any rate, window/global) is model-free."""
        windows = self.make_windows(text)
        scored = self.score_windows(windows)
        words = [Word(text=w, prob=p, keep=False, window=k) for k, (ws, ps) in enumerate(scored) for w, p in zip(ws, ps)]
        self._align(text, words)
        return ScoredDoc(text, words, len(windows))

    def select(
        self,
        doc: "ScoredDoc",
        rate: float = 0.33,
        selection: str = "window",            # "window" = official, "global" = mine
        force_tokens: Sequence[str] = (),     # single-wordpiece tokens only, e.g. ("?", ".")
    ) -> CompressionResult:
        assert selection in ("window", "global")
        for t in force_tokens:
            assert len(self.tokenizer.tokenize(t)) == 1, f"force token {t!r} is not a single wordpiece"
        force = set(force_tokens)
        sel = [1.0 if w.text in force else w.prob for w in doc.words]   # force tokens -> prob 1.0

        by_win = [[] for _ in range(doc.n_windows)]
        for i, w in enumerate(doc.words):
            by_win[w.window].append(i)
        if selection == "global":
            thr = self._threshold([w.text for w in doc.words], sel, rate)
            thresholds = [thr] * doc.n_windows
        else:
            thresholds = [self._threshold([doc.words[i].text for i in idx], [sel[i] for i in idx], rate)
                          for idx in by_win]

        words = [Word(w.text, w.prob, self._keep(sel[i], thresholds[w.window]), w.window, w.span,
                      w.chunk, w.text in force) for i, w in enumerate(doc.words)]
        pieces = [self.tokenizer.convert_tokens_to_string([words[i].text for i in idx if words[i].keep])
                  for idx in by_win]
        return CompressionResult(doc.original, words, rate, selection, "".join(pieces), thresholds)

    def compress(self, text: str, rate: float = 0.33, selection: str = "window",
                 force_tokens: Sequence[str] = ()) -> CompressionResult:
        return self.select(self.score(text), rate, selection, force_tokens)

    # ---- char alignment (needed for chunk tracking) ----------------------------
    @staticmethod
    def _align(text: str, words: List[Word]) -> None:
        cur = 0
        for w in words:
            i = text.find(w.text, cur)
            if i == -1 or i - cur > 200:       # not found nearby (unicode normalisation etc.)
                w.span = None
                continue
            w.span = (i, i + len(w.text))
            cur = i + len(w.text)


# ---- chunk utilities for the fallback ------------------------------------------
def paragraph_chunks(text: str, count: Callable[[str], int], target: int = 275) -> List[Tuple[int, int]]:
    """Split text into chunks of ~target tokens on paragraph (then sentence) boundaries.
    Returns char spans (start, end) that cover the text."""
    units = [m.span() for m in re.finditer(r"[^\n]+(?:\n+|$)", text)]   # paragraphs
    fine = []
    for s, e in units:                        # split very long paragraphs into sentences
        if count(text[s:e]) > 2 * target:
            for m in re.finditer(r".+?(?:[.!?](?:\s+|$)|$)", text[s:e], flags=re.S):
                if m.end() > m.start():
                    fine.append((s + m.start(), s + m.end()))
        else:
            fine.append((s, e))
    chunks, start, size = [], None, 0
    for s, e in fine:
        if start is None:
            start = s
        size += count(text[s:e])
        if size >= target:
            chunks.append((start, e))
            start, size = None, 0
    if start is not None:
        chunks.append((start, len(text)))
    return chunks


def assign_chunks(res: CompressionResult, chunks: List[Tuple[int, int]]) -> None:
    """Give every word the id of the chunk its start offset falls in."""
    j, last = 0, 0
    for w in res.words:
        if w.span is None:
            w.chunk = last                      # unaligned word: inherit previous chunk
            continue
        while j < len(chunks) - 1 and w.span[0] >= chunks[j][1]:
            j += 1
        w.chunk = last = j


def chunk_views(res: CompressionResult, chunks: List[Tuple[int, int]]):
    """For each chunk: original text, kept text, removed words (the record the fallback uses)."""
    out = []
    for j, (s, e) in enumerate(chunks):
        ws = [w for w in res.words if w.chunk == j]
        out.append({
            "id": j,
            "original": res.original[s:e],
            "kept": " ".join(w.text for w in ws if w.keep),
            "removed": [w.text for w in ws if not w.keep],
            "n_words": len(ws),
            "n_kept": sum(w.keep for w in ws),
        })
    return out