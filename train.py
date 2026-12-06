"""
train.py — KAGGLE GPU. Reduced retraining of the LLMLingua-2 classifier (mBERT) on my labels,
for three variants that differ in ONE thing each:

  lemma_filtered     paper recipe: lemma text, VR + AG filters          (reproduction)
  surface_filtered   MY ABLATION: same labels, but the original surface words as input
  lemma_unfiltered   filter ablation: lemma text, no filters

Same meetings in train/val for every variant (split BY MEETING, 90/10), same hyper-parameters.
Validation is always on SURFACE text (what the model sees at inference), at word level:
  accuracy, keep-F1 at 0.5, AUROC  — also for Microsoft's released checkpoint (note: it was trained
  on all of MeetingBank, so it has seen these meetings; reported only as a reference point).

    python train.py --annot annot.pkl --variants lemma_filtered surface_filtered lemma_unfiltered
  -> models/<variant>/   (Hugging Face format, loadable by compressor.py)
  -> train_report.json

Deviations from the official trainer (stated in the paper): 2 epochs instead of 10, a subset of
meetings, split by meeting instead of random chunks, loss ignores padding positions.
"""

import argparse
import json
import os
import pickle
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

BASE = "google-bert/bert-base-multilingual-cased"
RELEASED = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
MAX_LEN = 512


class WordDS(Dataset):
    """Each word tokenized separately; its label copied to all its subwords (official approach)."""

    def __init__(self, rows, form, tok):
        self.items = []
        for r in rows:
            ids, labs, wid = [tok.cls_token_id], [-100], [-1]
            for w, (word, lab) in enumerate(zip(r[form], r["labels"])):
                p = tok.encode(word, add_special_tokens=False)
                if len(ids) + len(p) >= MAX_LEN - 1:
                    break
                ids += p
                labs += [int(lab)] * len(p)
                wid += [w] * len(p)
            ids.append(tok.sep_token_id); labs.append(-100); wid.append(-1)
            self.items.append((ids, labs, wid))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id)
    lab = torch.full((len(batch), L), -100)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, l, _) in enumerate(batch):
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); mask[k, :len(i)] = 1
    return ids, mask, lab, [x[2] for x in batch]


@torch.no_grad()
def evaluate(model, ds, pad_id, device, bs=32):
    """Word-level: mean subword p(keep) per word vs the word label."""
    model.eval()
    P, Y = [], []
    for b in range(0, len(ds), bs):
        batch = [ds[j] for j in range(b, min(b + bs, len(ds)))]
        ids, mask, lab, wids = collate(batch, pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        prob = torch.softmax(logits.float(), -1)[..., 1].cpu().numpy()
        for k, (_, labs, wid) in enumerate(batch):
            acc = {}
            for p_, l_, w_ in zip(prob[k], labs, wid):
                if w_ >= 0:
                    acc.setdefault(w_, [[], l_])[0].append(p_)
            for w_, (ps, l_) in acc.items():
                P.append(float(np.mean(ps))); Y.append(l_)
    P, Y = np.array(P), np.array(Y).astype(bool)
    pred = P > 0.5
    tp, fp, fn = (pred & Y).sum(), (pred & ~Y).sum(), (~pred & Y).sum()
    from sklearn.metrics import roc_auc_score
    return {"word_acc": float((pred == Y).mean()), "keep_F1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "AUROC": float(roc_auc_score(Y, P)), "pred_keep_share": float(pred.mean()),
            "true_keep_share": float(Y.mean()), "n_words": int(len(Y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annot", default="annot.pkl")
    ap.add_argument("--variants", nargs="+", default=["lemma_filtered", "surface_filtered", "lemma_unfiltered"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_train_chunks", type=int, default=0, help="0 = all available")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--released", default=RELEASED)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = pickle.load(open(args.annot, "rb"))
    meetings = sorted({r["meeting"] for r in rows})
    random.Random(args.seed).shuffle(meetings)
    val_m = set(meetings[: max(1, len(meetings) // 10)])
    val_rows = [r for r in rows if r["meeting"] in val_m and r["kept"]]     # clean val labels
    tok = AutoTokenizer.from_pretrained(args.base)
    val_ds = WordDS(val_rows, "surface", tok)
    print(f"{len(rows)} chunks, {len(meetings)} meetings | val: {len(val_m)} meetings, {len(val_rows)} chunks")

    report = {"config": vars(args), "val_chunks": len(val_rows)}
    ref = AutoModelForTokenClassification.from_pretrained(args.released).to(device)
    report["released_checkpoint (reference, saw val meetings)"] = evaluate(ref, val_ds, tok.pad_token_id, device)
    print("released:", report["released_checkpoint (reference, saw val meetings)"])
    del ref

    for v in args.variants:
        form = "surface" if v.startswith("surface") else "lemmas"
        train_rows = [r for r in rows if r["meeting"] not in val_m and (r["kept"] or v.endswith("unfiltered"))]
        if args.max_train_chunks:
            train_rows = train_rows[: args.max_train_chunks]
        ds = WordDS(train_rows, form, tok)
        dl = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id))
        torch.manual_seed(args.seed)
        model = AutoModelForTokenClassification.from_pretrained(args.base, num_labels=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            tot = 0.0
            for step, (ids, mask, lab, _) in enumerate(dl):
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=lab.to(device)).loss
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(opt); scaler.update()
                tot += loss.item()
                if step % 200 == 0:
                    print(f"[{v}] epoch {ep + 1} step {step}/{len(dl)} loss {loss.item():.4f} "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
            res = evaluate(model, val_ds, tok.pad_token_id, device)
            print(f"[{v}] epoch {ep + 1}: train loss {tot / len(dl):.4f} | val {res}", flush=True)
        os.makedirs(f"{args.out}/{v}", exist_ok=True)
        model.save_pretrained(f"{args.out}/{v}"); tok.save_pretrained(f"{args.out}/{v}")
        report[v] = {**res, "train_chunks": len(train_rows), "minutes": (time.time() - t0) / 60}
        json.dump(report, open("train_report.json", "w"), indent=1)
        del model
        torch.cuda.empty_cache()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
