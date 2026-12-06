"""
gate_study.py — LAPTOP, no GPU. Can a better "guesser" decide WHEN to restore?

New signals from the reader's FIRST answer (on the compressed context), which we already have:
  ungrounded   share of the answer's content words NOT found in the compressed context
  hedging      the answer says "not mentioned / unknown / does not / cannot ..."
  type_miss    question expects a number/date/name but the answer has none
  ans_len      answer length in words
plus the earlier ones: drop score (mine), compressed-only check, reader confidence, self-check abstain.

Learned guesser = logistic regression (and gradient boosting) on all signals, evaluated with
5-fold cross-validation GROUPED BY DOCUMENT on dev+test (out-of-fold scores only), and also the
strict variant: train on dev, test on test.

Cost accounting: signals that need the first answer cost TWO calls when the gate fires
(compressed answer + restored answer). Text-only signals (drop, cmp) cost one.
Restore = always_fine at --budget (default 600).

    python gate_study.py
"""

import argparse
import json
import re

import numpy as np
import pandas as pd

import eval as ev
from fallback import answer_type, phi_terms

HEDGE = re.compile(r"not (mentioned|provided|stated|specified|given|available|clear)|no (information|mention)|"
                   r"unknown|cannot|can't|does not|doesn't|is not|isn't|unable|none of|not enough", re.I)


def build(runs, prompts_path, budget):
    comp = runs[(runs.method == "compressed_only") & (runs.rate == ev.RATE)].drop_duplicates("qid").set_index("qid")
    rest = runs[(runs.method == "always_fine") & (runs.rate == ev.RATE) & (runs.budget == budget)].drop_duplicates("qid").set_index("qid")
    full = runs[runs.method == "full"].drop_duplicates("qid").set_index("qid")
    sc = runs[runs.method == "selfcheck"].drop_duplicates("qid").set_index("qid")
    q = comp.index.intersection(rest.index).intersection(full.index)
    need = set(comp.loc[q, "pid"])
    ctx = {}
    for l in open(prompts_path):
        p = json.loads(l)
        if p["pid"] in need:
            ctx[p["pid"]] = p["prompt"]
    qtext = {}
    for ds in comp.dataset.unique():
        for l in open(f"data/{ds}.jsonl"):
            r = json.loads(l)
            qtext[r["id"]] = r["question"]

    rows = []
    for qid in q:
        c, r_, f = comp.loc[qid], rest.loc[qid], full.loc[qid]
        pred = str(c.pred)
        ctx_tok = set(ev.normalize_answer(ctx.get(c.pid, "")).split())
        ans_tok = [t for t in ev.normalize_answer(pred).split() if t not in {"of", "in", "and", "to", "is", "was"}]
        ungrounded = 1 - (sum(t in ctx_tok for t in ans_tok) / len(ans_tok)) if ans_tok else 1.0
        tau = answer_type(qtext.get(qid, ""))
        if tau in ("NUM", "DATE"):
            type_miss = float(not re.search(r"\d", pred))
        elif tau in ("PERSON", "PLACE"):
            type_miss = float(not re.search(r"\b[A-Z][a-z]", pred))
        else:
            type_miss = 0.0
        rows.append({
            "qid": qid, "doc_id": c.doc_id, "dataset": c.dataset, "split": c.split,
            "f1_comp": c.f1, "f1_rest": r_.f1, "f1_full": f.f1,
            "tok_comp": c.n_tokens, "tok_rest": r_.n_tokens,
            "drop": float(c.get("gate_score", np.nan)), "cmp": float(c.get("cmp_score", np.nan)),
            "unconf_mean": -float(c.lp_mean) if c.lp_mean is not None else np.nan,
            "unconf_min": -float(c.lp_min) if c.lp_min is not None else np.nan,
            "abstain": float("NOT ENOUGH INFO" in str(sc.loc[qid, "pred"]).upper()) if qid in sc.index else np.nan,
            "ungrounded": ungrounded, "hedging": float(bool(HEDGE.search(pred))),
            "type_miss": type_miss, "ans_len": len(pred.split()),
        })
    d = pd.DataFrame(rows)
    d["helps"] = d.f1_rest > d.f1_comp
    for ds in d.dataset.unique():
        d[f"ds_{ds}"] = (d.dataset == ds).astype(float)
    return d


ANSWER_FEATS = ["unconf_mean", "unconf_min", "abstain", "ungrounded", "hedging", "type_miss", "ans_len"]
TEXT_FEATS = ["drop", "cmp"]


def replay(d, score, fire_rate, two_calls):
    # fire on the top fire_rate share of scores; ties broken at random (binary signals have many ties)
    score = np.asarray(score, float)
    k = int(round(fire_rate * len(score)))
    order = np.lexsort((np.random.default_rng(0).random(len(score)), -score))
    fire = np.zeros(len(score), bool)
    fire[order[:k]] = True
    f1 = np.where(fire, d.f1_rest, d.f1_comp)
    tok = d.tok_comp + np.where(fire, d.tok_rest, 0) if two_calls else np.where(fire, d.tok_rest, d.tok_comp)
    m, lo, hi = ev.cluster_boot(d.assign(v=f1), "v")
    return {"fire": fire.mean(), "F1": 100 * m, "CI_lo": 100 * lo, "CI_hi": 100 * hi, "tokens": np.mean(tok)}


def oof_scores(d, feats, model="logreg", seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    X = d[feats].fillna(d[feats].median()).values
    y = d.helps.values
    out = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=d.doc_id):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        if model == "logreg":
            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
        else:
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=seed)
        clf.fit((X[tr] - mu) / sd, y[tr])
        out[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--prompts_dir", default="prompts")
    ap.add_argument("--preds_dir", default=".")
    args = ap.parse_args()
    pd.set_option("display.width", 200)

    runs = ev.load(argparse.Namespace(prompts_dir=args.prompts_dir, preds_dir=args.preds_dir))
    d = build(runs, f"{args.prompts_dir}/prompts.jsonl", args.budget)
    print(f"\n{len(d)} questions (dev+test) | restoring helps on {d.helps.mean():.0%} | budget {args.budget}")

    # 1. single signals, AUROC on all questions
    print("\n=== 1. SINGLE SIGNALS: AUROC for 'restoring helps' (0.5 = coin flip) ===")
    rows = []
    for f in TEXT_FEATS + ANSWER_FEATS:
        ok = d[f].notna()
        rows.append({"signal": f, "needs_first_answer": f in ANSWER_FEATS, "AUROC_all": ev.auroc(d.loc[ok, f], d.loc[ok, "helps"]),
                     **{f"AUROC_{ds}": ev.auroc(d.loc[ok & (d.dataset == ds), f], d.loc[ok & (d.dataset == ds), "helps"])
                        for ds in sorted(d.dataset.unique())}})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 2. learned guessers, out-of-fold (grouped by document)
    ds_feats = [c for c in d.columns if c.startswith("ds_")]
    sets = {"learned: text-only (drop+cmp)": (TEXT_FEATS + ds_feats, False),
            "learned: answer signals": (ANSWER_FEATS + ds_feats, True),
            "learned: all signals": (TEXT_FEATS + ANSWER_FEATS + ds_feats, True)}
    print("\n=== 2. LEARNED GUESSERS (5-fold CV grouped by document; out-of-fold AUROC) ===")
    scores = {}
    for name, (feats, two) in sets.items():
        for model in ("logreg", "gboost"):
            s = oof_scores(d, feats, model)
            scores[f"{name} [{model}]"] = (s, two)
            print(f"  {name:32s} {model:7s} AUROC {ev.auroc(s, d.helps):.3f}")

    # 3. strict: train on dev, test on test
    print("\n=== 3. STRICT: train on DEV, test on TEST (logreg, all signals) ===")
    from sklearn.linear_model import LogisticRegression
    feats = TEXT_FEATS + ANSWER_FEATS + ds_feats
    dev, test = d[d.split == "dev"], d[d.split == "test"]
    med = dev[feats].median()
    mu, sd = dev[feats].fillna(med).mean(), dev[feats].fillna(med).std().replace(0, 1)
    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(((dev[feats].fillna(med) - mu) / sd), dev.helps)
    st = clf.predict_proba(((test[feats].fillna(med) - mu) / sd))[:, 1]
    print(f"  AUROC on test: {ev.auroc(st, test.helps):.3f}")
    print("  weights:", dict(zip(feats, np.round(clf.coef_[0], 2))))

    # 4. replay F1 / tokens at matched fire rates (all questions, out-of-fold scores)
    print(f"\n=== 4. REPLAY (restore = always_fine B{args.budget}; 2-call gates pay for both prompts) ===")
    rep = []
    for fr in (0.2, 0.3, 0.5):
        for name, (s, two) in scores.items():
            if "[logreg]" in name or "all signals" in name:
                rep.append({"fire_target": fr, "gate": name, **replay(d, s, fr, two)})
        for f, two in (("drop", False), ("ungrounded", True), ("unconf_min", True)):
            rep.append({"fire_target": fr, "gate": f"single: {f}", **replay(d, d[f].fillna(d[f].median()).values, fr, two)})
        rep.append({"fire_target": fr, "gate": "random (expected)", "fire": fr,
                    "F1": 100 * (fr * d.f1_rest + (1 - fr) * d.f1_comp).mean(),
                    "tokens": (fr * d.tok_rest + (1 - fr) * d.tok_comp).mean()})
        gain = (d.f1_rest - d.f1_comp).values
        top = np.argsort(-gain)[: int(round(fr * len(d)))]
        f1o = d.f1_comp.values.copy(); f1o[top] = d.f1_rest.values[top]
        rep.append({"fire_target": fr, "gate": "oracle", "fire": fr, "F1": 100 * f1o.mean()})
    rep.append({"fire_target": 0, "gate": "never restore", "fire": 0, "F1": 100 * d.f1_comp.mean(), "tokens": d.tok_comp.mean()})
    rep.append({"fire_target": 1, "gate": "always restore", "fire": 1, "F1": 100 * d.f1_rest.mean(), "tokens": d.tok_rest.mean()})
    rep = pd.DataFrame(rep)
    print(rep.round(2).to_string(index=False))
    rep.to_csv("results/gate_study_replay.csv", index=False)
    d.to_csv("results/gate_study_features.csv", index=False)
    print("\n-> results/gate_study_replay.csv, results/gate_study_features.csv")


if __name__ == "__main__":
    main()
