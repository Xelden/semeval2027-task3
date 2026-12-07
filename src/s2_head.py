"""Subtask 2: a trained usage-definition matching head on frozen XL-LEXEME embeddings.

The xll scorer is the cosine between the usage embedding u and the definition embedding d.
Here a logistic regression learns which dimensions of the match matter, from the labelled
(usage, definition) pairs of the four sets. Features per pair (XL-LEXEME vectors, cached):
  u * d          element-wise product (the cosine is its sum)
  (u - m) * d    the same with u centred on the mean usage of the word, so that what the
                 word's usages have in common does not count as a match
  |u - d|
  cos(u, d), and its within-word z-score
Training regimes, as in src.s2_pooled (folds never share a lemma):
  headx  other languages only (one model per target set; no target-language labels)
  headp  all four sets, 5 lemma-grouped folds within the target set + all other sets
The out-of-fold P(match) is saved as a scorer (results/analysis/s2_scores_<method>_<lang>.csv)
and every rule of src.subtask2 is applied to it, plus post-ef1 (expected-F1 top-k on P, which
uses no further labels).

--sweep instead writes results/analysis/s2_head_sweep.csv: mean per-item AUC of the
cross-language head (headx) for several C and feature subsets (prod: u * d only; cprod:
(u - m) * d only; prod+c: both; all), each with the two cosine features.

Usage:
    python -m src.s2_head [--C 0.05]
    python -m src.s2_head --sweep
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.data import load_definitions, load_labels, load_usages
from src.s2_pooled import SETS
from src.subtask2 import ROOT, apply_rules, expected_f1_topk, save_system, xll_embeddings, zscore

ANALYSIS = ROOT / "results" / "analysis"


def load_set(lang: str) -> tuple[pd.DataFrame, np.ndarray]:
    data, _ = SETS[lang]
    ldir = data / lang
    usages = load_usages(ldir / "usages.jsonl")
    defs = load_definitions(ldir / "definitions.jsonl")
    gold = load_labels(ldir / "subtask2.jsonl")
    E, Dw = xll_embeddings(usages, defs, lang)  # cached; no model is loaded if the cache exists
    words = np.array([u.word for u in usages])
    D = np.stack([Dw[w] for w in words])
    M = np.zeros_like(E)
    for w in np.unique(words):
        M[words == w] = E[words == w].mean(0)
    cos = (E * D).sum(1)
    df = pd.DataFrame({"word": words, "sentence_id": [u.sentence_id for u in usages],
                       "period": [u.period for u in usages], "gold": [gold.get((u.word, u.sentence_id)) for u in usages],
                       "lang": lang, "cos": cos})
    df["cos_z"] = df.groupby("word").cos.transform(lambda s: zscore(s.to_numpy()))
    X = np.hstack([E * D, (E - M) * D, np.abs(E - D), df[["cos", "cos_z"]].to_numpy()]).astype(np.float32)
    return df, X


def fit_predict(X, y, w, Xt, C: float) -> np.ndarray:
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X), y, sample_weight=w)
    return lr.predict_proba(sc.transform(Xt))[:, 1]


def sweep(df: pd.DataFrame, X: np.ndarray, y: np.ndarray, wt: np.ndarray) -> None:
    d = (X.shape[1] - 2) // 3
    fsets = {"all": np.arange(X.shape[1]), "prod": np.r_[0:d, 3 * d:3 * d + 2],
             "cprod": np.r_[d:2 * d, 3 * d:3 * d + 2], "prod+c": np.r_[0:2 * d, 3 * d:3 * d + 2]}
    rows = []
    for fs, cols in fsets.items():
        for C in (0.0005, 0.005, 0.05):
            for lang in SETS:
                t = (df.lang == lang).to_numpy()
                s = df[t].assign(p=fit_predict(X[~t][:, cols], y[~t], wt[~t], X[t][:, cols], C))
                a = [roc_auc_score(g.gold.astype(int), g.p) for _, g in s.groupby("word") if 0 < g.gold.sum() < len(g)]
                rows.append({"features": fs, "C": C, "lang": lang, "auc": float(np.mean(a))})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ANALYSIS / "s2_head_sweep.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=0.05, help="L2 inverse strength (fixed, not tuned)")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()

    parts = {L: load_set(L) for L in SETS}
    df = pd.concat([p[0] for p in parts.values()], ignore_index=True)
    X = np.vstack([p[1] for p in parts.values()])
    df["lemma"] = df.lang + ":" + df.word.str.split("#").str[0]
    df["w"] = 1 / df.groupby(["lang", "word"]).word.transform("size")
    y = df.gold.astype(int).to_numpy()
    wt = df.w.to_numpy()
    if a.sweep:
        sweep(df, X, y, wt)
        return

    for regime in ("headx", "headp"):
        p = np.zeros(len(df))
        for lang in SETS:
            tgt = (df.lang == lang).to_numpy()
            if regime == "headx":
                p[tgt] = fit_predict(X[~tgt], y[~tgt], wt[~tgt], X[tgt], a.C)
                continue
            idx = np.flatnonzero(tgt)
            for tr, te in GroupKFold(5).split(idx, groups=df.lemma.to_numpy()[idx]):
                train = ~tgt.copy()
                train[idx[tr]] = True
                p[idx[te]] = fit_predict(X[train], y[train], wt[train], X[idx[te]], a.C)
        df[regime] = p
        for lang, (data, suffix) in SETS.items():
            d = df[df.lang == lang][["word", "sentence_id", "period", "gold"]].copy()
            d["score"] = df.loc[d.index, regime]
            d["zscore"] = d.groupby("word").score.transform(lambda s: zscore(s.to_numpy()))
            d = d.reset_index(drop=True)
            d.to_csv(ANALYSIS / f"s2_scores_{regime}_{lang}.csv", index=False)
            rules = apply_rules(d)
            pred = pd.Series(0, index=d.index)
            for w in d.word.unique():
                m = d.word == w
                pred[m] = expected_f1_topk(d.loc[m, "score"].to_numpy())
            rules["post-ef1"] = (pred, {})
            for rule, (pr, params) in rules.items():
                save_system(d, pr, f"s2_{regime}_{rule}{suffix}", lang, data, {**params, "C": a.C})


if __name__ == "__main__":
    main()
