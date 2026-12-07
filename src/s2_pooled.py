"""Subtask 2: calibration fitted on all labelled sets at once (Swedish dev + the extra sets).

The labelled rules of src.subtask2 are fitted on the other words of the same set (9 words on
Swedish). Here the training data of each held-out word is every labelled item of the four sets
except the items of the same lemma (and, for the cross-set regime, except the whole target set):

  pool   other sets + the other words of the target set (leave-one-lemma-out)
  xset   other sets only (no labels in the target language; transfer across languages)

Each item gets the same total weight in training (sample weight 1 / usages of the item), so
large items and large sets do not dominate. Decision: expected-F1 top-k on the predicted
probabilities, as in platt-ef1-lowo.

Feature sets (logistic regression on standardised features):
  platt  the raw score of the scorer only (pooled Platt calibration)
  word   + within-word rank, z-score, gap to the word maximum, and the word's score mean and
         standard deviation (lets the model learn how the word's score scale relates to the
         prevalence; cf. src.s2_calibrate, which could only fit this on nine words)
  multi  word features of XL-LEXEME, of the cluster-level score xllclu0.2 and of e5

System names: s2_pool-<feats>-<scorer>_<regime><suffix>, e.g. s2_pool-platt-xll_pool_dwug_de.

Usage:
    python -m src.s2_pooled
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.subtask2 import ROOT, expected_f1_topk, save_system

ANALYSIS = ROOT / "results" / "analysis"
# language -> (data dir, system-name suffix)
SETS = {"SV": (ROOT / "data" / "dev", ""),
        "DE": (ROOT / "data" / "extra" / "dwug_de", "_dwug_de"),
        "FI": (ROOT / "data" / "extra" / "axolotl_fi", "_axolotl_fi"),
        "EN": (ROOT / "data" / "extra" / "semcor_en", "_semcor_en")}
MULTI = ["xll", "xllclu0.2", "e5"]


def read_scores(method: str, lang: str) -> pd.DataFrame:
    return pd.read_csv(ANALYSIS / f"s2_scores_{method}_{lang}.csv",
                       dtype={"word": str, "sentence_id": str, "period": str})


def word_features(df: pd.DataFrame, col: str) -> list[str]:
    g = df.groupby("word")[col]
    df[f"{col}_rank"] = g.rank(pct=True)
    df[f"{col}_mean"] = g.transform("mean")
    df[f"{col}_sd"] = g.transform("std")
    df[f"{col}_z"] = (df[col] - df[f"{col}_mean"]) / (df[f"{col}_sd"] + 1e-9)
    df[f"{col}_gap"] = g.transform("max") - df[col]
    return [col] + [f"{col}_{k}" for k in ("rank", "mean", "sd", "z", "gap")]


def load(methods: list[str]) -> pd.DataFrame:
    """All four sets, one row per usage of an item, with the scores of `methods` as columns."""
    parts = []
    for lang in SETS:
        d = None
        for m in methods:
            s = read_scores(m, lang).rename(columns={"score": m})[["word", "sentence_id", "period", "gold", m]]
            d = s if d is None else d.merge(s[["word", "sentence_id", m]], on=["word", "sentence_id"], validate="1:1")
        d["lang"] = lang
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["lemma"] = df.lang + ":" + df.word.str.split("#").str[0]
    df["w"] = 1 / df.groupby(["lang", "word"]).word.transform("size")
    return df


def fit_predict(df: pd.DataFrame, feats: list[str], train: np.ndarray, test: np.ndarray) -> np.ndarray:
    sc = StandardScaler().fit(df.loc[train, feats])
    lr = LogisticRegression(max_iter=1000).fit(sc.transform(df.loc[train, feats]), df.loc[train, "gold"].astype(int),
                                               sample_weight=df.loc[train, "w"])
    return lr.predict_proba(sc.transform(df.loc[test, feats]))[:, 1]


def run(df: pd.DataFrame, feats: list[str], name: str) -> None:
    for lang, (data, suffix) in SETS.items():
        for regime in ("pool", "xset"):
            pred = pd.Series(0, index=df.index[df.lang == lang])
            for lemma in df.loc[df.lang == lang, "lemma"].unique():
                test = (df.lemma == lemma).to_numpy()
                train = (df.lang != lang).to_numpy() if regime == "xset" else (df.lemma != lemma).to_numpy()
                p = fit_predict(df, feats, train, test)
                for w in df.loc[test, "word"].unique():  # decide per item
                    m = (df.loc[test, "word"] == w).to_numpy()
                    pred[df.index[test][m]] = expected_f1_topk(p[m])
            d = df[df.lang == lang]
            save_system(d, pred.loc[d.index], f"s2_pool-{name}_{regime}{suffix}", lang, data, {"features": feats})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorers", nargs="+", default=["xll", "xllclu0.2", "xllprop5"])
    a = ap.parse_args()
    for s in a.scorers:
        df = load([s])
        run(df, [s], f"platt-{s}")
        run(df, word_features(df, s), f"word-{s}")
    df = load(MULTI)
    feats = [f for m in MULTI for f in word_features(df, m)]
    run(df, feats, "multi")


if __name__ == "__main__":
    main()
