"""Subtask 2: supervised calibration and prevalence-aware decisions on top of stored scores.

All methods are evaluated leave-one-word-out (LOWO) on the development words: whatever is
fitted (a classifier, class-conditional score densities, tpr/fpr) is fitted on the other
words only and applied to the held-out word.

Method 1, feature-based calibration (in the spirit of Kokosinskii et al. 2024):
  a logistic regression over per-usage features built from the stored scores (raw scores,
  within-word rank / z-score / gap to the word maximum, cluster-level scores, the size of the
  usage's Subtask 1 cluster). Feature sets:
    lrX    XL-LEXEME-only features
    lrA    + e5, BGE-M3, NLI, Qwen3 (raw and within-word rank)
  Decisions on the predicted probabilities p:  -p05 (p >= .5), -ef1 (expected-F1 top-k),
  -sld (EM prior re-estimation per word, Saerens et al. 2002, then expected-F1 top-k),
  -cck (prevalence = mean p, i.e. probabilistic classify-and-count; label the top round(pi n)).

Method 2, quantification then cut-off, on a single score (default: xll):
  q-sld-<s>   Platt calibration + EM prior re-estimation + expected-F1 top-k
  q-acc-<s>   adjusted classify-and-count prevalence (Forman 2008), label the top round(pi n)
  q-hdy-<s>   HDy prevalence (Gonzalez-Castro et al. 2013) from class-conditional score
              histograms of the other words; posteriors from class-conditional KDEs with the
              estimated prior, then expected-F1 top-k
Writes the usual outputs/ and results/ files and results/analysis/s2_prevalence_SV.csv
(estimated vs gold prevalence per word and method).

Usage:
    python -m src.s2_calibrate
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import load_definitions, load_labels, load_usages
from src.subtask1 import cluster
from src.subtask2 import expected_f1_topk, save_system, xll_embeddings

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "results" / "analysis"
OTHER = ["e5", "bge", "nli", "qwen"]
C = 0.1  # fixed L2 regularisation; not tuned (only ten words)


# ------------------------------------------------------------------ features
def load_scores(methods: list[str], lang: str) -> pd.DataFrame:
    df = None
    for m in methods:
        d = pd.read_csv(ANALYSIS / f"s2_scores_{m}_{lang}.csv")[["word", "sentence_id", "period", "score", "gold"]]
        d = d.rename(columns={"score": m})
        df = d if df is None else df.merge(d[["word", "sentence_id", m]], on=["word", "sentence_id"], validate="1:1")
    return df


def cluster_size(usages, defs, lang: str, threshold: float = 0.3) -> dict[tuple[str, str], float]:
    """Relative size of the usage's Subtask 1 cluster (XL-LEXEME, agglo-average)."""
    E, _ = xll_embeddings(usages, defs, lang)
    words = np.array([u.word for u in usages])
    out = {}
    for w in np.unique(words):
        idx = np.flatnonzero(words == w)
        lab = cluster(E[idx], "agglo-average", threshold)
        _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
        for i, c in zip(idx, cnt[inv] / len(idx)):
            out[(usages[i].word, usages[i].sentence_id)] = float(c)
    return out


def add_within_word(df: pd.DataFrame, col: str) -> list[str]:
    g = df.groupby("word")[col]
    df[f"{col}_rank"] = g.rank(pct=True)
    df[f"{col}_z"] = (df[col] - g.transform("mean")) / (g.transform("std") + 1e-9)
    df[f"{col}_gap"] = g.transform("max") - df[col]
    return [f"{col}_rank", f"{col}_z", f"{col}_gap"]


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    x = ["xll", *add_within_word(df, "xll"), "xllclu0.3", "xllprop5", "clu_size"]
    others = []
    for m in OTHER:
        add_within_word(df, m)
        others += [m, f"{m}_rank"]
    return {"lrX": x, "lrA": x + others}


# ------------------------------------------------------------------ prevalence
def sld(p: np.ndarray, prior_train: float, iters: int = 200, clip=(0.01, 0.99)) -> tuple[np.ndarray, float]:
    """Saerens et al. (2002): EM re-estimation of the class prior of a new group."""
    pi = prior_train
    for _ in range(iters):
        a = pi / prior_train * p
        b = (1 - pi) / (1 - prior_train) * (1 - p)
        q = a / (a + b)
        new = float(np.clip(q.mean(), *clip))
        if abs(new - pi) < 1e-6:
            break
        pi = new
    return q, pi


def hdy(s: np.ndarray, pos: np.ndarray, neg: np.ndarray, bins: int = 10) -> float:
    """Gonzalez-Castro et al. (2013): prior minimising the Hellinger distance between the test
    score histogram and the mixture of the class-conditional training histograms."""
    edges = np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    h = lambda x: np.histogram(x, edges)[0] / len(x)
    ht, hp, hn = h(s), h(pos), h(neg)
    grid = np.linspace(0, 1, 101)
    d = [np.sum((np.sqrt(ht) - np.sqrt(pi * hp + (1 - pi) * hn)) ** 2) for pi in grid]
    return float(grid[int(np.argmin(d))])


def top_k(s: np.ndarray, k: int) -> np.ndarray:
    y = np.zeros(len(s), dtype=int)
    y[np.argsort(-s)[: max(1, min(len(s), k))]] = 1
    return y


# ------------------------------------------------------------------ LOWO drivers
def run_lr(df: pd.DataFrame, feats: list[str]) -> dict[str, tuple[np.ndarray, dict]]:
    preds = {r: np.zeros(len(df), dtype=int) for r in ("p05", "ef1", "sld", "cck")}
    prev, coefs = {}, []
    for w in df.word.unique():
        te = (df.word == w).to_numpy()
        sc = StandardScaler().fit(df.loc[~te, feats])
        y = df.loc[~te, "gold"].astype(int)
        lr = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(df.loc[~te, feats]), y)
        coefs.append(lr.coef_[0])
        p = lr.predict_proba(sc.transform(df.loc[te, feats]))[:, 1]
        preds["p05"][te] = (p >= 0.5).astype(int)
        preds["ef1"][te] = expected_f1_topk(p)
        q, pi = sld(p, y.mean())
        preds["sld"][te] = expected_f1_topk(q)
        preds["cck"][te] = top_k(p, round(p.mean() * len(p)))
        prev[w] = {"cc": float(p.mean()), "sld": pi}
    params = {"features": feats, "C": C, "mean_coef": dict(zip(feats, np.mean(coefs, 0).round(3).tolist()))}
    return {r: (v, {**params, "prevalence": prev}) for r, v in preds.items()}


def run_quant(df: pd.DataFrame, col: str) -> dict[str, tuple[np.ndarray, dict]]:
    out = {r: np.zeros(len(df), dtype=int) for r in ("sld", "acc", "hdy")}
    prev = {}
    for w in df.word.unique():
        te = (df.word == w).to_numpy()
        tr = df.loc[~te]
        y = tr.gold.astype(int).to_numpy()
        s_tr, s = tr[col].to_numpy(), df.loc[te, col].to_numpy()
        lr = LogisticRegression().fit(s_tr.reshape(-1, 1), y)
        p = lr.predict_proba(s.reshape(-1, 1))[:, 1]
        # SLD
        q, pi_sld = sld(p, y.mean())
        out["sld"][te] = expected_f1_topk(q)
        # ACC: tpr/fpr of the p>=.5 classifier on the training words
        ptr = lr.predict_proba(s_tr.reshape(-1, 1))[:, 1] >= 0.5
        tpr, fpr = ptr[y == 1].mean(), ptr[y == 0].mean()
        pi_acc = float(np.clip(((p >= 0.5).mean() - fpr) / max(tpr - fpr, 1e-6), 0.01, 1))
        out["acc"][te] = top_k(s, round(pi_acc * len(s)))
        # HDy + KDE posteriors
        pos, neg = s_tr[y == 1], s_tr[y == 0]
        pi_hdy = max(hdy(s, pos, neg), 0.01)
        fp, fn = gaussian_kde(pos)(s), gaussian_kde(neg)(s)
        post = pi_hdy * fp / (pi_hdy * fp + (1 - pi_hdy) * fn + 1e-12)
        out["hdy"][te] = expected_f1_topk(post)
        prev[w] = {"sld": pi_sld, "acc": pi_acc, "hdy": pi_hdy}
    return {r: (v, {"score": col, "prevalence": prev}) for r, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dev")
    ap.add_argument("--lang", default="SV")
    ap.add_argument("--quant-scores", nargs="+", default=["xll", "xllclu0.3", "xllprop5"])
    a = ap.parse_args()
    ldir = a.data / a.lang
    usages = load_usages(ldir / "usages.jsonl")
    defs = load_definitions(ldir / "definitions.jsonl")
    gold = load_labels(ldir / "subtask2.jsonl")

    df = load_scores(["xll", "xllclu0.3", "xllprop5", *OTHER], a.lang)
    # keep the file order of usages.jsonl
    order = {(u.word, u.sentence_id): i for i, u in enumerate(usages)}
    df = df.assign(_o=[order[(w, s)] for w, s in zip(df.word, df.sentence_id)]).sort_values("_o").reset_index(drop=True)
    assert all(df.gold.astype(int) == [gold[(w, s)] for w, s in zip(df.word, df.sentence_id)])
    cs = cluster_size(usages, defs, a.lang)
    df["clu_size"] = [cs[(w, s)] for w, s in zip(df.word, df.sentence_id)]

    prev_rows = []
    gold_prev = df.groupby("word").gold.mean()
    for name, feats in feature_sets(df).items():
        for rule, (pred, params) in run_lr(df, feats).items():
            save_system(df, pred, f"s2_{name}_{rule}", a.lang, a.data, params)
        for w, d in params["prevalence"].items():
            prev_rows += [{"method": f"{name}-{k}", "word": w, "est": v, "gold": gold_prev[w]} for k, v in d.items()]
    for col in a.quant_scores:
        for rule, (pred, params) in run_quant(df, col).items():
            save_system(df, pred, f"s2_q-{rule}-{col}_lowo", a.lang, a.data, params)
        for w, d in params["prevalence"].items():
            prev_rows += [{"method": f"{k}-{col}", "word": w, "est": v, "gold": gold_prev[w]} for k, v in d.items()]
    pr = pd.DataFrame(prev_rows)
    pr.to_csv(ANALYSIS / f"s2_prevalence_{a.lang}.csv", index=False)
    print(pr.assign(ae=(pr.est - pr.gold).abs()).groupby("method").ae.mean().round(3).sort_values())


if __name__ == "__main__":
    main()
