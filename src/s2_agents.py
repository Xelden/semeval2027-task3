"""Subtask 2 as a multi-agent problem: label-free, per-word aggregation of several scorers.

Each scorer ("agent") gives every usage of a word a score for the target definition. The
aggregator weighs the agents per word by how much they agree with each other, without labels.
All methods assume that the agents' errors are independent given the true label (the
standard assumption of crowd-sourcing aggregation), so only scorers built on different
models should be combined.

Aggregators (one combined score per usage; all computed per word):
  zmean  unweighted mean of per-word z-scores (baseline: every agent equally trusted)
  sml    spectral meta-learner (Parisi et al. 2014): under conditional independence the
         covariance of the agents' rank scores is rank one off the diagonal, Q_ij = l v_i v_j,
         and v_i is proportional to agent i's separation E[r_i|y=1] - E[r_i|y=0]. v is the
         leading eigenvector of Q with an iteratively re-estimated diagonal; the combined
         score is sum_i max(v_i, 0) r_i (agents estimated to be below chance get weight 0).
  best   the single agent with the largest v_i in each word (per-word scorer selection)
  ds     Dawid & Skene (1979): each agent votes with its own per-word 2-means split; EM
         estimates each agent's sensitivity and specificity and the prevalence; the score
         is the posterior P(match).
  nb     continuous Dawid-Skene: two-component Gaussian mixture with diagonal covariance
         (naive Bayes) over the agents' normal scores (ranks mapped through the probit);
         the score is the posterior of the component with the higher mean.
For ds and nb the posterior is also turned into labels directly with the expected-F1 top-k
rule (rule name "post-ef1"), which uses no labels at all.

Writes, for each aggregator <agg>:
  results/analysis/s2_scores_<prefix>-<agg>_<lang>.csv     (same layout as src.subtask2)
  results/s2_<prefix>-<agg>_<rule><suffix>.json             (every rule of src.subtask2)
and results/analysis/s2_agents_<prefix>_<lang>.csv: per word and agent, the label-free
weight v_i and, if gold exists, the agent's true AUC (to check that the weights track it).

Usage:
    python -m src.s2_agents --agents xll e5 bge nli qwen --prefix ag5
    python -m src.s2_agents --agents xll e5~bge nli qwen --prefix ag4      (e5~bge: merged agent)
    python -m src.s2_agents --agents xll e5 bge --prefix ag3 --data data/extra/dwug_de --lang DE --tag dwug_de
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

from src.subtask2 import ROOT, apply_rules, expected_f1_topk, kmeans2, save_system, zscore

ANALYSIS = ROOT / "results" / "analysis"
AGGREGATORS = ("zmean", "sml", "best", "ds", "nb")


def read_agent(agent: str, lang: str) -> pd.DataFrame:
    """Scores of one agent. "a~b" is a merged agent: the mean of the per-word z-scores of a and b
    (used for scorers whose errors are strongly correlated, which would otherwise count twice)."""
    parts = agent.split("~")
    ds = [pd.read_csv(ANALYSIS / f"s2_scores_{p}_{lang}.csv", dtype={"word": str, "sentence_id": str, "period": str})
          for p in parts]
    d = ds[0].copy()
    if len(parts) > 1:
        for o in ds[1:]:
            assert (o.word.to_numpy() == d.word.to_numpy()).all() and (o.sentence_id.to_numpy() == d.sentence_id.to_numpy()).all()
        d["score"] = np.mean([o.zscore.to_numpy() for o in ds], axis=0)
    return d


def load_agents(agents: list[str], lang: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Scores of all agents aligned on (word, sentence_id); returns the key frame and an (n, m) matrix."""
    base, cols = None, []
    for a in agents:
        d = read_agent(a, lang).rename(columns={"score": a})[["word", "sentence_id", "period", "gold", a]]
        base = d if base is None else base.merge(d[["word", "sentence_id", a]], on=["word", "sentence_id"], validate="1:1")
        cols.append(a)
    return base.drop(columns=cols).reset_index(drop=True), base[cols].to_numpy(dtype=float)


def rank_scores(S: np.ndarray) -> np.ndarray:
    """Per-column ranks scaled to (0, 1)."""
    return np.column_stack([rankdata(c) / (len(c) + 1) for c in S.T])


def sml_weights(R: np.ndarray, iters: int = 50) -> np.ndarray:
    """Leading eigenvector of the rank covariance with the diagonal re-estimated as l v_i^2;
    sign chosen so that the agents agree with the majority on average (sum v > 0)."""
    Q = np.cov(R, rowvar=False)
    m = Q.shape[0]
    off = ~np.eye(m, dtype=bool)
    D = Q.copy()
    np.fill_diagonal(D, np.abs(Q[off]).mean())
    for _ in range(iters):
        lam, V = np.linalg.eigh(D)
        v = V[:, -1] * np.sqrt(max(lam[-1], 0.0))
        np.fill_diagonal(D, v ** 2)
    return v if v.sum() >= 0 else -v


def dawid_skene(V: np.ndarray, iters: int = 100) -> np.ndarray:
    """Binary Dawid-Skene EM on an (n, m) 0/1 vote matrix; returns P(y=1) per row."""
    T = V.mean(1)
    eps = 1e-3
    for _ in range(iters):
        pi = np.clip(T.mean(), eps, 1 - eps)
        sens = np.clip((T[:, None] * V).sum(0) / max(T.sum(), eps), eps, 1 - eps)
        spec = np.clip(((1 - T)[:, None] * (1 - V)).sum(0) / max((1 - T).sum(), eps), eps, 1 - eps)
        logit = (np.log(pi / (1 - pi))
                 + (V * np.log(sens / (1 - spec)) + (1 - V) * np.log((1 - sens) / spec)).sum(1))
        T_new = 1 / (1 + np.exp(-logit))
        if np.abs(T_new - T).max() < 1e-6:
            T = T_new
            break
        T = T_new
    # label switching: the "positive" class must be the one the agents vote for more often
    if (V[T > 0.5].mean() if (T > 0.5).any() else 0) < (V[T <= 0.5].mean() if (T <= 0.5).any() else 0):
        T = 1 - T
    return T


def naive_bayes_gmm(R: np.ndarray) -> np.ndarray:
    """Two-component diagonal Gaussian mixture on probit-transformed ranks; P(high component)."""
    X = ndtri(R)
    g = GaussianMixture(2, covariance_type="diag", n_init=5, random_state=0).fit(X)
    hi = int(np.argmax(g.means_.mean(1)))
    return g.predict_proba(X)[:, hi]


def aggregate(S: np.ndarray, words: np.ndarray, gold: np.ndarray | None, agents: list[str]):
    """Return {agg: combined score per row} and a per-(word, agent) diagnostics frame."""
    out = {k: np.zeros(len(S)) for k in AGGREGATORS}
    diag = []
    for w in pd.unique(words):
        m = words == w
        Sw = S[m]
        R = rank_scores(Sw)
        Z = np.column_stack([zscore(c) for c in Sw.T])
        v = sml_weights(R)
        wpos = np.clip(v, 0, None)
        out["zmean"][m] = Z.mean(1)
        out["sml"][m] = R @ wpos if wpos.sum() > 0 else R.mean(1)
        out["best"][m] = R[:, int(np.argmax(v))]
        votes = np.column_stack([kmeans2(c) for c in Sw.T])
        out["ds"][m] = dawid_skene(votes)
        out["nb"][m] = naive_bayes_gmm(R)
        for j, a in enumerate(agents):
            row = {"word": w, "agent": a, "v": float(v[j])}
            if gold is not None:
                g = gold[m].astype(int)
                row["auc"] = float(roc_auc_score(g, Sw[:, j])) if 0 < g.sum() < len(g) else np.nan
            diag.append(row)
    return out, pd.DataFrame(diag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", required=True)
    ap.add_argument("--prefix", required=True, help="name of the agent set in system names, e.g. ag3, ag5")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dev")
    ap.add_argument("--lang", default="SV")
    ap.add_argument("--tag", default="")
    ap.add_argument("--aggregators", nargs="+", default=list(AGGREGATORS))
    a = ap.parse_args()
    if a.data.resolve() != (ROOT / "data" / "dev").resolve() and not a.tag:
        ap.error("--tag is required for data other than data/dev")
    suffix = f"_{a.tag}" if a.tag else ""

    keys, S = load_agents(a.agents, a.lang)
    has_gold = keys.gold.notna().all()
    combined, diag = aggregate(S, keys.word.to_numpy(), keys.gold.to_numpy() if has_gold else None, a.agents)
    diag.to_csv(ANALYSIS / f"s2_agents_{a.prefix}_{a.lang}.csv", index=False)

    for agg in a.aggregators:
        method = f"{a.prefix}-{agg}"
        df = keys.copy()
        df["score"] = combined[agg]
        df["zscore"] = df.groupby("word").score.transform(lambda s: zscore(s.to_numpy()))
        df.to_csv(ANALYSIS / f"s2_scores_{method}_{a.lang}.csv", index=False)
        rules = apply_rules(df)
        if agg in ("ds", "nb"):
            pred = pd.Series(0, index=df.index)
            for w in df.word.unique():
                m = df.word == w
                pred[m] = expected_f1_topk(df.loc[m, "score"].to_numpy())
            rules["post-ef1"] = (pred, {})
        for rule, (pred, params) in rules.items():
            save_system(df, pred, f"s2_{method}_{rule}{suffix}", a.lang, a.data, params, evaluate=has_gold)


if __name__ == "__main__":
    main()
