"""Subtask 2: does a usage express the given sense definition?

Scoring methods (one real-valued score per usage; higher = more likely to match):
  xll  cosine between XL-LEXEME embeddings of the usage and of a definition
       pseudo-usage "<t>word</t>: definition"
  xllprop<k>  seed propagation: the k usages closest to the definition are taken as
       exemplars; a usage's score is its mean XL-LEXEME cosine to those exemplars
  e5, bge  cosine between a retrieval embedder's query (usage + target word) and
       document ("word: definition"); multilingual-e5-large-instruct / BGE-M3
  qwen P(Yes) of an open LLM (Qwen3-1.7B, non-thinking) asked whether the usage
       expresses the definition; first-token logits only, no generation
  <a>+<b>  ensemble: mean of scores z-normalised over the whole language
  <base>clu<t>  scores averaged within Subtask 1 clusters (agglo-average, threshold t)
  <base>prop<k>  seeds from any base scorer, propagation with XL-LEXEME
  nli  P(entailment) from a multilingual NLI cross-encoder; premise = usage sentence,
       hypothesis = 'The word "<surface form>" in this sentence means: <definition>'

Decision rules (scores -> 0/1, per target word):
  kmeans2    1-D 2-means on the word's scores; the high cluster is labelled 1 (no labels used)
  gmm2       2-component 1-D Gaussian mixture (unequal variances/weights); posterior > .5 (no labels)
  kde-valley deepest valley of a Gaussian KDE of the word's scores (Scott bandwidth) (no labels)
  nexp-ef1   score-distributional thresholding (Arampatzis et al. 2009): per word, fit a mixture of
             a normal (matching) and a shifted exponential (non-matching) density, both truncated to
             the word's score range, by maximum likelihood with random restarts; from the fitted
             cdfs compute expected TP/FP at every rank and cut at the rank maximising F1 (no labels)
  nn-ef1     the same with two truncated normals (control for the exponential component)
  platt-ef1-lowo  logistic calibration score -> P(match) fitted on the other dev words, then the
             top-k usages maximising the plug-in expected F1, 2*sum_topk p / (k + sum p)
  thr-lowo   global threshold tuned on the other dev words (leave-one-word-out)
  z-lowo     per-word z-normalised scores + global threshold, leave-one-word-out
  thr-oracle global threshold tuned on all dev words (optimistic upper bound)

Usage:
    python -m src.subtask2 --method xll --data data/dev --lang SV
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.metrics import f1_score

from src.data import lemma_of, load_definitions, load_labels, load_usages, write_jsonl
from src.encoders import NLI, LLMJudge, SentEmb, XLLexeme, cached
from src.evaluate import evaluate_dir

ROOT = Path(__file__).resolve().parent.parent
LLM_NAME = "Qwen/Qwen3-1.7B"
NLI_TEMPLATE = 'The word "{target}" in this sentence means: {definition}'


def xll_embeddings(usages, definitions: dict[str, str], lang: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    keys = [f"{u.word}|{u.sentence_id}" for u in usages]
    enc = None

    def get():
        nonlocal enc
        enc = enc or XLLexeme()
        return enc

    E = cached(f"xll-usage-{lang}", keys, lambda: get().encode([(u.text, u.start, u.end) for u in usages]))
    words = sorted(definitions)
    D = cached(f"xll-def-{lang}", [f"{w}|{definitions[w]}" for w in words],
               lambda: get().encode([(f"{lemma_of(w)}: {definitions[w]}", 0, len(lemma_of(w))) for w in words]))
    return E, dict(zip(words, D))


def propagate(E: np.ndarray, s: np.ndarray, k: int) -> np.ndarray:
    """Seed propagation: the k usages with the highest seed score s act as exemplars of
    the sense; each usage is scored by its mean XL-LEXEME cosine to the seeds (excluding itself)."""
    seeds = np.argsort(-s)[: min(k, len(s))]
    S = E @ E[seeds].T  # (n, k)
    self_mask = np.zeros_like(S, dtype=bool)
    for j, i in enumerate(seeds):
        self_mask[i, j] = True
    S = np.where(self_mask, np.nan, S)
    return np.nanmean(S, axis=1)


def base_scores(method: str, usages, definitions: dict[str, str], lang: str) -> np.ndarray:
    keys = [f"{u.word}|{u.sentence_id}" for u in usages]
    if method == "xll":
        E, Dw = xll_embeddings(usages, definitions, lang)
        return np.array([E[i] @ Dw[u.word] for i, u in enumerate(usages)], dtype=np.float32)
    if method in SentEmb.MODELS:
        enc = None

        def get():
            nonlocal enc
            enc = enc or SentEmb(method)
            return enc

        Q = cached(f"{method}-query-{lang}", keys,
                   lambda: get().encode_queries([SentEmb.query_text(u.text, u.target) for u in usages]))
        words = sorted(definitions)
        D = cached(f"{method}-def-{lang}", [f"{w}|{definitions[w]}" for w in words],
                   lambda: get().encode_docs([SentEmb.doc_text(lemma_of(w), definitions[w]) for w in words]))
        Dw = dict(zip(words, D))
        return np.array([Q[i] @ Dw[u.word] for i, u in enumerate(usages)], dtype=np.float32)
    if method == "nli":
        pairs = [(u.text, NLI_TEMPLATE.format(target=u.target, definition=definitions[u.word])) for u in usages]
        return cached(f"nli-{lang}", [f"{k}|{h}" for k, (_, h) in zip(keys, pairs)],
                      lambda: NLI().entailment(pairs))
    if method == "qwen":
        judge = None

        def run():
            nonlocal judge
            judge = LLMJudge(LLM_NAME)
            return judge.score([judge.prompt(u.text, u.target, definitions[u.word], lang) for u in usages])

        tag = LLM_NAME.split("/")[-1]
        return cached(f"llm-{tag}-{lang}", [f"{k}|{definitions[u.word]}|{LLMJudge.PROMPT}" for k, u in zip(keys, usages)], run)
    raise ValueError(method)


def ensemble(members: list[str], usages, definitions: dict[str, str], lang: str) -> np.ndarray:
    """Mean of member scores, each z-normalised over all usages of the language (not per
    word, so that differences in sense prevalence between words are preserved)."""
    zs = []
    for m in members:
        s = base_scores(m, usages, definitions, lang)
        zs.append((s - s.mean()) / (s.std() + 1e-9))
    return np.mean(zs, axis=0).astype(np.float32)


def cluster_smooth(s: np.ndarray, usages, definitions, lang: str, threshold: float) -> np.ndarray:
    """Replace each usage's score by the mean score of its cluster, where clusters are the
    Subtask 1 senses (XL-LEXEME + average-linkage agglomerative clustering at `threshold`).
    Labels are thus assigned to whole induced senses rather than to single usages."""
    from src.subtask1 import cluster

    E, _ = xll_embeddings(usages, definitions, lang)
    out = np.zeros(len(usages), dtype=np.float32)
    words = np.array([u.word for u in usages])
    for w in definitions:
        idx = np.flatnonzero(words == w)
        lab = cluster(E[idx], "agglo-average", threshold)
        for c in np.unique(lab):
            out[idx[lab == c]] = s[idx[lab == c]].mean()
    return out


def score_usages(method: str, usages, definitions: dict[str, str], lang: str) -> np.ndarray:
    """<base>, <a>+<b>+... (ensemble), <base>prop<k> (seeds from <base>, propagation with
    XL-LEXEME) or <base>clu<t> (scores averaged within Subtask 1 clusters, threshold t)."""
    c = re.fullmatch(r"(.+?)clu([\d.]+)", method)
    if c:
        return cluster_smooth(score_usages(c.group(1), usages, definitions, lang),
                              usages, definitions, lang, float(c.group(2)))
    m = re.fullmatch(r"(.+?)prop(\d+)", method)
    if not m:
        if "+" in method:
            return ensemble(method.split("+"), usages, definitions, lang)
        return base_scores(method, usages, definitions, lang)
    base, k = m.group(1), int(m.group(2))
    s = score_usages(base, usages, definitions, lang)
    E, _ = xll_embeddings(usages, definitions, lang)
    out = np.zeros(len(usages), dtype=np.float32)
    words = np.array([u.word for u in usages])
    for w in definitions:
        idx = np.flatnonzero(words == w)
        out[idx] = propagate(E[idx], s[idx], k)
    return out


# ------------------------------------------------------------------ decision rules
def kmeans2(s: np.ndarray) -> np.ndarray:
    if np.ptp(s) == 0:
        return np.ones_like(s, dtype=int)
    km = KMeans(2, n_init=10, random_state=0).fit(s.reshape(-1, 1))
    hi = int(np.argmax(km.cluster_centers_.ravel()))
    return (km.labels_ == hi).astype(int)


def gmm2(s: np.ndarray) -> np.ndarray:
    if np.ptp(s) == 0:
        return np.ones_like(s, dtype=int)
    x = s.reshape(-1, 1)
    g = GaussianMixture(2, n_init=5, random_state=0).fit(x)
    hi = int(np.argmax(g.means_.ravel()))
    return (g.predict_proba(x)[:, hi] >= 0.5).astype(int)


def kde_valley(s: np.ndarray, bw: float | str = "scott") -> np.ndarray:
    """Threshold at the deepest local minimum of the score density, depth measured against
    the lower of the highest density peaks on either side. Unimodal -> all 1."""
    if np.ptp(s) == 0:
        return np.ones_like(s, dtype=int)
    kde = gaussian_kde(s)
    if bw != "scott":
        kde.set_bandwidth(kde.factor * float(bw))
    xs = np.linspace(s.min(), s.max(), 512)
    d = kde(xs)
    best, depth = None, 0.0
    for i in range(1, len(xs) - 1):
        if d[i] < d[i - 1] and d[i] <= d[i + 1]:
            dep = min(d[:i].max(), d[i:].max()) - d[i]
            if dep > depth:
                best, depth = i, dep
    return np.ones_like(s, dtype=int) if best is None else (s >= xs[best]).astype(int)


def expected_f1_topk(p: np.ndarray) -> np.ndarray:
    """Label the top-k usages by probability, k maximising 2*sum_{topk} p / (k + sum p)
    (plug-in approximation of expected F1, cf. Nan et al. 2012)."""
    o = np.argsort(-p)
    ef = 2 * np.cumsum(p[o]) / (np.arange(1, len(p) + 1) + p.sum())
    y = np.zeros(len(p), dtype=int)
    y[o[: int(np.argmax(ef)) + 1]] = 1
    return y


def _comp(kind: str, a: float, b: float, lo: float, hi: float):
    """Vectorised pdf/cdf of a component truncated to [lo, hi]: 'norm' (mean a, sd exp(b)) or
    'exp' (exponential shifted at lo, rate exp(a))."""
    if kind == "norm":
        sd = np.exp(b)
        cdf0 = lambda x: ndtr((x - a) / sd)
        pdf0 = lambda x: np.exp(-0.5 * ((x - a) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    else:
        lam = np.exp(a)
        cdf0 = lambda x: -np.expm1(-lam * np.maximum(x - lo, 0))
        pdf0 = lambda x: lam * np.exp(-lam * np.maximum(x - lo, 0))
    z = max(cdf0(hi) - cdf0(lo), 1e-300)
    return (lambda x: pdf0(x) / z), (lambda x: np.clip((cdf0(x) - cdf0(lo)) / z, 0, 1)), cdf0


def sd_mixture_ef1(s: np.ndarray, kind: str = "exp", restarts: int = 12, seed: int = 0) -> np.ndarray:
    """Score-distributional threshold optimisation (Arampatzis et al. 2009, 'theoretical truncation').

    Mixture G * N(mu, sigma) [matching] + (1 - G) * neg [non-matching; shifted exponential or
    normal], both truncated to the word's score range, fitted by bounded maximum likelihood
    (L-BFGS-B) from random restarts; among restarts the fit with the lowest chi-square on ten
    equal-frequency bins is kept, and fits whose matching component has a lower mean than the
    non-matching one are rejected. The cut-off is the rank k maximising F1 from the expected counts
    R+(s_k) = nG(1 - F1(s_k)) and N+(s_k) = n(1 - G)(1 - F0(s_k)); k = n (all positive) is allowed."""
    s = np.asarray(s, dtype=float)
    n = len(s)
    if np.ptp(s) == 0:
        return np.ones(n, dtype=int)
    eps = 1e-3 * np.ptp(s)
    lo, hi = s.min() - eps, s.max() + eps
    w = hi - lo
    rng = np.random.default_rng(seed)

    def parts(th):
        g = 1 / (1 + np.exp(-th[0]))
        f1, F1, _ = _comp("norm", th[1], th[2], lo, hi)
        f0, F0, _ = _comp(kind, th[3], th[4], lo, hi)
        return g, f1, F1, f0, F0

    def nll(th):
        g, f1, _, f0, _ = parts(th)
        v = -np.sum(np.log(g * f1(s) + (1 - g) * f0(s) + 1e-300))
        return v if np.isfinite(v) else 1e12

    def mean_of(f):  # numerical mean of a truncated density on [lo, hi]
        x = np.linspace(lo, hi, 400)
        d = f(x)
        return float(np.sum(x * d) / max(np.sum(d), 1e-300))

    edges = np.quantile(s, np.linspace(0, 1, 11))
    edges[0], edges[-1] = lo, hi
    best, best_val = None, np.inf
    for _ in range(restarts):
        th0 = [rng.normal(0, 1.5), rng.uniform(lo + 0.5 * w, hi), np.log(rng.uniform(0.02, 0.3) * w)]
        th0 += ([np.log(1 / (rng.uniform(0.1, 0.6) * w)), 0.0] if kind == "exp"
                else [rng.uniform(lo, lo + 0.6 * w), np.log(rng.uniform(0.05, 0.5) * w)])
        # bounds keep both components from collapsing onto a few scores (spread >= 2% of the range)
        bnds = [(-6, 6), (lo, hi), (np.log(0.02 * w), np.log(w))]
        bnds += ([(np.log(1 / w), np.log(50 / w)), (0, 0)] if kind == "exp"
                 else [(lo, hi), (np.log(0.02 * w), np.log(w))])
        th0 = [float(np.clip(v, a, b)) for v, (a, b) in zip(th0, bnds)]
        with np.errstate(all="ignore"):
            r = minimize(nll, th0, method="L-BFGS-B", bounds=bnds)
            g, f1, F1, f0, F0 = parts(r.x)
            if mean_of(f1) <= mean_of(f0):
                continue
            # select among restarts by chi-square goodness of fit (Arampatzis et al. 2009), not likelihood
            obs, _ = np.histogram(s, edges)
            cdf = g * F1(edges) + (1 - g) * F0(edges)
            exp_ = np.maximum(n * np.diff(cdf), 1e-9)
            chi2 = float(np.sum((obs - exp_) ** 2 / exp_))
        if chi2 < best_val:
            best, best_val = r.x, chi2
    if best is None:
        return np.ones(n, dtype=int)
    g, _, F1, _, F0 = parts(best)
    order = np.argsort(-s)
    sk = s[order] - 1e-12  # threshold just below the k-th score, so that it is included
    R = n * g
    tp = R * (1 - F1(sk))
    fp = n * (1 - g) * (1 - F0(sk))
    f = 2 * tp / (tp + fp + R + 1e-12)
    y = np.zeros(n, dtype=int)
    y[order[: int(np.argmax(f)) + 1]] = 1
    return y


UNSUPERVISED = {"kmeans2": kmeans2, "gmm2": gmm2, "kde-valley": kde_valley,
                "nexp-ef1": lambda s: sd_mixture_ef1(s, "exp"), "nn-ef1": lambda s: sd_mixture_ef1(s, "norm")}


def zscore(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-9)


def best_threshold(groups: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Threshold maximising mean per-word F1 over groups of (scores, gold)."""
    allscores = np.concatenate([s for s, _ in groups])
    grid = np.unique(np.quantile(allscores, np.linspace(0, 1, 401)))
    f = np.mean([f1_at_thresholds(s, g, grid) for s, g in groups], axis=0)
    return float(grid[int(np.argmax(f))])


def f1_at_thresholds(s: np.ndarray, g: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """F1 of the rule (s >= t) for every t in grid, vectorised (same as sklearn, zero_division=0)."""
    o = np.argsort(s)
    s_sorted, g_sorted = s[o], np.asarray(g, dtype=float)[o]
    pos_from = np.concatenate([np.cumsum(g_sorted[::-1])[::-1], [0.0]])  # positives among s >= s_sorted[i]
    i = np.searchsorted(s_sorted, grid, side="left")
    tp = pos_from[i]
    n_pred = len(s) - i
    denom = n_pred + g_sorted.sum()
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)


def apply_rules(df: pd.DataFrame) -> dict[str, tuple[pd.Series, dict]]:
    """Return {rule: (predictions aligned with df, params)}."""
    words = list(df.word.unique())
    # leave-one-word-out folds hold out the whole lemma: items "<lemma>#<sense>" of the extra sets
    # share usages with complementary labels, so another sense of the same lemma would leak
    group = {w: w.split("#")[0] for w in words}
    out: dict[str, tuple[pd.Series, dict]] = {}

    for rule, fn in UNSUPERVISED.items():
        pred = pd.Series(0, index=df.index)
        for w in words:
            m = df.word == w
            pred[m] = fn(df.loc[m, "score"].to_numpy())
        out[rule] = (pred, {})

    if df.gold.notna().all():
        for rule, col in (("thr", "score"), ("z", "zscore")):
            pred = pd.Series(0, index=df.index)
            thresholds = {}
            for w in words:
                train = [(df.loc[df.word == v, col].to_numpy(), df.loc[df.word == v, "gold"].to_numpy())
                         for v in words if group[v] != group[w]]
                t = best_threshold(train)
                thresholds[w] = t
                m = df.word == w
                pred[m] = (df.loc[m, col] >= t).astype(int)
            out[f"{rule}-lowo"] = (pred, {"thresholds": thresholds})
        pred = pd.Series(0, index=df.index)
        for w in words:
            m = df.word == w
            tr = df.word.map(group) != group[w]
            lr = LogisticRegression().fit(df.loc[tr, ["score"]], df.loc[tr, "gold"].astype(int))
            pred[m] = expected_f1_topk(lr.predict_proba(df.loc[m, ["score"]])[:, 1])
        out["platt-ef1-lowo"] = (pred, {})
        t = best_threshold([(df.loc[df.word == w, "score"].to_numpy(), df.loc[df.word == w, "gold"].to_numpy())
                            for w in words])
        out["thr-oracle"] = ((df.score >= t).astype(int), {"threshold": t})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="xll | e5 | bge | qwen | nli | <base>prop<k> (e.g. xllprop5, e5prop5)")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dev")
    ap.add_argument("--lang", default="SV")
    ap.add_argument("--tag", default="", help="suffix for system names, required for non-dev data (e.g. 'dwug_de')")
    a = ap.parse_args()
    if a.data.resolve() != (ROOT / "data" / "dev").resolve() and not a.tag:
        ap.error("--tag is required for data other than data/dev (results would overwrite the dev ones)")
    suffix = f"_{a.tag}" if a.tag else ""

    ldir = a.data / a.lang
    usages = load_usages(ldir / "usages.jsonl")
    defs = load_definitions(ldir / "definitions.jsonl")
    gold = load_labels(ldir / "subtask2.jsonl") if (ldir / "subtask2.jsonl").exists() else {}

    scores = score_usages(a.method, usages, defs, a.lang)
    df = pd.DataFrame({
        "word": [u.word for u in usages],
        "sentence_id": [u.sentence_id for u in usages],
        "period": [u.period for u in usages],
        "score": scores,
        "gold": [gold.get((u.word, u.sentence_id)) for u in usages],
    })
    df["zscore"] = df.groupby("word").score.transform(lambda s: zscore(s.to_numpy()))

    analysis = ROOT / "results" / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    df.to_csv(analysis / f"s2_scores_{a.method}_{a.lang}.csv", index=False)

    for rule, (pred, params) in apply_rules(df).items():
        save_system(df, pred, f"s2_{a.method}_{rule}{suffix}", a.lang, a.data, params, evaluate=bool(gold))


def save_system(df: pd.DataFrame, pred, system: str, lang: str, data: Path, params: dict | None = None,
                evaluate: bool = True) -> float | None:
    """Write predictions in submission layout; if gold exists, score them and store results/<system>.json."""
    pred = np.asarray(pred, dtype=int)
    pdir = ROOT / "outputs" / system
    write_jsonl([{"word": w, "sentence_id": s, "label": int(p)}
                 for w, s, p in zip(df.word, df.sentence_id, pred)], pdir / f"{lang}_subtask2.jsonl")
    if not evaluate:
        return None
    res = evaluate_dir(pdir, data)
    words = df.word.to_numpy()
    per_word = {w: float(f1_score(df.gold[words == w].astype(int), pred[words == w], zero_division=0))
                for w in df.word.unique()}
    out = {"system": system, "results": res, "per_word": {lang: {"2_f1": per_word}}, "params": params or {}}
    (ROOT / "results" / f"{system}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{system:<32} F1={res[lang]['2_f1']:.4f}")
    return res[lang]["2_f1"]


if __name__ == "__main__":
    main()
