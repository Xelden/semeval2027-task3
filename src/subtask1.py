"""Subtask 1: diachronic word sense induction by clustering XL-LEXEME usage embeddings.

For each target word, all its usages (pooled across periods) are embedded with
XL-LEXEME and clustered; every usage receives exactly one cluster id. Subtask 1b
scores are then derived by the official scorer from the per-period cluster
distributions.

Clustering algorithms (cosine geometry on L2-normalised embeddings):
  agglo-<linkage>  agglomerative clustering cut at a cosine-distance threshold
  ap               affinity propagation (damping 0.9, preference = median similarity * p)
  spectral-sil     spectral clustering of the cosine-similarity graph (negative similarities set to
                   0), k in 2..10 chosen per word by the silhouette on cosine distances
                   (Schlechtweg et al. 2025); the word is left as a single cluster if the best
                   silhouette is below p
  cc               correlation clustering (as used for the gold word usage graphs): edge weight
                   cos - p, partition maximising within-cluster weight, by greedy local search
                   from the agglomerative (average linkage, distance 1 - p) partition

Usage:
    python -m src.subtask1 --data data/dev --lang SV --grid          # sweep, write CSV
    python -m src.subtask1 --data data/dev --lang SV --algo agglo-average --param 0.6
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AffinityPropagation, AgglomerativeClustering, SpectralClustering
from sklearn.metrics import silhouette_score

from src.data import by_word, load_usages, write_jsonl
from src.encoders import XLLexeme, cached
from src.evaluate import evaluate_dir

ROOT = Path(__file__).resolve().parent.parent

GRID = {
    "agglo-average": [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8],
    "agglo-complete": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
    "ap": [-4.0, -2.0, -1.0, 0.0, 0.5, 1.0],
    "spectral-sil": [0.0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5],
    "cc": [0.45, 0.5, 0.55, 0.6, 0.65, 0.7],
}
K_MAX = 10
_spectral_cache: dict = {}


def spectral_candidates(X: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """(silhouette, labels) for k = 2..K_MAX spectral clusterings; cached per matrix."""
    key = (X.shape, hash(X.tobytes()))
    if key not in _spectral_cache:
        S = X @ X.T
        A = np.clip(S, 0, None)
        D = np.clip(1 - S, 0, None)
        np.fill_diagonal(D, 0)
        out = []
        for k in range(2, min(K_MAX, len(X) - 1) + 1):
            lab = SpectralClustering(k, affinity="precomputed", random_state=0,
                                     assign_labels="cluster_qr").fit_predict(A)
            if len(np.unique(lab)) < 2:
                continue
            out.append((float(silhouette_score(D, lab, metric="precomputed")), lab))
        _spectral_cache[key] = out
    return _spectral_cache[key]


def correlation_clustering(X: np.ndarray, theta: float, sweeps: int = 50) -> np.ndarray:
    """Greedy local search for correlation clustering with weights W = cos - theta: repeatedly
    move each node to the cluster (or a new singleton) with the largest total weight to it."""
    W = X @ X.T - theta
    np.fill_diagonal(W, 0)
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=1 - theta).fit_predict(X)
    rng = np.random.default_rng(0)
    for _ in range(sweeps):
        moved = 0
        for i in rng.permutation(len(X)):
            ids = np.unique(lab)
            gain = np.array([W[i, lab == c].sum() for c in ids])
            best = ids[int(np.argmax(gain))] if gain.max() > 0 else lab.max() + 1
            if gain.max() <= 0 and (lab == lab[i]).sum() == 1:
                best = lab[i]  # already a singleton
            if best != lab[i]:
                lab[i] = best
                moved += 1
        if not moved:
            break
    return np.unique(lab, return_inverse=True)[1]


def embed(usages, lang: str, tag: str) -> np.ndarray:
    keys = [f"{u.word}|{u.sentence_id}" for u in usages]
    enc = None

    def run():
        nonlocal enc
        enc = enc or XLLexeme()
        return enc.encode([(u.text, u.start, u.end) for u in usages])

    return cached(f"xll-usage-{tag}{lang}", keys, run)


def cluster(X: np.ndarray, algo: str, param: float) -> np.ndarray:
    if len(X) < 2:
        return np.zeros(len(X), dtype=int)
    if algo.startswith("agglo-"):
        return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage=algo.split("-")[1],
                                       distance_threshold=param).fit_predict(X)
    if algo == "ap":
        S = X @ X.T
        pref = np.median(S) * param
        ap = AffinityPropagation(affinity="precomputed", damping=0.9, preference=pref,
                                 max_iter=1000, random_state=0).fit(S)
        lab = ap.labels_
        return np.zeros(len(X), dtype=int) if (lab < 0).all() else lab
    if algo == "spectral-sil":
        cands = spectral_candidates(X) if len(X) >= 4 else []
        if not cands:
            return np.zeros(len(X), dtype=int)
        sil, lab = max(cands, key=lambda c: (c[0], -len(np.unique(c[1]))))
        return lab if sil >= param else np.zeros(len(X), dtype=int)
    if algo == "cc":
        return correlation_clustering(X, param)
    raise ValueError(algo)


def add_secondary(X: np.ndarray, lab: np.ndarray, delta: float, min_size: int = 5) -> list[list[int]]:
    """Multi-sense assignment: besides its own cluster, a usage also receives the most
    similar other cluster (centroid cosine) if that similarity is within `delta` of the
    similarity to its own centroid. Only clusters with >= min_size members qualify."""
    ids, counts = np.unique(lab, return_counts=True)
    C = np.stack([X[lab == c].mean(0) for c in ids])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    S = X @ C.T
    col = {c: j for j, c in enumerate(ids)}
    out = []
    for i, c in enumerate(lab):
        own = S[i, col[c]]
        cand = [(S[i, j], ids[j]) for j in range(len(ids)) if ids[j] != c and counts[j] >= min_size]
        best = max(cand, default=None)
        labels = [int(c)]
        if best is not None and best[0] >= own - delta:
            labels.append(int(best[1]))
        out.append(labels)
    return out


def predict(groups: dict, E: dict[str, np.ndarray], algo: str, param: float,
            delta: float | dict[str, float] | None = None) -> list[dict]:
    rows = []
    for w, us in groups.items():
        lab = cluster(E[w], algo, param)
        d = delta.get(w) if isinstance(delta, dict) else delta
        labels = [[int(l)] for l in lab] if d is None else add_secondary(E[w], lab, d)
        rows += [{"word": w, "sentence_id": u.sentence_id, "label": l} for u, l in zip(us, labels)]
    return rows


DELTAS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]


def per_word_bcubed(preds: list[dict], gold_path: Path) -> dict[str, float]:
    from evaluation import compute_bcubed  # official scorer (path set in src.evaluate)

    gold = {f"{r['word']};{r['sentence_id']}": r["label"]
            for r in map(json.loads, open(gold_path, encoding="utf-8"))}
    pred = {f"{r['word']};{r['sentence_id']}": r["label"] for r in preds}
    out = {}
    for w in {k.split(";", 1)[0] for k in gold}:
        g = {k: v for k, v in gold.items() if k.startswith(w + ";")}
        out[w] = compute_bcubed(g, {k: pred[k] for k in g}, "")["fcubed"]
    return out


def multi_sense_sweep(groups, E, algo, param, lang, gold_dir) -> None:
    """Sweep delta on the dev set; report every delta and a leave-one-word-out choice."""
    rows, pw = [], {}
    for d in [None, *DELTAS]:
        preds = predict(groups, E, algo, param, d)
        pdir = ROOT / "outputs" / f"s1_xll_{algo}_{param:g}_multi{d}"
        write_jsonl(preds, pdir / f"{lang}_subtask1.jsonl")
        res = evaluate_dir(pdir, gold_dir)[lang]
        pw[d] = per_word_bcubed(preds, gold_dir / lang / "subtask1.jsonl")
        multi = float(np.mean([len(r["label"]) > 1 for r in preds]))
        rows.append({"delta": d, **res, "multi_rate": multi})
        print(f"delta={d}  B3={res['1a_fcubed']:.4f} rho={res['1b_spearman']:.4f} multi={multi:.3f}")
    out = ROOT / "results" / "analysis" / f"s1_multi_xll_{lang}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)

    words = list(groups)
    chosen = {}
    for w in words:  # choose delta on the other words
        cands = [None, *DELTAS]
        chosen[w] = max(cands, key=lambda d: np.mean([pw[d][v] for v in words if v != w]))
    system = f"s1_xll_{algo}_{param:g}_multi-lowo"
    pdir = ROOT / "outputs" / system
    write_jsonl(predict(groups, E, algo, param, chosen), pdir / f"{lang}_subtask1.jsonl")
    res = evaluate_dir(pdir, gold_dir)[lang]
    print(f"{system}  B3={res['1a_fcubed']:.4f} rho={res['1b_spearman']:.4f} chosen={chosen}")
    (ROOT / "results" / f"{system}.json").write_text(json.dumps(
        {"system": system, "results": {lang: res}, "params": {"algo": algo, "param": param, "delta": chosen}},
        indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dev")
    ap.add_argument("--lang", default="SV")
    ap.add_argument("--tag", default="", help="cache/system tag, e.g. 'syn' for synthetic data")
    ap.add_argument("--max-words", type=int, default=None)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--algo", default="agglo-average")
    ap.add_argument("--param", type=float, default=0.6)
    ap.add_argument("--multi", action="store_true", help="sweep multi-sense delta (needs multi-label gold)")
    a = ap.parse_args()

    usages = load_usages(a.data / a.lang / "usages.jsonl")
    groups = by_word(usages)
    if a.max_words:
        keep = sorted(groups)[: a.max_words] if a.max_words >= len(groups) else \
            sorted(np.random.default_rng(0).choice(sorted(groups), a.max_words, replace=False))
        groups = {w: groups[w] for w in keep}
    # keep file order so the embedding cache is shared with src.subtask2
    flat = [u for u in usages if u.word in groups]
    X = embed(flat, a.lang, a.tag)
    pos = {(u.word, u.sentence_id): i for i, u in enumerate(flat)}
    E = {w: X[[pos[w, u.sentence_id] for u in us]] for w, us in groups.items()}

    # restrict gold to the selected words so the official scorer sees matching sets
    gold_dir = a.data
    if a.max_words:
        gold_dir = ROOT / "outputs" / f"gold-{a.tag}{a.lang}-{a.max_words}"
        g = [json.loads(l) for l in open(a.data / a.lang / "subtask1.jsonl", encoding="utf-8")]
        write_jsonl([r for r in g if r["word"] in groups], gold_dir / a.lang / "subtask1.jsonl")

    if a.multi:
        multi_sense_sweep(groups, E, a.algo, a.param, a.lang, gold_dir)
        return

    configs = [(al, p) for al, ps in GRID.items() for p in ps] if a.grid else [(a.algo, a.param)]
    rows = []
    for algo, param in configs:
        system = f"s1_xll_{algo}_{param:g}" + (f"_{a.tag}" if a.tag else "")
        pdir = ROOT / "outputs" / system
        preds = predict(groups, E, algo, param)
        write_jsonl(preds, pdir / f"{a.lang}_subtask1.jsonl")
        res = evaluate_dir(pdir, gold_dir)[a.lang]
        n_clusters = pd.DataFrame(preds).assign(l=lambda d: d.label.str[0]).groupby("word").l.nunique()
        rows.append({"algo": algo, "param": param, **res, "mean_clusters": n_clusters.mean()})
        print(f"{system:<36} B3={res['1a_fcubed']:.4f} rho={res['1b_spearman']:.4f} k={n_clusters.mean():.1f}")
        if not a.grid:
            out = {"system": system, "results": {a.lang: res}, "params": {"algo": algo, "param": param}}
            (ROOT / "results" / f"{system}.json").write_text(json.dumps(out, indent=2))

    if a.grid:
        out = ROOT / "results" / "analysis" / f"s1_grid_xll_{a.tag}{a.lang}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
