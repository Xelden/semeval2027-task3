"""Diagnostics for the graph-based Subtask 1 methods (Swedish dev, needs gold).

Writes results/analysis/s1_graph_SV.csv with one row per word:
  ari_cc_vs_agglo   ARI between correlation clustering (theta) and its starting partition
                    (average linkage at distance 1 - theta)
  pair_disagree     fraction of usage pairs whose co-membership differs between the two
  k_agglo, k_cc     number of clusters of each
  diff_pos          fraction of different-sense gold pairs with positive XL-LEXEME cosine
  diff_median_cos   median cosine of different-sense pairs; same_median_cos for same-sense pairs

Usage:
    python -m src.s1_graph_analysis --theta 0.6
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from src.data import by_word, load_labels, load_usages
from src.subtask1 import correlation_clustering, embed

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dev")
    ap.add_argument("--lang", default="SV")
    ap.add_argument("--theta", type=float, default=0.6)
    a = ap.parse_args()
    usages = load_usages(a.data / a.lang / "usages.jsonl")
    gold = load_labels(a.data / a.lang / "subtask1.jsonl")
    X = embed(usages, a.lang, "")
    pos = {(u.word, u.sentence_id): i for i, u in enumerate(usages)}
    rows = []
    for w, us in by_word(usages).items():
        E = X[[pos[w, u.sentence_id] for u in us]]
        ag = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=1 - a.theta).fit_predict(E)
        cc = correlation_clustering(E, a.theta)
        iu = np.triu_indices(len(us), 1)
        A, C = (ag[:, None] == ag[None])[iu], (cc[:, None] == cc[None])[iu]
        L = [set(gold[(w, u.sentence_id)]) for u in us]
        same = np.array([bool(L[i] & L[j]) for i, j in zip(*iu)])
        S = (E @ E.T)[iu]
        rows.append({"word": w, "ari_cc_vs_agglo": adjusted_rand_score(ag, cc), "pair_disagree": float((A != C).mean()),
                     "k_agglo": len(np.unique(ag)), "k_cc": len(np.unique(cc)),
                     "diff_pos": float((S[~same] > 0).mean()) if (~same).any() else np.nan,
                     "diff_median_cos": float(np.median(S[~same])) if (~same).any() else np.nan,
                     "same_median_cos": float(np.median(S[same]))})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "analysis" / f"s1_graph_{a.lang}.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
