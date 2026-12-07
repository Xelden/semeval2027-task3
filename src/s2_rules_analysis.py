"""Analysis of Subtask 2 decision rules on stored scores (results/analysis/s2_scores_*.csv).

Writes
  results/analysis/s2_kde_bw_SV.csv    mean F1 of kde-valley for bandwidth multipliers of Scott's rule
  results/analysis/s2_ceiling_SV.csv   per-word F1 ceiling (best threshold chosen per word on gold),
                                       i.e. the F1 a perfect decision rule could reach with these scores

Usage:
    python -m src.s2_rules_analysis --methods xll xllprop5 xllclu0.3 ...
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.subtask2 import kde_valley

ROOT = Path(__file__).resolve().parent.parent
BWS = [0.5, 0.75, 1.0, 1.5, 2.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--lang", default="SV")
    a = ap.parse_args()
    adir = ROOT / "results" / "analysis"
    bw_rows, ceil_rows = [], []
    for m in a.methods:
        df = pd.read_csv(adir / f"s2_scores_{m}_{a.lang}.csv")
        groups = [(w, g.score.to_numpy(), g.gold.astype(int).to_numpy()) for w, g in df.groupby("word")]
        for bw in BWS:
            f = np.mean([f1_score(y, kde_valley(s, bw), zero_division=0) for _, s, y in groups])
            bw_rows.append({"method": m, "bw": bw, "f1": f})
        for w, s, y in groups:
            best = max(f1_score(y, (s >= t).astype(int), zero_division=0) for t in np.unique(s))
            ceil_rows.append({"method": m, "word": w, "prevalence": y.mean(), "f1_ceiling": best})
    pd.DataFrame(bw_rows).to_csv(adir / f"s2_kde_bw_{a.lang}.csv", index=False)
    pd.DataFrame(ceil_rows).to_csv(adir / f"s2_ceiling_{a.lang}.csv", index=False)
    print(pd.DataFrame(bw_rows).pivot(index="method", columns="bw", values="f1").round(3))
    print(pd.DataFrame(ceil_rows).groupby("method").f1_ceiling.mean().round(3))


if __name__ == "__main__":
    main()
