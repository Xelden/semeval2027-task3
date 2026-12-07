"""Re-apply the Subtask 2 decision rules to scores already saved by src.subtask2.

Reads results/analysis/s2_scores_<method>_<lang>.csv (written by src.subtask2) and writes the
same systems as src.subtask2 would, without loading any model. Use it after changing a rule.

Usage:
    python -m src.s2_rerules --method xll --data data/extra/dwug_de --lang DE --tag dwug_de
"""

import argparse
from pathlib import Path

import pandas as pd

from src.subtask2 import ROOT, apply_rules, save_system


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dev")
    ap.add_argument("--lang", default="SV")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.data.resolve() != (ROOT / "data" / "dev").resolve() and not a.tag:
        ap.error("--tag is required for data other than data/dev")
    suffix = f"_{a.tag}" if a.tag else ""
    df = pd.read_csv(ROOT / "results" / "analysis" / f"s2_scores_{a.method}_{a.lang}.csv",
                     dtype={"word": str, "sentence_id": str, "period": str})
    has_gold = df.gold.notna().all()
    for rule, (pred, params) in apply_rules(df).items():
        save_system(df, pred, f"s2_{a.method}_{rule}{suffix}", a.lang, a.data, params, evaluate=has_gold)


if __name__ == "__main__":
    main()
