"""Thin wrapper around the official scorer (external/semeval2027-task3).

Expects a predictions folder with {LANG}_subtask1.jsonl and/or {LANG}_subtask2.jsonl
and a gold folder with {LANG}/subtask1.jsonl and {LANG}/subtask2.jsonl.

Usage:
    python -m src.evaluate PRED_DIR GOLD_DIR [-o results.json] [--system NAME]
"""

import argparse
import json
import math
import sys
from pathlib import Path

OFFICIAL = Path(__file__).resolve().parent.parent / "external" / "semeval2027-task3"
sys.path.insert(0, str(OFFICIAL))

from evaluation import evaluate_subtask1, evaluate_subtask2  # noqa: E402

LANGS = ["EN", "SV", "IT", "ES", "NL", "RU", "DE", "FI"]  # DE, FI: extra evaluation sets only


def evaluate_dir(pred_dir: Path, gold_dir: Path) -> dict:
    res: dict = {}
    for lang in LANGS:
        p1, g1 = pred_dir / f"{lang}_subtask1.jsonl", gold_dir / lang / "subtask1.jsonl"
        if p1.exists() and g1.exists():
            s1a, s1b = evaluate_subtask1(g1, p1)
            res.setdefault(lang, {})
            res[lang]["1a_precision"] = s1a["precision"]
            res[lang]["1a_recall"] = s1a["recall"]
            res[lang]["1a_fcubed"] = s1a["fcubed"]
            res[lang]["1b_spearman"] = s1b
        p2, g2 = pred_dir / f"{lang}_subtask2.jsonl", gold_dir / lang / "subtask2.jsonl"
        if p2.exists() and g2.exists():
            res.setdefault(lang, {})["2_f1"] = evaluate_subtask2(g2, p2)
    return res


def _clean(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir", type=Path)
    ap.add_argument("gold_dir", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--system", default=None, help="system name stored in the output")
    a = ap.parse_args()

    res = evaluate_dir(a.pred_dir, a.gold_dir)
    for lang, scores in res.items():
        print(lang, "  ".join(f"{k}={v:.4f}" for k, v in scores.items()))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        out = {
            "system": a.system or a.pred_dir.name,
            "results": {lg: {k: _clean(v) for k, v in s.items()} for lg, s in res.items()},
        }
        a.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
