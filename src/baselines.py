"""Trivial baselines, written in the official submission layout.

Usage:
    python -m src.baselines DATA_DIR OUT_ROOT
    (DATA_DIR contains {LANG}/usages.jsonl; writes OUT_ROOT/<baseline>/{LANG}_subtaskN.jsonl)
"""

import random
import sys
from pathlib import Path

from src.data import load_usages, write_jsonl

S1 = {
    # one sense per word: constant distribution -> JSD=0 everywhere (Spearman undefined)
    "one_cluster": lambda i, u, r: [0],
    "singletons": lambda i, u, r: [i],
    "random4": lambda i, u, r: [r.randrange(4)],
    # one cluster per period: maximal change between every pair of periods
    "period_cluster": lambda i, u, r: [int(u.period[:4])],
}
S2 = {
    "all_one": lambda i, u, r: 1,
    "random": lambda i, u, r: r.randrange(2),
}


def main() -> None:
    data_dir, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    for lang_dir in sorted(p for p in data_dir.iterdir() if (p / "usages.jsonl").exists()):
        lang = lang_dir.name
        usages = load_usages(lang_dir / "usages.jsonl")
        for name, fn in S1.items():
            r = random.Random(0)
            rows = [{"word": u.word, "sentence_id": u.sentence_id, "label": fn(i, u, r)} for i, u in enumerate(usages)]
            write_jsonl(rows, out_root / f"s1_{name}" / f"{lang}_subtask1.jsonl")
        for name, fn in S2.items():
            r = random.Random(0)
            rows = [{"word": u.word, "sentence_id": u.sentence_id, "label": fn(i, u, r)} for i, u in enumerate(usages)]
            write_jsonl(rows, out_root / f"s2_{name}" / f"{lang}_subtask2.jsonl")


if __name__ == "__main__":
    main()
