"""Convert the Zenodo synthetic English dataset (Saponara et al., 2026) to the task format.

Each year (1810, 1830, ..., 1990) becomes one period. Sense ids are mapped to integers
per lemma. Writes OUT/EN/usages.jsonl and OUT/EN/subtask1.jsonl (gold). There are no
sense definitions, so no Subtask 2 gold is produced.

Usage:
    python -m src.convert_synthetic data/synthetic_en/generated_sentences data/synthetic_en/task [--max-words N] [--seed S]
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from src.data import write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-words", type=int, default=None, help="random subset of lemmas")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    files = sorted(a.src.glob("*_senses/*.jsonl"))
    if a.max_words:
        files = sorted(random.Random(a.seed).sample(files, a.max_words))

    usages, gold = [], []
    for f in files:
        sense_ids: dict[str, int] = {}
        with open(f, encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                r = json.loads(line)
                sid = hashlib.md5(f"{r['lemma']}|{n}|{r['text']}".encode()).hexdigest()[:12]
                label = sense_ids.setdefault(r["sense_id"], len(sense_ids))
                period = str(r["year"])
                usages.append({
                    "word": r["lemma"], "sentence_id": sid, "text": r["text"], "pos": r["pos"],
                    "period_label": period, "start": r["start"], "end": r["end"], "year": str(r["year"]),
                })
                gold.append({"word": r["lemma"], "period_label": period, "sentence_id": sid, "label": [label]})

    write_jsonl(usages, a.out / "EN" / "usages.jsonl")
    write_jsonl(gold, a.out / "EN" / "subtask1.jsonl")
    print(f"{len(files)} lemmas, {len(usages)} usages -> {a.out / 'EN'}")


if __name__ == "__main__":
    main()
