"""Loading and writing utilities for SemEval-2027 Task 3 files."""

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Usage:
    word: str
    sentence_id: str
    text: str
    start: int
    end: int
    year: int
    period: str
    pos: str

    @property
    def target(self) -> str:
        return self.text[self.start : self.end]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_usages(path: str | Path) -> list[Usage]:
    return [
        Usage(
            word=r["word"],
            sentence_id=r["sentence_id"],
            text=r["text"],
            start=int(r["start"]),
            end=int(r["end"]),
            year=int(r["year"]),
            period=r["period_label"],
            pos=r.get("pos", ""),
        )
        for r in read_jsonl(path)
    ]


def clean_definition(text: str) -> str:
    """NFC-normalise and drop soft hyphens (U+00AD), present in some dictionary glosses."""
    return unicodedata.normalize("NFC", text).replace("\u00ad", "")


def load_definitions(path: str | Path) -> dict[str, str]:
    return {r["word"]: clean_definition(r["definition"]) for r in read_jsonl(path)}


def lemma_of(word: str) -> str:
    """Display form of a target-word key. Extra evaluation sets (src.convert_extra) use keys
    '<lemma>[.<pos>]#<sense>' so that one word can yield several items."""
    return re.sub(r"\.\d$", "", word.split("#")[0])


def by_word(usages: list[Usage]) -> dict[str, list[Usage]]:
    groups: dict[str, list[Usage]] = defaultdict(list)
    for u in usages:
        groups[u.word].append(u)
    return dict(groups)


def load_labels(path: str | Path) -> dict[tuple[str, str], object]:
    """Map (word, sentence_id) -> label (list[int] for subtask 1, int for subtask 2)."""
    return {(r["word"], r["sentence_id"]): r["label"] for r in read_jsonl(path)}
