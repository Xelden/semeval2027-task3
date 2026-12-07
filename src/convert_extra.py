"""Build additional Subtask-2-style evaluation sets from public sense-annotated data.

Each item is a (target word, sense definition) pair with every usage of the word labelled 1
if it was annotated with that sense and 0 otherwise, as in Subtask 2. Items are written in
the official task format under data/extra/<name>/<LANG>/{usages,definitions,subtask2}.jsonl;
since a word can yield several items (one per sense), the item key used in the `word`
field is "<lemma>#<sense>" (see src.data.lemma_of).

Selection (same for all sources): usages with a usable target span and an unambiguous
sense label; senses with prevalence in [MIN_PREV, MAX_PREV] and at least MIN_POS positive
usages; at most MAX_USAGES usages per word (random sample) and MAX_ITEMS senses per word.

Sources (downloaded into data/external/, see README):
  dwug_de   DWUG DE Sense (Schlechtweg 2023; Zenodo 14041715, CC BY-ND 4.0): 24 German
            words x 50 usages, 3 annotators per usage, majority label (ties dropped);
            definitions from the DWDS. Sense "andere" (none of the listed) is never a target.
  axolotl_fi AXOLOTL-24 Finnish dev + test gold (Fedorova et al. 2024; GPL-3.0): usages from
            the Dictionary of Old Literary Finnish with gloss and target character span.
  semcor_en SemCor 3.0 (brown1 + brown2) with WordNet 3.0 glosses (NLTK data): English
            usages tagged with WordNet senses; sentences re-assembled from tokens.

Usage:
    python -m src.convert_extra --source dwug_de
"""

import argparse
import csv
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from src.data import write_jsonl

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "extra"
MIN_PREV, MAX_PREV, MIN_POS = 0.05, 0.95, 3
MIN_USAGES, MAX_USAGES, MAX_ITEMS = 30, 300, 3
csv.field_size_limit(10**9)


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


# ------------------------------------------------------------------ sources
# each returns {lemma: [(usage_dict, sense_id)]}, {(lemma, sense_id): definition}
def load_dwug_de():
    base = EXT / "dwug_de_sense" / "dwug_de_sense" / "data"
    data, defs = defaultdict(list), {}
    for wdir in sorted(base.iterdir()):
        w = wdir.name
        senses = {r["identifier_sense"]: r["description_sense"] for r in read_tsv(wdir / "senses.csv")}
        votes = defaultdict(list)
        for r in read_tsv(wdir / "judgments_senses.csv"):
            votes[r["identifier"]].append(r["identifier_sense"])
        for r in read_tsv(wdir / "uses.csv"):
            v = Counter(votes.get(r["identifier"], [])).most_common()
            if not v or (len(v) > 1 and v[0][1] == v[1][1]) or v[0][0] == "None":
                continue  # no annotation or no majority
            s, e = map(int, r["indexes_target_token"].split(":"))
            data[w].append(({"sentence_id": r["identifier"], "text": r["context"], "start": s, "end": e,
                             "year": int(r["date"]), "pos": r["pos"]}, v[0][0]))
        for sid, d in senses.items():
            if d.strip().lower() not in ("andere", ""):
                defs[(w, sid)] = d.strip()
    return data, defs


def load_axolotl_fi():
    base = EXT / "axolotl24" / "finnish"
    data, defs = defaultdict(list), {}
    for f in ("axolotl.dev.fi.tsv", "axolotl.test.fi.gold.tsv"):
        for r in read_tsv(base / f):
            idx = r["indices_target_token"].strip()
            if not re.fullmatch(r"\d+:\d+", idx) or not r["example"].strip():
                continue
            s, e = map(int, idx.split(":"))
            text = r["example"]
            if not (0 <= s < e <= len(text)):
                continue
            while e > s + 1 and text[e - 1] in ",.;:!?)":  # spans sometimes include punctuation
                e -= 1
            if not (0 <= s < e <= len(text)):
                continue
            year = int(r["date"]) if r["date"].isdigit() else 0
            data[r["word"]].append(({"sentence_id": r["usage_id"], "text": r["example"], "start": s, "end": e,
                                     "year": year, "pos": ""}, r["sense_id"]))
            defs[(r["word"], r["sense_id"])] = r["gloss"].strip()
    return data, defs


def load_semcor_en():
    wn = EXT / "semcor" / "wordnet"
    key2off = {}
    for line in open(wn / "index.sense", encoding="utf-8"):
        key, off, *_ = line.split()
        key2off[key] = off
    gloss = {}
    for pos, tag in (("noun", "1"), ("verb", "2"), ("adj", "3"), ("adv", "4")):
        for line in open(wn / f"data.{pos}", encoding="utf-8"):
            if line.startswith(" ") or "|" not in line:
                continue
            g = line.split("|", 1)[1].strip()
            gloss[(tag, line.split()[0])] = g.split('; "')[0].strip()  # drop the example sentences
    data, defs = defaultdict(list), {}
    files = sorted((EXT / "semcor" / "semcor").glob("brown[12]/tagfiles/*.xml"))
    for f in files:
        root = ET.parse(f).getroot()
        for s in root.iter("s"):
            toks, spans, pos = [], [], 0
            for el in s:
                t = (el.text or "").replace("_", " ")
                toks.append(t)
                spans.append((el, pos, pos + len(t)))
                pos += len(t) + 1
            text = " ".join(toks)
            for el, a, b in spans:
                if el.tag != "wf" or el.get("cmd") != "done" or not el.get("lexsn") or ";" in el.get("wnsn", ""):
                    continue
                lemma, lexsn = el.get("lemma"), el.get("lexsn")
                if ";" in lexsn:
                    continue
                key = f"{lemma}%{lexsn}"
                off = key2off.get(key)
                if off is None:
                    continue
                ptag = lexsn.split(":")[0].replace("5", "3")  # satellite adjectives -> adj
                w = f"{lemma}.{ptag}"  # lemma + POS (1 noun, 2 verb, 3 adj, 4 adv)
                data[w].append(({"sentence_id": f"{f.stem}.{s.get('snum')}.{a}", "text": text, "start": a, "end": b,
                                 "year": 1961, "pos": el.get("pos", "")}, key))
                defs[(w, key)] = gloss[(ptag, off)]
    return data, defs


SOURCES = {"dwug_de": ("DE", load_dwug_de), "axolotl_fi": ("FI", load_axolotl_fi), "semcor_en": ("EN", load_semcor_en)}


def build(name: str, max_words: int | None, seed: int = 0) -> None:
    lang, loader = SOURCES[name]
    data, defs = loader()
    rng = random.Random(seed)
    usages, definitions, labels = [], [], []
    lemmas = sorted(data)
    rng.shuffle(lemmas)
    n_words = 0
    for w in lemmas:
        uses = data[w]
        if len(uses) > MAX_USAGES:
            uses = rng.sample(uses, MAX_USAGES)
        if len(uses) < MIN_USAGES:
            continue
        c = Counter(s for _, s in uses)
        ok = [s for s, k in c.items() if (w, s) in defs and k >= MIN_POS and MIN_PREV <= k / len(uses) <= MAX_PREV]
        if not ok:
            continue
        ok = sorted(ok)
        rng.shuffle(ok)
        for s in ok[:MAX_ITEMS]:
            item = f"{w}#{s}"
            definitions.append({"word": item, "definition": defs[(w, s)]})
            for u, us in uses:
                usages.append({"word": item, **u, "period_label": str(u["year"])})
                labels.append({"word": item, "sentence_id": u["sentence_id"], "label": int(us == s)})
        n_words += 1
        if max_words and n_words >= max_words:
            break
    d = OUT / name / lang
    write_jsonl(usages, d / "usages.jsonl")
    write_jsonl(definitions, d / "definitions.jsonl")
    write_jsonl(labels, d / "subtask2.jsonl")
    prev = Counter()
    pos = defaultdict(int)
    for r in labels:
        prev[r["word"]] += 1
        pos[r["word"]] += r["label"]
    p = sorted(pos[k] / prev[k] for k in prev)
    print(f"{name}: {n_words} words, {len(definitions)} items, {len(usages)} usage rows; "
          f"prevalence min/median/max {p[0]:.2f}/{p[len(p) // 2]:.2f}/{p[-1]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=list(SOURCES), required=True)
    ap.add_argument("--max-words", type=int, default=None)
    a = ap.parse_args()
    build(a.source, a.max_words)


if __name__ == "__main__":
    main()
