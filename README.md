# SemEval-2027 Task 3 — Semantic Change Across Multiple Time Periods

Participation in [SemEval-2027 Task 3](https://www.changeiskey.org/event/2027-semeval/)
(Codabench [17510](https://www.codabench.org/competitions/17510/)).

## Layout

| Path | Contents |
|---|---|
| `data/sample`, `data/dev/SV` | Official sample and Swedish development data (dev has gold) |
| `data/synthetic_en` | Synthetic English data (Zenodo 21703081); `task/EN` is the converted version (`make synthetic`) |
| `data/external/` | Public sense-annotated resources (downloaded, not modified; see below) |
| `data/extra/<set>/<LANG>/` | Subtask-2-style evaluation sets built from them (`make extra-data`); item keys are `<lemma>[.<pos>]#<sense>` |
| `external/semeval2027-task3` | Official scorer (git clone) |
| `external/acl-style-files` | ACL LaTeX style (copied into `paper/`) |
| `src/` | Data loading, baselines, evaluation wrapper, submission packing; `subtask1.py`, `subtask2.py` (scorers + decision rules), `s2_rules_analysis.py` (KDE bandwidth sweep, per-word F1 ceiling), `s2_calibrate.py` (feature-based LR and prevalence estimation, LOWO), `s1_graph_analysis.py` (diagnostics for graph clustering) |
| `outputs/<system>/` | Predictions in submission layout: `{LANG}_subtask1.jsonl`, `{LANG}_subtask2.jsonl` |
| `results/*.json` | Scores per system (read by the paper) |
| `paper/` | RMarkdown paper (ACL template) |

## Workflow

```sh
nix develop                     # or direnv: Python deps + R + pandoc + LaTeX

make baselines                  # trivial baselines on dev, official scorer -> results/
make extra                      # build the extra Subtask 2 sets and run the main scorers on them (~1 h)
make s2 s1                      # all experiments reported in the paper (CPU; ~2.5 h, Qwen3 alone ~40 min; embeddings cached in outputs/cache)
python -m src.evaluate outputs/<system> data/dev --system <name> -o results/<name>.json
python -m src.submit outputs/<system> submission.zip   # zip for Codabench
make paper                      # -> paper/paper.pdf
```

## Notes on the official scorer

- 1a: extended BCubed (`bcubed` package), per word, macro-averaged. The scorer calls
  `bcubed.precision(gold, pred)`, so its reported *precision* and *recall* are swapped
  with respect to the usual definition; F is unaffected.
- 1b: JS **distance** (sqrt of divergence, base 2) between consecutive periods, using
  only pairs where both periods have >= 10 gold usages; one Spearman over all
  (word, period-pair) items of a language. Constant predictions (e.g. one cluster)
  give an undefined rho.
- 2: binary F1 of the positive class per word, macro-averaged over words.

## Extra evaluation data (Subtask 2)

Downloaded into `data/external/` (each in its own directory; data only, no code is run from them):

| Set | Source | License | Download |
|---|---|---|---|
| `dwug_de` | DWUG DE Sense v1.0.1 (Schlechtweg 2023), 24 German words, 3 annotators/usage, DWDS senses | CC BY-ND 4.0 | `https://zenodo.org/api/records/14041715/files/dwug_de_sense.zip/content` |
| `axolotl_fi` | AXOLOTL-24 Finnish dev + test gold (Fedorova et al. 2024), Dictionary of Old Literary Finnish glosses | GPL-3.0 (repository) | `https://github.com/ltgoslo/axolotl24_shared_task/tree/main/data/finnish` |
| `semcor_en` | SemCor 3.0 `brown1`+`brown2` and WordNet 3.0 (NLTK data packages) | WordNet license | `https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{semcor,wordnet}.zip` |

Not used: AXOLOTL-24 Russian (6–9 usages per word, no target spans), DWUG ES (pairwise judgments only, no sense labels).
CC BY-ND: the derived sets in `data/extra/` are for internal evaluation only and must not be redistributed.
