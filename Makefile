PY := python
DEV := data/dev

.PHONY: baselines paper synthetic clean-paper s1 s2 experiments extra extra-data agents overleaf pooled

# Trivial baselines on the Swedish dev set, scored with the official scorer -> results/*.json
baselines:
	$(PY) -m src.baselines $(DEV) outputs/baselines
	for d in outputs/baselines/*/; do \
		n=$$(basename $$d); \
		$(PY) -m src.evaluate $$d $(DEV) --system "baseline:$$n" -o results/baseline_$$n.json; \
	done

synthetic:
	$(PY) -m src.convert_synthetic data/synthetic_en/generated_sentences data/synthetic_en/task

# Subtask 2 on Swedish dev: scorers x decision rules -> results/s2_*.json, results/analysis/
S2_METHODS := xll e5 bge nli qwen xll+e5 xll+e5+bge \
	xllprop3 xllprop5 xllprop10 xllprop20 xll+e5prop5 xll+e5prop10 \
	xllclu0.2 xllclu0.3 xllclu0.4 xll+e5clu0.2 xll+e5clu0.3 xll+e5clu0.4
s2:
	for m in $(S2_METHODS); do $(PY) -m src.subtask2 --method $$m; done
	$(PY) -m src.s2_rules_analysis --methods $(S2_METHODS)
	$(PY) -m src.s2_calibrate

# Subtask 1: tune on 40 synthetic English words, sweep Swedish dev (analysis), run chosen config
s1:
	$(PY) -m src.subtask1 --data data/synthetic_en/task --lang EN --tag syn --max-words 40 --grid
	$(PY) -m src.subtask1 --data $(DEV) --lang SV --grid
	$(PY) -m src.subtask1 --data $(DEV) --lang SV --algo agglo-average --param 0.4
	$(PY) -m src.subtask1 --data $(DEV) --lang SV --algo agglo-average --param 0.4 --multi
	$(PY) -m src.s1_graph_analysis --theta 0.6

# Extra Subtask-2-style evaluation sets from public sense-annotated data (data/external, see README)
EXTRA_SETS := dwug_de:DE axolotl_fi:FI semcor_en:EN
EXTRA_METHODS := xll e5 bge xll+e5 xllprop5 xllclu0.2 xllclu0.3 xllclu0.4
extra-data:
	$(PY) -m src.convert_extra --source dwug_de
	$(PY) -m src.convert_extra --source axolotl_fi --max-words 40
	$(PY) -m src.convert_extra --source semcor_en --max-words 40
extra: extra-data
	for s in $(EXTRA_SETS); do n=$${s%%:*}; l=$${s##*:}; \
	  for m in $(EXTRA_METHODS); do $(PY) -m src.subtask2 --method $$m --data data/extra/$$n --lang $$l --tag $$n; done; done

# Scorers as agents (label-free aggregation; reads the saved scores, loads no model)
agents:
	$(PY) -m src.s2_agents --agents xll e5 bge nli qwen --prefix ag5
	$(PY) -m src.s2_agents --agents xll e5~bge nli qwen --prefix ag4
	$(PY) -m src.s2_agents --agents xll e5 bge --prefix ag3
	for s in $(EXTRA_SETS); do n=$${s%%:*}; l=$${s##*:}; \
	  $(PY) -m src.s2_agents --agents xll e5 bge --prefix ag3 --data data/extra/$$n --lang $$l --tag $$n; done

# Calibration fitted on all labelled Subtask 2 sets (needs `s2` and `extra`; loads no model)
pooled:
	$(PY) -m src.s2_pooled
	$(PY) -m src.s2_head
	$(PY) -m src.s2_head --sweep

experiments: baselines s2 s1

paper:
	cd paper && Rscript -e 'rmarkdown::render("paper.Rmd")'

# Self-contained LaTeX copy of the rendered paper for Overleaf (overleaf/, overleaf.zip).
# Generated from paper/paper.Rmd: edit the Rmd, not overleaf/, and rerun `make overleaf`.
overleaf: paper
	rm -rf overleaf && mkdir -p overleaf/paper_files/figure-latex
	cp paper/paper.tex overleaf/main.tex
	cp paper/references.bib paper/acl.sty paper/acl_natbib.bst overleaf/
	cp paper/paper_files/figure-latex/*.pdf overleaf/paper_files/figure-latex/
	cd overleaf && latexmk -pdf -quiet main.tex >/dev/null && latexmk -c main.tex >/dev/null && rm -f main.pdf main.bbl
	rm -f overleaf.zip && cd overleaf && zip -qr ../overleaf.zip .

clean-paper:
	rm -f paper/paper.{aux,log,out,bbl,blg,tex,pdf} && rm -rf paper/paper_files
