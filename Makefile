PYTHON ?= python
TECTONIC ?= tectonic

.PHONY: all data classical cnn analyze notebooks report slides demo check clean

all: data classical cnn analyze notebooks report slides

data:
	$(PYTHON) scripts/01_prepare_data.py
	$(PYTHON) scripts/make_dot_examples.py

classical:
	$(PYTHON) scripts/02_train_classical.py

cnn:
	$(PYTHON) scripts/03_train_cnn.py --epochs 30 --seeds 42 123 2026

analyze:
	$(PYTHON) scripts/04_analyze.py

notebooks:
	$(PYTHON) scripts/build_notebooks.py

report:
	cd report && $(TECTONIC) report.tex

slides:
	cd presentation && $(TECTONIC) slides.tex

demo:
	$(PYTHON) -m streamlit run app/app.py

check:
	$(PYTHON) scripts/check.py

clean:
	rm -rf results/figures/*.png results/figures/*.pdf
	rm -rf results/tables/*.tex
	rm -f results/*.json results/*.npz
