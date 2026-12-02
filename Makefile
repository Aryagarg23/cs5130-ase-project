PY ?= .venv/bin/python

.PHONY: all venv test togll rtp figures report slides clean

all: test togll rtp figures report slides

venv:
	python3.12 -m venv .venv
	.venv/bin/pip install -r requirements.txt

test:
	$(PY) -m pytest -q

togll:
	$(PY) -m ase.togll

rtp:
	$(PY) -m ase.rtp

figures:
	$(PY) -m ase.figures

report: figures
	cd report && tectonic -X compile report.tex

slides: figures
	cd slides && tectonic -X compile slides.tex

clean:
	rm -rf .pytest_cache .hypothesis
	find . -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
