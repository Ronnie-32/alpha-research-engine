.PHONY: install lint test research-us research-cn notebooks report all

PYTHON ?= .venv/Scripts/python.exe

install:
	$(PYTHON) -m pip install -e ".[dev,notebooks]"

lint:
	$(PYTHON) -m ruff check src tests scripts

test:
	$(PYTHON) -m pytest

research-us:
	$(PYTHON) -u scripts/run_full_research.py

research-cn:
	$(PYTHON) -u scripts/run_china_a_share.py

notebooks:
	$(PYTHON) -u scripts/run_notebooks.py

report:
	$(PYTHON) -u scripts/build_word_report.py

all: lint test research-us research-cn notebooks report
