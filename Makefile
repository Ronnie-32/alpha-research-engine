.PHONY: install lint test research audit report all

PYTHON ?= .venv/Scripts/python.exe

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src tests scripts

test:
	$(PYTHON) -m pytest

research:
	$(PYTHON) -u scripts/run_full_research.py

audit:
	$(PYTHON) -u scripts/audit_deliverables.py

report:
	$(PYTHON) -u scripts/build_markdown_report.py
	$(PYTHON) -u scripts/build_word_report.py
	$(PYTHON) -u scripts/build_readme.py
	$(PYTHON) -u scripts/build_resume_templates.py

all: lint test research report audit
