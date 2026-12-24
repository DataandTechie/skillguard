# Shortcuts for macOS and Linux. Every target is one plain command that also works on Windows.
.PHONY: all data train evaluate judge notebook gate test lint app api
all:
	python -m skillguard.pipeline
data train evaluate:
	python -m skillguard.pipeline $@
judge:
	python -m skillguard.llm_judge
notebook:
	python notebooks/build_notebook.py
gate:
	python -m skillguard.gate
test:
	python -m pytest -q
lint:
	python -m ruff check src tests app
app:
	python -m streamlit run app/streamlit_app.py
api:
	python -m uvicorn app.api:app
