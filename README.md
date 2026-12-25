# SkillGuard

I built SkillGuard to test how well security checks hold up when an AI agent is about to install a third-party skill.

A skill is usually a `SKILL.md` file, sometimes with scripts beside it. SkillGuard gives a reviewer a triage queue, rules, evidence and a small text model. It is not a security guarantee and it never automatically approves or blocks a skill.

## The result that changed the project

My first evaluation looked excellent: a random split produced an AUC of 0.99. That result was too flattering. After removing near-copies and holding out entire sources, the headline score fell to 0.73. On that strict test it caught 49% of malicious skills and sent 19% of harmless ones for review.

That gap is the main point of this project. A detector can learn the way a dataset was collected instead of learning what an attack looks like. The README keeps both the original and audited results because hiding the first number would make the evaluation less useful.

The model is deliberately simple: TF-IDF word and word-pair weights with logistic regression. Rules cover things such as remote code, credentials and hidden content, and provide line-level reasons for a human reviewer.

> Treat every result as a prompt to read the file. This project can miss malicious content and can flag benign content.

## Run the demo

```bash
python -m streamlit run app/streamlit_app.py
```

The trained model is not included in the repository. Run the pipeline first if you want the full demo.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

Python 3.12 or newer is expected. On macOS, LightGBM also needs `brew install libomp`.

## Useful commands

```bash
skillguard scan path/
skillguard scan --rules-only path/
skillguard stress SKILL.md
python -m uvicorn app.api:app
```

The scanner reads the `SKILL.md` text, normalises some evasions and marks oversized, unreadable or uncertain files for review. It does not follow links or read neighbouring scripts.

## What I learned

The evaluation is more interesting than the classifier. Random splits, duplicate content and source imbalance can make a security model look much stronger than it is. I also found that harmless padding and placing content beyond a read limit could defeat an earlier version. The current version reads overlapping windows and treats files beyond its limit as needing review, but it is still a triage tool.

Detailed results are in [docs/RESULTS.md](docs/RESULTS.md), and the walkthrough is in [notebooks/skillguard.ipynb](notebooks/skillguard.ipynb).
