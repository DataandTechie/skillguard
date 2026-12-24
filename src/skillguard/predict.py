"""Assess one skill for human review. Shared by the API, the demo and the command line."""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict
from functools import lru_cache

from .config import MODELS
from .intake import ISSUES, Intake, read_bytes, read_text
from .policy import decide
from .review import preview, risk_cards, timeline
from .rules import scan

DISCLAIMER = ("This tool is experimental security triage. It may miss malicious content and may flag benign "
              "content. Review files manually before use.")


class ModelMissing(RuntimeError):
    pass


def model_available() -> bool:
    return (MODELS / "skillguard.joblib").exists()


@lru_cache
def load_model():
    """Loads the model you trained locally. joblib files can run code, so never load one you were sent."""
    import joblib
    import sklearn

    if not model_available():
        raise ModelMissing("No trained model found. Run `python -m skillguard.pipeline` first.")
    meta = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    if sklearn.__version__ != meta["scikit_learn"]:
        warnings.warn("scikit-learn differs from the training version, so scores may differ. Retrain with "
                      "`python -m skillguard.train`.", stacklevel=2)
    return joblib.load(MODELS / "skillguard.joblib"), meta


def _intake(content: str | bytes | Intake) -> Intake:
    if isinstance(content, Intake):
        return content
    return read_bytes(content) if isinstance(content, bytes) else read_text(content)


def assess(content: str | bytes | Intake, policy: str = "personal", use_model: bool = True) -> dict:
    """Never raises on bad content: unreadable input comes back as "Needs review" with the reason."""
    item = _intake(content)
    findings = scan(item.text) if item.readable else []
    score = weights = passage = None
    thresholds: dict[str, float] = {}
    if use_model and item.readable:
        model, meta = load_model()
        thresholds = meta["thresholds"]
        score = float(model.predict_proba({"text": [item.text]})[0])
        if hasattr(model, "known_words") and model.known_words(item.text) < 5:
            item = Intake(item.text, [*item.issues, "unfamiliar"])
        if hasattr(model, "explain"):
            e = model.explain(item.text)
            weights, passage = e["weights"], {"first_line": e["first_line"], "last_line": e["last_line"]}
    return {
        "score": None if score is None else round(score, 4),
        "decision": decide(findings, item.issues, score, thresholds, policy),
        "issues": [{"code": i, "message": ISSUES[i]} for i in item.issues],
        "findings": [asdict(f) for f in findings],
        "risk_cards": risk_cards(findings) if item.readable else [],
        "requests": preview(item.text) if item.readable else {},
        "timeline": timeline(item.text, findings, weights) if item.readable else [],
        "most_suspicious_passage": passage,
        "disclaimer": DISCLAIMER,
    }
