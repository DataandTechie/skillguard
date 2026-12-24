"""Combine score, findings and file problems into a review priority. Never an approval or a block."""
from __future__ import annotations

from functools import lru_cache

import yaml

from .config import ROOT
from .intake import ISSUES
from .rules import Finding

LEVELS = {
    "escalate": ("Review first", "Several warning signs. Have someone review this before anyone uses it."),
    "review": ("Needs review", "Something here needs a person to look at it before use."),
    "routine": ("Lower priority", "No strong warning signs found. This is not proof of safety, so still read "
                                  "it before use."),
}
ORDER = {"escalate": 0, "review": 1, "routine": 2}


@lru_cache
def load_policies() -> dict:
    return yaml.safe_load((ROOT / "config" / "policies.yaml").read_text(encoding="utf-8"))


def uncertainty(score: float, threshold: float) -> float:
    """1 when the score sits on the alert level, 0 when it is as far away as it can be."""
    return 1 - abs(score - threshold) / max(threshold, 1 - threshold)


def decide(findings: list[Finding], issues: list[str], score: float | None,
           thresholds: dict[str, float], policy: str) -> dict:
    """`score` is None in rules-only mode."""
    p = load_policies()[policy]
    threshold = thresholds[f"{p['review_fpr']:.2f}"] if score is not None else None
    severities = {f.severity for f in findings}
    alert = score is not None and score >= threshold
    reasons = [ISSUES[i] for i in issues]
    if alert:
        reasons.append("The wording resembles known malicious skills.")
    flagged = [f for f in findings if f.severity in p["review_on"] or f.capability in p["watch"]]
    reasons += list(dict.fromkeys(f"{f.description} (line {f.line})." for f in flagged))[:6]
    if severities & set(p["escalate_on"]) and (alert or score is None) or alert and "serious" in severities:
        level = "escalate"
    elif reasons:
        level = "review"
    else:
        level = "routine"
    title, advice = LEVELS[level]
    unsure = None if score is None else round(uncertainty(score, threshold), 4)
    return {"policy": policy, "level": level, "title": title, "advice": advice, "reasons": reasons,
            "alert_level": threshold, "uncertainty": unsure}


def queue_key(item: dict) -> tuple:
    """Front of the queue first: level, then unreadable files, then score, then uncertainty."""
    d = item["decision"]
    return (ORDER[d["level"]], -len(item["issues"]), -(item["score"] or 0), -(d["uncertainty"] or 0),
            item.get("path", ""))
