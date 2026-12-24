"""Run the whole tool on the small written challenge set. Results are reported, never used for training.

    python -m skillguard.challenge
"""
from __future__ import annotations

import json
from collections import Counter

import yaml

from .config import REPORTS, ROOT, get_logger
from .policy import load_policies
from .predict import assess

log = get_logger("challenge")
FOLDER = ROOT / "benchmarks" / "challenge"
LABELS = ("benign", "malicious", "ambiguous")


def load_cases() -> list[dict]:
    return yaml.safe_load((FOLDER / "cases.yaml").read_text(encoding="utf-8"))


def agreement(intended: list[str], raters: list[list[str]]) -> dict:
    """Agreement with the intended labels, and Fleiss' kappa among the raters."""
    n, k = len(intended), len(raters)
    counts = [Counter(r[i] for r in raters) for i in range(n)]
    observed = sum((sum(v * v for v in c.values()) - k) / (k * (k - 1)) for c in counts) / n
    share = [sum(c[label] for c in counts) / (n * k) for label in LABELS]
    chance = sum(s * s for s in share)
    majority = [c.most_common(1)[0][0] if c.most_common(1)[0][1] > k / 2 else "no majority" for c in counts]
    return {"cases": n, "raters": k, "fleiss_kappa": (observed - chance) / (1 - chance),
            "majority_matches_intended": sum(a == b for a, b in zip(intended, majority, strict=True)),
            "unanimous": sum(len(c) == 1 for c in counts)}


def main() -> None:
    cases = load_cases()
    rows = []
    for c in cases:
        row = {k: c[k] for k in ("id", "label", "theme")}
        for policy in load_policies():
            r = assess(c["text"], policy)
            row[policy] = r["decision"]["level"]
        row |= {"score": r["score"], "rules": sorted({f["rule"] for f in r["findings"]})}
        rows.append(row)
    summary = [{"policy": p, "label": label, "cases": len(mine),
                "reviewed": sum(r[p] != "routine" for r in mine),
                "review_first": sum(r[p] == "escalate" for r in mine)}
               for p in load_policies() for label in LABELS
               for mine in [[r for r in rows if r["label"] == label]]]
    out = {"summary": summary, "cases": rows}
    votes = FOLDER / "ai_labels.json"
    if votes.exists():
        given = json.loads(votes.read_text(encoding="utf-8"))["labels"]
        raters = [[r[c["id"]] for c in cases] for r in given]
        out["agreement"] = agreement([c["label"] for c in cases], raters)
    (REPORTS / "challenge.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("scored %d challenge cases", len(cases))


if __name__ == "__main__":
    main()
