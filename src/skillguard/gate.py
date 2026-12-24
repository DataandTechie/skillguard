"""Regression gate: a new model may lose at most 3 percentage points on any past evasion test.

    python -m skillguard.gate                  # check the trained model
    python -m skillguard.gate --write          # accept the current results as the new baseline

Uses validation rows, never test rows, so running it often does not wear out the test.
"""
from __future__ import annotations

import argparse
import json
import sys

import joblib

from .config import PROCESSED, ROOT, load_config
from .data import load_skills, load_split
from .stress import benchmark, sample, training_filler

BASELINE_FILE = ROOT / "benchmarks" / "regression_baseline.json"
TOLERANCE = 0.03   # about four skills out of 150, to allow for library-level noise


def compare(current: dict[str, float], baseline: dict[str, float], tolerance: float = TOLERANCE) -> list[str]:
    """Problems found. A test missing from the current run counts as a failure."""
    problems = []
    for key, floor in baseline.items():
        if key not in current:
            problems.append(f"{key}: not tested")
        elif current[key] < floor - tolerance:
            problems.append(f"{key}: {current[key]:.0%} caught, baseline {floor:.0%}")
    return problems


def measure(name: str | None = None) -> tuple[str, dict[str, float]]:
    cfg = load_config()
    store = joblib.load(PROCESSED / "all_models.joblib")
    if name is None:
        name = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))["model"]
    df = load_skills()
    split = df.benchmark_id.map(load_split(cfg["evaluation"]["headline"]))
    rows = sample(df, split, "validation", cfg["evaluation"]["gate_sample"])
    t = benchmark({name: store["models"][name]}, rows, store["thresholds"], training_filler(df, split))
    # Past every limit nothing can be scored. Intake, tested separately, sends those files to review.
    t = t[t.attack != "past_all_limits"]
    return name, dict(zip(t.attack, t.recall.round(4).astype(float), strict=True))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true")
    p.add_argument("--model", help="test another trained candidate by name")
    a = p.parse_args(argv)
    if not (PROCESSED / "all_models.joblib").exists():
        print("Train the model first: python -m skillguard.pipeline", file=sys.stderr)
        return 2
    name, current = measure(a.model)
    if a.write:
        BASELINE_FILE.parent.mkdir(exist_ok=True)
        BASELINE_FILE.write_text(json.dumps({"model": name, "recall": current}, indent=2), encoding="utf-8")
        print(f"Baseline written for {name}.")
        return 0
    base = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    problems = compare(current, base["recall"])
    print(f"{name}: " + ("FAILED" if problems else f"passed {len(base['recall'])} evasion tests"))
    print("\n".join(f"  {x}" for x in problems))
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
