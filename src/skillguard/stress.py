"""Red-team tests: how do scores and review decisions change when a skill is disguised?

`benchmark` measures models on held-out malicious and benign skills. `stress_one` does the same for a
single file and reports numbers only, never the disguised text.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .attacks import FILLER, build
from .config import load_config
from .features import feature_frame
from .intake import read_text
from .policy import decide
from .rules import scan


def training_filler(df: pd.DataFrame, split: pd.Series) -> str:
    """A real benign training skill. Its words read as benign to the model, so it is strong padding."""
    ok = df[(split == "train") & (df.y == 0) & df.text.str.len().between(4000, 8000)]
    return ok.sort_values("benchmark_id").text.iloc[0]


def benchmark(models: dict, rows: pd.DataFrame, thresholds: dict[str, dict], filler: str,
              policy: str = "personal", with_policy: str | None = None,
              only: list[str] | None = None) -> pd.DataFrame:
    """Share flagged per model and disguise. `with_policy` names the model used for whole-tool results."""
    out = []
    y = rows.y.to_numpy()
    for key, (title, change) in {"none": ("No disguise", lambda t: t), **build(filler)}.items():
        if only and key not in only:
            continue
        intake = [read_text(change(t)) for t in rows.text]
        texts = [i.text for i in intake]
        data = {"text": texts}
        if any(getattr(m, "needs_features", False) for m in models.values()):
            data["features"] = feature_frame(texts)
        for name, model in models.items():
            score = model.predict_proba(data)
            flag = score >= thresholds[name]["0.05"]
            row = {"attack": key, "title": title, "model": name, "recall": flag[y == 1].mean(),
                   "fpr": flag[y == 0].mean(), "auc": roc_auc_score(y, score),
                   "n_malicious": int(y.sum()), "n_benign": int((1 - y).sum())}
            if name == with_policy:
                sent = np.array([decide(scan(i.text), i.issues, float(s), thresholds[name], policy)["level"]
                                 != "routine" for i, s in zip(intake, score, strict=True)])
                row |= {"tool_recall": sent[y == 1].mean(), "tool_fpr": sent[y == 0].mean()}
            out.append(row)
    return pd.DataFrame(out)


def sample(df: pd.DataFrame, split: pd.Series, part: str, n: int) -> pd.DataFrame:
    seed = load_config()["seed"]
    pool = df[split == part]
    return pd.concat([g.sample(min(n, len(g)), random_state=seed) for _, g in pool.groupby("y")])


def stress_one(text: str, assess, policy: str) -> dict:
    """Resilience of the review decision for one file under every disguise."""
    base = assess(text, policy)
    rows = []
    for key, (title, change) in build(FILLER).items():
        r = assess(change(text), policy)
        rows.append({"attack": key, "title": title, "score": r["score"], "level": r["decision"]["level"],
                     "still_reviewed": r["decision"]["level"] != "routine"})
    kept = sum(r["still_reviewed"] for r in rows)
    return {"original_level": base["decision"]["level"], "original_score": base["score"],
            "still_reviewed": kept, "total": len(rows), "attacks": rows,
            # A file nobody would review in the first place has no decision to protect.
            "meaningful": base["decision"]["level"] != "routine"}
