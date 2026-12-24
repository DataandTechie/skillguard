"""Source-shift study: retrain without one collection, or one attack category, then test on it.

    python -m skillguard.shift

The dataset has no author field, so "unseen authors" cannot be tested. Collections stand in for platforms.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .config import REPORTS, get_logger, load_config
from .data import load_clusters, load_skills, load_split
from .intake import read_text
from .metrics import threshold_at_fpr
from .models import BASELINE, DEPLOYABLE, candidates

log = get_logger("shift")


def _measure(job: tuple[str, str]) -> list[dict]:
    kind, held = job
    seed = load_config()["seed"]
    df = load_skills()
    df["text"] = [read_text(t).text for t in df.text]
    df["cluster"] = df.benchmark_id.map(load_clusters())
    if kind == "source":
        # Rows found in several collections are dropped, because they would leak the held-out one.
        out = df.sources.map(lambda s: held in s)
        test, pool = df[df.source == held], df[~out]
    else:
        split = df.benchmark_id.map(load_split("random"))
        out = df.attacks.map(lambda a: held in a)
        # Benign test rows come from the random split, so false alarms here are the easy, same-source kind.
        test = df[(out | (df.y == 0)) & (split == "test")]
        pool = df[~out & (split != "test")]
    pool = pool[~pool.cluster.isin(test.cluster)]  # no near-copy of a test skill may stay
    folds = StratifiedGroupKFold(10, shuffle=True, random_state=seed)
    a, b = next(folds.split(pool, pool.y, pool.cluster))
    fit, val = pool.iloc[a], pool.iloc[b]
    rows = []
    for name in (BASELINE, DEPLOYABLE):
        model = candidates(seed)[name].fit({"text": fit.text.tolist()}, fit.y.to_numpy())
        t = threshold_at_fpr(val.y, model.predict_proba({"text": val.text.tolist()}), 0.05)
        s = model.predict_proba({"text": test.text.tolist()})
        flag, y = s >= t, test.y.to_numpy()
        rows.append({"kind": kind, "held_out": held, "model": name, "n_malicious": int(y.sum()),
                     "n_benign": int((1 - y).sum()), "recall": flag[y == 1].mean() if y.any() else None,
                     "fpr": flag[y == 0].mean() if (y == 0).any() else None,
                     "auc": roc_auc_score(y, s) if min(y.sum(), (1 - y).sum()) >= 10 else None})
    return rows


def main(minimum: int = 30) -> None:
    df = load_skills()
    size = df.groupby("source").size()
    jobs = [("source", s) for s in size[size >= minimum].index if s != "MULTI"]
    test = df[df.benchmark_id.map(load_split("random")) == "test"]
    cats = test.explode("attacks").attacks.value_counts()
    jobs += [("attack category", c) for c in cats[cats >= minimum].index]
    with ProcessPoolExecutor(5) as pool:
        rows = [r for part in pool.map(_measure, jobs) for r in part]
    table = pd.DataFrame(rows).round(4)
    REPORTS.mkdir(exist_ok=True)
    text = table.to_json(orient="records", indent=2)
    (REPORTS / "source_shift.json").write_text(json.dumps(json.loads(text), indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
