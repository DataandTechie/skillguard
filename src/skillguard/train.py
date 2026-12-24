"""Train every candidate under every protocol and choose the deployed model.

    python -m skillguard.train

Model choice, alert levels and the regression baseline use validation rows only. Test rows are scored
once and saved for evaluate.py.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

from .config import MODELS, PROCESSED, ROOT, get_logger, load_config
from .data import load_skills, load_split
from .features import feature_frame
from .intake import read_text
from .metrics import threshold_at_fpr, within_source_auc
from .models import BASELINE, DEPLOYABLE, candidates
from .stress import benchmark, sample, training_filler

log = get_logger("train")
FPRS = (0.05, 0.10, 0.20)


def _code_version() -> str:
    """Changes whenever feature code changes, so a stale cache is never used."""
    here = ROOT / "src" / "skillguard"
    text = "".join((here / f).read_text(encoding="utf-8") for f in ("features.py", "rules.py", "intake.py"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def build_features() -> pd.DataFrame:
    path = PROCESSED / f"features-{_code_version()}.parquet"
    if not path.exists():
        df = load_skills()
        with ProcessPoolExecutor(4) as pool:
            parts = list(pool.map(feature_frame, [c.tolist() for c in np.array_split(df.text, 16)]))
        x = pd.concat(parts, ignore_index=True)
        x.insert(0, "benchmark_id", df.benchmark_id.to_numpy())
        x.to_parquet(path, index=False)
    return pd.read_parquet(path)


def load_inputs():
    df = load_skills()
    feats = build_features()
    emb = np.load(PROCESSED / "embeddings.npz")
    if not (feats.benchmark_id.eq(df.benchmark_id).all() and (emb["ids"] == df.benchmark_id).all()):
        raise ValueError("Cached features are not aligned with the dataset")
    df["text"] = [read_text(t).text for t in df.text]
    return df, feats.drop(columns="benchmark_id"), emb["x"]


def run_protocol(protocol: str) -> pd.DataFrame:
    cfg = load_config()
    df, feats, emb = load_inputs()
    split = df.benchmark_id.map(load_split(protocol))
    parts = {s: (split == s).to_numpy() for s in ("train", "validation", "test")}
    data = {s: {"text": df.text[m].tolist(), "features": feats[m], "embeddings": emb[m]}
            for s, m in parts.items()}
    out, fitted = [], {}
    for name, model in candidates(cfg["seed"]).items():
        fitted[name] = model.fit(data["train"], df.y[parts["train"]].to_numpy())
        for s in ("validation", "test"):
            d = df.loc[parts[s], ["benchmark_id", "y", "source", "group"]]
            out.append(d.assign(protocol=protocol, model=name, split=s, score=model.predict_proba(data[s])))
    pred = pd.concat(out)
    if protocol == cfg["evaluation"]["headline"]:
        export(fitted, pred, df, split)
    log.info("%s done", protocol)
    return pred


def levels(val: pd.DataFrame) -> dict[str, float]:
    return {f"{f:.2f}": threshold_at_fpr(val.y, val.score, f) for f in FPRS}


def export(fitted: dict, pred: pd.DataFrame, df: pd.DataFrame, split: pd.Series) -> None:
    """Rule fixed in advance: among models within 0.02 of the best validation within-source AUC, deploy
    the one that keeps the most malicious validation skills flagged under disguise."""
    cfg = load_config()
    val = {n: g for n, g in pred[pred.split == "validation"].groupby("model")}
    table = {n: {"auc": float(roc_auc_score(g.y, g.score)),
                 "within_source_auc": within_source_auc(g.y, g.score, g.source)} for n, g in val.items()}
    thresholds = {n: levels(g) for n, g in val.items()}
    best = max(t["within_source_auc"] for t in table.values())
    finalists = {n: fitted[n] for n, t in table.items() if t["within_source_auc"] >= best - 0.02}
    rows = sample(df, split, "validation", cfg["evaluation"]["gate_sample"])
    evasion = benchmark(finalists, rows, thresholds, training_filler(df, split))
    evasion = evasion[~evasion.attack.isin(["none", "past_all_limits"])]
    kept = evasion.groupby("model").recall.mean()
    for n, r in kept.items():
        table[n]["mean_recall_under_disguise"] = float(r)
    chosen = str(kept.idxmax())
    meta = {
        "model": chosen, "version": "0.2.0", "thresholds": thresholds[chosen],
        "trained_on": f"{cfg['evaluation']['headline']}/train", "n_train": int((split == "train").sum()),
        "selection_rule": export.__doc__, "validation": table, "seed": cfg["seed"],
        "dataset_revision": cfg["dataset"]["revision"], "scikit_learn": sklearn.__version__,
    }
    MODELS.mkdir(exist_ok=True)
    joblib.dump(fitted[chosen], MODELS / "skillguard.joblib", compress=3)
    joblib.dump({"models": {n: fitted[n] for n in fitted if n in
                            (BASELINE, DEPLOYABLE, "Rules + LightGBM", "Rule count (untrained)")},
                 "thresholds": thresholds}, PROCESSED / "all_models.joblib", compress=1)
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("deploying %s", chosen)


def main() -> None:
    build_features()
    with ProcessPoolExecutor(4) as pool:
        preds = list(pool.map(run_protocol, load_config()["evaluation"]["protocols"]))
    pd.concat(preds).to_parquet(PROCESSED / "predictions.parquet", index=False)


if __name__ == "__main__":
    main()
