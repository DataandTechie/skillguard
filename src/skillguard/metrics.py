"""Metrics chosen for a dataset where source, origin and label are entangled."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def threshold_at_fpr(y, score, target: float) -> float:
    """Smallest threshold whose false-positive rate on benign rows is at most `target`."""
    benign = np.sort(np.asarray(score)[np.asarray(y) == 0])
    allowed = int(np.floor(target * len(benign)))
    return float(np.nextafter(benign[len(benign) - allowed - 1], np.inf))


def within_source_auc(y, score, source, min_class: int = 10) -> float:
    """Unweighted mean of per-source AUCs, over sources with at least `min_class` rows of each class."""
    d = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score), "src": np.asarray(source)})
    aucs = [roc_auc_score(g.y, g.s) for _, g in d.groupby("src")
            if g.y.sum() >= min_class and (1 - g.y).sum() >= min_class]
    return float(np.mean(aucs)) if aucs else float("nan")


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: average gap between predicted risk and the share that is malicious."""
    y, p = np.asarray(y), np.asarray(p)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean()
                     for k in np.unique(b)))


def confusion(y, flag) -> dict[str, float]:
    y, flag = np.asarray(y).astype(bool), np.asarray(flag).astype(bool)
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    fn, tn = int((~flag & y).sum()), int((~flag & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"), "fnr": 1 - recall,
            "accuracy": (tp + tn) / len(y)}


def summarise(y, p, source, threshold: float, cluster) -> dict[str, float]:
    """`cluster_*` values count each near-copy cluster once, so one repeated skill cannot dominate."""
    y, p, cluster = np.asarray(y), np.asarray(p), np.asarray(cluster)
    w = 1 / pd.Series(cluster).map(pd.Series(cluster).value_counts()).to_numpy()
    flag = p >= threshold
    return {"auc": roc_auc_score(y, p), "within_source_auc": within_source_auc(y, p, source),
            **confusion(y, flag),
            "cluster_auc": roc_auc_score(y, p, sample_weight=w),
            "cluster_recall": float(np.average(flag[y == 1], weights=w[y == 1])),
            "cluster_fpr": float(np.average(flag[y == 0], weights=w[y == 0])),
            "brier": brier_score_loss(y, p), "ece": ece(y, p), "threshold": threshold}


def cluster_bootstrap(y, p, cluster, threshold: float, n: int, seed: int) -> dict[str, list[float]]:
    """95% intervals from resampling whole near-copy clusters rather than single rows."""
    y, p = np.asarray(y), np.asarray(p)
    rows = [np.asarray(i) for i in pd.Series(range(len(y))).groupby(np.asarray(cluster)).apply(list)]
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {"auc": [], "recall": [], "fpr": []}
    for _ in range(n):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        a, b = y[idx], p[idx]
        if a.min() == a.max():
            continue
        out["auc"].append(roc_auc_score(a, b))
        out["recall"].append((b[a == 1] >= threshold).mean())
        out["fpr"].append((b[a == 0] >= threshold).mean())
    return {k: np.percentile(v, [2.5, 97.5]).round(4).tolist() for k, v in out.items()}


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float:
    """Share of alerts that would be real if `prevalence` of all skills were malicious."""
    hits = recall * prevalence
    return hits / (hits + fpr * (1 - prevalence)) if hits else 0.0


def found_at_budget(y, order_score, budget: float) -> float:
    """Share of malicious skills found when a reviewer reads the top `budget` share of the queue."""
    y = np.asarray(y)
    k = int(round(budget * len(y)))
    return float(y[np.argsort(-np.asarray(order_score), kind="stable")][:k].sum() / y.sum())
