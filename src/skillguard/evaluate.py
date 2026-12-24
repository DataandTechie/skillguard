"""Score the saved predictions, run the stress test and policies, and draw every figure.

    python -m skillguard.evaluate
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .attacks import build
from .config import FIGURES, MODELS, PROCESSED, REPORTS, get_logger, load_config
from .data import load_clusters, load_skills, load_split
from .intake import read_text
from .metrics import (
    cluster_bootstrap,
    confusion,
    found_at_budget,
    precision_at_prevalence,
    summarise,
    threshold_at_fpr,
)
from .models import BASELINE
from .policy import decide, load_policies
from .rules import scan
from .stress import benchmark, sample, training_filler

log = get_logger("evaluate")
NAMES = {"random": "Random split", "m_structural_disjoint": "Unseen near-copy families",
         "source_disjoint": "Unseen sources, near-copies left in",
         "source_disjoint_strict": "Unseen sources, strict"}
BLUE, ORANGE, GREY = "#2a6fbb", "#d9722e", "#8a8f98"


def known_group_auc(df: pd.DataFrame, protocol: str, column: str) -> float:
    """AUC of a 'model' that reads no text and only knows one column, such as the source."""
    split = df.benchmark_id.map(load_split(protocol))
    train, test = df[split == "train"], df[split == "test"]
    rate = test[column].map(train.groupby(column).y.mean()).fillna(train.y.mean())
    return float(roc_auc_score(test.y, rate))


def _score_group(g: pd.DataFrame) -> dict:
    cfg = load_config()
    val, test = g[g.split == "validation"], g[g.split == "test"]
    t = threshold_at_fpr(val.y, val.score, 0.05)
    ci = cluster_bootstrap(test.y, test.score, test.cluster, t, cfg["evaluation"]["bootstrap"], cfg["seed"])
    return {"protocol": g.protocol.iloc[0], "model": g.model.iloc[0],
            **summarise(test.y, test.score, test.source, t, test.cluster),
            **{f"{k}_ci": v for k, v in ci.items()},
            "source_auc": {s: roc_auc_score(d.y, d.score) for s, d in test.groupby("source")
                           if 0 < d.y.sum() < len(d)}}


def score_table(pred: pd.DataFrame, df: pd.DataFrame, pool: ProcessPoolExecutor) -> pd.DataFrame:
    groups = [g for _, g in pred.groupby(["protocol", "model"], sort=False)]
    table = pd.DataFrame(pool.map(_score_group, groups))
    for column in ("source", "provenance"):
        known = {p: known_group_auc(df, p, column) for p in table.protocol.unique()}
        table["source_only_auc" if column == "source" else "origin_only_auc"] = table.protocol.map(known)
    return table


def by_source(g: pd.DataFrame, threshold: float, df: pd.DataFrame) -> list[dict]:
    length = df.set_index("benchmark_id").text.str.len()
    rows = []
    for s, d in g.groupby("source"):
        both = 0 < d.y.sum() < len(d)
        by_length = roc_auc_score(d.y, d.benchmark_id.map(length)) if both else None
        c = confusion(d.y, d.score >= threshold)
        rows.append({"source": s, "malicious": int(d.y.sum()), "benign": int((1 - d.y).sum()),
                     "auc": roc_auc_score(d.y, d.score) if both else None,
                     "recall": c["recall"], "fpr": c["fpr"] if (d.y == 0).any() else None,
                     "precision": c["precision"] if both else None,
                     # Either direction counts, because this only asks whether length separates the classes.
                     "length_only_auc": max(by_length, 1 - by_length) if both else None})
    return rows


def local_calibration(g: pd.DataFrame, sizes=(20, 50), draws: int = 200) -> list[dict]:
    """Reset the alert level with a few trusted skills from one marketplace, separately per source."""
    rng = np.random.default_rng(load_config()["seed"])
    rows = []
    for source, d in g.groupby("source"):
        good, bad = d.score[d.y == 0].to_numpy(), d.score[d.y == 1].to_numpy()
        if min(len(good), len(bad)) < 20:
            continue
        for size in sizes:
            fpr, recall = [], []
            for _ in range(draws):
                order = rng.permutation(len(good))
                t = threshold_at_fpr(np.zeros(size), good[order[:size]], 0.05)
                fpr.append((good[order[size:]] >= t).mean())
                recall.append((bad >= t).mean())
            rows.append({"source": source, "trusted_skills": size, "malicious": len(bad),
                         "fpr": float(np.mean(fpr)), "fpr_range": np.percentile(fpr, [2.5, 97.5]).tolist(),
                         "recall": float(np.mean(recall)),
                         "recall_range": np.percentile(recall, [2.5, 97.5]).tolist()})
    return rows


def policy_table(g: pd.DataFrame, df: pd.DataFrame, thresholds: dict) -> list[dict]:
    """Whole-tool behaviour: score, rules and file problems together, under each policy."""
    text = df.set_index("benchmark_id").text
    items = [read_text(text[i]) for i in g.benchmark_id]
    found = [scan(i.text) for i in items]
    y = g.y.to_numpy()
    rows = []
    for name in load_policies():
        level = np.array([decide(f, i.issues, float(s), thresholds, name)["level"]
                          for f, i, s in zip(found, items, g.score, strict=True)])
        rows.append({"policy": name,
                     "malicious_reviewed": (level[y == 1] != "routine").mean(),
                     "benign_reviewed": (level[y == 0] != "routine").mean(),
                     "malicious_first": (level[y == 1] == "escalate").mean(),
                     "benign_first": (level[y == 0] == "escalate").mean()})
    return rows


def rule_rates(df: pd.DataFrame, split: pd.Series) -> dict:
    test = df[split == "test"]
    hit = np.array([bool(scan(read_text(t).text)) for t in test.text])
    return {"malicious_with_finding": float(hit[test.y == 1].mean()),
            "benign_with_finding": float(hit[test.y == 0].mean()),
            "by_source": [{"source": s, "malicious": float(hit[(test.source == s) & (test.y == 1)].mean()),
                           "benign": float(hit[(test.source == s) & (test.y == 0)].mean())}
                          for s, d in test.groupby("source") if 0 < d.y.sum() < len(d)]}


def compare_llm(df: pd.DataFrame, models: dict) -> dict | None:
    """Every method on the same sampled test skills, all reading the same first characters."""
    path = REPORTS / "llm_scores.csv"
    if not path.exists():
        return None
    cfg, clusters = load_config(), load_clusters()
    llm = pd.read_csv(path)
    if len(llm) != 4 * cfg["llm_judge"]["n_per_class"]:
        log.warning("LLM run is incomplete, so it is left out")
        return None
    limit = cfg["llm_judge"]["max_chars"]
    ids = llm.benchmark_id.unique()
    s = df[df.benchmark_id.isin(ids)].set_index("benchmark_id").loc[ids]
    texts = [read_text(t).text[:limit] for t in s.text]
    scores = {n: models[n].predict_proba({"text": texts}) for n in models if "TF-IDF" in n}
    for mode, g in llm.groupby("mode"):
        scores[f"LLM, {mode}"] = g.set_index("benchmark_id").score.reindex(ids).fillna(0.5).to_numpy()
    rows = []
    for name, p in scores.items():
        ci = cluster_bootstrap(s.y, p, clusters[ids], 0.5, cfg["evaluation"]["bootstrap"], cfg["seed"])
        rows.append({"model": name, "auc": roc_auc_score(s.y, p), "auc_ci": ci["auc"],
                     "scored_zero": int((np.asarray(p) == 0).sum())})
    return {"n": len(ids), "max_chars": limit, "llm": str(llm.llm.iloc[0]), "rows": rows}


def _save(fig, name: str) -> None:
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=150)
    plt.close(fig)


def _percent(axis) -> None:
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def figures(table: pd.DataFrame, pred: pd.DataFrame, df: pd.DataFrame, stress: pd.DataFrame,
            terms: pd.DataFrame, best: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    head = load_config()["evaluation"]["headline"]
    b = table[table.model == best].set_index("protocol").loc[list(NAMES)]
    g = pred[(pred.protocol == head) & (pred.split == "test") & (pred.model == best)]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(b))
    err = np.abs(np.array(b.auc_ci.tolist()).T - b.auc.to_numpy())
    ax.bar(x - 0.19, b.auc, 0.36, yerr=err, color=[GREY] * 3 + [BLUE], capsize=4)
    ax.bar(x + 0.19, b.source_only_auc, 0.36, color="#d8dade")
    for i, (a, s) in enumerate(zip(b.auc, b.source_only_auc, strict=True)):
        ax.text(i - 0.19, 0.515, f"{a:.2f}", ha="center", color="white", weight="bold")
        ax.text(i + 0.19, 0.515, f"{s:.2f}", ha="center", color="#333")
    ax.set(xticks=x, xticklabels=[n.replace(", ", ",\n") for n in NAMES.values()], ylim=(0.5, 1.02),
           ylabel="ROC-AUC (0.5 = chance)",
           title="The stricter the test, the lower the score\n"
                 "Dark bars: deployed method. Pale bars: knows only the source, reads no text")
    _save(fig, "generalisation_gap")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    c = df.groupby(["source", "y"]).size().unstack(fill_value=0)
    c = c.loc[c.sum(axis=1).sort_values().index]
    ax.barh(c.index, c[1], color=ORANGE, label="Malicious")
    ax.barh(c.index, c[0], left=c[1], color=BLUE, label="Benign")
    ax.set(xlabel="Skills", title="Most sources hold only one class")
    ax.legend(frameon=False)
    _save(fig, "source_label_mix")

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for m, colour, note in [(best, BLUE, "deployed"), (BASELINE, ORANGE, "previous version"),
                            ("Rule count (untrained)", GREY, "comparison only")]:
        d = pred[(pred.protocol == head) & (pred.split == "test") & (pred.model == m)]
        f, t, _ = roc_curve(d.y, d.score)
        ax.plot(f, t, color=colour, lw=2, label=f"{m}, {note} ({roc_auc_score(d.y, d.score):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="#ccc", lw=1)
    ax.set(xlabel="Benign skills wrongly flagged", ylabel="Malicious skills caught",
           title="Unseen sources, strict test")
    _percent(ax.xaxis)
    _percent(ax.yaxis)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "roc_unseen_sources")

    r = b.loc[head]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    m = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    share = m / m.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:.0f}\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.55 else "#222", fontsize=12)
    ax.set(xticks=[0, 1], xticklabels=["Not flagged", "Flagged"], yticks=[0, 1],
           yticklabels=["Benign", "Malicious"], title="Deployed model, strict test")
    _save(fig, "confusion_matrix")

    fig, ax = plt.subplots(figsize=(5.2, 5))
    cut = pd.cut(g.score, np.linspace(0, 1, 9), include_lowest=True)
    k = g.groupby(cut, observed=True).agg(p=("score", "mean"), y=("y", "mean"), n=("y", "size"))
    k = k[k.n >= 15]
    ax.plot(k.p, k.y, "o-", color=BLUE)
    ax.plot([0, 1], [0, 1], "--", color="#bbb", lw=1)
    ax.set(xlabel="Score", ylabel="Share actually malicious", ylim=(0, 1), xlim=(0, 1),
           title=f"Deployed model calibration\n(this test set is {g.y.mean():.0%} malicious)")
    _percent(ax.xaxis)
    _percent(ax.yaxis)
    _save(fig, "calibration")

    p = stress.pivot(index="title", columns="model", values="recall")
    p = p.loc[stress[stress.model == best].sort_values("recall").title]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    y = np.arange(len(p))
    ax.barh(y + 0.19, p[best], 0.36, color=BLUE, label=f"{best}, deployed")
    ax.barh(y - 0.19, p[BASELINE], 0.36, color=ORANGE, label=f"{BASELINE}, previous version")
    ax.set(yticks=y, yticklabels=p.index, xlabel="Malicious skills still flagged", xlim=(0, 1),
           title="Detection under common disguises")
    _percent(ax.xaxis)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.11), ncol=2)
    _save(fig, "stress_test")

    fig, ax = plt.subplots(figsize=(6, 4.6))
    grid = np.linspace(0, 1, 41)
    for s, colour in {"SRC011": ORANGE, "SRC012": BLUE}.items():
        d = g[g.source == s]
        ax.plot(grid, [found_at_budget(d.y, d.score, q) for q in grid], color=colour, lw=2,
                label=f"{s} ({int(d.y.sum())} of {len(d)} malicious)")
    ax.plot([0, 1], [0, 1], "--", color="#bbb", lw=1, label="Random order")
    ax.set(xlabel="Share of the queue reviewed", ylabel="Malicious skills found",
           title="Reviewing in score order, by unseen source")
    _percent(ax.xaxis)
    _percent(ax.yaxis)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "review_budget")

    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    ax.barh(terms.term, terms.weight, color=[ORANGE if v > 0 else BLUE for v in terms.weight])
    ax.set(xlabel="Weight (orange: towards malicious, blue: towards benign)",
           title="Strongest words in the deployed model\n(associations in the training data, not causes)")
    _save(fig, "top_terms")


def top_terms(model, k: int = 12) -> pd.DataFrame:
    vec, lr = model.model[0], model.model[1]
    w = pd.DataFrame({"term": vec.get_feature_names_out(), "weight": lr.coef_[0]}).sort_values("weight")
    return pd.concat([w.head(k), w.tail(k)])


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    cfg = load_config()
    df, clusters = load_skills(), load_clusters()
    pred = pd.read_parquet(PROCESSED / "predictions.parquet")
    pred["cluster"] = pred.benchmark_id.map(clusters)
    meta = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    store = joblib.load(PROCESSED / "all_models.joblib")
    best, head = meta["model"], cfg["evaluation"]["headline"]
    split = df.benchmark_id.map(load_split(head))
    g = pred[(pred.protocol == head) & (pred.split == "test") & (pred.model == best)]

    rows = sample(df, split, "test", cfg["evaluation"]["stress_sample"])
    pair = {n: store["models"][n] for n in (best, BASELINE)}
    filler = training_filler(df, split)
    with ProcessPoolExecutor(5) as pool:
        jobs = [pool.submit(benchmark, pair, rows, store["thresholds"], filler, with_policy=best, only=[k])
                for k in ["none", *build()]]
        table = score_table(pred, df, pool)
        stress = pd.concat([j.result() for j in jobs], ignore_index=True)
    terms = top_terms(store["models"][best])
    figures(table, pred, df, stress, terms, best)

    r = table[(table.protocol == head) & (table.model == best)].iloc[0]
    test = df[split == "test"]
    out = {
        "deployed_model": best, "headline_protocol": head, "threshold": meta["thresholds"]["0.05"],
        "split_sizes": split.value_counts().to_dict(),
        "test_malicious_share": float(test.y.mean()),
        "always_malicious_accuracy": float(test.y.mean()),
        "results": table.to_dict("records"),
        "per_source": by_source(g, r.threshold, df),
        "precision_by_prevalence": [
            {"prevalence": p, "precision": precision_at_prevalence(r.recall, r.fpr, p)}
            for p in (0.01, 0.05, 0.10, 0.50)],
        "review_budget": [{"source": s, "budget": q, "found": found_at_budget(d.y, d.score, q)}
                          for s, d in g.groupby("source") if 0 < d.y.sum() < len(d) for q in (0.1, 0.2, 0.5)],
        "policies": policy_table(g, df, meta["thresholds"]),
        "local_calibration": local_calibration(g),
        "rule_rates": rule_rates(df, split),
        "stress": stress.to_dict("records"),
        "llm_comparison": compare_llm(df, {n: store["models"][n] for n in (best, BASELINE)}),
        "origin_of_malicious": df[df.y == 1].provenance.value_counts().to_dict(),
        "origin_of_malicious_test": test[test.y == 1].provenance.value_counts().to_dict(),
        "origin_of_benign": df[df.y == 0].provenance.value_counts().to_dict(),
        "top_terms": terms.to_dict("records"),
    }
    text = pd.Series([out]).to_json(orient="values", double_precision=4)
    (REPORTS / "metrics.json").write_text(json.dumps(json.loads(text)[0], indent=2), encoding="utf-8")
    log.info("wrote metrics.json and figures")


if __name__ == "__main__":
    main()
