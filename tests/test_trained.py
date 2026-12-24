"""Checks on the real dataset and the trained model. Skipped until `python -m skillguard.pipeline` has run."""
import json
from pathlib import Path

import pytest

from skillguard.config import MODELS, PROCESSED, RAW, REPORTS, load_config
from skillguard.predict import assess, load_model

ready = (RAW / "primary.parquet").exists() and (MODELS / "skillguard.joblib").exists()
pytestmark = pytest.mark.skipif(not ready, reason="pipeline has not been run")
EXAMPLES = Path(__file__).parents[1] / "app" / "examples"


@pytest.fixture(scope="module")
def df():
    from skillguard.data import load_skills
    return load_skills()


def test_checksums():
    from skillguard.data import sha256
    for name, digest in load_config()["dataset"]["files"].items():
        assert sha256(RAW / name) == digest


def test_strict_split_shares_no_source_family_or_near_copy(df):
    from skillguard.data import load_split
    from skillguard.dedup import similar_pairs
    from skillguard.intake import canonicalise, read_text
    cfg = load_config()
    s = df.benchmark_id.map(load_split("source_disjoint_strict"))
    test, fit = (s == "test").to_numpy(), s.isin(["train", "validation"]).to_numpy()
    assert not set(df.source[test]) & set(df.source[fit])
    assert not set(df.group[test]) & set(df.group[fit])
    texts = [canonicalise(read_text(t).text)[: cfg["text"]["max_chars"]] for t in df.text]
    assert similar_pairs(texts, cfg["dedup"]["cosine"])[test][:, fit].nnz == 0


def test_strict_split_keeps_every_test_row(df):
    from skillguard.data import load_split
    a, b = load_split("source_disjoint"), load_split("source_disjoint_strict")
    assert set(a[a == "test"].index) == set(b[b == "test"].index)


def test_served_model_is_the_evaluated_one(df):
    """Scoring held-out rows with the served file must reproduce the published predictions."""
    import pandas as pd
    p = pd.read_parquet(PROCESSED / "predictions.parquet")
    m = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    model, meta = load_model()
    assert meta["model"] == m["deployed_model"]
    p = p[(p.protocol == m["headline_protocol"]) & (p.split == "test") & (p.model == m["deployed_model"])]
    rows = p.sample(40, random_state=0)
    text = df.set_index("benchmark_id").text
    scores = [assess(text[i])["score"] for i in rows.benchmark_id]
    assert scores == pytest.approx(rows.score.tolist(), abs=1e-3)


def test_examples_are_ordered():
    bad, good = (assess((EXAMPLES / n / "SKILL.md").read_bytes()) for n in ("suspicious", "benign"))
    assert bad["score"] > good["score"] and bad["decision"]["level"] == "escalate"
