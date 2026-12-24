"""Model definitions. All expose fit(data, y) and predict_proba(data) -> P(malicious).

`data` is a dict: text (list[str]), features (DataFrame), embeddings (ndarray).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import clip
from .intake import canonicalise
from .rules import ALL_RULES


class RuleCount:
    """Untrained baseline: how many different kinds of suspicious behaviour are present."""
    needs_features = True
    NOTES = {f"rule_{k}" for k, r in ALL_RULES.items() if r.severity == "note"}

    def fit(self, data, y):
        return self

    def predict_proba(self, data):
        cols = [c for c in data["features"] if c.startswith("rule_") and c not in self.NOTES]
        return (data["features"][cols] > 0).mean(axis=1).to_numpy()


def _text_pipeline(seed: int):
    return make_pipeline(
        TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=60_000, ngram_range=(1, 2)),
        LogisticRegression(alpha=0.1, max_iter=500, class_weight="balanced", random_state=seed),
    )


class TfidfLR:
    """v0.1: one score for the first 20,000 characters. Kept as the baseline that padding defeats."""

    def __init__(self, seed: int):
        self.model = _text_pipeline(seed)

    def fit(self, data, y):
        self.model.fit([clip(t) for t in data["text"]], y)
        return self

    def predict_proba(self, data):
        return self.model.predict_proba([clip(t) for t in data["text"]])[:, 1]


class WindowedTfidf:
    """v0.2: undo disguises, then score overlapping windows and keep the most suspicious one.

    Text added around a payload cannot dilute a window it is not in. Training still uses one row per
    file, because labels describe files: marking every window of a malicious file as malicious would be
    wrong.
    """

    def __init__(self, seed: int, window: int = 2000):
        self.model = _text_pipeline(seed)
        self.window = window

    def fit(self, data, y):
        self.model.fit([clip(canonicalise(t)) for t in data["text"]], y)
        return self

    def windows(self, text: str) -> list[tuple[int, str]]:
        """(start offset, text). The first entry covers the start of the file as a whole."""
        w = self.window
        if len(text) <= w:
            return [(0, text)]
        starts = range(0, len(text) - w // 4, w * 3 // 4)
        return [(0, clip(text)), *((i, text[i : i + w]) for i in starts)]

    def score_windows(self, texts: list[str]) -> list[np.ndarray]:
        parts = [[t for _, t in self.windows(canonicalise(text))] for text in texts]
        # Repeated padding produces identical windows, so score each distinct one once.
        distinct = list(dict.fromkeys(w for p in parts for w in p))
        score = dict(zip(distinct, self.model.predict_proba(distinct)[:, 1], strict=True))
        return [np.array([score[w] for w in p]) for p in parts]

    def predict_proba(self, data):
        return np.array([s.max() for s in self.score_windows(data["text"])])

    def known_words(self, text: str) -> int:
        """How many distinct training words appear. Near zero means the score is only the default."""
        return int(self.model[0].transform([canonicalise(text)]).nnz)

    def explain(self, text: str) -> dict:
        """Most suspicious passage, and how much each of its lines pushed the score up or down.

        A line's weight is the sum of coefficient x TF-IDF value over its words, so the weights describe
        the model's arithmetic. They show association with the training labels, not intent or cause.
        """
        clean = canonicalise(text)
        windows = self.windows(clean)
        scores = self.score_windows([text])[0]
        candidates = range(1, len(windows)) if len(windows) > 1 else [0]
        start, passage = windows[max(candidates, key=lambda i: scores[i])]
        first = clean.count("\n", 0, start) + 1
        vec, lr = self.model[0], self.model[1]
        row = vec.transform([passage])
        value = {i: v * lr.coef_[0][i] for i, v in zip(row.indices, row.data, strict=True)}
        analyse, vocabulary = vec.build_analyzer(), vec.vocabulary_
        found = [[vocabulary[t] for t in analyse(s) if t in vocabulary] for s in passage.split("\n")]
        total = Counter(i for line in found for i in line)
        weights = {first + n: float(sum(value.get(i, 0) / total[i] for i in line))
                   for n, line in enumerate(found) if line}
        return {"first_line": first, "last_line": first + passage.count("\n"), "weights": weights}


class RulesLGBM:
    """Gradient boosting on interpretable features only."""
    needs_features = True

    def __init__(self, seed: int):
        import lightgbm as lgb  # imported here so serving the text model does not need it

        self.model = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
            class_weight="balanced", random_state=seed, n_jobs=4, verbose=-1,
        )

    def fit(self, data, y):
        self.model.fit(data["features"], y)
        return self

    def predict_proba(self, data):
        return self.model.predict_proba(data["features"])[:, 1]


class EmbeddingLR:
    def __init__(self, seed: int):
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=100, max_iter=500, class_weight="balanced", random_state=seed),
        )

    def fit(self, data, y):
        self.model.fit(data["embeddings"], y)
        return self

    def predict_proba(self, data):
        return self.model.predict_proba(data["embeddings"])[:, 1]


class Blend:
    """Plain average of the three trained models. No weights, so nothing extra to overfit."""

    def __init__(self, seed: int):
        self.parts = {"tfidf": TfidfLR(seed), "rules": RulesLGBM(seed), "embed": EmbeddingLR(seed)}

    def fit(self, data, y):
        for m in self.parts.values():
            m.fit(data, y)
        return self

    def predict_proba(self, data):
        return np.mean([m.predict_proba(data) for m in self.parts.values()], axis=0)


BASELINE, DEPLOYABLE = "TF-IDF, whole file (v0.1)", "TF-IDF, windowed (v0.2)"


def candidates(seed: int) -> dict:
    return {
        "Rule count (untrained)": RuleCount(),
        "Rules + LightGBM": RulesLGBM(seed),
        "Embeddings + logistic": EmbeddingLR(seed),
        "Blend of three": Blend(seed),
        BASELINE: TfidfLR(seed),
        DEPLOYABLE: WindowedTfidf(seed),
    }
