"""Find near-copies across the dataset and build a split that none of them cross.

Collections borrow from each other, so holding out whole collections still leaves near-copies of test
skills in training. The strict split removes a training row when it is close to any validation or test
row, and a validation row when it is close to any test row. Test rows are never changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import PROCESSED, get_logger, load_config
from .data import load_skills, load_split
from .intake import canonicalise, read_text

log = get_logger("dedup")
STRICT = "source_disjoint_strict"


def similar_pairs(texts: list[str], threshold: float, block: int = 500) -> sparse.csr_matrix:
    """Boolean matrix of rows whose word-level TF-IDF cosine is at least `threshold`."""
    x = TfidfVectorizer(sublinear_tf=True, min_df=2, dtype=np.float32).fit_transform(texts)
    parts = []
    for i in range(0, x.shape[0], block):
        s = (x[i : i + block] @ x.T).tocsr()
        s.data = (s.data >= threshold).astype(np.float32)
        s.eliminate_zeros()
        parts.append(s)
    return sparse.vstack(parts).tocsr().astype(bool)


def strict_split(split: np.ndarray, near: sparse.csr_matrix, family: np.ndarray) -> np.ndarray:
    """`family` holds the dataset's own family ids, which also may not cross a boundary."""
    out = split.astype(object).copy()

    def close_to(mask: np.ndarray) -> np.ndarray:
        return np.asarray(near[:, mask].sum(axis=1)).ravel().astype(bool) | np.isin(family, family[mask])

    out[(split == "validation") & close_to(split == "test")] = "removed"
    out[(split == "train") & close_to((split == "test") | (split == "validation"))] = "removed"
    return out


def main() -> None:
    cfg = load_config()
    df = load_skills()
    texts = [canonicalise(read_text(t).text)[: cfg["text"]["max_chars"]] for t in df.text]
    near = similar_pairs(texts, cfg["dedup"]["cosine"])
    split = df.benchmark_id.map(load_split("source_disjoint")).to_numpy()
    strict = strict_split(split, near, df.group.to_numpy())
    # Clusters combine text similarity with the dataset's family ids. Used for resampling only.
    codes = pd.factorize(df.group)[0]
    link = sparse.csr_matrix((np.ones(len(df)), (np.arange(len(df)), codes)))
    _, cluster = connected_components(near + (link @ link.T).astype(bool), directed=False)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"benchmark_id": df.benchmark_id, "split": strict, "cluster": cluster}).to_parquet(
        PROCESSED / "strict_split.parquet", index=False)
    log.info("strict split: %s", pd.Series(strict).value_counts().to_dict())
    log.info("clusters: %d, largest %d", cluster.max() + 1, np.bincount(cluster).max())


if __name__ == "__main__":
    main()
