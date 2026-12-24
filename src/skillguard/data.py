"""Download the pinned public dataset, verify checksums, and load it as inert text.

Skill text is only ever read as a string. Nothing in this project executes a skill, follows a link
found inside one, or downloads the upstream package archives.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pandas as pd

from .config import PROCESSED, RAW, get_logger, load_config

log = get_logger("data")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_clusters() -> pd.Series:
    """Near-copy cluster per benchmark_id, for resampling and equal weighting."""
    return pd.read_parquet(PROCESSED / "strict_split.parquet").set_index("benchmark_id")["cluster"]


def fetch(url: str, path: Path, expected: str | None = None) -> None:
    if path.exists() and (expected is None or sha256(path) == expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    r = httpx.get(url, follow_redirects=True, timeout=120)
    r.raise_for_status()
    if expected and hashlib.sha256(r.content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {url}")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(path)  # an interrupted download never leaves a broken file behind
    log.info("downloaded %s (%.1f MB)", path.name, len(r.content) / 1e6)


def download() -> None:
    d = load_config()["dataset"]
    for name, digest in d["files"].items():
        fetch(f"{d['base_url']}/{d['revision']}/{name}", RAW / name, digest)


def load_skills() -> pd.DataFrame:
    """One row per skill: id, text, y (1 = malicious), source, group."""
    p = pd.read_parquet(RAW / "primary.parquet")
    df = pd.DataFrame({
        "benchmark_id": p.benchmark_id,
        # Five records are published only in a redacted form.
        "text": p.skill_text.fillna(p.public_skill_text),
        "y": p.label.astype(int),
        "source": p.source_ids.map(lambda s: s[0] if len(s) == 1 else "MULTI"),
        "sources": p.source_ids.map(list),
        # Near-duplicate families are resampled together. Benign rows have no family id.
        "group": p.structural_family_id.fillna(p.benchmark_id),
        "provenance": p.provenance,
        "attacks": p.attack_categories.map(list),
    })
    if df.text.isna().any() or df.benchmark_id.duplicated().any():
        raise ValueError("Unexpected missing text or duplicate ids")
    return df


def load_split(protocol: str) -> pd.Series:
    """Split label per benchmark_id. All are frozen by the dataset's authors except the strict one."""
    if protocol == "source_disjoint_strict":
        s = pd.read_parquet(PROCESSED / "strict_split.parquet")
        return s.set_index("benchmark_id")["split"]
    s = pd.read_parquet(RAW / "splits" / f"{protocol}.parquet")
    return s.set_index("benchmark_id")["split"]


if __name__ == "__main__":
    download()
    log.info("loaded %d skills", len(load_skills()))
