"""Turn skill text into interpretable numeric features.

Only the text is used. Source, provenance, family and taxonomy columns are never features: they
are unknown for a new skill and they almost give the label away in this dataset.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import load_config
from .intake import canonicalise, read_text
from .rules import RAW_RULES, RULES

URL = re.compile(r"https?://([\w.-]{1,200})", re.I)
FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
DESC = re.compile(r"^description:\s*(.{0,1000})", re.I | re.M)
WORD = re.compile(r"[a-z]{4,}")


def clip(text: str) -> str:
    """Read limit of the v0.1 baseline. The deployed model reads the whole accepted file instead."""
    return text[: load_config()["text"]["max_chars"]]


def extract(text: str) -> dict[str, float]:
    text = read_text(text).text
    clean = canonicalise(text)
    n = max(len(clean), 1)
    code = "".join(FENCE.findall(clean))
    desc = DESC.search(clean)
    desc_words = set(WORD.findall(desc.group(1).lower())) if desc else set()
    body_words = set(WORD.findall(clean[desc.end():].lower() if desc else clean.lower()))
    out = {f"rule_{k}": np.log1p(len(p.pattern.findall(clean))) for k, p in RULES.items()}
    out |= {f"rule_{k}": np.log1p(len(p.pattern.findall(text))) for k, p in RAW_RULES.items()}
    out |= {
        "non_ascii_share": sum(ord(c) > 127 for c in clean) / n,
        "code_share": len(code) / n,
        "log_length": np.log1p(n),
        "n_domains": np.log1p(len({d.lower() for d in URL.findall(clean)})),
        "n_headings": np.log1p(len(re.findall(r"^#{1,6} ", clean, re.M))),
        # Share of description words that the body actually talks about.
        "description_coverage": len(desc_words & body_words) / len(desc_words) if desc_words else -1.0,
    }
    return out


def feature_frame(texts) -> pd.DataFrame:
    return pd.DataFrame([extract(t) for t in texts]).astype(float)
