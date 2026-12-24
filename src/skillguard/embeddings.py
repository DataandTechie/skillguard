"""Sentence embeddings from a small open transformer (MiniLM), run locally with ONNX Runtime."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .config import MODELS, PROCESSED, get_logger, load_config
from .data import fetch, load_skills

log = get_logger("embeddings")


@lru_cache
def _model() -> tuple[ort.InferenceSession, Tokenizer]:
    e = load_config()["embedding"]
    for name, digest in e["files"].items():
        fetch(f"{e['base_url']}/{e['revision']}/{name}", MODELS / "minilm" / name, digest)
    tok = Tokenizer.from_file(str(MODELS / "minilm" / "tokenizer.json"))
    tok.enable_truncation(256)
    tok.enable_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    path = str(MODELS / "minilm" / "onnx" / "model.onnx")
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"]), tok


def chunks(text: str) -> list[str]:
    """Evenly spaced windows, so a payload late in a long file can still be seen."""
    e = load_config()["embedding"]
    text = text[: load_config()["text"]["max_chars"]] or " "
    parts = [text[i : i + e["chunk_chars"]] for i in range(0, len(text), e["chunk_chars"])]
    if len(parts) > e["max_chunks"]:
        idx = np.linspace(0, len(parts) - 1, e["max_chunks"]).round().astype(int)
        parts = [parts[i] for i in idx]
    return parts


def _encode(batch: list[str]) -> np.ndarray:
    session, tok = _model()
    enc = tok.encode_batch(batch)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    out = session.run(None, {"input_ids": ids, "attention_mask": mask,
                             "token_type_ids": np.zeros_like(ids)})[0]
    m = mask[..., None]
    v = (out * m).sum(1) / m.sum(1)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def embed(texts: list[str], batch: int = 64) -> np.ndarray:
    """Mean and max pooling over the chunks of each skill (768 numbers)."""
    parts = [chunks(t) for t in texts]
    flat = [c for p in parts for c in p]
    order = np.argsort([len(c) for c in flat])  # similar lengths together means less padding
    vec = np.empty((len(flat), 384), np.float32)
    for i in range(0, len(flat), batch):
        idx = order[i : i + batch]
        vec[idx] = _encode([flat[j] for j in idx])
        if i and i % (batch * 100) == 0:
            log.info("%d of %d chunks", i, len(flat))
    ends = np.cumsum([len(p) for p in parts])
    return np.array([np.r_[v.mean(0), v.max(0)] for v in np.split(vec, ends[:-1])])


def main() -> None:
    cfg = load_config()
    model = {k: v for k, v in cfg["embedding"].items() if k != "files"}
    key = json.dumps([model, cfg["text"], cfg["dataset"]["revision"]], sort_keys=True)
    settings = hashlib.sha256(key.encode()).hexdigest()
    path = PROCESSED / "embeddings.npz"
    if path.exists():
        with np.load(path) as old:
            if "settings" in old and str(old["settings"]) == settings:
                log.info("embeddings are up to date")
                return
    df = load_skills()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, settings=np.array(settings), ids=df.benchmark_id.to_numpy(str),
                        x=embed(df.text.tolist()))
    log.info("saved embeddings for %d skills", len(df))


if __name__ == "__main__":
    main()
