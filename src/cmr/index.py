"""FAISS index construction and timed search.

All embeddings are L2-normalised, so inner product == cosine similarity.
"""
from __future__ import annotations

import time

import faiss
import numpy as np


def _f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.astype(np.float32))


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def build_index(xb: np.ndarray, spec: dict | None = None, seed: int = 42) -> faiss.Index:
    """Build a FAISS index over database vectors xb (already normalised).

    spec examples: {type: flat} | {type: ivf, nlist, nprobe} | {type: hnsw, M, efSearch}
                   {type: pq, m, nbits} | {type: ivfpq, nlist, nprobe, m, nbits}
    """
    spec = spec or {"type": "flat"}
    xb = _f32(xb)
    d = xb.shape[1]
    t = spec["type"]
    ip = faiss.METRIC_INNER_PRODUCT
    if t == "flat":
        index = faiss.IndexFlatIP(d)
    elif t == "ivf":
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, spec["nlist"], ip)
    elif t == "hnsw":
        index = faiss.IndexHNSWFlat(d, spec.get("M", 32), ip)
        index.hnsw.efConstruction = spec.get("efConstruction", 80)
    elif t == "pq":
        index = faiss.IndexPQ(d, spec["m"], spec.get("nbits", 8), ip)
    elif t == "ivfpq":
        index = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, spec["nlist"], spec["m"], spec.get("nbits", 8), ip)
    else:
        raise ValueError(f"unknown index type {t}")
    if not index.is_trained:
        # make the k-means of IVF deterministic (PQ codebooks use FAISS' fixed default seed)
        if hasattr(index, "cp"):
            index.cp.seed = seed
        index.train(xb)
    index.add(xb)
    if t in ("ivf", "ivfpq"):
        index.nprobe = spec.get("nprobe", 1)
    if t == "hnsw":
        index.hnsw.efSearch = spec.get("efSearch", 64)
    return index


def search(index: faiss.Index, xq: np.ndarray, k: int):
    """Returns (D, I, seconds_per_query)."""
    xq = _f32(xq)
    k = min(k, index.ntotal)
    t0 = time.perf_counter()
    D, I = index.search(xq, k)
    dt = (time.perf_counter() - t0) / len(xq)
    return D, I, dt


def index_bytes(index: faiss.Index) -> int:
    return int(faiss.serialize_index(index).nbytes)


def spec_name(spec: dict) -> str:
    t = spec["type"]
    extras = ",".join(f"{k}={v}" for k, v in spec.items() if k != "type")
    return f"{t}({extras})" if extras else t
