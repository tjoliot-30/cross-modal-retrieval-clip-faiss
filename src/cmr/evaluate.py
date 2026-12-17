"""Evaluate a pair of (image, text) embeddings on a split with an exact FAISS index."""
from __future__ import annotations

import numpy as np

from .index import build_index, l2norm, search
from .metrics import full_report, ranks_i2t, ranks_t2i


def rank_all(img: np.ndarray, txt: np.ndarray, split, spec: dict | None = None):
    img, txt = l2norm(img), l2norm(txt)
    t2i_index = build_index(img, spec)
    _, I_t2i, lat_t2i = search(t2i_index, txt, len(img))
    i2t_index = build_index(txt, spec)
    _, I_i2t, lat_i2t = search(i2t_index, img, len(txt))
    r_t2i = ranks_t2i(I_t2i, split.cap2img)
    r_i2t = ranks_i2t(I_i2t, split.cap2img)
    return r_t2i, r_i2t, {"t2i_ms_per_query": lat_t2i * 1e3, "i2t_ms_per_query": lat_i2t * 1e3}, I_t2i, I_i2t


def evaluate(img: np.ndarray, txt: np.ndarray, split) -> dict:
    r_t2i, r_i2t, lat, _, _ = rank_all(img, txt, split)
    return {**full_report(r_t2i, r_i2t), **lat}
