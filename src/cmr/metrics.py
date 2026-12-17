"""Retrieval metrics: Recall@K, MRR, median / mean rank, computed from FAISS search results.

Protocol (standard Flickr8k/30k, Karpathy-style):
  * Text -> Image: each of the 5N captions queries the N test images; one relevant image.
  * Image -> Text: each of the N images queries the 5N captions; a hit is ANY of its 5 captions,
    the rank is the rank of the best-ranked ground-truth caption.
Ranks are 1-based. If the ground truth is not in the returned top-k list, rank = k + 1 (censored),
which only matters for approximate indexes searched with small k.
"""
from __future__ import annotations

import numpy as np

KS = (1, 5, 10)


def ranks_t2i(I: np.ndarray, cap2img: np.ndarray) -> np.ndarray:
    """I: (n_captions, k) image indices returned for each caption query."""
    hit = I == cap2img[:, None]
    k = I.shape[1]
    return np.where(hit.any(1), hit.argmax(1) + 1, k + 1)


def ranks_i2t(I: np.ndarray, cap2img: np.ndarray) -> np.ndarray:
    """I: (n_images, k) caption indices returned for each image query."""
    qimg = np.arange(I.shape[0])[:, None]
    hit = cap2img[I] == qimg
    k = I.shape[1]
    return np.where(hit.any(1), hit.argmax(1) + 1, k + 1)


def summarize(ranks: np.ndarray, prefix: str = "") -> dict:
    out = {f"{prefix}R@{k}": float(np.mean(ranks <= k) * 100) for k in KS}
    out[f"{prefix}MRR"] = float(np.mean(1.0 / ranks) * 100)
    out[f"{prefix}MedR"] = float(np.median(ranks))
    out[f"{prefix}MeanR"] = float(np.mean(ranks))
    return out


def full_report(r_t2i: np.ndarray, r_i2t: np.ndarray) -> dict:
    rep = {**summarize(r_i2t, "i2t_"), **summarize(r_t2i, "t2i_")}
    rep["RSUM"] = sum(rep[f"{d}_R@{k}"] for d in ("i2t", "t2i") for k in KS)
    return rep


def recall_curve(ranks: np.ndarray, kmax: int = 50) -> np.ndarray:
    ks = np.arange(1, kmax + 1)
    return np.array([np.mean(ranks <= k) * 100 for k in ks])
