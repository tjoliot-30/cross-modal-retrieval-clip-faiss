"""Baseline 1 — classical cross-modal retrieval (no deep learning).

Image side : HSV colour histogram (8x8x8 bins)  +  SIFT bag-of-visual-words (k-means vocabulary).
Text side  : TF-IDF over caption words.
Link       : regularised Canonical Correlation Analysis (CCA) learned on the TRAIN split,
             projecting both modalities into a shared 128-d space (cosine similarity).
This follows the classical image-sentence retrieval line of work (Hodosh et al., JAIR 2013 used
KCCA on Flickr8k; Gong et al., IJCV 2014 for the eigenvalue-weighted CCA embedding).
All code in this file is written by the group.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


# ------------------------------------------------------------------ image features
def _load(path: Path, size: int) -> np.ndarray:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    s = size / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def color_hist(img: np.ndarray, bins=(8, 8, 8)) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
    h /= h.sum() + 1e-8
    return np.sqrt(h)  # Hellinger kernel


def sift_descriptors(img: np.ndarray, sift, max_desc: int) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, d = sift.detectAndCompute(gray, None)
    if d is None:
        return np.zeros((0, 128), np.float32)
    return d[:max_desc].astype(np.float32)


def extract_raw(paths: list[Path], size: int, max_desc: int, desc: str):
    sift = cv2.SIFT_create(nfeatures=max_desc)
    hists, descs = [], []
    for p in tqdm(paths, desc=f"SIFT+hist {desc}", leave=False):
        img = _load(p, size)
        hists.append(color_hist(img))
        d = sift_descriptors(img, sift, max_desc)
        descs.append(np.sqrt(d / (d.sum(1, keepdims=True) + 1e-8)))  # RootSIFT
    return np.stack(hists), descs


class BoVW:
    def __init__(self, k: int, seed: int):
        self.k, self.seed = k, seed

    def fit(self, descs: list[np.ndarray]):
        rng = np.random.default_rng(self.seed)
        allx = np.concatenate([d[rng.permutation(len(d))[:60]] for d in descs if len(d)])
        self.km = MiniBatchKMeans(self.k, random_state=self.seed, batch_size=4096, n_init=3).fit(allx)
        H = self._hist(descs)
        self.idf = np.log(len(H) / (1 + (H > 0).sum(0)))
        return self

    def _hist(self, descs):
        H = np.zeros((len(descs), self.k), np.float32)
        for i, d in enumerate(descs):
            if len(d):
                H[i] = np.bincount(self.km.predict(d), minlength=self.k)
        return H

    def transform(self, descs):
        H = self._hist(descs) * self.idf
        H = np.sqrt(H / (H.sum(1, keepdims=True) + 1e-8))
        return H


# ------------------------------------------------------------------ CCA
class RegCCA:
    """Regularised linear CCA with eigenvalue weighting (Gong et al. 2014)."""

    def __init__(self, dim: int = 128, reg: float = 0.1, power: float = 4.0):
        self.dim, self.reg, self.power = dim, reg, power

    @staticmethod
    def _inv_sqrt(C):
        w, V = np.linalg.eigh(C)
        return V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-8))) @ V.T

    def fit(self, X, Y):
        self.mx, self.my = X.mean(0), Y.mean(0)
        X, Y = X - self.mx, Y - self.my
        n = len(X)
        Cxx, Cyy, Cxy = X.T @ X / n, Y.T @ Y / n, X.T @ Y / n
        Cxx += self.reg * np.trace(Cxx) / len(Cxx) * np.eye(len(Cxx))
        Cyy += self.reg * np.trace(Cyy) / len(Cyy) * np.eye(len(Cyy))
        Wx, Wy = self._inv_sqrt(Cxx), self._inv_sqrt(Cyy)
        U, S, Vt = np.linalg.svd(Wx @ Cxy @ Wy)
        k = self.dim
        scale = S[:k] ** self.power
        self.A = Wx @ U[:, :k] * scale
        self.B = Wy @ Vt.T[:, :k] * scale
        self.corr = S[:k]
        return self

    def tx(self, X):
        Z = (X - self.mx) @ self.A
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    def ty(self, Y):
        Z = (Y - self.my) @ self.B
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ full pipeline
class ClassicalRetriever:
    def __init__(self, cfg: dict, seed: int, use_sift: bool = True, use_color: bool = True):
        self.cfg, self.seed = cfg, seed
        self.use_sift, self.use_color = use_sift, use_color

    def _img_feat(self, hist, descs, fit=False):
        parts = []
        if self.use_color:
            parts.append(hist)
        if self.use_sift:
            if fit:
                self.bovw = BoVW(self.cfg["sift_vocab"], self.seed).fit(descs)
            parts.append(self.bovw.transform(descs))
        return np.concatenate(parts, 1)

    def fit(self, raw_train, train_split, n_images: int | None = None):
        hist, descs = raw_train
        idx = np.arange(len(hist)) if n_images is None else np.arange(n_images)
        F = self._img_feat(hist[idx], [descs[i] for i in idx], fit=True)
        keep = np.isin(train_split.cap2img, idx)
        caps = [c for c, k in zip(train_split.captions, keep) if k]
        c2i = train_split.cap2img[keep]
        self.tfidf = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True, max_features=5000)
        T = self.tfidf.fit_transform(caps).toarray().astype(np.float32)
        p = self.cfg["pca_dim"]
        self.pca_x = PCA(min(p, F.shape[1], len(F) - 1), random_state=self.seed).fit(F)
        self.pca_y = PCA(min(p, T.shape[1]), random_state=self.seed).fit(T)
        self._X = self.pca_x.transform(F)[np.searchsorted(idx, c2i)]  # one row per (image, caption) pair
        self._Y = self.pca_y.transform(T)
        return self.refit_cca(self.cfg["cca_dim"], self.cfg["cca_reg"], self.cfg.get("cca_power", 4.0))

    def refit_cca(self, dim, reg, power):
        """Refit only the CCA step (cheap) — used for hyper-parameter tuning on the VAL split."""
        k = min(dim, self.pca_x.n_components_, self.pca_y.n_components_)
        self.cca = RegCCA(k, reg, power).fit(self._X, self._Y)
        return self

    def tune(self, raw_val, val_split, eval_fn, grid, log=print):
        """Grid-search (dim, reg, power) on the validation split; keeps the best. Test is never used."""
        best, rows = None, []
        for dim in grid["dim"]:
            for reg in grid["reg"]:
                for power in grid["power"]:
                    self.refit_cca(dim, reg, power)
                    rs = eval_fn(self.embed_images(raw_val), self.embed_texts(val_split.captions), val_split)["RSUM"]
                    rows.append({"dim": dim, "reg": reg, "power": power, "val_RSUM": rs})
                    if best is None or rs > best[0]:
                        best = (rs, dim, reg, power)
        log(f"  [classical] best on val: RSUM={best[0]:.1f} dim={best[1]} reg={best[2]} power={best[3]}")
        self.refit_cca(*best[1:])
        return rows

    def embed_images(self, raw):
        hist, descs = raw
        return self.cca.tx(self.pca_x.transform(self._img_feat(hist, descs)))

    def embed_texts(self, captions):
        return self.cca.ty(self.pca_y.transform(self.tfidf.transform(captions).toarray()))
