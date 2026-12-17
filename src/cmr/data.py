"""Flickr8k loading with the official train / dev / test split (6000 / 1000 / 1000 images, 5 captions each)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMG_DIR_CANDIDATES = ("Flicker8k_Dataset", "Flickr8k_Dataset", "Images")


@dataclass
class Split:
    name: str
    images: list[str]          # image file names (gallery for T2I / queries for I2T)
    captions: list[str]        # flattened captions, 5 per image, grouped by image
    cap2img: np.ndarray        # caption index -> image index
    img_dir: Path

    @property
    def img2caps(self) -> list[np.ndarray]:
        return [np.where(self.cap2img == i)[0] for i in range(len(self.images))]

    def image_paths(self) -> list[Path]:
        return [self.img_dir / n for n in self.images]

    def subset(self, n_images: int, seed: int = 0) -> "Split":
        """Random subset of images (and their captions) — used by the --quick demo mode."""
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(self.images), size=min(n_images, len(self.images)), replace=False))
        images = [self.images[i] for i in keep]
        caps, c2i = [], []
        for new_i, old_i in enumerate(keep):
            for c in np.where(self.cap2img == old_i)[0]:
                caps.append(self.captions[c])
                c2i.append(new_i)
        return Split(self.name, images, caps, np.array(c2i), self.img_dir)


def _find_img_dir(raw: Path) -> Path:
    for c in IMG_DIR_CANDIDATES:
        if (raw / c).is_dir():
            return raw / c
    raise FileNotFoundError(f"Flickr8k images not found in {raw}. Run `python scripts/download_data.py` first.")


def load_flickr8k(data_dir: str | Path) -> dict[str, Split]:
    raw = Path(data_dir) / "raw"
    img_dir = _find_img_dir(raw)
    caps: dict[str, list[str]] = defaultdict(list)
    with open(raw / "Flickr8k.token.txt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, cap = line.split("\t", 1)
            caps[key.split("#")[0]].append(cap.strip())
    files = {"train": "Flickr_8k.trainImages.txt", "val": "Flickr_8k.devImages.txt", "test": "Flickr_8k.testImages.txt"}
    splits = {}
    for name, fn in files.items():
        with open(raw / fn, encoding="utf-8") as f:
            names = [l.strip() for l in f if l.strip()]
        names = [n for n in names if n in caps and (img_dir / n).exists()]
        flat, c2i = [], []
        for i, n in enumerate(names):
            for c in caps[n][:5]:
                flat.append(c)
                c2i.append(i)
        splits[name] = Split(name, names, flat, np.array(c2i, dtype=np.int64), img_dir)
    return splits


def all_images(splits: dict[str, Split]) -> list[str]:
    return splits["train"].images + splits["val"].images + splits["test"].images
