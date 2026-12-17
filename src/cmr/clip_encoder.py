"""CLIP / OpenCLIP feature extraction with on-disk caching.

Uses the `open_clip` library (Ilharco et al., https://github.com/mlfoundations/open_clip).
Features are L2-normalised and cached as float16 .npy files under data/features/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


class ClipEncoder:
    def __init__(self, arch: str = "ViT-B-32", pretrained: str = "openai", device: str = "cpu"):
        import open_clip

        self.arch, self.pretrained, self.device = arch, pretrained, device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, force_quick_gelu=(pretrained == "openai"))  # OpenAI weights use QuickGELU
        self.model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer(arch)

    @property
    def tag(self) -> str:
        return f"{self.arch}__{self.pretrained}"

    @torch.no_grad()
    def encode_images(self, paths: list[Path], batch_size: int = 64, desc: str = "images") -> np.ndarray:
        feats = []
        for i in tqdm(range(0, len(paths), batch_size), desc=f"{self.tag} {desc}", leave=False):
            batch = torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in paths[i : i + batch_size]])
            f = self.model.encode_image(batch.to(self.device)).float()
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(feats)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], template: str = "{}", batch_size: int = 256) -> np.ndarray:
        feats = []
        texts = [template.format(t) for t in texts]
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i : i + batch_size]).to(self.device)
            f = self.model.encode_text(tok).float()
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(feats)


def _key(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:10]


def cached_features(cache_dir: Path, enc_args: tuple[str, str], kind: str, split, template: str = "{}",
                    batch_size: int = 64, _enc_cache: dict = {}) -> np.ndarray:
    """Load cached features or compute them. kind in {"img", "txt"}."""
    arch, pretrained = enc_args
    cache_dir = Path(cache_dir) / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    items = split.images if kind == "img" else split.captions
    key = _key(arch, pretrained, kind, template if kind == "txt" else "", len(items), items[0], items[-1])
    fn = cache_dir / f"{arch}__{pretrained}__{split.name}__{kind}__{key}.npy"
    if fn.exists():
        return np.load(fn).astype(np.float32)
    if enc_args not in _enc_cache:
        _enc_cache.clear()  # keep only one model in memory
        _enc_cache[enc_args] = ClipEncoder(arch, pretrained)
    enc = _enc_cache[enc_args]
    if kind == "img":
        x = enc.encode_images(split.image_paths(), batch_size=batch_size, desc=split.name)
    else:
        x = enc.encode_texts(split.captions, template=template)
    np.save(fn, x.astype(np.float16))
    return x.astype(np.float16).astype(np.float32)  # identical whether freshly computed or loaded


def get_encoder(enc_args: tuple[str, str]) -> ClipEncoder:
    return ClipEncoder(*enc_args)
