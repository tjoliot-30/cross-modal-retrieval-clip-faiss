"""Baseline 2 — small dual encoder trained FROM SCRATCH on Flickr8k-train.

Image encoder : 5-block CNN (Conv-BN-ReLU-MaxPool) -> global average pooling -> linear 256.
Text encoder  : word embedding (300) -> 1-layer bidirectional GRU -> mean pooling -> linear 256.
Loss          : symmetric InfoNCE (CLIP-style contrastive loss) with a learnable temperature.
Same data/split/metrics as CLIP, so the only difference is pre-training (400M pairs vs 6k images).
All code in this file is written by the group.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(s: str) -> list[str]:
    return TOKEN_RE.findall(s.lower())


class Vocab:
    def __init__(self, captions: list[str], min_freq: int = 2):
        cnt = Counter(w for c in captions for w in tokenize(c))
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, n in cnt.items() if n >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, captions: list[str], max_len: int = 32) -> torch.Tensor:
        out = torch.zeros(len(captions), max_len, dtype=torch.long)
        for i, c in enumerate(captions):
            ids = [self.stoi.get(w, 1) for w in tokenize(c)][:max_len]
            out[i, : len(ids)] = torch.tensor(ids)
        return out


def load_image_tensor(paths: list[Path], size: int, cache: Path | None = None) -> torch.Tensor:
    """uint8 tensor (N,3,size,size), center-cropped after resizing the short side."""
    if cache is not None and cache.exists():
        return torch.load(cache)
    arr = np.zeros((len(paths), 3, size, size), np.uint8)
    for i, p in enumerate(tqdm(paths, desc=f"load {size}px", leave=False)):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - size) // 2, (h - size) // 2
        arr[i] = np.asarray(im.crop((l, t, l + size, t + size))).transpose(2, 0, 1)
    x = torch.from_numpy(arr)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(x, cache)
    return x


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_float(x: torch.Tensor) -> torch.Tensor:
    return (x.float() / 255.0 - MEAN) / STD


def augment(x: torch.Tensor, out: int) -> torch.Tensor:
    """Random crop + colour jitter (brightness). No horizontal flip: captions mention left/right."""
    n, _, s, _ = x.shape
    i, j = np.random.randint(0, s - out + 1, 2)
    x = x[:, :, i : i + out, j : j + out]
    return x * (1 + 0.2 * (torch.rand(n, 1, 1, 1) - 0.5))


def center(x: torch.Tensor, out: int) -> torch.Tensor:
    s = x.shape[-1]
    o = (s - out) // 2
    return x[:, :, o : o + out, o : o + out]


class ImageCNN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        chans = [3, 32, 64, 128, 256, 384]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.proj = nn.Linear(chans[-1], dim)

    def forward(self, x):
        return self.proj(self.features(x).mean((2, 3)))


class TextGRU(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 300, padding_idx=0)
        self.gru = nn.GRU(300, 256, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(512, dim)

    def forward(self, ids):
        mask = (ids > 0).float().unsqueeze(-1)
        h, _ = self.gru(self.emb(ids))
        h = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.proj(h)


class DualEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.img = ImageCNN(dim)
        self.txt = TextGRU(vocab_size, dim)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def encode_image(self, x):
        return F.normalize(self.img(x), dim=-1)

    def encode_text(self, ids):
        return F.normalize(self.txt(ids), dim=-1)


def info_nce(zi, zt, logit_scale):
    logits = logit_scale.exp().clamp(max=100) * zi @ zt.T
    y = torch.arange(len(zi))
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


@torch.no_grad()
def embed(model, imgs_u8, ids, img_size, bs=256):
    model.eval()
    zi = torch.cat([model.encode_image(to_float(center(imgs_u8[i:i + bs], img_size))) for i in range(0, len(imgs_u8), bs)])
    zt = torch.cat([model.encode_text(ids[i:i + bs]) for i in range(0, len(ids), bs)])
    return zi.numpy(), zt.numpy()


def train_scratch(cfg, train_split, train_imgs, val_split, val_imgs, eval_fn, n_images=None, seed=42, log=print):
    """Train the dual encoder; model selection on VAL RSUM (never on test)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab = Vocab(train_split.captions)
    ids_train = vocab.encode(train_split.captions)
    ids_val = vocab.encode(val_split.captions)
    n = len(train_split.images) if n_images is None else n_images
    img2caps = train_split.img2caps[:n]
    model = DualEncoder(len(vocab.itos), cfg["embed_dim"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    steps = cfg["epochs"] * int(np.ceil(n / cfg["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    best, best_state, history = -1, None, []
    for ep in range(cfg["epochs"]):
        model.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for b in range(0, n, cfg["batch_size"]):
            idx = perm[b : b + cfg["batch_size"]]
            if len(idx) < 2:
                continue
            cap = np.array([np.random.choice(img2caps[i]) for i in idx])  # one random caption / image
            x = train_imgs[idx]
            x = augment(to_float(x), cfg["img_size"]) if cfg.get("augment", True) else to_float(center(x, cfg["img_size"]))
            loss = info_nce(model.encode_image(x), model.encode_text(ids_train[cap]), model.logit_scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        zi, zt = embed(model, val_imgs, ids_val, cfg["img_size"])
        rep = eval_fn(zi, zt, val_split)
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_RSUM": rep["RSUM"]})
        log(f"  [scratch] epoch {ep + 1:02d} loss={tot / n:.3f} val RSUM={rep['RSUM']:.1f}")
        if rep["RSUM"] > best:
            best, best_state = rep["RSUM"], {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, vocab, history
