"""Improvement 2 — transfer learning: residual adapters on top of FROZEN CLIP embeddings.

f(x) = normalize(x + alpha * MLP(x)), one adapter per modality, trained with the symmetric
InfoNCE loss on Flickr8k-train features; alpha is learnable and initialised small so the model
starts exactly at zero-shot CLIP. Inspired by CLIP-Adapter (Gao et al., 2021); code written by the group.
Model selection (best epoch) uses the VAL split only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualAdapter(nn.Module):
    def __init__(self, dim: int, hidden: int, alpha_init: float):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, dim))
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, x):
        return F.normalize(x + self.alpha * self.mlp(x), dim=-1)


class ClipAdapter(nn.Module):
    def __init__(self, dim: int, hidden: int = 512, alpha_init: float = 0.1):
        super().__init__()
        self.img = ResidualAdapter(dim, hidden, alpha_init)
        self.txt = ResidualAdapter(dim, hidden, alpha_init)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(100.0), dtype=torch.float32))

    @torch.no_grad()
    def transform(self, img: np.ndarray | None = None, txt: np.ndarray | None = None):
        self.eval()
        out = []
        if img is not None:
            out.append(self.img(torch.from_numpy(img).float()).numpy())
        if txt is not None:
            out.append(self.txt(torch.from_numpy(txt).float()).numpy())
        return out[0] if len(out) == 1 else tuple(out)


def train_adapter(cfg, Xi_tr, Xt_tr, cap2img_tr, Xi_val, Xt_val, val_split, eval_fn, n_images=None, seed=42, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(Xi_tr) if n_images is None else n_images
    img2caps = [np.where(cap2img_tr == i)[0] for i in range(n)]
    Xi = torch.from_numpy(Xi_tr[:n]).float()
    Xt = torch.from_numpy(Xt_tr).float()
    model = ClipAdapter(Xi.shape[1], cfg["hidden"], cfg["alpha_init"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    bs = min(cfg["batch_size"], n)
    best_rep = eval_fn(*model.transform(Xi_val, Xt_val), val_split)
    best, best_state, history = best_rep["RSUM"], {k: v.clone() for k, v in model.state_dict().items()}, []
    log(f"  [adapter n={n}] epoch 00 (zero-shot) val RSUM={best:.1f}")
    for ep in range(cfg["epochs"]):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for b in range(0, n - 1, bs):
            idx = perm[b : b + bs]
            if len(idx) < 2:
                continue
            cap = np.array([rng.choice(img2caps[i]) for i in idx])
            zi, zt = model.img(Xi[idx]), model.txt(Xt[cap])
            logits = model.logit_scale.exp().clamp(max=100) * zi @ zt.T
            y = torch.arange(len(idx))
            loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        rep = eval_fn(*model.transform(Xi_val, Xt_val), val_split)
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_RSUM": rep["RSUM"]})
        if rep["RSUM"] > best:
            best, best_state = rep["RSUM"], {k: v.clone() for k, v in model.state_dict().items()}
    log(f"  [adapter n={n}] best val RSUM={best:.1f}")
    model.load_state_dict(best_state)
    return model, history
