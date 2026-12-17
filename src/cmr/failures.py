"""Failure analysis for the main model (CLIP ViT-B/32 zero-shot + FAISS) on the TEST split.

1. Quantitative: tag every caption with linguistic phenomena (counting, colour, spatial relation,
   negation, text-in-image, people-activity...) and compare T2I R@1 per tag.
2. Qualitative: draw N_RANDOM failures (rank > 1) uniformly at random with a fixed seed — NOT the most
   dramatic ones — save a contact sheet, then render the hand-picked, diverse cases listed in
   configs/failure_cases.yaml (each with input query, top-5 retrieved images and ground truth).
    python -m cmr.failures            # sample + contact sheets
    python -m cmr.failures --render   # render the cases chosen in configs/failure_cases.yaml
"""
from __future__ import annotations

import argparse
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from .data import load_flickr8k
from .utils import ROOT, load_config

TAGS = {
    "counting": r"\b(two|three|four|five|six|several|group of|pair|couple|many)\b",
    "colour": r"\b(red|blue|green|yellow|black|white|brown|orange|pink|purple|gr[ae]y)\b",
    "spatial": r"\b(left|right|behind|front|under|above|below|beside|next to|between|on top)\b",
    "negation": r"\b(no|not|without|nobody|empty)\b",
    "dog": r"\bdogs?\b",
    "sport/action": r"\b(jump\w*|run\w*|climb\w*|ski\w*|surf\w*|bik\w*|play\w*|swim\w*)\b",
    "short caption (<=6 words)": None,
}


def tag_caption(c: str) -> list[str]:
    c = c.lower()
    out = [t for t, rx in TAGS.items() if rx and re.search(rx, c)]
    if len(c.split()) <= 6:
        out.append("short caption (<=6 words)")
    return out


def phenomenon_table(te, r_t2i, r_t2i_ad=None) -> pd.DataFrame:
    rows = []
    tags = [tag_caption(c) for c in te.captions]
    for t in list(TAGS) + ["(all captions)"]:
        m = np.array([t in tg for tg in tags]) if t != "(all captions)" else np.ones(len(tags), bool)
        row = {"phenomenon": t, "n_captions": int(m.sum()),
               "t2i_R@1_zero-shot": float(np.mean(r_t2i[m] <= 1) * 100),
               "t2i_R@5_zero-shot": float(np.mean(r_t2i[m] <= 5) * 100)}
        if r_t2i_ad is not None:
            row["t2i_R@1_adapter"] = float(np.mean(r_t2i_ad[m] <= 1) * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def _thumb(ax, path, title="", color=None):
    ax.imshow(Image.open(path).convert("RGB"))
    ax.set_xticks([]); ax.set_yticks([])
    if color:
        for s in ax.spines.values():
            s.set_edgecolor(color); s.set_linewidth(4)
    ax.set_title(title, fontsize=13)


def render_t2i(te, q, top, rank, out, note=""):
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.8))
    gt = te.cap2img[q]
    for j in range(5):
        i = top[q, j]
        _thumb(axes[j], te.img_dir / te.images[i], f"#{j + 1}" + (" (GT)" if i == gt else ""),
               "green" if i == gt else "red")
    _thumb(axes[5], te.img_dir / te.images[gt], f"Ground truth (rank {rank})", "green")
    fig.suptitle("T2I query: \"" + te.captions[q] + "\"", fontsize=17)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def render_i2t(te, q, top, rank, out, note=""):
    fig = plt.figure(figsize=(12, 3.6))
    ax = fig.add_axes([0.0, 0.02, 0.26, 0.82])
    _thumb(ax, te.img_dir / te.images[q], "Query image")
    lines = []
    for j in range(5):
        c = top[q, j]
        ok = te.cap2img[c] == q
        lines.append(f"#{j + 1} {'[GT] ' if ok else ''}" + textwrap.shorten(te.captions[c], 70))
    gts = [te.captions[c] for c in np.where(te.cap2img == q)[0]]
    lines += ["", f"Ground-truth captions (best rank = {rank}):"] + ["  - " + textwrap.shorten(g, 70) for g in gts[:3]]
    fig.text(0.28, 0.92, "I2T retrieved captions" + "", fontsize=14, weight="bold")
    fig.text(0.28, 0.04, "\n".join(lines), fontsize=11, family="monospace", va="bottom")
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    R, F = cfg["results_dir"], cfg["figures_dir"] / "failures"
    F.mkdir(parents=True, exist_ok=True)
    te = load_flickr8k(cfg["data_dir"])["test"]
    z = np.load(R / "main_ranks.npz")
    r_t2i, r_i2t, top_t2i, top_i2t = z["r_t2i"], z["r_i2t"], z["top_t2i"], z["top_i2t"]
    r_ad = np.load(R / "adapter_ranks.npz")["r_t2i"] if (R / "adapter_ranks.npz").exists() else None

    if not args.render:
        tab = phenomenon_table(te, r_t2i, r_ad)
        tab.to_csv(R / "failure_phenomena.csv", index=False)
        print(tab.round(1).to_string(index=False))
        rng = np.random.default_rng(cfg["seed"])
        fail_t2i = np.where(r_t2i > 1)[0]
        fail_i2t = np.where(r_i2t > 1)[0]
        print(f"T2I failures (R@1 miss): {len(fail_t2i)}/{len(r_t2i)}; I2T: {len(fail_i2t)}/{len(r_i2t)}")
        # stable random draw: a fixed random permutation of ALL queries, keep the first failures met
        perm_t2i = rng.permutation(len(r_t2i))
        perm_i2t = rng.permutation(len(r_i2t))
        sample = perm_t2i[np.isin(perm_t2i, fail_t2i)][: cfg["failures"]["n_random"]]
        sample_i2t = perm_i2t[np.isin(perm_i2t, fail_i2t)][:10]
        pd.DataFrame({"query_caption_idx": sample, "rank": r_t2i[sample],
                      "caption": [te.captions[i] for i in sample],
                      "tags": [";".join(tag_caption(te.captions[i])) for i in sample]}).to_csv(
            R / "failure_random_sample_t2i.csv", index=False)
        pd.DataFrame({"query_image_idx": sample_i2t, "rank": r_i2t[sample_i2t]}).to_csv(
            R / "failure_random_sample_i2t.csv", index=False)
        S = F / "random_sample"
        S.mkdir(exist_ok=True)
        for q in sample:
            render_t2i(te, q, top_t2i, r_t2i[q], S / f"t2i_{q}.png")
        for q in sample_i2t:
            render_i2t(te, q, top_i2t, r_i2t[q], S / f"i2t_{q}.png")
        print(f"Random failure sample rendered in {S}")
    else:
        cases = yaml.safe_load(open(ROOT / "configs" / "failure_cases.yaml", encoding="utf-8"))
        for k, c in enumerate(cases, 1):
            out = F / f"case{k}_{re.sub(r'[^a-z0-9]+', '_', c['type'].lower()).strip('_')}.png"
            note = f"Failure type: {c['type']}"
            if c["mode"] == "t2i":
                render_t2i(te, c["idx"], top_t2i, r_t2i[c["idx"]], out, note)
            else:
                render_i2t(te, c["idx"], top_i2t, r_i2t[c["idx"]], out, note)
            print("rendered", out.name)


if __name__ == "__main__":
    main()
