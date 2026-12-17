"""Interactive retrieval demo (used for the live part of the video).

    python scripts/demo.py --text "a dog jumping over a fence"          # text -> image
    python scripts/demo.py --image data/raw/Flicker8k_Dataset/xxx.jpg   # image -> text
    python scripts/demo.py --text "..." --gallery all --index hnsw      # 8k-image gallery, HNSW index

Encodes the query with CLIP ViT-B/32, searches a FAISS index over cached gallery embeddings,
prints the top-k with scores and timing, and saves figures/demo_<...>.png.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from cmr.clip_encoder import ClipEncoder, cached_features
from cmr.data import load_flickr8k
from cmr.index import build_index, search
from cmr.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--image")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gallery", choices=["test", "all"], default="test")
    ap.add_argument("--index", choices=["flat", "hnsw", "ivf"], default="flat")
    a = ap.parse_args()
    cfg = load_config()
    torch.set_num_threads(cfg["num_threads"])
    enc_args = (cfg["main_model"]["arch"], cfg["main_model"]["pretrained"])
    splits = load_flickr8k(cfg["data_dir"])
    parts = [splits["test"]] if a.gallery == "test" else [splits["train"], splits["val"], splits["test"]]
    spec = {"flat": {"type": "flat"}, "hnsw": {"type": "hnsw", "M": 32, "efSearch": 64},
            "ivf": {"type": "ivf", "nlist": 64, "nprobe": 8}}[a.index]

    t0 = time.perf_counter()
    enc = ClipEncoder(*enc_args)
    print(f"Loaded CLIP {enc.tag} in {time.perf_counter() - t0:.1f}s")
    out = cfg["figures_dir"]
    if a.text:
        imgs = [s.img_dir / n for s in parts for n in s.images]
        gal = np.concatenate([cached_features(cfg["data_dir"], enc_args, "img", s) for s in parts])
        index = build_index(gal, spec)
        t0 = time.perf_counter()
        q = enc.encode_texts([a.text])
        t1 = time.perf_counter()
        D, I, dt = search(index, q, a.k)
        print(f"Query encoded in {(t1 - t0) * 1e3:.1f} ms, FAISS {a.index} search over {index.ntotal} images "
              f"in {dt * 1e3:.2f} ms")
        fig, axes = plt.subplots(1, a.k, figsize=(3.2 * a.k, 3.4))
        for j, (s, i) in enumerate(zip(D[0], I[0])):
            print(f"  #{j + 1}  score={s:.3f}  {imgs[i].name}")
            axes[j].imshow(Image.open(imgs[i]).convert("RGB")); axes[j].axis("off")
            axes[j].set_title(f"#{j + 1}  cos={s:.3f}", fontsize=9)
        fig.suptitle(f'Text → Image: "{a.text}"')
        fn = out / "demo_t2i.png"
    else:
        caps = [c for s in parts for c in s.captions]
        gal = np.concatenate([cached_features(cfg["data_dir"], enc_args, "txt", s) for s in parts])
        index = build_index(gal, spec)
        q = enc.encode_images([Path(a.image)])
        D, I, dt = search(index, q, a.k)
        print(f"FAISS {a.index} search over {index.ntotal} captions in {dt * 1e3:.2f} ms")
        fig = plt.figure(figsize=(12, 3.4))
        ax = fig.add_axes([0, 0, 0.3, 0.9]); ax.imshow(Image.open(a.image).convert("RGB")); ax.axis("off")
        lines = []
        for j, (s, i) in enumerate(zip(D[0], I[0])):
            print(f"  #{j + 1}  score={s:.3f}  {caps[i]}")
            lines.append(f"#{j + 1} ({s:.3f}) {caps[i][:90]}")
        fig.text(0.32, 0.5, "\n".join(lines), va="center", fontsize=10)
        fn = out / "demo_i2t.png"
    fig.savefig(fn, dpi=110, bbox_inches="tight")
    print("Saved", fn)


if __name__ == "__main__":
    main()
