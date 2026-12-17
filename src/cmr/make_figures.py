"""Produce every figure of the README / slides from results/*.csv|json.   python -m cmr.make_figures"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from .utils import load_config, load_json

# validated categorical palette (light surface), fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 130, "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlesize": 12,
})

SHORT = {
    "B1: Colour+SIFT-BoW / TF-IDF + CCA": "B1 Classical\n(SIFT/colour + CCA)",
    "B2: CNN+GRU dual encoder (from scratch)": "B2 CNN+GRU\n(from scratch)",
    "CLIP ViT-B/32 zero-shot + FAISS": "CLIP B/32\nzero-shot",
    "CLIP ViT-B/32 + residual adapter (fine-tuned)": "CLIP B/32\n+ adapter",
}


def _bar_labels(ax, bars, fmt="{:.1f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TXT)


def fig_main(R, F):
    df = pd.read_csv(R / "main_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, d, title in zip(axes, ("t2i", "i2t"), ("Text → Image", "Image → Text")):
        x = np.arange(3)
        w = 0.8 / len(df)
        for j, (_, r) in enumerate(df.iterrows()):
            vals = [r[f"{d}_R@{k}"] for k in (1, 5, 10)]
            bars = ax.bar(x + (j - (len(df) - 1) / 2) * w, vals, w * 0.92, color=SERIES[j],
                          label=SHORT.get(r["method"], r["method"]).replace("\n", " "))
            _bar_labels(ax, bars)
        ax.set_xticks(x, ["R@1", "R@5", "R@10"])
        ax.set_title(title)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Recall (%)")
    axes[1].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Flickr8k test split (1,000 images / 5,000 captions)", fontsize=10, color=TXT2, y=1.0)
    fig.savefig(F / "main_results.png")
    plt.close(fig)


def fig_curves(R, F):
    cur = load_json(R / "recall_curves.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    ks = np.arange(1, 51)
    for ax, d, title in zip(axes, ("t2i", "i2t"), ("Text → Image", "Image → Text")):
        for j, (name, c) in enumerate(cur.items()):
            ax.plot(ks, c[d], color=SERIES[j], lw=2, label=SHORT.get(name, name).replace("\n", " "))
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20, 50], ["1", "5", "10", "20", "50"])
        ax.set_xlabel("K")
        ax.set_title(f"Recall@K — {title}")
    axes[0].set_ylabel("Recall@K (%)")
    axes[1].legend(loc="lower right", fontsize=9)
    fig.savefig(F / "recall_at_k_curves.png")
    plt.close(fig)


def fig_a1(R, F):
    df = pd.read_csv(R / "ablation_A1_backbone.csv")
    lab = [f"{b}\n{p.split('_')[0]}" for b, p in zip(df.backbone, df.pretrained)]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(df))
    b1 = ax.bar(x - 0.2, df["t2i_R@1"], 0.38, color=SERIES[0], label="T2I R@1")
    b2 = ax.bar(x + 0.2, df["i2t_R@1"], 0.38, color=SERIES[1], label="I2T R@1")
    _bar_labels(ax, b1); _bar_labels(ax, b2)
    ax.set_xticks(x, lab, fontsize=9)
    ax.set_ylabel("Recall@1 (%)")
    ax.set_title("A1 — Backbone size & pre-training data (zero-shot)")
    ax.legend(loc="upper left")
    fig.savefig(F / "ablation_A1_backbone.png")
    plt.close(fig)


def fig_a2(R, F):
    df = pd.read_csv(R / "ablation_A2_template.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(df))
    bars = ax.barh(y, df["RSUM"], 0.6, color=SERIES[0])
    for b, v in zip(bars, df["RSUM"]):
        ax.annotate(f"{v:.1f}", (v, b.get_y() + b.get_height() / 2), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_yticks(y, [f'"{t}"' for t in df["template"]])
    lo = df["RSUM"].min()
    ax.set_xlim(lo - 25, df["RSUM"].max() + 10)
    ax.set_xlabel("RSUM (sum of R@1/5/10, both directions; axis truncated)")
    ax.set_title("A2 — Text prompt template applied to captions")
    ax.grid(axis="y", visible=False)
    fig.savefig(F / "ablation_A2_template.png")
    plt.close(fig)


def fig_a3(R, F):
    df = pd.read_csv(R / "ablation_A3_faiss.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fam = df["index"].str.extract(r"^(\w+)")[0]
    fams = list(dict.fromkeys(fam))
    for j, f in enumerate(fams):
        m = fam == f
        ax.scatter(df.loc[m, "ms_per_query"], df.loc[m, "t2i_R@10"], s=70, color=SERIES[j], label=f,
                   edgecolor="white", linewidth=1.5, zorder=3)
    def short(n):
        return (n.replace("nlist=64,", "").replace("nprobe=", "np=").replace("efSearch=", "ef=").replace("M=32,", "")
                 .replace(",m=32,nbits=8", "").replace("m=32,nbits=8", "m=32"))
    for _, r in df.iterrows():
        ax.annotate(f"{short(r['index'])} · {r['index_MB']:.1f} MB", (r["ms_per_query"], r["t2i_R@10"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=TXT2)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Search latency (ms / query, CPU, log scale)")
    ax.set_ylabel("T2I Recall@10 (%)")
    ax.set_title(f"A3 — FAISS index: accuracy vs speed (gallery = {int(df.gallery[0])} images)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] * 1.8)
    fig.savefig(F / "ablation_A3_faiss.png")
    plt.close(fig)


def fig_a4(R, F):
    df = pd.read_csv(R / "ablation_A4_train_size.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, m, c in zip(axes, ("CLIP + adapter", "Classical CCA"), (SERIES[0], SERIES[1])):
        g = df[df.method == m].sort_values("train_images")
        if g.empty:
            continue
        x = np.arange(len(g))
        ax.plot(x, g["RSUM"], "-o", color=c, lw=2, ms=7)
        for xi, v in zip(x, g["RSUM"]):
            ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        ax.set_xticks(x, [("0\n(zero-shot)" if n == 0 else str(n)) for n in g["train_images"]])
        ax.set_xlabel("# training images (x5 captions)")
        ax.set_title(m)
        lo, hi = g["RSUM"].min(), g["RSUM"].max()
        ax.set_ylim(lo - 0.15 * (hi - lo) - 1, hi + 0.2 * (hi - lo) + 1)
    axes[0].set_ylabel("RSUM on test")
    fig.suptitle("A4 — Amount of training data (independent y-axes)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(F / "ablation_A4_train_size.png")
    plt.close(fig)


def fig_training(R, F):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, fn, title, c in zip(axes, ("scratch_history.json", "adapter_history.json"),
                                ("B2 from-scratch dual encoder", "CLIP + residual adapter"), SERIES[1:3]):
        p = R / fn
        if not p.exists():
            continue
        h = pd.DataFrame(load_json(p))
        ax.plot(h.epoch, h.val_RSUM, color=c, lw=2)
        ax.set_xlabel("epoch"); ax.set_ylabel("val RSUM"); ax.set_title(title)
    fig.savefig(F / "training_curves.png")
    plt.close(fig)


def fig_phenomena(R, F):
    p = R / "failure_phenomena.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    y = np.arange(len(df))
    cols = [c for c in ("t2i_R@1_zero-shot", "t2i_R@1_adapter") if c in df]
    for j, c in enumerate(cols):
        bars = ax.barh(y + (j - (len(cols) - 1) / 2) * 0.38, df[c], 0.36, color=SERIES[j + 2 * (j > 0)],
                       label=c.replace("t2i_R@1_", "T2I R@1 "))
        for b, v in zip(bars, df[c]):
            ax.annotate(f"{v:.0f}", (v, b.get_y() + b.get_height() / 2), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8)
    ax.set_yticks(y, [f"{a} (n={n})" for a, n in zip(df.phenomenon, df.n_captions)], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Text→Image Recall@1 (%)")
    ax.set_title("Where does CLIP fail? R@1 by linguistic phenomenon")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(F / "failure_phenomena.png")
    plt.close(fig)


def fig_dataset(R, F):
    import textwrap

    from PIL import Image

    from .data import load_flickr8k

    cfg = load_config()
    tr = load_flickr8k(cfg["data_dir"])["train"]
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(tr.images), 4, replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(Image.open(tr.img_dir / tr.images[i]).convert("RGB"))
        ax.axis("off")
        cap = tr.captions[tr.img2caps[i][0]]
        ax.set_title("\n".join(textwrap.wrap(cap, 45)), fontsize=10, fontweight="normal")
    fig.tight_layout()
    fig.savefig(F / "dataset_examples.png")
    plt.close(fig)


def main():
    cfg = load_config()
    R, F = cfg["results_dir"], cfg["figures_dir"]
    for f in (fig_dataset, fig_main, fig_curves, fig_a1, fig_a2, fig_a3, fig_a4, fig_training, fig_phenomena):
        try:
            f(R, F)
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)


if __name__ == "__main__":
    main()
