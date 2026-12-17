"""Generate notebooks/walkthrough.ipynb (run with: jupyter nbconvert --execute --to notebook --inplace ...)."""
import json
from pathlib import Path

cells = [
    ("markdown", "# Cross-Modal Retrieval with CLIP + FAISS — walkthrough\n"
                 "Step-by-step version of the pipeline used for the live demo of the video: load Flickr8k, "
                 "encode with CLIP ViT-B/32, index with FAISS, query in both directions, and compute the metrics."),
    ("code", "import sys, time\nsys.path.insert(0, '../src')\nimport numpy as np, torch, matplotlib.pyplot as plt\n"
             "from PIL import Image\nfrom cmr.data import load_flickr8k\nfrom cmr.clip_encoder import ClipEncoder, cached_features\n"
             "from cmr.index import build_index, search\nfrom cmr.evaluate import evaluate\nfrom cmr.utils import load_config, set_seed\n"
             "cfg = load_config(); set_seed(cfg['seed']); torch.set_num_threads(cfg['num_threads'])\n"
             "splits = load_flickr8k(cfg['data_dir']); te = splits['test']\n"
             "print({k: (len(s.images), len(s.captions)) for k, s in splits.items()})"),
    ("markdown", "## 1. Embeddings (cached by `run_all`; computed on the fly otherwise)"),
    ("code", "enc_args = ('ViT-B-32', 'openai')\nimg = cached_features(cfg['data_dir'], enc_args, 'img', te)\n"
             "txt = cached_features(cfg['data_dir'], enc_args, 'txt', te)\nprint(img.shape, txt.shape, np.linalg.norm(img[0]))"),
    ("markdown", "## 2. FAISS exact inner-product index + full evaluation (Recall@K, MRR, median rank)"),
    ("code", "rep = evaluate(img, txt, te)\n{k: round(v, 2) for k, v in rep.items()}"),
    ("markdown", "## 3. Free-text query → images"),
    ("code", "enc = ClipEncoder(*enc_args)\nindex = build_index(img)\nquery = 'two dogs playing in the snow'\n"
             "t0 = time.perf_counter(); q = enc.encode_texts([query]); D, I, dt = search(index, q, 5)\n"
             "print(f'encode+search: {(time.perf_counter()-t0)*1e3:.1f} ms')\n"
             "fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))\n"
             "for a, i, s in zip(ax, I[0], D[0]):\n    a.imshow(Image.open(te.img_dir / te.images[i])); a.set_title(f'{s:.3f}'); a.axis('off')\n"
             "plt.suptitle(query); plt.show()"),
    ("markdown", "## 4. Image → captions"),
    ("code", "qi = 7\ncap_index = build_index(txt)\nD, I, _ = search(cap_index, img[qi:qi+1], 5)\n"
             "plt.imshow(Image.open(te.img_dir / te.images[qi])); plt.axis('off'); plt.show()\n"
             "for s, c in zip(D[0], I[0]):\n    print(f\"{s:.3f} {'[GT]' if te.cap2img[c]==qi else '    '} {te.captions[c]}\")"),
    ("markdown", "## 5. Main results table produced by `python -m cmr.run_all`"),
    ("code", "import pandas as pd\npd.read_csv('../results/main_results.csv').round(2)"),
]
nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, (t, src) in enumerate(cells):
    c = {"cell_type": t, "id": f"c{i}", "metadata": {}, "source": src}
    if t == "code":
        c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)
out = Path(__file__).resolve().parents[1] / "notebooks" / "walkthrough.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
