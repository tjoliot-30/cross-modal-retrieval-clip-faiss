"""CPU speed & size of each backbone of ablation A1 (image + text encoding throughput, #params).
    python scripts/benchmark_speed.py        -> results/speed_backbones.csv
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import torch

from cmr.clip_encoder import ClipEncoder
from cmr.data import load_flickr8k
from cmr.utils import load_config, set_seed

cfg = load_config()
set_seed(cfg["seed"])
torch.set_num_threads(cfg["num_threads"])
te = load_flickr8k(cfg["data_dir"])["test"]
paths = te.image_paths()[:64]
caps = te.captions[:256]
rows = []
for arch, pre in cfg["ablations"]["backbones"]:
    enc = ClipEncoder(arch, pre)
    enc.encode_images(paths[:8], batch_size=8)  # warm-up
    t0 = time.perf_counter(); enc.encode_images(paths, batch_size=32); ti = time.perf_counter() - t0
    t0 = time.perf_counter(); enc.encode_texts(caps); tt = time.perf_counter() - t0
    n = sum(p.numel() for p in enc.model.parameters()) / 1e6
    rows.append({"backbone": arch, "pretrained": pre, "params_M": round(n, 1),
                 "img_per_s": round(len(paths) / ti, 1), "ms_per_text_query": round(tt / len(caps) * 1e3, 2)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(cfg["results_dir"] / "speed_backbones.csv", index=False)
