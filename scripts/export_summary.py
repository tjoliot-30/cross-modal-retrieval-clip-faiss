"""Collect every results/*.csv into results/summary.json (consumed by presentation/build_slides.js)."""
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
out = {}
for key, fn in [("main", "main_results.csv"), ("a1", "ablation_A1_backbone.csv"), ("a2", "ablation_A2_template.csv"),
                ("a3", "ablation_A3_faiss.csv"), ("a4", "ablation_A4_train_size.csv"),
                ("classical", "ablation_classical_features.csv"), ("phenomena", "failure_phenomena.csv")]:
    if (R / fn).exists():
        out[key] = json.loads(pd.read_csv(R / fn).to_json(orient="records"))
if (R / "speed_backbones.csv").exists() and "a1" in out:
    sp = pd.read_csv(R / "speed_backbones.csv")
    for r in out["a1"]:
        m = sp[(sp.backbone == r["backbone"]) & (sp.pretrained == r["pretrained"])]
        if len(m):
            r.update(m.iloc[0][["params_M", "img_per_s", "ms_per_text_query"]].to_dict())
if (R / "timings.json").exists():
    out["timings"] = json.loads((R / "timings.json").read_text())
fc = ROOT / "configs" / "failure_cases.yaml"
if fc.exists():
    out["failures"] = yaml.safe_load(fc.read_text(encoding="utf-8"))
(R / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", R / "summary.json", list(out))
