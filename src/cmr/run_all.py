"""Run every experiment of the project and write results/*.json|csv|md.

    python -m cmr.run_all            # full run (~1h on an 8-core laptop CPU, see README)
    python -m cmr.run_all --quick    # small subset demo (~5 min) for graders

Order: Baseline 1 (classical) -> Baseline 2 (CNN from scratch) -> CLIP zero-shot + FAISS (main)
       -> CLIP + adapter (transfer learning) -> Ablations A1..A4.
Test split is NEVER used for training or model selection (val split is).
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd
import torch

from .adapter import train_adapter
from .baselines import classical as C
from .baselines import scratch as S
from .clip_encoder import cached_features
from .data import load_flickr8k
from .evaluate import evaluate, rank_all
from .index import build_index, index_bytes, l2norm, search, spec_name
from .metrics import full_report, ranks_t2i, recall_curve, summarize
from .utils import load_config, load_json, save_json, set_seed, timer

MAIN_COLS = ["method", "i2t_R@1", "i2t_R@5", "i2t_R@10", "i2t_MRR", "i2t_MedR",
             "t2i_R@1", "t2i_R@5", "t2i_R@10", "t2i_MRR", "t2i_MedR", "RSUM"]


def log(msg):
    print(msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true", help="tiny subset, fewer epochs, B/32 only")
    ap.add_argument("--skip", nargs="*", default=[], help="parts to skip: classical scratch adapter a1 a2 a3 a4")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    torch.set_num_threads(cfg["num_threads"])
    R, D = cfg["results_dir"], cfg["data_dir"]
    if args.quick:
        R = R / "quick"
        R.mkdir(parents=True, exist_ok=True)
    splits = load_flickr8k(D)
    if args.quick:
        splits = {"train": splits["train"].subset(600, 0), "val": splits["val"].subset(150, 1),
                  "test": splits["test"].subset(200, 2)}
        cfg["scratch"]["epochs"] = 3
        cfg["adapter"]["epochs"] = 5
        cfg["classical"]["sift_vocab"] = 128
        cfg["ablations"]["backbones"] = cfg["ablations"]["backbones"][1:3]
        cfg["ablations"]["train_fractions"] = [0.25, 1.0]
    tr, va, te = splits["train"], splits["val"], splits["test"]
    log(f"Flickr8k: train={len(tr.images)} val={len(va.images)} test={len(te.images)} images (x5 captions)")
    times: dict = {}
    rows, curves = [], {}

    def record(name, img, txt, extra=None):
        r_t2i, r_i2t, lat, _, _ = rank_all(img, txt, te)
        rep = {"method": name, **full_report(r_t2i, r_i2t), **lat, **(extra or {})}
        rows.append(rep)
        curves[name] = {"t2i": recall_curve(r_t2i).tolist(), "i2t": recall_curve(r_i2t).tolist()}
        log(f"==> {name}: RSUM={rep['RSUM']:.1f}  i2t R@1={rep['i2t_R@1']:.1f}  t2i R@1={rep['t2i_R@1']:.1f}")
        return rep, r_t2i, r_i2t

    # ------------------------------------------------------------ Baseline 1: classical
    if "classical" not in args.skip:
        cc = cfg["classical"]
        raw = {}
        with timer("classical_features", times):
            for s in (tr, va, te):
                fn = D / "cache" / f"classical_raw_{s.name}_{len(s.images)}.pkl"
                if fn.exists() and not args.quick:
                    raw[s.name] = pickle.load(open(fn, "rb"))
                    continue
                raw[s.name] = C.extract_raw(s.image_paths(), cc["img_size"], cc["sift_max_desc_per_img"], s.name)
                if not args.quick:
                    fn.parent.mkdir(parents=True, exist_ok=True)
                    pickle.dump(raw[s.name], open(fn, "wb"))
        abl_feat, best_cca = [], None
        for name, use_c, use_s in [("colour hist only", True, False), ("SIFT-BoW only", False, True),
                                   ("colour + SIFT-BoW", True, True)]:
            with timer(f"classical_fit_{name}", times):
                m = C.ClassicalRetriever(cc, cfg["seed"], use_sift=use_s, use_color=use_c).fit(raw["train"], tr)
                grid_rows = m.tune(raw["val"], va, evaluate, cc["tune_grid"], log=log)
            img, txt = m.embed_images(raw["test"]), m.embed_texts(te.captions)
            rep = evaluate(img, txt, te)
            abl_feat.append({"features": name, "cca_dim": m.cca.dim, "cca_reg": m.cca.reg, "cca_power": m.cca.power, **rep})
            if use_c and use_s:
                best_cca = {"cca_dim": m.cca.dim, "cca_reg": m.cca.reg, "cca_power": m.cca.power}
                pd.DataFrame(grid_rows).to_csv(R / "classical_val_tuning.csv", index=False)
                record("B1: Colour+SIFT-BoW / TF-IDF + CCA", img, txt)
        pd.DataFrame(abl_feat).to_csv(R / "ablation_classical_features.csv", index=False)
        cc.update(best_cca)

    # ------------------------------------------------------------ Baseline 2: CNN+GRU from scratch
    if "scratch" not in args.skip:
        sc = cfg["scratch"]
        cache = D / "cache"
        size = sc["img_size"] + 16
        imgs = {s.name: S.load_image_tensor(s.image_paths(), size, None if args.quick else cache / f"{s.name}_{size}.pt")
                for s in (tr, va, te)}
        with timer("scratch_train", times):
            model, vocab, hist = S.train_scratch(sc, tr, imgs["train"], va, imgs["val"], evaluate, seed=cfg["seed"], log=log)
        save_json(hist, R / "scratch_history.json")
        torch.save(model.state_dict(), D / "scratch_dual_encoder.pt")
        zi, zt = S.embed(model, imgs["test"], vocab.encode(te.captions), sc["img_size"])
        n_params = sum(p.numel() for p in model.parameters())
        record("B2: CNN+GRU dual encoder (from scratch)", zi, zt, {"params_M": n_params / 1e6})

    # ------------------------------------------------------------ Improvement 1: CLIP zero-shot + FAISS
    mm = cfg["main_model"]
    enc = (mm["arch"], mm["pretrained"])
    feats = {}
    for s in (tr, va, te):
        t0 = time.perf_counter()
        feats[s.name] = (cached_features(D, enc, "img", s, batch_size=cfg["batch_size"]),
                         cached_features(D, enc, "txt", s, template=mm["template"]))
        times[f"clip_encode_{s.name}"] = time.perf_counter() - t0
    rep_zs, r_t2i_zs, r_i2t_zs = record("CLIP ViT-B/32 zero-shot + FAISS", *feats["test"])
    _, _, _, I_t2i, I_i2t = rank_all(*feats["test"], te)
    np.savez_compressed(R / "main_ranks.npz", r_t2i=r_t2i_zs, r_i2t=r_i2t_zs,
                        top_t2i=I_t2i[:, :10], top_i2t=I_i2t[:, :10])

    # ------------------------------------------------------------ Improvement 2: CLIP + residual adapter
    adapters = {}
    if "adapter" not in args.skip:
        with timer("adapter_train", times):
            ad, hist = train_adapter(cfg["adapter"], *feats["train"], tr.cap2img, *feats["val"], va, evaluate,
                                     seed=cfg["seed"], log=log)
        save_json(hist, R / "adapter_history.json")
        adapters[1.0] = ad
        img, txt = ad.transform(*feats["test"])
        rep_ad, r_t2i_ad, r_i2t_ad = record("CLIP ViT-B/32 + residual adapter (fine-tuned)", img, txt)
        np.savez_compressed(R / "adapter_ranks.npz", r_t2i=r_t2i_ad, r_i2t=r_i2t_ad)
        torch.save(ad.state_dict(), D / "adapter_vitb32.pt")

    main_df = pd.DataFrame(rows)
    if args.skip and (R / "main_results.csv").exists():  # partial re-run: keep rows of skipped methods
        old = pd.read_csv(R / "main_results.csv")
        main_df = pd.concat([old[~old.method.isin(main_df.method)], main_df])
        old_curves = load_json(R / "recall_curves.json")
        curves = {**old_curves, **curves}
    order = ["B1", "B2", "CLIP ViT-B/32 zero", "CLIP ViT-B/32 +"]
    main_df["_o"] = [next(i for i, p in enumerate(order) if m.startswith(p)) for m in main_df.method]
    main_df = main_df.sort_values("_o").drop(columns="_o")
    curves = {m: curves[m] for m in main_df.method if m in curves}
    main_df.to_csv(R / "main_results.csv", index=False)
    (R / "main_results.md").write_text(main_df[MAIN_COLS].round(2).to_markdown(index=False), encoding="utf-8")
    save_json(curves, R / "recall_curves.json")

    # ------------------------------------------------------------ A1: backbone / pre-training data
    if "a1" not in args.skip:
        a1 = []
        for arch, pre in cfg["ablations"]["backbones"]:
            img = cached_features(D, (arch, pre), "img", te, batch_size=cfg["batch_size"])
            txt = cached_features(D, (arch, pre), "txt", te)
            rep = evaluate(img, txt, te)
            a1.append({"backbone": arch, "pretrained": pre, "dim": img.shape[1], **rep})  # speed: scripts/benchmark_speed.py
            log(f"  [A1] {arch}/{pre}: RSUM={rep['RSUM']:.1f}")
        pd.DataFrame(a1).to_csv(R / "ablation_A1_backbone.csv", index=False)

    # ------------------------------------------------------------ A2: prompt template
    if "a2" not in args.skip:
        a2 = []
        for tpl in cfg["ablations"]["templates"]:
            txt = cached_features(D, enc, "txt", te, template=tpl)
            rep = evaluate(feats["test"][0], txt, te)
            a2.append({"template": tpl, **rep})
            log(f"  [A2] '{tpl}': RSUM={rep['RSUM']:.1f}")
        pd.DataFrame(a2).to_csv(R / "ablation_A2_template.csv", index=False)

    # ------------------------------------------------------------ A3: FAISS index type (large gallery)
    if "a3" not in args.skip:
        gal = np.concatenate([feats["train"][0], feats["val"][0], feats["test"][0]])
        offset = len(tr.images) + len(va.images)
        gt = te.cap2img + offset
        q = feats["test"][1]
        _, I_exact, _ = search(build_index(gal), q, 10)
        a3 = []
        for spec in cfg["ablations"]["faiss"]:
            t0 = time.perf_counter()
            index = build_index(gal, spec, seed=cfg["seed"])
            build_s = time.perf_counter() - t0
            search(index, q[:50], 10)  # warm-up
            lat = []
            for _ in range(3):
                _, I, dt = search(index, q, 10)
                lat.append(dt)
            r = ranks_t2i(I, gt)
            overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, I_exact)]) * 100
            a3.append({"index": spec_name(spec), "gallery": len(gal), **summarize(r, "t2i_"),
                       "recall@10_vs_exact_%": overlap, "ms_per_query": np.median(lat) * 1e3,
                       "build_s": build_s, "index_MB": index_bytes(index) / 2**20})
            log(f"  [A3] {spec_name(spec)}: R@1={a3[-1]['t2i_R@1']:.1f} {a3[-1]['ms_per_query']:.3f} ms/q")
        pd.DataFrame(a3).to_csv(R / "ablation_A3_faiss.csv", index=False)

    # ------------------------------------------------------------ A4: amount of training data
    if "a4" not in args.skip:
        a4 = []
        for frac in cfg["ablations"]["train_fractions"]:
            n = max(10, int(round(frac * len(tr.images))))
            if frac not in adapters:
                adapters[frac], _ = train_adapter(cfg["adapter"], *feats["train"], tr.cap2img, *feats["val"], va,
                                                  evaluate, n_images=n, seed=cfg["seed"], log=log)
            rep = evaluate(*adapters[frac].transform(*feats["test"]), te)
            a4.append({"train_images": n, "fraction": frac, "method": "CLIP + adapter", **rep})
            if "classical" not in args.skip:
                m = C.ClassicalRetriever(cfg["classical"], cfg["seed"]).fit(raw["train"], tr, n_images=n)
                rep = evaluate(m.embed_images(raw["test"]), m.embed_texts(te.captions), te)
                a4.append({"train_images": n, "fraction": frac, "method": "Classical CCA", **rep})
            log(f"  [A4] n={n} done")
        a4.append({**rep_zs, "train_images": 0, "fraction": 0.0, "method": "CLIP + adapter"})  # zero-shot = 0 images
        pd.DataFrame(a4).to_csv(R / "ablation_A4_train_size.csv", index=False)

    save_json(times, R / "timings.json")
    log("All experiments done. Results in " + str(R))


if __name__ == "__main__":
    main()
