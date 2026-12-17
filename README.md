# Cross-Modal Retrieval: Image ↔ Text with CLIP / OpenCLIP + FAISS

## 1. Project title and group members

**Computer Vision & Deep Learning (MESIIN595126) — Final project, Topic 5**

| Member | Role (details in §10) |
|---|---|
| Timothée JOLIOT | data pipeline, CLIP + FAISS retrieval, ablations A1 & A3, live demo |
| *Member 2 — to fill* | baselines B1 (classical CCA) & B2 (CNN + GRU from scratch), ablation A4 |
| *Member 3 — to fill* | CLIP adapter (transfer learning), ablation A2, failure analysis, README & figures |

**TL;DR** — On the Flickr8k test split (1,000 images / 5,000 captions), a frozen **CLIP ViT-B/32 + FAISS** retrieves the
right image for **53.7 %** of captions at rank 1, against **5.7 %** for a CNN+GRU dual encoder trained from scratch and
**2.3 %** for a tuned classical SIFT/colour + TF-IDF + CCA pipeline. A light **residual adapter** trained in 18 s on
CPU brings CLIP to **61.2 %** (RSUM 481 → 508). Everything runs on a laptop CPU with one command.

---

## 2. Task definition and motivation

**Cross-modal retrieval** = given a query in one modality, rank the items of a gallery in the other modality:

* **Text → Image (T2I)**: a sentence queries the 1,000 test images (one relevant image per caption).
* **Image → Text (I2T)**: an image queries the 5,000 test captions (a hit is any of its 5 human captions).

It is the engine behind photo search, e-commerce search, dataset curation and the "retrieve" step of retrieval-augmented
VLMs. It is hard because pixels and words live in different spaces: we need a **shared embedding space** in which cosine
similarity means "same meaning".

**Link to the course** (slide numbers = page numbers of the PDFs on DVL):

| Course content | Where we use it |
|---|---|
| Lecture 1 *cours1_CV.pdf*, slides 40–47 — Era 2 hand-crafted features (SIFT s.41–42, HOG s.43–44, the hand-crafted pipeline s.47) | Baseline B1 (colour histogram + SIFT bag-of-visual-words) |
| Lecture 1, slides 82–89 — Vision Transformer (patches, positional encoding, [CLS], ViT vs CNN) | CLIP image encoders ViT-B/32, B/16, L/14 vs RN50 (ablation A1) |
| Lecture 1, slides 96–97 — pre-training & fine-tuning, zero-shot / few-shot; slides 101–104 — CLIP: connecting vision and language | Zero-shot CLIP (I1) and transfer learning with adapters (I2, ablation A4) |
| Lecture 3 *From Images to Language and Time*, slides 8–12 — image embeddings, cosine similarity | All systems: L2-normalised embeddings, inner-product search |
| Lecture 3, slides 15–17 — the image-retrieval pipeline, where retrieval is used, Precision@K / Recall@K | Our pipeline (encode gallery once → index → query) and metrics |
| Lecture 3, slides 20–25, 27, 29 — "queries must be images" limit, two encoders one space, 400M pairs, N×N similarity matrix, InfoNCE, temperature | CLIP; the same InfoNCE loss is used to train B2 and the adapter |
| Lecture 3, slides 32–33 — prompt templates matter / prompt ensembling | Ablation A2 (prompt template applied to captions) |
| Lecture 3, slides 35–38 — retrieval with CLIP in both directions; failure 1: counting & spatial relations; failure 2: composition & negation; gaps and bias | T2I + I2T evaluation; failure-case analysis (§8) |

## 3. Dataset

**Flickr8k** (Hodosh, Young & Hockenmaier, *JAIR* 2013) — 8,091 Flickr photos of everyday scenes, each with 5
crowd-sourced captions (40,455 captions).

| | images | captions |
|---|---|---|
| train (`Flickr_8k.trainImages.txt`) | 6,000 | 30,000 |
| val (`Flickr_8k.devImages.txt`) | 1,000 | 5,000 |
| test (`Flickr_8k.testImages.txt`) | 1,000 | 5,000 |

* **Why**: the standard image–sentence retrieval benchmark (also used with Flickr30k / MS-COCO), small enough (1.1 GB) to
  run every experiment on a CPU, and the official split + 5 captions per image give an unambiguous protocol.
  91 images belong to no official split and are not used.
* **Split usage**: train = fitting B1/B2/adapter; **val = all hyper-parameter choices and early stopping**; **test =
  reported numbers only** (never used for training or model selection).
* **Licence**: images are Flickr photos distributed by the University of Illinois for **non-commercial research
  purposes only**; captions under the same terms. Not redistributed here — `scripts/download_data.py` fetches the
  public mirror <https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k>.

![examples](figures/dataset_examples.png)

## 4. Methods: baselines and improvement

All four systems share **the same split, the same FAISS evaluation code and the same metrics**.

| | Method | Era | Trained on Flickr8k? |
|---|---|---|---|
| **B1** | HSV colour histogram (512 bins) + RootSIFT bag-of-visual-words (k-means, 512 words, TF-IDF) ↔ caption TF-IDF, joined by **regularised CCA** (PCA 256 → CCA). CCA dimension, regularisation and eigenvalue power are grid-searched on **val** (36 configs). | 2 (classical) | yes (train) |
| **B2** | **Dual encoder from scratch**: 5-block CNN (Conv-BN-ReLU-MaxPool, 112 px) → 256-d; word embeddings + bi-GRU → 256-d; symmetric **InfoNCE** with learnable temperature (same loss as CLIP). Random-crop + brightness augmentation, AdamW + OneCycle, 25 epochs, best epoch on val. 3.7 M parameters. | 3 (CNN) | yes (train) |
| **I1** | **CLIP ViT-B/32** (OpenAI weights, 400 M pairs) zero-shot. Images and captions encoded once, L2-normalised, indexed with **FAISS `IndexFlatIP`** (exact cosine). | 4–5 (ViT, foundation model) | no |
| **I2** | **CLIP + residual adapters** (transfer learning): `f(x) = norm(x + α·MLP(x))` on each modality (512→512→512, GELU, dropout 0.1), α learnable (init 0.1, so training starts *exactly* at zero-shot CLIP), InfoNCE on the frozen train features, 30 epochs, best epoch on val. ≈ 1 M trainable parameters, 18 s on CPU. Inspired by CLIP-Adapter (Gao et al., 2021). | 4–5 | yes (train) |

FAISS is used for **every** system; ablation A3 compares exact and approximate indexes (IVF, HNSW, PQ, IVF-PQ).

**Metrics** (held-out test split, 3+ as required): Recall@1/5/10 in both directions, **MRR**, **median rank** (MedR)
and mean rank, RSUM (= sum of the six recalls), plus speed (ms / query, images / s) and index memory.

## 5. How to run

Tested with **Python 3.12.16**, Windows 11 / Linux, **CPU only** (AMD Ryzen AI 7 350, 8 cores, 32 GB RAM). No GPU needed.

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

bash run.sh --quick     # ~5 min demo on a random subset (600 train / 150 val / 200 test images) -> results/quick/
bash run.sh             # full pipeline: every number, table and figure of this README (~75 min on CPU)
# Windows PowerShell:  .\run.ps1 --quick   /   .\run.ps1
```

`run.sh` = download data (1.1 GB, once) → `python -m cmr.run_all` (all experiments) → `python -m cmr.failures`
(failure analysis) → `python -m cmr.make_figures`. Seeds are fixed (`seed: 42` in `configs/default.yaml`).
Pretrained weights are downloaded automatically by OpenCLIP from the Hugging Face Hub
([openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32),
[laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)).

Approximate full-run times on our CPU: classical features 2.6 min + CCA tuning 4 min, B2 training 33 min, CLIP ViT-B/32
encoding of all 8k images + 40k captions 18 min, ablation A1 (4 extra backbones on the test split) ~15 min,
everything else < 2 min. Features are cached in `data/features/`, so re-runs are fast.

**Interactive demo** (used in the video):

```bash
python scripts/demo.py --text "two dogs playing in the snow"                 # text -> image (test gallery)
python scripts/demo.py --image data/raw/Flicker8k_Dataset/3385593926_d3e9c21170.jpg --gallery all --index hnsw
```

Notebook walkthrough: [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb). CPU speed of each backbone:
`python scripts/benchmark_speed.py`.

```
configs/   default.yaml (all hyper-parameters), failure_cases.yaml (analysed failures)
src/cmr/   data.py, metrics.py, index.py (FAISS), clip_encoder.py, adapter.py, evaluate.py,
           baselines/classical.py, baselines/scratch.py, run_all.py, failures.py, make_figures.py
scripts/   download_data.py, demo.py, benchmark_speed.py, export_summary.py, make_notebook.py
results/   CSV / JSON / Markdown tables      figures/   all plots and failure-case panels
presentation/  slides (.pptx), video script, slide generator
```

## 6. Results

Flickr8k **test** split, 1,000 images / 5,000 captions (`results/main_results.csv`). Chance level: R@1 = 0.1 % (T2I),
MedR ≈ 500.

| Method | I2T R@1 | I2T R@5 | I2T R@10 | I2T MRR | I2T MedR | T2I R@1 | T2I R@5 | T2I R@10 | T2I MRR | T2I MedR | RSUM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 Colour + SIFT-BoW / TF-IDF + CCA | 3.3 | 9.1 | 13.2 | 7.1 | 134 | 2.3 | 9.2 | 15.1 | 6.7 | 93 | 52.1 |
| B2 CNN + GRU dual encoder (from scratch) | 6.6 | 21.3 | 30.6 | 14.5 | 35.5 | 5.7 | 17.9 | 26.5 | 12.7 | 39 | 108.6 |
| CLIP ViT-B/32 zero-shot + FAISS | 70.7 | 91.8 | 95.6 | 79.9 | **1** | 53.7 | 80.6 | 88.8 | 65.9 | **1** | 481.2 |
| **CLIP ViT-B/32 + residual adapter** | **76.5** | **93.9** | **97.4** | **84.4** | **1** | **61.2** | **86.4** | **92.8** | **72.3** | **1** | **508.1** |

![main results](figures/main_results.png)
![recall curves](figures/recall_at_k_curves.png)

* **CLIP ≫ baselines.** Zero-shot CLIP is ~9× better than the best baseline at R@1 and brings the median rank of the
  correct image from 39 (B2) / 93 (B1) down to 1. B2 learns real cross-modal alignment (×2 RSUM over B1) but 6,000
  images are far too few to learn visual concepts from scratch (train loss falls from 4.7 to 1.3 while val RSUM
  saturates around 105, see `figures/training_curves.png`).
* **Transfer learning helps.** The adapter adds +7.5 R@1 (T2I) and +5.8 R@1 (I2T) while keeping the CLIP encoders
  frozen: it adapts CLIP to the Flickr8k caption style (short, people/dog/sport-centric).
* **Speed** (CPU): encoding a text query with ViT-B/32 takes ≈ 21 ms, an image ≈ 33 ms; an exact FAISS search over
  the 8,000 Flickr8k images takes **0.02 ms** per query — retrieval cost is dominated by the encoder, not the search.

## 7. Ablation studies

Each ablation changes **one** factor; everything else is the I1 setting (CLIP ViT-B/32 OpenAI, template `"{}"`, exact
FAISS, test split).

### A1 — Backbone size and pre-training data (`results/ablation_A1_backbone.csv`, `results/speed_backbones.csv`)

| Backbone | Pre-training | Params | img / s (CPU) | I2T R@1 | T2I R@1 | T2I MRR | RSUM |
|---|---|---|---|---|---|---|---|
| RN50 | OpenAI 400M | 102 M | 20.1 | 69.3 | 51.1 | 63.5 | 472.6 |
| ViT-B/32 | OpenAI 400M | 151 M | 30.5 | 70.7 | 53.7 | 65.9 | 481.2 |
| ViT-B/16 | OpenAI 400M | 150 M | 8.5 | 72.2 | 57.1 | 68.6 | 490.9 |
| ViT-L/14 | OpenAI 400M | 428 M | 2.0 | 77.8 | 61.4 | 72.4 | 510.0 |
| ViT-B/32 | **LAION-2B** | 151 M | 31.3 | **78.2** | **62.2** | **72.9** | **510.6** |

![A1](figures/ablation_A1_backbone.png)

Smaller patches (B/16 vs B/32, +9.7 RSUM) and a bigger model (L/14, +28.8) both help, at a large CPU cost (L/14 is 15×
slower). Most striking: **the same ViT-B/32 trained on 5× more data (LAION-2B) matches ViT-L/14** — pre-training data
matters as much as model size, and here it is free at inference time.

### A2 — Prompt template applied to the captions (`results/ablation_A2_template.csv`)

| Template | I2T R@1 | T2I R@1 | RSUM |
|---|---|---|---|
| `{}` (raw caption) | 70.7 | 53.7 | 481.2 |
| `a photo of {}` | 72.1 | 55.0 | 486.0 |
| `a picture of {}` | **72.6** | **55.4** | **486.4** |
| `a blurry photo of {}` | 69.5 | 46.4 | 463.5 |
| `{} .` | 69.2 | 54.8 | 482.1 |

![A2](figures/ablation_A2_template.png)

Even with full sentences, wording matters (L3 s.32): "a picture of …" mimics CLIP's alt-text pre-training
distribution and adds +5 RSUM for free, while a misleading prompt ("blurry") costs −18 RSUM, mostly in T2I
(−7.3 R@1) because every query is pushed towards low-quality images.

### A3 — FAISS index type (`results/ablation_A3_faiss.csv`)

Harder setting: gallery = **all 8,000 Flickr8k images**, queries = the 5,000 test captions (ground truth among 8k).

| Index | T2I R@1 | T2I R@10 | top-10 overlap with exact | ms / query | build (s) | memory (MB) |
|---|---|---|---|---|---|---|
| Flat (exact) | 28.4 | 63.1 | 100 % | 0.019 | 0.01 | 15.6 |
| IVF nlist=64, nprobe=1 | 16.2 | 34.2 | 44 % | 0.004 | 0.06 | 15.8 |
| IVF nlist=64, nprobe=4 | 24.6 | 53.0 | 77 % | 0.007 | 0.06 | 15.8 |
| IVF nlist=64, nprobe=16 | 28.2 | 62.1 | 96 % | 0.021 | 0.06 | 15.8 |
| HNSW M=32, efSearch=16 | 25.6 | 55.4 | 79 % | 0.004 | 0.15 | 17.7 |
| HNSW M=32, efSearch=64 | 27.8 | 61.4 | 95 % | 0.012 | 0.14 | 17.7 |
| PQ m=32 (8 bit) | 13.8 | 41.1 | 40 % | 0.035 | 0.76 | 0.7 |
| IVF-PQ nlist=64, nprobe=8, m=32 | 14.2 | 42.8 | 43 % | 0.011 | 0.85 | 0.9 |

![A3](figures/ablation_A3_faiss.png)

R@1 drops from 53.7 % (1k gallery) to 28.4 % (8k gallery): more distractors, many near-duplicates. HNSW (ef=64) and
IVF (nprobe=16) recover ≥ 95 % of the exact top-10; PQ compresses the index ~21× but its 32-byte codes lose half of
the accuracy. At 8k items exact search is already sub-millisecond, so approximate indexes only pay off at millions of
items (or with tight memory budgets for PQ).

### A4 — Amount of training data (`results/ablation_A4_train_size.csv`)

| # train images (×5 captions) | 0 | 300 | 600 | 1,500 | 3,000 | 6,000 |
|---|---|---|---|---|---|---|
| CLIP + adapter, RSUM | 481.2 (zero-shot) | 494.6 | 499.1 | 503.6 | 507.9 | 508.1 |
| Classical CCA (B1), RSUM | — | 19.8 | 22.8 | 31.1 | 45.8 | 52.1 |

![A4](figures/ablation_A4_train_size.png)

With only **300 images** the adapter already gains +13 RSUM over zero-shot, and it saturates around 3,000 images. The
classical pipeline is near chance with few images and is still improving at 6,000: foundation models make
retrieval *data-efficient*, which is the main promise of Era 5 (L1 s.96–97).

Extra (baseline feature ablation, `results/ablation_classical_features.csv`): colour only RSUM 44.5, SIFT-BoW only 23.5,
both 52.1 — on Flickr8k, global colour layout is a stronger cue than local gradients.

## 8. Failure cases

**Quantitative view** — each test caption is tagged automatically (`src/cmr/failures.py`) and T2I R@1 is computed per tag:

| Phenomenon | # captions | R@1 zero-shot | R@1 adapter |
|---|---|---|---|
| all captions | 5,000 | 53.7 | 61.2 |
| counting words (two, several…) | 1,109 | 58.3 | 65.9 |
| colour words | 1,719 | 59.5 | 66.9 |
| spatial words (left, behind…) | 492 | 63.8 | 68.9 |
| "dog" | 1,118 | 44.2 | 51.2 |
| sport / action verbs | 1,728 | 45.3 | 53.5 |
| short captions (≤ 6 words) | 260 | 36.2 | 40.4 |

![phenomena](figures/failure_phenomena.png)

Surprise: captions with counts, colours or spatial words are *easier* than average — they are longer and more
specific. The hardest queries are **short/generic captions** and **over-represented categories** (dogs, sports) where
the gallery contains many near-duplicates. The counting/spatial weaknesses of CLIP (L3 s.36–37) show up when those
words are the *only* discriminative cue, as in the cases below.

**How the cases were selected** — not cherry-picked: a fixed random permutation (seed 42) of all test queries is
walked and the first **40 T2I and 10 I2T R@1 misses** are kept (`results/failure_random_sample_*.csv`, panels in
`figures/failures/random_sample/`). We inspected all 50 by hand and kept **one representative per distinct failure
type** (ranks 7 to 95). Green frame = ground truth, red = wrong retrieval.

### Case 1 — Under-specified query / near-duplicates (T2I, ground truth at rank 95)
![case1](figures/failures/case1_under_specified_query_near_duplicates.png)
"A dog trots with a ball in its mouth" is generic and Flickr8k contains dozens of such dogs: retrieved #2 and #5 do
match the sentence but count as errors since only one image is labelled relevant (benchmark false negatives). The
ground-truth photo is also heavily HDR-processed with an unusual toy — a small domain shift. *Fix*: report R@5/10,
use multi-positive benchmarks (ECCV-Caption), encourage more specific queries / diversify results.

### Case 2 — Counting (T2I, rank 35)
![case2](figures/failures/case2_counting.png)
"A brown dog jumps through **three hoops**": CLIP encodes "dog + jump + obstacle" but neither the number nor the
exact object (hoops vs agility bars). Alt-text pre-training rarely requires counting (L3 s.36). *Fix*: re-rank the
top-k with an open-vocabulary detector that counts objects (Grounding DINO, L2), or fine-tune with number-only hard negatives.

### Case 3 — Composition / multiple entities (T2I, rank 17)
![case3](figures/failures/case3_composition_multiple_entities.png)
"A couple walk along a street while the man carries a toddler over one shoulder": the single global vector keeps the
dominant scene (people walking in a street) and loses the relation man–carries–toddler; the toddler is small and
partly occluded. CLIP behaves like a bag of concepts (L3 s.37). *Fix*: cross-attention re-ranker (BLIP ITM) or
region-level matching.

### Case 4 — Small object + attribute binding (T2I, rank 10)
![case4](figures/failures/case4_small_object_attribute_binding.png)
"A boy wearing a white shirt and **pink shoelaces** jumping on a railing": all top-5 images show a boy in a white
shirt jumping; the discriminative details are a few pixels at 224×224 and are not bound to the right object. *Fix*:
higher resolution / smaller patches (B/16 and L/14 improve R@1 in A1), multi-crop embeddings, attribute-aware re-ranking.

### Case 5 — Dataset prior vs action (I2T, best ground-truth caption at rank 15)
![case5](figures/failures/case5_dataset_prior_vs_action_image_to_text.png)
A greyhound **sniffing the snow** is described with greyhound-**racing** captions: in Flickr8k almost every
greyhound caption is about racing, so the breed→racing association outweighs the visible action. *Fix*: in-domain
fine-tuning with diverse actions (the adapter raises R@1 on action captions from 45 % to 53 %), hard negatives that
share the object but differ in the action.

### Case 6 — Fine-grained interaction (T2I, rank 7)
![case6](figures/failures/case6_fine_grained_interaction.png)
"The boy is whispering in the girl's ear": hugs and kisses (two faces close together) are retrieved instead —
CLIP finds close interactions but cannot tell which one; the child wearing a hat and scarf also makes "girl" hard to
verify (label ambiguity). *Fix*: larger backbones (A1), verb-focused hard negatives, VLM re-ranking.

## 9. Lessons learned

1. **Pre-training dominates.** 400 M image–text pairs beat anything we can learn from 6k images (×9 at R@1); the
   best use of a small labelled set is to *adapt* a foundation model, not to train from scratch (A4).
2. **Fair baselines take work.** Tuning the CCA on val doubled B1's RSUM (29.7 → 52.1); without it the comparison
   would have been unfair. Same split, same metrics, same index code for every method.
3. **Data ≈ size.** LAION-2B ViT-B/32 ≈ OpenAI ViT-L/14 at 1/15 of the CPU cost (A1); prompt wording is a free +5 RSUM (A2).
4. **Indexing is cheap at this scale.** Encoders cost milliseconds, FAISS search microseconds; approximate
   indexes trade accuracy for speed/memory that only matters at much larger scale (A3).
5. **Read the failures, not only the metrics.** Many "errors" are correct images missing from the single-positive
   ground truth; the real weaknesses are fine-grained: counts, small attributes, relations between entities, verbs.
6. **Engineering details matter.** OpenAI CLIP weights need QuickGELU activations in OpenCLIP (`force_quick_gelu`),
   features must be cached consistently (we store fp16 and use the same values everywhere), and sampling of failure
   cases must be stable to be reproducible.

## 10. Individual contributions

| Member | Work |
|---|---|
| **Timothée JOLIOT** | Dataset download & split loader (`data.py`, `download_data.py`), CLIP/OpenCLIP feature extraction & caching (`clip_encoder.py`), FAISS indexing and evaluation protocol (`index.py`, `metrics.py`, `evaluate.py`), ablations A1 (backbones, speed benchmark) and A3 (FAISS indexes), demo script & notebook, `run.sh`. |
| ***Member 2 — to fill*** | Baseline B1: colour histograms, RootSIFT BoVW, TF-IDF, regularised CCA and val tuning (`baselines/classical.py`); baseline B2: CNN + GRU dual encoder and InfoNCE training (`baselines/scratch.py`); ablation A4 (training-set size). |
| ***Member 3 — to fill*** | CLIP residual adapter (`adapter.py`), ablation A2 (prompt templates), failure-case protocol, tagging and analysis (`failures.py`, `configs/failure_cases.yaml`), figures (`make_figures.py`), README and slides. |

## 11. References and third-party code

* A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
* G. Ilharco et al., **OpenCLIP**, <https://github.com/mlfoundations/open_clip> (MIT) — model definitions & pretrained weights loading.
* M. Cherti et al., *Reproducible scaling laws for contrastive language-image learning* (LAION-2B OpenCLIP), CVPR 2023.
* J. Johnson, M. Douze, H. Jégou, *Billion-scale similarity search with GPUs* — **FAISS**, <https://github.com/facebookresearch/faiss> (MIT).
* M. Hodosh, P. Young, J. Hockenmaier, *Framing Image Description as a Ranking Task* (Flickr8k, KCCA baseline), JAIR 2013.
* Y. Gong et al., *A Multi-View Embedding Space for Modeling Internet Images, Tags, and their Semantics* (eigenvalue-weighted CCA), IJCV 2014.
* D. Lowe, *Distinctive Image Features from Scale-Invariant Keypoints* (SIFT), IJCV 2004; R. Arandjelović & A. Zisserman, *Three things everyone should know…* (RootSIFT), CVPR 2012.
* A. van den Oord et al., *Representation Learning with Contrastive Predictive Coding* (InfoNCE), 2018.
* P. Gao et al., *CLIP-Adapter: Better Vision-Language Models with Feature Adapters*, IJCV 2023.
* A. Karpathy & L. Fei-Fei, *Deep Visual-Semantic Alignments for Generating Image Descriptions* (retrieval protocol), CVPR 2015.
* Course material: R. He, *Computer Vision and Deep Learning*, ESILV 2026–2027, Lectures 1 and 3 (slides cited in §2).

**Third-party code used**: PyTorch, OpenCLIP, FAISS, scikit-learn (PCA, MiniBatchKMeans, TfidfVectorizer), OpenCV (SIFT,
colour histograms), NumPy, pandas, matplotlib, pptxgenjs (slides). No code was copied from other projects: every file
in `src/`, `scripts/` and `presentation/` was written for this project; the libraries above are only imported.
