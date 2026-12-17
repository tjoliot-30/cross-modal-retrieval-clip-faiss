# Video script — 3 speakers, ~15 min

_~1606 words ≈ 10.7 min of speech at 150 words/min, plus demo actions._

**Speakers**: **A** = Timothée JOLIOT · **B** = Member 2 · **C** = Member 3 (replace the names in `presentation/team.json` and rebuild the slides).

**Rules from the brief**: 10–15 min; every member on camera and speaking; the live demo must show code running (4:00–7:00).

**Recording tips**: record with slides shared + small webcam bubble of whoever speaks (Teams/Zoom/OBS). Run `bash run.sh` once *before* recording so the feature caches exist and the demo is fast. For the demo, have a terminal open in the repo with the venv activated.

| Section required | Time | Slides | Speaker |
|---|---|---|---|
| Problem & course link | 0:00–1:30 | 1–3 | A |
| Method | 1:30–4:00 | 4–7 | B, C |
| Live code demo | 4:00–7:00 | 8 | A |
| Results & ablations | 7:00–10:30 | 9–13 | C, A |
| Failure cases | 10:30–13:00 | 14–17 | B, C |
| Lessons & contributions | 13:00–15:00 | 18–19 | all |

## Live demo commands (slide 8)

```bash
bash run.sh --quick                     # pipeline on a subset (~5 min: start it, then cut / speed up in editing)
python scripts/demo.py --text "two dogs playing in the snow"
python scripts/demo.py --image data/raw/Flicker8k_Dataset/3385593926_d3e9c21170.jpg --gallery all --index hnsw
jupyter notebook notebooks/walkthrough.ipynb
```

## Script, slide by slide

### Slide 1 — 0:00–0:20 — A — Timothée (on camera)

Hi everyone, we are Timothée, [Member 2] and [Member 3]. Our project is topic 5: cross-modal retrieval. In the next fifteen minutes we show how we search images with sentences and sentences with images, using CLIP and FAISS, and how this compares with two baselines we built ourselves.

### Slide 2 — 0:20–1:00 — A — Timothée

The task has two directions. Text-to-image: a caption queries a gallery of one thousand test images, and exactly one of them is the right one. Image-to-text: an image queries five thousand captions, and any of its five human captions counts as a hit. This is what powers photo search, e-commerce search, or the retrieve step of a RAG pipeline. The difficulty is that pixels and words live in different spaces. As we saw in Lecture 3, slides 9 to 12, we need an embedding space where cosine similarity means same meaning — and then retrieval is exactly the pipeline of slide 15: encode the gallery once, index it, encode the query, take the top-k.

### Slide 3 — 1:00–1:30 — A — Timothée

Our project follows the history of the course. Our first baseline lives in Era 2: hand-crafted features like SIFT and colour histograms, Lecture 1 slides 40 to 47. The second is a small CNN trained from scratch. Our improvement uses Era 4 and 5: Vision Transformer encoders, Lecture 1 slides 82 to 89, and CLIP, the foundation model of Lecture 1 slides 101 to 104 and Lecture 3 slides 21 to 35. We also directly test three ideas from Lecture 3: prompt templates, the InfoNCE loss, and the known failure modes of CLIP.

### Slide 4 — 1:30–2:00 — B — [Member 2] (on camera)

We use Flickr8k: 8,091 Flickr photos with five captions each, so about 40 thousand captions. We use the official split: 6,000 training images, 1,000 for validation and 1,000 for test. Validation is used for every hyper-parameter choice and early stopping; the test set is only used for the numbers we report. The data is for non-commercial research use and is downloaded by a script, not stored on GitHub.

### Slide 5 — 2:00–2:30 — B — [Member 2]

We compare four systems on exactly the same data, split, index code and metrics. B1 is classical. B2 is a neural network trained from scratch. I1 is CLIP zero-shot, and I2 is CLIP plus a small adapter trained on Flickr8k. For every system we normalise the embeddings and search with a FAISS inner-product index, then compute Recall at 1, 5 and 10, the mean reciprocal rank and the median rank.

### Slide 6 — 2:30–3:15 — B — [Member 2]

For B1, images are described by an HSV colour histogram and a bag of 512 SIFT visual words; captions by TF-IDF. The two spaces are linked with Canonical Correlation Analysis, the classical approach used by the authors of Flickr8k. To make it a fair baseline, we grid-searched the CCA dimension and regularisation on validation: this alone doubled its score. B2 is a dual encoder trained from scratch: a five-layer CNN for images and a bidirectional GRU for text, trained with the same symmetric InfoNCE loss as CLIP, Lecture 3 slide 25, with data augmentation and early stopping on validation.

### Slide 7 — 3:15–4:00 — C — [Member 3] (on camera)

Our improvement starts from CLIP ViT-B/32, pre-trained on 400 million image–text pairs. Zero-shot, we just encode the 1,000 images and 5,000 captions once and put them in a FAISS index. Then, for transfer learning, we keep both CLIP encoders frozen and train a residual adapter on each side: the output is the CLIP embedding plus alpha times a small MLP. Alpha starts small, so training starts exactly from zero-shot CLIP and cannot do worse at the start. It trains in 18 seconds on a laptop CPU.

### Slide 8 — 4:00–7:00 — A — Timothée (screen recording of terminal + notebook)

[SWITCH TO SCREEN RECORDING] Let me show the code running. First, bash run.sh --quick runs the whole pipeline on a subset in about five minutes: you can see the classical baseline, the CNN training epochs, then CLIP and the ablations. [Show the printed RSUM lines.] Now the demo script: python scripts/demo.py --text "two dogs playing in the snow". The query is encoded in about 20 milliseconds and FAISS searches the 1,000 images in a few microseconds; here are the top five. [Open figures/demo_t2i.png.] Now the other direction, with the whole 8,000-image gallery and an HNSW index: python scripts/demo.py --image <a test image> --gallery all --index hnsw, and we get the five closest captions with their cosine scores. Finally the notebook walkthrough shows the same steps cell by cell: load data, embeddings, FAISS index, metrics. [Scroll through notebooks/walkthrough.ipynb.] Everything is seeded and cached, and the README gives the exact running times.

### Slide 9 — 7:00–8:00 — C — [Member 3]

Here are the main results on the test set. The classical baseline reaches 2.3 percent Recall at 1 for text-to-image, the from-scratch network 5.7 percent. CLIP zero-shot jumps to 53.7 percent, and the adapter to 61.2 percent; in image-to-text, 76.5 percent. The median rank of the right image goes from 93 for the classical method and 39 for the CNN, down to 1 for CLIP. So the foundation model is about nine times better than our best baseline, and a few seconds of transfer learning add another 27 RSUM points.

### Slide 10 — 8:00–8:30 — C — [Member 3]

The Recall@K curves show that the gap is not only at rank 1: at K equals 50, the baselines still miss about half of the queries while CLIP finds nearly all of them. And speed is not a problem: an exact FAISS search over 8,000 images takes 0.02 milliseconds per query; the cost is dominated by encoding the query, about 20 milliseconds on CPU.

### Slide 11 — 8:30–9:15 — A — Timothée

Ablation A1 changes only the backbone. ResNet-50, ViT-B/32, ViT-B/16 and ViT-L/14 from OpenAI, and the same ViT-B/32 trained by LAION on 2 billion pairs. Smaller patches and bigger models help: L/14 gains almost 30 RSUM points, but it is 15 times slower on CPU. The interesting point: the small B/32 trained on five times more data matches L/14. Pre-training data matters as much as model size, and it is free at inference time.

### Slide 12 — 9:15–10:00 — C — [Member 3]

Ablation A2 changes only the wording added around each caption, as in Lecture 3 slide 32. A picture of… adds 5 RSUM points for free because it looks like CLIP's alt-text training data, while a misleading prompt like a blurry photo of… costs 18 points. Ablation A4 changes the amount of training data. With only 300 images the adapter already gains 13 points over zero-shot, and it saturates around 3,000 images, whereas the classical pipeline is close to chance with few images and is still improving at 6,000.

### Slide 13 — 10:00–10:30 — A — Timothée

Ablation A3 is about FAISS. We use the harder setting where the gallery is all 8,000 images. HNSW and IVF with enough probes keep about 95 percent of the exact top-10 while being faster; product quantisation divides memory by 21 but loses half the accuracy. At our scale exact search is already sub-millisecond, so approximate indexes would only pay off with millions of images.

### Slide 14 — 10:30–11:15 — B — [Member 2]

Now the failures. First a quantitative view: we tagged each caption automatically and computed Recall at 1 per tag. Surprisingly, captions with numbers, colours or spatial words are easier than average, because they are longer and more specific. The hardest are short, generic captions and very frequent categories like dogs and sports, where the gallery has many near-duplicates. To choose qualitative examples without cherry-picking, we walked a fixed random permutation of the test queries, kept the first 40 text-to-image and 10 image-to-text failures, looked at all of them, and kept one example per type of failure.

### Slide 15 — 11:15–11:55 — B — [Member 2]

Case one: a dog trots with a ball in its mouth. Images two and five also match the sentence: this is a false negative of the benchmark, which labels only one image, plus an HDR-edited ground-truth photo. Reporting R@5 and multi-positive labels would fix the evaluation. Case two, counting: a dog jumps through three hoops. CLIP retrieves dogs jumping over agility bars — it sees dog, jump, obstacle, but not three or hoops, exactly the counting limit of Lecture 3 slide 36. A detector such as Grounding DINO could re-rank the top-k.

### Slide 16 — 11:55–12:30 — C — [Member 3]

Case three, composition: a man carrying a toddler over one shoulder. The single global vector keeps people walking in a street and loses who carries whom — the bag-of-concepts problem of Lecture 3 slide 37; a cross-attention re-ranker would help. Case four: pink shoelaces. All retrieved images show a boy in a white shirt jumping; the shoelaces are a few pixels at 224 by 224, so higher resolution or smaller patches help, as ablation A1 showed.

### Slide 17 — 12:30–13:00 — C — [Member 3]

Case five, image-to-text: a greyhound sniffing the snow is described with racing captions, because in Flickr8k nearly every greyhound is racing: the dataset prior beats the visible action. Case six: whispering versus kissing or hugging — two faces close together look the same to CLIP. Both need hard negatives on verbs, or in-domain fine-tuning: our adapter already raises action captions from 45 to 53 percent.

### Slide 18 — 13:00–14:15 — All three (each says one or two lessons, on camera)

[A] First lesson: pre-training dominates; with 6,000 images, adapting a foundation model beats training from scratch by far. [B] Second: fair baselines take work — tuning the CCA on validation doubled its score, and we used the same split, metrics and index for everyone. [C] Third: data matters as much as size, and prompt wording is a free gain. [A] Fourth: at this scale indexing is cheap; the encoder is the bottleneck. [C] And finally: read the failures, not only the metrics — many errors are correct images missing from the labels, and the real weaknesses are counting, small attributes, relations and verbs.

### Slide 19 — 14:15–15:00 — All three (on camera together if possible)

[A] I built the data pipeline, the CLIP and FAISS retrieval, ablations A1 and A3 and the demo. [B] I implemented the two baselines, the classical CCA and the CNN trained from scratch, and ablation A4. [C] I worked on the adapter, ablation A2, the failure analysis, the figures and the README. [All] Everything is reproducible with one command from our GitHub repository. Thank you for watching!
