// Builds presentation/CrossModalRetrieval_slides.pptx from results/summary.json + figures/.
//   cd presentation && npm install pptxgenjs@3 && node build_slides.js
// Speaker notes of every slide contain the script (speaker + text), also in presentation/VIDEO_SCRIPT.md.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const S = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "summary.json"), "utf8"));
const FIG = (f) => path.join(ROOT, "figures", f);
const TEAM = JSON.parse(fs.readFileSync(path.join(__dirname, "team.json"), "utf8"));
const NOTES = JSON.parse(fs.readFileSync(path.join(__dirname, "notes.json"), "utf8"));

// ------------------------------------------------------------------ theme
const THEME = {
  name: "CrossModal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1E293B", lt1: "FFFFFF", dk2: "0F172A", lt2: "F1F5F9",
    accent1: "0D9488", accent2: "F97316", accent3: "6366F1", accent4: "E11D48",
    accent5: "0EA5E9", accent6: "84CC16", hlink: "0D9488", folHlink: "6366F1",
  },
};
const HEX = THEME.colors;
const MUTED = "64748B";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Cross-Modal Retrieval with CLIP + FAISS";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.2, w: 11.9, h: 1.6, fontSize: 40, bold: true,
      color: C.background1, fontFace: THEME.headFontFace, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.9, w: 11.9, h: 2.4, fontSize: 18,
      color: "CBD5E1", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.9, fontSize: 28, bold: true,
      color: C.text2, fontFace: THEME.headFontFace, valign: "middle", align: "left" }, text: "" } },
    { text: { text: "CV & Deep Learning · Final project · Topic 5 — Cross-modal retrieval", options: {
      x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: MUTED } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
});

let slideNo = 0;
function addSlide(master, section, title, notesKey) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (title) s.addText(title, { placeholder: "title" });
  slideNo += 1;
  const n = NOTES[notesKey];
  if (n) s.addNotes(`[${n.speaker}] (${n.time})\n\n${n.text}`);
  return s;
}
const fmt = (v, d = 1) => Number(v).toFixed(d);

function card(s, x, y, w, h, head, body, color, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: opts.fill || HEX.lt2 },
    line: { color: opts.fill || HEX.lt2 }, objectName: `card-${head}` });
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fill: { color }, line: { color } });
  s.addText(opts.badge || "", { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, align: "center", valign: "middle",
    fontSize: 14, bold: true, color: "FFFFFF", margin: 0, isTextBox: true });
  s.addText(head, { x: x + 0.9, y: y + 0.2, w: w - 1.1, h: 0.6, fontSize: 17, bold: true, color: HEX.dk2,
    valign: "middle", margin: 0, isTextBox: true });
  s.addText(body, { x: x + 0.3, y: y + 0.95, w: w - 0.6, h: h - 1.1, fontSize: opts.size || 14, color: HEX.dk1,
    valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 4 });
}
function bullets(items, size = 16) {
  return items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, fontSize: size,
    paraSpaceAfter: 6 } }));
}
function stat(s, x, y, w, value, label, color) {
  s.addText(value, { x, y, w, h: 0.9, fontSize: 44, bold: true, color, fontFace: THEME.headFontFace, margin: 0,
    isTextBox: true });
  s.addText(label, { x, y: y + 0.9, w, h: 0.7, fontSize: 13, color: MUTED, margin: 0, valign: "top", isTextBox: true });
}
function img(s, file, x, y, w, h, alt) {
  if (fs.existsSync(FIG(file))) s.addImage({ path: FIG(file), x, y, w, h, altText: alt || file,
    sizing: { type: "contain", w, h } });
}
const CHART_TXT = { catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 10, legendFontSize: 12, titleFontSize: 14,
  valGridLine: { color: "E2E8F0", size: 0.75 }, catGridLine: { style: "none" }, titleColor: HEX.dk1 };

const main = S.main;
const byPrefix = (p) => main.find((r) => r.method.startsWith(p));
const B1 = byPrefix("B1"), B2 = byPrefix("B2"), ZS = byPrefix("CLIP ViT-B/32 zero"), AD = byPrefix("CLIP ViT-B/32 +");
const SHORT = ["B1 Classical (SIFT+colour / TF-IDF + CCA)", "B2 CNN+GRU from scratch", "CLIP B/32 zero-shot", "CLIP B/32 + adapter"];

// ================================================================== 1. Title
pres.addSection({ title: "Introduction" });
{
  const s = addSlide("DARK", "Introduction", "Cross-Modal Retrieval: Image ↔ Text with CLIP + FAISS", "title");
  s.addText([
    { text: "Computer Vision & Deep Learning — Final project, Topic 5", options: { breakLine: true, fontSize: 20, color: "5EEAD4" } },
    { text: TEAM.members.map((m) => m.name).join("  ·  "), options: { breakLine: true, fontSize: 18 } },
    { text: "Flickr8k · OpenCLIP · FAISS · CPU-only, fully reproducible", options: { fontSize: 16, color: "94A3B8" } },
  ], { placeholder: "body" });
}

// ================================================================== 2. Problem
{
  const s = addSlide("CONTENT", "Introduction", "The task: search images with words, and words with images", "problem");
  card(s, 0.6, 1.5, 5.9, 2.4, "Text → Image (T2I)", "Query: a free-text sentence\nGallery: 1,000 test images\nOne relevant image per caption", HEX.accent1, { badge: "1" });
  card(s, 6.8, 1.5, 5.9, 2.4, "Image → Text (I2T)", "Query: an image\nGallery: 5,000 test captions\nA hit = any of its 5 human captions", HEX.accent2, { badge: "2" });
  s.addText([
    { text: "Why it matters: ", options: { bold: true } },
    { text: "photo search, e-commerce, dataset curation, accessibility — and the “retrieve” step of RAG / VLM pipelines." },
  ], { x: 0.6, y: 4.2, w: 12.1, h: 0.6, fontSize: 16, color: HEX.dk1, isTextBox: true, margin: 0 });
  s.addText([
    { text: "Why it is hard: ", options: { bold: true } },
    { text: "pixels and words live in different spaces → we need a shared embedding where cosine similarity means “same meaning” (L3, slides 9–12, 20)." },
  ], { x: 0.6, y: 4.9, w: 12.1, h: 0.9, fontSize: 16, color: HEX.dk1, isTextBox: true, margin: 0 });
  s.addText("Pipeline from the course (L3 slide 15): encode the gallery once → index → encode query → top-k by cosine.",
    { x: 0.6, y: 5.9, w: 12.1, h: 0.6, fontSize: 14, italic: true, color: MUTED, isTextBox: true, margin: 0 });
}

// ================================================================== 3. Course link
{
  const s = addSlide("CONTENT", "Introduction", "Where this sits in the course: from hand-crafted features to CLIP", "course");
  const steps = [
    ["Era 2 · Hand-crafted", "SIFT, HOG, colour histograms\nL1 slides 40–47", HEX.accent4],
    ["Era 3 · CNN", "Learned features, ResNet\nL1 (CNN part)", HEX.accent2],
    ["Era 4 · ViT", "Patches + self-attention\nL1 slides 82–89", HEX.accent3],
    ["Era 5 · Foundation models", "CLIP: contrastive image–text\nL1 101–104 · L3 21–35", HEX.accent1],
  ];
  steps.forEach(([h, b, c], i) => {
    const x = 0.6 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 2.85, h: 2.6, rectRadius: 0.12, fill: { color: HEX.lt2 }, line: { color: HEX.lt2 } });
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.8, w: 0.55, h: 0.55, fill: { color: c }, line: { color: c } });
    s.addText(String(i + 2), { x: x + 0.2, y: 1.8, w: 0.55, h: 0.55, align: "center", valign: "middle", fontSize: 16, bold: true, color: "FFFFFF", margin: 0, isTextBox: true });
    s.addText(h, { x: x + 0.2, y: 2.45, w: 2.5, h: 0.6, fontSize: 16, bold: true, color: HEX.dk2, margin: 0, isTextBox: true });
    s.addText(b, { x: x + 0.2, y: 3.05, w: 2.5, h: 1.0, fontSize: 13, color: HEX.dk1, margin: 0, isTextBox: true });
  });
  s.addText(bullets([
    "Our baselines live in Era 2–3 (classical features + CCA, small CNN trained from scratch).",
    "Our improvement lives in Era 4–5 (CLIP ViT encoders, transfer learning with adapters) — as required.",
    "Key course ideas we test: cosine similarity & Recall@K (L3 s.12, 17), InfoNCE (L3 s.25), prompt templates (L3 s.32), CLIP failure modes (L3 s.36–38).",
  ], 15), { x: 0.6, y: 4.5, w: 12.1, h: 2.3, color: HEX.dk1, isTextBox: true, valign: "top" });
}

// ================================================================== 4. Dataset
pres.addSection({ title: "Method" });
{
  const s = addSlide("CONTENT", "Method", "Dataset: Flickr8k, the official split", "dataset");
  stat(s, 0.6, 1.5, 3.0, "8,091", "Flickr photos of everyday scenes (people, animals, sport)", HEX.accent1);
  stat(s, 3.7, 1.5, 3.0, "40,455", "human captions — 5 per image", HEX.accent2);
  stat(s, 6.8, 1.5, 3.0, "6k/1k/1k", "train / val / test images (official Hodosh et al. split)", HEX.accent3);
  stat(s, 9.9, 1.5, 3.0, "1.1 GB", "downloaded by scripts/download_data.py — not in Git", HEX.accent4);
  s.addText(bullets([
    "Why Flickr8k: the standard image–sentence benchmark, small enough for a full CPU pipeline, and 5 captions per image give a well-defined ground truth.",
    "Test set is never used for training or model selection: hyper-parameters & early stopping use val only.",
    "Licence: images under Flickr terms, released by U. Illinois for non-commercial research only.",
  ], 15), { x: 0.6, y: 3.5, w: 7.2, h: 3.2, color: HEX.dk1, isTextBox: true, valign: "top" });
  img(s, "dataset_examples.png", 8.1, 3.4, 4.6, 3.4, "Flickr8k examples with captions");
}

// ================================================================== 5. Method overview
{
  const s = addSlide("CONTENT", "Method", "Four systems, same data, same split, same metrics", "methods");
  const rows = [
    ["B1", "Classical", "Colour histogram + SIFT bag-of-words  ↔  TF-IDF, joined by CCA (tuned on val)", HEX.accent4],
    ["B2", "From scratch", "5-layer CNN + bi-GRU dual encoder, InfoNCE loss, trained on 6k images", HEX.accent2],
    ["I1", "CLIP zero-shot", "Frozen OpenAI CLIP ViT-B/32 (400M pairs) + FAISS exact inner-product index", HEX.accent3],
    ["I2", "CLIP + adapter", "Transfer learning: residual MLP adapters on frozen CLIP features, trained on Flickr8k-train", HEX.accent1],
  ];
  rows.forEach(([b, h, t, c], i) => {
    const y = 1.5 + i * 1.3;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 12.1, h: 1.1, rectRadius: 0.1, fill: { color: HEX.lt2 }, line: { color: HEX.lt2 } });
    s.addShape(pres.shapes.OVAL, { x: 0.85, y: y + 0.25, w: 0.6, h: 0.6, fill: { color: c }, line: { color: c } });
    s.addText(b, { x: 0.85, y: y + 0.25, w: 0.6, h: 0.6, align: "center", valign: "middle", fontSize: 14, bold: true, color: "FFFFFF", margin: 0, isTextBox: true });
    s.addText(h, { x: 1.7, y, w: 2.6, h: 1.1, fontSize: 18, bold: true, color: HEX.dk2, valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: 4.3, y, w: 8.2, h: 1.1, fontSize: 15, color: HEX.dk1, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText("Retrieval for every system: L2-normalised embeddings → FAISS IndexFlatIP (cosine) → ranks → Recall@1/5/10, MRR, median rank.",
    { x: 0.6, y: 6.75, w: 12.1, h: 0.3, fontSize: 13, italic: true, color: MUTED, margin: 0, isTextBox: true });
}

// ================================================================== 6. Baselines
{
  const s = addSlide("CONTENT", "Method", "Baselines: real, tuned, and fair", "baselines");
  card(s, 0.6, 1.5, 5.9, 4.4, "B1 · Classical pipeline", [
    "HSV colour histogram (512 bins, Hellinger)",
    "RootSIFT → k-means vocabulary of 512 visual words → TF-IDF BoVW",
    "Text: TF-IDF over caption words",
    "PCA 256 → regularised CCA (Hodosh 2013, Gong 2014)",
    "dim / reg / eigen-power grid-searched on val (36 configs)",
  ].map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })), HEX.accent4, { badge: "B1", size: 15 });
  card(s, 6.8, 1.5, 5.9, 4.4, "B2 · Dual encoder from scratch", [
    "Image: 5 × (Conv-BN-ReLU-Pool) → GAP → 256-d",
    "Text: word embeddings + bi-GRU → 256-d",
    "Symmetric InfoNCE with learnable temperature (same loss as CLIP, L3 s.25–27)",
    "Random crop + brightness augmentation, AdamW + OneCycle, 25 epochs",
    "Best epoch chosen on val RSUM",
  ].map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })), HEX.accent2, { badge: "B2", size: 15 });
  const cl = S.classical.find((r) => r.features === "colour + SIFT-BoW");
  const B2 = S.main.find((r) => r.method.startsWith("B2"));
  s.addText([
    { text: "Fairness check: ", options: { bold: true } },
    { text: `tuning the CCA on val raised B1 from RSUM 29.7 (default settings) to ${fmt(cl.RSUM)}; B2 reaches ${fmt(B2.RSUM)} after 25 epochs (${fmt(B2.params_M)} M parameters, 33 min on CPU).` },
  ], { x: 0.6, y: 6.15, w: 12.1, h: 0.6, fontSize: 14, color: HEX.dk1, isTextBox: true, margin: 0 });
}

// ================================================================== 7. Improvement
{
  const s = addSlide("CONTENT", "Method", "Improvement: CLIP encoders + FAISS, then a light adapter", "improvement");
  card(s, 0.6, 1.5, 6.2, 2.5, "I1 · CLIP zero-shot", "Two encoders trained on 400M image–text pairs map both modalities into one 512-d space (L3 s.22–23). No Flickr8k training at all.", HEX.accent3, { badge: "I1", size: 15 });
  card(s, 0.6, 4.2, 6.2, 2.5, "I2 · Residual adapter", "f(x) = norm(x + α·MLP(x)) per modality, α starts at 0.1, so training starts from zero-shot CLIP. InfoNCE on 6k train images, 30 epochs, < 1 min on CPU.", HEX.accent1, { badge: "I2", size: 15 });
  card(s, 7.1, 1.5, 5.6, 5.2, "FAISS indexing", [
    "Exact: IndexFlatIP = cosine on normalised vectors",
    "Approximate (ablation A3): IVF, HNSW, PQ, IVF-PQ",
    "Gallery embeddings computed once and cached; a query = 1 text/image forward + 1 search",
    "Same index code used for all 4 systems",
  ].map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })), HEX.accent5, { badge: "F", size: 15 });
}

// ================================================================== 8. Live demo
{
  const s = addSlide("DARK", "Method", "Live demo", "demo");
  s.addText([
    { text: "bash run.sh --quick", options: { breakLine: true, fontFace: "Courier New", color: "5EEAD4", fontSize: 20 } },
    { text: "python scripts/demo.py --text \"two dogs playing in the snow\"", options: { breakLine: true, fontFace: "Courier New", color: "5EEAD4", fontSize: 20 } },
    { text: "python scripts/demo.py --image <test image> --gallery all --index hnsw", options: { breakLine: true, fontFace: "Courier New", color: "5EEAD4", fontSize: 20 } },
    { text: "notebooks/walkthrough.ipynb — step-by-step version", options: { fontSize: 18, color: "CBD5E1" } },
  ], { placeholder: "body" });
}

// ================================================================== 9. Main results
pres.addSection({ title: "Results" });
{
  const s = addSlide("CONTENT", "Results", "Results: CLIP beats both baselines by a wide margin", "results");
  const labels = ["T2I R@1", "T2I R@5", "T2I R@10", "I2T R@1", "I2T R@5", "I2T R@10"];
  const data = [B1, B2, ZS, AD].map((r, i) => ({ name: SHORT[i], labels,
    values: ["t2i_R@1", "t2i_R@5", "t2i_R@10", "i2t_R@1", "i2t_R@5", "i2t_R@10"].map((k) => Number(fmt(r[k]))) }));
  s.addChart(pres.charts.BAR, data, { x: 0.5, y: 1.35, w: 7.6, h: 5.5, barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent4, HEX.accent2, HEX.accent3, HEX.accent1], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0", showLegend: true, legendPos: "b", valAxisMaxVal: 100, valAxisTitle: "Recall (%)",
    showValAxisTitle: true, valAxisTitleColor: MUTED, valAxisTitleFontSize: 11, showTitle: true,
    title: "Flickr8k test — Recall@K (%)", ...CHART_TXT, dataLabelColor: HEX.dk1 });
  const head = ["", "MRR T2I", "MedR T2I", "MRR I2T", "MedR I2T", "RSUM"].map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } }));
  const rowsT = [B1, B2, ZS, AD].map((r, i) => [["B1", "B2", "CLIP ZS", "CLIP+ad."][i], fmt(r["t2i_MRR"]), fmt(r["t2i_MedR"], 0),
    fmt(r["i2t_MRR"]), fmt(r["i2t_MedR"], 0), fmt(r["RSUM"])].map((t) => ({ text: String(t) })));
  s.addTable([head, ...rowsT], { x: 8.3, y: 1.6, w: 4.5, colW: [1.0, 0.75, 0.7, 0.75, 0.65, 0.65], fontSize: 11,
    color: HEX.dk1, border: { type: "solid", color: "E2E8F0", pt: 0.75 }, fill: { color: "FFFFFF" }, align: "center" });
  s.addText(`CLIP zero-shot: T2I R@1 ${fmt(ZS["t2i_R@1"])}% vs ${fmt(B2["t2i_R@1"])}% (B2) and ${fmt(B1["t2i_R@1"])}% (B1). The adapter adds ${fmt(AD["RSUM"] - ZS["RSUM"])} RSUM points on top.`,
    { x: 8.3, y: 4.5, w: 4.5, h: 1.6, fontSize: 14, color: HEX.dk1, isTextBox: true, margin: 0, valign: "top" });
  s.addText("Chance level: R@1 = 0.1% (T2I) · MedR = median rank of the ground truth (lower is better)",
    { x: 8.3, y: 6.2, w: 4.5, h: 0.6, fontSize: 11, color: MUTED, isTextBox: true, margin: 0 });
}

// ================================================================== 10. Big numbers
{
  const s = addSlide("CONTENT", "Results", "In numbers: accurate, and fast enough to search 8k images instantly", "numbers");
  const t = S.timings || {};
  const flat = (S.a3 || []).find((r) => r.index === "flat") || {};
  stat(s, 0.6, 1.6, 3.9, `×${fmt(ZS["t2i_R@1"] / B2["t2i_R@1"], 0)}`, "T2I R@1, CLIP zero-shot vs the best baseline (B2)", HEX.accent1);
  stat(s, 4.7, 1.6, 3.9, `${fmt(ZS["t2i_MedR"], 0)} → ${fmt(B1["t2i_MedR"], 0)}`, "median rank of the right image: CLIP vs classical (of 1,000)", HEX.accent2);
  stat(s, 8.8, 1.6, 3.9, `${fmt(flat.ms_per_query || 0, 3)} ms`, "FAISS exact search per query over the 8,000-image gallery (CPU)", HEX.accent3);
  img(s, "recall_at_k_curves.png", 0.6, 3.5, 12.1, 3.35, "Recall@K curves for the 4 systems");
}

// ================================================================== 11. A1 backbone
pres.addSection({ title: "Ablations" });
{
  const s = addSlide("CONTENT", "Ablations", "Ablation A1 — bigger backbone, better retrieval", "a1");
  const a1 = S.a1;
  const lab = a1.map((r) => `${r.backbone} ${r.pretrained.startsWith("laion") ? "LAION-2B" : "OpenAI"}`);
  s.addChart(pres.charts.BAR, [
    { name: "T2I R@1", labels: lab, values: a1.map((r) => Number(fmt(r["t2i_R@1"]))) },
    { name: "I2T R@1", labels: lab, values: a1.map((r) => Number(fmt(r["i2t_R@1"]))) },
  ], { x: 0.5, y: 1.35, w: 8.0, h: 5.5, barDir: "col", barGapWidthPct: 70, chartColors: [HEX.accent1, HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", showLegend: true, legendPos: "b",
    valAxisMaxVal: 100, showTitle: true, title: "Recall@1 (%), zero-shot, Flickr8k test", ...CHART_TXT, dataLabelColor: HEX.dk1 });
  const best = a1.reduce((a, b) => (a.RSUM > b.RSUM ? a : b));
  s.addText(bullets([
    "Only the image/text encoder changes; data, index and metrics are fixed.",
    `Best: ${best.backbone} (${best.pretrained}) — RSUM ${fmt(best.RSUM)}.`,
    "Smaller patches (B/16) and a larger model (L/14) see finer details.",
    "Same B/32 trained on 5× more data (LAION-2B) matches L/14: data ≈ size.",
    `Cost on CPU: B/32 ${fmt(a1[1].img_per_s,0)} img/s vs L/14 ${fmt(a1[4].img_per_s,0)} img/s (15× slower).`,
  ], 15), { x: 8.7, y: 1.5, w: 4.1, h: 5.2, color: HEX.dk1, isTextBox: true, valign: "top" });
}

// ================================================================== 12. A2 + A4
{
  const s = addSlide("CONTENT", "Ablations", "Ablations A2 & A4 — prompt wording and training data size", "a2a4");
  const a2 = S.a2;
  s.addChart(pres.charts.BAR, [{ name: "RSUM", labels: a2.map((r) => `"${r.template}"`), values: a2.map((r) => Number(fmt(r.RSUM))) }],
    { x: 0.5, y: 1.35, w: 6.1, h: 5.4, barDir: "bar", chartColors: [HEX.accent3], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "A2 · Prompt template (RSUM, zero-shot)",
      valAxisMinVal: Math.floor(Math.min(...a2.map((r) => r.RSUM)) / 10) * 10 - 10, ...CHART_TXT, dataLabelColor: HEX.dk1 });
  const a4 = S.a4.filter((r) => r.method === "CLIP + adapter").sort((a, b) => a.train_images - b.train_images);
  const a4c = S.a4.filter((r) => r.method === "Classical CCA").sort((a, b) => a.train_images - b.train_images);
  const series = [{ name: "CLIP + adapter", labels: a4.map((r) => String(r.train_images)), values: a4.map((r) => Number(fmt(r.RSUM))) }];
  s.addChart(pres.charts.LINE, series, { x: 6.8, y: 1.35, w: 6.0, h: 3.6, chartColors: [HEX.accent1], lineSize: 2,
    lineDataSymbolSize: 8, showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0", showLegend: false,
    showTitle: true, title: "A4 · CLIP+adapter RSUM vs # training images (0 = zero-shot)", ...CHART_TXT, dataLabelColor: HEX.dk1 });
  s.addText(`Classical CCA with the same data: RSUM ${a4c.map((r) => fmt(r.RSUM, 0)).join(" → ")} (${a4c.map((r) => r.train_images).join(" / ")} images) — it needs data, CLIP mostly does not.`,
    { x: 6.8, y: 5.1, w: 6.0, h: 1.6, fontSize: 14, color: HEX.dk1, isTextBox: true, margin: 0, valign: "top" });
}

// ================================================================== 13. A3 FAISS
{
  const s = addSlide("CONTENT", "Ablations", "Ablation A3 — FAISS index: speed vs accuracy vs memory", "a3");
  const head = ["Index", "T2I R@1", "T2I R@10", "Top-10 overlap w/ exact", "ms / query", "Memory (MB)"].map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } }));
  const shortIdx = (n) => n.replace("nlist=64,", "").replace("nprobe=", "np=").replace("efSearch=", "ef=").replace("M=32,", "").replace(",m=32,nbits=8", ", PQ32").replace("m=32,nbits=8", "m=32");
  const rowsT = S.a3.map((r) => [shortIdx(r.index), fmt(r["t2i_R@1"]), fmt(r["t2i_R@10"]), fmt(r["recall@10_vs_exact_%"]) + "%",
    fmt(r.ms_per_query, 3), fmt(r.index_MB, 2)].map((t) => ({ text: String(t) })));
  s.addTable([head, ...rowsT], { x: 0.6, y: 1.45, w: 7.4, colW: [2.6, 0.8, 0.85, 1.25, 0.95, 0.95], fontSize: 11, color: HEX.dk1,
    border: { type: "solid", color: "E2E8F0", pt: 0.75 }, fill: { color: "FFFFFF" }, align: "center" });
  s.addText(bullets([
    `Gallery = all ${S.a3[0].gallery} Flickr8k images, 5,000 test captions as queries.`,
    "HNSW (ef=64) and IVF (nprobe=16) keep ≥ 95% of the exact top-10; IVF with nprobe=1 keeps only 44%.",
    "PQ shrinks the index ~21× but its 32-byte codes lose about half of the accuracy.",
    "At 8k images everything is sub-millisecond: approximate search only pays off at millions of items.",
  ], 14), { x: 8.3, y: 1.45, w: 4.5, h: 5.3, color: HEX.dk1, isTextBox: true, valign: "top" });
}

// ================================================================== 14. Failure analysis overview
pres.addSection({ title: "Failure analysis" });
{
  const s = addSlide("CONTENT", "Failure analysis", "Where does CLIP fail? A quantitative view", "failover");
  img(s, "failure_phenomena.png", 0.5, 1.35, 7.4, 5.4, "T2I R@1 by linguistic phenomenon");
  s.addText(bullets([
    "Each test caption is tagged automatically (counting, colour, spatial, negation...).",
    "Surprise: counting / colour / spatial captions are easier than average (longer, more specific). The hardest: short generic captions and frequent categories (dogs, sports) full of near-duplicates.",
    "Selection: fixed random permutation (seed 42) of the test queries → first 40 T2I and 10 I2T misses, all inspected, one case kept per failure type (6 types, ranks 7–95).",
  ], 15), { x: 8.2, y: 1.45, w: 4.6, h: 5.3, color: HEX.dk1, isTextBox: true, valign: "top" });
}

// ================================================================== 15-16. Failure cases
const cases = S.failures || [];
[[0, 2], [2, 4], [4, 6]].forEach(([a, b], pi) => {
  const s = addSlide("CONTENT", "Failure analysis", `Failure cases ${a + 1}–${b} (random draw, one per failure type)`, `fail${pi + 1}`);
  cases.slice(a, b).forEach((c, j) => {
    const y = 1.35 + j * 2.8;
    img(s, c.figure, 0.5, y, 8.3, 2.6, `Failure case ${a + j + 1}: ${c.type}`);
    s.addText([
      { text: `${a + j + 1}. ${c.type}`, options: { bold: true, breakLine: true, fontSize: 16, color: HEX.dk2 } },
      { text: c.short, options: { breakLine: true, fontSize: 13, color: HEX.dk1 } },
      { text: "Fix: ", options: { bold: true, fontSize: 13, color: HEX.accent1 } },
      { text: c.fix.split(/\. | \(e\.g\.|; /)[0].replace(/[.,;:]$/, "") + ".", options: { fontSize: 13, color: HEX.dk1 } },
    ], { x: 9.0, y, w: 3.8, h: 2.6, isTextBox: true, margin: 0, valign: "middle", paraSpaceAfter: 6 });
  });
});

// ================================================================== 17. Lessons
pres.addSection({ title: "Conclusion" });
{
  const s = addSlide("CONTENT", "Conclusion", "Lessons learned", "lessons");
  const L = [
    ["Pre-training dominates", "400M pairs beat any model we can train on 6k images; transfer learning adds a little on top.", HEX.accent1],
    ["Baselines must be fair", "Tuning CCA on val and using the same split/metrics made the comparison honest.", HEX.accent2],
    ["Indexing is not the bottleneck", "Encoding costs ms; FAISS search costs µs at this scale. Choose the index for the scale you have.", HEX.accent3],
    ["CLIP is a bag of concepts", "It matches objects well but misses counts, spatial relations and fine attributes — and some “errors” are label noise.", HEX.accent4],
  ];
  L.forEach(([h, b, c], i) => card(s, 0.6 + (i % 2) * 6.2, 1.5 + Math.floor(i / 2) * 2.65, 5.9, 2.4, h, b, c, { badge: String(i + 1), size: 15 }));
}

// ================================================================== 18. Team
{
  const s = addSlide("DARK", "Conclusion", "Team contributions — thank you!", "team");
  s.addText(TEAM.members.map((m, i) => ({ text: `${m.name} — ${m.role}`, options: { breakLine: i < TEAM.members.length - 1, fontSize: 18, paraSpaceAfter: 8 } })),
    { placeholder: "body" });
}

pres.writeFile({ fileName: path.join(__dirname, "CrossModalRetrieval_slides.pptx") }).then(async (f) => {
  try {
    const { applyTheme } = require(process.env.PPTX_SKILL ? path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js") : "./apply_theme.js");
    await applyTheme(f, THEME);
  } catch (e) { console.warn("theme not applied:", e.message); }
  console.log("wrote", f, slideNo, "slides");
});
