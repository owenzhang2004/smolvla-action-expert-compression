// Builds slides/aec_presentation.pptx from the committed results and figures.
//
//   cd slides && npm install && node build_deck.js
//
// Closed-loop numbers come from results/stage1_libero_spatial.json, open-loop numbers from
// analysis/outputs/expert_output_error.json and expert_spectra.json, model counts from
// analysis/outputs/manifest_header.json. Byte counts are recomputed here from E, F and the group
// sizes and checked against the byte points the analysis scripts wrote. Rerunning after a new
// summary refreshes every number and figure. Manual edits made in PowerPoint are overwritten.

const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const { mathjax } = require("mathjax-full/js/mathjax.js");
const { TeX } = require("mathjax-full/js/input/tex.js");
const { SVG } = require("mathjax-full/js/output/svg.js");
const { liteAdaptor } = require("mathjax-full/js/adaptors/liteAdaptor.js");
const { RegisterHTMLHandler } = require("mathjax-full/js/handlers/html.js");
const { AllPackages } = require("mathjax-full/js/input/tex/AllPackages.js");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(__dirname, "aec_presentation.pptx");
const BUILD = path.join(__dirname, "build");
const FIG = path.join(ROOT, "results", "figures");
const read = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));

// ---------------------------------------------------------------- data
const R = read("results/stage1_libero_spatial.json");
const OL = read("analysis/outputs/expert_output_error.json");
const SP = read("analysis/outputs/expert_spectra.json");
const MF = read("analysis/outputs/manifest_header.json").summary;

const E = 480, F = 1280, GE = 120, GF = 128, BITS = 4;
const nWeights = 3 * E * F;
const denseBytes = nWeights * 2;
const codeBytes = (nWeights * BITS) / 8;
const scalesGateUp = 2 * F * (E / GE), scalesDown = E * (F / GF);
const quantBytes = codeBytes + 2 * (scalesGateUp + scalesDown);
const perRankGateUp = 2 * (2 * F + E), perRankDown = 2 * (E + F), perRank = perRankGateUp + perRankDown;
const rank = Math.floor(quantBytes / perRank);
const lowrankBytes = rank * perRank;
const bp = OL.byte_points.find((b) => b.bits === BITS);
if (bp.quant_bytes !== quantBytes || bp.matched_rank !== rank || bp.lowrank_bytes !== lowrankBytes) {
  throw new Error("byte arithmetic here disagrees with the analysis output");
}

const n = (x) => x.toLocaleString("en-US");
const f3 = (x) => x.toFixed(3);
const pts = (x) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x * 100).toFixed(1);
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const layers = Object.values(OL.layers);
const ol = (bits, method, group) => layers.reduce((a, l) => a + l[String(bits)][method][group], 0) / layers.length;
const S20 = R.subsets.stage1_20, S250 = R.subsets.stage1_50, S500 = R.subsets.all_50, REP = R.r0_repeat;
const kept = (g, kind) => SP[g][kind].kept_at_rank[String(rank)][0];
const rankFor90 = (g) => Math.round(SP[g].weight.rank_for["0.9"][0]);
const ARMS = { r0: "Dense", rtn4: "RTN 4-bit", gptq4: "GPTQ 4-bit", "wsvd-w4": "Whitened SVD", "svd-w4": "Plain SVD" };

// ---------------------------------------------------------------- theme
const THEME = {
  name: "AEC",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2933", lt1: "FFFFFF", dk2: "0B3C49", lt2: "F1F4F7",
    accent1: "0F766E", accent2: "C2410C", accent3: "52606D", accent4: "1D4ED8", accent5: "B91C1C", accent6: "2F855A",
    hlink: "0F766E", folHlink: "52606D",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Low rank or low bit? Compressing SmolVLA's action expert at matched bytes";
pres.author = "Owen Zhang";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6, TOP = 1.4, BOTTOM = 6.95;
const FOOT = "Low rank or low bit?  ·  SmolVLA action expert at matched bytes";

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 0.9, fontSize: 30, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: MX, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: W - MX - 0.6, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 0.9, fontSize: 30, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: MX, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: C.background2, margin: 0 } } },
  ],
  slideNumber: { x: W - MX - 0.6, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});
pres.defineSlideMaster({ title: "COVER", background: { color: C.text2 }, objects: [] });

// pptxgenjs writes Office's stock palette into the theme; put this deck's colors there, so the
// scheme colors used on the slides resolve to them and the deck can be recolored from the theme.
async function writeThemeColors(file) {
  const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const name = "ppt/theme/theme1.xml";
  let xml = await zip.file(name).async("string");
  for (const [slot, hex] of Object.entries(THEME.colors)) {
    const re = new RegExp(`(<a:${slot}>)[\\s\\S]*?(</a:${slot}>)`);
    if (!re.test(xml)) throw new Error(`theme slot ${slot} not found`);
    xml = xml.replace(re, `$1<a:srgbClr val="${hex}"/>$2`);
  }
  const out = new JSZip(); // rebuilt without folder entries, which some services refuse
  for (const [entry, f] of Object.entries(zip.files)) {
    if (!f.dir) out.file(entry, entry === name ? xml : await f.async("nodebuffer"), { createFolders: false });
  }
  fs.writeFileSync(file, await out.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

// ---------------------------------------------------------------- equations (LaTeX -> PNG)
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const mjDoc = mathjax.document("", { InputJax: new TeX({ packages: AllPackages }), OutputJax: new SVG({ fontCache: "none" }) });
const EX_PX = 44; // raster resolution: pixels per ex
async function eq(tex, color = HEX.dk1) {
  fs.mkdirSync(path.join(BUILD, "eq"), { recursive: true });
  const file = path.join(BUILD, "eq", crypto.createHash("sha1").update(tex + color).digest("hex").slice(0, 16) + ".png");
  let svg = adaptor.innerHTML(mjDoc.convert(tex, { display: true }));
  const wEx = parseFloat(/width="([\d.]+)ex"/.exec(svg)[1]), hEx = parseFloat(/height="([\d.]+)ex"/.exec(svg)[1]);
  svg = svg.replace(/width="[\d.]+ex"/, `width="${Math.round(wEx * EX_PX)}px"`).replace(/height="[\d.]+ex"/, `height="${Math.round(hEx * EX_PX)}px"`).replace(/currentColor/g, "#" + color);
  if (!fs.existsSync(file)) await sharp(Buffer.from(svg)).png().toFile(file);
  return { file, wEx, hEx };
}
const exIn = (pt) => (0.47 * pt) / 72; // inches per ex at a font size

// ---------------------------------------------------------------- layout helpers
let section = "";
function newSlide(title, master = "CONTENT") {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function runs(text, base) {
  // "**bold** rest" -> runs
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? { text: t.slice(2, -2), options: { ...base, bold: true } } : { text: t, options: { ...base } });
}
function textHeight(text, w, size, indent = 0) {
  const cpl = Math.max(8, ((w - indent - 0.25) * 72) / (size * 0.47));
  const lines = text.split("\n").reduce((a, t) => a + Math.max(1, Math.ceil(t.replace(/\*\*/g, "").length / cpl)), 0);
  return (lines * size * 1.2) / 72 + (size * 0.45) / 72;
}
// paragraphs: [{text, lvl, bullet, size, color, bold}] or strings ("- " prefix means sub-bullet)
function para(items) {
  return items.map((it) => {
    if (typeof it !== "string") return it;
    if (it.startsWith("  ")) return { text: it.trim(), lvl: 1 };
    return { text: it };
  });
}
function addParas(slide, items, x, y, w, opt = {}) {
  const size = opt.size || 14, color = opt.color || C.text1, ps = para(items);
  let h = 0;
  const out = [];
  ps.forEach((p, i) => {
    const sz = p.size || (p.lvl ? size - 1 : size);
    const bullet = p.bullet === false || opt.bullet === false ? false : p.lvl ? { indent: 14 } : { indent: 16 };
    const base = { fontSize: sz, color: p.color || color, bold: !!p.bold, italic: !!p.italic };
    const rs = runs(p.text, base);
    rs[0].options = { ...rs[0].options, bullet, indentLevel: p.lvl || 0, paraSpaceAfter: opt.gap === undefined ? 5 : opt.gap };
    rs[rs.length - 1].options.breakLine = i < ps.length - 1;
    out.push(...rs);
    h += textHeight(p.text, w, sz, (p.lvl ? 0.45 : 0.25) * (bullet ? 1 : 0)) + (opt.gap === undefined ? 5 : opt.gap) / 72;
  });
  h = opt.h || h + 0.05;
  slide.addText(out, { x, y, w, h, isTextBox: true, margin: 0, valign: "top", fit: "none" });
  return y + h;
}
async function addEq(slide, tex, x, y, opt = {}) {
  const pt = opt.pt || 17, e = await eq(tex, opt.color || HEX.dk1);
  let w = e.wEx * exIn(pt), h = e.hEx * exIn(pt);
  if (opt.maxW && w > opt.maxW) { h *= opt.maxW / w; w = opt.maxW; }
  const xx = opt.center ? x + (opt.center - w) / 2 : x;
  slide.addImage({ path: e.file, x: xx, y, w, h, altText: tex });
  return y + h;
}
function card(slide, x, y, w, h, opt = {}) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06, fill: { color: opt.fill || C.background2 }, line: { color: opt.line || HEX.lt2, width: 0.75 } });
}
function label(slide, text, x, y, w, opt = {}) {
  slide.addText(text, { x, y, w, h: opt.h || 0.32, fontSize: opt.size || 14, bold: opt.bold !== false, color: opt.color || C.accent1, isTextBox: true, margin: 0, valign: "top", align: opt.align || "left" });
  return y + (opt.h || 0.32) + 0.04;
}
function stat(slide, big, small, x, y, w, color) {
  slide.addText(big, { x, y, w, h: 0.75, fontSize: 36, bold: true, color: color || C.accent1, isTextBox: true, margin: 0, valign: "middle" });
  slide.addText(small, { x, y: y + 0.75, w, h: 0.55, fontSize: 12, color: C.accent3, isTextBox: true, margin: 0, valign: "top" });
}
function table(slide, rows, x, y, w, colW, opt = {}) {
  const size = opt.size || 12, rowH = opt.rowH || 0.33;
  const cells = rows.map((r, i) => r.map((c, j) => {
    const o = typeof c === "object" ? c : { text: String(c) };
    const head = i === 0 && opt.header !== false;
    return { text: o.text, options: { fontSize: size, bold: head || !!o.bold, color: o.color || C.text1, fill: { color: head ? C.background2 : C.background1 }, align: o.align || (j === 0 ? "left" : opt.align || "left"), valign: "middle", margin: [3, 6, 3, 6] } };
  }));
  const heights = rows.map((r) => Math.max(rowH, ...r.map((c, j) => textHeight(String(typeof c === "object" ? c.text : c), colW[j], size) + 0.04)));
  slide.addTable(cells, { x, y, w, colW, rowH: heights, border: { type: "solid", color: "D5DCE3", pt: 0.75 } });
  return y + heights.reduce((a, b) => a + b, 0);
}
async function addFig(slide, file, x, y, maxW, maxH, alt) {
  const m = await sharp(file).metadata();
  let w = maxW, h = (maxW * m.height) / m.width;
  if (h > maxH) { h = maxH; w = (maxH * m.width) / m.height; }
  slide.addImage({ path: file, x: x + (maxW - w) / 2, y, w, h, altText: alt });
  return y + h;
}
function note(slide, text, y, opt = {}) {
  slide.addText(text, { x: opt.x || MX, y, w: opt.w || W - 2 * MX, h: opt.h || 0.3, fontSize: 10.5, italic: true, color: C.accent3, isTextBox: true, margin: 0, valign: "top" });
}

// ---------------------------------------------------------------- slides
async function build() {
  const CW = W - 2 * MX;
  let s, y;

  // 1 cover
  section = "Introduction";
  pres.addSection({ title: section });
  s = pres.addSlide({ masterName: "COVER", sectionTitle: section });
  s.addText("Low rank or low bit?", { x: MX, y: 1.5, w: 8.2, h: 1.2, fontSize: 54, bold: true, color: C.background1, fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
  s.addText("Compressing SmolVLA's flow-matching action expert at matched bytes", { x: MX, y: 2.75, w: 8.0, h: 1.0, fontSize: 24, color: C.background2, isTextBox: true, margin: 0, valign: "top" });
  s.addText("Owen Zhang  ·  Efficient AI, NYU  ·  December 16, 2026", { x: MX, y: 6.3, w: 8, h: 0.4, fontSize: 14, color: C.background2, isTextBox: true, margin: 0 });
  s.addShape(pres.ShapeType.roundRect, { x: 9.2, y: 1.5, w: 3.5, h: 4.4, rectRadius: 0.08, fill: { color: C.background1, transparency: 90 }, line: { color: C.background2, width: 0.75 } });
  s.addText("Same stored bytes, two ways", { x: 9.45, y: 1.7, w: 3.0, h: 0.4, fontSize: 14, bold: true, color: C.background2, isTextBox: true, margin: 0 });
  s.addText(`${BITS} bits`, { x: 9.45, y: 2.2, w: 3.0, h: 0.7, fontSize: 36, bold: true, color: C.background1, isTextBox: true, margin: 0 });
  s.addText(`per weight: ${n(quantBytes)} B per block`, { x: 9.45, y: 2.9, w: 3.0, h: 0.4, fontSize: 12, color: C.background2, isTextBox: true, margin: 0 });
  s.addText(`rank ${rank}`, { x: 9.45, y: 3.7, w: 3.0, h: 0.7, fontSize: 36, bold: true, color: C.background1, isTextBox: true, margin: 0 });
  s.addText(`of ${E}: ${n(lowrankBytes)} B per block`, { x: 9.45, y: 4.4, w: 3.0, h: 0.4, fontSize: 12, color: C.background2, isTextBox: true, margin: 0 });
  s.addText(`Dense block: ${n(denseBytes)} B`, { x: 9.45, y: 5.2, w: 3.0, h: 0.4, fontSize: 12, color: C.background2, isTextBox: true, margin: 0 });

  // 2 why
  s = newSlide("Why compress a robot policy, and why the action expert");
  y = addParas(s, [
    "**Memory:** the robot's computer is small, and the weights must fit beside everything else.",
    "**Speed:** the robot acts in real time; every decision is a full model call.",
    "**Damage shows differently:** a language model's error is a slightly worse word. A robot policy's error is a slightly wrong motion, which changes what the camera sees next, so errors can compound.",
    "So the test is whether the task gets done, with the model acting on its own outputs.",
    "**Why the action expert:** it runs 10 times for every robot step, so it is the part where smaller weights should matter most.",
  ], MX, TOP, 6.6);
  card(s, 7.7, TOP, 5.03, 3.35);
  label(s, "Where the time goes on a similar model (π0.5, prior work)", 7.95, TOP + 0.15, 4.6, { size: 13 });
  stat(s, "8.8%  →  57.2%", "the action expert's share of compute, and of latency", 7.95, TOP + 0.6, 4.6);
  stat(s, "241 of 274 ms", "taken by its 10 denoising steps, end to end", 7.95, TOP + 1.95, 4.6);
  card(s, 7.7, TOP + 3.55, 5.03, 1.75, { fill: C.background1, line: HEX.accent2 });
  label(s, "No speed claim in this project", 7.95, TOP + 3.68, 4.6, { size: 13, color: C.accent2 });
  addParas(s, ["The figures above are motivation, not my results. No latency was measured, no arm is claimed to be faster. The result is stored bytes against task success."], 7.95, TOP + 4.05, 4.55, { size: 12, bullet: false });
  note(s, "Prior-work figures: PhyAI and SnapFlow, on π0.5, not SmolVLA (project ledger B1, B2).", 6.72);

  // 3 question
  s = newSlide("The question");
  card(s, MX, TOP, CW, 1.55, { fill: C.text2, line: HEX.dk2 });
  s.addText("At the same stored bytes, is it better to keep fewer bits per weight (quantization) or fewer directions per matrix (low rank)?", { x: MX + 0.35, y: TOP + 0.1, w: CW - 0.7, h: 1.35, fontSize: 24, bold: true, color: C.background1, isTextBox: true, margin: 0, valign: "middle" });
  const q = [["Where", "The action expert of SmolVLA: the part that turns noise into the robot's motion. Only its MLP weights are compressed."],
    ["How it is judged", "Closed-loop task success on LIBERO-Spatial, each compressed model compared with the dense one on the same episodes."],
    ["What is new", "Prior work quantizes whole models or their backbones. No study found compares low rank with quantization at matched bytes inside a flow-matching action expert."]];
  q.forEach(([h, t], i) => {
    const x = MX + i * 4.11;
    card(s, x, 3.3, 3.9, 2.9);
    label(s, h, x + 0.25, 3.5, 3.4, { size: 16 });
    addParas(s, [t], x + 0.25, 3.95, 3.4, { bullet: false });
  });
  note(s, "Scope: four ways of compressing only the action expert's MLP weights, at one storage budget (the 4-bit point), with one action executed per decision. Task success, not speed.", 6.4, { h: 0.5 });

  // 4 smolvla
  section = "Background";
  pres.addSection({ title: section });
  s = newSlide("SmolVLA and flow matching");
  const fig1 = path.join(__dirname, "assets", "smolvla_fig1.png");
  if (fs.existsSync(fig1)) {
    y = await addFig(s, fig1, MX, TOP, 7.3, 4.3, "SmolVLA architecture, Figure 1 of Shukor et al. 2025");
    note(s, "Figure 1 of Shukor et al., SmolVLA, 2025 (arXiv 2506.01844).", y + 0.08, { w: 7.3 });
  }
  y = addParas(s, [
    "A vision-language model reads the camera images, the instruction and the robot state.",
    "A 97M-parameter **action expert** turns random noise into a chunk of 50 actions in **10 denoising steps** (flow matching).",
    "This checkpoint executes one action per decision, so the expert runs 10 times per robot step.",
  ], 8.2, TOP, 4.53);
  y = label(s, "Not shown in the figure, for this checkpoint", 8.2, y + 0.15, 4.53, { size: 13 });
  addParas(s, [
    "The scissors do not apply: all 32 backbone layers are kept, and the expert has 32 layers too.",
    "Every expert block also has an **MLP** after its attention. The MLPs are what this project compresses.",
    "The dashed arrow is the denoising loop: noisy actions in, actions out after 10 passes.",
  ], 8.2, y, 4.53, { size: 13 });

  // 5 what is compressed
  s = newSlide("What is compressed, and why the MLPs");
  y = label(s, `Action expert: 32 layers, hidden E = ${E}, intermediate F = ${F}`, MX, TOP, 6.0);
  y = table(s, [["MLP matrix", "Shape [out, in]", "Type", "Weights"], ["gate", `[${F}, ${E}]`, "BF16", n(E * F)], ["up", `[${F}, ${E}]`, "BF16", n(E * F)], ["down", `[${E}, ${F}]`, "BF16", n(E * F)]], MX, y + 0.05, 6.0, [1.5, 1.7, 1.2, 1.6]);
  y = await addEq(s, String.raw`y = W_{\text{down}} \left( \operatorname{act}(W_{\text{gate}}\,x) \odot (W_{\text{up}}\,x) \right)`, MX, y + 0.25, { pt: 16 });
  y = addParas(s, [
    `Gate and up read the same ${E}-wide input; down reads the ${F}-wide product.`,
    `One block: 3 × ${E} × ${F} = ${n(nWeights)} weights = ${n(denseBytes)} B at 2 bytes each.`,
    "Only these 96 matrices are compressed. Attention and the backbone are untouched.",
  ], MX, y + 0.2, 6.0, { size: 13 });
  const mlpP = MF.expert_mlp.params, attP = MF.expert_attention_self.params + MF.expert_attention_cross.params, expP = MF.expert.params;
  table(s, [["Group in the expert", "Parameters", "Share", "Shapes"],
    ["MLP (gate, up, down)", n(mlpP), pct(mlpP / expP, 0), "the same three in all 32 layers"],
    ["Attention (q, k, v, o)", n(attP), pct(attP / expP, 0), "k, v differ: self vs cross layers"]], MX, 5.3, 6.0, [1.75, 1.15, 0.65, 2.45], { size: 11, rowH: 0.3 });
  card(s, 7.0, TOP, 5.73, 5.3);
  y = label(s, "Why the MLPs and not attention", 7.25, TOP + 0.2, 5.2, { size: 16 });
  addParas(s, [
    "**Size:** most of the expert's bytes are in the MLPs.",
    `**One budget for every layer:** identical shapes, so one byte calculation and one matched rank (${rank}) apply to all 32 blocks. Attention would need separate budgets for self and cross layers.`,
    "**One source of damage:** the question is bits against rank. Prior work reports attention in action heads to be fragile under quantization, so compressing it too could make every arm fail for an unrelated reason (not tested here).",
    `**Cost of this choice:** the result covers ${pct(mlpP / expP, 0)} of the expert. An attention ablation is left for the report.`,
  ], 7.25, y + 0.1, 5.25, { gap: 9 });
  note(s, "Shapes, types and counts read from the checkpoint's safetensors header. Fragility of attention: VLAQuantBench on π0.5 (secondary report).", 6.72);

  // 6 two ways
  s = newSlide("Two ways to lose information");
  const half = (CW - 0.4) / 2;
  card(s, MX, TOP, half, 4.2);
  label(s, "Quantization: fewer bits per weight", MX + 0.3, TOP + 0.2, half - 0.6, { size: 18 });
  await addEq(s, String.raw`\begin{pmatrix} 0.138 & 0.210 \\ -0.071 & 0.262 \end{pmatrix} \ \rightarrow\ \begin{pmatrix} 0.12 & 0.20 \\ -0.08 & 0.28 \end{pmatrix}`, MX + 0.3, TOP + 0.85, { pt: 16, center: half - 0.6 });
  addParas(s, ["Every weight is kept, each slightly wrong.", "Here: snapped to a grid with step 0.04.", "Cost: 4 bits per weight in place of 16."], MX + 0.3, TOP + 2.3, half - 0.6);
  const x2 = MX + half + 0.4;
  card(s, x2, TOP, half, 4.2);
  label(s, "Low rank: fewer directions per matrix", x2 + 0.3, TOP + 0.2, half - 0.6, { size: 18 });
  await addEq(s, String.raw`\underbrace{W}_{2560 \times 480} \ \approx\ \underbrace{A}_{2560 \times ${rank}}\ \underbrace{B}_{${rank} \times 480}`, x2 + 0.3, TOP + 0.85, { pt: 18, center: half - 0.6 });
  addParas(s, ["A few directions are kept exactly; the rest are discarded.", "Cost: two thin matrices in place of one large one, still at 16 bits per number."], x2 + 0.3, TOP + 2.3, half - 0.6);
  s.addText("Which loss the policy tolerates is the experiment.", { x: MX, y: 5.85, w: CW, h: 0.6, fontSize: 20, bold: true, color: C.accent1, align: "center", isTextBox: true, margin: 0 });

  // 7 matched bytes
  section = "Methodology";
  pres.addSection({ title: section });
  s = newSlide("Matched bytes: the math");
  y = label(s, `Quantized, b = ${BITS} bits`, MX, TOP, half);
  y = await addEq(s, String.raw`\text{bytes} = \frac{\text{weights} \times b}{8} + \text{scales} \times 2`, MX, y + 0.05, { pt: 15 });
  y = table(s, [["", "Count", "Bytes"],
    ["Codes", `${n(nWeights)} × ${BITS} / 8`, n(codeBytes)],
    [`gate, up scales (groups of ${GE})`, `2 × ${F} rows × ${E / GE} = ${n(scalesGateUp)}`, n(2 * scalesGateUp)],
    [`down scales (groups of ${GF})`, `${E} rows × ${F / GF} = ${n(scalesDown)}`, n(2 * scalesDown)],
    [{ text: "Block", bold: true }, "", { text: n(quantBytes), bold: true }]], MX, y + 0.15, half, [2.45, 2.4, 1.02], { size: 11.5 });
  addParas(s, [`One 2-byte scale per group of input columns in each row. The group must divide the input width: ${GF} divides ${F} but not ${E}, so gate and up use ${GE}.`, `With scales: ${((quantBytes * 8) / nWeights).toFixed(2)} bits per weight.`], MX, y + 0.15, half, { size: 12.5 });
  y = label(s, "Low rank, rank r", x2, TOP, half);
  y = await addEq(s, String.raw`W_{m \times n} \approx A_{m \times r}\,B_{r \times n}, \qquad \text{bytes} = 2\,r\,(m + n)`, x2, y + 0.1, { pt: 15 });
  y = table(s, [["Factored matrix", "m × n", "Bytes per rank"],
    ["gate and up, stacked (same input)", `${2 * F} × ${E}`, `2 × ${n(2 * F + E)} = ${n(perRankGateUp)}`],
    ["down", `${E} × ${F}`, `2 × ${n(E + F)} = ${n(perRankDown)}`],
    [{ text: "Block", bold: true }, "", { text: n(perRank), bold: true }]], x2, y + 0.2, half, [2.6, 1.25, 2.02], { size: 11.5 });
  addParas(s, [`A rank-r copy stores r(m + n) numbers in place of mn, each still at 16 bits.`, `That is why the rank is low: the same bytes buy ${rank} of ${E} possible directions (${pct(rank / E, 0)}).`], x2, y + 0.15, half, { size: 12.5 });
  card(s, MX, 5.5, CW, 1.25, { fill: C.background2 });
  await addEq(s, String.raw`r = \left\lfloor \frac{${n(quantBytes).replace(/,/g, "{,}")}}{${n(perRank).replace(/,/g, "{,}")}} \right\rfloor = \lfloor ${(quantBytes / perRank).toFixed(2)} \rfloor = \mathbf{${rank}} \qquad\Rightarrow\qquad ${rank} \times ${n(perRank).replace(/,/g, "{,}")} = ${n(lowrankBytes).replace(/,/g, "{,}")}\ \text{B} \ \le\ ${n(quantBytes).replace(/,/g, "{,}")}\ \text{B}`, MX + 0.3, 5.72, { pt: 13, maxW: 7.9 });
  s.addText(`Both are ${pct(quantBytes / denseBytes, 0)} of the dense block (${n(denseBytes)} B): ${(denseBytes / quantBytes).toFixed(1)}× smaller`, { x: 9.0, y: 5.6, w: 3.55, h: 1.05, fontSize: 13, bold: true, color: C.accent1, isTextBox: true, margin: 0, valign: "middle" });

  // 7b why 4 bits
  s = newSlide("Why the 4-bit point");
  const bitsList = OL.byte_points.map((b) => b.bits);
  s.addChart(pres.charts.BAR, [{ name: "RTN layer output error", labels: bitsList.map((b) => `${b} bits`), values: bitsList.map((b) => +ol(b, "rtn", "gate_up").toFixed(3)) }], {
    x: MX, y: TOP + 0.35, w: 6.1, h: 4.6, barDir: "col", chartColors: [HEX.accent1], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.accent3, valAxisLabelColor: HEX.accent3, valGridLine: { color: "E3E8ED", size: 0.5 }, catGridLine: { style: "none" }, valAxisMaxVal: 0.8,
  });
  label(s, "Layer output error of plain rounding (RTN), gate and up", MX, TOP, 6.1, { size: 13 });
  note(s, "0 = identical output, 1 = error as large as the output. Mean of 32 layers, open loop.", 6.45, { w: 6.1 });
  const why = [["It is the point prior work reports", "4-bit quantization of action experts on other models (CHASE-VLA), so the quantized baseline is comparable."],
    ["The outcome is not obvious there", "At 8 bits nothing is lost; at 2 bits the layer is broken. 4 bits is in between."],
    ["Closed-loop episodes are expensive", "About 75 s for a success and 190 s for a failure on an A100, so one byte point could run closed loop. The design fixed 4 bits as the one never to cut."]];
  why.forEach(([h, t], i) => {
    const yy = TOP + i * 1.72;
    card(s, 7.1, yy, 5.63, 1.55);
    label(s, `${i + 1}.  ${h}`, 7.35, yy + 0.15, 5.15, { size: 14 });
    addParas(s, [t], 7.35, yy + 0.55, 5.15, { size: 13, bullet: false });
  });
  note(s, `The other four points (2, 3, 6, 8 bits; ranks ${OL.byte_points.filter((b) => b.bits !== BITS).map((b) => b.matched_rank).join(", ")}) are measured open loop only.`, 6.6, { x: 7.1, w: 5.63 });

  // 8 four methods
  s = newSlide("Four methods, one idea");
  y = addParas(s, ["A layer computes y = Wx. Compression replaces W by Ŵ. The weight error is D = W − Ŵ.", "What the network feels is the **output error Dx** on the inputs it really gets, not the weight error on its own. An error in a direction the inputs never use costs nothing."], MX, TOP, CW);
  const gx = MX + 2.2, gw = (CW - 2.2 - 0.25) / 2, gy = y + 0.55, gh = 1.55;
  s.addText("Uses the weights only\n(no data)", { x: gx, y: gy - 0.55, w: gw, h: 0.5, fontSize: 13, bold: true, color: C.accent3, align: "center", isTextBox: true, margin: 0 });
  s.addText("Uses the layer's real inputs\n(needs calibration data)", { x: gx + gw + 0.25, y: gy - 0.55, w: gw, h: 0.5, fontSize: 13, bold: true, color: C.accent3, align: "center", isTextBox: true, margin: 0 });
  const grid = [[`Quantization\n${BITS} bits`, ["RTN", "Round each weight to the nearest of 16 levels."], ["GPTQ", "Round one column, then adjust the remaining columns to cancel the output error."]],
    [`Low rank\nrank ${rank}`, ["SVD", `Keep the top ${rank} directions of the weights W.`], ["Whitened SVD", `Keep the top ${rank} directions of the output Wx.`]]];
  grid.forEach(([rowName, a, b], i) => {
    const yy = gy + i * (gh + 0.2);
    s.addText(rowName, { x: MX, y: yy, w: 2.0, h: gh, fontSize: 15, bold: true, color: C.text2, isTextBox: true, margin: 0, valign: "middle" });
    [a, b].forEach(([name, text], j) => {
      const xx = gx + j * (gw + 0.25);
      card(s, xx, yy, gw, gh);
      label(s, name, xx + 0.25, yy + 0.18, gw - 0.5, { size: 18 });
      addParas(s, [text], xx + 0.25, yy + 0.65, gw - 0.5, { bullet: false });
    });
  });
  note(s, "Same bytes inside each row: GPTQ stores exactly what RTN stores; whitened SVD stores exactly what SVD stores. Only the choice of numbers differs.", gy + 2 * (gh + 0.2) + 0.02, { h: 0.4 });

  // 8a RTN
  s = newSlide("RTN: round to nearest");
  y = label(s, `For each group of weights in a row (${GE} or ${GF} weights), b = ${BITS}`, MX, TOP, 6.4, { size: 13 });
  y = await addEq(s, String.raw`s = \frac{2 \max\lvert w \rvert}{2^b - 1} = \frac{2 \max\lvert w \rvert}{15} \qquad \text{scale, one per group}`, MX, y + 0.1, { pt: 15 });
  y = await addEq(s, String.raw`q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right),\ -8,\ 7\right) \qquad \text{code: 16 levels, 4 bits}`, MX, y + 0.25, { pt: 15 });
  y = await addEq(s, String.raw`\hat{w} = s\,q \qquad \text{read back}`, MX, y + 0.25, { pt: 15 });
  card(s, MX, y + 0.35, 6.4, 1.55);
  label(s, "Example", MX + 0.25, y + 0.47, 5.9, { size: 13 });
  addParas(s, ["Largest weight in the group: 0.30, so s = 0.60 / 15 = 0.04.", "w = 0.13 gives 0.13 / 0.04 = 3.25, so q = 3 and ŵ = 0.12. Error 0.01."], MX + 0.25, y + 0.82, 5.9, { size: 13, bullet: false });
  y = addParas(s, [
    "Every weight is kept, each at most half a step (s/2) from its original.",
    "One large weight makes the step large for its whole group. Small groups limit that, and cost scales (3% of the bytes here).",
    "Uses no data: each weight is rounded on its own, which minimizes the weight error on this grid.",
  ], 7.5, TOP, 5.23);
  card(s, 7.5, 4.55, 5.23, 1.75);
  label(s, `Layer output error at ${BITS} bits`, 7.75, 4.7, 4.7, { size: 13 });
  stat(s, f3(ol(BITS, "rtn", "gate_up")), "gate and up", 7.75, 5.0, 2.2);
  stat(s, f3(ol(BITS, "rtn", "down")), "down", 10.2, 5.0, 2.2);

  // 8b GPTQ
  s = newSlide("GPTQ: rounding that corrects itself");
  y = addParas(s, [
    "An existing method, not mine: GPTQ (Frantar, Ashkboos, Hoefler and Alistarh, ICLR 2023).",
    "Same grid, same scales, same bytes as RTN. Only the choice of codes differs.",
    "**Idea:** RTN rounds every weight on its own. GPTQ rounds one input column at a time and, after each, adjusts the columns not yet rounded so the layer's output stays close to the original.",
    "**What it needs:** a table per layer of which inputs are active together (XᵀX), measured on the calibration frames.",
    "If the inputs are unrelated there is nothing to cancel, and GPTQ does what RTN does.",
    "Here: a reimplementation of the published algorithm, simpler than the paper's (each layer is calibrated on the dense model's inputs; the grid is RTN's). I did not derive its update rule.",
  ], MX, TOP, 6.4, { size: 13.5 });
  card(s, 7.3, TOP, 5.43, 3.05);
  label(s, "Example: two inputs that are always equal", 7.5, TOP + 0.15, 5.0, { size: 13 });
  addParas(s, ["Only w₁ + w₂ matters. Grid step 0.04."], 7.5, TOP + 0.5, 5.0, { size: 12, bullet: false });
  table(s, [["", "w₁", "w₂", "Sum", "Output off by"], ["Original", "0.138", "0.210", "0.348", ""], ["RTN: each on its own", "0.12", "0.20", "0.32", { text: "0.028", bold: true }], ["GPTQ: give w₁'s lost 0.018 to w₂", "0.12", "0.24", "0.36", { text: "0.012", bold: true, color: C.accent1 }]], 7.5, TOP + 0.9, 5.03, [2.03, 0.65, 0.65, 0.65, 1.05], { size: 11, align: "center" });
  card(s, 7.3, 4.65, 5.43, 1.75);
  label(s, `Layer output error at ${BITS} bits (RTN: ${f3(ol(BITS, "rtn", "gate_up"))} and ${f3(ol(BITS, "rtn", "down"))})`, 7.5, 4.8, 5.0, { size: 13 });
  stat(s, f3(ol(BITS, "gptq", "gate_up")), "gate and up", 7.5, 5.1, 2.2);
  stat(s, f3(ol(BITS, "gptq", "down")), "down", 10.0, 5.1, 2.2);
  s.addNotes("Study reference, not for the slide. Output error = ||X D^T||^2 = trace(D H D^T), with H = X^T X and D = W - W_hat. For one output neuron with weight-error row d: sum over inputs of (d.x_n)^2 = d H d^T. Procedure: round column j; error e = (w_j - w_hat_j) / U[j,j]; shift later columns k by -e U[j,k], where U is the upper Cholesky factor of H inverse. 1% of the mean diagonal is added to H so the inverse exists.");

  // 8c SVD
  s = newSlide("SVD: keep the strongest directions of the weights");
  y = addParas(s, ["An existing method, not mine: truncated SVD, the standard way to make a low-rank copy of a matrix.", "**Idea:** replace one large matrix by the product of two thin ones."], MX, TOP, 6.4);
  y = await addEq(s, String.raw`\underbrace{W}_{2560 \times 480} \ \approx\ \underbrace{A}_{2560 \times ${rank}}\ \underbrace{B}_{${rank} \times 480}`, MX, y + 0.1, { pt: 17, center: 6.4 });
  y = addParas(s, [
    "A real matrix is a sum of many rank-1 pieces, some strong and some weak. SVD sorts them by strength; rank " + rank + " keeps the " + rank + " strongest and drops the rest.",
    "The kept pieces are exact; the dropped ones are gone completely. Uses no data.",
    "Gate and up share their input, so they are stacked and factored as one 2560 × 480 matrix.",
  ], MX, y + 0.25, 6.4);
  card(s, 7.3, TOP, 5.43, 2.3);
  label(s, "Example: a matrix that is exactly rank 1", 7.5, TOP + 0.15, 5.0, { size: 13 });
  await addEq(s, String.raw`\begin{pmatrix} 2 & 4 & 6 \\ 1 & 2 & 3 \\ 3 & 6 & 9 \end{pmatrix} = \begin{pmatrix} 2 \\ 1 \\ 3 \end{pmatrix} \begin{pmatrix} 1 & 2 & 3 \end{pmatrix}`, 7.5, TOP + 0.55, { pt: 14, center: 5.0 });
  addParas(s, ["Every row is a multiple of (1, 2, 3): 9 numbers stored as 6."], 7.5, TOP + 1.85, 5.0, { size: 12, bullet: false });
  card(s, 7.3, TOP + 2.5, 5.43, 2.85);
  label(s, "It works when a few pieces carry most of the matrix. Here they do not.", 7.5, TOP + 2.62, 5.0, { size: 13, h: 0.5 });
  stat(s, `${pct(kept("gate_up", "weight"), 0)} / ${pct(kept("down", "weight"), 0)}`, `of the weight energy kept at rank ${rank} (gate and up / down). 90% would need rank ${rankFor90("gate_up")} and ${rankFor90("down")}.`, 7.5, TOP + 3.15, 5.0);
  s.addText(`Layer output error at rank ${rank}: ${f3(ol(BITS, "svd", "gate_up"))} (gate and up), ${f3(ol(BITS, "svd", "down"))} (down)`, { x: 7.5, y: TOP + 4.7, w: 5.0, h: 0.5, fontSize: 13, bold: true, color: C.accent2, isTextBox: true, margin: 0 });
  s.addNotes("Study reference, not for the slide. W = sum_i sigma_i u_i v_i^T with sigma_1 >= sigma_2 >= ... Keeping the first r pieces is the best rank-r copy in weight error (Eckart-Young). Relative squared error = (sum of dropped sigma_i^2) / (sum of all sigma_i^2).");

  // 8d whitened SVD
  s = newSlide("Whitened SVD: the strongest directions of the output");
  y = addParas(s, [
    "An existing method, not mine: the data-whitening step of SVD-LLM (Wang, Zheng, Wan and Zhang, ICLR 2025), made for compressing language models.",
    "Same two thin matrices and same bytes as SVD. Only which " + rank + " pieces are kept differs.",
    "**Idea:** plain SVD keeps the pieces that are large in the weights. Whitened SVD keeps the pieces that are large in the output, on the inputs the layer really gets.",
    "**What it needs:** the same table of input activity as GPTQ (XᵀX), from the calibration frames.",
    "If the inputs used every direction equally, it would give exactly plain SVD.",
  ], MX, TOP, 6.4, { size: 13.5 });
  card(s, MX, y + 0.15, 6.4, 1.5);
  label(s, `Here, at rank ${rank}`, MX + 0.25, y + 0.27, 5.9, { size: 13 });
  addParas(s, [`Keeps ${pct(kept("gate_up", "whitened"), 0)} of the output energy on gate and up, ${pct(kept("down", "whitened"), 0)} on down.`, `Layer output error: ${f3(ol(BITS, "wsvd", "gate_up"))} and ${f3(ol(BITS, "wsvd", "down"))}. About ${(ol(BITS, "svd", "gate_up") / ol(BITS, "wsvd", "gate_up")).toFixed(0)}× better than SVD on gate and up, still worse than plain rounding (${f3(ol(BITS, "rtn", "gate_up"))}).`], MX + 0.25, y + 0.6, 5.9, { size: 13, bullet: false });
  card(s, 7.3, TOP, 5.43, 5.0);
  label(s, "Example: keep one piece of a 2 × 2 matrix", 7.5, TOP + 0.15, 5.0, { size: 13 });
  addParas(s, ["The second input is always about zero, so the layer only sees x = (1, 0). The true output is (1, 1)."], 7.5, TOP + 0.5, 5.0, { size: 12, bullet: false });
  await addEq(s, String.raw`W = \begin{pmatrix} 1 & 5 \\ 1 & -5 \end{pmatrix}`, 7.5, TOP + 1.2, { pt: 14, center: 5.0 });
  label(s, "Plain SVD keeps the large second column", 7.5, TOP + 2.15, 5.0, { size: 12, color: C.accent2 });
  await addEq(s, String.raw`\begin{pmatrix} 0 & 5 \\ 0 & -5 \end{pmatrix}\begin{pmatrix} 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 0 \\ 0 \end{pmatrix} \quad \text{everything lost}`, 7.5, TOP + 2.5, { pt: 13 });
  label(s, "Whitened SVD keeps the column the input uses", 7.5, TOP + 3.55, 5.0, { size: 12 });
  await addEq(s, String.raw`\begin{pmatrix} 1 & 0 \\ 1 & 0 \end{pmatrix}\begin{pmatrix} 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 1 \\ 1 \end{pmatrix} \quad \text{exact}`, 7.5, TOP + 3.9, { pt: 13 });
  s.addNotes("Study reference, not for the slide. C = X^T X / n = S S^T (Cholesky). The output error equals n ||(W - W_hat) S||^2, so take the SVD of W S, keep the top r pieces, and undo the stretch: W_hat = U_r Sigma_r V_r^T S^-1 = A B, with S^-1 folded into B. Only the whitening step of SVD-LLM is used, not its weight update.");

  // 9a benchmark
  s = newSlide("The benchmark, an episode, and the fair comparison");
  const defs = [["LIBERO", "A simulated benchmark of tabletop manipulation with a robot arm (Liu et al., 2023). Four suites of 10 tasks: Spatial, Object, Goal and Long. Each task has an instruction, fixed starting scenes and an automatic success check."],
    ["LIBERO-Spatial", "The suite evaluated here: 10 tasks with the same objects in different places. Every instruction is “pick up the black bowl [somewhere] and place it on the plate”."],
    ["Episode", `One attempt at one task from one fixed starting scene. The robot acts until the simulator reports success or 280 steps pass; reaching 280 steps is a failure. The starting scenes are LIBERO's own, and the 280-step limit is the one LeRobot's LIBERO integration sets for this suite.`]];
  y = TOP;
  defs.forEach(([h, t]) => {
    const hh = textHeight(t, 5.9, 13) + 0.6;
    card(s, MX, y, 6.4, hh);
    label(s, h, MX + 0.25, y + 0.13, 5.9, { size: 15 });
    addParas(s, [t], MX + 0.25, y + 0.5, 5.9, { size: 13, bullet: false });
    y += hh + 0.15;
  });
  y = label(s, "Fair comparison", 7.3, TOP, 5.4, { size: 16 });
  addParas(s, [
    "Every arm gets the **same starting scenes** and the **same flow noise** at every decision, so arms are compared episode by episode.",
    "The noise for a decision is a function of (seed, episode, step) only, so every job reproduces it.",
    "Every arm runs the **same inference code** on rebuilt dense weights. Only the weights differ.",
    `**Episodes:** 5 tasks drawn by seed × 20 starting scenes for all five arms (${S20.arms.r0.episodes}). Dense and the two quantized arms then ran all 10 tasks × 50 scenes (${S500.arms.r0.episodes}).`,
    "Five arms: the dense baseline (r0) and the four methods.",
  ], 7.3, y + 0.05, 5.4, { gap: 8 });

  // 9b calibration
  s = newSlide("Calibration: measuring which inputs each layer really uses");
  y = addParas(s, [
    "Needed by GPTQ and whitened SVD only.",
    "A **frame** is one recorded moment of a human demonstration: the camera images, the robot state and the instruction at one timestep.",
    "**1. Pick the data.** 256 frames from the 30 tasks of the other three suites (Object, Goal, Long), 8 or 9 per task, drawn by a fixed seed. No frame comes from an evaluated task.",
    "**2. Run the dense model on each frame** and record the input of every expert MLP.",
  ], MX, TOP, 6.5, { size: 13.5 });
  y = await addEq(s, String.raw`1 \text{ frame} = 10 \text{ denoising steps} \times 50 \text{ action tokens} = 500 \text{ input vectors per layer}`, MX + 0.3, y + 0.05, { pt: 12.5, maxW: 6.2 });
  y = await addEq(s, String.raw`256 \text{ frames} = 256 \times 500 = ${n(OL.moments.rows_per_layer).replace(/,/g, "{,}")} \text{ input vectors per layer}`, MX + 0.3, y + 0.15, { pt: 12.5, maxW: 6.2 });
  addParas(s, ["**3. Keep only the summary** XᵀX per layer: how strongly each pair of input dimensions is active together. The same file is used by both methods and by every run."], MX, y + 0.2, 6.5, { size: 13.5 });
  card(s, 7.4, TOP, 5.33, 2.45);
  y = label(s, "Why every layer gets 500 per frame", 7.6, TOP + 0.15, 4.9, { size: 14 });
  addParas(s, ["The 32 layers are stacked, and every token passes through all of them at every denoising step.", "The 500 are not shared out: each layer records its own, and they differ, because earlier layers have changed the token's vector."], 7.6, y + 0.02, 4.9, { size: 12.5 });
  y = label(s, "What one layer records, as a table X", 7.4, TOP + 2.7, 5.33, { size: 14 });
  y = table(s, [["Input of", "Shape of X"], ["gate and up (same vector, one shared X)", `${n(OL.moments.rows_per_layer)} × ${E}`], ["down", `${n(OL.moments.rows_per_layer)} × ${F}`]], 7.4, y + 0.05, 5.33, [3.4, 1.93], { size: 12 });
  addParas(s, ["One row per (frame, denoising step, token); one column per entry of the vector.", `Stored: XᵀX, a ${E} × ${E} and a ${F} × ${F} matrix per layer.`], 7.4, y + 0.15, 5.33, { size: 12.5 });

  // 9c pipeline
  s = newSlide("The pipeline in one picture");
  await addFig(s, path.join(FIG, "pipeline.png"), MX, TOP - 0.1, CW, 5.55, "Pipeline: calibrate, build the arm, run episodes, analyse");

  // 10a open loop measured
  section = "Evaluation";
  pres.addSection({ title: section });
  s = newSlide("Open loop: how each layer's error is measured");
  card(s, MX, TOP, CW, 0.95, { fill: C.background2 });
  s.addText([{ text: "Open loop: ", options: { bold: true, color: C.accent1 } }, { text: "how wrong is each layer's output on recorded inputs.   " }, { text: "Closed loop: ", options: { bold: true, color: C.accent1 } }, { text: "does the robot still finish the task when it acts on its own outputs." }], { x: MX + 0.3, y: TOP + 0.05, w: CW - 0.6, h: 0.85, fontSize: 15, color: C.text1, isTextBox: true, margin: 0, valign: "middle" });
  y = await addEq(s, String.raw`\text{error} = \frac{\lVert (W - \hat{W})\,X \rVert}{\lVert W\,X \rVert} = \frac{\text{how far the compressed layer's output is from the original's}}{\text{size of the original output}}`, MX, TOP + 1.2, { pt: 14, maxW: 6.6 });
  y = addParas(s, [
    "**Reading it:** 0 is an identical output; 0.092 is off by about 9% of its size; 1 is an error as large as the output itself.",
    `**Steps:** take the ${n(OL.moments.rows_per_layer)} recorded inputs per layer; compress the layer's weights with one method at one byte point; score with the formula; repeat for all 32 layers and report the mean, for gate and up, and for down.`,
    "All four methods, all five byte points. No robot, no simulator.",
  ], MX, y + 0.25, 6.6, { size: 13 });
  y = label(s, "Three versions, by which frames are scored", 7.5, TOP + 1.2, 5.23, { size: 14 });
  y = table(s, [["Version", "Scored on", "Purpose"], ["Headline", "the frames GPTQ and whitened SVD were fitted on", "in-sample, slightly optimistic"], ["Held-out", "256 other frames from the same 30 tasks", "shows the optimism is small"], ["Mismatch", "held-out frames from LIBERO-Spatial", "shows the cost of calibrating out-of-suite"]], 7.5, y + 0.05, 5.23, [1.0, 2.3, 1.93], { size: 11 });
  card(s, 7.5, y + 0.2, 5.23, 1.5, { fill: C.background1, line: HEX.accent2 });
  label(s, "What it cannot show", 7.7, y + 0.3, 4.8, { size: 13, color: C.accent2 });
  addParas(s, ["Each layer is scored alone, on the original model's inputs: not how 32 layers' errors combine, how they build over 10 denoising steps, or whether the task gets done."], 7.7, y + 0.62, 4.85, { size: 12, bullet: false });

  // 10b open loop results
  s = newSlide("Open loop: quantization leads at every byte point");
  await addFig(s, path.join(FIG, "open_loop.png"), MX, TOP, 7.2, 4.9, "Layer output error against stored bytes, four methods");
  y = label(s, `Layer output error at the ${BITS}-bit point (mean of 32 layers)`, 8.0, TOP, 4.73, { size: 13 });
  y = table(s, [["Method", "gate and up", "down"], ...["gptq", "rtn", "wsvd", "svd"].map((m) => [{ gptq: "GPTQ", rtn: "RTN", wsvd: "Whitened SVD", svd: "SVD" }[m], f3(ol(BITS, m, "gate_up")), f3(ol(BITS, m, "down"))])], 8.0, y + 0.05, 4.73, [2.13, 1.3, 1.3], { size: 12.5, align: "center" });
  addParas(s, [
    "Using the inputs helps both families. Even the best low rank is behind the simplest quantization.",
    "Low rank improves slowly with bytes; quantization improves fast. They meet below 4 bits.",
    "**Held out:** on held-out frames the numbers barely move and the order is unchanged (GPTQ 0.034 / 0.054, whitened SVD 0.178 / 0.408).",
    "**Calibration mismatch:** calibrating on other tasks costs GPTQ little. On held-out Spatial frames it is 0.039 fitted out-of-suite against 0.031 fitted on Spatial, with RTN at 0.092.",
  ], 8.0, y + 0.2, 4.73, { size: 12.5 });

  // 10c how to read closed loop
  s = newSlide("How to read a closed-loop result");
  const g500 = S500.paired_vs_r0.gptq4;
  const how = [["Success count", `${S500.arms.r0.successes} / ${S500.arms.r0.episodes}`, "How often the task was completed (dense model, all 500 episodes)."],
    ["Paired difference", `${pts(g500.difference)} points`, "The arm minus dense on the same episodes (GPTQ). Task difficulty cancels, so it is more precise than comparing two percentages."],
    ["Bounds", `${pts(g500.lower95_one_sided)} to ${pts(g500.upper95_one_sided)}`, "From resampling the episodes 10,000 times within each task. Lower bound above −5: non-inferior, meaning not worse by 5 points or more. Upper bound below −5: futile, so the arm was stopped."],
    ["Discordant episodes", `${REP.flips} of ${REP.pairs}`, "Episodes where two runs disagree. Dense disagrees with its own rerun this often, so an arm at about that level cannot be told apart from dense."]];
  how.forEach(([h, big, t], i) => {
    const x = MX + (i % 2) * (half + 0.4), yy = TOP + Math.floor(i / 2) * 2.7;
    card(s, x, yy, half, 2.5);
    label(s, `${i + 1}.  ${h}`, x + 0.3, yy + 0.2, half - 0.6, { size: 16 });
    s.addText(big, { x: x + 0.3, y: yy + 0.65, w: half - 0.6, h: 0.65, fontSize: 30, bold: true, color: C.text2, isTextBox: true, margin: 0 });
    addParas(s, [t], x + 0.3, yy + 1.35, half - 0.6, { size: 13, bullet: false });
  });

  // 11 five arms
  s = newSlide(`Closed loop: all five arms on the same ${S20.arms.r0.episodes} episodes`);
  await addFig(s, path.join(FIG, "success_stage1_20.png"), MX, TOP - 0.05, 6.0, 3.0, "Success per arm, 100 episodes");
  await addFig(s, path.join(FIG, "paired_stage1_20.png"), MX + 6.13, TOP - 0.05, 6.0, 3.0, "Paired difference against dense, 100 episodes");
  const order = ["r0", "rtn4", "gptq4", "wsvd-w4", "svd-w4"];
  y = table(s, [["Arm", "Success", "Arm minus dense (points)", "One-sided 95% bounds", "Dense only / arm only", "Verdict at this size"],
    ...order.map((a) => {
      const A = S20.arms[a], P = S20.paired_vs_r0[a];
      if (!P) return [ARMS[a], `${A.successes} / ${A.episodes}`, "reference", "", "", ""];
      return [ARMS[a], `${A.successes} / ${A.episodes}`, pts(P.difference), `${pts(P.lower95_one_sided)} to ${pts(P.upper95_one_sided)}`, `${P.reference_only} / ${P.arm_only}`, P.futile ? { text: "futile: stopped", color: C.accent5, bold: true } : P.non_inferior ? "non-inferior" : "undecided"];
    })], MX, TOP + 3.05, CW, [2.0, 1.4, 2.4, 2.5, 2.1, 1.73], { size: 12, align: "center", rowH: 0.3 });
  note(s, "5 tasks × 20 starting scenes. Bounds: each arm compared with dense on the same episodes, resampled 10,000 times within each task. The low-rank arms ran these 100 episodes only; do not set their counts beside a 500-episode number.", 6.6, { h: 0.42 });

  // 12 quant 500
  s = newSlide(`Closed loop: 4-bit quantization against dense on ${S500.arms.r0.episodes} episodes`);
  await addFig(s, path.join(FIG, "success_all_50.png"), MX, TOP, 4.6, 2.9, "Success per arm, 500 episodes");
  await addFig(s, path.join(FIG, "paired_all_50.png"), MX, TOP + 2.95, 4.6, 2.55, "Paired difference against dense, 500 episodes");
  y = table(s, [["Arm", "Success", "Arm minus dense", "Bounds", "Verdict"],
    ...["r0", "rtn4", "gptq4"].map((a) => {
      const A = S500.arms[a], P = S500.paired_vs_r0[a];
      if (!P) return [ARMS[a], `${A.successes} / ${A.episodes} (${pct(A.success_rate)})`, "reference", "", ""];
      return [ARMS[a], `${A.successes} / ${A.episodes} (${pct(A.success_rate)})`, pts(P.difference), `${pts(P.lower95_one_sided)} to ${pts(P.upper95_one_sided)}`, { text: P.non_inferior ? "non-inferior" : "undecided", bold: true, color: C.accent6 }];
    })], 5.5, TOP, 7.23, [1.5, 2.1, 1.3, 1.3, 1.03], { size: 12, align: "center" });
  const r500 = S500.paired_vs_r0.rtn4, r250 = S250.paired_vs_r0.rtn4, g250 = S250.paired_vs_r0.gptq4, r20 = S20.paired_vs_r0.rtn4, g20 = S20.paired_vs_r0.gptq4;
  y = addParas(s, [
    "Both lower bounds are above the −5 margin: **both are non-inferior** at the design's 500-pair test. GPTQ at 4 bits was the prediction fixed in advance; RTN is reported as an estimate. Non-inferior means not worse by 5 points or more, not equal, and it holds for this suite and this seed.",
    `The same holds on the 250 stage-1 episodes: RTN ${pts(r250.difference)} (${pts(r250.lower95_one_sided)} to ${pts(r250.upper95_one_sided)}), GPTQ ${pts(g250.difference)} (${pts(g250.lower95_one_sided)} to ${pts(g250.upper95_one_sided)}).`,
    `Dense is ${pct(S500.arms.r0.success_rate)} here against ${pct(S20.arms.r0.success_rate, 0)} on the first 100 because the other five tasks are harder (task 5: ${S500.arms.r0.per_task["5"]}).`,
  ], 5.5, y + 0.2, 7.23, { size: 12.5 });
  card(s, 5.5, y + 0.1, 7.23, 1.3);
  label(s, "Noise floor", 5.7, y + 0.2, 6.8, { size: 13 });
  addParas(s, [`Two runs of the dense model, same episodes and noise, disagree on ${REP.flips} of ${REP.pairs} (${REP.success_to_failure} each way). RTN disagrees with dense on ${Math.round(r20.discordant * r20.pairs)} of those 100 and GPTQ on ${Math.round(g20.discordant * g20.pairs)}; over 500, ${pct(r500.discordant)} and ${pct(g500.discordant)}. Compressing to 4 bits changes outcomes about as much as rerunning the dense model.`], 5.7, y + 0.5, 6.85, { size: 12, bullet: false });

  // 13 what the results say
  s = newSlide("What the results say");
  const w20 = S20.arms["wsvd-w4"].successes, s20 = S20.arms["svd-w4"].successes;
  y = addParas(s, [
    `At matched bytes, **4-bit quantization keeps the policy's success and rank-${rank} low rank does not**.`,
    "The open-loop ranking of the two families carried over to closed loop.",
    "Inside quantization it did not: GPTQ's lower layer error bought no measurable success over RTN. Likely reason: RTN's error is already below what the closed loop can feel; the noise floor supports this. Calibration mismatch does not explain it.",
    `Whitening is worth ${w20 - s20} points for low rank (${w20} against ${s20} of 100), and is still ${S20.arms.r0.successes - w20} below dense.`,
  ], MX, TOP, 5.9, { gap: 9 });
  const yf = await addFig(s, path.join(FIG, "spectra.png"), 6.8, TOP, 5.93, 3.2, "Energy a rank-r copy keeps, weights and outputs");
  card(s, 6.8, yf + 0.25, 5.93, 1.85);
  label(s, "Why low rank loses: the weights have a flat spectrum", 7.05, yf + 0.37, 5.4, { size: 13 });
  addParas(s, [`Rank ${rank} keeps ${pct(kept("gate_up", "weight"), 0)} of the weight energy on gate and up and ${pct(kept("down", "weight"), 0)} on down.`, `On real inputs it keeps ${pct(kept("gate_up", "whitened"), 0)} of the output energy on gate and up but ${pct(kept("down", "whitened"), 0)} on down, where whitened SVD stays weak.`], 7.05, yf + 0.72, 5.45, { size: 12.5 });

  // 14 limits
  section = "Conclusion";
  pres.addSection({ title: section });
  s = newSlide("Limits");
  const lim = [["One suite, one seed", `LIBERO-Spatial only. The quantized arms ran all 10 tasks (${S500.arms.r0.episodes} episodes); the low-rank arms ran 5 tasks (${S20.arms.r0.episodes}) and were stopped as futile.`],
    ["MLPs only", "Attention is dense. GPTQ here is not sequential. Runs are not bit-reproducible."],
    ["No speed result", "Every arm runs rebuilt dense weights, so the saving shown is storage. A speedup would need a kernel that reads the packed weights."],
    ["One execution horizon", "Every episode executed one action per decision, the checkpoint's setting. Longer executed chunks were not tested."],
    ["One byte point in closed loop", "Only the 4-bit point ran episodes. 2, 3, 6 and 8 bits and their matched ranks exist open loop only."],
    ["Non-inferior is not equal", "It means not worse by 5 points or more, on these tasks, with these starting scenes and this seed."]];
  lim.forEach(([h, t], i) => {
    const cw = (CW - 0.6) / 3, x = MX + (i % 3) * (cw + 0.3), yy = TOP + Math.floor(i / 3) * 2.7;
    card(s, x, yy, cw, 2.5);
    label(s, h, x + 0.25, yy + 0.2, cw - 0.5, { size: 16 });
    addParas(s, [t], x + 0.25, yy + 0.7, cw - 0.5, { size: 13, bullet: false });
  });

  // 15 takeaways
  s = newSlide("Takeaways", "DARK");
  s.addText("For this action expert at this byte budget: spend bytes on bits, not rank.", { x: MX, y: TOP, w: CW, h: 1.2, fontSize: 30, bold: true, color: C.background1, isTextBox: true, margin: 0, valign: "middle" });
  const take = [[`${S500.arms.rtn4.successes} / ${S500.arms.gptq4.successes} / ${S500.arms.r0.successes}`, "RTN, GPTQ and dense successes of 500. Both 4-bit arms are non-inferior."],
    [`${S20.arms["wsvd-w4"].successes} / ${S20.arms["svd-w4"].successes} / ${S20.arms.r0.successes}`, `Whitened SVD, SVD and dense successes of 100, at rank ${rank} and the same bytes.`],
    [`${pct(kept("gate_up", "weight"), 0)}`, `of the weight energy survives at rank ${rank}: the weights are not low rank; the outputs partly are.`]];
  take.forEach(([big, t], i) => {
    const cw = (CW - 0.6) / 3, x = MX + i * (cw + 0.3);
    s.addShape(pres.ShapeType.roundRect, { x, y: 2.9, w: cw, h: 2.0, rectRadius: 0.06, fill: { color: C.background1, transparency: 90 }, line: { color: C.background2, width: 0.75 } });
    s.addText(big, { x: x + 0.25, y: 3.0, w: cw - 0.5, h: 0.8, fontSize: 30, bold: true, color: C.background1, isTextBox: true, margin: 0, valign: "middle" });
    s.addText(t, { x: x + 0.25, y: 3.8, w: cw - 0.5, h: 1.0, fontSize: 13, color: C.background2, isTextBox: true, margin: 0, valign: "top" });
  });
  addParas(s, [
    "Layer error ranks the two families correctly and is cheap; it does not replace closed-loop episodes.",
    "Next, for the report: the attention ablation, and a smaller budget (3 bits), where the two families may cross.",
  ], MX, 5.25, CW, { color: C.background1, size: 15 });

  await pres.writeFile({ fileName: OUT });
  await writeThemeColors(OUT);
  console.log(OUT);
}

build().catch((e) => { console.error(e); process.exit(1); });
