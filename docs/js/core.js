/* CrossSite MedVision: shared shell, preprocessing, inference and explainability.
   Everything runs in the browser. No image or result leaves the user's computer. */
"use strict";

const ORT_VERSION = "1.20.1";
const PAGES = [
  ["index.html", "Overview"], ["samples.html", "Sample results"], ["studio.html", "Analyse an image"],
  ["validate.html", "Validate on your data"], ["research.html", "Research"],
];
const LOGO = `<svg viewBox="0 0 32 32" aria-hidden="true"><rect x="1" y="1" width="30" height="30" rx="8" fill="var(--accent)"/>
  <circle cx="11" cy="12" r="3.2" fill="#fff"/><circle cx="21" cy="12" r="3.2" fill="#fff" opacity=".7"/>
  <circle cx="11" cy="21" r="3.2" fill="#fff" opacity=".55"/><circle cx="21" cy="21" r="3.2" fill="#fff" opacity=".4"/>
  <path d="M11 12 L21 21" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/></svg>`;

/* ------------------------------------------------------------------ shell */
function mountShell() {
  const here = location.pathname.split("/").pop() || "index.html";
  const top = document.createElement("header");
  top.className = "topbar";
  top.innerHTML = `<a class="brand" href="index.html">${LOGO}<b>CrossSite MedVision</b><span>multi-site medical image AI</span></a>
    <nav class="nav" id="nav">${PAGES.map(([h, t]) => `<a href="${h}"${h === here ? ' aria-current="page"' : ""}>${t}</a>`).join("")}</nav>
    <div class="spacer"></div>
    <button class="icon-btn" id="themeBtn" title="Switch light / dark" aria-label="Switch light or dark theme">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg></button>
    <button class="icon-btn menu-btn" id="menuBtn" aria-label="Menu"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M4 12h16M4 17h16"/></svg></button>`;
  document.body.prepend(top);
  const foot = document.createElement("footer");
  foot.innerHTML = `<div class="wrap"><div>CrossSite MedVision · Md. Tahmid Ashraf Chowdhury · research software, not a medical device.</div>
    <div><a href="https://github.com/tahmidashraf/crosssite-medvision">Source code</a> · MIT License · HAM10000 images CC BY-NC 4.0</div></div>`;
  document.body.append(foot);
  try { const t = localStorage.getItem("cmv-theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* storage blocked */ }
  document.getElementById("themeBtn").onclick = () => {
    const dark = getComputedStyle(document.documentElement).colorScheme.includes("dark");
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("cmv-theme", next); } catch (e) { /* ignore */ }
    window.dispatchEvent(new Event("themechange"));
  };
  document.getElementById("menuBtn").onclick = () => document.getElementById("nav").classList.toggle("open");
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: .15 });
  document.querySelectorAll(".reveal").forEach(el => io.observe(el));
}
const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const cssVar = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const f3 = x => Number(x).toFixed(3);

function countUp(el, to, digits = 3, ms = 1200, prefix = "", suffix = "") {
  if (reducedMotion()) { el.textContent = prefix + to.toFixed(digits) + suffix; return; }
  const t0 = performance.now();
  const tick = t => { const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3);
    el.textContent = prefix + (to * e).toFixed(digits) + suffix; if (k < 1) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}

/* ------------------------------------------------------------------ models */
const MODELS = {
  derm: { file: "model/derm_malignancy.onnx", out: "p_malignant", positive: "malignancy", negative: "benign",
          title: "Dermoscopy · skin lesion malignancy", threshold: 0.5 },
  cxr: { file: "model/cxr_pneumonia.onnx", out: "p_pneumonia", positive: "pneumonia", negative: "normal",
         title: "Chest X-ray · pneumonia", threshold: 0.5 },
};
const sessions = {};
function loadOrt() {
  if (window.ort) return Promise.resolve();
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.min.js`;
    s.onload = () => { ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`; res(); };
    s.onerror = () => rej(new Error("Could not load ONNX Runtime Web"));
    document.head.append(s);
  });
}
async function getSession(kind) {
  if (!sessions[kind]) sessions[kind] = loadOrt().then(() => ort.InferenceSession.create(MODELS[kind].file, { executionProviders: ["wasm"] }));
  return sessions[kind];
}

/* ------------------------------------------------------------------ image decoding */
async function fileToImageData(file) {
  if (/\.dcm$/i.test(file.name) || file.type === "application/dicom") return dicomToImageData(await file.arrayBuffer());
  const url = URL.createObjectURL(file);
  try { return await urlToImageData(url); } finally { URL.revokeObjectURL(url); }
}
function urlToImageData(url) {
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => { const c = document.createElement("canvas"); c.width = im.naturalWidth; c.height = im.naturalHeight;
      const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); res(x.getImageData(0, 0, c.width, c.height)); };
    im.onerror = () => rej(new Error("This file could not be read as an image."));
    im.src = url;
  });
}
/* Minimal DICOM reader: uncompressed little-endian (implicit or explicit VR), 8/16-bit grayscale. */
function dicomToImageData(buf) {
  const dv = new DataView(buf), u8 = new Uint8Array(buf);
  if (String.fromCharCode(...u8.slice(128, 132)) !== "DICM") throw new Error("Not a DICOM file (missing DICM marker).");
  let p = 132, explicit = true, ts = "";
  const tags = {};
  const LONG = new Set(["OB", "OW", "OF", "SQ", "UT", "UN", "OD", "OL", "UC", "UR"]);
  while (p < buf.byteLength - 8) {
    const g = dv.getUint16(p, true), e = dv.getUint16(p + 2, true);
    const tag = ((g << 16) | e) >>> 0;
    let vr = String.fromCharCode(u8[p + 4], u8[p + 5]), len, hdr;
    const useExplicit = g === 2 || explicit;
    if (useExplicit && /^[A-Z]{2}$/.test(vr)) {
      if (LONG.has(vr)) { len = dv.getUint32(p + 8, true); hdr = 12; } else { len = dv.getUint16(p + 6, true); hdr = 8; }
    } else { vr = ""; len = dv.getUint32(p + 4, true); hdr = 8; }
    const start = p + hdr;
    if (tag === 0x00020010) { ts = String.fromCharCode(...u8.slice(start, start + len)).replace(/\0/g, "").trim();
      explicit = ts !== "1.2.840.10008.1.2"; }
    if (tag === 0x7FE00010) { tags.pixel = [start, len]; break; }
    if (len === 0xFFFFFFFF) throw new Error("Undefined-length DICOM elements are not supported. Please export the image as PNG.");
    if ([0x00280010, 0x00280011, 0x00280100, 0x00280103, 0x00280002].includes(tag)) tags[tag] = dv.getUint16(start, true);
    if ([0x00281050, 0x00281051, 0x00280004, 0x00281052, 0x00281053].includes(tag)) tags[tag] = String.fromCharCode(...u8.slice(start, start + len)).trim();
    p = start + len;
  }
  if (ts && !["1.2.840.10008.1.2", "1.2.840.10008.1.2.1"].includes(ts))
    throw new Error("This DICOM file is compressed (transfer syntax " + ts + "). Please export it as PNG or JPEG.");
  if (!tags.pixel) throw new Error("No pixel data found in this DICOM file.");
  const rows = tags[0x00280010], cols = tags[0x00280011], bits = tags[0x00280100] || 16, signed = tags[0x00280103] === 1;
  if ((tags[0x00280002] || 1) !== 1) throw new Error("Only grayscale DICOM images are supported.");
  const n = rows * cols, raw = new Float32Array(n), [off] = tags.pixel;
  const slope = parseFloat(tags[0x00281053] || "1"), inter = parseFloat(tags[0x00281052] || "0");
  for (let i = 0; i < n; i++) {
    const v = bits === 8 ? u8[off + i] : signed ? dv.getInt16(off + 2 * i, true) : dv.getUint16(off + 2 * i, true);
    raw[i] = v * slope + inter;
  }
  let lo, hi;
  const wc = parseFloat((tags[0x00281050] || "").split("\\")[0]), ww = parseFloat((tags[0x00281051] || "").split("\\")[0]);
  if (isFinite(wc) && isFinite(ww) && ww > 1) { lo = wc - ww / 2; hi = wc + ww / 2; }
  else { lo = Infinity; hi = -Infinity; for (const v of raw) { if (v < lo) lo = v; if (v > hi) hi = v; } }
  const inv = (tags[0x00280004] || "").includes("MONOCHROME1");
  const out = new ImageData(cols, rows);
  for (let i = 0; i < n; i++) {
    let g = Math.round(255 * Math.min(1, Math.max(0, (raw[i] - lo) / (hi - lo || 1))));
    if (inv) g = 255 - g;
    out.data[i * 4] = out.data[i * 4 + 1] = out.data[i * 4 + 2] = g; out.data[i * 4 + 3] = 255;
  }
  return out;
}

/* ------------------------------------------------------------------ preprocessing */
// Shades-of-Gray colour constancy (p = 6), same as medcv/preprocess.py (truncating to uint8).
function shadesOfGray(img, p = 6) {
  const d = new Uint8ClampedArray(img.data), n = d.length / 4, acc = [0, 0, 0];
  for (let i = 0; i < d.length; i += 4) for (let c = 0; c < 3; c++) acc[c] += Math.pow(d[i + c], p);
  const norm = acc.map(a => Math.pow(a / n, 1 / p)), L = Math.hypot(...norm), gain = norm.map(x => L / (x * Math.sqrt(3) + 1e-6));
  for (let i = 0; i < d.length; i += 4) for (let c = 0; c < 3; c++) d[i + c] = Math.floor(Math.min(255, d[i + c] * gain[c]));
  return new ImageData(d, img.width, img.height);
}
// Area resampling (OpenCV INTER_AREA idea), separable, with a centre crop. Returns Float32 RGB (m*m*3), 0..255.
function areaWeights(n, m) { const s = n / m, W = [];
  for (let o = 0; o < m; o++) { const a = o * s, b = a + s, w = [];
    for (let i = Math.floor(a); i < Math.ceil(b) && i < n; i++) { const ov = Math.min(b, i + 1) - Math.max(a, i); if (ov > 1e-9) w.push([i, ov / s]); }
    W.push(w); } return W; }
function cropAreaResize(img, m) {
  const sw = img.width, s = Math.min(img.width, img.height), x0 = Math.floor((img.width - s) / 2), y0 = Math.floor((img.height - s) / 2), src = img.data;
  const Wx = areaWeights(s, m), tmp = new Float32Array(s * m * 3), out = new Float32Array(m * m * 3);
  for (let y = 0; y < s; y++) for (let o = 0; o < m; o++) { let r = 0, g = 0, b = 0;
    for (const [i, w] of Wx[o]) { const k = ((y0 + y) * sw + x0 + i) * 4; r += src[k] * w; g += src[k + 1] * w; b += src[k + 2] * w; }
    const t = (y * m + o) * 3; tmp[t] = r; tmp[t + 1] = g; tmp[t + 2] = b; }
  for (let o = 0; o < m; o++) for (let x = 0; x < m; x++) { let r = 0, g = 0, b = 0;
    for (const [i, w] of Wx[o]) { const t = (i * m + x) * 3; r += tmp[t] * w; g += tmp[t + 1] * w; b += tmp[t + 2] * w; }
    const u = (o * m + x) * 3; out[u] = Math.round(r); out[u + 1] = Math.round(g); out[u + 2] = Math.round(b); }
  return out;
}
// Bilinear resize of a square single-channel image with OpenCV INTER_LINEAR conventions (half-pixel centres).
function bilinearGray(src, n, m) {
  const out = new Float32Array(m * m), sc = n / m;
  for (let y = 0; y < m; y++) { let fy = (y + .5) * sc - .5; fy = Math.max(0, fy); const y0 = Math.min(n - 1, Math.floor(fy)), y1 = Math.min(n - 1, y0 + 1), wy = fy - y0;
    for (let x = 0; x < m; x++) { let fx = (x + .5) * sc - .5; fx = Math.max(0, fx); const x0 = Math.min(n - 1, Math.floor(fx)), x1 = Math.min(n - 1, x0 + 1), wx = fx - x0;
      out[y * m + x] = (src[y0 * n + x0] * (1 - wx) + src[y0 * n + x1] * wx) * (1 - wy) + (src[y1 * n + x0] * (1 - wx) + src[y1 * n + x1] * wx) * wy; } }
  return out;
}
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
function toTensor(rgb224) { const t = new Float32Array(3 * 224 * 224);
  for (let i = 0; i < 224 * 224; i++) for (let c = 0; c < 3; c++) t[c * 50176 + i] = (rgb224[i * 3 + c] / 255 - MEAN[c]) / STD[c];
  return t; }
/* Returns { tensor, stages: [{label, rgb (size*size*3), size}] } */
function preprocess(kind, img) {
  if (kind === "derm") {
    const orig = cropAreaResize(img, 224), cc = shadesOfGray(img), model = cropAreaResize(cc, 224);
    return { tensor: toTensor(model), stages: [
      { label: "Original (centre crop)", rgb: orig, size: 224 },
      { label: "Colour constancy (Shades-of-Gray)", rgb: model, size: 224 }] };
  }
  // chest X-ray: grayscale -> centre crop -> 128 px (area) -> 224 px (bilinear) -> 3 channels
  const g = new ImageData(img.width, img.height);
  for (let i = 0; i < img.data.length; i += 4) { const v = Math.round(0.299 * img.data[i] + 0.587 * img.data[i + 1] + 0.114 * img.data[i + 2]);
    g.data[i] = g.data[i + 1] = g.data[i + 2] = v; g.data[i + 3] = 255; }
  const orig = cropAreaResize(img, 224);
  const r128 = cropAreaResize(g, 128), one = new Float32Array(128 * 128);
  for (let i = 0; i < one.length; i++) one[i] = r128[i * 3];
  const up = bilinearGray(one, 128, 224), rgb = new Float32Array(224 * 224 * 3);
  for (let i = 0; i < up.length; i++) { const v = Math.round(Math.min(255, Math.max(0, up[i]))); rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v; }
  return { tensor: toTensor(rgb), stages: [
    { label: "Original (centre crop)", rgb: orig, size: 224 },
    { label: "Grayscale, 128 px → 224 px", rgb, size: 224 }] };
}

/* ------------------------------------------------------------------ inference */
const runQueues = {};
async function runModel(kind, feeds) {
  const s = await getSession(kind);
  const prev = runQueues[kind] || Promise.resolve();
  const job = prev.catch(() => {}).then(() => s.run(feeds));
  runQueues[kind] = job.catch(() => {});
  return job;
}
const logit = p => { const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q / (1 - q)); };
async function predict(kind, tensor) {
  await getSession(kind);   // loads ONNX Runtime before a tensor is built
  const out = await runModel(kind, { image: new ort.Tensor("float32", tensor, [1, 3, 224, 224]) });
  return out[MODELS[kind].out].data[0];
}
/* Occlusion sensitivity: slide a patch filled with the ImageNet mean over the input and record how much the
   predicted probability drops. Positive values mark regions that push the prediction up. */
async function occlusionMap(kind, tensor, base, { patch = 40, stride = 16, onProgress, shouldStop } = {}) {
  await getSession(kind);
  const pos = [], baseL = logit(base);
  for (let y = 0; y + patch <= 224; y += stride) for (let x = 0; x + patch <= 224; x += stride) pos.push([x, y]);
  const heat = new Float32Array(224 * 224), cnt = new Float32Array(224 * 224), B = 12;
  for (let i = 0; i < pos.length; i += B) {
    const chunk = pos.slice(i, i + B), batch = new Float32Array(chunk.length * 150528);
    chunk.forEach(([x0, y0], k) => { batch.set(tensor, k * 150528);
      for (let c = 0; c < 3; c++) for (let y = y0; y < y0 + patch; y++) batch.fill(0, k * 150528 + c * 50176 + y * 224 + x0, k * 150528 + c * 50176 + y * 224 + x0 + patch); });
    if (shouldStop && shouldStop()) throw new Error("cancelled");
    const out = await runModel(kind, { image: new ort.Tensor("float32", batch, [chunk.length, 3, 224, 224]) });
    const pr = out[MODELS[kind].out].data;
    chunk.forEach(([x0, y0], k) => { const d = baseL - logit(pr[k]);
      for (let y = y0; y < y0 + patch; y++) for (let x = x0; x < x0 + patch; x++) { heat[y * 224 + x] += d; cnt[y * 224 + x]++; } });
    if (onProgress) onProgress(Math.min(1, (i + B) / pos.length));
    await new Promise(r => setTimeout(r, 0));
  }
  for (let i = 0; i < heat.length; i++) heat[i] = cnt[i] ? heat[i] / cnt[i] : 0;
  return heat;
}

/* ------------------------------------------------------------------ drawing */
function drawRGB(canvas, rgb, size) {
  canvas.width = size; canvas.height = size;
  const x = canvas.getContext("2d"), im = x.createImageData(size, size);
  for (let i = 0; i < size * size; i++) { im.data[i * 4] = rgb[i * 3]; im.data[i * 4 + 1] = rgb[i * 3 + 1]; im.data[i * 4 + 2] = rgb[i * 3 + 2]; im.data[i * 4 + 3] = 255; }
  x.putImageData(im, 0, 0);
}
// diverging colour map: blue (lowers probability) -> transparent -> red (raises probability)
function drawHeat(canvas, baseRgb, heat, alpha = 0.6) {
  drawRGB(canvas, baseRgb, 224);
  const x = canvas.getContext("2d"), im = x.getImageData(0, 0, 224, 224);
  let m = 1e-6; for (const v of heat) m = Math.max(m, Math.abs(v));
  for (let i = 0; i < heat.length; i++) {
    const v = heat[i] / m, a = Math.min(1, Math.abs(v)) * alpha, col = v > 0 ? [230, 57, 70] : [37, 99, 235];
    for (let c = 0; c < 3; c++) im.data[i * 4 + c] = im.data[i * 4 + c] * (1 - a) + col[c] * a;
  }
  x.putImageData(im, 0, 0);
  return m;
}
/* Animated semicircular gauge. */
function drawGauge(canvas, p, threshold = 0.5, animate = true) {
  const dpr = window.devicePixelRatio || 1, W = 190, H = 190;
  canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.width = W + "px"; canvas.style.height = H + "px";
  const x = canvas.getContext("2d"); x.scale(dpr, dpr);
  const cx = W / 2, cy = 112, r = 78, a0 = Math.PI * .8, a1 = Math.PI * 2.2;
  const hi = cssVar("--risk"), lo = cssVar("--good"), track = cssVar("--line-strong"), text = cssVar("--text"), mute = cssVar("--text-3");
  const render = v => {
    x.clearRect(0, 0, W, H);
    x.lineCap = "round"; x.lineWidth = 16;
    x.strokeStyle = track; x.globalAlpha = .6; x.beginPath(); x.arc(cx, cy, r, a0, a1); x.stroke(); x.globalAlpha = 1;
    if (v > .004) { x.strokeStyle = v >= threshold ? hi : lo; x.beginPath(); x.arc(cx, cy, r, a0, a0 + (a1 - a0) * v); x.stroke(); }
    const ta = a0 + (a1 - a0) * threshold; x.strokeStyle = mute; x.lineWidth = 2;
    x.beginPath(); x.moveTo(cx + Math.cos(ta) * (r - 13), cy + Math.sin(ta) * (r - 13)); x.lineTo(cx + Math.cos(ta) * (r + 13), cy + Math.sin(ta) * (r + 13)); x.stroke();
    x.fillStyle = text; x.textAlign = "center"; x.font = `600 34px ${cssVar("--mono")}`; x.fillText((v * 100).toFixed(1) + "%", cx, cy + 10);
    x.fillStyle = mute; x.font = `12px ${cssVar("--sans")}`; x.fillText("model probability", cx, cy + 32);
    x.fillText("0", cx + Math.cos(a0) * r - 4, cy + Math.sin(a0) * r + 22); x.fillText("100", cx + Math.cos(a1) * r + 6, cy + Math.sin(a1) * r + 22);
  };
  if (!animate || reducedMotion()) return render(p);
  const t0 = performance.now(), tick = t => { const k = Math.min(1, (t - t0) / 1100); render(p * (1 - Math.pow(1 - k, 3))); if (k < 1) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}

/* ------------------------------------------------------------------ metrics for validation */
function auroc(y, p) {
  const idx = p.map((v, i) => i).sort((a, b) => p[a] - p[b]);
  let rank = 0, sumPos = 0, nPos = 0, i = 0;
  while (i < idx.length) { let j = i; while (j + 1 < idx.length && p[idx[j + 1]] === p[idx[i]]) j++;
    const r = (i + j) / 2 + 1; for (let k = i; k <= j; k++) if (y[idx[k]]) { sumPos += r; nPos++; } i = j + 1; }
  const nNeg = y.length - nPos; if (!nPos || !nNeg) return NaN;
  return (sumPos - nPos * (nPos + 1) / 2) / (nPos * nNeg);
}
function rocCurve(y, p) {
  const o = p.map((v, i) => i).sort((a, b) => p[b] - p[a]), P = y.filter(Boolean).length, N = y.length - P, pts = [[0, 0]];
  let tp = 0, fp = 0; o.forEach(i => { if (y[i]) tp++; else fp++; pts.push([fp / N, tp / P]); }); return pts;
}
function bootstrapAuc(y, p, B = 500) {
  const v = [], n = y.length;
  for (let b = 0; b < B; b++) { const yy = [], pp = []; for (let i = 0; i < n; i++) { const k = Math.floor(Math.random() * n); yy.push(y[k]); pp.push(p[k]); }
    const a = auroc(yy, pp); if (isFinite(a)) v.push(a); }
  v.sort((a, b) => a - b); return [v[Math.floor(.025 * v.length)], v[Math.floor(.975 * v.length)]];
}

document.addEventListener("DOMContentLoaded", mountShell);
