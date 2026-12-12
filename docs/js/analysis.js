/* Shared analysis view: preprocessing stages, animated gauge, numbers, occlusion explanation, report. */
"use strict";

const ANALYSIS_HTML = `
<div class="steps" data-r="steps">
  <span class="step" data-s="load"><i></i>Load</span><span class="step" data-s="prep"><i></i>Preprocess</span>
  <span class="step" data-s="infer"><i></i>Inference</span><span class="step" data-s="explain"><i></i>Explain</span></div>
<div class="analysis">
  <div class="panel">
    <div class="panel-head"><h3>What the model sees</h3><div class="spacer"></div><span class="tag" data-r="modality"></span></div>
    <div class="panel-body">
      <div class="views">
        <div class="view"><canvas data-r="c0"></canvas><small data-r="l0"></small></div>
        <div class="view"><canvas data-r="c1"></canvas><small data-r="l1"></small></div>
        <div class="view"><canvas data-r="c2"></canvas><small>Explanation (occlusion)</small></div>
      </div>
      <div style="margin-top:14px">
        <div style="display:flex;justify-content:space-between;font-size:13px" class="muted"><span>Explanation opacity</span><span data-r="occ">waiting</span></div>
        <input class="slider" type="range" min="0" max="100" value="65" data-r="alpha" aria-label="Explanation opacity">
        <div class="legend"><span><i style="background:#e63946"></i>pushes the probability up</span><span><i style="background:#2563eb"></i>pushes it down</span></div>
      </div>
    </div>
  </div>
  <div class="panel">
    <div class="panel-head"><h3>Result</h3><div class="spacer"></div><button class="btn sm no-print" data-r="report" disabled>Download PDF report</button></div>
    <div class="panel-body">
      <div class="gauge-wrap">
        <canvas class="gauge" data-r="gauge"></canvas>
        <div>
          <p class="verdict" data-r="verdict">Analysing…</p>
          <p class="muted" style="margin:0 0 10px;font-size:14px" data-r="sub"></p>
          <div class="bar"><i data-r="bar"></i></div>
          <div style="display:flex;justify-content:space-between;font-size:12px" class="faint mono"><span>0</span><span data-r="thr">threshold 0.50</span><span>1</span></div>
        </div>
      </div>
      <dl class="metric-list" data-r="metrics"></dl>
      <p class="faint" style="font-size:12.5px;margin:14px 0 0" data-r="context"></p>
    </div>
  </div>
</div>`;

let analysisToken = 0;
// mean channel difference: ~0 for grayscale X-rays, clearly above 0 for colour dermoscopy photos
function colourfulness(img) { const d = img.data, step = Math.max(4, Math.floor(d.length / 4 / 20000) * 4); let s = 0, n = 0;
  for (let i = 0; i < d.length; i += step) { s += Math.abs(d[i] - d[i + 1]) + Math.abs(d[i + 1] - d[i + 2]); n++; } return s / n; }
async function runAnalysis(root, kind, imageData, meta = {}) {
  const token = ++analysisToken, stale = () => token !== analysisToken;
  root.innerHTML = ANALYSIS_HTML;
  const cf = colourfulness(imageData);
  const mismatch = kind === "derm" && cf < 4 ? "cxr" : kind === "cxr" && cf > 18 ? "derm" : null;
  if (mismatch && meta.onSwitch) {
    const n = document.createElement("div"); n.className = "notice"; n.style.marginBottom = "14px";
    n.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/></svg>
      <div style="flex:1"><b>${mismatch === "cxr" ? "This looks like a grayscale image, such as an X-ray." : "This looks like a colour photograph, not an X-ray."}</b>
      The ${kind === "derm" ? "dermoscopy" : "chest X-ray"} model only gives meaningful results on its own image type.</div>
      <button class="btn sm primary" type="button">Analyse as ${mismatch === "cxr" ? "chest X-ray" : "dermoscopy"}</button>`;
    n.querySelector("button").onclick = () => meta.onSwitch(mismatch);
    root.prepend(n);
  }
  const $ = k => root.querySelector(`[data-r="${k}"]`);
  const setStep = (s, st) => root.querySelector(`[data-s="${s}"]`).className = "step " + st;
  const M = MODELS[kind];
  $("modality").textContent = kind === "derm" ? "Optical · dermoscopy" : "Radiologic · chest X-ray";
  $("modality").className = "tag " + (kind === "derm" ? "accent" : "ref");
  setStep("load", "done"); setStep("prep", "run");
  await new Promise(r => setTimeout(r, 30));
  const t0 = performance.now();
  const pre = preprocess(kind, imageData);
  pre.stages.forEach((s, i) => { drawRGB($("c" + i), s.rgb, s.size); $("l" + i).textContent = s.label; });
  drawRGB($("c2"), pre.stages[1].rgb, 224);
  setStep("prep", "done"); setStep("infer", "run");
  const p = await predict(kind, pre.tensor);
  const ms = performance.now() - t0;
  setStep("infer", "done");
  const hi = p >= M.threshold;
  $("verdict").textContent = hi ? `Higher likelihood of ${M.positive}` : `Lower likelihood of ${M.positive}`;
  $("verdict").className = "verdict " + (hi ? "hi" : "lo");
  $("sub").textContent = `The model gives ${(p * 100).toFixed(1)}% for ${M.positive} (decision threshold ${M.threshold.toFixed(2)}).`;
  drawGauge($("gauge"), p, M.threshold);
  requestAnimationFrame(() => { $("bar").style.width = (p * 100) + "%"; $("bar").style.background = hi ? "var(--risk)" : "var(--good)"; });
  const rows = [["Model", M.title], ["Probability", p.toFixed(4)], ["Image size", `${imageData.width} × ${imageData.height} px`], ["Inference", `${ms.toFixed(0)} ms in your browser`]];
  if (meta.truth) rows.push(["Ground truth", meta.truth]);
  if (meta.site) rows.push(["Site", meta.site]);
  if (meta.extra) rows.push(...meta.extra);
  if (meta.ref != null) rows.push(["Python reference", `${meta.ref.toFixed(4)} (difference ${(Math.abs(p - meta.ref) * 100).toFixed(1)} points)`]);
  $("metrics").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  $("context").innerHTML = kind === "derm"
    ? "At sites it was not trained on, this model's AUROC ranged from 0.64 to 0.80 (mean 0.72). Treat the number as a research estimate, not a diagnosis."
    : "On the PneumoniaMNIST test split this model reached AUROC 0.970. It was trained on paediatric X-rays from one hospital and has not been validated at other sites.";

  setStep("explain", "run");
  let heat;
  try { heat = await occlusionMap(kind, pre.tensor, p, { shouldStop: stale, onProgress: f => { $("occ").textContent = `computing ${(f * 100).toFixed(0)}%`; } }); }
  catch (e) { if (stale()) return { p }; throw e; }
  if (stale()) return { p };
  const draw = () => drawHeat($("c2"), pre.stages[1].rgb, heat, $("alpha").value / 100);
  const maxDrop = draw();
  $("alpha").oninput = draw;
  $("occ").textContent = `largest change ${maxDrop.toFixed(2)} log-odds`;
  setStep("explain", "done");
  const rep = $("report"); rep.disabled = false;
  rep.onclick = async () => { const t0 = rep.textContent; rep.disabled = true; rep.textContent = "Preparing PDF…";
    try { await downloadReport({ kind, p, meta, rows, canvases: [$("c0"), $("c1"), $("c2")], labels: [$("l0").textContent, $("l1").textContent], mismatch, name: meta.name || "image" }); }
    catch (e) { alert(e.message); } rep.textContent = t0; rep.disabled = false; };
  return { p, heat };
}

/* ---------- PDF report (A4), generated in the browser with jsPDF ---------- */
function loadJsPDF() {
  if (window.jspdf) return Promise.resolve();
  return new Promise((res, rej) => { const s = document.createElement("script");
    s.src = "https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js";
    s.onload = res; s.onerror = () => rej(new Error("Could not load the PDF library.")); document.head.append(s); });
}
// jsPDF core fonts are Latin-1 only: map the few typographic characters the page uses
const pdfText = v => String(v).replace(/[×]/g, "x").replace(/[·•]/g, "-").replace(/[–—]/g, "-")
  .replace(/[→]/g, "->").replace(/[‘’]/g, "'").replace(/[“”]/g, '"').replace(/[^\x00-\xff]/g, "");

async function downloadReport({ kind, p, meta = {}, rows, canvases, labels = [], mismatch = null, name }) {
  await loadJsPDF();
  const { jsPDF } = window.jspdf, M = MODELS[kind], hi = p >= M.threshold;
  const doc = new jsPDF({ unit: "mm", format: "a4" }), W = 210, H = 297, mx = 16;
  const ACC = [11, 143, 128], INK = [14, 22, 33], MUTE = [100, 112, 128], LINE = [223, 228, 235];
  const RISK = [192, 57, 43], GOOD = [35, 122, 82], SOFT = [240, 247, 246];
  const now = new Date(), stamp = now.toISOString().replace("T", " ").slice(0, 16) + " UTC";
  const rid = "CMV-" + now.toISOString().slice(0, 10).replace(/-/g, "") + "-" + Math.random().toString(36).slice(2, 7).toUpperCase();
  const txt = (s, x, y, o = {}) => { doc.setFont("helvetica", o.bold ? "bold" : "normal"); doc.setFontSize(o.size || 10);
    doc.setTextColor(...(o.color || INK)); doc.text(pdfText(s), x, y, { align: o.align || "left", maxWidth: o.maxWidth }); };

  const FOOT = H - 38, need = h => { if (y + h > FOOT) { doc.addPage(); doc.setFillColor(...ACC); doc.rect(0, 0, W, 8, "F"); y = 20; } };
  // header band
  doc.setFillColor(...ACC); doc.rect(0, 0, W, 30, "F");
  doc.setFillColor(255, 255, 255); doc.roundedRect(mx, 8, 14, 14, 3, 3, "F");
  doc.setFillColor(...ACC); [[19.5, 12.5], [26.5, 12.5], [19.5, 18.5], [26.5, 18.5]].forEach(([cx, cy], i) => { doc.setGState(new doc.GState({ opacity: 1 - i * .18 })); doc.circle(cx, cy, 2.1, "F"); });
  doc.setGState(new doc.GState({ opacity: 1 }));
  txt("CrossSite MedVision", mx + 19, 14.5, { bold: true, size: 15, color: [255, 255, 255] });
  txt("Medical image analysis report", mx + 19, 21, { size: 10, color: [220, 245, 241] });
  txt(stamp, W - mx, 14.5, { size: 9, color: [255, 255, 255], align: "right" });
  txt("Report " + rid, W - mx, 21, { size: 9, color: [220, 245, 241], align: "right" });

  // title row
  var y = 40;
  txt(M.title, mx, y, { bold: true, size: 13 });
  txt("File: " + name, mx, y + 6, { size: 9.5, color: MUTE });
  // image-type warning, same check as the on-screen notice
  const WARN = mismatch ? 15 : 0;
  if (mismatch) {
    doc.setFillColor(255, 247, 237); doc.setDrawColor(234, 88, 12); doc.setLineWidth(.4); doc.roundedRect(mx, y + 10, W - 2 * mx, 12, 2, 2, "FD");
    txt("Check the image type: " + (mismatch === "cxr" ? "this looks like a grayscale image such as an X-ray" : "this looks like a colour photograph, not an X-ray") + ".", mx + 4, y + 15, { bold: true, size: 9, color: [154, 52, 18] });
    txt("The " + (kind === "derm" ? "dermoscopy" : "chest X-ray") + " model only gives meaningful results on its own image type, so this result should not be interpreted.", mx + 4, y + 19.5, { size: 8.5, color: [154, 52, 18] });
  }

  // result box
  y = 50 + WARN; const bh = 38;
  doc.setFillColor(...SOFT); doc.setDrawColor(...LINE); doc.roundedRect(mx, y, W - 2 * mx, bh, 3, 3, "FD");
  doc.setFillColor(...(hi ? RISK : GOOD)); doc.roundedRect(mx, y, 3, bh, 1.5, 1.5, "F");
  txt("RESULT", mx + 8, y + 9, { bold: true, size: 8.5, color: MUTE });
  txt((hi ? "Higher" : "Lower") + " likelihood of " + M.positive, mx + 8, y + 17, { bold: true, size: 14, color: hi ? RISK : GOOD });
  txt((p * 100).toFixed(1) + "%", mx + 8, y + 29, { bold: true, size: 24 });
  txt("model probability of " + M.positive + "  (decision threshold " + M.threshold.toFixed(2) + ")", mx + 8, y + 34.5, { size: 9, color: MUTE });
  // probability bar with threshold marker
  const bx = mx + 92, bw = W - mx - 8 - bx, by = y + 25;
  doc.setFillColor(...LINE); doc.roundedRect(bx, by, bw, 4, 2, 2, "F");
  doc.setFillColor(...(hi ? RISK : GOOD)); if (p > .004) doc.roundedRect(bx, by, Math.max(4, bw * p), 4, 2, 2, "F");
  doc.setDrawColor(...MUTE); doc.setLineWidth(.5); doc.line(bx + bw * M.threshold, by - 2.5, bx + bw * M.threshold, by + 6.5);
  txt("0", bx, by + 10, { size: 8, color: MUTE }); txt("threshold", bx + bw * M.threshold, by + 10, { size: 8, color: MUTE, align: "center" }); txt("1", bx + bw, by + 10, { size: 8, color: MUTE, align: "right" });
  if (meta.truth) txt("Ground truth: " + meta.truth, bx, y + 17, { size: 9.5, color: INK, maxWidth: bw });

  // images
  y = 98 + WARN; txt("What the model saw", mx, y, { bold: true, size: 11.5 });
  const iw = Math.min((W - 2 * mx - 2 * 6) / 3, 46), ix0 = (W - (3 * iw + 2 * 6)) / 2;
  const caps = [labels[0] || "Original (centre crop)", labels[1] || "Model input after preprocessing", "Explanation (occlusion map)"];
  canvases.forEach((c, i) => { const x = ix0 + i * (iw + 6);
    doc.setDrawColor(...LINE); doc.setLineWidth(.3); doc.addImage(c.toDataURL("image/jpeg", .92), "JPEG", x, y + 4, iw, iw); doc.rect(x, y + 4, iw, iw);
    txt(caps[i], x + iw / 2, y + iw + 9, { size: 8.5, color: MUTE, align: "center", maxWidth: iw }); });
  doc.setFont("helvetica", "normal"); doc.setFontSize(8.5);
  const capLines = Math.max(...caps.map(c => doc.splitTextToSize(pdfText(c), iw).length));
  y = y + iw + 14 + (capLines - 1) * 3.6;
  doc.setFillColor(230, 57, 70); doc.rect(ix0, y - 2.6, 3, 3, "F"); txt("red areas raised the probability", ix0 + 5, y, { size: 8.5, color: MUTE });
  doc.setFillColor(37, 99, 235); doc.rect(ix0 + 58, y - 2.6, 3, 3, "F"); txt("blue areas lowered it", ix0 + 63, y, { size: 8.5, color: MUTE });

  // details table
  y += 8; need(12 + 7 * Math.min(rows.length, 3)); txt("Details", mx, y, { bold: true, size: 11.5 }); y += 3;
  const tw = W - 2 * mx;
  rows.forEach(([k, v], i) => { const rh = 6.1; need(rh);
    if (i % 2 === 0) { doc.setFillColor(247, 249, 251); doc.rect(mx, y, tw, rh, "F"); }
    txt(k, mx + 3, y + 4.3, { size: 9, color: MUTE }); txt(v, mx + 52, y + 4.3, { size: 9, maxWidth: tw - 55 }); y += rh; });
  doc.setDrawColor(...LINE); doc.line(mx, y, W - mx, y);

  // how to read
  y += 7.5; need(20); txt("How to read this report", mx, y, { bold: true, size: 11.5 }); y += 5.5;
  const ctx = kind === "derm"
    ? "The dermoscopy model was trained on HAM10000 images from four acquisition sites. On sites it had not seen during training, its AUROC ranged from 0.64 to 0.80 (mean 0.72), so a probability from a new clinic should be treated as a research estimate."
    : "The chest X-ray model was trained on paediatric images from one hospital (PneumoniaMNIST) and reached AUROC 0.970 on that dataset's held-out test split. It has not been validated at other sites or on adult X-rays.";
  const para = [ctx, "The explanation map hides one patch of the image at a time and records how much the model's log-odds change. It shows which regions influenced this prediction; it does not show where a lesion or a pathology is located.",
    "The image was processed entirely in the browser and was not uploaded to any server."];
  para.forEach(t => { doc.setFont("helvetica", "normal"); doc.setFontSize(8.6); const lines = doc.splitTextToSize(pdfText(t), tw); need(lines.length * 3.8); doc.setFont("helvetica", "normal"); doc.setFontSize(8.6); doc.setTextColor(...INK); doc.text(lines, mx, y); y += lines.length * 3.8 + 1.6; });

  // footer on every page
  const np = doc.getNumberOfPages();
  for (let pg = 1; pg <= np; pg++) { doc.setPage(pg);
    doc.setFillColor(255, 247, 237); doc.setDrawColor(243, 196, 139); doc.setLineWidth(.3); doc.roundedRect(mx, H - 32, tw, 13, 2, 2, "FD");
    txt("Research software, not a medical device. This report must not be used to diagnose or treat a patient.", mx + 4, H - 24.2, { size: 8.8, bold: true, color: [154, 52, 18], maxWidth: tw - 8 });
    doc.setDrawColor(...LINE); doc.line(mx, H - 14, W - mx, H - 14);
    txt("tahmidashraf.github.io/crosssite-medvision  -  " + rid, mx, H - 9, { size: 8, color: MUTE });
    txt(`Page ${pg} of ${np}`, W - mx, H - 9, { size: 8, color: MUTE, align: "right" }); }

  const file = `CrossSite-report-${name.replace(/\.[^.]+$/, "").replace(/[^\w-]+/g, "_")}.pdf`;
  doc.save(file);
  return { doc, file };
}
