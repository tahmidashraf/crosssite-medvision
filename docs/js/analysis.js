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
    <div class="panel-head"><h3>Result</h3><div class="spacer"></div><button class="btn sm no-print" data-r="report" disabled>Download report</button></div>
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
  rep.onclick = () => downloadReport({ kind, p, meta, rows, canvases: [$("c0"), $("c1"), $("c2")], name: meta.name || "image" });
  return { p, heat };
}

function downloadReport({ kind, p, rows, canvases, name }) {
  const M = MODELS[kind], when = new Date().toISOString().replace("T", " ").slice(0, 16) + " UTC";
  const imgs = canvases.map(c => `<img src="${c.toDataURL("image/png")}" style="width:31%;border:1px solid #ddd;border-radius:6px">`).join(" ");
  const html = `<!doctype html><html><head><meta charset="utf-8"><title>CrossSite MedVision report</title>
<style>body{font:14px/1.5 system-ui,sans-serif;max-width:760px;margin:30px auto;color:#111;padding:0 16px}h1{font-size:20px}td{padding:4px 10px 4px 0;vertical-align:top}.w{background:#fff7ed;border:1px solid #f3c48b;padding:10px;border-radius:6px;font-size:13px}</style></head><body>
<h1>CrossSite MedVision · analysis report</h1><p>${M.title} · generated ${when} · file: ${name}</p>
<p style="font-size:18px"><b>Probability of ${M.positive}: ${(p * 100).toFixed(1)}%</b> (threshold ${M.threshold})</p>
<div>${imgs}</div><p style="font-size:12px;color:#555">Left to right: original crop, model input after preprocessing, occlusion explanation (red raises, blue lowers the probability).</p>
<table>${rows.map(([k, v]) => `<tr><td><b>${k}</b></td><td>${v}</td></tr>`).join("")}</table>
<p class="w">Research software, not a medical device. Generated entirely in the browser; no image was uploaded. Validation results: https://tahmidashraf.github.io/crosssite-medvision/research.html</p></body></html>`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  a.download = `crosssite-report-${name.replace(/\.[^.]+$/, "")}.html`; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
