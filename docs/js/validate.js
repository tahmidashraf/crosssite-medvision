/* External validation on the user's own labelled images. Everything is computed locally. */
"use strict";
(function () {
  const WORDS = {
    derm: { pos: ["malignant", "malignancy", "mal", "melanoma", "mel", "bcc", "akiec", "cancer", "positive", "pos", "1"],
            neg: ["benign", "nv", "naevus", "nevus", "bkl", "df", "vasc", "negative", "neg", "normal", "0"] },
    cxr: { pos: ["pneumonia", "pneu", "abnormal", "positive", "pos", "1"], neg: ["normal", "healthy", "negative", "neg", "0"] },
  };
  const NAMES = { derm: ["malignant", "benign"], cxr: ["pneumonia", "normal"] };
  let mode = "derm", items = [], csvMap = null, csvText = null, derm = null, runId = 0, ciCache = null;
  const $ = id => document.getElementById(id);
  fetch("derm_results.json").then(r => r.json()).then(d => { derm = d; });

  const labelFromWord = w => { w = String(w).trim().toLowerCase(); if (WORDS[mode].pos.includes(w)) return 1; if (WORDS[mode].neg.includes(w)) return 0; return null; };
  function labelFromPath(path) {
    const parts = path.split("/").slice(0, -1).reverse();
    for (const p of parts) { const l = labelFromWord(p); if (l !== null) return l; }
    return null;
  }
  function parseCSV(text) {
    const rows = text.split(/\r?\n/).map(l => l.split(/[,;\t]/).map(s => s.trim().replace(/^"|"$/g, ""))).filter(r => r.length >= 2 && r[0]);
    let fi = 0, li = 1;
    const head = rows[0].map(s => s.toLowerCase());
    if (head.some(h => /file|image|name|id/.test(h))) { fi = head.findIndex(h => /file|image|name|id/.test(h)); li = head.findIndex(h => /label|class|target|dx|diagnosis|y/.test(h)); if (li < 0) li = fi === 0 ? 1 : 0; rows.shift(); }
    const m = new Map();
    rows.forEach(r => { const l = labelFromWord(r[li]); const key = r[fi].split(/[\\/]/).pop().toLowerCase(); if (l !== null) { m.set(key, l); m.set(key.replace(/\.[^.]+$/, ""), l); } });
    return m;
  }
  function applyCSV() {
    if (!csvMap) return;
    items.forEach(it => { const k = it.name.toLowerCase(); const l = csvMap.get(k) ?? csvMap.get(k.replace(/\.[^.]+$/, "")); if (l !== undefined) it.label = l; });
  }
  function setStatus(t) { $("status").innerHTML = t; }

  async function process() {
    if (!items.length) return;
    const my = ++runId, list = items; ciCache = null; $("prog").hidden = false;
    const bar = $("prog").firstElementChild, t0 = performance.now();
    // start downloading demo images in parallel; local files are decoded one at a time to limit memory
    items.forEach(it => { if (it.p == null && it.url && !it.pending) it.pending = urlToImageData(it.url); });
    for (let i = 0; i < list.length; i++) {
      if (my !== runId) return;
      const it = list[i];
      if (it.p == null) {
        try { const img = it.file ? await fileToImageData(it.file) : await (it.pending || urlToImageData(it.url)); it.pending = null;
          it.p = await predict(mode, preprocess(mode, img).tensor); }
        catch (e) { it.error = e.message; }
      }
      if (my !== runId) return;
      bar.style.width = ((i + 1) / list.length * 100) + "%";
      setStatus(`Analysing ${i + 1} of ${list.length} images… <span class="faint">${((performance.now() - t0) / 1000).toFixed(1)} s</span>`);
      if (i % 4 === 3) await new Promise(r => setTimeout(r, 0));
    }
    const ok = items.filter(i => i.p != null), lab = ok.filter(i => i.label != null);
    setStatus(`Done: ${ok.length} images analysed in ${((performance.now() - t0) / 1000).toFixed(1)} s` +
      (items.length - ok.length ? `, ${items.length - ok.length} could not be read` : "") +
      (lab.length < ok.length ? `. <b>${ok.length - lab.length} images have no label</b>; they appear in the table but not in the statistics.` : "."));
    render(true);
  }

  function load(list) {
    items = list; csvMap && applyCSV();
    $("out").hidden = true;
    process();
  }
  const isImage = f => /\.(jpe?g|png|bmp|webp|dcm)$/i.test(f.name) || f.type.startsWith("image/");
  $("folder").onchange = e => { const fs = [...e.target.files].filter(isImage);
    load(fs.map(f => { const rel = f.webkitRelativePath || f.name; return { name: f.name, file: f, rel, label: labelFromPath(rel), p: null }; })); };
  $("files").onchange = e => load([...e.target.files].filter(isImage).map(f => ({ name: f.name, file: f, label: null, p: null })));
  $("csv").onchange = async e => { const f = e.target.files[0]; if (!f) return; csvText = await f.text(); csvMap = parseCSV(csvText);
    setStatus(`Labels loaded for ${csvMap.size / 2 | 0} files.`); if (items.length) { applyCSV(); ciCache = null; if (items.some(i => i.p != null)) render(true); } };
  $("demo").onclick = async () => {
    if (mode === "cxr") {
      const m = await fetch("samples/cxr_set/manifest.json").then(r => r.json());
      $("demoNote").innerHTML = "Demo set: 80 chest X-rays drawn at random from the PneumoniaMNIST <b>official test split</b>, which the model never saw. This is how a real external check looks.";
      load(m.map(s => ({ name: s.file.split("/").pop(), url: "samples/" + s.file, p: null, label: s.label })));
    } else {
      const m = await fetch("samples/derm/samples.json").then(r => r.json());
      $("demoNote").innerHTML = "<b>Workflow demonstration only.</b> These 8 dermoscopy images were part of the model's training data, so the numbers below overstate accuracy. For a genuine check, use your own images or switch to the chest X-ray demo set.";
      load(m.map(s => ({ name: s.file.split("/").pop(), url: "samples/" + s.file, p: null, label: s.malignant ? 1 : 0 })));
    }
    $("demoNote").hidden = false;
  };
  ["folder", "files"].forEach(id => $(id).addEventListener("change", () => { $("demoNote").hidden = true; }));
  document.querySelectorAll(".seg button").forEach(b => b.onclick = () => { if (mode === b.dataset.m) return; mode = b.dataset.m;
    document.querySelectorAll(".seg button").forEach(x => x.setAttribute("aria-selected", x === b));
    if (csvText) csvMap = parseCSV(csvText);
    items.forEach(i => { i.p = null; i.error = null; if (i.rel) i.label = labelFromPath(i.rel); }); applyCSV();
    if (items.length) process(); });
  $("thr").oninput = () => render(false);

  // ------------------------------------------------------------------ rendering
  const pct = x => isFinite(x) ? (x * 100).toFixed(1) + "%" : "–";
  function render(animate) {
    const thr = +$("thr").value; $("thrv").textContent = thr.toFixed(2);
    const ok = items.filter(i => i.p != null), L = ok.filter(i => i.label != null);
    const y = L.map(i => i.label), p = L.map(i => i.p), P = y.filter(v => v === 1).length, N = y.length - P;
    $("out").hidden = false;
    const [posName, negName] = NAMES[mode]; $("lp").textContent = posName; $("ln").textContent = negName;
    $("kN").textContent = ok.length; $("kNs").textContent = `${P} ${posName}, ${N} ${negName}` + (ok.length > L.length ? `, ${ok.length - L.length} unlabelled` : "");
    let tp = 0, fp = 0, tn = 0, fn = 0;
    L.forEach(i => { const hat = i.p >= thr ? 1 : 0; if (hat && i.label) tp++; else if (hat) fp++; else if (i.label) fn++; else tn++; });
    const sen = tp / (tp + fn), spe = tn / (tn + fp), ppv = tp / (tp + fp), npv = tn / (tn + fn);
    const both = P > 0 && N > 0, auc = both ? auroc(y, p) : NaN;
    if (both) { if (!ciCache) ciCache = bootstrapAuc(y, p, 1000);
      $("kAucs").textContent = `95% CI ${f3(ciCache[0])}–${f3(ciCache[1])}` + (P < 10 || N < 10 ? " · small sample" : "");
      if (animate) countUp($("kAuc"), auc); else $("kAuc").textContent = f3(auc); }
    else { $("kAuc").textContent = "–"; $("kAucs").textContent = L.length ? "needs both classes" : "add labels to compute"; }
    $("kSen").textContent = pct(sen); $("kSens").textContent = `${tp} of ${tp + fn} ${posName} found`;
    $("kSpe").textContent = pct(spe); $("kSpes").textContent = `${tn} of ${tn + fp} ${negName} cleared`;
    // confusion matrix
    const tot = Math.max(1, L.length), cell = (v, good, lab) => `<div class="c" style="background:color-mix(in srgb, var(${good ? "--good" : "--risk"}) ${Math.round(8 + 45 * v / tot)}%, var(--surface-2))">${v}<small>${lab}</small></div>`;
    $("cm").innerHTML = `<div></div><div class="h">Predicted ${posName}</div><div class="h">Predicted ${negName}</div>
      <div class="r">True ${posName}</div>${cell(tp, true, "true positive")}${cell(fn, false, "false negative")}
      <div class="r">True ${negName}</div>${cell(fp, false, "false positive")}${cell(tn, true, "true negative")}`;
    $("extra").innerHTML = [["Positive predictive value", pct(ppv)], ["Negative predictive value", pct(npv)], ["Accuracy", pct((tp + tn) / tot)],
      ["Balanced accuracy", pct((sen + spe) / 2)], ["F1 score", isFinite(ppv) && isFinite(sen) && ppv + sen ? f3(2 * ppv * sen / (ppv + sen)) : "–"], ["Prevalence in your set", pct(P / tot)]]
      .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    drawROC(both ? rocCurve(y, p) : [[0, 0], [1, 1]], 1 - spe, sen, animate, auc);
    drawHist(L);
    drawCompare(auc, both, L.length);
    drawTable(ok, thr);
  }

  function drawROC(pts, fx, fy, animate, auc) {
    const svg = $("roc"), X = v => 42 + v * 300, Y = v => 300 - v * 280;
    const path = pts.map(([a, b], i) => `${i ? "L" : "M"}${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join("");
    let g = ""; for (let k = 0; k <= 5; k++) { const v = k / 5;
      g += `<line class="grid" x1="${X(0)}" x2="${X(1)}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${X(0) - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text><text x="${X(v)}" y="318" text-anchor="middle">${v.toFixed(1)}</text>`; }
    svg.innerHTML = `${g}<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="var(--line-strong)" stroke-dasharray="4 4"/>
      <path id="rocp" d="${path}" fill="none" stroke="var(--accent)" stroke-width="2.6" stroke-linejoin="round"/>
      ${isFinite(fx) && isFinite(fy) ? `<circle cx="${X(fx)}" cy="${Y(fy)}" r="6" fill="var(--warm)" stroke="var(--surface)" stroke-width="2"/>` : ""}
      <text x="${X(.98)}" y="${Y(.06)}" text-anchor="end" style="font:600 13px var(--mono);fill:var(--text)">${isFinite(auc) ? "AUROC " + f3(auc) : ""}</text>
      <text x="${X(.5)}" y="330" text-anchor="middle" style="fill:var(--text-3)">1 − specificity</text>
      <text x="12" y="${Y(.5)}" transform="rotate(-90 12 ${Y(.5)})" text-anchor="middle" style="fill:var(--text-3)">sensitivity</text>`;
    const pe = document.getElementById("rocp");
    if (animate && !reducedMotion()) { const len = pe.getTotalLength(); pe.style.strokeDasharray = len; pe.style.strokeDashoffset = len;
      pe.getBoundingClientRect(); pe.style.transition = "stroke-dashoffset 1.4s cubic-bezier(.4,0,.2,1)"; pe.style.strokeDashoffset = 0; }
  }
  function drawHist(L) {
    const svg = $("hist"), B = 10, pos = new Array(B).fill(0), neg = new Array(B).fill(0);
    L.forEach(i => { const b = Math.min(B - 1, Math.floor(i.p * B)); (i.label ? pos : neg)[b]++; });
    const m = Math.max(1, ...pos, ...neg), X = b => 36 + b * 31.5, H = v => v / m * 160;
    let s = ""; for (let b = 0; b < B; b++) {
      s += `<rect x="${X(b) + 2}" y="${190 - H(neg[b])}" width="13" height="${H(neg[b])}" rx="2" fill="var(--good)" opacity=".85"><title>${neg[b]} ${NAMES[mode][1]}</title></rect>`;
      s += `<rect x="${X(b) + 16}" y="${190 - H(pos[b])}" width="13" height="${H(pos[b])}" rx="2" fill="var(--risk)" opacity=".85"><title>${pos[b]} ${NAMES[mode][0]}</title></rect>`;
      s += `<text x="${X(b)}" y="206" text-anchor="middle">${(b / B).toFixed(1)}</text>`; }
    s += `<text x="${X(B)}" y="206" text-anchor="middle">1.0</text><line class="axis" x1="34" x2="352" y1="190" y2="190"/>`;
    const tx = 36 + (+$("thr").value) * 315;
    s += `<line x1="${tx}" x2="${tx}" y1="20" y2="190" stroke="var(--warm)" stroke-width="2" stroke-dasharray="4 3"/><text x="${tx + 4}" y="28" style="fill:var(--warm);font-size:11px">threshold</text>`;
    svg.innerHTML = s;
  }
  function drawCompare(auc, both, n) {
    const el = $("compare");
    let rows;
    if (mode === "derm" && derm) {
      const raw = derm.variants.raw;
      rows = Object.keys(raw.loso).map(k => [derm.sites[k] + " (held out)", raw.loso[k].auroc, "var(--line-strong)"]);
      rows.unshift(["Pooled cross-validation (reference)", raw.grouped.auroc_mean, "var(--ref)"]);
      $("refTag").textContent = "reference: unseen sites 0.64–0.80";
    } else {
      rows = [["PneumoniaMNIST test split (reference)", 0.970, "var(--ref)"]];
      $("refTag").textContent = "reference: 0.970";
    }
    if (both) rows.push(["Your site", auc, "var(--accent)"]);
    el.innerHTML = rows.map(([k, v, c]) => `<div style="display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr) 54px;gap:10px;align-items:center;margin:8px 0;font-size:13.5px">
      <span${k === "Your site" ? ' style="font-weight:700"' : ""}>${k}</span><div class="bar"><i style="width:${Math.max(0, (v - .5) / .5 * 100)}%;background:${c}"></i></div><span class="mono">${f3(v)}</span></div>`).join("") +
      `<p class="faint" style="font-size:12.5px;margin:12px 0 0">Bars start at AUROC 0.5 (chance). ${both ? (n < 30 ? "Your set is small, so its interval is wide; compare the interval, not only the point estimate." : "") : "Add labels to place your site on this chart."}${mode === "derm" ? " The dermoscopy reference sites are from Vienna and Queensland (HAM10000)." : ""}</p>`;
  }
  function drawTable(ok, thr) {
    const [pn, nn] = NAMES[mode];
    const sorted = [...ok].sort((a, b) => b.p - a.p);
    $("tbl").querySelector("tbody").innerHTML = sorted.map(i => { const hat = i.p >= thr ? 1 : 0, wrong = i.label != null && hat !== i.label;
      return `<tr class="${wrong ? "wrong" : ""}"><td>${i.name}</td><td>${i.label == null ? '<span class="faint">none</span>' : i.label ? pn : nn}</td><td class="mono">${i.p.toFixed(4)}</td><td>${hat ? pn : nn}${wrong ? ' <span class="tag risk">mismatch</span>' : ""}</td></tr>`; }).join("");
    $("dl").onclick = () => { const csv = "file,true_label,probability,prediction\n" + sorted.map(i => `${i.name},${i.label ?? ""},${i.p.toFixed(6)},${i.p >= thr ? 1 : 0}`).join("\n");
      const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = `crosssite-validation-${mode}.csv`; a.click(); };
  }
})();
