/* Overview page: five-scene animated story of the validation pipeline, driven by the real results,
   plus KPI count-up and pipeline reveal. Scenes: Acquire, Preprocess, Learn, Validate, Explain.
   Each loop holds out the next site. Pauses when off-screen; static frames under reduced motion. */
"use strict";
(async function () {
  const [R, X, A] = await Promise.all(["derm_results.json", "cxr_results.json", "assets/anim/anim.json"].map(u => fetch(u).then(r => r.json())));
  const raw = R.variants.raw, hr = R.variants.hair_removal_colour_constancy;
  const SITES = [
    { key: "rosendahl", name: "Queensland", short: "Queensland", col: "--s1" }, { key: "vidir_modern", name: "Vienna ViDIR", short: "ViDIR", col: "--s2" },
    { key: "vidir_molemax", name: "Vienna MoleMax", short: "MoleMax", col: "--s3" }, { key: "vienna_dias", name: "Vienna DIAS", short: "DIAS", col: "--s4" }];
  SITES.forEach(s => { const l = raw.loso[s.key]; s.auc = l.auroc; s.ci = l.auroc_ci95; s.seen = raw.grouped.per_site_seen[s.key].auroc; s.n = l.n; s.pos = l.n_pos; });
  const TOTAL = SITES.reduce((a, s) => a + s.n, 0);

  // ---------------- KPIs and pipeline reveal
  const kio = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; kio.disconnect();
    document.querySelectorAll("[data-count]").forEach(el => countUp(el, +el.dataset.count, +el.dataset.digits));
    countUp(document.getElementById("kGrouped"), raw.grouped.auroc_mean);
    countUp(document.getElementById("kLoso"), raw.loso_mean_auroc);
    countUp(document.getElementById("kCxr"), X.variants.raw.auroc);
  }), { threshold: .4 });
  kio.observe(document.querySelector(".kpis"));
  const steps = [...document.querySelectorAll(".pipe-step")];
  const pio = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; pio.disconnect();
    steps.forEach((s, i) => setTimeout(() => s.classList.add("on"), reducedMotion() ? 0 : 250 + i * 320));
  }), { threshold: .35 });
  pio.observe(document.getElementById("pipeline"));
  document.getElementById("legend").innerHTML = SITES.map(s => `<span><i style="background:var(${s.col})"></i>${s.name}</span>`).join("");

  // ---------------- assets
  const loadImg = src => new Promise(res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = src; });
  const imgs = await Promise.all(A.map(async it => ({ ...it,
    raw: await loadImg(`assets/anim/thumb_${it.name}.jpg`), cc: await loadImg(`assets/anim/cc_${it.name}.jpg`),
    heatImg: it.heat ? await loadImg(`assets/anim/heat_${it.name}.png`) : null })));
  const bySite = SITES.map(s => imgs.filter(i => i.site === s.key));
  // per-channel means of each featured image, raw vs colour-corrected (read from the real pixels)
  function channelMeans(im) { const c = document.createElement("canvas"); c.width = c.height = 64; const x = c.getContext("2d");
    x.drawImage(im, 0, 0, 64, 64); const d = x.getImageData(0, 0, 64, 64).data, m = [0, 0, 0];
    for (let i = 0; i < d.length; i += 4) { m[0] += d[i]; m[1] += d[i + 1]; m[2] += d[i + 2]; } return m.map(v => v / (d.length / 4) / 255); }
  bySite.forEach(list => { const f = list[0]; if (f && f.raw && f.cc) { f.mRaw = channelMeans(f.raw); f.mCc = channelMeans(f.cc); } });

  // ---------------- maths helpers
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  const easeOut = t => 1 - Math.pow(1 - t, 3);
  const backOut = t => { const c1 = 1.70158, c3 = c1 + 1; return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); };
  const seg = (t, a, b) => clamp((t - a) / (b - a));
  const lerp = (a, b, t) => a + (b - a) * t;
  function rnd(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  // binormal ROC with the measured AUROC: TPR = Phi(a + Phi^-1(FPR)), a = sqrt(2) * Phi^-1(AUC)
  function erf(x) { const t = 1 / (1 + .3275911 * Math.abs(x)), y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; }
  const Phi = x => .5 * (1 + erf(x / Math.SQRT2));
  function PhiInv(p) { const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239],
    b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572], c = [-.007784894002430293, -.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783], d = [.007784695709041462, .3224671290700398, 2.445134137142996, 3.754408661907416];
    const pl = .02425; let q, r;
    if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    if (p > 1 - pl) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    q = p - .5; r = q * q; return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
  const roc = (auc, f) => f <= 0 ? 0 : f >= 1 ? 1 : Phi(Math.SQRT2 * PhiInv(auc) + PhiInv(f));

  // ---------------- canvas
  const cv = document.getElementById("stage"), ctx = cv.getContext("2d");
  let W = 0, H = 0;
  function size() { const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1); W = r.width; H = r.height;
    cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); }
  size(); addEventListener("resize", size);
  const sceneBox = document.getElementById("sceneBox");
  if (window.ResizeObserver) new ResizeObserver(() => size()).observe(cv.parentElement);
  const C = () => ({ text: cssVar("--text"), t2: cssVar("--text-2"), mute: cssVar("--text-3"), line: cssVar("--line-strong"), surf: cssVar("--surface"),
    surf3: cssVar("--surface-3"), acc: cssVar("--accent"), risk: cssVar("--risk"), good: cssVar("--good"), ref: cssVar("--ref"), sans: cssVar("--sans"), mono: cssVar("--mono") });
  const scol = i => cssVar(SITES[i].col);
  function rr(x, y, w, h, r) { w = Math.max(0, w); h = Math.max(0, h); r = Math.max(0, Math.min(r, w / 2, h / 2)); ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
  function card(im, x, y, s, border, alpha = 1, rot = 0, lw = 2) {
    ctx.save(); ctx.globalAlpha *= alpha; ctx.translate(x + s / 2, y + s / 2); ctx.rotate(rot);
    ctx.shadowColor = "rgba(0,0,0,.18)"; ctx.shadowBlur = 10; ctx.shadowOffsetY = 3;
    rr(-s / 2, -s / 2, s, s, Math.max(4, s * .1)); ctx.fillStyle = cssVar("--surface"); ctx.fill(); ctx.shadowColor = "transparent";
    ctx.save(); rr(-s / 2, -s / 2, s, s, Math.max(4, s * .1)); ctx.clip(); if (im) ctx.drawImage(im, -s / 2, -s / 2, s, s); ctx.restore();
    if (border) { ctx.strokeStyle = border; ctx.lineWidth = lw; rr(-s / 2, -s / 2, s, s, Math.max(4, s * .1)); ctx.stroke(); }
    ctx.restore();
  }
  function label(t, x, y, { size = 12, weight = 500, color, align = "center", font = "sans" } = {}) {
    const c = C(); ctx.fillStyle = color || c.t2; ctx.textAlign = align; ctx.font = `${weight} ${size}px ${font === "mono" ? c.mono : c.sans}`; ctx.fillText(t, x, y); }
  function pill(t, x, y, bg, fg = "#fff") { const c = C(); ctx.font = `600 10px ${c.mono}`; const w = ctx.measureText(t).width + 14; x = clamp(x, 14 + w / 2, W - 14 - w / 2);
    ctx.fillStyle = bg; rr(x - w / 2, y - 9, w, 18, 9); ctx.fill(); ctx.fillStyle = fg; ctx.textAlign = "center"; ctx.fillText(t, x, y + 3.5); }

  // ---------------- layout helpers (content area below the step bar)
  const area = () => { const b = sceneBox.getBoundingClientRect(), c0 = cv.getBoundingClientRect();
    return { x: b.left - c0.left + 4, y: b.top - c0.top + 4, w: b.width - 8, h: b.height - 8 }; };
  const compact = () => area().w < 440;
  function gridPos(si, j) { const a = area(), colW = a.w / 4, s = Math.min(colW * .62, (a.h - 66) / 4.5);
    const top = a.y + Math.max(30, (a.h - (s * 4.36 + 46)) / 2 + 22); return { x: a.x + colW * si + (colW - s) / 2, y: top + j * (s * 1.12), s }; }

  // ---------------- scenes
  const SCENES = [
    { key: "Acquire", dur: 3600, cap: () => `<b>Acquire.</b> ${TOTAL.toLocaleString()} dermoscopy images from four acquisition sites at two institutions (HAM10000). Each image keeps its site label.` },
    { key: "Preprocess", dur: 3800, cap: h => `<b>Preprocess.</b> Shades-of-Gray colour constancy removes the colour cast of each clinic's dermatoscope. Shown on a real ${SITES[h].name} image.` },
    { key: "Learn", dur: 3600, cap: h => `<b>Learn.</b> The model trains on ${(TOTAL - SITES[h].n).toLocaleString()} images from three sites; <b>${SITES[h].name}</b> (${SITES[h].n.toLocaleString()} images) is kept out.` },
    { key: "Validate", dur: 4200, cap: h => `<b>Validate.</b> On the unseen ${SITES[h].name} site the AUROC is <b>${SITES[h].auc.toFixed(3)}</b> (95% CI ${SITES[h].ci[0].toFixed(3)}–${SITES[h].ci[1].toFixed(3)}), against ${SITES[h].seen.toFixed(3)} when the site was seen in training.` },
    { key: "Explain", dur: 4200, cap: h => { const f = bySite[h][0]; return `<b>Explain.</b> Occlusion hides one patch at a time; red areas raised the malignancy probability of this ${f.label.toLowerCase()} (model output ${(f.p * 100).toFixed(1)}%).`; } },
  ];
  const FADE = 450;
  const stepsEl = document.getElementById("sceneSteps"), capEl = document.getElementById("sceneCap");
  stepsEl.innerHTML = SCENES.map((s, i) => `<button data-i="${i}" title="${s.key}">${i + 1} · ${s.key}<i></i></button>`).join("");

  function drawAcquire(t, h) {
    const c = C();
    SITES.forEach((s, si) => { const g0 = gridPos(si, 0), cx = g0.x + g0.s / 2, held = si === h, k = easeOut(seg(t, .05, .35));
      const nm = compact() ? s.short : s.name, fs = compact() ? 10.5 : 11.5;
      ctx.font = `600 ${fs}px ${c.sans}`; const tw = ctx.measureText(nm).width;
      ctx.globalAlpha = k; ctx.fillStyle = scol(si); ctx.beginPath(); ctx.arc(cx - tw / 2 - 3, g0.y - 18, 4, 0, 7); ctx.fill();
      label(nm, cx + 5, g0.y - 14, { size: fs, weight: 600, color: c.text });
      label(compact() ? (s.n * easeOut(seg(t, .15, .8)) / 1000).toFixed(1) + "k" : Math.round(s.n * easeOut(seg(t, .15, .8))).toLocaleString() + " images", cx, g0.y + 3 * g0.s * 1.12 + g0.s + 30, { size: 10.5, font: "mono", color: held && t > .72 ? scol(si) : c.mute });
      ctx.globalAlpha = 1;
      bySite[si].forEach((im, j) => { const g = gridPos(si, j), r = rnd(si * 10 + j)(), d = .08 + (si * 4 + j) * .022, k2 = backOut(seg(t, d, d + .35));
        const fx = lerp(W * (r > .5 ? 1.1 : -.1), g.x, k2), fy = lerp(-60 + r * H, g.y, k2), rot = (1 - k2) * (r - .5) * 1.6;
        card(im.raw, fx, fy, g.s, scol(si), clamp(k2 * 1.5), rot, held && t > .75 ? 2.6 : 1.6); });
      if (held && t > .72) { const k3 = easeOut(seg(t, .72, .9)), last = gridPos(si, 3);
        ctx.globalAlpha = k3; ctx.setLineDash([5, 4]); ctx.strokeStyle = scol(si); ctx.lineWidth = 1.6;
        rr(g0.x - 7, g0.y - 7, g0.s + 14, last.y + last.s - g0.y + 14, 10); ctx.stroke(); ctx.setLineDash([]);
        pill("UNSEEN", cx, last.y + last.s + 7, scol(si)); ctx.globalAlpha = 1; }
    });
  }

  function drawPreprocess(t, h) {
    const c = C(), a = area(), f = bySite[h][0], g = gridPos(h, 0), big = Math.min(a.h * .72, a.w * .48);
    const tx = a.x + a.w * .06, ty = a.y + (a.h - big) / 2 + 6, k = ease(seg(t, 0, .22));
    const x = lerp(g.x, tx, k), y = lerp(g.y, ty, k), s = lerp(g.s, big, k);
    card(f.raw, x, y, s, scol(h), 1, 0, 2.2);
    const sweep = ease(seg(t, .28, .78));
    if (sweep > 0 && f.cc) { ctx.save(); rr(x, y, s, s, s * .1); ctx.clip(); ctx.beginPath(); ctx.rect(x, y, s * sweep, s); ctx.clip(); ctx.drawImage(f.cc, x, y, s, s); ctx.restore();
      const lx = x + s * sweep; const grd = ctx.createLinearGradient(lx - 18, 0, lx + 2, 0); grd.addColorStop(0, "rgba(255,255,255,0)"); grd.addColorStop(1, "rgba(255,255,255,.75)");
      if (sweep < 1) { ctx.fillStyle = grd; ctx.fillRect(lx - 18, y, 20, s); ctx.fillStyle = c.acc; ctx.fillRect(lx - 1.5, y - 6, 3, s + 12); } }
    if (k > .6) { label("raw", x + s * .2, y + s + 18, { size: 11, font: "mono", color: c.mute }); label("colour-corrected", x + s * .72, y + s + 18, { size: 11, font: "mono", color: sweep > .5 ? c.acc : c.mute }); }
    // channel means: raw vs corrected, from the real pixels
    if (f.mRaw) { const px = a.x + a.w * .62, pw = a.w * .33, py = ty + big * .22, bh = 16, k2 = ease(seg(t, .3, .85));
      ctx.globalAlpha = easeOut(seg(t, .12, .3));
      label("Mean channel intensity", px, py - 14, { size: 11.5, weight: 600, color: c.text, align: "left" });
      ["R", "G", "B"].forEach((ch, i) => { const v = lerp(f.mRaw[i], f.mCc[i], k2), yy = py + i * (bh + 14);
        ctx.fillStyle = c.surf3; rr(px + 16, yy, pw - 16, bh, 5); ctx.fill();
        ctx.fillStyle = ["#e5484d", "#30a46c", "#3e63dd"][i]; rr(px + 16, yy, (pw - 16) * v, bh, 5); ctx.fill();
        label(ch, px + 4, yy + 12, { size: 11, weight: 600, font: "mono", color: c.t2 }); label(v.toFixed(2), px + pw + 2, yy + 12, { size: 10.5, font: "mono", color: c.mute, align: "right" }); });
      const spread = m => Math.max(...m) - Math.min(...m);
      label(`channel spread ${spread(f.mRaw).toFixed(2)} → ${lerp(spread(f.mRaw), spread(f.mCc), k2).toFixed(2)}`, px, py + 3 * (bh + 14) + 8, { size: 11, font: "mono", color: c.acc, align: "left" });
      label("Shades-of-Gray, p = 6", px, py + 3 * (bh + 14) + 26, { size: 11, color: c.mute, align: "left" });
      ctx.globalAlpha = 1; }
  }

  // network geometry shared by Learn and Validate
  function net() { const a = area(), L = [5, 7, 7, 5, 1], xs = L.map((_, i) => a.x + a.w * (.3 + i * .14)), nodes = [];
    L.forEach((n, i) => { for (let k = 0; k < n; k++) nodes.push({ l: i, x: xs[i], y: a.y + a.h * .48 + (k - (n - 1) / 2) * Math.min(26, a.h / 9) }); });
    return { L, xs, nodes, a }; }
  function drawNet(t, active, pulses, colFn) {
    const c = C(), N = net(), byL = l => N.nodes.filter(n => n.l === l);
    ctx.lineWidth = 1; ctx.strokeStyle = c.line;
    for (let l = 0; l < N.L.length - 1; l++) byL(l).forEach(p => byL(l + 1).forEach(q => { ctx.globalAlpha = .18 + .22 * active; ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke(); }));
    ctx.globalAlpha = 1;
    pulses.forEach(p => { const A0 = byL(p.l)[p.a % byL(p.l).length], B0 = byL(p.l + 1)[p.b % byL(p.l + 1).length], u = p.u;
      if (!A0 || !B0 || u < 0 || u > 1) return; ctx.fillStyle = colFn(p); ctx.globalAlpha = Math.sin(u * Math.PI);
      ctx.beginPath(); ctx.arc(lerp(A0.x, B0.x, u), lerp(A0.y, B0.y, u), 2.6, 0, 7); ctx.fill(); });
    ctx.globalAlpha = 1;
    N.nodes.forEach(n => { const glow = .5 + .5 * Math.sin(t * 9 + n.y * .1 + n.l); ctx.fillStyle = c.surf; ctx.strokeStyle = n.l === 4 ? c.acc : c.line; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(n.x, n.y, n.l === 4 ? 9 : 6, 0, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = c.acc; ctx.globalAlpha = active * (.25 + .55 * glow); ctx.beginPath(); ctx.arc(n.x, n.y, n.l === 4 ? 6 : 3.5, 0, 7); ctx.fill(); ctx.globalAlpha = 1; });
    const lab = ["features", "", "576-d", "", "p(malignant)"];
    lab.forEach((s, i) => s && label(s, N.xs[i], N.a.y + N.a.h * .48 + Math.min(26, N.a.h / 9) * 4.2, { size: 10, font: "mono", color: c.mute }));
    return N;
  }
  function pulsesFor(t, n, seed, sites) { const r = rnd(seed), out = [];
    for (let i = 0; i < n; i++) { const start = r() * .9, l = Math.floor(r() * 4), si = sites[Math.floor(r() * sites.length)];
      out.push({ l, a: Math.floor(r() * 7), b: Math.floor(r() * 7), si, u: ((t * 2.2 - start) % 1 + 1) % 1 }); } return out; }

  function drawLearn(t, h) {
    const c = C(), a = area(), train = [0, 1, 2, 3].filter(i => i !== h);
    const N = drawNet(t, easeOut(seg(t, .1, .4)), pulsesFor(t, 46, 7 + h, train), p => scol(p.si));
    // stream of training-site cards into the input layer
    const s = Math.min(a.w * .09, 40);
    for (let k = 0; k < 9; k++) { const si = train[k % 3], im = bySite[si][(k >> 1) % 4], u = ((t * 1.6 + k / 9) % 1);
      const x = lerp(a.x + 6, N.xs[0] - s - 10, easeOut(u)), y = a.y + a.h * .48 - s / 2 + Math.sin(k * 1.7) * a.h * .22 * (1 - u);
      card(im.raw, x, y, s * (1 - .25 * u), scol(si), Math.sin(u * Math.PI)); }
    // held-out site parked and greyed
    const hs = Math.min(a.w * .1, 44), hx = a.x + 8, hy = a.y + a.h - hs - 8;
    ctx.globalAlpha = .55; bySite[h].slice(0, 3).forEach((im, j) => card(im.raw, hx + j * (hs * .45), hy, hs, scol(h), 1, (j - 1) * .12)); ctx.globalAlpha = 1;
    pill(compact() ? "HELD OUT" : `HELD OUT · ${SITES[h].name.toUpperCase()}`, hx + hs * 1.3, hy - 12, scol(h));
    label(`${(TOTAL - SITES[h].n).toLocaleString()} training images · 3 sites`, a.x + a.w - 4, a.y + 14, { size: 11, font: "mono", color: c.mute, align: "right" });
  }

  // model emblem: rotating orbit with the training sites, gradient hexagon, white network glyph with pulsing signals
  function drawEmblem(x, y, r, t, sites) {
    const c = C(), R = r * 1.45, rot = t * 1.6;
    // soft halo
    const halo = ctx.createRadialGradient(x, y, r * .6, x, y, R * 1.25); halo.addColorStop(0, cssVar("--accent-soft")); halo.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(x, y, R * 1.25, 0, 7); ctx.fill();
    // orbit ring + training-site satellites
    ctx.save(); ctx.translate(x, y); ctx.rotate(rot * .35); ctx.setLineDash([2, 5]); ctx.strokeStyle = c.acc; ctx.globalAlpha = .55; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(0, 0, R, 0, 7); ctx.stroke(); ctx.restore(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    sites.forEach((si, i) => { const ang = rot + i * Math.PI * 2 / sites.length, sx = x + Math.cos(ang) * R, sy = y + Math.sin(ang) * R;
      ctx.fillStyle = c.surf; ctx.beginPath(); ctx.arc(sx, sy, 5.2, 0, 7); ctx.fill(); ctx.fillStyle = scol(si); ctx.beginPath(); ctx.arc(sx, sy, 3.6, 0, 7); ctx.fill(); });
    // rounded hexagon with gradient
    const hex = () => { ctx.beginPath(); for (let i = 0; i < 6; i++) { const a0 = Math.PI / 6 + i * Math.PI / 3, a1 = a0 + Math.PI / 3;
        const p0 = [x + Math.cos(a0) * r, y + Math.sin(a0) * r], p1 = [x + Math.cos(a1) * r, y + Math.sin(a1) * r];
        const m = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2]; if (i === 0) ctx.moveTo(m[0], m[1]); ctx.arcTo(p1[0], p1[1], x + Math.cos(a1 + Math.PI / 3) * r, y + Math.sin(a1 + Math.PI / 3) * r, r * .22); }
      ctx.closePath(); };
    ctx.save(); ctx.shadowColor = "rgba(11,143,128,.35)"; ctx.shadowBlur = 16; ctx.shadowOffsetY = 4;
    const g = ctx.createLinearGradient(x - r, y - r, x + r, y + r); g.addColorStop(0, c.acc); g.addColorStop(1, c.ref);
    hex(); ctx.fillStyle = g; ctx.fill(); ctx.restore();
    // glossy top highlight
    ctx.save(); hex(); ctx.clip(); const gl = ctx.createLinearGradient(0, y - r, 0, y); gl.addColorStop(0, "rgba(255,255,255,.28)"); gl.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = gl; ctx.fillRect(x - r, y - r, r * 2, r); ctx.restore();
    // network glyph
    const L0 = [-.34, 0, .34].map(d => [x - r * .48, y + d * r]), L1 = [-.2, .2].map(d => [x, y + d * r]), L2 = [[x + r * .48, y]];
    const edges = []; L0.forEach(p => L1.forEach(q => edges.push([p, q]))); L1.forEach(p => L2.forEach(q => edges.push([p, q])));
    const act = Math.floor((t * 8) % edges.length);
    edges.forEach(([p, q], i) => { ctx.strokeStyle = "#fff"; ctx.globalAlpha = i === act || i === (act + 3) % edges.length ? .95 : .4; ctx.lineWidth = i === act ? 1.8 : 1.1;
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); });
    ctx.globalAlpha = 1;
    [...L0, ...L1, ...L2].forEach(([px, py], i) => { const big = i === 5; ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(px, py, big ? r * .11 : r * .085, 0, 7); ctx.fill(); });
  }

  function drawValidate(t, h) {
    const c = C(), a = area(), S = SITES[h], sc = scol(h), cmp = compact();
    // ---- results card on the right
    const cw = cmp ? a.w * .6 : a.w * .58, cx0 = a.x + a.w - cw;
    const chH = Math.min(a.h - 20, cw * 1.12 + 40), cy0 = a.y + (a.h - chH) / 2;
    // ---- left: unseen images fly into the trained model, scores stream to the card
    const L = cx0 - a.x, my = cy0 + chH / 2, mr = Math.max(16, Math.min(L * .17, a.h * .095, 40)), mx = a.x + L * .62, s = Math.min(L * .2, 30);
    const train = [0, 1, 2, 3].filter(i => i !== h);
    label(cmp ? S.short : `unseen · ${S.name}`, mx - L * .14, a.y + 16, { size: cmp ? 10 : 11, weight: 600, color: sc });
    label(`${S.n.toLocaleString()} images`, mx - L * .14, a.y + 31, { size: cmp ? 9 : 10, font: "mono", color: c.mute });
    // three straight lanes converging on the emblem's left edge
    const lanes = [-1, 0, 1].map(k => my + k * Math.min(a.h * .2, mr * 2.6));
    ctx.strokeStyle = sc; ctx.globalAlpha = .18; ctx.lineWidth = 1.2; ctx.setLineDash([3, 5]);
    lanes.forEach(ly => { ctx.beginPath(); ctx.moveTo(a.x + 2, ly); ctx.quadraticCurveTo(mx - mr * 2.2, ly, mx - mr * 1.05, my); ctx.stroke(); });
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    for (let k = 0; k < 6; k++) { const im = bySite[h][k % 4], u = ((t * 1.3 + k / 6) % 1), e = ease(u), ly = lanes[k % 3];
      const px = (1 - e) * (1 - e) * (a.x + 2) + 2 * (1 - e) * e * (mx - mr * 2.2) + e * e * (mx - mr * 1.05);
      const py = (1 - e) * (1 - e) * ly + 2 * (1 - e) * e * ly + e * e * my, sz = s * (1 - .55 * e);
      card(im.raw, px - sz / 2, py - sz / 2, sz, sc, Math.min(1, Math.sin(u * Math.PI) * 1.6)); }
    // straight score rail from the emblem to the results card
    const rx0 = mx + mr * 1.1, rx1 = cx0 - 6;
    ctx.strokeStyle = c.line; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(rx0, my); ctx.lineTo(rx1, my); ctx.stroke();
    for (let k = 0; k < 6; k++) { const u = ((t * 1.1 + k / 6) % 1); ctx.fillStyle = k % 2 ? sc : c.acc; ctx.globalAlpha = Math.sin(u * Math.PI);
      ctx.beginPath(); ctx.arc(lerp(rx0, rx1, u), my, 3, 0, 7); ctx.fill(); }
    ctx.globalAlpha = 1;
    ctx.fillStyle = c.line; ctx.beginPath(); ctx.moveTo(rx1 + 1, my); ctx.lineTo(rx1 - 6, my - 4); ctx.lineTo(rx1 - 6, my + 4); ctx.closePath(); ctx.fill();
    drawEmblem(mx, my, mr, t, train);
    label("Model", mx, my + mr * 1.55 + 14, { size: cmp ? 10.5 : 12, weight: 700, color: c.text });
    label("trained on 3 sites", mx, my + mr * 1.55 + 28, { size: cmp ? 9 : 10, font: "mono", color: c.mute });

    // ---- card body
    ctx.save(); ctx.shadowColor = "rgba(16,24,40,.14)"; ctx.shadowBlur = 24; ctx.shadowOffsetY = 8;
    ctx.fillStyle = c.surf; rr(cx0, cy0, cw, chH, 16); ctx.fill(); ctx.restore();
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; rr(cx0, cy0, cw, chH, 16); ctx.stroke();
    const pad = cmp ? 12 : 16, ix = cx0 + pad, iw = cw - pad * 2;
    // header
    ctx.fillStyle = sc; ctx.beginPath(); ctx.arc(ix + 5, cy0 + pad + 7, 5, 0, 7); ctx.fill();
    const pt = `HELD OUT · ${S.short.toUpperCase()}`; ctx.font = `600 10px ${c.mono}`; const pw2 = ctx.measureText(pt).width + 14;
    ctx.font = `600 12px ${c.sans}`; const longH = ix + 16 + ctx.measureText("Leave-one-site-out test").width + 10 < cx0 + cw - pad - pw2;
    label(!cmp && longH ? "Leave-one-site-out test" : "Unseen-site test", ix + 16, cy0 + pad + 11, { size: cmp ? 10.5 : 12, weight: 600, color: c.text, align: "left" });
    if (!cmp) pill(pt, cx0 + cw - pad - pw2 / 2, cy0 + pad + 7, sc);
    // ROC chart (square)
    const side = Math.min(iw - 22, chH - (cmp ? 118 : 132)), gx = ix + 22 + (iw - 22 - side) / 2, gy = cy0 + pad + 28, X = f => gx + f * side, Y = v => gy + side - v * side;
    ctx.strokeStyle = cssVar("--grid"); ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) { const v = k / 4; ctx.beginPath(); ctx.moveTo(X(0), Y(v)); ctx.lineTo(X(1), Y(v)); ctx.stroke(); ctx.beginPath(); ctx.moveTo(X(v), Y(0)); ctx.lineTo(X(v), Y(1)); ctx.stroke(); }
    ctx.strokeStyle = c.line; ctx.lineWidth = 1.2; rr(X(0), Y(1), side, side, 4); ctx.stroke();
    ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1), Y(1)); ctx.stroke(); ctx.setLineDash([]);
    label("1 − specificity", X(.5), Y(0) + 14, { size: 9.5, color: c.mute });
    ctx.save(); ctx.translate(gx - 10, Y(.5)); ctx.rotate(-Math.PI / 2); label("sensitivity", 0, 0, { size: 9.5, color: c.mute }); ctx.restore();
    const kSeen = ease(seg(t, .08, .42)), kUn = ease(seg(t, .3, .78)), N = 64;
    const path = (auc, k) => { ctx.beginPath(); for (let i = 0; i <= N * k; i++) { const f = i / N, xx = X(f), yy = Y(roc(auc, f)); i ? ctx.lineTo(xx, yy) : ctx.moveTo(xx, yy); } };
    // seen curve: thin dashed grey
    ctx.setLineDash([5, 4]); ctx.strokeStyle = c.mute; ctx.lineWidth = 1.6; path(S.seen, kSeen); ctx.stroke(); ctx.setLineDash([]);
    // unseen curve: gradient area + gradient stroke + glowing head
    if (kUn > 0) {
      const ag = ctx.createLinearGradient(0, Y(1), 0, Y(0)); ag.addColorStop(0, sc); ag.addColorStop(1, "rgba(255,255,255,0)");
      ctx.save(); ctx.globalAlpha = .22; path(S.auc, kUn); ctx.lineTo(X(kUn), Y(0)); ctx.lineTo(X(0), Y(0)); ctx.closePath(); ctx.fillStyle = ag; ctx.fill(); ctx.restore();
      const sg = ctx.createLinearGradient(X(0), 0, X(1), 0); sg.addColorStop(0, sc); sg.addColorStop(1, c.acc);
      ctx.strokeStyle = sg; ctx.lineWidth = 3; ctx.lineCap = "round"; path(S.auc, kUn); ctx.stroke(); ctx.lineCap = "butt";
      const hf = t < .78 ? kUn : (t * 1.4) % 1, hx = X(hf), hy = Y(roc(S.auc, hf));
      const glow = ctx.createRadialGradient(hx, hy, 0, hx, hy, 14); glow.addColorStop(0, sc); glow.addColorStop(1, "rgba(0,0,0,0)");
      ctx.globalAlpha = .55; ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(hx, hy, 14, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
      ctx.fillStyle = c.surf; ctx.strokeStyle = sc; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(hx, hy, 4.5, 0, 7); ctx.fill(); ctx.stroke();
    }
    // AUC chip inside the chart
    const val = S.auc * easeOut(seg(t, .4, .85));
    if (t > .38) { ctx.globalAlpha = easeOut(seg(t, .38, .5)); const chip = `AUC ${val.toFixed(3)}`; ctx.font = `600 ${cmp ? 11 : 12.5}px ${c.mono}`;
      const w = ctx.measureText(chip).width + 16; ctx.fillStyle = sc; rr(X(1) - w - 6, Y(0) - 30, w, 22, 11); ctx.fill();
      label(chip, X(1) - w / 2 - 6, Y(0) - 15, { size: cmp ? 11 : 12.5, weight: 600, font: "mono", color: "#fff" }); ctx.globalAlpha = 1; }
    // meters: seen vs unseen on a 0.5-1.0 scale
    const my0 = Y(0) + (cmp ? 26 : 30), bw = iw - (cmp ? 76 : 92), bx = ix + (cmp ? 52 : 62), bh = cmp ? 8 : 9, kb = easeOut(seg(t, .45, .9));
    [["seen", S.seen, c.mute], ["unseen", S.auc, sc]].forEach(([lab, v, col], i) => { const yy = my0 + i * (cmp ? 18 : 21);
      label(lab, ix, yy + bh - 1, { size: cmp ? 9.5 : 10.5, color: c.t2, align: "left" });
      ctx.fillStyle = c.surf3; rr(bx, yy, bw, bh, bh / 2); ctx.fill();
      ctx.fillStyle = col; rr(bx, yy, bw * clamp((v - .5) / .5) * kb, bh, bh / 2); ctx.fill();
      label((v * kb + (1 - kb) * .5).toFixed(3), ix + iw, yy + bh - 1, { size: cmp ? 9.5 : 10.5, weight: 600, font: "mono", color: c.text, align: "right" }); });
    const drop = S.seen - S.auc, kd = easeOut(seg(t, .78, .95));
    if (kd > 0 && Math.abs(drop) > .005) { ctx.globalAlpha = kd; const tx = `${drop > 0 ? "▼" : "▲"} ${Math.abs(drop).toFixed(3)} at a new site`;
      ctx.font = `600 ${cmp ? 10 : 11}px ${c.mono}`; const w = ctx.measureText(tx).width + 16, by = my0 + (cmp ? 40 : 46);
      ctx.fillStyle = drop > .02 ? cssVar("--risk-soft") : cssVar("--accent-soft"); rr(ix + iw / 2 - w / 2, by - 11, w, 20, 10); ctx.fill();
      label(tx, ix + iw / 2, by + 3, { size: cmp ? 10 : 11, weight: 600, font: "mono", color: drop > .02 ? c.risk : c.good }); ctx.globalAlpha = 1; }
  }

  function drawExplain(t, h) {
    const c = C(), a = area(), f = bySite[h][0], big = Math.min(a.h * .74, a.w * .5), x = a.x + a.w * .05, y = a.y + (a.h - big) / 2 + 4;
    card(f.cc, x, y, big, scol(h), 1, 0, 2.2);
    // raster sweep of the occluding patch, heat revealed behind it
    const cells = 12, sweep = seg(t, .08, .72), done = Math.floor(sweep * cells * cells), cs = big / cells;
    if (f.heatImg) { ctx.save(); rr(x, y, big, big, big * .1); ctx.clip(); ctx.beginPath();
      for (let i = 0; i < done; i++) { const cx = i % cells, cy = Math.floor(i / cells); ctx.rect(x + cx * cs - 1, y + cy * cs - 1, cs + 2, cs + 2); }
      if (t > .72) { ctx.rect(x, y, big, big); } ctx.clip(); ctx.globalAlpha = .9; ctx.drawImage(f.heatImg, x, y, big, big); ctx.restore(); ctx.globalAlpha = 1; }
    if (sweep > 0 && sweep < 1) { const i = done, cx = i % cells, cy = Math.floor(i / cells), p = cs * 2.6;
      ctx.save(); rr(x, y, big, big, big * .1); ctx.clip();
      ctx.fillStyle = c.surf3; ctx.globalAlpha = .92; rr(x + cx * cs - p / 2 + cs / 2, y + cy * cs - p / 2 + cs / 2, p, p, 4); ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = c.acc; ctx.lineWidth = 2; ctx.stroke(); ctx.restore(); }
    label(t < .72 ? `occluding patch ${Math.min(done + 1, cells * cells)} / ${cells * cells}` : "explanation map", x + big / 2, y + big + 18, { size: 11, font: "mono", color: c.mute });
    // gauge
    const gx = a.x + a.w * .78, gy = a.y + a.h * .48, r = Math.min(a.w * .15, a.h * .26), a0 = Math.PI * .8, a1 = Math.PI * 2.2, v = f.p * easeOut(seg(t, .2, .8));
    ctx.lineCap = "round"; ctx.lineWidth = 12; ctx.strokeStyle = c.line; ctx.globalAlpha = .55; ctx.beginPath(); ctx.arc(gx, gy, r, a0, a1); ctx.stroke();
    ctx.globalAlpha = 1; if (v > .004) { ctx.strokeStyle = f.p >= .5 ? c.risk : c.good; ctx.beginPath(); ctx.arc(gx, gy, r, a0, a0 + (a1 - a0) * v); ctx.stroke(); }
    const ta = a0 + (a1 - a0) * .5; ctx.lineCap = "butt"; ctx.lineWidth = 2; ctx.strokeStyle = c.mute;
    ctx.beginPath(); ctx.moveTo(gx + Math.cos(ta) * (r - 11), gy + Math.sin(ta) * (r - 11)); ctx.lineTo(gx + Math.cos(ta) * (r + 11), gy + Math.sin(ta) * (r + 11)); ctx.stroke();
    label((v * 100).toFixed(1) + "%", gx, gy + 8, { size: 22, weight: 600, font: "mono", color: c.text });
    label("p(malignant)", gx, gy + 26, { size: 10.5, color: c.mute });
    label(`${f.label} · ${SITES[h].name}`, gx, gy + r + 26, { size: 11, weight: 600, color: c.t2 });
    if (t > .75) { ctx.globalAlpha = easeOut(seg(t, .75, .9)); const ly = gy + r + 46;
      ctx.fillStyle = "#e63946"; rr(gx - 70, ly - 8, 10, 10, 2); ctx.fill(); label("raises", gx - 40, ly + 1, { size: 10.5, color: c.mute });
      ctx.fillStyle = "#2563eb"; rr(gx + 6, ly - 8, 10, 10, 2); ctx.fill(); label("lowers", gx + 37, ly + 1, { size: 10.5, color: c.mute }); ctx.globalAlpha = 1; }
  }
  const DRAW = [drawAcquire, drawPreprocess, drawLearn, drawValidate, drawExplain];

  // ---------------- timeline
  const cycleDur = SCENES.reduce((s, x) => s + x.dur, 0);
  const SPEED = 0.75; // 25% slower than real time
  let clock = 0, last = performance.now(), running = true, visible = true, jumpTo = null, lastScene = -1, lastHeld = -1;
  function locate(ms) { const cyc = Math.floor(ms / cycleDur), held = cyc % 4; let rem = ms - cyc * cycleDur;
    for (let i = 0; i < SCENES.length; i++) { if (rem < SCENES[i].dur) return { held, i, t: rem / SCENES[i].dur, rem }; rem -= SCENES[i].dur; }
    return { held, i: SCENES.length - 1, t: 1, rem: 0 }; }
  function sceneStart(cyc, i) { return cyc * cycleDur + SCENES.slice(0, i).reduce((s, x) => s + x.dur, 0); }
  stepsEl.querySelectorAll("button").forEach(b => b.onclick = () => { const L = locate(clock); clock = sceneStart(Math.floor(clock / cycleDur), +b.dataset.i) + 1; if (reducedMotion()) render(); });

  // full-screen ambient layer: dot grid, soft site-coloured data streams flowing into the scene area
  const STREAMS = Array.from({ length: 14 }, (_, i) => { const r = rnd(900 + i); return { si: i % 4, y0: r(), bend: r() * 2 - 1, sp: .05 + r() * .06, off: r() }; });
  function ambient(ts) {
    const a = area(), cx = a.x + a.w / 2, cy = a.y + a.h / 2, narrow = W < 960;
    ctx.fillStyle = cssVar("--grid");
    for (let gx = 12; gx < W; gx += 26) for (let gy = 12; gy < H; gy += 26) ctx.fillRect(gx, gy, 1.5, 1.5);
    STREAMS.forEach((s0, i) => {
      const sx = narrow ? s0.y0 * W : -20, sy = narrow ? -20 : s0.y0 * H, ex = cx + (i % 5 - 2) * a.w * .08, ey = cy + (i % 3 - 1) * a.h * .1;
      const qx = narrow ? sx + s0.bend * 80 : (sx + ex) / 2, qy = narrow ? (sy + ey) / 2 : sy + s0.bend * 120;
      ctx.strokeStyle = scol(s0.si); ctx.globalAlpha = .07; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.quadraticCurveTo(qx, qy, ex, ey); ctx.stroke();
      for (let k = 0; k < 3; k++) { const u = ((ts * s0.sp + s0.off + k / 3) % 1), pt = bez({ x: sx, y: sy }, { x: qx, y: qy }, { x: ex, y: ey }, u);
        const inBox = pt.x > a.x && pt.x < a.x + a.w && pt.y > a.y && pt.y < a.y + a.h; if (inBox) continue;
        const behindCopy = !narrow && pt.x < a.x - 24; ctx.globalAlpha = (behindCopy ? .14 : .35) * Math.sin(u * Math.PI); ctx.fillStyle = scol(s0.si); rr(pt.x - 3, pt.y - 3, 6, 6, 1.6); ctx.fill(); }
    });
    ctx.globalAlpha = 1;
  }
  const bez = (A0, Q, B0, t) => ({ x: (1 - t) * (1 - t) * A0.x + 2 * (1 - t) * t * Q.x + t * t * B0.x, y: (1 - t) * (1 - t) * A0.y + 2 * (1 - t) * t * Q.y + t * t * B0.y });
  function render() {
    const L = locate(clock), c = C();
    ctx.clearRect(0, 0, W, H);
    // faint dot grid background
    ambient(clock / 1000);
    if (area().w < 120 || area().h < 120) return;
    const intoScene = L.t * SCENES[L.i].dur;
    if (intoScene < FADE && clock > FADE) {
      const prevI = (L.i + SCENES.length - 1) % SCENES.length, prevHeld = L.i === 0 ? (L.held + 3) % 4 : L.held, k = intoScene / FADE;
      ctx.globalAlpha = 1 - k; DRAW[prevI](1, prevHeld); ctx.globalAlpha = k; DRAW[L.i](L.t, L.held); ctx.globalAlpha = 1;
    } else DRAW[L.i](reducedMotion() ? 1 : L.t, L.held);
    // step bar state
    if (L.i !== lastScene || L.held !== lastHeld) { lastScene = L.i; lastHeld = L.held;
      stepsEl.querySelectorAll("button").forEach((b, i) => { b.classList.toggle("on", i === L.i); b.classList.toggle("done", i < L.i); b.querySelector("i").style.width = i < L.i ? "100%" : "0"; });
      capEl.style.opacity = 0; setTimeout(() => { capEl.innerHTML = SCENES[L.i].cap(L.held); capEl.style.opacity = 1; }, 180); }
    stepsEl.querySelectorAll("button")[L.i].querySelector("i").style.width = (L.t * 100) + "%";
  }
  function loop(now) {
    const dt = clamp(now - last, 0, 64); last = now;
    if (running && visible) { clock += dt * SPEED; render(); }
    requestAnimationFrame(loop);
  }
  new IntersectionObserver(es => { visible = es[0].isIntersecting; last = performance.now(); }, { threshold: .05 }).observe(cv);
  document.addEventListener("visibilitychange", () => { running = !document.hidden; last = performance.now(); });
  addEventListener("themechange", render);
  if (reducedMotion()) {   // static frames, advance every 7 s
    render(); setInterval(() => { const L = locate(clock); clock = L.i === SCENES.length - 1 ? sceneStart(Math.floor(clock / cycleDur) + 1, 0) + 1 : sceneStart(Math.floor(clock / cycleDur), L.i + 1) + 1; render(); }, 7000);
  } else requestAnimationFrame(loop);
})();
