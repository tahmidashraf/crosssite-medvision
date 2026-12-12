/* Overview page: data-driven leave-one-site-out animation, KPI count-up, pipeline reveal. */
"use strict";
(async function () {
  const R = await fetch("derm_results.json").then(r => r.json());
  const X = await fetch("cxr_results.json").then(r => r.json());
  const raw = R.variants.raw;
  const SITES = [
    { key: "rosendahl", name: "Queensland", col: "--s1" }, { key: "vidir_modern", name: "Vienna · ViDIR", col: "--s2" },
    { key: "vidir_molemax", name: "Vienna · MoleMax", col: "--s3" }, { key: "vienna_dias", name: "Vienna · DIAS", col: "--s4" }];
  SITES.forEach(s => { s.auc = raw.loso[s.key].auroc; s.seen = raw.grouped.per_site_seen[s.key].auroc; s.n = raw.loso[s.key].n; });

  // ---------------- KPIs
  const kio = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; kio.disconnect();
    document.querySelectorAll("[data-count]").forEach(el => countUp(el, +el.dataset.count, +el.dataset.digits));
    countUp(document.getElementById("kGrouped"), raw.grouped.auroc_mean);
    countUp(document.getElementById("kLoso"), raw.loso_mean_auroc);
    countUp(document.getElementById("kCxr"), X.variants.raw.auroc);
  }), { threshold: .4 });
  kio.observe(document.querySelector(".kpis"));

  // ---------------- pipeline reveal
  const steps = [...document.querySelectorAll(".pipe-step")];
  const pio = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; pio.disconnect();
    document.getElementById("pipeFill").style.width = "100%";
    steps.forEach((s, i) => setTimeout(() => s.classList.add("on"), reducedMotion() ? 0 : 250 + i * 320));
  }), { threshold: .35 });
  pio.observe(document.getElementById("pipeline"));

  // ---------------- legend
  document.getElementById("legend").innerHTML = SITES.map(s => `<span><i style="background:var(${s.col})"></i>${s.name}</span>`).join("");

  // ---------------- animation
  const cv = document.getElementById("stage"), ctx = cv.getContext("2d");
  let W = 0, H = 0, dpr = 1;
  function size() { const r = cv.getBoundingClientRect(); dpr = window.devicePixelRatio || 1; W = r.width; H = r.height;
    cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); }
  size(); addEventListener("resize", size);

  const P = () => ({
    site: i => ({ x: W * .14, y: H * (.19 + i * .165) }),
    model: { x: W * .56, y: H * .4 }, out: { x: W * .88, y: H * .4 }, evalN: { x: W * .74, y: H * .74 },
  });
  const bez = (a, c, b, t) => ({ x: (1 - t) * (1 - t) * a.x + 2 * (1 - t) * t * c.x + t * t * b.x, y: (1 - t) * (1 - t) * a.y + 2 * (1 - t) * t * c.y + t * t * b.y });
  let held = 0, heldSince = performance.now(), particles = [], lastSpawn = 0, evalShown = 0;
  const CYCLE = 4600;
  const capR = document.getElementById("capR");
  function setCaption() { const s = SITES[held]; capR.textContent = `held out: ${s.name}`; }
  setCaption();

  function roundRect(x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }

  function frame(t) {
    const p = P(), text = cssVar("--text"), mute = cssVar("--text-3"), line = cssVar("--line-strong"), acc = cssVar("--accent"), risk = cssVar("--risk"), surf = cssVar("--surface");
    if (t - heldSince > CYCLE) { held = (held + 1) % 4; heldSince = t; evalShown = 0; setCaption(); }
    const phase = (t - heldSince) / CYCLE;
    ctx.clearRect(0, 0, W, H);

    // links
    ctx.lineWidth = 1.4;
    SITES.forEach((s, i) => { const a = p.site(i), isHeld = i === held;
      ctx.setLineDash(isHeld ? [5, 5] : []); ctx.strokeStyle = isHeld ? cssVar(s.col) : line; ctx.globalAlpha = isHeld ? .9 : .55;
      ctx.beginPath(); ctx.moveTo(a.x, a.y);
      if (isHeld) ctx.quadraticCurveTo(W * .45, H * .86, p.evalN.x, p.evalN.y); else ctx.quadraticCurveTo(W * .36, a.y, p.model.x, p.model.y);
      ctx.stroke(); });
    ctx.setLineDash([]); ctx.globalAlpha = .55; ctx.strokeStyle = line;
    ctx.beginPath(); ctx.moveTo(p.model.x, p.model.y); ctx.lineTo(p.out.x, p.out.y); ctx.stroke();
    ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(p.model.x, p.model.y); ctx.quadraticCurveTo(p.model.x + 30, H * .66, p.evalN.x, p.evalN.y); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;

    // spawn particles
    if (t - lastSpawn > 110 && !reducedMotion()) { lastSpawn = t; const i = Math.floor(Math.random() * 4);
      particles.push({ i, t: 0, sp: .0045 + Math.random() * .003, held: i === held }); }
    particles = particles.filter(q => q.t < 1);
    particles.forEach(q => { q.t += q.sp; const a = p.site(q.i);
      const pt = q.held ? bez(a, { x: W * .45, y: H * .86 }, p.evalN, q.t) : bez(a, { x: W * .36, y: a.y }, p.model, q.t);
      const sz = 9 - 3 * q.t; ctx.fillStyle = cssVar(SITES[q.i].col); ctx.globalAlpha = .25 + .75 * (1 - Math.abs(.5 - q.t));
      roundRect(pt.x - sz / 2, pt.y - sz / 2, sz, sz, 2.5); ctx.fill(); });
    ctx.globalAlpha = 1;
    // model -> output pulses
    for (let k = 0; k < 3; k++) { const u = ((t / 900) + k / 3) % 1; ctx.fillStyle = acc; ctx.globalAlpha = 1 - u;
      ctx.beginPath(); ctx.arc(p.model.x + (p.out.x - p.model.x) * u, p.model.y, 3.2, 0, 7); ctx.fill(); }
    ctx.globalAlpha = 1;

    // site nodes
    SITES.forEach((s, i) => { const a = p.site(i), isHeld = i === held, c = cssVar(s.col);
      ctx.fillStyle = surf; ctx.strokeStyle = c; ctx.lineWidth = isHeld ? 2.5 : 1.5;
      roundRect(a.x - 26, a.y - 16, 52, 32, 8); ctx.fill(); ctx.stroke();
      for (let g = 0; g < 3; g++) { ctx.fillStyle = c; ctx.globalAlpha = .35 + g * .2; roundRect(a.x - 18 + g * 13, a.y - 7, 10, 14, 2); ctx.fill(); }
      ctx.globalAlpha = 1; ctx.fillStyle = isHeld ? c : mute; ctx.font = `${isHeld ? 600 : 500} 11px ${cssVar("--sans")}`; ctx.textAlign = "center";
      ctx.fillText(s.name, a.x, a.y + 29);
      if (isHeld) { ctx.fillStyle = c; roundRect(a.x + 32, a.y - 9, 54, 18, 9); ctx.fill();
        ctx.fillStyle = "#fff"; ctx.font = `600 10px ${cssVar("--mono")}`; ctx.fillText("UNSEEN", a.x + 59, a.y + 4); } });

    // model node with breathing rings
    const br = Math.min(W, H) * .085;
    for (let k = 0; k < 2; k++) { const u = ((t / 1600) + k / 2) % 1; ctx.strokeStyle = acc; ctx.globalAlpha = (1 - u) * .5; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(p.model.x, p.model.y, br + u * br * .9, 0, 7); ctx.stroke(); }
    ctx.globalAlpha = 1; ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(p.model.x, p.model.y, br, 0, 7); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.font = `600 12px ${cssVar("--sans")}`; ctx.fillText("Model", p.model.x, p.model.y - 2);
    ctx.font = `10.5px ${cssVar("--mono")}`; ctx.fillText("3 sites", p.model.x, p.model.y + 13);

    // output node
    ctx.fillStyle = surf; ctx.strokeStyle = line; ctx.lineWidth = 1.5; roundRect(p.out.x - 30, p.out.y - 18, 60, 36, 9); ctx.fill(); ctx.stroke();
    ctx.fillStyle = text; ctx.font = `600 12px ${cssVar("--mono")}`; ctx.fillText("p(mal)", p.out.x, p.out.y + 4);

    // evaluation node: AUROC counts up for the held-out site
    const s = SITES[held]; evalShown += (s.auc - evalShown) * .06;
    const ew = Math.min(170, W * .36), eh = 58;
    ctx.fillStyle = surf; ctx.strokeStyle = cssVar(s.col); ctx.lineWidth = 2; roundRect(p.evalN.x - ew / 2, p.evalN.y - eh / 2, ew, eh, 10); ctx.fill(); ctx.stroke();
    ctx.fillStyle = mute; ctx.font = `600 10px ${cssVar("--sans")}`; ctx.fillText("UNSEEN-SITE AUROC", p.evalN.x, p.evalN.y - 12);
    ctx.fillStyle = s.auc < s.seen - .02 ? risk : text; ctx.font = `600 22px ${cssVar("--mono")}`; ctx.fillText(evalShown.toFixed(3), p.evalN.x, p.evalN.y + 14);
    ctx.fillStyle = mute; ctx.font = `10px ${cssVar("--mono")}`; ctx.textAlign = "left";
    ctx.fillText(`seen: ${s.seen.toFixed(3)}`, p.evalN.x - ew / 2, p.evalN.y + eh / 2 + 14);

    // cycle progress bar
    ctx.fillStyle = cssVar("--surface-3"); ctx.fillRect(14, 36, W - 28, 2); ctx.fillStyle = cssVar(s.col); ctx.fillRect(14, 36, (W - 28) * phase, 2);
    if (!reducedMotion()) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
