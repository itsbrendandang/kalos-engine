"use strict";
/* Kalos demo workspace. Optimize and Digital twin are small browser re-implementations on synthetic data,
   not the Python engine; Bioprocess twin draws output the Python engine saved in bioprocess-twin.json.
   Looks come from design/*.css only. */

const $ = id => document.getElementById(id);
const REPO = "https://github.com/itsbrendandang/kalos-engine";
const store = (() => { try { return JSON.parse(localStorage.getItem("kalos-demo") || "{}"); } catch (e) { return {}; } })();
const S = Object.assign({ view: "optimize", theme: "system", side: "on", insp: "on", bottom: "on", sideW: 232, inspW: 340, bottomH: 220, precision: 3, truth: true }, store);
const save = () => { try { localStorage.setItem("kalos-demo", JSON.stringify(S)); } catch (e) {} };
const narrow = () => innerWidth < 1280;
if (narrow()) { S.side = "off"; S.insp = "off"; }
let tab = {}, hot = null, filter = "";

/* ---------- numerics ---------- */
function rng(seed) { let s = seed >>> 0; return () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
const sum = (a, f) => a.reduce((t, v, i) => t + f(v, i), 0);
const pdf = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
const cdf = z => { const t = 1 / (1 + 0.2316419 * Math.abs(z)); const p = pdf(z) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
const Z90 = 1.6449;
const fmt = v => Number.isFinite(v) ? v.toFixed(S.precision) : "—";
const num = v => Number.isFinite(v) ? `<span class="num" data-copy="${v}" tabindex="0" role="button" title="Click or press Enter to copy ${v}">${fmt(v)}</span>` : `<span class="num">—</span>`;
const exactFmt = v => !Number.isFinite(v) ? "—" : v === 0 ? "0" : String(Number(v.toPrecision(8)));
const exactNum = v => Number.isFinite(v) ? `<span class="num" data-copy="${v}" tabindex="0" role="button" title="Click or press Enter to copy ${v}">${exactFmt(v)}</span>` : `<span class="num">—</span>`;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------- 1. Optimize: GP (Matérn 5/2, fixed hyperparameters) + expected improvement, 1-D, maximize ---------- */
const BO = (() => {
  const G = 241, xs = Array.from({ length: G }, (_, i) => i / (G - 1)), ELL = 0.13, SF2 = 1;
  const seeds = [7, 23, 101, 228, 512, 777, 1301, 4096], problems = new Map();
  let cur = seeds[0];
  const k = (a, b) => { const d = Math.abs(a - b) * Math.sqrt(5) / ELL; return SF2 * (1 + d + d * d / 3) * Math.exp(-d); };
  function makeF(r) {
    const a = Array.from({ length: 4 }, () => ({ w: 2 + 9 * r(), p: 6.283 * r(), s: 0.25 + 0.6 * r() }));
    const raw = x => sum(a, c => c.s * Math.sin(c.w * x + c.p)) - 1.4 * (x - 0.55) ** 2;
    const v = xs.map(raw), m = sum(v, c => c) / G, sd = Math.sqrt(sum(v, c => (c - m) ** 2) / G);
    return x => (raw(x) - m) / sd;
  }
  function chol(A) { const n = A.length, L = A.map(r => r.map(() => 0));
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = A[i][j]; for (let q = 0; q < j; q++) s -= L[i][q] * L[j][q]; L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-10)) : s / L[j][j]; }
    return L; }
  const fwd = (L, b) => { const y = []; for (let i = 0; i < b.length; i++) { let s = b[i]; for (let j = 0; j < i; j++) s -= L[i][j] * y[j]; y[i] = s / L[i][i]; } return y; };
  const bwd = (L, y) => { const n = y.length, x = new Array(n); for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let j = i + 1; j < n; j++) s -= L[j][i] * x[j]; x[i] = s / L[i][i]; } return x; };
  function fit(p) {
    const { X, Y, noise } = p, n = X.length, ym = sum(Y, v => v) / n;
    const L = chol(X.map((a, i) => X.map((b, j) => k(a, b) + (i === j ? noise * noise + 1e-6 : 0)))), alpha = bwd(L, fwd(L, Y.map(y => y - ym)));
    const inc = Math.max(...X.map(a => ym + sum(X, (b, j) => k(a, b) * alpha[j]))); // incumbent: best posterior mean at a measured point
    const mean = [], sd = [], ei = [];
    xs.forEach(x => { const ks = X.map(b => k(x, b)), mu = ym + sum(ks, (v, j) => v * alpha[j]), v = fwd(L, ks), s = Math.sqrt(Math.max(SF2 - sum(v, c => c * c), 1e-12)), z = (mu - inc) / s;
      mean.push(mu); sd.push(s); ei.push((mu - inc) * cdf(z) + s * pdf(z)); });
    let b = 0; ei.forEach((e, i) => { if (e > ei[b]) b = i; });
    p.post = { mean, sd, ei, nextI: b, inc };
  }
  function create(seed, noise) {
    const r = rng(seed), f = makeF(r), p = { seed, r, f, noise, fOpt: Math.max(...xs.map(f)), X: [], Y: [], log: [] };
    [0.08 + 0.1 * r(), 0.45 + 0.1 * r(), 0.82 + 0.1 * r()].forEach(x => { const y = f(x) + noise * gauss(r); p.X.push(x); p.Y.push(y); p.log.push({ x, y, kind: "initial design" }); });
    fit(p); return p;
  }
  const get = () => { if (!problems.has(cur)) problems.set(cur, create(cur, 0.05)); return problems.get(cur); };
  function measure(n = 1) {
    const p = get();
    for (let j = 0; j < n; j++) { const i = p.post.nextI, x = xs[i], mu = p.post.mean[i], sp = Math.sqrt(p.post.sd[i] ** 2 + p.noise ** 2), y = p.f(x) + p.noise * gauss(p.r);
      p.X.push(x); p.Y.push(y); p.log.push({ x, y, mu, lo: mu - Z90 * sp, hi: mu + Z90 * sp, inside: Math.abs(y - mu) <= Z90 * sp, kind: "proposal" }); fit(p); }
    say(n === 1 ? `Measured x = ${fmt(p.X.at(-1))}` : `Measured ${n} proposals`); render();
  }
  const best = p => Math.max(...p.X.map(p.f)); // true value at the measured points (known only because the function is synthetic)
  const coverage = p => { const c = p.log.filter(l => l.kind === "proposal"); return { n: c.length, k: c.filter(l => l.inside).length }; };

  function chart(el) {
    const p = get(), W = el.clientWidth, H = plotH(el), m = { l: 48, r: 10, t: 24, b: 36 }, pw = W - m.l - m.r, ph = H - m.t - m.b, gap = 20, eh = Math.max(46, ph * 0.2), mh = ph - eh - gap;
    if (pw < 80 || mh < 60) return "";
    const lo = -3, hi = 3, sx = x => m.l + x * pw, sy = y => m.t + (hi - y) / (hi - lo) * mh, e0 = m.t + mh + gap, emax = Math.max(...p.post.ei, 1e-12), se = e => e0 + eh - e / emax * eh;
    const path = f => xs.map((x, i) => (i ? "L" : "M") + sx(x).toFixed(1) + " " + f(i).toFixed(1)).join("");
    const cl = v => Math.max(lo, Math.min(hi, v));
    let g = "";
    for (const t of [-2, 0, 2]) g += `<line class="grid" x1="${m.l}" x2="${m.l + pw}" y1="${sy(t)}" y2="${sy(t)}"/><text x="${m.l - 6}" y="${sy(t) + 4}" text-anchor="end">${t}</text>`;
    for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1]) g += `<line class="axis" x1="${sx(t)}" x2="${sx(t)}" y1="${e0 + eh}" y2="${e0 + eh + 4}"/><text x="${sx(t)}" y="${e0 + eh + 16}" text-anchor="middle">${t.toFixed(1)}</text>`;
    g += `<path class="axis" d="M${m.l} ${m.t}V${m.t + mh}H${m.l + pw}M${m.l} ${e0}V${e0 + eh}H${m.l + pw}"/>`;
    g += `<text class="lab" x="${m.l + pw / 2}" y="${H - 4}" text-anchor="middle">x (design variable, dimensionless)</text>`;
    g += `<text class="lab" transform="translate(11 ${m.t + mh / 2}) rotate(-90)" text-anchor="middle">objective (standardized)</text>`;
    g += `<text class="lab" x="${m.l + 6}" y="${e0 + 11}">expected improvement</text><text x="${m.l - 6}" y="${e0 + 4}" text-anchor="end">${fmt(emax)}</text><text x="${m.l - 6}" y="${e0 + eh + 4}" text-anchor="end">0</text>`;
    g += `<path class="band" d="${path(i => sy(cl(p.post.mean[i] + Z90 * p.post.sd[i])))}${xs.map((x, j) => { const i = G - 1 - j; return "L" + sx(xs[i]).toFixed(1) + " " + sy(cl(p.post.mean[i] - Z90 * p.post.sd[i])).toFixed(1); }).join("")}Z"/>`;
    if (S.truth) g += `<path class="ref" d="${path(i => sy(cl(p.f(xs[i]))))}"/>`;
    g += `<path class="model" d="${path(i => sy(cl(p.post.mean[i])))}"/>`;
    g += `<path class="propfill" d="M${sx(0)} ${e0 + eh}${xs.map((x, i) => "L" + sx(x).toFixed(1) + " " + se(p.post.ei[i]).toFixed(1)).join("")}L${sx(1)} ${e0 + eh}Z"/>`;
    const nx = sx(xs[p.post.nextI]);
    g += `<line class="prop" x1="${nx}" x2="${nx}" y1="${m.t}" y2="${e0 + eh}"/><text class="proplab" x="${nx + (nx > m.l + pw - 90 ? -6 : 6)}" y="${m.t + 10}" text-anchor="${nx > m.l + pw - 90 ? "end" : "start"}">next x = ${xs[p.post.nextI].toFixed(3)}</text>`;
    p.X.forEach((x, i) => { g += `<circle class="pt${hot === i ? " hot" : ""}" data-i="${i}" cx="${sx(x)}" cy="${sy(cl(p.Y[i]))}" r="${hot === i ? 5 : 3.5}"><title>#${i + 1}  x = ${x.toFixed(4)}  y = ${p.Y[i].toFixed(4)}</title></circle>`; });
    return `<div class="legend"><span><i class="pt"></i>measured</span><span><i></i>posterior mean</span><span><i class="band"></i>90% interval</span>${S.truth ? '<span><i class="ref"></i>hidden objective</span>' : ""}<span><i class="prop"></i>proposal</span></div><svg role="img" aria-label="Gaussian-process posterior over the objective, with expected improvement below">${g}</svg>`;
  }
  function inspector(t) {
    const p = get(), i = p.post.nextI, mu = p.post.mean[i], s = p.post.sd[i], sp = Math.sqrt(s * s + p.noise ** 2), c = coverage(p);
    if (t === "Proposal") return `<div class="group"><div class="section">Next experiment</div><dl class="kv">
        <dt>x</dt><dd>${num(xs[i])}</dd><dt>Predicted objective</dt><dd>${num(mu)}</dd>
        <dt>90% predictive interval</dt><dd>${num(mu - Z90 * sp)} to ${num(mu + Z90 * sp)}</dd><dt>Expected improvement</dt><dd>${num(p.post.ei[i])}</dd></dl></div>
      <div class="group"><div class="section">Progress</div><dl class="kv"><dt>Experiments</dt><dd class="num">${p.X.length}</dd><dt>Best measured point (true value)</dt><dd>${num(best(p))}</dd>
        <dt>True optimum</dt><dd>${num(p.fOpt)}</dd><dt>Simple regret</dt><dd>${num(Math.max(p.fOpt - best(p), 0))}</dd></dl>
        <p class="note">Regret is computable here only because the objective is a known synthetic function.</p></div>
      <div class="group"><div class="section">Interval check</div><p>${c.n ? `<span class="num">${c.k}</span> of <span class="num">${c.n}</span> measured proposals fell inside their 90% predictive interval.` : "No proposal has been measured yet."}</p>
        <p class="note">Proposals are chosen adaptively, so this fraction is not expected to equal 90%. The engine reports the same check and does not call these intervals calibrated.</p></div>`;
    if (t === "Model") return `<div class="group"><div class="section">Surrogate</div><dl class="kv"><dt>Kernel</dt><dd>Matérn 5/2</dd><dt>Lengthscale</dt><dd class="num">${ELL}</dd><dt>Signal variance</dt><dd class="num">${SF2}</dd><dt>Acquisition</dt><dd>Expected improvement</dd></dl>
        <p class="note">Hyperparameters are fixed in this demo, not fitted. The engine fits them by marginal likelihood and uses qLogNEI.</p></div>
      <div class="group"><div class="field"><label for="noise">Observation noise σ</label><span class="num">${p.noise.toFixed(2)}</span><input id="noise" type="range" min="0" max="0.4" step="0.01" value="${p.noise}"></div>
        <p class="note">Changing σ restarts this function from its three initial points.</p><p class="mt-2"><button class="link" data-act="resetProblem">Restart this function</button></p></div>`;
    if (t === "View") return viewTab(`<label class="check"><input type="checkbox" id="truth" ${S.truth ? "checked" : ""}> Show the hidden objective</label>`);
    return about();
  }
  function table() {
    const p = get(); let bestSoFar = -Infinity;
    const rows = p.log.map((l, i) => { bestSoFar = Math.max(bestSoFar, p.f(l.x)); return { i, ...l, regret: p.fOpt - bestSoFar }; });
    return { title: `Experiments · ${rows.length}`, cols: ["#", "x", "measured y", "predicted", "90% low", "90% high", "inside", "regret"], csv: rows.map(r => [r.i + 1, r.x, r.y, r.mu ?? "", r.lo ?? "", r.hi ?? "", r.kind === "proposal" ? r.inside : "", r.regret]),
      html: rows.slice().reverse().map(r => `<tr data-i="${r.i}" class="${hot === r.i ? "hot" : ""}"><td class="num">${r.i + 1}</td><td>${num(r.x)}</td><td>${num(r.y)}</td>${r.kind === "proposal" ? `<td>${num(r.mu)}</td><td>${num(r.lo)}</td><td>${num(r.hi)}</td><td>${r.inside ? "yes" : "no"}</td>` : `<td class="muted c" colspan="4">initial design</td>`}<td>${num(r.regret)}</td></tr>`).join("") };
  }
  return { tabs: ["Proposal", "Model", "View", "About"], title: "Optimize", subtitle: () => `Function ${cur} · maximize · n = ${get().X.length}`, sideTitle: "Synthetic objectives",
    list: () => seeds.map(s => ({ id: s, label: `Function ${s}`, meta: problems.has(s) ? `n = ${problems.get(s).X.length}` : "", cur: s === cur })), pick: id => { cur = +id; },
    actions: `<button class="btn" data-act="run10" title="Measure the next 10 proposals">Run 10</button><button class="btn primary" data-act="measure" title="Measure the proposed point (N)">Measure proposal</button>`,
    chart, inspector, table, measure, reset: noise => { problems.set(cur, create(cur, noise ?? get().noise)); } };
})();

/* ---------- 2. Digital twin: damped oscillator x'' + c x' + k x = 0 (unit mass), least-squares calibration ---------- */
const TW = (() => {
  const N = 120, T = 10, ts = Array.from({ length: N }, (_, i) => i * T / (N - 1)), S0 = [1, 0], S1 = [-0.6, 1.5], SIG = 0.04, LO = [0.05, 1], HI = [2, 20];
  const seeds = [3, 11, 42, 97, 256, 613], systems = new Map(); let cur = seeds[0];
  function sim(c, k, s0) { const out = [s0[0]]; let x = s0[0], v = s0[1]; const h = T / (N - 1) / 4, a = (x, v) => -c * v - k * x;
    for (let i = 1; i < N; i++) { for (let j = 0; j < 4; j++) { const k1x = v, k1v = a(x, v), k2x = v + h / 2 * k1v, k2v = a(x + h / 2 * k1x, v + h / 2 * k1v), k3x = v + h / 2 * k2v, k3v = a(x + h / 2 * k2x, v + h / 2 * k2v), k4x = v + h * k3v, k4v = a(x + h * k3x, v + h * k3v);
      x += h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); v += h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v); } out.push(x); } return out; }
  const rmse = (a, b) => Math.sqrt(sum(a, (v, i) => (v - b[i]) ** 2) / a.length);
  function create(seed) { const r = rng(seed), truth = [0.15 + 0.9 * r(), 3 + 12 * r()];
    return { seed, truth, yTrain: sim(truth[0], truth[1], S0).map(v => v + SIG * gauss(r)), yOut: sim(truth[0], truth[1], S1).map(v => v + SIG * gauss(r)), c: 1.6, k: 2, evals: 0, log: [], est: null, revealed: false }; }
  const get = () => { if (!systems.has(cur)) systems.set(cur, create(cur)); return systems.get(cur); };
  function calibrate() {                      // Levenberg–Marquardt, forward-difference Jacobian, 4 seeded starts; every simulator call is counted
    const s = get(), r = rng(s.seed + 99); let bestRun = null;
    const resid = p => { s.evals++; const y = sim(p[0], p[1], S0); return y.map((v, i) => v - s.yTrain[i]); };
    const jac = (p, res) => [0, 1].map(j => { const q = p.slice(), h = 1e-5 * Math.max(1, Math.abs(q[j])); q[j] += h; const rq = resid(q); return rq.map((v, i) => (v - res[i]) / h); });
    for (let st = 0; st < 4; st++) {
      let p = st === 0 ? [s.c, s.k] : [LO[0] + r() * (HI[0] - LO[0]), LO[1] + r() * (HI[1] - LO[1])], res = resid(p), cost = sum(res, v => v * v), lam = 1e-2;
      s.log.push({ start: st + 1, iter: 0, c: p[0], k: p[1], sse: cost, evals: s.evals });
      for (let it = 1; it <= 40; it++) {
        const J = jac(p, res), a = sum(J[0], v => v * v), b = sum(J[0], (v, i) => v * J[1][i]), d = sum(J[1], v => v * v), g0 = sum(J[0], (v, i) => v * res[i]), g1 = sum(J[1], (v, i) => v * res[i]);
        const A = a * (1 + lam), D = d * (1 + lam), det = A * D - b * b; if (Math.abs(det) < 1e-18) break;
        const q = [p[0] - (D * g0 - b * g1) / det, p[1] - (A * g1 - b * g0) / det].map((v, j) => Math.min(HI[j], Math.max(LO[j], v))), rq = resid(q), cq = sum(rq, v => v * v);
        if (cq < cost) { const done = cost - cq < 1e-6 * cost; p = q; res = rq; cost = cq; lam = Math.max(lam / 4, 1e-8); s.log.push({ start: st + 1, iter: it, c: p[0], k: p[1], sse: cost, evals: s.evals }); if (done) break; }
        else { lam *= 6; if (lam > 1e8) break; }
      }
      if (!bestRun || cost < bestRun.cost) bestRun = { p, cost, res };
    }
    // Gauss–Newton (Laplace) covariance at the estimate: sigma^2 (J'J)^-1 with sigma^2 = SSE / (N - 2)
    const J = jac(bestRun.p, bestRun.res), a = sum(J[0], v => v * v), b = sum(J[0], (v, i) => v * J[1][i]), d = sum(J[1], v => v * v), det = a * d - b * b, s2 = bestRun.cost / (N - 2);
    s.c = bestRun.p[0]; s.k = bestRun.p[1];
    s.est = det > 1e-18 ? { c: s.c, k: s.k, se: [Math.sqrt(s2 * d / det), Math.sqrt(s2 * a / det)], corr: -b / Math.sqrt(a * d), sigma: Math.sqrt(s2) } : { c: s.c, k: s.k, se: null };
    say(`Calibrated in ${s.evals} simulator evaluations`); render();
  }
  function chart(el) {
    const s = get(), W = el.clientWidth, H = plotH(el), m = { l: 48, r: 10, t: 24, b: 36 }, pw = W - m.l - m.r, gap = 30, ph = (H - m.t - m.b - gap) / 2;
    if (pw < 80 || ph < 50) return "";
    const lo = -1.6, hi = 1.6, sx = t => m.l + t / T * pw, cl = v => Math.max(lo, Math.min(hi, v)); let g = "";
    [[s.yTrain, sim(s.c, s.k, S0), "Training trajectory · x₀ = 1.0 m, v₀ = 0 m/s", m.t], [s.yOut, sim(s.c, s.k, S1), "Held-out trajectory · x₀ = −0.6 m, v₀ = 1.5 m/s · not used for fitting", m.t + ph + gap]].forEach(([y, f, title, top], pi) => {
      const sy = v => top + (hi - v) / (hi - lo) * ph;
      for (const t of [-1, 0, 1]) g += `<line class="grid" x1="${m.l}" x2="${m.l + pw}" y1="${sy(t)}" y2="${sy(t)}"/><text x="${m.l - 6}" y="${sy(t) + 4}" text-anchor="end">${t.toFixed(1)}</text>`;
      g += `<path class="axis" d="M${m.l} ${top}V${top + ph}H${m.l + pw}"/><text class="title" x="${m.l + 6}" y="${top - 6}">${title}</text>`;
      g += `<text class="lab" transform="translate(11 ${top + ph / 2}) rotate(-90)" text-anchor="middle">x (m)</text>`;
      for (let t = 0; t <= T; t += 2) g += `<line class="axis" x1="${sx(t)}" x2="${sx(t)}" y1="${top + ph}" y2="${top + ph + 4}"/>` + (pi ? `<text x="${sx(t)}" y="${top + ph + 16}" text-anchor="middle">${t}</text>` : "");
      y.forEach((v, i) => { g += `<circle class="pt s" cx="${sx(ts[i]).toFixed(1)}" cy="${sy(cl(v)).toFixed(1)}" r="1.8"/>`; });
      g += `<path class="model" d="${f.map((v, i) => (i ? "L" : "M") + sx(ts[i]).toFixed(1) + " " + sy(cl(v)).toFixed(1)).join("")}"/>`;
    });
    g += `<text class="lab" x="${m.l + pw / 2}" y="${H - 4}" text-anchor="middle">t (s)</text>`;
    return `<div class="legend"><span><i class="pt"></i>noisy reference (synthetic)</span><span><i></i>simulator</span></div><svg role="img" aria-label="Reference and simulated oscillator trajectories">${g}</svg>`;
  }
  function inspector(t) {
    const s = get(), a = rmse(sim(s.c, s.k, S0), s.yTrain), b = rmse(sim(s.c, s.k, S1), s.yOut), ok = a <= 1.5 * SIG && b <= 1.5 * SIG;
    if (t === "Parameters") {
      const ci = (v, se, tr) => se ? `<dd>${num(v)} ± ${num(Z90 * se)}</dd>` + (s.revealed ? `<dt class="note">true value</dt><dd>${num(tr)} · ${Math.abs(tr - v) <= Z90 * se ? "inside" : "outside"} interval</dd>` : "") : `<dd>${num(v)}</dd>`;
      return `<div class="group"><div class="section">Simulator parameters</div>
        <div class="field"><label for="twC">Damping c (s⁻¹)</label><span class="num">${s.c.toFixed(3)}</span><input id="twC" type="range" min="${LO[0]}" max="${HI[0]}" step="0.001" value="${s.c}"></div>
        <div class="field"><label for="twK">Stiffness k (s⁻²)</label><span class="num">${s.k.toFixed(2)}</span><input id="twK" type="range" min="${LO[1]}" max="${HI[1]}" step="0.01" value="${s.k}"></div></div>
        <div class="group"><div class="section">Least-squares estimate</div>${s.est ? `<dl class="kv"><dt>c (s⁻¹), 90% interval</dt>${ci(s.est.c, s.est.se && s.est.se[0], s.truth[0])}<dt>k (s⁻²), 90% interval</dt>${ci(s.est.k, s.est.se && s.est.se[1], s.truth[1])}
          ${s.est.se ? `<dt>Correlation of c and k</dt><dd>${num(s.est.corr)}</dd><dt>Residual σ (m)</dt><dd>${num(s.est.sigma)}</dd>` : ""}</dl>
          <p class="note">Intervals are a Gauss–Newton (Laplace) approximation at the estimate: σ²(JᵀJ)⁻¹.</p>` : `<p class="muted">Not calibrated yet. Fit by hand with the sliders, or run the calibrator.</p>`}
          <p class="mt-2">${s.revealed ? "" : '<button class="link" data-act="reveal">Reveal the true parameters</button>'}</p></div>`;
    }
    if (t === "Fit") return `<div class="group"><p class="verdict">${ok ? "The simulator reproduces both trajectories to within the measurement noise." : "The simulator does not match the reference yet."}</p>
        <span class="status ${ok ? "success" : "warning"}">${ok ? "Within noise" : "Not fitted"}</span></div>
      <div class="group"><dl class="kv"><dt>Training RMSE (m)</dt><dd>${num(a)}</dd><dt>Held-out RMSE (m)</dt><dd>${num(b)}</dd><dt>Measurement noise σ (m)</dt><dd class="num">${SIG}</dd><dt>Threshold, 1.5 σ (m)</dt><dd class="num">${(1.5 * SIG).toFixed(3)}</dd><dt>Simulator evaluations</dt><dd class="num">${s.evals}</dd></dl>
        <p class="note">The held-out trajectory starts from an initial condition the calibrator never saw.</p></div>`;
    if (t === "View") return viewTab("");
    return about();
  }
  function table() { const s = get();
    return { title: `Calibration steps · ${s.log.length}`, cols: ["start", "iteration", "c (s⁻¹)", "k (s⁻²)", "SSE (m²)", "evaluations"], csv: s.log.map(l => [l.start, l.iter, l.c, l.k, l.sse, l.evals]), empty: "No calibration has run. Each accepted Levenberg–Marquardt step will be listed here; select a row to load its parameters.",
      html: s.log.map((l, j) => `<tr data-act="iter" data-j="${j}" tabindex="0" title="Load these parameters"><td class="num">${l.start}</td><td class="num">${l.iter}</td><td>${num(l.c)}</td><td>${num(l.k)}</td><td>${num(l.sse)}</td><td class="num">${l.evals}</td></tr>`).reverse().join("") }; }
  return { tabs: ["Parameters", "Fit", "View", "About"], title: "Digital twin", subtitle: () => `Oscillator ${cur} · x″ + c·x′ + k·x = 0`, sideTitle: "Synthetic systems",
    list: () => seeds.map(s => ({ id: s, label: `Oscillator ${s}`, meta: systems.has(s) && systems.get(s).est ? "calibrated" : "", cur: s === cur })), pick: id => { cur = +id; },
    actions: `<button class="btn primary" data-act="calibrate" title="Run least-squares calibration (C)">Calibrate</button>`, chart, inspector, table, calibrate, get };
})();

/* ---------- 3. Bioprocess twin: the Python engine's own output for synthetic requests (bioprocess-twin.json & bioprocess-sweep.json) ---------- */
const BIO = (() => {
  /* Nothing is fitted or predicted here. scripts/export_site_twin.py and scripts/export_site_sweep.py ran the Python engine
     and saved its output with the runs that were sent; this view only draws it. */
  let data = null, failed = false, sweep = null, sweepDone = false, ds = 0, run = null, ch = "P";
  let mapMode = "median", mapAsTable = false, mapCell = null;
  fetch("bioprocess-twin.json").then(r => r.ok ? r.json() : Promise.reject()).then(d => { data = d; if (S.view === "bio") render(); }).catch(() => { failed = true; if (S.view === "bio") render(); });
  fetch("bioprocess-sweep.json").then(r => r.ok ? r.json() : null).then(d => { sweep = d && Array.isArray(d.datasets) ? d : null; sweepDone = true; if (S.view === "bio") render(); }).catch(() => { sweep = null; sweepDone = true; if (S.view === "bio") render(); });
  const CH = { P: ["Product", "product_g_l", 2], X: ["Biomass", "biomass_g_l", 0], S: ["Substrate", "substrate_g_l", 1] };
  const MODES = { P: "Product", X: "Biomass", S: "Substrate", map: "Feed map" };
  const OBS_NAMES = { X: "biomass", S: "substrate", P: "product" };
  const cur = () => data.datasets[ds], rep = () => cur().report;
  const curSweep = () => (sweep && Array.isArray(sweep.datasets)) ? sweep.datasets.find(d => d.id === cur().id) || null : null;
  const allPreds = () => (rep().predictions || []);
  const preds = () => allPreds().filter(p => p && p.status === "predicted");
  const isPredicted = p => Boolean(p && p.status === "predicted" && Array.isArray(p.t) && p.t.length && Array.isArray(p.median) && Array.isArray(p.lower) && Array.isArray(p.upper) && p.final && p.final.P);
  const sel = () => allPreds().find(p => p.label === run) || preds().find(p => !(p.extrapolation || []).length) || preds()[0] || allPreds()[0] || null; // default: the top run inside the fitted range
  const reasonText = p => (p && p.reason) || rep().twin?.reason || rep().twin?.identifiability_reason || "The engine did not predict this run.";
  const fixText = p => (p && p.fix) || rep().twin?.fix || "";
  const vessel = k => k ? (data.vessel_labels && data.vessel_labels[k]) || k : "not stated";
  const cap = s => s ? s.charAt(0).toUpperCase() + s.slice(1) : "";
  const pct = v => Number.isFinite(v) ? `<span class="num" data-copy="${v}" tabindex="0" role="button" title="Click or press Enter to copy ${v}">${Math.round(v * 100)}%</span>` : "—";
  const level = () => Math.round(rep().model.level * 100);
  const waiting = () => `<div class="empty">${failed ? `<strong>The twin data did not load</strong><span>bioprocess-twin.json is missing from this build.</span>` : "<span>Loading the engine's output…</span>"}</div>`;
  function ticks(lo, hi, n) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return { out: [0, 1], dec: 0 };
    const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].find(m => m * mag >= raw) * mag, out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return { out, dec: Math.max(0, -Math.floor(Math.log10(step))) };
  }

  function feedVertices(f, tMax) {
    if (!f || f.profile === "none") return [[0, 0], [tMax, 0]];
    if (f.profile === "constant") {
      const ts = [0];
      if (Number.isFinite(f.start_h) && f.start_h > 0 && f.start_h < tMax) ts.push(f.start_h);
      if (f.stop_h != null && Number.isFinite(f.stop_h) && f.stop_h > 0 && f.stop_h < tMax) ts.push(f.stop_h);
      ts.push(tMax);
      const uniq = [...new Set(ts)].sort((a, b) => a - b);
      const pts = [[0, feedRate(f, 0)]];
      for (let i = 1; i < uniq.length; i++) {
        const t = uniq[i], rBefore = feedRate(f, Math.max(0, t - 1e-9)), rAt = feedRate(f, t);
        pts.push([t, rBefore]);
        if (rAt !== rBefore) pts.push([t, rAt]);
      }
      return pts;
    }
    if (f.profile === "sampled") {
      const th = (f.t_h || []).filter(t => Number.isFinite(t) && t >= 0 && t <= tMax);
      const uniq = [...new Set([0, ...th, tMax])].sort((a, b) => a - b);
      const pts = [[0, feedRate(f, 0)]];
      for (let i = 1; i < uniq.length; i++) {
        const t = uniq[i], rBefore = feedRate(f, Math.max(0, t - 1e-9)), rAt = feedRate(f, t);
        pts.push([t, rBefore]);
        if (rAt !== rBefore) pts.push([t, rAt]);
      }
      return pts;
    }
    if (f.profile === "exponential") {
      const s = Number.isFinite(f.start_h) ? Math.max(0, Math.min(tMax, f.start_h)) : 0;
      const e = f.stop_h != null && Number.isFinite(f.stop_h) ? Math.max(s, Math.min(tMax, f.stop_h)) : tMax;
      const pts = [[0, feedRate(f, 0)]];
      if (s > 0) pts.push([s, 0], [s, feedRate(f, s)]);
      const steps = 48;
      for (let k = 1; k <= steps; k++) {
        const t = s + (e - s) * (k / steps);
        if (t < e) pts.push([t, feedRate(f, t)]);
        else pts.push([e, f.stop_h != null && e <= f.stop_h ? feedRate(f, Math.max(s, e - 1e-9)) : feedRate(f, e)]);
      }
      if (e < tMax) {
        const rEnd = feedRate(f, e);
        if (rEnd !== pts.at(-1)[1]) pts.push([e, rEnd]);
        pts.push([tMax, feedRate(f, tMax)]);
      }
      return pts;
    }
    return [[0, 0], [tMax, 0]];
  }

  function gridPos(v, vals) {
    const n = vals.length;
    if (!n || !Number.isFinite(v)) return null;
    if (n === 1) return v === vals[0] ? 0.5 : null;
    const firstHalf = (vals[1] - vals[0]) / 2, lastHalf = (vals[n - 1] - vals[n - 2]) / 2;
    if (v < vals[0] - firstHalf || v > vals[n - 1] + lastHalf) return null;
    if (v <= vals[0]) return (0.5 - (vals[0] - v) / (vals[1] - vals[0])) / n;
    if (v >= vals[n - 1]) return ((n - 0.5) + (v - vals[n - 1]) / (vals[n - 1] - vals[n - 2])) / n;
    for (let k = 0; k < n - 1; k++) {
      if (v <= vals[k + 1]) return (k + 0.5 + (v - vals[k]) / (vals[k + 1] - vals[k] || 1)) / n;
    }
    return null;
  }

  function sweepStats(sw) {
    const xs = sw.x?.values || [], ys = sw.y?.values || [], grid = Array.from({ length: ys.length }, () => new Array(xs.length).fill(null));
    let minM = Infinity, maxM = -Infinity, minW = Infinity, maxW = -Infinity, bestM = null, maxWCell = null, predCount = 0;
    for (const c of sw.cells || []) {
      if (c && c.j >= 0 && c.j < ys.length && c.i >= 0 && c.i < xs.length) grid[c.j][c.i] = c;
      if (c && c.status === "predicted" && c.final_product && Number.isFinite(c.final_product.median)) {
        const med = c.final_product.median, w = Number.isFinite(c.final_product.upper) && Number.isFinite(c.final_product.lower) ? c.final_product.upper - c.final_product.lower : NaN;
        predCount++;
        if (med < minM) minM = med;
        if (med > maxM) { maxM = med; bestM = c; }
        if (Number.isFinite(w)) {
          if (w < minW) minW = w;
          if (w > maxW) { maxW = w; maxWCell = c; }
        }
      }
    }
    return { xs, ys, grid, minM, maxM, minW, maxW, bestM, maxWCell, predCount };
  }

  function mapChart(el) {
    if (!sweepDone) return `<div class="empty"><span>Loading the feed map…</span></div>`;
    const sw = curSweep();
    if (!sw) return `<div class="empty"><strong>Feed map not generated</strong><span>The feed map was not generated for this dataset.</span></div>`;
    if (sw.can_predict === false || !Array.isArray(sw.cells) || !sw.cells.length) {
      return `<div class="empty"><strong>Feed map not judged</strong><span>${esc(sw.reason || "The feed map was not generated for this dataset.")}${sw.fix ? ` To fix: ${esc(sw.fix)}.` : ""}</span></div>`;
    }
    const st = sweepStats(sw), { xs, ys, grid, bestM } = st, nx = xs.length, ny = ys.length;
    if (!nx || !ny) return `<div class="empty"><strong>Feed map not generated</strong><span>The feed map was not generated for this dataset.</span></div>`;
    const isW = mapMode === "width", pUnit = (rep().model?.units && rep().model.units.P) || "g/L";
    const lvl = Math.round((sw.level || rep().model.level) * 100);
    const loVal = isW ? st.minW : st.minM, hiVal = isW ? st.maxW : st.maxM;
    const prefix = isW ? "hm-u" : "hm-c";
    const binOf = v => !Number.isFinite(v) || !Number.isFinite(loVal) || !Number.isFinite(hiVal) ? 0 : hiVal > loVal ? Math.min(8, Math.max(0, Math.floor(((v - loVal) / (hiVal - loVal)) * 9))) : 4;
    const active = mapCell && mapCell.i < nx && mapCell.j < ny ? mapCell : { i: 0, j: 0 };
    const useMlY = ys.at(-1) < 0.1, yScale = useMlY ? 1000 : 1, yDispUnit = useMlY ? "mL/h" : (sw.y.unit || "L/h");
    const fmtY = v => exactFmt(Number((v * yScale).toPrecision(5)));

    const bar = `<div class="map-bar"><div class="map-controls">
      <button class="btn" data-act="mapMode" data-mode="median" aria-pressed="${!isW}">Predicted median</button>
      <button class="btn" data-act="mapMode" data-mode="width" aria-pressed="${isW}">Range width (${lvl}% band)</button>
      </div><button class="btn" data-act="mapTable" aria-pressed="${mapAsTable}">${mapAsTable ? "Show as map" : "Show as table"}</button></div>`;

    const swIcons = `<span class="map-swatches" aria-hidden="true">${Array.from({ length: 9 }, (_, b) => `<i class="${prefix}${b}"></i>`).join("")}</span>`;
    const extrapSwatch = `<svg class="hm-sw-svg" viewBox="0 0 14 12" aria-hidden="true"><rect x="0.5" y="0.5" width="13" height="11" fill="none" stroke="currentColor"/><path d="M0 12L12 0M6 12L14 4M0 6L6 0" stroke="currentColor" stroke-width="1"/><polygon points="8,0.5 13.5,0.5 13.5,6" class="hm-extrap-corner"/></svg>`;
    const njSwatch = `<svg class="hm-sw-svg" viewBox="0 0 14 12" aria-hidden="true"><rect x="0.5" y="0.5" width="13" height="11" class="hm-nj"/><path d="M3 3L11 9M11 3L3 9" class="hm-nj-mark"/></svg>`;
    const legend = `<div class="map-legend">
      <span class="map-ramp"><span>${isW ? `Width (${esc(pUnit)})` : `Median (${esc(pUnit)})`}:</span><span class="num">${st.predCount ? fmt(loVal) : "—"}</span>${swIcons}<span class="num">${st.predCount ? fmt(hiVal) : "—"}</span></span>
      <span>${extrapSwatch}extrapolation</span>
      <span>${njSwatch}not judged</span>
      ${(sw.fitted_points || []).length ? `<span><i class="hm-fit-sw"></i>fitted run</span>` : ""}
      <span><i class="hm-prop-sw"></i>proposed run (click to select)</span></div>`;

    const offGrid = [];
    const capParts = [
      `Predicted by the fitted model from simulated runs (${esc(sw.data || "synthetic_reference")}; not lab data).`,
      `The brightest cell is the model's highest prediction, not a recommendation.`
    ];
    if (bestM) {
      const hasEx = (bestM.extrapolation || []).length > 0;
      if (hasEx) capParts.push(`The highest predicted cell (start ${xs[bestM.i]} ${sw.x.unit}, rate ${exactFmt(ys[bestM.j])} ${sw.y.unit}, median ${fmt(bestM.final_product.median)} ${pUnit}) is flagged by the engine as extrapolation.`);
    }
    if (sw.note) capParts.push(sw.note);

    if (mapAsTable) {
      const rows = [];
      for (let j = ny - 1; j >= 0; j--) {
        for (let i = 0; i < nx; i++) {
          const c = grid[j][i], pred = c && c.status === "predicted" && c.final_product;
          const w = pred ? c.final_product.upper - c.final_product.lower : NaN;
          const ex = c && Array.isArray(c.extrapolation) ? c.extrapolation : [];
          const isAct = active.i === i && active.j === j;
          rows.push(`<tr data-ci="${i}" data-cj="${j}" tabindex="${isAct ? 0 : -1}" class="${isAct ? "hot" : ""}">
            <td>${exactNum(xs[i])}</td>
            <td>${exactNum(ys[j])}${ys[j] < 0.1 ? ` <span class="muted">(${fmtY(ys[j])} mL/h)</span>` : ""}</td>
            <td class="l">${pred ? "predicted" : `<span class="status neutral">not judged</span>`}</td>
            <td>${pred ? exactNum(c.final_product.median) : "—"}</td>
            <td>${pred ? exactNum(c.final_product.lower) : "—"}</td>
            <td>${pred ? exactNum(c.final_product.upper) : "—"}</td>
            <td>${pred ? exactNum(w) : "—"}</td>
            <td>${pred && Number.isFinite(c.final_volume_l) ? exactNum(c.final_volume_l) : "—"}</td>
            <td class="l">${ex.length ? esc(ex.join("; ")) : (c && c.reason ? esc(c.reason) : `<span class="muted">inside fitted range</span>`)}</td>
          </tr>`);
        }
      }
      const caption = `<p class="map-caption">${esc(capParts.join(" "))}</p>`;
      return `${bar}${legend}<div class="hm-table-wrap"><table><thead><tr>
        <th>${esc(sw.x.label)} (${esc(sw.x.unit)})</th>
        <th>${esc(sw.y.label)} (${esc(sw.y.unit)})</th>
        <th class="l">Status</th>
        <th>Median (${esc(pUnit)})</th>
        <th>Low (${esc(pUnit)})</th>
        <th>High (${esc(pUnit)})</th>
        <th>Width (${esc(pUnit)})</th>
        <th>Final vol (L)</th>
        <th class="l">Notes</th>
      </tr></thead><tbody>${rows.join("")}</tbody></table></div>${caption}`;
    }

    const W = el.clientWidth, H = Math.max(plotH(el), 188), m = { l: 66, r: 14, t: 16, b: 36 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    if (pw < 80 || ph < 80) return `${bar}${legend}<div class="empty"><span>Resize the window to draw the feed map.</span></div>`;
    const cellW = pw / nx, cellH = ph / ny;
    let g = `<defs><pattern id="hmHatch" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse"><line x1="0" y1="0" x2="0" y2="6" class="hm-hatch-dark"/><line x1="3" y1="0" x2="3" y2="6" class="hm-hatch-light"/></pattern></defs>`;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const c = grid[j][i], x0 = m.l + i * cellW, y0 = m.t + (ny - 1 - j) * cellH;
        const pred = c && c.status === "predicted" && c.final_product;
        const val = pred ? (isW ? c.final_product.upper - c.final_product.lower : c.final_product.median) : NaN;
        const ex = c && Array.isArray(c.extrapolation) ? c.extrapolation : [];
        const isAct = active.i === i && active.j === j;
        const label = pred
          ? `Start ${xs[i]} ${sw.x.unit}, rate ${exactFmt(ys[j])} ${sw.y.unit}, median ${fmt(c.final_product.median)} ${pUnit}, range ${fmt(c.final_product.lower)} to ${fmt(c.final_product.upper)}${ex.length ? ", extrapolation" : ""}`
          : `Start ${xs[i]} ${sw.x.unit}, rate ${exactFmt(ys[j])} ${sw.y.unit}, not judged`;
        g += `<g class="hm-cell${isAct ? " active" : ""}" data-ci="${i}" data-cj="${j}" tabindex="${isAct ? 0 : -1}" role="button" aria-label="${esc(label)}">`;
        if (pred) {
          g += `<rect class="hm-cell-rect ${prefix}${binOf(val)}" x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${cellW.toFixed(1)}" height="${cellH.toFixed(1)}"/>`;
          if (ex.length) {
            const cw = Math.min(8, cellW * 0.32, cellH * 0.32), rx = x0 + cellW, ry = y0;
            g += `<rect class="hm-extrap-hatch" x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${cellW.toFixed(1)}" height="${cellH.toFixed(1)}"/>`;
            g += `<polygon class="hm-extrap-corner" points="${(rx - cw).toFixed(1)},${ry.toFixed(1)} ${rx.toFixed(1)},${ry.toFixed(1)} ${rx.toFixed(1)},${(ry + cw).toFixed(1)}"/>`;
          }
        } else {
          const padX = Math.min(cellW * 0.25, 8), padY = Math.min(cellH * 0.25, 8);
          g += `<rect class="hm-nj" x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${cellW.toFixed(1)}" height="${cellH.toFixed(1)}"/>`;
          g += `<line class="hm-nj-mark" x1="${(x0 + padX).toFixed(1)}" y1="${(y0 + padY).toFixed(1)}" x2="${(x0 + cellW - padX).toFixed(1)}" y2="${(y0 + cellH - padY).toFixed(1)}"/>`;
          g += `<line class="hm-nj-mark" x1="${(x0 + cellW - padX).toFixed(1)}" y1="${(y0 + padY).toFixed(1)}" x2="${(x0 + padX).toFixed(1)}" y2="${(y0 + cellH - padY).toFixed(1)}"/>`;
        }
        g += `<rect class="hm-focus-ring" x="${(x0 + 1).toFixed(1)}" y="${(y0 + 1).toFixed(1)}" width="${Math.max(1, cellW - 2).toFixed(1)}" height="${Math.max(1, cellH - 2).toFixed(1)}"/>`;
        g += `</g>`;
      }
    }

    // Fitted and proposed markers at their own (start_h, rate_l_h)
    for (const pt of sw.fitted_points || []) {
      const fx = gridPos(pt.start_h, xs), fy = gridPos(pt.rate_l_h, ys);
      if (fx == null || fy == null) { offGrid.push(pt.label); continue; }
      const px = m.l + fx * pw, py = m.t + (1 - fy) * ph;
      g += `<circle class="hm-fit" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="4"><title>Fitted: ${esc(pt.label)} (${pt.start_h} h, ${exactFmt(pt.rate_l_h)} ${sw.y.unit}${Number.isFinite(pt.final_product_observed) ? `, observed ${fmt(pt.final_product_observed)} ${pUnit}` : ""})</title></circle>`;
    }
    const curSel = sel();
    for (const pt of sw.proposed_points || []) {
      const fx = gridPos(pt.start_h, xs), fy = gridPos(pt.rate_l_h, ys);
      if (fx == null || fy == null) { offGrid.push(pt.label); continue; }
      const px = m.l + fx * pw, py = m.t + (1 - fy) * ph, isSel = curSel && curSel.label === pt.label;
      const d = 5.5;
      g += `<g class="hm-prop-g" data-pick="r:${esc(pt.label)}" tabindex="0" role="button" aria-label="Select proposed run ${esc(pt.label)}">`;
      if (isSel) g += `<circle class="hm-prop-sel" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="9"/>`;
      g += `<polygon class="hm-prop" points="${px.toFixed(1)},${(py - d).toFixed(1)} ${(px + d).toFixed(1)},${py.toFixed(1)} ${px.toFixed(1)},${(py + d).toFixed(1)} ${(px - d).toFixed(1)},${py.toFixed(1)}"/>`;
      g += `<circle class="hm-prop-hit" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="11"><title>Proposed: ${esc(pt.label)} (${pt.start_h} h, ${exactFmt(pt.rate_l_h)} ${sw.y.unit}) — click to select</title></circle>`;
      g += `</g>`;
    }

    // Axes & ticks
    g += `<path class="axis" d="M${m.l} ${m.t}V${m.t + ph}H${m.l + pw}"/>`;
    const xStep = nx > 6 && pw < 340 ? 2 : 1;
    xs.forEach((v, i) => {
      const tx = m.l + (i + 0.5) * cellW;
      g += `<line class="axis" x1="${tx.toFixed(1)}" x2="${tx.toFixed(1)}" y1="${m.t + ph}" y2="${m.t + ph + 4}"/>`;
      if (i % xStep === 0 || i === nx - 1) g += `<text x="${tx.toFixed(1)}" y="${m.t + ph + 16}" text-anchor="middle">${exactFmt(v)}</text>`;
    });
    ys.forEach((v, j) => {
      const ty = m.t + (ny - 0.5 - j) * cellH;
      g += `<line class="axis" x1="${m.l - 4}" x2="${m.l}" y1="${ty.toFixed(1)}" y2="${ty.toFixed(1)}"/>`;
      g += `<text x="${m.l - 6}" y="${(ty + 4).toFixed(1)}" text-anchor="end">${fmtY(v)}</text>`;
    });
    g += `<text class="lab" x="${m.l + pw / 2}" y="${H - 4}" text-anchor="middle">${esc(sw.x.label)} (${esc(sw.x.unit)})</text>`;
    g += `<text class="lab" transform="translate(12 ${m.t + ph / 2}) rotate(-90)" text-anchor="middle">${esc(sw.y.label)} (${esc(yDispUnit)})</text>`;

    if (offGrid.length) capParts.push(`Not plotted (outside map axes): ${offGrid.join(", ")}.`);
    if (!(sw.fitted_points || []).length) capParts.push("The fitted runs are not marked: none of them used a constant feed from one start time, so they have no place on these axes.");
    const bestSummary = bestM ? `Highest predicted cell: start ${xs[bestM.i]} ${sw.x.unit}, rate ${exactFmt(ys[bestM.j])} ${sw.y.unit}, median ${fmt(bestM.final_product.median)} ${pUnit}${(bestM.extrapolation || []).length ? " (flagged as extrapolation)" : ""}.` : "No cells were predicted.";
    const aria = `Feed map for ${cur().label}. ${isW ? "Range width" : "Predicted final product median"} ranges from ${st.predCount ? `${fmt(loVal)} to ${fmt(hiVal)} ${pUnit}` : "unavailable"}. ${bestSummary}`;
    return `${bar}${legend}<svg height="${H}" role="img" aria-label="${esc(aria)}">${g}</svg><p class="map-caption">${esc(capParts.join(" "))}</p>`;
  }

  function chart(el) {
    if (!data) return waiting();
    if (ch === "map") return mapChart(el);
    const p = sel();
    if (!p) return `<div class="empty"><strong>No proposed run was predicted</strong><span>${esc(reasonText(null))}</span></div>`;
    if (!isPredicted(p)) return `<div class="empty"><strong>Not judged · ${esc(p.label || "")}</strong><span>${esc(reasonText(p))}</span></div>`;
    const [name, key, j] = CH[ch], runs = cur().request.runs || [], c = (cur().request?.candidates || []).find(q => q.label === p.label), f = c && c.feed;
    const W = el.clientWidth, H = Math.max(plotH(el), 360), m = { l: 56, r: 12, t: 22, b: 34 }, pw = W - m.l - m.r, gap = 26;
    const availH = H - m.t - m.b - 2 * gap, mh = Math.round(availH * 0.48), fh = Math.round(availH * 0.26), vh = availH - mh - fh;
    if (pw < 80 || mh < 50) return "";
    const col = a => a.map(r => r[j]), med = col(p.median), lo = col(p.lower), hi = col(p.upper);
    const all = [...lo, ...hi, ...runs.flatMap(r => r[key])].filter(Number.isFinite);
    const tMax = Math.max(p.t.at(-1), ...runs.map(r => (r.t_h && r.t_h.at(-1)) || 0), c?.duration_h || 0);
    const yt = ticks(Math.min(0, ...all), Math.max(...all), 5), y0 = Math.min(yt.out[0], ...all), y1 = Math.max(yt.out.at(-1), ...all), xt = ticks(0, tMax, 6);
    const sx = t => m.l + t / tMax * pw, sy = v => m.t + (y1 - v) / (y1 - y0) * mh, line = a => a.map((v, i) => (i ? "L" : "M") + sx(p.t[i]).toFixed(1) + " " + sy(v).toFixed(1)).join("");
    let g = "";
    for (const t of yt.out) g += `<line class="grid" x1="${m.l}" x2="${m.l + pw}" y1="${sy(t)}" y2="${sy(t)}"/><text x="${m.l - 6}" y="${sy(t) + 4}" text-anchor="end">${t.toFixed(yt.dec)}</text>`;
    for (const t of xt.out) g += `<line class="axis" x1="${sx(t)}" x2="${sx(t)}" y1="${m.t + mh}" y2="${m.t + mh + 3}"/>`;
    g += `<path class="axis" d="M${m.l} ${m.t}V${m.t + mh}H${m.l + pw}"/><text class="title" x="${m.l + 6}" y="${m.t - 7}">Predicted ${name.toLowerCase()} · ${esc(p.label)}</text>`;
    g += `<text class="lab" transform="translate(12 ${m.t + mh / 2}) rotate(-90)" text-anchor="middle">${name.toLowerCase()} (g/L)</text>`;
    g += `<path class="band" d="${line(hi)}${lo.map((v, i) => { const q = lo.length - 1 - i; return "L" + sx(p.t[q]).toFixed(1) + " " + sy(lo[q]).toFixed(1); }).join("")}Z"/>`;
    runs.forEach(r => r.t_h.forEach((t, i) => { g += `<circle class="pt s" cx="${sx(t).toFixed(1)}" cy="${sy(r[key][i]).toFixed(1)}" r="1.8"><title>${esc(r.label)}  t = ${t} h  ${r[key][i]} g/L</title></circle>`; }));
    g += `<path class="model" d="${line(med)}"/>`;

    // Feed rate panel (same time axis)
    const fTop = m.t + mh + gap, candPts = feedVertices(f, tMax), runPts = runs.map(r => ({ label: r.label, pts: feedVertices(r.feed, tMax) }));
    const maxRateL = Math.max(0, ...candPts.map(q => q[1]), ...runPts.flatMap(r => r.pts.map(q => q[1])));
    const useMlRate = (maxRateL > 0 && maxRateL < 0.1) || (maxRateL === 0 && (c?.v0_l || 1) < 0.1);
    const rateScale = useMlRate ? 1000 : 1, rateUnit = useMlRate ? "mL/h" : "L/h";
    const fMax = maxRateL > 0 ? maxRateL * rateScale : 1;
    const ft = ticks(0, fMax, 3), fHi = Math.max(ft.out.at(-1), fMax);
    const sf = v => fTop + (1 - (v * rateScale) / (fHi || 1)) * fh;
    const pathPts = pts => pts.map((q, i) => (i ? "L" : "M") + sx(q[0]).toFixed(1) + " " + sf(q[1]).toFixed(1)).join("");
    for (const t of ft.out) g += `<line class="grid" x1="${m.l}" x2="${m.l + pw}" y1="${fTop + (1 - t / (fHi || 1)) * fh}" y2="${fTop + (1 - t / (fHi || 1)) * fh}"/><text x="${m.l - 6}" y="${fTop + (1 - t / (fHi || 1)) * fh + 4}" text-anchor="end">${t.toFixed(ft.dec)}</text>`;
    for (const t of xt.out) g += `<line class="axis" x1="${sx(t)}" x2="${sx(t)}" y1="${fTop + fh}" y2="${fTop + fh + 3}"/>`;
    g += `<path class="axis" d="M${m.l} ${fTop}V${fTop + fh}H${m.l + pw}"/><text class="title" x="${m.l + 6}" y="${fTop - 7}">Feed rate · ${f ? esc(f.profile) : "not stated"}</text>`;
    g += `<text class="lab" transform="translate(12 ${fTop + fh / 2}) rotate(-90)" text-anchor="middle">${rateUnit}</text>`;
    for (const rp of runPts) g += `<path class="feed-ref" d="${pathPts(rp.pts)}"><title>Fitted run feed: ${esc(rp.label)}</title></path>`;
    g += `<path class="feed-line" d="${pathPts(candPts)}"/>`;
    if (f && (f.profile === "constant" || f.profile === "exponential")) {
      if (Number.isFinite(f.start_h) && f.start_h >= 0 && f.start_h <= tMax) {
        const xS = sx(f.start_h), right = xS > m.l + pw - 72;
        g += `<line class="prop" x1="${xS}" x2="${xS}" y1="${fTop}" y2="${fTop + fh}"/><text class="proplab" x="${xS + (right ? -4 : 4)}" y="${fTop + fh - 6}" text-anchor="${right ? "end" : "start"}">start ${f.start_h} h</text>`;
      }
      if (f.stop_h != null && Number.isFinite(f.stop_h) && f.stop_h >= 0 && f.stop_h <= tMax) {
        const xE = sx(f.stop_h), right = xE > m.l + pw - 72;
        g += `<line class="prop" x1="${xE}" x2="${xE}" y1="${fTop}" y2="${fTop + fh}"/><text class="proplab" x="${xE + (right ? -4 : 4)}" y="${fTop + 12}" text-anchor="${right ? "end" : "start"}">stop ${f.stop_h} h</text>`;
      }
    }

    // Cumulative volume fed panel (engine volume_l minus v0_l)
    const vTop = fTop + fh + gap, v0 = Number.isFinite(c?.v0_l) ? c.v0_l : (Array.isArray(p.volume_l) && p.volume_l.length ? p.volume_l[0] : 0);
    const volFedL = Array.isArray(p.volume_l) && p.volume_l.length === p.t.length ? p.volume_l.map(v => Math.max(0, v - v0)) : null;
    const maxVolL = volFedL ? Math.max(0, ...volFedL) : 0;
    const useMlVol = maxVolL > 0 ? maxVolL < 0.1 : v0 < 0.1;
    const volScale = useMlVol ? 1000 : 1, volUnit = useMlVol ? "mL" : "L";
    const vMax = maxVolL > 0 ? maxVolL * volScale : 1;
    const vt = ticks(0, vMax, 3), vHi = Math.max(vt.out.at(-1), vMax);
    const sv = v => vTop + (1 - (v * volScale) / (vHi || 1)) * vh;
    for (const t of vt.out) g += `<line class="grid" x1="${m.l}" x2="${m.l + pw}" y1="${vTop + (1 - t / (vHi || 1)) * vh}" y2="${vTop + (1 - t / (vHi || 1)) * vh}"/><text x="${m.l - 6}" y="${vTop + (1 - t / (vHi || 1)) * vh + 4}" text-anchor="end">${t.toFixed(vt.dec)}</text>`;
    for (const t of xt.out) g += `<line class="axis" x1="${sx(t)}" x2="${sx(t)}" y1="${vTop + vh}" y2="${vTop + vh + 4}"/><text x="${sx(t)}" y="${vTop + vh + 16}" text-anchor="middle">${t.toFixed(xt.dec)}</text>`;
    g += `<path class="axis" d="M${m.l} ${vTop}V${vTop + vh}H${m.l + pw}"/><text class="title" x="${m.l + 6}" y="${vTop - 7}">Cumulative volume fed · engine trajectory</text>`;
    g += `<text class="lab" transform="translate(12 ${vTop + vh / 2}) rotate(-90)" text-anchor="middle">${volUnit}</text>`;
    if (volFedL) g += `<path class="vol-line" d="${volFedL.map((v, i) => (i ? "L" : "M") + sx(p.t[i]).toFixed(1) + " " + sv(v).toFixed(1)).join("")}"/>`;
    else g += `<text x="${m.l + 8}" y="${vTop + vh / 2}">Engine volume trajectory not present</text>`;
    g += `<text class="lab" x="${m.l + pw / 2}" y="${H - 4}" text-anchor="middle">t (h)</text>`;

    if (tab.bio === "Vessel") {
      const idx = Math.min(Math.max(ti, 0), p.t.length - 1), tx = sx(p.t[idx]);
      g += `<line class="ref" x1="${tx}" x2="${tx}" y1="${m.t}" y2="${m.t + mh}"/><circle class="pt" cx="${tx}" cy="${sy(med[idx])}" r="3.5"/>`;
      g += `<line class="ref" x1="${tx}" x2="${tx}" y1="${fTop}" y2="${fTop + fh}"/>`;
      g += `<line class="ref" x1="${tx}" x2="${tx}" y1="${vTop}" y2="${vTop + vh}"/>`;
      if (volFedL) g += `<circle class="pt" cx="${tx}" cy="${sv(volFedL[idx])}" r="3"/>`;
    }
    const note = `<p class="chart-note">Feed in this model: nutrient solution at ${esc(rep().model.s_feed_g_l)} g/L pumped in at this rate; it adds substrate and dilutes the culture. All runs and predictions shown are simulated.</p>`;
    return `<div class="legend"><span><i class="pt"></i>fitted runs (synthetic)</span><span><i></i>predicted median</span><span><i class="band"></i>${level()}% model band</span><span><i class="feed"></i>proposed feed</span><span><i class="feed-ref"></i>fitted run feeds</span></div><svg height="${H}" role="img" aria-label="Predicted ${name.toLowerCase()}, feed rate, and cumulative volume fed for ${esc(p.label)} against time">${g}</svg>${note}`;
  }

  /* ---- 3-D vessel schematic. The outline is a drawing (a profile turned about its axis), not geometry data and not to
     scale. Three things in it are the engine's numbers for the selected time: the liquid volume relative to the end of
     the run, the biomass (liquid opacity) and whether feed is on. ---- */
  const SHAPES = { // [radius, height] from the base up
    well_plate_6: { name: "one well of a 6-well plate", p: [[0.6, 0], [0.62, 0.03], [0.62, 0.46]], stir: false },
    microbioreactor: { name: "microbioreactor vessel", p: [[0.16, 0], [0.24, 0.05], [0.26, 0.12], [0.26, 1]], stir: true },
    shake_flask: { name: "shake flask", p: [[0.5, 0], [0.53, 0.04], [0.17, 0.7], [0.17, 1]], stir: false },
    tank: { name: "stirred tank", p: [[0.14, 0], [0.31, 0.05], [0.37, 0.13], [0.37, 1]], stir: true } };
  const MARK = 0.68; // the end-of-run volume is drawn at this fraction of the vessel height
  let ti = 0, yaw = 0.55, pitch = 0.3, timer = null;
  const shapeOf = k => SHAPES[k] || SHAPES.tank;
  const radius = (sh, y) => { const p = sh.p; for (let i = 1; i < p.length; i++) if (y <= p[i][1]) { const f = (y - p[i - 1][1]) / (p[i][1] - p[i - 1][1] || 1); return p[i - 1][0] + f * (p[i][0] - p[i - 1][0]); } return p.at(-1)[0]; };
  function levelFor(sh, frac) { // height whose enclosed drawn volume is `frac` of the drawn volume up to the mark
    const top = sh.p.at(-1)[1], n = 240, cum = [0]; for (let i = 1; i <= n; i++) { const y = (i - 0.5) / n * top; cum.push(cum[i - 1] + radius(sh, y) ** 2); }
    const iMark = Math.round(MARK * n), want = Math.max(0, frac) * cum[iMark]; let i = 0; while (i < n && cum[i] < want) i++; return i / n * top; }
  function feedRate(f, t) {
    if (!f || f.profile === "none") return 0;
    if (f.profile === "constant") {
      const stop = f.stop_h == null ? Infinity : f.stop_h;
      return t >= f.start_h && t < stop ? f.rate_l_h : 0;
    }
    if (f.profile === "exponential") {
      const stop = f.stop_h == null ? Infinity : f.stop_h;
      const capRate = f.max_rate_l_h == null ? Infinity : f.max_rate_l_h;
      if (f.f0_l_h === 0 || !(t >= f.start_h && t < stop)) return 0;
      return Math.min(f.f0_l_h * Math.exp(Math.min(f.growth_per_h * (t - f.start_h), 700)), capRate);
    }
    if (f.profile === "sampled") {
      const th = f.t_h || [], rh = f.rates_l_h || [];
      if (!th.length || !rh.length) return 0;
      let idx = 0;
      for (let i = 0; i < th.length; i++) {
        if (th[i] <= t) idx = i;
        else break;
      }
      return Number.isFinite(rh[idx]) ? rh[idx] : 0;
    }
    return 0;
  }
  const feedAt = (p, t) => { const c = (cur().request?.candidates || []).find(c => c.label === p.label); return feedRate(c && c.feed, t); };
  const litres = (v, per) => !Number.isFinite(v) ? "—" : Math.abs(v) < 0.1 ? `${num(v * 1000)} mL${per}` : `${num(v)} L${per}`;
  function paint() {
    const cv = $("vessel3d"), p = sel();
    if (!cv || !isPredicted(p) || !Array.isArray(p.volume_l) || !p.volume_l.length) return;
    if (ti >= p.t.length) ti = p.t.length - 1;
    if (ti < 0) ti = 0;
    const css = getComputedStyle(document.documentElement), tok = n => css.getPropertyValue(n).trim(), dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const sh = shapeOf(p.vessel), top = sh.p.at(-1)[1], rMax = Math.max(...sh.p.map(q => q[0])), sc = Math.min((H - 36) / ((top + 0.16) * Math.cos(pitch) + 2 * rMax * Math.sin(pitch)), (W - 150) / (2 * rMax)), cx = W / 2 - 40, cy = H - 14 - sc * rMax * Math.sin(pitch), ca = Math.cos(yaw), sa = Math.sin(yaw), cb = Math.cos(pitch), sb = Math.sin(pitch);
    const P = (x, y, z) => { const x1 = x * ca + z * sa, z1 = -x * sa + z * ca; return [cx + sc * x1, cy - sc * (y * cb - z1 * sb), y * sb + z1 * cb]; };
    // A point at angle a is on the near side when sin(a - yaw) > 0 (it then projects lower on the canvas).
    const ring = (y, r, half, keep) => { if (!keep) g.beginPath(); for (let i = 0; i <= 48; i++) { const a = yaw + (half === "back" ? Math.PI : 0) + i / 48 * (half ? Math.PI : 2 * Math.PI), q = P(r * Math.cos(a), y, r * Math.sin(a)); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); } };
    const near = a => Math.sin(a - yaw) > 0;
    const seg = (a, b) => { g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); };
    const ys = [...new Set([...sh.p.map(q => q[1]), top * 0.5])].sort((a, b) => a - b), edge = tok("--edge-strong"), faint = tok("--edge"), model = tok("--series-model");
    const V = p.volume_l, vEnd = V.at(-1), frac = vEnd > 0 ? V[ti] / vEnd : 0, lvl = levelFor(sh, frac), xEnd = Math.max(...p.median.map(r => r[0])), xNow = Math.max(p.median[ti][0], 0), feed = feedAt(p, p.t[ti]);
    g.lineWidth = 1; g.strokeStyle = faint; for (const y of ys) { ring(y, radius(sh, y), "back"); g.stroke(); }                         // far side
    for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4; if (near(a)) continue; g.beginPath(); sh.p.forEach((q, i) => { const s = P(q[0] * Math.cos(a), q[1], q[0] * Math.sin(a)); i ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); }); g.stroke(); }
    g.fillStyle = model; g.globalAlpha = 0.1 + 0.45 * (xEnd > 0 ? xNow / xEnd : 0);                                                      // liquid: opacity is biomass
    g.beginPath(); const steps = 40; for (let i = 0; i <= steps; i++) { const y = i / steps * lvl, q = P(-radius(sh, y) * ca, y, -radius(sh, y) * sa); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); }   // silhouette: left edge up,
    for (let i = steps; i >= 0; i--) { const y = i / steps * lvl, q = P(radius(sh, y) * ca, y, radius(sh, y) * sa); g.lineTo(q[0], q[1]); } g.closePath();                                              // right edge down,
    ring(0, radius(sh, 0), null, true); ring(lvl, radius(sh, lvl), null, true); g.fill();                                                                                                                // base and surface: one fill, one opacity
    g.globalAlpha *= 0.5; ring(lvl, radius(sh, lvl)); g.fill(); g.globalAlpha = 1; g.strokeStyle = model; ring(lvl, radius(sh, lvl)); g.stroke();
    g.strokeStyle = edge;
    if (sh.stir) { seg(P(0, top + 0.08, 0), P(0, 0.2, 0)); const r = radius(sh, 0.2) * 0.55; for (let k = 0; k < 4; k++) { const a = k * Math.PI / 2; seg(P(0, 0.2, 0), P(r * Math.cos(a), 0.2, r * Math.sin(a))); } }
    const fr = radius(sh, top) * 0.6, port = [fr * Math.cos(2.2), fr * Math.sin(2.2)]; seg(P(port[0], top + 0.14, port[1]), P(port[0], top - 0.06, port[1]));   // feed tube
    if (feed > 0) { g.save(); g.strokeStyle = tok("--series-proposal"); g.setLineDash([3, 3]); seg(P(port[0], top - 0.06, port[1]), P(port[0], lvl, port[1])); g.restore(); }
    for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4; if (!near(a)) continue; g.beginPath(); sh.p.forEach((q, i) => { const s = P(q[0] * Math.cos(a), q[1], q[0] * Math.sin(a)); i ? g.lineTo(s[0], s[1]) : g.moveTo(s[0], s[1]); }); g.stroke(); }
    for (const y of ys) { ring(y, radius(sh, y), "front"); g.stroke(); } g.lineWidth = 1.5; ring(top, radius(sh, top)); g.stroke(); g.lineWidth = 1;
    const mk = levelFor(sh, 1), mr = radius(sh, mk), a = P(mr * ca, mk, mr * sa); g.save(); g.strokeStyle = tok("--series-reference"); g.setLineDash([4, 3]); ring(mk, mr, "front"); g.stroke(); seg(a, [a[0] + 14, a[1]]); g.restore();
    g.fillStyle = tok("--text-muted"); g.font = `${tok("--chart-label-size")} ${tok("--font-mono")}`; g.textBaseline = "middle"; g.fillText("end-of-run volume", Math.min(a[0] + 18, W - 112), a[1]);
    cv.setAttribute("aria-label", `Schematic ${sh.name} at ${p.t[ti].toFixed(1)} hours: liquid at ${Math.round(frac * 100)} percent of the end-of-run volume, feed ${feed > 0 ? "on" : "off"}. Drag or use arrow keys to turn.`);
    const b = k => { const j = CH[k][2]; return `<dd>${num(p.median[ti][j])} <span class="muted">[${num(p.lower[ti][j])}, ${num(p.upper[ti][j])}]</span></dd>`; };
    if ($("bioTv")) $("bioTv").textContent = `${p.t[ti].toFixed(1)} h`;
    if ($("bioT") && +$("bioT").value !== ti) $("bioT").value = ti;
    if ($("bioPlay")) $("bioPlay").textContent = timer ? "Pause" : ti >= p.t.length - 1 ? "Replay" : "Play";
    if ($("bioRead")) $("bioRead").innerHTML = `<dt>Volume</dt><dd>${litres(V[ti], "")}</dd><dt>Share of the end-of-run volume</dt><dd>${vEnd > 0 ? pct(frac) : "—"}</dd><dt>Feed rate</dt><dd>${feed > 0 ? litres(feed, "/h") : "off"}</dd><dt>Biomass (g/L)</dt>${b("X")}<dt>Substrate (g/L)</dt>${b("S")}<dt>Product (g/L)</dt>${b("P")}`;
  }
  const stop = () => { clearInterval(timer); timer = null; };
  const frame = () => { paint(); drawChart(); };
  function play() { const p = sel(); if (!isPredicted(p)) return; const n = p.t.length; if (timer) { stop(); return paint(); } if (ti >= n - 1) ti = 0; timer = setInterval(() => { ti = Math.min(ti + 1, n - 1); if (ti >= n - 1) stop(); frame(); }, 90); paint(); }
  document.addEventListener("pointerdown", e => { const cv = e.target.closest && e.target.closest("#vessel3d"); if (!cv) return; e.preventDefault(); const x0 = e.clientX, y0 = e.clientY, a0 = yaw, b0 = pitch;
    const move = ev => { yaw = a0 + (ev.clientX - x0) * 0.012; pitch = Math.max(0.05, Math.min(1.1, b0 + (ev.clientY - y0) * 0.008)); paint(); };
    const up = () => { removeEventListener("pointermove", move); removeEventListener("pointerup", up); }; addEventListener("pointermove", move); addEventListener("pointerup", up); });
  const vesselTab = p => `<div class="group"><div class="section">${esc(cap(vessel(p.vessel)))} · ${esc(p.label)}</div>
      <canvas class="vessel" id="vessel3d" role="img" tabindex="0" title="Drag or use arrow keys to turn the drawing"></canvas>
      <p class="note mb-3">Schematic of ${esc(shapeOf(p.vessel).name)}, not to scale.</p>
      <div class="field"><label for="bioT">Time in the run</label><span class="num" id="bioTv"></span><input id="bioT" type="range" min="0" max="${p.t.length - 1}" step="1" value="${ti}"></div>
      <p><button class="link" id="bioPlay" data-act="bioPlay">Play</button> <span class="muted">· drag or use arrow keys to turn it</span></p></div>
    <div class="group"><div class="section">Predicted at this time · ${level()}% model band in brackets</div><dl class="kv" id="bioRead"></dl></div>
    <div class="group"><p class="note">The outline is a schematic of the vessel type, not its geometry, and it is not to scale. Three things in it are the engine's numbers: the liquid level is the predicted volume as a share of the end-of-run volume (the dashed mark), the liquid gets denser as predicted biomass rises, and the dashed feed line shows when feed is on. The model has no mixing or oxygen term, so the stirrer is drawn still.</p></div>`;

  function feedRowsHtml(f) {
    if (!f) return `<dt>Feed</dt><dd>not stated</dd>`;
    if (f.profile === "none") return `<dt>Feed</dt><dd>none</dd>`;
    if (f.profile === "constant") {
      return `<dt>Feed rate</dt><dd>${litres(f.rate_l_h, "/h")}</dd>`
        + `<dt>Feed starts at</dt><dd><span class="num">${f.start_h}</span> h</dd>`
        + (f.stop_h != null ? `<dt>Feed stops at</dt><dd><span class="num">${f.stop_h}</span> h</dd>` : "");
    }
    if (f.profile === "exponential") {
      return `<dt>Feed</dt><dd>exponential</dd>`
        + `<dt>Start rate</dt><dd>${litres(f.f0_l_h, "/h")}</dd>`
        + `<dt>Growth rate</dt><dd><span class="num">${f.growth_per_h}</span> h⁻¹</dd>`
        + `<dt>Feed starts at</dt><dd><span class="num">${f.start_h}</span> h</dd>`
        + (f.stop_h != null ? `<dt>Feed stops at</dt><dd><span class="num">${f.stop_h}</span> h</dd>` : "")
        + (f.max_rate_l_h != null ? `<dt>Feed rate cap</dt><dd>${litres(f.max_rate_l_h, "/h")}</dd>` : "");
    }
    if (f.profile === "sampled") {
      const n = Array.isArray(f.t_h) ? f.t_h.length : 0;
      return `<dt>Feed</dt><dd>logged feed, <span class="num">${n}</span> ${n === 1 ? "sample" : "samples"}</dd>`;
    }
    return `<dt>Feed</dt><dd>${esc(f.profile)}</dd>`;
  }

  const heldOut = rows => `<dl class="kv">${rows.map(r => `<dt>${esc(r.run)}</dt><dd>${r.status === "predicted" ? `${num(r.final_product_observed)} / ${num(r.final_product_predicted)} · ${r.final_product_in_band ? "inside" : "outside"}` : "not judged"}</dd>`).join("")}</dl><p class="note">Final product in g/L: in the run / predicted without it, and whether the run's value is inside the band.</p>`;
  function goalBlock() {
    const req = cur().request || {}, r = rep(), tw = r.twin || {};
    const rRuns = r.runs || [], cands = req.candidates || [], predsAll = allPreds();
    const nRuns = rRuns.length, nPred = predsAll.filter(isPredicted).length, nUnj = predsAll.length - nPred;
    const runVessels = [...new Set(rRuns.map(q => q.vessel).filter(Boolean))].map(vessel);
    const allSim = rRuns.every(x => x.kind !== "measured"), kindText = allSim ? "simulated" : (rRuns.every(x => x.kind === "measured") ? "measured" : "measured and simulated");
    const vesselText = runVessels.length ? runVessels.join(" and ") : "unspecified vessels";
    const obsText = (r.model?.observation_names || ["X", "S", "P"]).map(k => OBS_NAMES[k] || k).join(", ");
    const pUnit = (r.model?.units && r.model.units.P) || "g/L";
    const candVessels = [...new Set(cands.map(c => c.vessel).filter(Boolean))].map(vessel).join(" and ");
    const v = r.validation;
    const valText = v && v.status === "measured"
      ? `${Math.round(v.band_hit_rate * 100)}% of ${v.n_points} held-out points in band`
      : "held-out check not run";
    const steps = [
      ["Past runs", `${nRuns} simulated`],
      ["Fit the model", tw.identifiability ? "1 parameter set" : "not stated"],
      ["Check on held-out runs", v && v.status === "measured" ? `${Math.round(v.band_hit_rate * 100)}% in band` : "not run"],
      ["Predict proposed runs", `${nPred} of ${predsAll.length}`],
      ["Choose and run in lab", "outside Kalos"]
    ];
    return `<div class="group"><div class="section">Goal</div>
      <p>${nRuns} past ${nRuns === 1 ? "run" : "runs"} (${esc(kindText)}) in ${esc(vesselText)} ${nRuns === 1 ? "was" : "were"} sent, each with ${esc(obsText)} measured over time. The question is which feed to use for the next run: ${cands.length} ${cands.length === 1 ? "feed is" : "feeds are"} proposed${candVessels ? ` (${esc(candVessels)})` : ""}. ${tw.can_predict ? `For each one the page gives the predicted final product (${esc(pUnit)}) with a ${level()}% model band (${nPred} predicted${nUnj ? `, ${nUnj} not judged` : ""}).` : `No proposed run was predicted: ${esc(reasonText(null))}.`}</p>
      <p class="muted">What it cannot tell you: the model has one set of growth parameters and no term for oxygen, mixing, shear, pH or temperature, so it knows nothing about the vessel itself. ${allSim ? "Every run here is simulated, not lab data. " : ""}The check on held-out runs (${esc(valText)}) is rough with ${nRuns} ${nRuns === 1 ? "run" : "runs"}.</p>
      <ol class="step-strip" aria-label="Bioprocess twin loop">${steps.map((s, idx) => `<li><span class="step-n">${idx + 1}.</span><span>${esc(s[0])}</span><span class="step-meta">${esc(s[1])}</span></li>`).join("")}</ol>
      <p class="note mt-2">The last step (choosing a feed and running it in a real vessel) happens outside Kalos; nothing here is lab-verified.</p></div>`;
  }
  function mapInspectorHtml() {
    const sw = curSweep();
    if (!sw) return `<div class="section">Map cell</div><p class="muted">The feed map was not generated for this dataset.</p>`;
    if (!mapCell) return `<div class="section">Map cell</div><p class="muted">Hover or focus a cell on the feed map to inspect its stored numbers.</p>`;
    const st = sweepStats(sw), { xs, ys, grid } = st, { i, j } = mapCell;
    const c = grid[j] && grid[j][i];
    if (!c) return `<div class="section">Map cell</div><p class="muted">No cell at this position.</p>`;
    const pUnit = (rep().model?.units && rep().model.units.P) || "g/L";
    const lvl = Math.round((sw.level || rep().model.level) * 100);
    const rateNote = ys[j] < 0.1 ? ` <span class="muted">(${exactFmt(Number((ys[j] * 1000).toPrecision(5)))} mL/h)</span>` : "";
    if (c.status !== "predicted" || !c.final_product) {
      return `<div class="section">Map cell · ${exactFmt(xs[i])} ${esc(sw.x.unit)}, ${exactFmt(ys[j])} ${esc(sw.y.unit)}</div>
        <span class="status neutral">Not judged</span>
        <dl class="kv mt-2"><dt>Feed start (${esc(sw.x.unit)})</dt><dd>${exactNum(xs[i])}</dd><dt>Feed rate (${esc(sw.y.unit)})</dt><dd>${exactNum(ys[j])}${rateNote}</dd></dl>
        <p class="note">${esc(c.reason || "Not judged by the engine.")}</p>
        <p class="note mt-2">Simulated model sweep, not lab data.</p>`;
    }
    const fp = c.final_product, w = fp.upper - fp.lower, ex = Array.isArray(c.extrapolation) ? c.extrapolation : [];
    const volNote = Number.isFinite(c.final_volume_l) && c.final_volume_l < 0.1 ? ` <span class="muted">(${exactFmt(Number((c.final_volume_l * 1000).toPrecision(5)))} mL)</span>` : "";
    return `<div class="section">Map cell · ${exactFmt(xs[i])} ${esc(sw.x.unit)}, ${exactFmt(ys[j])} ${esc(sw.y.unit)}</div>
      <dl class="kv">
        <dt>Feed start (${esc(sw.x.unit)})</dt><dd>${exactNum(xs[i])}</dd>
        <dt>Feed rate (${esc(sw.y.unit)})</dt><dd>${exactNum(ys[j])}${rateNote}</dd>
        <dt>Final product median (${esc(pUnit)})</dt><dd>${exactNum(fp.median)}</dd>
        <dt>${lvl}% model range (${esc(pUnit)})</dt><dd>${exactNum(fp.lower)} to ${exactNum(fp.upper)}</dd>
        <dt>Range width (${esc(pUnit)})</dt><dd>${exactNum(w)}</dd>
        <dt>Final volume (L)</dt><dd>${exactNum(c.final_volume_l)}${volNote}</dd>
      </dl>
      <span class="status ${ex.length ? "warning" : "neutral"}">${ex.length ? "Extrapolation" : "Inside fitted range"}</span>
      ${ex.length ? ex.map(n => `<p class="note mt-2">${esc(n)}</p>`).join("") : ""}
      <p class="note mt-2">Predicted by the fitted model from simulated runs; not lab data.</p>`;
  }
  function dataTab() {
    const r = rep(), req = cur().request || {}, tw = r.twin || {}, sw = curSweep();
    const rRuns = r.runs || [];
    const runRows = rRuns.map(q => `<tr>
      <td class="l">${esc(q.label || "not stated")}</td>
      <td class="l">${esc(q.kind || "not stated")}</td>
      <td class="l">${esc(q.vessel ? vessel(q.vessel) : "not stated")}</td>
      <td class="l">${esc(q.instrument || "not stated")}</td>
      <td class="num">${Number.isFinite(q.n_points) ? q.n_points : "not stated"}</td>
      <td class="num">${Number.isFinite(q.duration_h) ? exactFmt(q.duration_h) : "not stated"}</td>
      <td>${Number.isFinite(q.v0_l) ? litres(q.v0_l, "") : "not stated"}</td>
      <td>${Number.isFinite(q.peak_feed_l_h) ? litres(q.peak_feed_l_h, "/h") : "not stated"}</td>
    </tr>`).join("");
    const kinds = [...new Set([...(r.data_kinds || []), ...rRuns.map(q => q.kind).filter(Boolean)])];
    const explainKind = k => k === "synthetic_reference"
      ? "Simulated by a known model plus noise, so the true answer is known and it proves nothing about a real culture."
      : "Kind stated in the request; check source records before drawing conclusions.";
    const kindRows = [
      `<tr><td class="l">bioprocess-twin.json · <span class="mono">${esc(data.data || "not stated")}</span></td><td class="l">${String(data.data || "").includes("synthetic_reference") ? explainKind("synthetic_reference") : "not stated"}</td></tr>`,
      `<tr><td class="l">bioprocess-sweep.json · <span class="mono">${esc((sweep && sweep.data) || "not stated")}</span></td><td class="l">${sweep && String(sweep.data || "").includes("synthetic_reference") ? explainKind("synthetic_reference") : "Map file not loaded or field not stated."}</td></tr>`,
      ...kinds.map(k => `<tr><td class="l">Fitted run kind · <span class="mono">${esc(k)}</span></td><td class="l">${esc(explainKind(k))}</td></tr>`)
    ].join("");
    const fileRows = [
      `<tr><td class="l">Run, Vessel, Checks, Model, trajectories · <span class="mono">bioprocess-twin.json</span></td><td class="l mono">${esc(data.generated_by || "not stated")}</td></tr>`,
      `<tr><td class="l">Feed map (parameter sweep) · <span class="mono">bioprocess-sweep.json</span></td><td class="l mono">${esc((sweep && sw && sweep.generated_by) || "not generated")}</td></tr>`
    ].join("");
    const v = r.validation, sc = r.scale_up_check;
    const valStr = !v ? "not stated" : v.status === "measured"
      ? `Run: ${Math.round(v.band_hit_rate * 100)}% in band across ${v.n_points} points (${v.n_runs} runs)`
      : `Not run (${v.reason || "not stated"})`;
    const scStr = !sc ? "not stated" : sc.status === "measured"
      ? `Run: ${Math.round(sc.band_hit_rate * 100)}% in band across ${sc.n_points} points (${sc.n_runs_held_out} ${vessel(sc.held_out_vessel)} runs)`
      : `Not run (${sc.reason || "not stated"})`;
    const exNotes = allPreds().filter(q => Array.isArray(q.extrapolation) && q.extrapolation.length)
      .map(q => `${q.label}: ${q.extrapolation.join("; ")}`);
    const reqCols = req.runs && req.runs[0] ? Object.keys(req.runs[0]) : [];
    const reqSpec = reqCols.length
      ? `time (${reqCols.includes("t_h") ? "t_h" : "not stated"}), biomass (${reqCols.includes("biomass_g_l") ? "biomass_g_l" : "not stated"}), substrate (${reqCols.includes("substrate_g_l") ? "substrate_g_l" : "not stated"}), product (${reqCols.includes("product_g_l") ? "product_g_l" : "not stated"}), starting volume (${reqCols.includes("v0_l") ? "v0_l" : "not stated"}), and feed (${reqCols.includes("feed") ? "feed" : "not stated"})`
      : "not stated";
    return `<div class="group"><div class="section">Fitted runs</div>
        <div class="table-scroll"><table><thead><tr><th class="l">Run</th><th class="l">Kind</th><th class="l">Vessel</th><th class="l">Instrument</th><th>Samples</th><th>Duration (h)</th><th>Start vol</th><th>Peak feed</th></tr></thead><tbody>${runRows}</tbody></table></div></div>
      <div class="group"><div class="section">Kind of data</div>
        <div class="table-scroll wrap"><table><thead><tr><th class="l">Field & value</th><th class="l">Meaning</th></tr></thead><tbody>${kindRows}</tbody></table></div></div>
      <div class="group"><div class="section">Files and scripts</div>
        <div class="table-scroll wrap"><table><thead><tr><th class="l">View & file</th><th class="l">Written by (generated_by)</th></tr></thead><tbody>${fileRows}</tbody></table></div></div>
      <div class="group"><div class="section">What you can and cannot do with this</div>
        <div class="table-scroll wrap"><table><thead><tr><th class="l">Report field</th><th class="l">Observed value</th></tr></thead><tbody>
          <tr><td class="l mono">twin.wet_lab_verified</td><td class="l">${tw.wet_lab_verified === undefined || tw.wet_lab_verified === null ? "not stated" : String(tw.wet_lab_verified)}</td></tr>
          <tr><td class="l mono">twin.identifiability</td><td class="l">${esc(tw.identifiability || "not stated")}</td></tr>
          <tr><td class="l mono">validation</td><td class="l">${esc(valStr)}</td></tr>
          <tr><td class="l mono">scale_up_check</td><td class="l">${esc(scStr)}</td></tr>
          <tr><td class="l mono">extrapolation</td><td class="l">${exNotes.length ? esc(exNotes.join(" | ")) : "none on predicted candidates"}</td></tr>
        </tbody></table></div>
        <div class="table-scroll wrap"><table><thead><tr><th class="l">What you can do with this</th><th class="l">What you cannot do with this</th></tr></thead><tbody>
          <tr><td class="l">Inspect how the ODE twin fits these ${rRuns.length} simulated runs and check parameter identifiability.</td><td class="l">Treat any number here as wet-lab evidence (wet_lab_verified is ${tw.wet_lab_verified === undefined ? "not stated" : String(tw.wet_lab_verified)}).</td></tr>
          <tr><td class="l">Compare held-out band hit rates and see which proposed feeds stay inside the fitted range.</td><td class="l">Assume predictions hold outside fitted vessels, volumes, or feed rates flagged as extrapolation, or run schedules without manual setup.</td></tr>
        </tbody></table></div>
        <p class="note">What real data would need to look like to use the engine: each run needs ${esc(reqSpec)}.</p></div>`;
  }
  function inspector(t) {
    if (t === "About") return about();
    if (t === "View") return viewTab("");
    if (!data) return `<p class="muted">${failed ? "The twin data did not load." : "Loading."}</p>`;
    const mapHead = ch === "map" ? `<div id="mapCellInsp" class="group">${mapInspectorHtml()}</div>` : "";
    if (t === "Data") return `${mapHead}${dataTab()}`;
    const r = rep(), tw = r.twin;
    if (t === "Checks") {
      const v = r.validation, c = r.scale_up_check, poss = r.progression && r.progression.scale_up_check;
      return `${mapHead}<div class="group"><div class="section">Each run held out in turn</div>${v && v.status === "measured" ? `<p>${pct(v.band_hit_rate)} of the held-out values (three quantities at <span class="num">${v.n_points}</span> time points, over <span class="num">${v.n_runs}</span> runs) fell inside the ${level()}% model band.</p>${heldOut(v.per_run)}` : `<p>${esc(v ? v.reason : "Not run.")}</p>`}</div>
        <div class="group"><div class="section">From one vessel to the next</div>${c && c.status === "measured" ? `<p>${pct(c.band_hit_rate)} of the held-out values (<span class="num">${c.n_points}</span> time points, over <span class="num">${c.n_runs_held_out}</span> ${esc(vessel(c.held_out_vessel))} runs) fell inside the band. The fit used <span class="num">${c.n_runs_fitted}</span> runs from: ${esc(c.fitted_vessels.map(vessel).join(", "))}.</p>${heldOut(c.per_run)}
          <p class="note mt-2">The runs in the latest vessel were predicted from the earlier vessels only. These runs were simulated with the same kinetics in both vessels, so a low rate here is the band being too narrow after a small fit, not a scale effect.</p>`
          : `<span class="status neutral">Not judged</span><p class="mt-2">${esc(cap((c && c.reason) || (poss && poss.reason) || ""))}.</p><p class="note">To fix: ${esc((c && c.fix) || (poss && poss.fix) || "")}.</p>`}</div>
        <div class="group"><p class="note">With this few runs both rates are rough, and they say nothing about conditions unlike these runs. Everything here is simulated.</p></div>`;
    }
    if (t === "Model") return `${mapHead}<div class="group"><div class="section">Fit</div><dl class="kv"><dt>Runs fitted</dt><dd class="num">${r.runs.length}</dd><dt>Data</dt><dd>simulated</dd><dt>Parameters</dt><dd>${esc(tw.identifiability || "—")}</dd><dt>Fit error (normalised RMSE)</dt><dd>${num(tw.fit_nrmse)}</dd><dt>Feed concentration (g/L)</dt><dd class="num">${r.model.s_feed_g_l}</dd>
        ${Object.entries(tw.parameters || {}).map(([k, q]) => `<dt class="mono">${esc(k)}</dt><dd>${num(q.estimate)} <span class="muted">[${num(q.ci_lower)}, ${num(q.ci_upper)}]</span></dd>`).join("")}</dl>
        ${!tw.can_predict && (tw.reason || tw.identifiability_reason) ? `<p class="note mb-2">${esc(tw.reason || tw.identifiability_reason)}</p>` : ""}
        <p class="note">Fed-batch growth model, one set of parameters for every vessel, no oxygen or mixing term. Computed by the Python engine and saved with this page; nothing is refitted in the browser.</p></div>`;
    const p = sel();
    if (t === "Vessel") {
      if (!p) return `${mapHead}<div class="group"><p class="verdict">The engine did not predict the proposed runs.</p><p>${esc(reasonText(null))}</p>${fixText(null) ? `<p class="note mt-2">To fix: ${esc(fixText(null))}</p>` : ""}</div>`;
      if (!isPredicted(p) || !Array.isArray(p.volume_l) || !p.volume_l.length) {
        return `${mapHead}<div class="group"><p class="verdict">${esc(p.label)}</p><span class="status neutral">Not judged</span><p class="mt-2">${esc(reasonText(p))}</p>${fixText(p) ? `<p class="note mt-2">To fix: ${esc(fixText(p))}</p>` : ""}</div>`;
      }
      return `${mapHead}${vesselTab(p)}`;
    }
    const goal = goalBlock();
    if (!p) return `${mapHead}${goal}<div class="group"><p class="verdict">The engine did not predict the proposed runs.</p><p>${esc(reasonText(null))}</p>${fixText(null) ? `<p class="note mt-2">To fix: ${esc(fixText(null))}</p>` : ""}</div>`;
    // Run sheet: what to set up (from the request), what to expect (the engine's prediction), and how it reaches the instrument.
    const c = (cur().request?.candidates || []).find(q => q.label === p.label), f = c && c.feed, ins = p.instrument && r.instruments?.stated?.find(q => q.key === p.instrument);
    const setupGroup = c ? `<div class="group"><div class="section">Set up</div><dl class="kv"><dt>Vessel</dt><dd>${esc(vessel(p.vessel ?? c.vessel))}</dd><dt>Instrument</dt><dd>${ins ? esc(ins.label) : `<span class="muted">not named</span>`}</dd>
        <dt>Starting volume</dt><dd>${litres(c.v0_l, "")}</dd><dt>Starting biomass (g/L)</dt><dd class="num">${c.x0_g_l}</dd><dt>Starting substrate (g/L)</dt><dd class="num">${c.s0_g_l}</dd>
        <dt>Feed concentration (g/L)</dt><dd class="num">${r.model.s_feed_g_l}</dd>${feedRowsHtml(f)}<dt>Run length</dt><dd><span class="num">${c.duration_h}</span> h</dd>${Number.isFinite(p.final_volume_l) ? `<dt>Volume at the end</dt><dd>${litres(p.final_volume_l, "")}</dd>` : ""}</dl>
        <p class="note">These are the proposed run as it was sent to the engine.${Number.isFinite(p.final_volume_l) ? " The volume at the end is the starting volume plus the feed." : ""}</p></div>` : "";
    const instGroup = `<div class="group"><div class="section">Getting it onto the instrument</div>${ins ? `<dl class="kv"><dt>Software access</dt><dd>${esc(ins.software_access_label)}</dd><dt>Evidence on real hardware</dt><dd>${esc(ins.hardware_evidence_label)}</dd><dt>Device type</dt><dd>${esc(ins.device_type)}</dd></dl>
        <p>${esc(ins.handoff_note)}</p>${(ins.vessel_notes || []).map(n => `<p class="note mt-2">${esc(n)}</p>`).join("")}
        <p class="note mt-2">From the <a href="${esc(r.instruments.catalogue.url)}">${esc(r.instruments.catalogue.name)}</a> (${esc(r.instruments.catalogue.generated)}, ${esc(r.instruments.catalogue.license)}); <a href="${esc(ins.source_url)}">its source for this entry</a>. Kalos has not checked these claims and has no driver for any instrument.</p>`
        : `<p class="muted">No instrument is named for this run, so there is nothing to say about how it would be sent to one.</p>`}</div>`;
    if (!isPredicted(p)) {
      return `${mapHead}${goal}<div class="group"><p class="verdict">${esc(p.label)}</p><span class="status neutral">Not judged</span><p class="mt-2">${esc(reasonText(p))}</p>${fixText(p) ? `<p class="note mt-2">To fix: ${esc(fixText(p))}</p>` : ""}</div>${setupGroup}${instGroup}`;
    }
    const outList = Array.isArray(p.extrapolation) ? p.extrapolation : [], out = outList.length > 0;
    const band = k => { const q = p.final && p.final[k]; return q ? `<dd>${num(q.central)} <span class="muted">[${num(q.lower)}, ${num(q.upper)}]</span></dd>` : `<dd class="muted">not judged</dd>`; };
    const reqRuns = (cur().request && cur().request.runs) || [];
    const best = reqRuns.length ? reqRuns.map(q => [q.product_g_l.at(-1), q.label]).sort((a, b) => b[0] - a[0])[0] : null;
    const P = p.final.P;
    const versus = !best ? "" : P.lower > best[0] ? "The whole band is above it." : P.upper < best[0] ? "The whole band is below it." : "The band includes it, so the model does not separate the two.";
    return `${mapHead}${goal}<div class="group"><p class="verdict">${esc(p.label)}</p><p>Predicted final product ${num(P.central)} g/L, with a ${level()}% model band of ${num(P.lower)} to ${num(P.upper)}.</p>
        ${best ? `<p class="note mt-2 mb-2">The highest last-sample product among the ${r.runs.length} fitted runs is ${num(best[0])} g/L (${esc(best[1])}). ${versus}</p>` : ""}
        <span class="status ${out ? "warning" : "neutral"}">${out ? "Outside what was fitted" : "Inside the fitted range"}</span>
        ${out ? outList.map(n => `<p class="note mt-2">${esc(cap(n))}.</p>`).join("") : ""}</div>
      ${setupGroup}
      <div class="group"><div class="section">Expect at the end · ${level()}% model band in brackets</div><dl class="kv"><dt>Product (g/L)</dt>${band("P")}<dt>Biomass (g/L)</dt>${band("X")}<dt>Substrate (g/L)</dt>${band("S")}</dl>
        <p class="note">Predicted, not measured. The band covers parameter uncertainty and measurement noise only; how often it held on held-out runs is under Checks. The vessel and the instrument do not change these numbers.</p></div>
      ${instGroup}`;
  }
  function standing(s) { if (!s.modelled) return ["Not modelled: no clinical claim", ""]; if (s.n_runs > 0) return ["Fitted", ""]; return s.proposed.length ? ["No fitted run here", "warning"] : ["No runs", ""]; }
  function table() {
    if (!data) return { title: "Vessel progression", cols: [], html: "", csv: [], empty: failed ? "The twin data did not load." : "Loading." };
    const st = rep().progression.stages, vol = s => s.v0_l_min == null ? null : s.v0_l_min === s.v0_l_max ? [s.v0_l_min] : [s.v0_l_min, s.v0_l_max];
    return { title: `Vessel progression · earliest stage first · ${st.length} stages`, cols: ["step", ["stage", "l"], "runs fitted", "starting volume (L)", "proposed runs", ["what the twin has", "l"], ["proposed run names", "l"]],
      csv: st.map((s, i) => [i + 1, cap(s.label), s.modelled ? s.n_runs : "", (vol(s) || []).join(" to "), s.modelled ? s.proposed.length : "", standing(s)[0], s.proposed.join("; ")]),
      html: st.map((s, i) => { const [word, tone] = standing(s), v = vol(s);
        return `<tr><td class="num">${i + 1}</td><td class="l">${esc(cap(s.label))}</td><td class="num">${s.modelled ? s.n_runs : "n/a"}</td><td>${v ? v.map(num).join(" to ") : `<span class="num muted">n/a</span>`}</td><td class="num">${s.modelled ? s.proposed.length : "n/a"}</td><td class="l">${tone ? `<span class="status ${tone}">${word}</span>` : `<span class="${s.n_runs > 0 ? "" : "muted"}">${word}</span>`}</td><td class="l muted">${esc(s.proposed.join("; "))}</td></tr>`; }).join("") };
  }
  function setMapCell(i, j, moveFocus) {
    const sw = curSweep();
    if (!sw) return;
    const nx = (sw.x?.values || []).length, ny = (sw.y?.values || []).length;
    if (!nx || !ny) return;
    const ni = Math.max(0, Math.min(nx - 1, i)), nj = Math.max(0, Math.min(ny - 1, j));
    mapCell = { i: ni, j: nj };
    const work = $("work");
    if (work) {
      work.querySelectorAll("[data-ci][data-cj]").forEach(el => {
        const hit = +el.dataset.ci === ni && +el.dataset.cj === nj;
        el.setAttribute("tabindex", hit ? "0" : "-1");
        el.classList.toggle(el.tagName.toLowerCase() === "tr" ? "hot" : "active", hit);
        if (hit && moveFocus && typeof el.focus === "function") el.focus();
      });
    }
    const box = $("mapCellInsp");
    if (box) box.innerHTML = mapInspectorHtml();
  }
  function moveMapCell(key) {
    const sw = curSweep();
    if (!sw) return;
    const nx = (sw.x?.values || []).length, curC = mapCell || { i: 0, j: 0 };
    if (key === "ArrowLeft") setMapCell(curC.i - 1, curC.j, true);
    else if (key === "ArrowRight") setMapCell(curC.i + 1, curC.j, true);
    else if (key === "ArrowUp") setMapCell(curC.i, curC.j + 1, true);
    else if (key === "ArrowDown") setMapCell(curC.i, curC.j - 1, true);
    else if (key === "Home") setMapCell(0, curC.j, true);
    else if (key === "End") setMapCell(nx - 1, curC.j, true);
  }
  return { tabs: ["Run", "Vessel", "Checks", "Model", "Data", "View", "About"], title: "Bioprocess twin", sideTitle: "Runs", chart, inspector, table, minBottom: 282, // all seven stages visible without scrolling
    after: () => { if (tab.bio === "Vessel") paint(); else stop(); }, play, stop, setTime: i => { stop(); ti = i; frame(); },
    turn: (dy, dp) => { yaw += dy; pitch = Math.max(0.05, Math.min(1.1, pitch + dp)); paint(); },
    subtitle: () => data ? `${cur().label} · fed-batch model fitted to ${rep().runs.length} runs · output of the Python engine` : failed ? "data not loaded" : "loading",
    list: () => !data ? [] : [{ head: "Fitted runs" }, ...data.datasets.map((d, i) => ({ id: "d:" + i, label: d.label, meta: `${d.report.runs.length} runs`, cur: i === ds })),
      { head: "Proposed runs" }, ...allPreds().map(p => ({ id: "r:" + p.label, label: p.label, meta: p.status === "predicted" && p.final && p.final.P && Number.isFinite(p.final.P.central) ? `${p.final.P.central.toFixed(1)} g/L` : "not judged", cur: p === sel() }))],
    pick: id => { stop(); ti = 0; if (id.startsWith("d:")) { ds = +id.slice(2); run = null; mapCell = null; } else run = id.slice(2); },
    get actions() { if (innerWidth < 760) return `<select class="auto" id="bioCh" aria-label="Workspace view">${Object.entries(MODES).map(([k, v]) => `<option value="${k}" ${k === ch ? "selected" : ""}>${v}</option>`).join("")}</select>`;
      return Object.entries(MODES).map(([k, v]) => `<button class="btn" data-act="bioCh" data-ch="${k}" aria-pressed="${k === ch}">${v}</button>`).join(""); },
    setCh: k => { ch = k; }, setMapMode: m => { mapMode = m; }, toggleMapTable: () => { mapAsTable = !mapAsTable; },
    setMapCell, moveMapCell, isMap: () => ch === "map" };
})();

/* ---------- 4. Benchmarks: figures the Pages build copied from benchmarks/results/ ---------- */
const BM = (() => {
  let figs = null, cur = null;
  fetch("figures.json").then(r => r.ok ? r.json() : []).then(l => { figs = Array.isArray(l) ? l : []; cur = figs[0] || null; if (S.view === "bench") render(); }).catch(() => { figs = []; if (S.view === "bench") render(); });
  const name = f => f.replace(/^figures\//, "").replace(/\.png$/, "");
  return { tabs: ["Figure", "About"], title: "Benchmarks", subtitle: () => figs === null ? "loading" : `${figs.length} figure${figs.length === 1 ? "" : "s"} from the repository's benchmark suite`, sideTitle: "Figures", noBottom: true,
    list: () => (figs || []).map(f => ({ id: f, label: name(f), meta: "", cur: f === cur })), pick: id => { cur = id; }, actions: "",
    chart: () => figs === null ? `<div class="empty"><span>Loading figures…</span></div>` : cur ? `<div class="figure"><img src="${esc(cur)}" alt="${esc(name(cur))}"></div>`
      : `<div class="empty"><strong>No benchmark figures in this build</strong><span>Figures appear here once the suite's results are committed.</span><a href="${REPO}/blob/feat/kalos-2.0/docs/benchmark_results.md">Read the results document</a></div>`,
    inspector: t => t === "About" ? about() : `<div class="group"><div class="section">Selected figure</div><p class="mono break">${cur ? esc(name(cur)) : "—"}</p></div>
      <div class="group"><div class="section">Sources</div><p><a href="${REPO}/blob/feat/kalos-2.0/docs/benchmark_results.md">Results, including losses</a></p><p><a href="${REPO}/blob/feat/kalos-2.0/docs/benchmark_methodology.md">Methodology and fairness contract</a></p><p><a href="${REPO}/tree/feat/kalos-2.0/benchmarks/results">Raw results</a></p></div>
      <div class="group"><div class="section">Reproduce</div><pre class="cmd">python -m kalos.bench.suite run --tier main\npython -m kalos.bench.suite report --tier main</pre></div>`,
    table: () => ({ title: "", cols: [], html: "", csv: [] }) };
})();

let legH = 20; const plotH = el => el.clientHeight - legH; // the legend sits above the plot, in flow; drawChart measures it
const VIEWS = { optimize: BO, twin: TW, bio: BIO, bench: BM };
// The Explorer lives in explorer/view.js; it is added below, once the shell helpers it needs exist.
const viewTab = extra => `<div class="group"><div class="section">Display</div>${extra}<div class="field"><label for="prec">Decimal places</label><span></span><select id="prec">${[2, 3, 4, 5, 6].map(n => `<option ${n === S.precision ? "selected" : ""}>${n}</option>`).join("")}</select></div>
  <p class="note">Click any number to copy it at full precision.</p></div>
  <div class="group"><div class="section">Shortcuts</div><dl class="kv"><dt>Command palette</dt><dd><kbd>Ctrl/⌘ K</kbd></dd><dt>Measure proposal</dt><dd><kbd>N</kbd></dd><dt>Calibrate</dt><dd><kbd>C</kbd></dd><dt>Sidebar, inspector, history</dt><dd><kbd>[</kbd> <kbd>]</kbd> <kbd>\\</kbd></dd><dt>Workspaces</dt><dd><kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> <kbd>4</kbd> <kbd>5</kbd></dd></dl></div>`;
const about = () => `<div class="group"><p>This page is a static demonstration on synthetic data. Optimize and Digital twin are small JavaScript re-implementations that run in your browser; they are not the Python engine. Bioprocess twin shows output the Python engine computed for three simulated requests and saved with this page (<a href="${REPO}/blob/feat/kalos-2.0/scripts/export_site_twin.py">export_site_twin.py</a>); nothing is refitted in the browser. Instrument facts on its run sheet are copied from a public catalogue and were not checked by Kalos. Nothing here was measured in a lab or on physical hardware.</p></div>
  <div class="group"><div class="section">The real thing</div><p><a href="${REPO}">kalos-engine</a>: the optimization, reliability and digital-twin code, with benchmarks.</p><p><a href="https://github.com/itsbrendandang/kalos-web">kalos-web</a>: the scientist-facing workbench (a server application, not hosted here).</p></div>
  <div class="group"><div class="section">Python API</div><pre class="cmd">from kalos.optimization import Campaign, SearchSpace, Objective\n\nspace = SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)})\ncampaign = Campaign(search_space=space, objective=Objective.minimize("trajectory_error"), strategy="auto", seed=42)\ncampaign.add_observations(data)\nrecommendations = campaign.recommend(batch_size=4)\nreport = campaign.evaluate()</pre></div>`;

/* ---------- shell ---------- */
let sayTimer; function say(msg) { $("live").textContent = msg; clearTimeout(sayTimer); sayTimer = setTimeout(() => { $("live").textContent = ""; }, 4000); }
function applyLayout() { const a = $("app"); a.dataset.side = S.side; a.dataset.insp = S.insp; a.dataset.bottom = S.bottom;
  a.style.setProperty("--side-w", S.side === "off" ? "0px" : S.sideW + "px"); a.style.setProperty("--insp-w", S.insp === "off" ? "0px" : S.inspW + "px"); a.style.setProperty("--bottom-h", Math.max(S.bottomH, VIEWS[S.view].minBottom || 0) + "px"); }
function drawChart() {
  const v = VIEWS[S.view], w = $("work");
  w.innerHTML = `<div class="chart" id="chart"></div>`;
  const c = $("chart");
  legH = 20;
  c.innerHTML = v.chart(c);
  const chromeH = [...c.children].reduce((s, el) => {
    const tag = el.tagName.toLowerCase();
    return tag === "svg" || el.classList.contains("hm-table-wrap") ? s : s + (el.offsetHeight || 0) + 4;
  }, 0);
  if (chromeH && chromeH !== legH) { legH = chromeH; c.innerHTML = v.chart(c); }
  const svg = c.querySelector("svg[height]");
  if (svg && +svg.getAttribute("height") > Math.max(0, c.clientHeight - legH)) c.classList.add("scroll-y");
  if (v.mount) v.mount(c); // a view with a persistent canvas re-attaches it here
}
function focusKey() {
  const a = document.activeElement;
  if (!a || a === document.body || a === document.documentElement) return null;
  if (a.id) return { id: a.id };
  if (a.dataset) {
    if (a.dataset.tab !== undefined) return { tab: a.dataset.tab };
    if (a.dataset.pick !== undefined) return { pick: a.dataset.pick };
    if (a.dataset.act !== undefined) return { act: a.dataset.act, ch: a.dataset.ch, j: a.dataset.j, mode: a.dataset.mode };
    if (a.dataset.ci !== undefined && a.dataset.cj !== undefined) return { ci: a.dataset.ci, cj: a.dataset.cj };
    if (a.dataset.view !== undefined) return { view: a.dataset.view };
    if (a.dataset.copy !== undefined) return { copy: a.dataset.copy };
  }
  return null;
}
function restoreFocus(key) {
  if (!key) return;
  let el = null;
  if (key.id) el = $(key.id);
  else if (key.tab !== undefined) el = [...$("tabs").querySelectorAll("[data-tab]")].find(b => b.dataset.tab === key.tab) || null;
  else if (key.pick !== undefined) {
    if (S.side !== "off") el = [...$("sideList").querySelectorAll("[data-pick]")].find(b => b.dataset.pick === key.pick) || null;
    else el = document.querySelector('[data-act="side"]');
  } else if (key.act !== undefined) {
    el = [...document.querySelectorAll("[data-act]")].find(b => b.dataset.act === key.act && (key.ch === undefined || b.dataset.ch === key.ch) && (key.j === undefined || b.dataset.j === key.j) && (key.mode === undefined || b.dataset.mode === key.mode)) || null;
  } else if (key.ci !== undefined && key.cj !== undefined) {
    el = document.querySelector(`[data-ci="${key.ci}"][data-cj="${key.cj}"]`) || null;
  } else if (key.view !== undefined) {
    el = [...document.querySelectorAll(".rail [data-view]")].find(b => b.dataset.view === key.view) || null;
  } else if (key.copy !== undefined) {
    el = [...document.querySelectorAll("[data-copy]")].find(b => b.dataset.copy === key.copy) || null;
  }
  if (el && typeof el.focus === "function") el.focus();
}
function render(fkOverride) {
  const fk = fkOverride || focusKey();
  const v = VIEWS[S.view]; applyLayout();
  document.querySelectorAll(".rail [data-view]").forEach(b => b.toggleAttribute("aria-current", false) || (b.dataset.view === S.view && b.setAttribute("aria-current", "page")));
  $("title").textContent = v.title; $("subtitle").textContent = v.subtitle(); $("actions").innerHTML = v.actions; $("sideTitle").textContent = v.sideTitle;
  const items = v.list().filter(i => i.head || i.keep || i.label.toLowerCase().includes(filter));
  $("sideList").innerHTML = items.some(i => !i.head) ? items.map(i => i.head ? `<li class="section head">${esc(i.head)}</li>` : `<li><button data-pick="${esc(i.id)}" ${i.cur ? 'aria-current="true"' : ""}><span>${esc(i.label)}</span><span class="muted">${esc(i.meta)}</span></button></li>`).join("") : `<li class="pad muted">${$("filter").value ? "Nothing matches." : "Nothing here yet."}</li>`;
  const t = v.tabs.includes(tab[S.view]) ? tab[S.view] : v.tabs[0];
  $("tabs").innerHTML = v.tabs.map(n => `<button role="tab" aria-selected="${n === t}" tabindex="${n === t ? 0 : -1}" data-tab="${n}">${n}</button>`).join("");
  $("inspBody").innerHTML = v.inspector(t);
  const tb = v.table(); $("bottom").hidden = !!v.noBottom; $("synth").hidden = !!v.noBottom; $("tableTitle").textContent = tb.title;
  $("tableWrap").innerHTML = tb.html ? `<table><thead><tr>${tb.cols.map(c => Array.isArray(c) ? `<th class="${c[1]}">${c[0]}</th>` : `<th>${c}</th>`).join("")}</tr></thead><tbody>${tb.html}</tbody></table>` : `<p class="pad muted">${tb.empty || ""}</p>`;
  drawChart();
  if (v.after) v.after();
  restoreFocus(fk);
}
function setHot(i) { if (hot === i) return; hot = i; if (S.view !== "optimize") return; drawChart(); document.querySelectorAll("#tableWrap tr[data-i]").forEach(r => r.classList.toggle("hot", +r.dataset.i === hot)); }
function setTheme(t) { S.theme = t; save(); document.documentElement.classList.toggle("dark", t === "dark" || (t === "system" && matchMedia("(prefers-color-scheme: dark)").matches)); EX.theme(); say(`Theme: ${t}`); }
function downloadCsv() { const tb = VIEWS[S.view].table(); if (!tb.csv.length) { say("Nothing to download yet"); return; }
  const cell = v => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v; // labels can contain commas
  const text = tb.csvText ? tb.csvText() : [tb.cols.map(c => Array.isArray(c) ? c[0] : c).join(","), ...tb.csv.map(r => r.map(cell).join(","))].join("\n");
  const blob = new Blob([text], { type: "text/csv" }), a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = tb.csvName || `kalos-demo-${S.view}.csv`; a.click(); URL.revokeObjectURL(a.href); say("CSV downloaded"); }
const toggle = k => { S[k] = S[k] === "off" ? "on" : "off"; if (narrow() && S[k] === "on") S[k === "side" ? "insp" : "side"] = k === "bottom" ? S[k === "side" ? "insp" : "side"] : "off"; if (!narrow()) save(); render(); };
const go = v => { BIO.stop(); S.view = v; hot = null; filter = ""; $("filter").value = ""; save(); render(); };
const EX = KalosExplorerView({ $, S, esc, num, exactNum, say, render: fk => render(fk), REPO, viewTab, about, filterText: () => filter, setTab: t => { tab.ex = t; } });
VIEWS.ex = EX;

const COMMANDS = [
  ["Go to Optimize", "1", () => go("optimize")], ["Go to Digital twin", "2", () => go("twin")], ["Go to Bioprocess twin", "3", () => go("bio")], ["Go to Benchmarks", "4", () => go("bench")], ["Go to Explorer", "5", () => go("ex")],
  ["Measure proposal", "N", () => { go("optimize"); BO.measure(1); }], ["Run 10 proposals", "", () => { go("optimize"); BO.measure(10); }], ["Calibrate oscillator", "C", () => { go("twin"); TW.calibrate(); }],
  ["Toggle sidebar", "[", () => toggle("side")], ["Toggle inspector", "]", () => toggle("insp")], ["Toggle history panel", "\\", () => toggle("bottom")],
  ["Download history as CSV", "", downloadCsv], ["Theme: light", "", () => setTheme("light")], ["Theme: dark", "", () => setTheme("dark")], ["Theme: follow system", "", () => setTheme("system")],
];
let palSel = 0, palItems = [], palOpener = null;
function drawPalette() { const q = $("paletteInput").value.toLowerCase(); palItems = COMMANDS.filter(c => c[0].toLowerCase().includes(q)); palSel = Math.min(palSel, Math.max(palItems.length - 1, 0));
  $("paletteList").innerHTML = palItems.map((c, i) => `<li role="option" aria-selected="${i === palSel}" data-cmd="${i}"><span>${c[0]}</span>${c[1] ? `<kbd>${c[1]}</kbd>` : ""}</li>`).join("") || `<li class="muted">No command matches.</li>`; }
function openPalette(open) {
  const pal = $("palette");
  if (open) {
    if (pal.hidden) palOpener = document.activeElement;
    pal.hidden = false; $("paletteInput").value = ""; palSel = 0; drawPalette(); $("paletteInput").focus();
  } else {
    pal.hidden = true;
    const ret = palOpener; palOpener = null;
    if (ret && ret.isConnected && typeof ret.focus === "function") ret.focus();
  }
}
const runCmd = i => { const c = palItems[i]; openPalette(false); if (c) c[2](); };

document.addEventListener("click", e => {
  const cellEl = e.target.closest && e.target.closest("[data-ci][data-cj]");
  if (cellEl && S.view === "bio" && !e.target.closest("[data-copy]")) {
    BIO.setMapCell(+cellEl.dataset.ci, +cellEl.dataset.cj, false);
    return;
  }
  const el = e.target.closest("[data-view],[data-act],[data-pick],[data-tab],[data-copy],[data-cmd]"); if (!el) { if (e.target === $("palette")) openPalette(false); return; }
  if (el.dataset.view) return go(el.dataset.view);
  if (el.dataset.pick !== undefined) { VIEWS[S.view].pick(el.dataset.pick); hot = null; if (narrow()) S.side = "off"; return render(); }
  if (el.dataset.tab) { tab[S.view] = el.dataset.tab; return render(); }
  if (el.dataset.cmd !== undefined) return runCmd(+el.dataset.cmd);
  if (el.dataset.copy !== undefined && !el.dataset.act) { const v = el.dataset.copy; (navigator.clipboard ? navigator.clipboard.writeText(v) : Promise.reject()).then(() => say(`Copied ${v}`), () => say(`Copy failed; value is ${v}`)); return; }
  if (el.dataset.act && el.dataset.act.startsWith("ex")) { if (S.view === "ex" && !el.disabled && EX.act(el.dataset)) render(); return; }
  switch (el.dataset.act) {
    case "measure": return BO.measure(1); case "run10": return BO.measure(10); case "calibrate": return TW.calibrate();
    case "resetProblem": BO.reset(); say("Function restarted"); return render();
    case "reveal": TW.get().revealed = true; return render();
    case "bioCh": BIO.setCh(el.dataset.ch); return render();
    case "mapMode": BIO.setMapMode(el.dataset.mode); return render();
    case "mapTable": BIO.toggleMapTable(); return render();
    case "bioPlay": return BIO.play();
    case "iter": { const s = TW.get(), l = s.log[+el.dataset.j]; s.c = l.c; s.k = l.k; say(`Loaded step ${l.start}.${l.iter}`); return render(); }
    case "side": case "insp": case "bottom": return toggle(el.dataset.act);
    case "closeDrawers": S.side = "off"; S.insp = "off"; return render();
    case "theme": return setTheme(document.documentElement.classList.contains("dark") ? "light" : "dark");
    case "palette": return openPalette(true); case "csv": return downloadCsv();
  }
});
document.addEventListener("input", e => { const t = e.target;
  if (t.id === "filter") { filter = t.value.toLowerCase(); render(); t.focus(); }
  else if (t.id === "noise") { BO.reset(+t.value); render(); $("noise").focus(); }
  else if (t.id === "twC" || t.id === "twK") { const s = TW.get(); s[t.id === "twC" ? "c" : "k"] = +t.value; t.previousElementSibling.textContent = (+t.value).toFixed(t.id === "twC" ? 3 : 2); drawChart(); $("tableWrap").scrollTop = 0; }
  else if (t.id === "bioCh") { BIO.setCh(t.value); render(); }
  else if (t.id === "bioT") BIO.setTime(+t.value);
  else if (t.id === "prec") { S.precision = +t.value; save(); render(); }
  else if (t.id === "truth") { S.truth = t.checked; save(); render(); }
  else if (t.id === "paletteInput") { palSel = 0; drawPalette(); }
  else if (t.dataset.ex && S.view === "ex") EX.input(t); });
document.addEventListener("mouseover", e => {
  if (S.view === "bio" && BIO.isMap()) {
    const cellEl = e.target.closest && e.target.closest("[data-ci][data-cj]");
    if (cellEl) BIO.setMapCell(+cellEl.dataset.ci, +cellEl.dataset.cj, false);
    return;
  }
  if (S.view !== "optimize") return; const el = e.target.closest && e.target.closest("[data-i]"); setHot(el ? +el.dataset.i : null);
});
document.addEventListener("focusin", e => {
  if (!$("palette").hidden && !$("palette").contains(e.target)) $("paletteInput").focus();
  if (S.view === "bio" && BIO.isMap()) {
    const cellEl = e.target.closest && e.target.closest("[data-ci][data-cj]");
    if (cellEl) BIO.setMapCell(+cellEl.dataset.ci, +cellEl.dataset.cj, false);
  }
});
document.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); return openPalette($("palette").hidden); }
  if (!$("palette").hidden) {
    if (e.key === "Escape") { e.preventDefault(); openPalette(false); }
    else if (e.key === "Tab") {
      e.preventDefault();
      const focusables = [...$("palette").querySelectorAll('input:not([disabled]), button:not([disabled]), [href], [tabindex]:not([tabindex="-1"])')];
      if (focusables.length) { const i = focusables.indexOf(document.activeElement); focusables[i < 0 ? 0 : (i + (e.shiftKey ? -1 : 1) + focusables.length) % focusables.length].focus(); }
    }
    else if (e.key === "ArrowDown") { palSel = Math.min(palSel + 1, palItems.length - 1); drawPalette(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { palSel = Math.max(palSel - 1, 0); drawPalette(); e.preventDefault(); }
    else if (e.key === "Enter") { e.preventDefault(); runCmd(palSel); }
    return;
  }
  const tabBtn = e.target.closest && e.target.closest('#tabs [role="tab"]');
  if (tabBtn && ["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) {
    e.preventDefault();
    const btns = [...$("tabs").querySelectorAll('[role="tab"]')];
    const i = btns.indexOf(tabBtn);
    const ni = e.key === "Home" ? 0 : e.key === "End" ? btns.length - 1 : (i + (e.key === "ArrowRight" ? 1 : -1) + btns.length) % btns.length;
    const nextName = btns[ni] && btns[ni].dataset.tab;
    if (nextName) { tab[S.view] = nextName; render({ tab: nextName }); }
    return;
  }
  if (e.target.id === "vessel3d" && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
    e.preventDefault();
    BIO.turn(e.key === "ArrowLeft" ? -0.15 : e.key === "ArrowRight" ? 0.15 : 0, e.key === "ArrowUp" ? -0.08 : e.key === "ArrowDown" ? 0.08 : 0);
    return;
  }
  const mapCellEl = e.target.closest && e.target.closest("[data-ci][data-cj]");
  if (mapCellEl && S.view === "bio" && BIO.isMap() && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) {
    e.preventDefault();
    BIO.moveMapCell(e.key);
    return;
  }
  if ((e.key === "Enter" || e.key === " ") && e.target.matches && e.target.matches('tr[data-act], span[data-copy], .hm-prop-g')) {
    e.preventDefault();
    if (e.target.matches(".hm-prop-g")) { BIO.pick(e.target.dataset.pick); render(); return; }
    e.target.click();
    return;
  }
  if (e.target.matches("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "1") go("optimize"); else if (k === "2") go("twin"); else if (k === "3") go("bio"); else if (k === "4") go("bench"); else if (k === "5") go("ex");
  else if (k === "n" && S.view === "optimize") BO.measure(1); else if (k === "c" && S.view === "twin") TW.calibrate();
  else if (k === "[") toggle("side"); else if (k === "]") toggle("insp"); else if (k === "\\") toggle("bottom"); else if (k === "escape" && narrow()) { S.side = "off"; S.insp = "off"; render(); }
});
// Resizable panels; sizes persist.
document.addEventListener("pointerdown", e => { const h = e.target.closest(".resize"); if (!h) return; e.preventDefault(); h.classList.add("drag"); const k = h.dataset.resize, x0 = e.clientX, y0 = e.clientY, w0 = { side: S.sideW, insp: S.inspW, bottom: S.bottomH }[k];
  const move = ev => { if (k === "side") S.sideW = Math.max(180, Math.min(360, w0 + ev.clientX - x0)); else if (k === "insp") S.inspW = Math.max(260, Math.min(480, w0 - (ev.clientX - x0))); else S.bottomH = Math.max(90, Math.min(innerHeight * 0.6, w0 - (ev.clientY - y0))); applyLayout(); drawChart(); };
  const up = () => { h.classList.remove("drag"); removeEventListener("pointermove", move); removeEventListener("pointerup", up); save(); }; addEventListener("pointermove", move); addEventListener("pointerup", up); });
new ResizeObserver(() => drawChart()).observe($("work"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => setTheme(S.theme));
render();
addEventListener("load", render); // sizes are final once styles and fonts have loaded
