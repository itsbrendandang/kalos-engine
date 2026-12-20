/* Explorer workspace: a point map of one campaign's design space, drawn from explorer.json
   (computed by the Python engine in scripts/export_site_explorer.py; nothing is fitted here).
   Loaded before app.js; app.js calls KalosExplorerView(env) and adds the result to VIEWS.
   The map interaction was inspired by Cellplume, a single-cell viewer; no code or data from it is used. */
function KalosExplorerView(env) {
  "use strict";
  const { $, S, esc, num, exactNum, say, render, REPO, viewTab, about, filterText } = env;
  const L = KalosExplorer;
  const TABS = ["Selection", "Point", "Trust", "View", "About"];
  const PALETTE = ["--info", "--warning", "--success", "--danger", "--neutral", "--brand"];
  const KIND_TOKEN = { measured: "--series-measured", proposed: "--series-proposal", candidate: "--info", not_run: "--edge-strong" };
  const KIND_SIZE = { measured: 2.6, proposed: 2.6, candidate: 1 };
  const POINT_PX = { s: 2, m: 3.5, l: 5.5 }, RUN_TOKEN = { measured: "--series-measured", proposed: "--series-proposal" };
  const NULL_TOKEN = "--edge-strong";
  const TABLE_LIMIT = 200;

  let data = null, failed = null, started = false, dsId = null;
  const state = {}; // per-campaign view state, keyed by dataset id
  const views = { a: null, b: null }; // {host, plume, loaded, renderer}

  /* ---------- data ---------- */
  function load() {
    if (started) return; started = true;
    fetch("explorer.json").then(r => { if (!r.ok) throw new Error(`explorer.json: HTTP ${r.status}`); return r.json(); })
      .then(j => { if (j.schema !== 1 || !Array.isArray(j.datasets) || !j.datasets.length) throw new Error("explorer.json has a schema this page does not read"); data = j; dsId = j.datasets[0].id; if (S.view === "ex") render(); })
      .catch(e => { failed = String(e && e.message || e); if (S.view === "ex") render(); });
  }
  const ds = () => data && data.datasets.find(d => d.id === dsId);
  const field = (d, k) => d.fields.find(f => f.key === k);
  const group = (d, k) => d.groups.find(g => g.key === k);
  const settings = d => d.fields.filter(f => f.source === "setting");
  function st(d) {
    if (!state[d.id]) {
      const pm = field(d, "pred_mean"), has = pm.n_finite > 0, ord = L.drawOrder(group(d, "kind"), d.n);
      // Start on the settings that, one at a time, explain most of the spread in the predicted value
      // (a display choice only). With no prediction the settings keep their given order.
      const rank = L.rankSettings(settings(d), has ? pm.values : []), sk = rank.map(r => r.key);
      state[d.id] = { mode: "2d", map: "settings", axes: [sk[0], sk[1], sk[2] || sk[0]], ranked: has && rank[0].eta2 != null ? rank : null,
        colorA: has ? "field:pred_mean" : "group:kind", colorB: has ? "field:pred_std" : "field:nearest_measured_distance", mark: true, size: "m", aspect: 1,
        compare: false, tool: "pan", op: "replace", sel: new Uint32Array(0), picked: null, order: ord.order, position: ord.position };
    }
    return state[d.id];
  }
  const unit = f => f.unit && f.unit !== "pH" ? ` (${f.unit})` : "";
  const points = n => `${count(n)} ${n === 1 ? "point" : "points"}`;
  const count = n => n.toLocaleString("en-US");

  /* ---------- colour: read from the design tokens, never set here ---------- */
  let tokCache = {}, probe = null;
  function tok(name) {
    if (tokCache[name]) return tokCache[name];
    if (!probe) { const cv = document.createElement("canvas"); cv.width = cv.height = 1; probe = cv.getContext("2d", { willReadFrequently: true }); }
    const el = document.createElement("i"); el.style.color = `var(${name})`; document.body.appendChild(el);
    const css = getComputedStyle(el).color; el.remove();
    probe.clearRect(0, 0, 1, 1); probe.fillStyle = css; probe.fillRect(0, 0, 1, 1);
    const p = probe.getImageData(0, 0, 1, 1).data;
    return (tokCache[name] = [p[0], p[1], p[2], 255]);
  }
  const levelToken = (g, l, i) => KIND_TOKEN[l.key] || PALETTE[i % PALETTE.length];
  const swatch = token => `<i class="ex-sw t${token.slice(1)}"></i>`;
  function colours(d, spec) {
    const s = st(d), [type, key] = spec.split(":"), nul = tok(NULL_TOKEN);
    if (type === "group") { const g = group(d, key); return { rgba: L.groupColors(g.codes, g.levels.map((l, i) => tok(levelToken(g, l, i))), nul, s.order), nNull: 0 }; }
    const f = field(d, key), pre = f.scale === "uncertainty" ? "--heat-u-" : "--heat-";
    const out = L.fieldColors(f.values, f.min, f.max, [0, 1, 2, 3, 4, 5, 6, 7, 8].map(i => tok(pre + i)), nul, s.order);
    if (s.mark) { const kind = group(d, "kind"); for (let k = 0; k < d.n; k++) { const t = RUN_TOKEN[kind.levels[kind.codes[s.order[k]]].key]; if (t) out.rgba.set(tok(t), k * 4); } }
    return out;
  }
  function legend(d, spec, name) {
    const [type, key] = spec.split(":");
    if (type === "group") { const g = group(d, key); return g.levels.map((l, i) => `<span>${swatch(levelToken(g, l, i))}${esc(l.label)} <span class="num">${count(l.count)}</span></span>`).join(""); }
    const f = field(d, key), kind = group(d, "kind"), mark = st(d).mark;
    let nNull = 0; for (let i = 0; i < d.n; i++) if (f.values[i] == null && !(mark && RUN_TOKEN[kind.levels[kind.codes[i]].key])) nNull++;
    const runs = mark ? kind.levels.filter(l => RUN_TOKEN[l.key]).map(l => `<span>${swatch(RUN_TOKEN[l.key])}${esc(l.label)} <span class="num">${count(l.count)}</span></span>`).join("") : "";
    if (!f.n_finite) return `<span>${esc(f.label)}: no value for any point${f.caveat ? `. ${esc(f.caveat)}` : ""}</span>${runs}`;
    return `<span class="ex-scale">${exactNum(f.min)}<i class="ex-ramp${f.scale === "uncertainty" ? " u" : ""}"></i>${exactNum(f.max)}</span>` +
      (nNull ? `<span>${swatch(NULL_TOKEN)}no value: <span class="num">${count(nNull)}</span></span>` : "") + runs;
  }

  /* ---------- map positions ---------- */
  function positions(d) {
    const s = st(d), n = d.n, out = { n, x: new Float32Array(n), y: new Float32Array(n), z: new Float32Array(n) };
    let src, axes;
    if (s.map === "pca") { const p = d.coords.pca; src = [p.x, p.y, p.z]; axes = p.axes.map(a => ({ label: a.label })); }
    else { const fs = s.axes.map(k => field(d, k)); axes = s.mode === "3d" ? ["X", "Y", "Z"].map(label => ({ label })) : ["X", "Y"].map(label => ({ label })); // the line under the map names each axis
      src = fs.map(f => { const span = f.max - f.min || 1; return f.values.map(v => (v - f.min) / span * 2 - 1); }); // each axis scaled to its own range
      if (s.mode === "2d" && s.aspect > 1) src[0] = src[0].map(v => v * s.aspect); } // and the map stretched to the shape of its pane
    for (let k = 0; k < n; k++) { const r = s.order[k]; out.x[k] = src[0][r]; out.y[k] = src[1][r]; out.z[k] = src[2][r]; }
    return { points: out, axes };
  }
  function centroidLabels(d, spec, pts) {
    const [type, key] = spec.split(":");
    if (type !== "group" || key === "kind" || key === "round" || st(d).map !== "pca") return []; // a category has a place only where categories set the position
    const g = group(d, key), s = st(d), acc = g.levels.map(() => [0, 0, 0, 0]);
    for (let k = 0; k < d.n; k++) { const a = acc[g.codes[s.order[k]]]; a[0] += pts.x[k]; a[1] += pts.y[k]; a[2] += pts.z[k]; a[3]++; }
    return g.levels.map((l, i) => ({ text: l.label, x: acc[i][0] / (acc[i][3] || 1), y: acc[i][1] / (acc[i][3] || 1), z: acc[i][2] / (acc[i][3] || 1), group: key, code: i })).filter((_, i) => acc[i][3]);
  }

  /* ---------- the two map views (kept across re-renders) ---------- */
  function rowsOf(d, sel) { return L.mapIndices(sel, st(d).order); }
  function toDisplay(d, rows) { return L.mapIndices(rows, st(d).position); }
  function make(name) {
    const host = document.createElement("div"); host.id = name === "a" ? "exHostA" : "exHostB";
    const v = { host, plume: null, loaded: "", coloured: "", renderer: "" };
    v.plume = KalosPlume.create(host, {
      ariaLabel: `Design-space map ${name === "a" ? "A" : "B"}. Arrow keys move the view; plus and minus zoom.`,
      onRenderer: r => { v.renderer = r; status(); },
      onPick: i => { const d = ds(); if (!d) return; const s = st(d); s.picked = i == null || i < 0 ? null : s.order[i]; env.setTab("Point"); say(s.picked == null ? "No point there" : `Point ${d.rows.label[s.picked]}`); render(host.contains(document.activeElement) ? { id: host.id } : undefined); },
      onSelect: sel => { const d = ds(); if (!d) return; const s = st(d); s.sel = rowsOf(d, sel); const o = views[name === "a" ? "b" : "a"]; if (o && s.compare) o.plume.setSelection(sel, "replace"); say(`${points(s.sel.length)} selected`); render(host.contains(document.activeElement) ? { id: host.id } : undefined); },
      onCamera: cam => { const d = ds(), o = views[name === "a" ? "b" : "a"]; if (d && o && st(d).compare) o.plume.setCamera(cam); },
      onLabel: (text, item) => { const d = ds(); if (d && item) selectLevel(d, item.group, item.code); }
    });
    return v;
  }
  function sync(name) {
    const d = ds(), s = st(d), v = views[name], spec = name === "a" ? s.colorA : s.colorB;
    const key = [d.id, s.map, s.map === "pca" ? "" : s.axes.join(",") + "@" + (s.mode === "2d" ? s.aspect : 1), s.mode].join("|");
    let pts = null;
    if (v.loaded !== key) {
      const p = positions(d); pts = p.points;
      v.plume.setPoints(p.points); v.plume.setAxes(s.mode === "3d" ? p.axes : p.axes.slice(0, 2));
      const kind = group(d, "kind"), sizes = new Float32Array(d.n);
      for (let k = 0; k < d.n; k++) sizes[k] = KIND_SIZE[kind.levels[kind.codes[s.order[k]]].key] || 1;
      v.plume.setSizes(sizes); v.plume.setMode(s.mode); v.plume.fit({ animate: false });
      v.plume.setSelection(toDisplay(d, s.sel), "replace");
      v.loaded = key; v.coloured = "";
    }
    const look = `${spec}|${s.mark}`;
    v.plume.setDisplay({ pointSize: POINT_PX[s.size], opacity: 0.9 });
    if (v.coloured !== look) { v.plume.setColors(colours(d, spec).rgba); v.plume.setLabels(centroidLabels(d, spec, pts || positions(d).points)); v.coloured = look; }
    v.plume.setTool(s.tool); v.plume.setSelectionMode(s.op);
  }
  function mount(c) {
    const d = ds(), stage = c.querySelector("#exStage"); if (!d || !stage) return;
    const s = st(d);
    for (const name of s.compare ? ["a", "b"] : ["a"]) {
      if (!views[name]) views[name] = make(name);
      const paneEl = stage.querySelector(`[data-pane="${name}"]`); paneEl.appendChild(views[name].host);
      if (name === "a" && paneEl.clientHeight > 0) s.aspect = Math.max(1, Math.min(3, Math.round(paneEl.clientWidth / paneEl.clientHeight * 5) / 5)); // steps of 0.2, so small resizes do not reset the view
      views[name].plume.resize(); sync(name);
    }
    if (s.compare) views.b.plume.setCamera(views.a.plume.getCamera());
    status();
  }
  function status() {
    const el = $("exStatus"), d = ds(); if (!el || !d) return;
    const s = st(d), kind = group(d, "kind"), v = views.a;
    el.innerHTML = `${count(d.n)} points: ${kind.levels.map(l => `${count(l.count)} ${esc(l.label.toLowerCase())}`).join(", ")}. ${s.sel.length ? `${count(s.sel.length)} selected` : "Nothing selected"}. Drawn with ${esc(v && v.renderer || "…")}.`;
  }
  function axisLine(d) {
    const s = st(d), names = ["X", "Y", "Z"].slice(0, s.mode === "3d" ? 3 : 2);
    if (s.map === "pca") return `<p class="chart-note ex-axes">${names.map((n, i) => { const a = d.coords.pca.axes[i]; return `<span>${n}: ${esc(a.label)}, ${(a.variance_share * 100).toFixed(1)}% of the settings' variance</span>`; }).join("")}<span>Positions are a projection of the settings only; they help navigation and are not a result.</span></p>`;
    return `<p class="chart-note ex-axes">${names.map((n, i) => { const f = field(d, s.axes[i]); return `<span>${n}: ${esc(f.label)}, ${exactNum(f.min)} to ${exactNum(f.max)}${f.unit && f.unit !== "pH" ? " " + esc(f.unit) : ""}</span>`; }).join("")}</p>`;
  }
  const mapNote = d => { const s = st(d); return s.map === "pca" ? `Positions are a linear projection of the settings only (${d.coords.pca.axes.slice(0, s.mode === "3d" ? 3 : 2).map(a => `${a.label} holds ${(a.variance_share * 100).toFixed(1)}% of their variance`).join(", ")}); they help navigation and are not a result.` : `Each axis is one setting, scaled to its own range.${s.ranked ? ` The map starts on the settings that, taken one at a time, explain most of the spread in the predicted value (${s.ranked.slice(0, 3).map(r => `${field(d, r.key).label} ${(r.eta2 * 100).toFixed(0)}%`).join(", ")}); that is a display choice, computed in your browser.` : ""}`; };
  function setSel(d, rows, note) {
    const s = st(d); s.sel = Uint32Array.from(rows).sort();
    for (const name of ["a", "b"]) if (views[name] && views[name].loaded.startsWith(d.id + "|")) views[name].plume.setSelection(toDisplay(d, s.sel), "replace");
    if (note) say(note);
  }
  function selectLevel(d, gKey, code) {
    const g = group(d, gKey), rows = []; for (let i = 0; i < d.n; i++) if (g.codes[i] === code) rows.push(i);
    setSel(d, rows, `${count(rows.length)} points selected: ${g.label} ${g.levels[code].label}`); render();
  }
  function theme() { tokCache = {}; for (const name of ["a", "b"]) if (views[name]) { views[name].plume.refreshTheme(); views[name].coloured = ""; } if (S.view === "ex" && ds()) { for (const name of st(ds()).compare ? ["a", "b"] : ["a"]) if (views[name]) sync(name); } }

  /* ---------- toolbar and chart shell ---------- */
  const press = (act, mode, label, on, title) => `<button class="btn" data-act="${act}" data-mode="${mode}" aria-pressed="${on}"${title ? ` title="${title}"` : ""}>${label}</button>`;
  const plain = (act, label, off, title) => `<button class="btn" data-act="${act}"${off ? " disabled" : ""}${title ? ` title="${title}"` : ""}>${label}</button>`;
  const pickList = (id, key, label, value, options) => `<label class="ex-pick" for="${id}"><span>${label}</span><select class="auto" id="${id}" data-ex="${key}">${options.map(o => `<option value="${esc(o[0])}"${o[0] === value ? " selected" : ""}>${esc(o[1])}</option>`).join("")}</select></label>`;
  const SOURCES = [["setting", "Settings"], ["measured", "Measured"], ["predicted", "Predicted by the engine"], ["derived", "Derived"]];
  const fieldsBy = d => SOURCES.map(([k, label]) => [label, d.fields.filter(f => f.source === k)]).filter(x => x[1].length);
  function colourPick(d, id, key, value) {
    const opt = (v, text) => `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(text)}</option>`;
    return `<label class="ex-pick" for="${id}"><span>Colour</span><select class="auto" id="${id}" data-ex="${key}"><optgroup label="Groups">${d.groups.map(g => opt(`group:${g.key}`, g.label)).join("")}</optgroup>${fieldsBy(d).map(([label, fs]) => `<optgroup label="${esc(label)}">${fs.map(f => opt(`field:${f.key}`, `${f.label}${unit(f)}${f.n_finite ? "" : " (no values)"}`)).join("")}</optgroup>`).join("")}</select></label>`;
  }
  const seg = (label, html) => `<span class="ex-seg" role="group" aria-label="${label}">${html}</span>`;
  const set = (caption, html) => `<div class="ex-group" role="group" aria-label="${caption}"><span class="ex-cap">${caption}</span>${html}</div>`;
  function chart() {
    if (failed) return `<div class="empty"><strong>The explorer data did not load.</strong><span>${esc(failed)}</span><span>Open this page from a web server (not a file), or rebuild it with scripts/export_site_explorer.py.</span></div>`;
    const d = ds(); if (!d) { load(); return `<div class="empty"><strong>Loading the design-space map…</strong></div>`; }
    const s = st(d), sets = settings(d).map(f => [f.key, f.label + unit(f)]), a = views.a && views.a.plume;
    const axisPick = (i, name) => pickList("exAxis" + i, "axis" + i, name, s.axes[i], sets);
    const pane = (name, id, key) => `<div class="ex-col"><div class="map-legend">${s.compare ? `<span class="ex-cap">Map ${name.toUpperCase()}</span>` : ""}${colourPick(d, id, key, s[key])}${legend(d, s[key], "")}</div><div class="ex-pane" data-pane="${name}"></div>${axisLine(d)}</div>`;
    return `<div class="ex-bar">
      ${set("View", seg("Dimensions", press("exMode", "2d", "2D", s.mode === "2d") + press("exMode", "3d", "3D", s.mode === "3d")) +
        pickList("exMap", "map", "Layout", s.map, [["pca", d.coords.pca.label], ["settings", "Chosen settings"]]) +
        (s.map === "settings" ? axisPick(0, "X") + axisPick(1, "Y") + (s.mode === "3d" ? axisPick(2, "Z") : "") : "") +
        press("exCompare", "on", "Compare", s.compare, "Two linked maps of the same points, each with its own colouring"))}
      ${set("Select", seg("Tool", press("exTool", "pan", "Move", s.tool === "pan", "Drag to move the map; in 3D, drag to turn it") + press("exTool", "box", "Box", s.tool === "box", "Drag a rectangle to select points") + press("exTool", "lasso", "Lasso", s.tool === "lasso", "Draw a loop to select points")) +
        pickList("exOp", "op", "New selection", s.op, [["replace", "replaces"], ["add", "adds"], ["subtract", "removes"], ["intersect", "keeps overlap"]]) +
        seg("History", plain("exUndo", "Undo", !(a && a.canUndo())) + plain("exRedo", "Redo", !(a && a.canRedo())) + plain("exClear", "Clear", !s.sel.length)))}
      ${set("Points", seg("Point size", press("exSize", "s", "Small", s.size === "s") + press("exSize", "m", "Medium", s.size === "m") + press("exSize", "l", "Large", s.size === "l")) +
        press("exMark", "on", "Highlight runs", s.mark, "Draw measured and proposed runs in their own colours, on top of the candidates"))}
      ${set("Zoom", seg("Zoom", plain("exFit", "Fit all") + plain("exFocus", "To selection", !s.sel.length)))}
      </div>
      <div class="ex-stage${s.compare ? " two" : ""}" id="exStage">${pane("a", "exColorA", "colorA")}${s.compare ? pane("b", "exColorB", "colorB") : ""}</div>
      <p class="chart-note" id="exStatus"></p>`;
  }

  /* ---------- sidebar: campaigns, colourings and search ---------- */
  function list() {
    if (!data) return [{ head: "Campaigns" }];
    const d = ds(), s = st(d), q = filterText();
    const out = [{ head: "Campaigns" }, ...data.datasets.map(x => ({ id: `ds:${x.id}`, label: x.title, meta: x.trust.outcome.replace(/_/g, " "), cur: x.id === d.id, keep: true }))];
    if (q) {
      const hits = L.search(d, q, 20); out.push({ head: hits.length ? "Matches in this campaign" : "No field, group or point matches" });
      for (const h of hits) out.push(h.type === "field" ? { id: `field:${h.key}`, label: h.label, meta: "colour by", keep: true } : h.type === "level" ? { id: `level:${h.group}:${h.code}`, label: h.label, meta: `select ${count(h.count)}`, keep: true } : { id: `point:${h.index}`, label: h.label, meta: h.id, keep: true });
      return out;
    }
    out.push({ head: "Colour by group" }, ...d.groups.map(g => ({ id: `group:${g.key}`, label: g.label, meta: `${g.levels.length} levels`, cur: s.colorA === `group:${g.key}`, keep: true })));
    for (const [label, fs] of fieldsBy(d)) out.push({ head: `Colour by value: ${label.toLowerCase()}` }, ...fs.map(f => ({ id: `field:${f.key}`, label: f.label, meta: f.n_finite ? f.unit || "" : "no values", cur: s.colorA === `field:${f.key}`, keep: true })));
    return out;
  }
  function pick(id) {
    const [type, a, b] = id.split(":"), d = ds();
    if (type === "ds") { dsId = a; say(`Campaign: ${ds().title}`); return; }
    if (!d) return; const s = st(d);
    if (type === "group" || type === "field") { s.colorA = `${type}:${a}`; return; }
    if (type === "level") { const g = group(d, a), rows = []; for (let i = 0; i < d.n; i++) if (g.codes[i] === +b) rows.push(i); setSel(d, rows, `${points(rows.length)} selected`); return; }
    if (type === "point") { s.picked = +a; setSel(d, [+a], `Selected ${d.rows.label[+a]}`); env.setTab("Point"); if (views.a) views.a.plume.focus(toDisplay(d, [+a])); }
  }

  /* ---------- inspector ---------- */
  const kv = pairs => `<dl class="kv">${pairs.map(p => `<dt>${p[0]}</dt><dd>${p[1]}</dd>`).join("")}</dl>`;
  function statBlock(title, x, noneText) {
    if (!x) return "";
    if (!x.count) return `<div class="group"><div class="section">${title}</div><p class="note">${noneText}</p></div>`;
    return `<div class="group"><div class="section">${title}</div>${kv([["Points with a value", `${count(x.count)} of ${count(x.of)}`], ["Mean", num(x.mean)], ["Lowest", num(x.min)], ["Highest", num(x.max)]])}${x.excluded ? `<p class="note">${count(x.excluded)} of these points have no value and are left out of the figures above.</p>` : ""}</div>`;
  }
  function selectionTab(d) {
    const s = st(d), sum = L.summarize(d, s.sel.length ? s.sel : null), o = d.objective, pm = field(d, "pred_mean");
    const why = pm.caveat ? esc(pm.caveat) : "Predictions are given for proposed and candidate recipes only.";
    return `<div class="group"><div class="section">${s.sel.length ? "Selected points" : "All points (nothing selected)"}</div>${kv([["Points", `<span class="num">${count(sum.n)}</span>`], ...sum.kindCounts.map(k => [esc(k.label), `<span class="num">${count(k.count)}</span>`])])}
      <p class="note">Use Box or Lasso above the map to select points. Figures are computed in your browser from the engine's saved values.</p></div>
      ${statBlock(`Measured ${esc(o.name.toLowerCase())}, ${esc(o.unit)} (synthetic runs)`, sum.measured, "No measured run in this set.")}
      ${statBlock(`Predicted ${esc(o.name.toLowerCase())}, ${esc(o.unit)} (recipes not run)`, sum.predicted, sum.predicted && sum.predicted.of ? why : "No unmeasured recipe in this set.")}
      ${sum.sd && sum.sd.count ? `<div class="group"><div class="section">Predicted sd, ${esc(o.unit)}</div>${kv([["Mean", num(sum.sd.mean)], ["Lowest", num(sum.sd.min)], ["Highest", num(sum.sd.max)]])}</div>` : ""}
      <p class="note">Measured and predicted figures cover different points and are never combined. Goal: ${esc(o.direction)} ${esc(o.name.toLowerCase())}.</p>`;
  }
  function pointTab(d) {
    const s = st(d), i = s.picked;
    if (i == null) return `<div class="group"><div class="section">Point</div><p class="note">Click a point on the map, or a row in the table below, to see its recipe and what the engine says about it.</p></div>`;
    const val = k => { const f = field(d, k); return f ? f.values[i] : null; }, o = d.objective, kind = group(d, "kind"), isMeasured = kind.levels[kind.codes[i]].key === "measured", iv = d.trust.interval, pm = field(d, "pred_mean");
    const outcome = isMeasured ? kv([[`Measured ${esc(o.name.toLowerCase())} (${esc(o.unit)}, synthetic)`, num(val("measured"))]]) + `<p class="note">The model is not asked about runs it was fitted to, so no prediction is shown.</p>`
      : val("pred_mean") == null ? `<p class="note">The engine did not predict this recipe. ${esc(pm.caveat || "")}</p>`
      : kv([[`Predicted ${esc(o.name.toLowerCase())} (${esc(o.unit)})`, num(val("pred_mean"))], ["Predicted sd", num(val("pred_std"))], [iv ? `${Math.round(iv.level * 100)}% interval for a new measurement` : "Interval", `${num(val("pred_lo"))} to ${num(val("pred_hi"))}`], ["Acquisition value (log)", num(val("acquisition"))]]) + (iv ? `<p class="note">${esc(iv.method)}</p>` : "");
    return `<div class="group"><div class="section">${esc(d.rows.label[i])}</div>${kv([["Id", `<span class="mono">${esc(d.rows.id[i])}</span>`], ...d.groups.map(g => [esc(g.label), esc(g.levels[g.codes[i]].label)])])}</div>
      <div class="group"><div class="section">Recipe</div>${kv(settings(d).map(f => [esc(f.label + unit(f)), num(f.values[i])]))}</div>
      <div class="group"><div class="section">Outcome</div>${outcome}</div>
      <div class="group"><div class="section">Distance</div>${kv([["To the nearest measured run (standardised units)", num(val("nearest_measured_distance"))]])}</div>`;
  }
  function trustTab(d) {
    const t = d.trust, word = p => p === true ? "passed" : p === false ? "failed" : "not judged";
    return `<div class="group"><div class="section">The engine's verdict on its predictions</div><p><span class="status ${L.outcomeTone(t.outcome)}">${esc(t.outcome.replace(/_/g, " "))}</span></p>
      ${kv([["Engine state", `<span class="mono">${esc(t.engine_state)}</span>`], ["Computed by", `<span class="mono break">${esc(t.source)}</span>`]])}<p>${esc(t.fix || "")}</p></div>
      <div class="group"><div class="section">Checks</div>${t.reasons.map(r => `<p><span class="mono">${esc(r.code)}</span>: ${word(r.passed)}<br><span class="note">${esc(r.plain)}${r.fix ? ` ${esc(r.fix)}` : ""}</span></p>`).join("")}</div>
      <div class="group"><div class="section">Interval</div>${t.interval ? `<p>${Math.round(t.interval.level * 100)}% level.</p><p class="note">${esc(t.interval.method)}${t.interval.caveat ? ` ${esc(t.interval.caveat)}` : ""}</p>` : `<p class="note">The engine gave no interval for this campaign because no model was fitted.</p>`}</div>
      <p class="note">This text is the engine's own, saved with the page. The page does not judge anything.</p>`;
  }
  function aboutTab(d) {
    return `<div class="group"><div class="section">About this data</div><p>${esc(d.description)}</p>${d.notes.map(n => `<p class="note">${esc(n)}</p>`).join("")}</div>
      <div class="group"><div class="section">Map layout</div><p class="note">${esc(mapNote(d))}</p><p class="note">Projection layout: ${esc(d.coords.pca.method)}</p></div>
      <div class="group"><div class="section">Where it came from</div>${kv([["Generator", `<a href="${REPO}/blob/feat/kalos-2.0/${esc(data.generated_by)}">${esc(data.generated_by)}</a>`], ["Engine commit", `<span class="mono">${esc(data.engine.commit)}</span>`], ["Seed", `<span class="mono">${esc(data.engine.seed)}</span>`], ["Python", `<span class="mono">${esc(data.engine.python)}</span>`]])}</div>
      <div class="group"><p class="note">The map interaction was inspired by Cellplume, a single-cell viewer; no code or data from it is used.</p></div>${about()}`;
  }
  function inspector(t) {
    const d = ds();
    if (t === "View") return viewTab("");
    if (!d) return `<div class="group"><p class="note">${failed ? esc(failed) : "Loading…"}</p></div>`;
    return t === "Selection" ? selectionTab(d) : t === "Point" ? pointTab(d) : t === "Trust" ? trustTab(d) : aboutTab(d);
  }

  /* ---------- table and CSV ---------- */
  function tableRows(d) {
    const s = st(d); if (s.sel.length) return Array.from(s.sel);
    const kind = group(d, "kind"), rows = []; for (let i = 0; i < d.n; i++) if (kind.levels[kind.codes[i]].key !== "candidate") rows.push(i);
    return rows;
  }
  function table() {
    const d = ds(); if (!d) return { title: "", cols: [], html: "", csv: [], empty: failed ? "No data." : "Loading…" };
    const s = st(d), rows = tableRows(d), shown = rows.slice(0, TABLE_LIMIT);
    const heads = ["Id", "Label", ...d.groups.map(g => g.label), ...d.fields.map(f => f.label + unit(f))];
    const line = i => [d.rows.id[i], d.rows.label[i], ...d.groups.map(g => g.levels[g.codes[i]].label), ...d.fields.map(f => f.values[i])];
    const html = shown.map(i => `<tr data-act="exRow" data-j="${i}" tabindex="0"${i === s.picked ? ' class="hot"' : ""}><td class="mono">${esc(d.rows.id[i])}</td><td>${esc(d.rows.label[i])}</td>${d.groups.map(g => `<td>${esc(g.levels[g.codes[i]].label)}</td>`).join("")}${d.fields.map(f => `<td class="r">${num(f.values[i])}</td>`).join("")}</tr>`).join("");
    const what = s.sel.length ? `${points(rows.length)} selected` : `${count(rows.length)} measured and proposed runs (select points on the map to list them)`;
    return { title: rows.length > shown.length ? `${what}; first ${TABLE_LIMIT} shown, the CSV has all` : what, cols: [...heads.slice(0, 2 + d.groups.length).map(esc), ...d.fields.map(f => [esc(f.label + unit(f)), "r"])], html, csv: rows, empty: "No rows.",
      csvText: () => L.csvText(heads, rows.map(line)), csvName: `kalos-explorer-${d.id}.csv` };
  }

  /* ---------- actions ---------- */
  function png() {
    const d = ds(); if (!d || !views.a) return;
    const names = st(d).compare ? ["a", "b"] : ["a"];
    Promise.all(names.map(n => views[n].plume.toPNG(2))).then(blobs => { blobs.forEach((blob, k) => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `kalos-explorer-${d.id}${names.length > 1 ? "-" + names[k] : ""}.png`; a.click(); URL.revokeObjectURL(a.href); }); say("Map image downloaded"); }, () => say("The map image could not be made"));
  }
  function act(a) { // returns true when the shell should re-render
    const d = ds(); if (a.act === "exPng") { png(); return false; }
    if (!d) return false; const s = st(d), p = views.a && views.a.plume;
    switch (a.act) {
      case "exMode": s.mode = a.mode; return true;
      case "exTool": s.tool = a.mode; return true;
      case "exSize": s.size = a.mode; return true;
      case "exMark": s.mark = !s.mark; return true;
      case "exCompare": s.compare = !s.compare; say(s.compare ? "Two linked maps" : "One map"); return true;
      case "exUndo": if (p) p.undo(); return false; // the renderer reports the new selection, which re-renders
      case "exRedo": if (p) p.redo(); return false;
      case "exClear": setSel(d, [], "Selection cleared"); return true;
      case "exFit": for (const n of ["a", "b"]) if (views[n]) views[n].plume.fit({ animate: n === "a" }); return false;
      case "exFocus": if (p && s.sel.length) { p.focus(toDisplay(d, s.sel)); if (s.compare && views.b) setTimeout(() => views.b.plume.setCamera(p.getCamera()), 350); } return false;
      case "exRow": s.picked = +a.j; env.setTab("Point"); return true;
    }
    return false;
  }
  function input(t) {
    const d = ds(); if (!d) return; const s = st(d), k = t.dataset.ex;
    if (k === "map") s.map = t.value; else if (k === "op") s.op = t.value; else if (k === "colorA" || k === "colorB") s[k] = t.value; else if (/^axis[012]$/.test(k)) s.axes[+k[4]] = t.value;
    render();
  }

  load();
  return { tabs: TABS, title: "Explorer", subtitle: () => { const d = ds(); return d ? `${d.title}. Synthetic campaign; values computed by the Python engine` : failed ? "data not loaded" : "loading"; },
    sideTitle: "Campaigns and colours", minBottom: 0, actions: `<button class="btn" data-act="exPng">Download map image</button>`,
    list, pick, chart, inspector, table, mount, act, input, theme };
}
