/* KalosExplorer — pure logic for the Explorer workspace (no DOM).
   Colour mapping, selection statistics, CSV cell escaping, search matching and draw order.
   Exposes global `KalosExplorer` in browsers and `module.exports` in Node. */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.KalosExplorer = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const isNum = (v) => typeof v === "number" && Number.isFinite(v);

  // Colour of value v on a ramp of [r, g, b] stops (0..255), linear between neighbouring stops.
  // t outside [0, 1] is clamped. Returns [r, g, b].
  function rampColor(ramp, t) {
    const n = ramp.length;
    if (!n) return [0, 0, 0];
    if (n === 1 || !isNum(t)) return ramp[0].slice(0, 3);
    const u = Math.min(1, Math.max(0, t)) * (n - 1);
    const k = Math.min(n - 2, Math.floor(u));
    const f = u - k, a = ramp[k], b = ramp[k + 1];
    return [0, 1, 2].map((c) => Math.round(a[c] + (b[c] - a[c]) * f));
  }

  // RGBA bytes for a numeric field. `order[d]` is the row drawn at display position d (identity when
  // omitted). Null or non-finite values get `nullRgba`. When min === max every value maps to the middle
  // of the ramp. Returns {rgba, nNull}.
  function fieldColors(values, min, max, ramp, nullRgba, order) {
    const n = order ? order.length : values.length;
    const rgba = new Uint8Array(n * 4);
    const span = isNum(min) && isNum(max) ? max - min : NaN;
    let nNull = 0;
    for (let d = 0; d < n; d++) {
      const v = values[order ? order[d] : d];
      const o = d * 4;
      if (!isNum(v) || !isNum(span)) {
        nNull++;
        rgba[o] = nullRgba[0]; rgba[o + 1] = nullRgba[1]; rgba[o + 2] = nullRgba[2]; rgba[o + 3] = nullRgba[3];
        continue;
      }
      const c = rampColor(ramp, span > 0 ? (v - min) / span : 0.5);
      rgba[o] = c[0]; rgba[o + 1] = c[1]; rgba[o + 2] = c[2]; rgba[o + 3] = 255;
    }
    return { rgba, nNull };
  }

  // RGBA bytes for a group: levelRgba[code] per point. A code with no colour gets `nullRgba`.
  function groupColors(codes, levelRgba, nullRgba, order) {
    const n = order ? order.length : codes.length;
    const rgba = new Uint8Array(n * 4);
    for (let d = 0; d < n; d++) {
      const c = levelRgba[codes[order ? order[d] : d]] || nullRgba;
      rgba.set([c[0], c[1], c[2], c.length > 3 ? c[3] : 255], d * 4);
    }
    return rgba;
  }

  // Count, mean, min and max of values[i] over `indices` (all rows when null). Null and non-finite
  // values are left out and counted in `excluded`. mean/min/max are null when count is 0.
  function stats(values, indices) {
    const n = indices ? indices.length : values.length;
    let count = 0, excluded = 0, total = 0, lo = Infinity, hi = -Infinity;
    for (let k = 0; k < n; k++) {
      const v = values[indices ? indices[k] : k];
      if (!isNum(v)) { excluded++; continue; }
      count++; total += v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    return count ? { count, excluded, mean: total / count, min: lo, max: hi } : { count: 0, excluded, mean: null, min: null, max: null };
  }

  // Selection summary. Measured and predicted numbers are computed over separate subsets and never
  // combined: `measured` over selected points of kind "measured", `predicted` (mean) and `sd` over
  // selected points of every other kind. `kindCounts` counts the selection per kind level.
  function summarize(ds, indices) {
    const field = (k) => (ds.fields || []).find((f) => f.key === k) || null;
    const kind = (ds.groups || []).find((g) => g.key === "kind");
    const all = indices == null;
    const sel = all ? Array.from({ length: ds.n }, (_, i) => i) : Array.from(indices);
    const kindCounts = kind ? kind.levels.map((l) => ({ key: l.key, label: l.label, count: 0 })) : [];
    const measuredIdx = [], otherIdx = [];
    for (const i of sel) {
      const code = kind ? kind.codes[i] : -1;
      if (kind && kindCounts[code]) kindCounts[code].count++;
      if (kind && kind.levels[code] && kind.levels[code].key === "measured") measuredIdx.push(i);
      else otherIdx.push(i);
    }
    const m = field("measured"), pm = field("pred_mean"), ps = field("pred_std");
    return {
      all,
      n: sel.length,
      kindCounts,
      measured: m ? Object.assign({ of: measuredIdx.length }, stats(m.values, measuredIdx)) : null,
      predicted: pm ? Object.assign({ of: otherIdx.length }, stats(pm.values, otherIdx)) : null,
      sd: ps ? Object.assign({ of: otherIdx.length }, stats(ps.values, otherIdx)) : null
    };
  }

  // One CSV cell. Missing values are blank. A text cell that starts with = + - @ (or a tab or carriage
  // return) and is not a plain number is prefixed with an apostrophe so a spreadsheet does not run it
  // as a formula. Cells with a comma, quote or line break are quoted.
  const PLAIN_NUMBER = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
  function csvCell(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return Number.isFinite(v) ? String(v) : "";
    let s = String(v);
    if (/^[=+\-@\t\r]/.test(s) && !PLAIN_NUMBER.test(s)) s = "'" + s;
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }
  function csvText(header, rows) {
    return [header.map(csvCell).join(","), ...rows.map((r) => r.map(csvCell).join(","))].join("\n");
  }

  // Search a dataset for fields, group levels and points. Case-insensitive substring match on labels
  // and keys; a point id matches exactly, a point label by substring. At most `maxPoints` points.
  function search(ds, query, maxPoints) {
    const q = String(query || "").trim().toLowerCase();
    if (!q) return [];
    const hit = (...xs) => xs.some((x) => x != null && String(x).toLowerCase().includes(q));
    const out = [];
    for (const f of ds.fields || []) if (hit(f.label, f.key)) out.push({ type: "field", key: f.key, label: f.label });
    for (const g of ds.groups || []) {
      g.levels.forEach((l, code) => {
        if (hit(l.label, l.key, `${g.label} ${l.label}`)) out.push({ type: "level", group: g.key, code, label: `${g.label}: ${l.label}`, count: l.count });
      });
    }
    const cap = maxPoints == null ? 20 : maxPoints, ids = (ds.rows && ds.rows.id) || [], labels = (ds.rows && ds.rows.label) || [];
    const exact = [], partial = [];
    for (let i = 0; i < ids.length && exact.length + partial.length < cap * 4; i++) {
      if (String(ids[i]).toLowerCase() === q) exact.push(i);
      else if (hit(labels[i])) partial.push(i);
    }
    for (const i of [...exact, ...partial].slice(0, cap)) out.push({ type: "point", index: i, id: ids[i], label: labels[i] });
    return out;
  }

  // Display order: rows of later-listed kinds are drawn last (on top). Default: candidate, proposed,
  // measured. Returns {order, position}: order[d] = row at display position d, position[row] = d.
  function drawOrder(kindGroup, n, topLast) {
    const last = topLast || ["candidate", "proposed", "measured"];
    const order = new Uint32Array(n), position = new Uint32Array(n);
    if (!kindGroup) { for (let i = 0; i < n; i++) { order[i] = i; position[i] = i; } return { order, position }; }
    const rank = kindGroup.levels.map((l) => { const r = last.indexOf(l.key); return r < 0 ? -1 : r; });
    const idx = Array.from({ length: n }, (_, i) => i);
    idx.sort((a, b) => (rank[kindGroup.codes[a]] - rank[kindGroup.codes[b]]) || a - b);
    idx.forEach((row, d) => { order[d] = row; position[row] = d; });
    return { order, position };
  }

  // Maps between display positions and row indices for a list of indices; result sorted ascending.
  function mapIndices(list, table) {
    const out = new Uint32Array(list.length);
    for (let k = 0; k < list.length; k++) out[k] = table[list[k]];
    return out.sort();
  }

  // Share of the spread in `target` explained by each setting on its own (correlation ratio, eta squared):
  // points are put in `bins` equal-width bins of the setting; eta2 = between-bin sum of squares / total.
  // Rows where either value is missing are left out. Used only to choose which axes a map starts on.
  // Returns [{key, eta2, n}] sorted by eta2, highest first (ties keep the given order); eta2 is null when
  // there are fewer than 2 * bins usable rows or the target does not vary.
  function rankSettings(settings, target, bins) {
    const B = bins || 8;
    const out = settings.map((f) => {
      const cnt = new Float64Array(B), tot = new Float64Array(B);
      let n = 0, sum = 0, sq = 0;
      const span = f.max - f.min;
      for (let i = 0; i < f.values.length; i++) {
        const x = f.values[i], y = target[i];
        if (!isNum(x) || !isNum(y)) continue;
        const b = span > 0 ? Math.min(B - 1, Math.floor(((x - f.min) / span) * B)) : 0;
        cnt[b]++; tot[b] += y; n++; sum += y; sq += y * y;
      }
      const sst = sq - (sum * sum) / (n || 1);
      if (n < 2 * B || !(sst > 0)) return { key: f.key, eta2: null, n };
      let ssb = 0;
      for (let b = 0; b < B; b++) if (cnt[b]) ssb += cnt[b] * Math.pow(tot[b] / cnt[b] - sum / n, 2);
      return { key: f.key, eta2: ssb / sst, n };
    });
    return out.map((o, i) => [o, i]).sort((p, q) => ((q[0].eta2 == null ? -1 : q[0].eta2) - (p[0].eta2 == null ? -1 : p[0].eta2)) || p[1] - q[1]).map((p) => p[0]);
  }

  // Status class for the engine's canonical trust outcome.
  function outcomeTone(outcome) {
    return outcome === "reliable" ? "success" : outcome === "exploratory" ? "warning" : "neutral";
  }

  return { rampColor, fieldColors, groupColors, stats, summarize, csvCell, csvText, search, drawOrder, mapIndices, outcomeTone, rankSettings, PLAIN_NUMBER };
});
