// Tests for the Explorer's pure logic (logic.js) against the engine's saved explorer.json.
// Run: node --test site/explorer/explorer.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const L = require("./logic.js");
const data = JSON.parse(readFileSync(fileURLToPath(new URL("../explorer.json", import.meta.url)), "utf8"));
const by = (id) => data.datasets.find((d) => d.id === id);
const field = (d, k) => d.fields.find((f) => f.key === k);
const kindOf = (d, i) => { const g = d.groups.find((x) => x.key === "kind"); return g.levels[g.codes[i]].key; };

test("selection summary keeps measured and predicted apart and matches a direct calculation", () => {
  const d = by("medium"), sel = Array.from({ length: d.n }, (_, i) => i).filter((i) => i % 3 === 0);
  const s = L.summarize(d, sel);
  const m = sel.filter((i) => kindOf(d, i) === "measured").map((i) => field(d, "measured").values[i]);
  const p = sel.filter((i) => kindOf(d, i) !== "measured").map((i) => field(d, "pred_mean").values[i]);
  assert.equal(s.n, sel.length);
  assert.equal(s.measured.count, m.length);
  assert.ok(Math.abs(s.measured.mean - m.reduce((a, b) => a + b, 0) / m.length) < 1e-12);
  assert.equal(s.predicted.count, p.length);
  assert.ok(Math.abs(s.predicted.mean - p.reduce((a, b) => a + b, 0) / p.length) < 1e-12);
  assert.equal(s.kindCounts.reduce((a, k) => a + k.count, 0), sel.length);
});

test("no selection summarises every point", () => {
  const d = by("medium"), s = L.summarize(d, null);
  assert.equal(s.all, true);
  assert.equal(s.n, d.n);
  assert.equal(s.measured.count, 24);
  assert.equal(s.predicted.count, 4100);
});

test("a campaign with no model reports no predicted figure, never a filled-in one", () => {
  const d = by("thin"), s = L.summarize(d, null);
  assert.equal(s.predicted.count, 0);
  assert.equal(s.predicted.mean, null);
  assert.equal(s.predicted.excluded, s.predicted.of);
  assert.equal(s.measured.count, 6);
});

test("missing values get the muted colour and are counted", () => {
  const d = by("medium"), f = field(d, "pred_mean");
  const out = L.fieldColors(f.values, f.min, f.max, [[0, 0, 0], [255, 255, 255]], [9, 9, 9, 255]);
  assert.equal(out.nNull, d.n - f.n_finite);
  const i = f.values.findIndex((v) => v === null);
  assert.deepEqual(Array.from(out.rgba.slice(i * 4, i * 4 + 4)), [9, 9, 9, 255]);
  const t = L.fieldColors(by("thin").fields.find((x) => x.key === "pred_mean").values, null, null, [[0, 0, 0], [255, 255, 255]], [9, 9, 9, 255]);
  assert.equal(t.nNull, by("thin").n);
});

test("ramp ends and midpoint", () => {
  const ramp = [[0, 0, 0], [100, 100, 100], [200, 200, 200]];
  assert.deepEqual(L.rampColor(ramp, 0), [0, 0, 0]);
  assert.deepEqual(L.rampColor(ramp, 0.5), [100, 100, 100]);
  assert.deepEqual(L.rampColor(ramp, 2), [200, 200, 200]);
});

test("draw order puts measured runs last and round-trips rows", () => {
  const d = by("mixed"), g = d.groups.find((x) => x.key === "kind"), o = L.drawOrder(g, d.n);
  const tail = Array.from(o.order.slice(d.n - 20));
  assert.ok(tail.every((r) => kindOf(d, r) === "measured"));
  for (const r of [0, 5, 100, d.n - 1]) assert.equal(o.order[o.position[r]], r);
  assert.deepEqual(Array.from(L.mapIndices(L.mapIndices([3, 1, 2], o.position), o.order)), [1, 2, 3]);
});

test("CSV cells: blanks for missing values, quoting, and no runnable formulas", () => {
  assert.equal(L.csvCell(null), "");
  assert.equal(L.csvCell(NaN), "");
  assert.equal(L.csvCell(-1.5), "-1.5");
  assert.equal(L.csvCell("-1.5"), "-1.5");
  assert.equal(L.csvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(L.csvCell("@cmd"), "'@cmd");
  assert.equal(L.csvCell("+1+2"), "'+1+2");
  assert.equal(L.csvCell('a,"b"'), '"a,""b"""');
  assert.equal(L.csvText(["a", "b"], [[1, null], ["x", 2]]), "a,b\n1,\nx,2");
});

test("search finds fields, group levels and points", () => {
  const d = by("mixed");
  assert.ok(L.search(d, "bolus", 20).some((h) => h.type === "level" && h.group === "feed_mode"));
  assert.ok(L.search(d, "predicted mean", 20).some((h) => h.type === "field" && h.key === "pred_mean"));
  const p = L.search(d, "m3", 20).filter((h) => h.type === "point");
  assert.equal(p.length, 1);
  assert.equal(p[0].id, "m3");
  assert.deepEqual(L.search(d, "  ", 20), []);
});

test("status tone follows the engine's outcome word", () => {
  assert.equal(L.outcomeTone("reliable"), "success");
  assert.equal(L.outcomeTone("exploratory"), "warning");
  assert.equal(L.outcomeTone("not_judged"), "neutral");
});

test("settings are ranked by how much of the target's spread each explains", () => {
  const n = 400, a = [], b = [], y = [];
  for (let i = 0; i < n; i++) { const u = (i * 0.6180339887) % 1, v = (i * 0.7548776662) % 1; a.push(u); b.push(v); y.push(Math.pow(u - 0.5, 2) * 10 + v * 0.1); }
  const f = (key, values) => ({ key, values, min: 0, max: 1 });
  const r = L.rankSettings([f("b", b), f("a", a)], y);
  assert.deepEqual(r.map((x) => x.key), ["a", "b"]);
  assert.ok(r[0].eta2 > 0.9 && r[0].eta2 <= 1); // a curved effect a straight-line correlation would miss
  assert.ok(r[1].eta2 >= 0 && r[1].eta2 < 0.1);
  const none = L.rankSettings([f("b", b), f("a", a)], y.map(() => null));
  assert.deepEqual(none.map((x) => [x.key, x.eta2]), [["b", null], ["a", null]]); // nothing to rank: given order kept
});
