// Pure-function tests for site/explorer/plume.js. Run: node --test site/explorer/plume.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { math: M } = require("./plume.js");

// Deterministic generator (mulberry32) so every run sees the same points.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function cloud(n, seed) {
  const r = rng(seed);
  const x = new Float32Array(n), y = new Float32Array(n), z = new Float32Array(n);
  for (let i = 0; i < n; i++) { x[i] = r() * 10 - 5; y[i] = r() * 6 - 1; z[i] = r() * 8 - 4; }
  return { x, y, z, n };
}

const close = (a, b, eps = 1e-6, msg) => assert.ok(Math.abs(a - b) <= eps, msg || `${a} != ${b} (±${eps})`);

test("2-D projection of known points", () => {
  const cam = { mode: "2d", tx: 0, ty: 0, tz: 0, span: 1, yaw: 0, pitch: 0 };
  // 200 x 100 viewport: half of the short side (50 px) is one `span`.
  let p = M.worldToScreen(0, 0, 0, cam, 200, 100);
  assert.deepEqual([p.x, p.y], [100, 50]);
  p = M.worldToScreen(1, 0, 0, cam, 200, 100);
  assert.deepEqual([p.x, p.y], [150, 50]);
  p = M.worldToScreen(0, 1, 0, cam, 200, 100);
  assert.deepEqual([p.x, p.y], [100, 0]);   // +y is up on screen
  p = M.worldToScreen(3, -2, 99, { ...cam, tx: 1, ty: -1, span: 2 }, 200, 100);
  assert.deepEqual([p.x, p.y], [150, 75]);  // z is ignored in 2-D
  const w = M.screenToWorld2D(150, 75, { ...cam, tx: 1, ty: -1, span: 2 }, 200, 100);
  close(w.x, 3); close(w.y, -2);
});

test("3-D projection of known points, and agreement with the GPU matrix", () => {
  const cam = { mode: "3d", tx: 0, ty: 0, tz: 0, span: 1, yaw: 0, pitch: 0 };
  // yaw = pitch = 0: the eye is on +z looking at the origin; +x right, +y up.
  let p = M.worldToScreen(0, 0, 0, cam, 200, 100);
  close(p.x, 100); close(p.y, 50);
  p = M.worldToScreen(1, 0, 0, cam, 200, 100);   // at the target depth one span = 50 px
  close(p.x, 150, 1e-9); close(p.y, 50, 1e-9);
  p = M.worldToScreen(0, 0, 1, cam, 200, 100);   // nearer, still on the axis
  close(p.x, 100); close(p.y, 50);
  const near = M.worldToScreen(1, 0, 1, cam, 200, 100);
  assert.ok(near.x > 150, "a nearer point is further from the centre (perspective)");
  // Quarter turn of yaw: +x now points at the eye, so it projects onto the centre.
  p = M.worldToScreen(1, 0, 0, { ...cam, yaw: Math.PI / 2 }, 200, 100);
  close(p.x, 100, 1e-9); close(p.y, 50, 1e-9);

  // worldToScreen (CPU) and the view-projection matrix (GPU) put random points at the same pixel.
  const r = rng(7);
  const W = 640, H = 360;
  for (let k = 0; k < 200; k++) {
    const c = { mode: "3d", tx: r() - 0.5, ty: r() - 0.5, tz: r() - 0.5, span: 1 + r() * 4, yaw: r() * 6.28, pitch: (r() - 0.5) * 3 };
    const vp = M.getViewProjectionMatrix(c, W, H, 5);
    const X = r() * 4 - 2, Y = r() * 4 - 2, Z = r() * 4 - 2;
    const s = M.worldToScreen(X, Y, Z, c, W, H);
    const cx = vp[0] * X + vp[4] * Y + vp[8] * Z + vp[12];
    const cy = vp[1] * X + vp[5] * Y + vp[9] * Z + vp[13];
    const cw = vp[3] * X + vp[7] * Y + vp[11] * Z + vp[15];
    if (!s.visible) { assert.ok(cw <= s.depth + 1e-3 || cw < 1e-3); continue; }
    close(cw, s.depth, 1e-3 * Math.max(1, s.depth));
    close((cx / cw * 0.5 + 0.5) * W, s.x, 1e-2);
    close((0.5 - cy / cw * 0.5) * H, s.y, 1e-2);
  }
});

test("camera state round-trips exactly and interpolates between its ends", () => {
  const a = { mode: "3d", tx: 0.125, ty: -3.5, tz: 2.75, span: 4.2, yaw: 3.0, pitch: 0.4 };
  const b = M.cloneCamera(JSON.parse(JSON.stringify(M.cloneCamera(a))));
  assert.deepEqual(b, a);
  assert.deepEqual(M.cloneCamera(b), b);
  const c = { mode: "3d", tx: 1, ty: 1, tz: 1, span: 1, yaw: -3.0, pitch: -0.2 };
  assert.deepEqual(M.interpolateCamera(a, c, 0), a);
  const end = M.interpolateCamera(a, c, 1);
  for (const k of ["tx", "ty", "tz", "span", "pitch"]) close(end[k], c[k], 1e-12);
  close(Math.cos(end.yaw), Math.cos(c.yaw), 1e-12); close(Math.sin(end.yaw), Math.sin(c.yaw), 1e-12);
  // Yaw takes the short way round (3.0 -> -3.0 crosses pi, not zero).
  const mid = M.interpolateCamera(a, c, 0.5);
  assert.ok(Math.abs(Math.cos(mid.yaw) + 1) < 0.01, `mid yaw ${mid.yaw} should be near pi`);
  // Zoom interpolates geometrically.
  close(M.interpolateCamera({ span: 1 }, { span: 4 }, 0.5).span, 2, 1e-12);
});

test("point in polygon: convex, concave, edges and vertices", () => {
  const sq = [[0, 0], [10, 0], [10, 10], [0, 10]];
  assert.equal(M.pointInPolygon(5, 5, sq), true);
  assert.equal(M.pointInPolygon(11, 5, sq), false);
  assert.equal(M.pointInPolygon(10, 5, sq), true, "on an edge counts as inside");
  assert.equal(M.pointInPolygon(0, 0, sq), true, "on a vertex counts as inside");
  // A "U": the notch (4..6, 3..10) is outside.
  const u = [[0, 0], [10, 0], [10, 10], [6, 10], [6, 3], [4, 3], [4, 10], [0, 10]];
  assert.equal(M.pointInPolygon(5, 6, u), false, "inside the notch is outside");
  assert.equal(M.pointInPolygon(2, 8, u), true, "left arm");
  assert.equal(M.pointInPolygon(8, 8, u), true, "right arm");
  assert.equal(M.pointInPolygon(5, 1, u), true, "base");
  assert.equal(M.pointInPolygon(5, 3, u), true, "notch floor edge");
  // A ray through a vertex must not double count: (2, 3) has the ray pass (4,3) and (6,3).
  assert.equal(M.pointInPolygon(2, 3, u), true);
  assert.equal(M.pointInPolygon(-1, 3, u), false);
  // Object points work too; fewer than three vertices is never a polygon.
  assert.equal(M.pointInPolygon(1, 1, [{ x: 0, y: 0 }, { x: 3, y: 0 }, { x: 0, y: 3 }]), true);
  assert.equal(M.pointInPolygon(0, 0, [[0, 0], [1, 1]]), false);
  // Rectangle test normalises reversed corners.
  assert.equal(M.pointInRect(5, 5, { x0: 10, y0: 10, x1: 0, y1: 0 }), true);
  assert.equal(M.pointInRect(10.01, 5, { x0: 0, y0: 0, x1: 10, y1: 10 }), false);
});

test("the four selection operations", () => {
  const cur = Uint32Array.from([1, 3, 5, 7]);
  const inc = [7, 2, 3, 3, 9];
  assert.deepEqual([...M.applySelectionOp(cur, inc, "replace")], [2, 3, 7, 9]);
  assert.deepEqual([...M.applySelectionOp(cur, inc, "add")], [1, 2, 3, 5, 7, 9]);
  assert.deepEqual([...M.applySelectionOp(cur, inc, "subtract")], [1, 5]);
  assert.deepEqual([...M.applySelectionOp(cur, inc, "intersect")], [3, 7]);
  assert.deepEqual([...M.applySelectionOp(cur, [], "intersect")], []);
  assert.ok(M.applySelectionOp(cur, inc, "add") instanceof Uint32Array);
  assert.throws(() => M.applySelectionOp(cur, inc, "xor"));
});

test("undo and redo are bounded", () => {
  const h = M.createSelectionHistory(5);
  assert.equal(h.canUndo(), false);
  for (let i = 0; i < 10; i++) assert.equal(h.apply([i], "replace"), true);
  assert.equal(h.apply([9], "replace"), false, "an unchanged selection is not a new step");
  assert.equal(h.size(), 5, "history keeps at most 5 states");
  assert.deepEqual([...h.get()], [9]);
  let undos = 0;
  while (h.undo()) undos++;
  assert.equal(undos, 4);
  assert.deepEqual([...h.get()], [5], "the oldest kept state");
  assert.equal(h.undo(), false);
  assert.equal(h.redo(), true);
  assert.deepEqual([...h.get()], [6]);
  h.apply([42], "add");               // a new step discards the redo branch
  assert.equal(h.canRedo(), false);
  assert.deepEqual([...h.get()], [6, 42]);
  h.get()[0] = 999;                     // callers get a copy
  assert.deepEqual([...h.get()], [6, 42]);
});

test("focus frames a known set and keeps the viewing angle", () => {
  const pts = { x: Float32Array.from([-1, 1, 0, 50]), y: Float32Array.from([-1, 1, 0, 50]), z: Float32Array.from([0, 0, 2, 9]), n: 4 };
  const W = 400, H = 200;
  const two = M.fitCamera(pts, M.defaultCamera("2d"), W, H, [0, 1, 2], 1.15);
  close(two.tx, 0); close(two.ty, 0);
  // Height is the short side (aspect 2:1): span = half-height of the set x padding.
  close(two.span, 1 * 1.15, 1e-6);
  const start = { mode: "3d", tx: 9, ty: 9, tz: 9, span: 30, yaw: 0.9, pitch: -0.3 };
  const three = M.fitCamera(pts, start, W, H, [0, 1, 2], 1.15);
  assert.equal(three.yaw, start.yaw); assert.equal(three.pitch, start.pitch);
  close(three.tx, 0); close(three.ty, 0); close(three.tz, 1);
  for (const i of [0, 1, 2]) {
    const s = M.worldToScreen(pts.x[i], pts.y[i], pts.z[i], three, W, H);
    assert.ok(s.visible && s.x >= 0 && s.x <= W && s.y >= 0 && s.y <= H, `point ${i} in view`);
  }
  const far = M.worldToScreen(50, 50, 9, three, W, H);
  assert.ok(!far.visible || far.x > W || far.y < 0, "the point not focused on is out of frame");
});

test("box and lasso select through a 3-D volume (5,000 seeded points, brute force)", () => {
  const pts = cloud(5000, 20261218);
  const W = 800, H = 500;
  const cam = M.fitCamera(pts, { mode: "3d", tx: 0, ty: 0, tz: 0, span: 1, yaw: 0.7, pitch: 0.35 }, W, H, null, 1.15);
  const vp = M.getViewProjectionMatrix(cam, W, H, 10);
  // Independent projection through the 4x4 matrix (not worldToScreen).
  const screen = (i) => {
    const X = pts.x[i], Y = pts.y[i], Z = pts.z[i];
    const cw = vp[3] * X + vp[7] * Y + vp[11] * Z + vp[15];
    if (cw <= 0) return null;
    return [((vp[0] * X + vp[4] * Y + vp[8] * Z + vp[12]) / cw * 0.5 + 0.5) * W,
            (0.5 - (vp[1] * X + vp[5] * Y + vp[9] * Z + vp[13]) / cw * 0.5) * H, cw];
  };
  const rect = { x0: 250, y0: 120, x1: 520, y1: 380 };
  const brute = [];
  for (let i = 0; i < pts.n; i++) {
    const s = screen(i);
    if (s && s[0] >= rect.x0 && s[0] <= rect.x1 && s[1] >= rect.y0 && s[1] <= rect.y1) brute.push(i);
  }
  const got = [...M.selectInRect(pts, cam, W, H, { x0: rect.x1, y0: rect.y1, x1: rect.x0, y1: rect.y0 })];
  // Float32 matrix vs float64 maths: allow points within 0.01 px of the border to differ.
  const diff = got.filter((i) => !brute.includes(i)).concat(brute.filter((i) => !got.includes(i)));
  for (const i of diff) {
    const s = screen(i);
    const edge = Math.min(Math.abs(s[0] - rect.x0), Math.abs(s[0] - rect.x1), Math.abs(s[1] - rect.y0), Math.abs(s[1] - rect.y1));
    assert.ok(edge < 0.01, `point ${i} differs ${edge}px from the border`);
  }
  assert.ok(brute.length > 500 && brute.length < 4500, `box holds ${brute.length} points`);
  // Through the volume: the selection spans a deep range of depths, front to back.
  const depths = brute.map((i) => screen(i)[2]);
  assert.ok(Math.max(...depths) - Math.min(...depths) > 6, "front and back points are both selected");

  // A concave lasso (a "V" notch cut into a square), against the same brute force.
  const poly = [[200, 100], [600, 100], [600, 400], [400, 200], [200, 400]];
  const bruteL = [];
  for (let i = 0; i < pts.n; i++) { const s = screen(i); if (s && M.pointInPolygon(s[0], s[1], poly)) bruteL.push(i); }
  const gotL = M.selectInPolygon(pts, cam, W, H, poly);
  const setL = new Set(gotL);
  const missing = bruteL.filter((i) => !setL.has(i)).length + [...gotL].filter((i) => !bruteL.includes(i)).length;
  assert.ok(missing <= 2, `lasso differs from brute force on ${missing} points`);
  assert.ok(bruteL.length > 300);
});

test("back-to-front sort handles negative keys", () => {
  const r = rng(3);
  const n = 3000;
  const keys = new Float32Array(n);
  for (let i = 0; i < n; i++) keys[i] = (r() - 0.5) * 1000;
  keys[5] = -0; keys[6] = 0;
  const idx = new Uint32Array(n).map((_, i) => i);
  M.sortIndicesByKeyDesc(idx, keys, n, {});
  for (let k = 1; k < n; k++) assert.ok(keys[idx[k - 1]] >= keys[idx[k]], `order broken at ${k}`);
  assert.equal(new Set(idx).size, n, "a permutation");
});

test("label placement hides labels that overlap an earlier one", () => {
  const vis = M.placeLabels([
    { x: 100, y: 100, width: 60, height: 16 },
    { x: 120, y: 104, width: 60, height: 16 },   // overlaps the first
    { x: 300, y: 100, width: 60, height: 16 },
    { x: 100, y: 130, width: 60, height: 16 },   // below, clear of the first
    { x: 0, y: 0, width: 60, height: 16, visible: false }
  ], 4);
  assert.deepEqual(vis, [true, false, true, true, false]);
});

test("grid picking finds the nearest point at any zoom", () => {
  const pts = cloud(5000, 99);
  const W = 500, H = 400;
  for (const span of [0.05, 1, 6, 40]) {
    const cam = { mode: "2d", tx: 0.3, ty: 1.1, tz: 0, span, yaw: 0, pitch: 0 };
    const grid = M.createSpatialGrid(W, H, 16);
    grid.rebuild(pts, cam, W, H);
    const r = rng(span * 100);
    for (let k = 0; k < 50; k++) {
      const mx = r() * W, my = r() * H;
      const got = grid.pick(mx, my, 5, null, null, false);
      const hitR = Math.max(6, 0.5 * 5 + 4); // the hit radius plume.js uses: point radius + 4 px, at least 6
      let best = null, bd = Infinity;
      for (let i = 0; i < pts.n; i++) {
        const s = M.worldToScreen(pts.x[i], pts.y[i], 0, cam, W, H);
        const d = Math.hypot(s.x - mx, s.y - my);
        if (d <= hitR && d < bd - 1e-9) { bd = d; best = i; }
      }
      if (best === null) assert.equal(got, null, "empty space picks null");
      else {
        const s = M.worldToScreen(pts.x[got], pts.y[got], 0, cam, W, H);
        close(Math.hypot(s.x - mx, s.y - my), bd, 1e-3);
      }
    }
  }
});

test("loads without a DOM and refuses to create a view there", () => {
  const P = require("./plume.js");
  assert.equal(typeof P.create, "function");
  assert.equal(globalThis.KalosPlume, P);
  assert.throws(() => P.create(null), /DOM/);
});
