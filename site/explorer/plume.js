/* KalosPlume — dependency-free WebGL 2 / Canvas 2D point-cloud renderer.
   Exposes global `KalosPlume` in browsers and `module.exports` in Node. */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.KalosPlume = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const TAU = Math.PI * 2;
  const FOV_RAD = (36 * Math.PI) / 180;
  const TAN_HALF_FOV = Math.tan(FOV_RAD * 0.5);
  const PITCH_LIMIT = Math.PI * 0.5 - 0.015;
  const ANIM_MS = 300;
  const DEFAULT_MAX_HISTORY = 50;
  const DEFAULT_MAX_PNG_DIM = 8192;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeOutCubic(t) {
    const u = 1 - clamp(t, 0, 1);
    return 1 - u * u * u;
  }

  function normalizeAngleDelta(a, b) {
    let d = (b - a) % TAU;
    if (d > Math.PI) d -= TAU;
    if (d < -Math.PI) d += TAU;
    return d;
  }

  function defaultCamera(mode) {
    return {
      mode: mode === "3d" ? "3d" : "2d",
      tx: 0,
      ty: 0,
      tz: 0,
      span: 1,
      yaw: 0.55,
      pitch: 0.38
    };
  }

  function cloneCamera(cam) {
    return {
      mode: cam && cam.mode === "3d" ? "3d" : "2d",
      tx: Number(cam && cam.tx) || 0,
      ty: Number(cam && cam.ty) || 0,
      tz: Number(cam && cam.tz) || 0,
      span: cam && cam.span > 0 && Number.isFinite(cam.span) ? cam.span : 1,
      yaw: Number.isFinite(cam && cam.yaw) ? cam.yaw : 0.55,
      pitch: clamp(Number.isFinite(cam && cam.pitch) ? cam.pitch : 0.38, -PITCH_LIMIT, PITCH_LIMIT)
    };
  }

  function interpolateCamera(camA, camB, t) {
    const k = clamp(t, 0, 1);
    const a = cloneCamera(camA);
    const b = cloneCamera(camB);
    return {
      mode: k < 0.5 ? a.mode : b.mode,
      tx: lerp(a.tx, b.tx, k),
      ty: lerp(a.ty, b.ty, k),
      tz: lerp(a.tz, b.tz, k),
      span: Math.max(1e-6, Math.exp(lerp(Math.log(a.span), Math.log(b.span), k))),
      yaw: a.yaw + normalizeAngleDelta(a.yaw, b.yaw) * k,
      pitch: clamp(lerp(a.pitch, b.pitch, k), -PITCH_LIMIT, PITCH_LIMIT)
    };
  }

  function computeBounds(points, indices) {
    if (!points || !points.n || !points.x || !points.y) {
      return {
        minX: -1, maxX: 1, minY: -1, maxY: 1, minZ: -1, maxZ: 1,
        cx: 0, cy: 0, cz: 0, hx: 1, hy: 1, hz: 1, radius: Math.SQRT2, count: 0
      };
    }
    const { x, y, z, n } = points;
    const hasZ = Boolean(z);
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;
    let count = 0;

    const visit = (i) => {
      if (i < 0 || i >= n) return;
      const px = x[i];
      const py = y[i];
      const pz = hasZ ? z[i] : 0;
      if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) return;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
      if (pz < minZ) minZ = pz;
      if (pz > maxZ) maxZ = pz;
      count++;
    };

    if (indices) {
      for (let k = 0; k < indices.length; k++) visit(indices[k]);
    } else {
      for (let i = 0; i < n; i++) visit(i);
    }

    if (count === 0) {
      return {
        minX: -1, maxX: 1, minY: -1, maxY: 1, minZ: -1, maxZ: 1,
        cx: 0, cy: 0, cz: 0, hx: 1, hy: 1, hz: 1, radius: Math.SQRT2, count: 0
      };
    }

    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const cz = 0.5 * (minZ + maxZ);
    const hx = 0.5 * (maxX - minX);
    const hy = 0.5 * (maxY - minY);
    const hz = 0.5 * (maxZ - minZ);
    const radius = Math.hypot(hx, hy, hz);
    return { minX, maxX, minY, maxY, minZ, maxZ, cx, cy, cz, hx, hy, hz, radius, count };
  }

  function getCameraBasis(cam) {
    const c = cloneCamera(cam);
    if (c.mode !== "3d") {
      return {
        right: [1, 0, 0],
        up: [0, 1, 0],
        forward: [0, 0, 1],
        dist: c.span / TAN_HALF_FOV,
        tanHalfFov: TAN_HALF_FOV
      };
    }
    const cy = Math.cos(c.yaw);
    const sy = Math.sin(c.yaw);
    const cp = Math.cos(c.pitch);
    const sp = Math.sin(c.pitch);
    const forward = [cp * sy, sp, cp * cy];
    const right = [cy, 0, -sy];
    const up = [-sp * sy, cp, -sp * cy];
    return {
      right,
      up,
      forward,
      dist: c.span / TAN_HALF_FOV,
      tanHalfFov: TAN_HALF_FOV
    };
  }

  function getViewMatrix(cam) {
    const c = cloneCamera(cam);
    const m = new Float32Array(16);
    if (c.mode !== "3d") {
      m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
      m[12] = -c.tx;
      m[13] = -c.ty;
      return m;
    }
    const { right, up, forward, dist } = getCameraBasis(c);
    const ex = c.tx + forward[0] * dist;
    const ey = c.ty + forward[1] * dist;
    const ez = c.tz + forward[2] * dist;

    m[0] = right[0]; m[4] = right[1]; m[8] = right[2];
    m[1] = up[0];    m[5] = up[1];    m[9] = up[2];
    m[2] = forward[0]; m[6] = forward[1]; m[10] = forward[2];
    m[3] = 0; m[7] = 0; m[11] = 0;
    m[12] = -(right[0] * ex + right[1] * ey + right[2] * ez);
    m[13] = -(up[0] * ex + up[1] * ey + up[2] * ez);
    m[14] = -(forward[0] * ex + forward[1] * ey + forward[2] * ez);
    m[15] = 1;
    return m;
  }

  function getProjectionMatrix(cam, width, height, sceneRadius) {
    const c = cloneCamera(cam);
    const w = Math.max(1, width || 1);
    const h = Math.max(1, height || 1);
    const halfMin = Math.min(w, h) * 0.5;
    const aspectX = (w * 0.5) / halfMin;
    const aspectY = (h * 0.5) / halfMin;
    const m = new Float32Array(16);

    if (c.mode !== "3d") {
      m[0] = 1 / (c.span * aspectX);
      m[5] = 1 / (c.span * aspectY);
      m[10] = 0;
      m[15] = 1;
      return m;
    }

    const dist = c.span / TAN_HALF_FOV;
    const r = Math.max(sceneRadius || 0, c.span);
    const near = Math.max(dist * 0.01, 1e-5);
    const far = Math.max(dist + r * 8, dist * 20);
    const sx = 1 / (TAN_HALF_FOV * aspectX);
    const sy = 1 / (TAN_HALF_FOV * aspectY);

    m[0] = sx;
    m[5] = sy;
    m[10] = -(far + near) / (far - near);
    m[11] = -1;
    m[14] = -(2 * far * near) / (far - near);
    m[15] = 0;
    return m;
  }

  function multiplyMat4(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4];
      const b1 = b[col * 4 + 1];
      const b2 = b[col * 4 + 2];
      const b3 = b[col * 4 + 3];
      out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function getViewProjectionMatrix(cam, width, height, sceneRadius) {
    const v = getViewMatrix(cam);
    const p = getProjectionMatrix(cam, width, height, sceneRadius);
    return multiplyMat4(p, v);
  }

  function worldToScreen(x, y, z, cam, width, height) {
    const w = Math.max(1, width || 1);
    const h = Math.max(1, height || 1);
    const halfMin = Math.min(w, h) * 0.5;
    const c = cloneCamera(cam);

    if (c.mode !== "3d") {
      const scale = halfMin / c.span;
      return {
        x: w * 0.5 + (x - c.tx) * scale,
        y: h * 0.5 - (y - c.ty) * scale,
        depth: 0,
        visible: Number.isFinite(x) && Number.isFinite(y)
      };
    }

    const { right, up, forward, dist } = getCameraBasis(c);
    const dx = x - c.tx;
    const dy = y - c.ty;
    const dz = (z || 0) - c.tz;
    const vx = dx * right[0] + dy * right[1] + dz * right[2];
    const vy = dx * up[0] + dy * up[1] + dz * up[2];
    const vz = dx * forward[0] + dy * forward[1] + dz * forward[2];
    const depth = dist - vz;
    const near = Math.max(dist * 0.01, 1e-5);
    if (!(depth > near) || !Number.isFinite(depth)) {
      return { x: NaN, y: NaN, depth, visible: false };
    }
    const scale = halfMin / (depth * TAN_HALF_FOV);
    return {
      x: w * 0.5 + vx * scale,
      y: h * 0.5 - vy * scale,
      depth,
      visible: true
    };
  }

  function screenToWorld2D(sx, sy, cam, width, height) {
    const w = Math.max(1, width || 1);
    const h = Math.max(1, height || 1);
    const halfMin = Math.min(w, h) * 0.5;
    const c = cloneCamera(cam);
    const scale = halfMin / c.span;
    return {
      x: c.tx + (sx - w * 0.5) / scale,
      y: c.ty - (sy - h * 0.5) / scale
    };
  }

  function fitCamera(points, cam, width, height, indices, padding) {
    const pad = padding > 0 ? padding : 1.15;
    const w = Math.max(1, width || 1);
    const h = Math.max(1, height || 1);
    const halfMin = Math.min(w, h) * 0.5;
    const aspectX = (w * 0.5) / halfMin;
    const aspectY = (h * 0.5) / halfMin;
    const c = cloneCamera(cam);
    const bounds = computeBounds(points, indices);
    const allBounds = indices ? computeBounds(points, null) : bounds;

    if (bounds.count === 0) {
      return c;
    }

    c.tx = bounds.cx;
    c.ty = bounds.cy;
    c.tz = bounds.cz;

    if (c.mode !== "3d") {
      let span = Math.max(bounds.hx / aspectX, bounds.hy / aspectY) * pad;
      if (!(span > 1e-6)) {
        span = allBounds.radius > 1e-6 ? allBounds.radius * 0.12 : 1;
      }
      c.span = span;
      return c;
    }

    const { right, up, forward } = getCameraBasis(c);
    const { x, y, z, n } = points;
    const hasZ = Boolean(z);
    let reqSpan = 0;

    const visit = (i) => {
      if (i < 0 || i >= n) return;
      const px = x[i];
      const py = y[i];
      const pz = hasZ ? z[i] : 0;
      if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) return;
      const dx = px - c.tx;
      const dy = py - c.ty;
      const dz = pz - c.tz;
      const vx = Math.abs(dx * right[0] + dy * right[1] + dz * right[2]);
      const vy = Math.abs(dx * up[0] + dy * up[1] + dz * up[2]);
      const vz = dx * forward[0] + dy * forward[1] + dz * forward[2];
      const needed = vz * TAN_HALF_FOV + pad * Math.max(vx / aspectX, vy / aspectY);
      if (needed > reqSpan) reqSpan = needed;
    };

    if (indices) {
      for (let k = 0; k < indices.length; k++) visit(indices[k]);
    } else {
      for (let i = 0; i < n; i++) visit(i);
    }

    if (!(reqSpan > 1e-6)) {
      reqSpan = allBounds.radius > 1e-6 ? allBounds.radius * 0.12 : 1;
    }
    c.span = reqSpan;
    return c;
  }

  function pointOnSegment(px, py, ax, ay, bx, by, eps) {
    const cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    const scale = Math.abs(bx - ax) + Math.abs(by - ay) + 1;
    if (Math.abs(cross) > eps * scale) return false;
    return (
      px >= Math.min(ax, bx) - eps &&
      px <= Math.max(ax, bx) + eps &&
      py >= Math.min(ay, by) - eps &&
      py <= Math.max(ay, by) + eps
    );
  }

  function getPolyXY(pt) {
    return Array.isArray(pt) ? [pt[0], pt[1]] : [pt.x, pt.y];
  }

  function pointInPolygon(px, py, poly) {
    if (!poly || poly.length < 3) return false;
    const eps = 1e-9;
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = getPolyXY(poly[i]);
      const [xj, yj] = getPolyXY(poly[j]);
      if (pointOnSegment(px, py, xj, yj, xi, yi, eps)) {
        return true;
      }
      const intersect = (yi > py) !== (yj > py) &&
        px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function normalizeRect(rect) {
    const x0 = Math.min(rect.x0, rect.x1);
    const x1 = Math.max(rect.x0, rect.x1);
    const y0 = Math.min(rect.y0, rect.y1);
    const y1 = Math.max(rect.y0, rect.y1);
    return { x0, y0, x1, y1 };
  }

  function pointInRect(px, py, rect) {
    const r = normalizeRect(rect);
    return px >= r.x0 && px <= r.x1 && py >= r.y0 && py <= r.y1;
  }

  function selectInRect(points, cam, width, height, rect) {
    if (!points || !points.n) return new Uint32Array(0);
    const r = normalizeRect(rect);
    const { x, y, z, n } = points;
    const hasZ = Boolean(z);
    const hits = [];
    const c = cloneCamera(cam);

    if (c.mode !== "3d") {
      const w = Math.max(1, width || 1);
      const h = Math.max(1, height || 1);
      const scale = (Math.min(w, h) * 0.5) / c.span;
      const hx = w * 0.5;
      const hy = h * 0.5;
      for (let i = 0; i < n; i++) {
        const px = x[i];
        const py = y[i];
        if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
        const sx = hx + (px - c.tx) * scale;
        const sy = hy - (py - c.ty) * scale;
        if (sx >= r.x0 && sx <= r.x1 && sy >= r.y0 && sy <= r.y1) hits.push(i);
      }
      return new Uint32Array(hits);
    }

    for (let i = 0; i < n; i++) {
      const p = worldToScreen(x[i], y[i], hasZ ? z[i] : 0, c, width, height);
      if (p.visible && p.x >= r.x0 && p.x <= r.x1 && p.y >= r.y0 && p.y <= r.y1) {
        hits.push(i);
      }
    }
    return new Uint32Array(hits);
  }

  function selectInPolygon(points, cam, width, height, poly) {
    if (!points || !points.n || !poly || poly.length < 3) return new Uint32Array(0);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let k = 0; k < poly.length; k++) {
      const [px, py] = getPolyXY(poly[k]);
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    const { x, y, z, n } = points;
    const hasZ = Boolean(z);
    const hits = [];
    const c = cloneCamera(cam);

    for (let i = 0; i < n; i++) {
      const p = worldToScreen(x[i], y[i], hasZ ? z[i] : 0, c, width, height);
      if (!p.visible) continue;
      if (p.x < minX || p.x > maxX || p.y < minY || p.y > maxY) continue;
      if (pointInPolygon(p.x, p.y, poly)) hits.push(i);
    }
    return new Uint32Array(hits);
  }

  function toSortedUniqueUint32(indices) {
    if (!indices || indices.length === 0) return new Uint32Array(0);
    const arr = indices instanceof Uint32Array ? new Uint32Array(indices) : Uint32Array.from(indices);
    arr.sort();
    let write = 0;
    for (let i = 0; i < arr.length; i++) {
      if (i === 0 || arr[i] !== arr[i - 1]) {
        arr[write++] = arr[i];
      }
    }
    return write === arr.length ? arr : arr.slice(0, write);
  }

  function selectionEquals(a, b) {
    if (a === b) return true;
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }

  function applySelectionOp(current, incoming, mode) {
    const cur = toSortedUniqueUint32(current);
    const inc = toSortedUniqueUint32(incoming);
    const op = mode || "replace";

    if (op === "replace") return inc;
    if (op === "add") {
      const out = [];
      let i = 0, j = 0;
      while (i < cur.length && j < inc.length) {
        if (cur[i] < inc[j]) out.push(cur[i++]);
        else if (inc[j] < cur[i]) out.push(inc[j++]);
        else { out.push(cur[i]); i++; j++; }
      }
      while (i < cur.length) out.push(cur[i++]);
      while (j < inc.length) out.push(inc[j++]);
      return new Uint32Array(out);
    }
    if (op === "subtract") {
      const out = [];
      let i = 0, j = 0;
      while (i < cur.length && j < inc.length) {
        if (cur[i] < inc[j]) out.push(cur[i++]);
        else if (inc[j] < cur[i]) j++;
        else { i++; j++; }
      }
      while (i < cur.length) out.push(cur[i++]);
      return new Uint32Array(out);
    }
    if (op === "intersect") {
      const out = [];
      let i = 0, j = 0;
      while (i < cur.length && j < inc.length) {
        if (cur[i] < inc[j]) i++;
        else if (inc[j] < cur[i]) j++;
        else { out.push(cur[i]); i++; j++; }
      }
      return new Uint32Array(out);
    }
    throw new Error(`Unknown selection mode: ${op}`);
  }

  function createSelectionHistory(maxHistory) {
    const limit = Math.max(2, Math.floor(maxHistory || DEFAULT_MAX_HISTORY));
    const stack = [new Uint32Array(0)];
    let index = 0;

    return {
      get() {
        return new Uint32Array(stack[index]);
      },
      apply(incoming, mode) {
        const next = applySelectionOp(stack[index], incoming, mode);
        if (selectionEquals(next, stack[index])) return false;
        stack.length = index + 1;
        stack.push(next);
        if (stack.length > limit) {
          stack.shift();
        }
        index = stack.length - 1;
        return true;
      },
      undo() {
        if (index <= 0) return false;
        index--;
        return true;
      },
      redo() {
        if (index >= stack.length - 1) return false;
        index++;
        return true;
      },
      canUndo() {
        return index > 0;
      },
      canRedo() {
        return index < stack.length - 1;
      },
      size() {
        return stack.length;
      },
      reset() {
        stack.length = 1;
        stack[0] = new Uint32Array(0);
        index = 0;
      }
    };
  }

  function placeLabels(boxes, padding) {
    const pad = Number.isFinite(padding) ? padding : 4;
    const placed = [];
    const visible = new Array(boxes.length).fill(false);

    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (!b || b.visible === false || !(b.width > 0) || !(b.height > 0)) continue;
      const x0 = b.x - b.width * 0.5 - pad * 0.5;
      const x1 = b.x + b.width * 0.5 + pad * 0.5;
      const y0 = b.y - b.height * 0.5 - pad * 0.5;
      const y1 = b.y + b.height * 0.5 + pad * 0.5;

      let overlaps = false;
      for (let j = 0; j < placed.length; j++) {
        const p = placed[j];
        if (x0 < p.x1 && x1 > p.x0 && y0 < p.y1 && y1 > p.y0) {
          overlaps = true;
          break;
        }
      }
      if (!overlaps) {
        placed.push({ x0, y0, x1, y1 });
        visible[i] = true;
      }
    }
    return visible;
  }

  function createSpatialGrid(width, height, cellPx) {
    const cell = Math.max(8, cellPx || 16);
    const cols = Math.max(1, Math.ceil(Math.max(1, width) / cell));
    const rows = Math.max(1, Math.ceil(Math.max(1, height) / cell));
    let heads = new Int32Array(cols * rows);
    heads.fill(-1);
    let next = new Int32Array(0);
    let sx = new Float32Array(0);
    let sy = new Float32Array(0);
    let sz = new Float32Array(0);
    let count = 0;

    return {
      cell,
      cols,
      rows,
      rebuild(points, cam, w, h) {
        const n = points ? points.n : 0;
        count = n;
        const newCols = Math.max(1, Math.ceil(Math.max(1, w) / cell));
        const newRows = Math.max(1, Math.ceil(Math.max(1, h) / cell));
        if (newCols * newRows !== heads.length) {
          heads = new Int32Array(newCols * newRows);
        }
        this.cols = newCols;
        this.rows = newRows;
        heads.fill(-1);

        if (next.length < n) {
          next = new Int32Array(n);
          sx = new Float32Array(n);
          sy = new Float32Array(n);
          sz = new Float32Array(n);
        }
        if (!points || n === 0) return;

        const { x, y, z } = points;
        const hasZ = Boolean(z);
        const c = cloneCamera(cam);
        for (let i = 0; i < n; i++) {
          const p = worldToScreen(x[i], y[i], hasZ ? z[i] : 0, c, w, h);
          if (!p.visible || p.x < -cell || p.x > w + cell || p.y < -cell || p.y > h + cell) {
            sx[i] = NaN;
            next[i] = -1;
            continue;
          }
          sx[i] = p.x;
          sy[i] = p.y;
          sz[i] = p.depth;
          const gx = clamp((p.x / cell) | 0, 0, newCols - 1);
          const gy = clamp((p.y / cell) | 0, 0, newRows - 1);
          const bucket = gy * newCols + gx;
          next[i] = heads[bucket];
          heads[bucket] = i;
        }
      },
      pick(mx, my, baseSize, sizes, selectedMask, mode3d) {
        if (count === 0) return null;
        const maxR = Math.max(6, baseSize * 1.5 + 5);
        const gx0 = clamp(((mx - maxR) / cell) | 0, 0, this.cols - 1);
        const gx1 = clamp(((mx + maxR) / cell) | 0, 0, this.cols - 1);
        const gy0 = clamp(((my - maxR) / cell) | 0, 0, this.rows - 1);
        const gy1 = clamp(((my + maxR) / cell) | 0, 0, this.rows - 1);

        let best = -1;
        let bestScore = Infinity;
        let bestSel = -1;

        for (let gy = gy0; gy <= gy1; gy++) {
          const rowOff = gy * this.cols;
          for (let gx = gx0; gx <= gx1; gx++) {
            let idx = heads[rowOff + gx];
            while (idx !== -1) {
              const px = sx[idx];
              if (Number.isFinite(px)) {
                const dx = px - mx;
                const dy = sy[idx] - my;
                const r = 0.5 * baseSize * (sizes ? sizes[idx] : 1);
                const hitR = Math.max(6, r + 4);
                const d2 = dx * dx + dy * dy;
                if (d2 <= hitR * hitR) {
                  const isSel = selectedMask && selectedMask[idx] ? 1 : 0;
                  const normD = Math.sqrt(d2) / hitR;
                  const depthTie = mode3d ? sz[idx] * 1e-4 : -idx * 1e-8;
                  const score = normD + depthTie;
                  if (isSel > bestSel || (isSel === bestSel && score < bestScore)) {
                    bestSel = isSel;
                    bestScore = score;
                    best = idx;
                  }
                }
              }
              idx = next[idx];
            }
          }
        }
        return best >= 0 ? best : null;
      }
    };
  }

  // Sort `indices[0..count)` so that keys[indices[k]] is non-increasing (largest key first).
  // LSD radix sort on the IEEE-754 bit pattern, made order-preserving for negative values too.
  // Used to draw 3-D points back to front (key = distance from the eye).
  function sortIndicesByKeyDesc(indices, keys, count, scratch) {
    const s = scratch || {};
    if (count <= 1) return indices;
    if (!s.buf || s.buf.length < count) {
      s.buf = new Uint32Array(count);
      s.k0 = new Uint32Array(count);
      s.k1 = new Uint32Array(count);
    }
    const f32 = new Float32Array(1);
    const u32 = new Uint32Array(f32.buffer);
    let k = s.k0;
    let kb = s.k1;
    let src = indices;
    let dst = s.buf;
    for (let i = 0; i < count; i++) {
      f32[0] = keys[indices[i]];
      const b = u32[0];
      // Ascending-orderable key, then inverted for descending order.
      const asc = (b & 0x80000000) ? (~b >>> 0) : ((b | 0x80000000) >>> 0);
      k[i] = (~asc) >>> 0;
    }
    const counts = new Uint32Array(256);
    for (let shift = 0; shift < 32; shift += 8) {
      counts.fill(0);
      for (let i = 0; i < count; i++) counts[(k[i] >>> shift) & 0xff]++;
      let sum = 0;
      for (let b = 0; b < 256; b++) { const c = counts[b]; counts[b] = sum; sum += c; }
      for (let i = 0; i < count; i++) {
        const pos = counts[(k[i] >>> shift) & 0xff]++;
        dst[pos] = src[i];
        kb[pos] = k[i];
      }
      const ts = src; src = dst; dst = ts;
      const tk = k; k = kb; kb = tk;
    }
    // Four passes: the result is back in `indices` (src === indices again).
    return indices;
  }

  const math = {
    clamp,
    lerp,
    easeOutCubic,
    defaultCamera,
    cloneCamera,
    interpolateCamera,
    computeBounds,
    getCameraBasis,
    getViewMatrix,
    getProjectionMatrix,
    getViewProjectionMatrix,
    worldToScreen,
    screenToWorld2D,
    fitCamera,
    pointInPolygon,
    pointInRect,
    selectInRect,
    selectInPolygon,
    applySelectionOp,
    createSelectionHistory,
    placeLabels,
    createSpatialGrid,
    sortIndicesByKeyDesc
  };

  // --- Browser Renderer ---

  const VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in float aSize;

uniform mat4 uViewProj;
uniform float uPointSize;
uniform float uDpr;
uniform float uSelectedPass;

out vec4 vColor;
out float vFillPx;
out float vTotalPx;

void main() {
  gl_Position = uViewProj * vec4(aPos, 1.0);
  float fillPx = max(1.5, uPointSize * aSize) * uDpr;
  float ringPad = uSelectedPass > 0.5 ? (6.0 * uDpr) : (2.0 * uDpr);
  float totalPx = fillPx + ringPad;
  gl_PointSize = totalPx;
  vColor = aColor;
  vFillPx = fillPx;
  vTotalPx = totalPx;
}`;

  const FRAG_SRC = `#version 300 es
precision highp float;
in vec4 vColor;
in float vFillPx;
in float vTotalPx;

uniform float uAlphaScale;
uniform float uSelectedPass;
uniform float uDpr;
uniform vec4 uBgColor;
uniform vec4 uInkColor;

out vec4 fragColor;

void main() {
  float distPx = length(gl_PointCoord - vec2(0.5)) * vTotalPx;
  float fillR = 0.5 * vFillPx;
  if (uSelectedPass < 0.5) {
    float outerR = fillR + 0.75;
    if (distPx > outerR) discard;
    float aa = 1.0 - smoothstep(max(0.0, fillR - 0.75), outerR, distPx);
    float a = vColor.a * uAlphaScale * aa;
    if (a <= 0.002) discard;
    fragColor = vec4(vColor.rgb, a);
  } else {
    float gapR = fillR + 1.25 * uDpr;
    float ringR = fillR + 2.75 * uDpr;
    if (distPx > ringR) discard;
    vec3 col = vColor.rgb;
    float a = vColor.a * uAlphaScale;
    if (distPx > fillR) {
      float tGap = smoothstep(fillR - 0.5, fillR + 0.5, distPx);
      col = mix(col, uBgColor.rgb, tGap);
      a = mix(a, 1.0, tGap);
    }
    if (distPx > gapR - 0.5) {
      float tRing = smoothstep(gapR - 0.5, gapR + 0.5, distPx);
      col = mix(col, uInkColor.rgb, tRing);
      a = mix(a, 1.0, tRing);
    }
    float outerAA = 1.0 - smoothstep(ringR - 0.75, ringR, distPx);
    a *= outerAA;
    if (a <= 0.002) discard;
    fragColor = vec4(col, a);
  }
}`;

  function parseCssColor(cssValue, scratchCtx) {
    if (!cssValue || !scratchCtx) return [0, 0, 0, 1];
    scratchCtx.clearRect(0, 0, 1, 1);
    scratchCtx.fillStyle = "rgba(0,0,0,0)";
    scratchCtx.fillStyle = cssValue;
    scratchCtx.fillRect(0, 0, 1, 1);
    const d = scratchCtx.getImageData(0, 0, 1, 1).data;
    return [d[0] / 255, d[1] / 255, d[2] / 255, d[3] / 255];
  }

  function create(hostElement, options) {
    if (typeof document === "undefined" || !hostElement) {
      throw new Error("KalosPlume.create requires a DOM hostElement");
    }
    const opts = options || {};
    const callbacks = {
      onPick: typeof opts.onPick === "function" ? opts.onPick : null,
      onSelect: typeof opts.onSelect === "function" ? opts.onSelect : null,
      onCamera: typeof opts.onCamera === "function" ? opts.onCamera : null,
      onRenderer: typeof opts.onRenderer === "function" ? opts.onRenderer : null,
      onLabel: typeof opts.onLabel === "function" ? opts.onLabel : null
    };

    hostElement.classList.add("plume-host");
    if (!hostElement.hasAttribute("tabindex")) hostElement.setAttribute("tabindex", "0");
    if (!hostElement.hasAttribute("role")) hostElement.setAttribute("role", "application");
    if (opts.ariaLabel) {
      hostElement.setAttribute("aria-label", opts.ariaLabel);
    } else if (!hostElement.hasAttribute("aria-label")) {
      hostElement.setAttribute("aria-label", "Point cloud explorer");
    }

    let plotCanvas = document.createElement("canvas");
    plotCanvas.className = "plume-canvas";
    const hudCanvas = document.createElement("canvas");
    hudCanvas.className = "plume-hud";
    const boxEl = document.createElement("div");
    boxEl.className = "plume-box";
    boxEl.hidden = true;
    const labelsEl = document.createElement("div");
    labelsEl.className = "plume-labels";

    hostElement.appendChild(plotCanvas);
    hostElement.appendChild(hudCanvas);
    hostElement.appendChild(boxEl);
    hostElement.appendChild(labelsEl);

    const hudCtx = hudCanvas.getContext("2d");
    const colorScratch = document.createElement("canvas");
    colorScratch.width = 1;
    colorScratch.height = 1;
    const colorScratchCtx = colorScratch.getContext("2d", { willReadFrequently: true });

    let destroyed = false;
    let width = Math.max(1, hostElement.clientWidth || 1);
    let height = Math.max(1, hostElement.clientHeight || 1);
    let dpr = typeof window !== "undefined" && window.devicePixelRatio ? window.devicePixelRatio : 1;

    const theme = {
      bg: "",
      ink: "",
      line: "",
      brand: "",
      textMuted: "",
      edgeStrong: "",
      fontMono: "",
      fontSans: "",
      labelSizePx: 11,
      bgRgba: [1, 1, 1, 1],
      inkRgba: [0, 0, 0, 1]
    };

    const display = {
      pointSize: null,
      opacity: 1,
      labels: true
    };

    function getBasePointSize() {
      if (Number.isFinite(display.pointSize) && display.pointSize > 0) {
        return display.pointSize;
      }
      return Math.max(3, Math.round(theme.labelSizePx * 0.45));
    }

    function refreshTheme() {
      if (destroyed) return;
      const cs = getComputedStyle(hostElement);
      const tok = (name) => cs.getPropertyValue(name).trim();
      const docCs = getComputedStyle(document.documentElement);
      const readTok = (name) => tok(name) || docCs.getPropertyValue(name).trim();

      theme.bg = readTok("--bg") || cs.backgroundColor || "Canvas";
      theme.ink = readTok("--ink") || cs.color || "CanvasText";
      theme.line = readTok("--line") || readTok("--edge") || theme.ink;
      theme.brand = readTok("--brand") || theme.ink;
      theme.textMuted = readTok("--text-muted") || theme.ink;
      theme.edgeStrong = readTok("--edge-strong") || theme.ink;
      theme.fontMono = readTok("--font-mono") || "monospace";
      theme.fontSans = readTok("--font-sans") || "sans-serif";
      const lsz = parseFloat(readTok("--chart-label-size") || cs.fontSize);
      theme.labelSizePx = Number.isFinite(lsz) && lsz > 0 ? lsz : 11;
      theme.bgRgba = parseCssColor(theme.bg, colorScratchCtx);
      theme.inkRgba = parseCssColor(theme.ink, colorScratchCtx);
      if (!customColors && points.n > 0) fillDefaultColors();
      measureLabelSizes();
      scheduleRender();
    }

    // Data state
    let points = { x: new Float32Array(0), y: new Float32Array(0), z: null, n: 0 };
    let pointRadius = 1;
    let axes = [{ label: "X" }, { label: "Y" }, { label: "Z" }];
    let posBufferData = new Float32Array(0);
    let colorData = new Uint8Array(0);
    let sizeData = new Float32Array(0);
    let customColors = false;
    let customSizes = false;

    const history = createSelectionHistory(opts.maxHistory);
    let selectedMask = new Uint8Array(0);
    let selectedIndices = new Uint32Array(0);
    let unselectedIndices = new Uint32Array(0);
    let selectionBuffersDirty = false;

    let camera = defaultCamera("2d");
    let tool = "pan";
    let selectionMode = "replace";
    hostElement.dataset.tool = tool;

    let labelItems = [];
    let labelNodes = [];
    let labelBoxes = [];

    const grid = createSpatialGrid(width, height, 16);
    let gridDirty = true;

    const sortScratch = {};
    let projX = new Float32Array(0);
    let projY = new Float32Array(0);
    let projDepth = new Float32Array(0);
    let projVis = new Uint8Array(0);

    // Animation state
    let animFrame = 0;
    let animStart = 0;
    let animFrom = null;
    let animTo = null;
    let animNotifyUser = false;

    // Renderer state: WebGL 2 or Canvas 2D
    let rendererName = "Canvas 2D";
    let gl = null;
    let ctx2d = null;
    let glProg = null;
    let glVao = null;
    let glPosBuf = null;
    let glColBuf = null;
    let glSizeBuf = null;
    let glSelEbo = null;
    let glUnselEbo = null;
    let glUniforms = null;
    let glDirtyPos = true;
    let glDirtyCol = true;
    let glDirtySize = true;
    let glDirtySel = true;
    let glAllEbo = null;
    // 3-D draw order: back to front along the view direction. It depends only on yaw, pitch,
    // the points and the selection split, so pan and zoom never re-sort.
    let pointsVersion = 0;
    let selectionVersion = 0;
    let glOrderKey = "";
    let depthKeys = new Float32Array(0);

    function compileShader(context, type, src) {
      const sh = context.createShader(type);
      context.shaderSource(sh, src);
      context.compileShader(sh);
      if (!context.getShaderParameter(sh, context.COMPILE_STATUS)) {
        const log = context.getShaderInfoLog(sh);
        context.deleteShader(sh);
        throw new Error(`Shader compile failed: ${log}`);
      }
      return sh;
    }

    function initWebGL2() {
      if (opts.renderer === "canvas2d") return false;
      const context = plotCanvas.getContext("webgl2", {
        alpha: true,
        antialias: false,
        depth: false,
        preserveDrawingBuffer: false,
        powerPreference: "high-performance"
      });
      if (!context) return false;

      try {
        const vs = compileShader(context, context.VERTEX_SHADER, VERT_SRC);
        const fs = compileShader(context, context.FRAGMENT_SHADER, FRAG_SRC);
        const prog = context.createProgram();
        context.attachShader(prog, vs);
        context.attachShader(prog, fs);
        context.linkProgram(prog);
        context.deleteShader(vs);
        context.deleteShader(fs);
        if (!context.getProgramParameter(prog, context.LINK_STATUS)) {
          const log = context.getProgramInfoLog(prog);
          context.deleteProgram(prog);
          throw new Error(`Program link failed: ${log}`);
        }

        gl = context;
        glProg = prog;
        glVao = gl.createVertexArray();
        gl.bindVertexArray(glVao);

        glPosBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, glPosBuf);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

        glColBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, glColBuf);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);

        glSizeBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, glSizeBuf);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);

        glSelEbo = gl.createBuffer();
        glUnselEbo = gl.createBuffer();
        glAllEbo = gl.createBuffer();
        gl.bindVertexArray(null);

        glUniforms = {
          uViewProj: gl.getUniformLocation(glProg, "uViewProj"),
          uPointSize: gl.getUniformLocation(glProg, "uPointSize"),
          uDpr: gl.getUniformLocation(glProg, "uDpr"),
          uAlphaScale: gl.getUniformLocation(glProg, "uAlphaScale"),
          uSelectedPass: gl.getUniformLocation(glProg, "uSelectedPass"),
          uBgColor: gl.getUniformLocation(glProg, "uBgColor"),
          uInkColor: gl.getUniformLocation(glProg, "uInkColor")
        };

        glDirtyPos = true;
        glDirtyCol = true;
        glDirtySize = true;
        glDirtySel = true;
        rendererName = "WebGL 2";
        return true;
      } catch (_err) {
        gl = null;
        return false;
      }
    }

    function teardownWebGL2() {
      if (!gl) return;
      try {
        if (glPosBuf) gl.deleteBuffer(glPosBuf);
        if (glColBuf) gl.deleteBuffer(glColBuf);
        if (glSizeBuf) gl.deleteBuffer(glSizeBuf);
        if (glSelEbo) gl.deleteBuffer(glSelEbo);
        if (glUnselEbo) gl.deleteBuffer(glUnselEbo);
        if (glAllEbo) gl.deleteBuffer(glAllEbo);
        if (glVao) gl.deleteVertexArray(glVao);
        if (glProg) gl.deleteProgram(glProg);
      } catch (_e) { /* ignore if context already lost */ }
      gl = null;
      glProg = null;
      glVao = null;
      glUniforms = null;
    }

    function initCanvas2D(replaceCanvas) {
      teardownWebGL2();
      if (replaceCanvas) {
        const fresh = document.createElement("canvas");
        fresh.className = "plume-canvas";
        plotCanvas.replaceWith(fresh);
        plotCanvas = fresh;
      }
      ctx2d = plotCanvas.getContext("2d");
      rendererName = "Canvas 2D";
    }

    function onContextLost(e) {
      e.preventDefault();
      if (destroyed) return;
      initCanvas2D(true);
      syncCanvasSizes();
      if (callbacks.onRenderer) callbacks.onRenderer(rendererName);
      scheduleRender();
    }

    if (!initWebGL2()) {
      initCanvas2D(false);
    } else {
      plotCanvas.addEventListener("webglcontextlost", onContextLost);
    }

    function syncCanvasSizes() {
      width = Math.max(1, hostElement.clientWidth || 1);
      height = Math.max(1, hostElement.clientHeight || 1);
      dpr = typeof window !== "undefined" && window.devicePixelRatio ? window.devicePixelRatio : 1;
      const pw = Math.max(1, Math.round(width * dpr));
      const ph = Math.max(1, Math.round(height * dpr));
      if (plotCanvas.width !== pw || plotCanvas.height !== ph) {
        plotCanvas.width = pw;
        plotCanvas.height = ph;
      }
      if (hudCanvas.width !== pw || hudCanvas.height !== ph) {
        hudCanvas.width = pw;
        hudCanvas.height = ph;
      }
      gridDirty = true;
    }

    function rebuildSelectionSplit() {
      const n = points.n;
      if (selectedMask.length !== n) selectedMask = new Uint8Array(n);
      else selectedMask.fill(0);

      const sel = history.get();
      let validCount = 0;
      for (let i = 0; i < sel.length; i++) {
        const idx = sel[i];
        if (idx < n && !selectedMask[idx]) {
          selectedMask[idx] = 1;
          validCount++;
        }
      }

      if (validCount === 0) {
        selectedIndices = new Uint32Array(0);
        unselectedIndices = new Uint32Array(0);
      } else {
        selectedIndices = new Uint32Array(validCount);
        unselectedIndices = new Uint32Array(n - validCount);
        let si = 0;
        let ui = 0;
        for (let i = 0; i < n; i++) {
          if (selectedMask[i]) selectedIndices[si++] = i;
          else unselectedIndices[ui++] = i;
        }
      }
      selectionBuffersDirty = false;
      selectionVersion++;
      glDirtySel = true;
    }

    // Upload index buffers sorted back to front for the current viewing direction (3-D only).
    function ensureDepthOrderGL() {
      const key = camera.yaw + "|" + camera.pitch + "|" + pointsVersion + "|" + selectionVersion;
      if (key === glOrderKey) return;
      glOrderKey = key;
      const n = points.n;
      if (depthKeys.length < n) depthKeys = new Float32Array(n);
      const { forward } = getCameraBasis(camera);
      const { x, y, z } = points;
      const f0 = forward[0], f1 = forward[1], f2 = forward[2];
      for (let i = 0; i < n; i++) {
        // Larger key = farther from the eye (the eye sits along +forward).
        depthKeys[i] = -(x[i] * f0 + y[i] * f1 + (z ? z[i] : 0) * f2);
      }
      const upload = (buf, list) => {
        const order = new Uint32Array(list);
        sortIndicesByKeyDesc(order, depthKeys, order.length, sortScratch);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
      };
      if (selectedIndices.length > 0) {
        upload(glUnselEbo, unselectedIndices);
        upload(glSelEbo, selectedIndices);
      } else {
        const all = new Uint32Array(n);
        for (let i = 0; i < n; i++) all[i] = i;
        upload(glAllEbo, all);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      glDirtySel = false;
    }

    function uploadGLBuffers() {
      if (!gl) return;
      if (glDirtyPos) {
        gl.bindBuffer(gl.ARRAY_BUFFER, glPosBuf);
        gl.bufferData(gl.ARRAY_BUFFER, posBufferData, gl.STATIC_DRAW);
        glDirtyPos = false;
      }
      if (glDirtyCol) {
        gl.bindBuffer(gl.ARRAY_BUFFER, glColBuf);
        gl.bufferData(gl.ARRAY_BUFFER, colorData, gl.STATIC_DRAW);
        glDirtyCol = false;
      }
      if (glDirtySize) {
        gl.bindBuffer(gl.ARRAY_BUFFER, glSizeBuf);
        gl.bufferData(gl.ARRAY_BUFFER, sizeData, gl.STATIC_DRAW);
        glDirtySize = false;
      }
      if (glDirtySel) {
        glOrderKey = "";
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glSelEbo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, selectedIndices, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glUnselEbo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, unselectedIndices, gl.DYNAMIC_DRAW);
        glDirtySel = false;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    }

    function renderPointsGL(targetWidth, targetHeight, targetDpr, clearAlpha) {
      if (!gl || !glProg) return;
      if (selectionBuffersDirty) rebuildSelectionSplit();
      uploadGLBuffers();

      const pw = Math.max(1, Math.round(targetWidth * targetDpr));
      const ph = Math.max(1, Math.round(targetHeight * targetDpr));
      gl.viewport(0, 0, pw, ph);

      const bg = theme.bgRgba;
      gl.clearColor(bg[0], bg[1], bg[2], clearAlpha);
      gl.clear(gl.COLOR_BUFFER_BIT);

      if (points.n === 0) return;

      const is3d = camera.mode === "3d";
      // No depth buffer: in 3-D the index buffers are sorted back to front, so translucent and
      // anti-aliased edges composite correctly; selected points are drawn last, on top.
      gl.disable(gl.DEPTH_TEST);
      if (is3d) ensureDepthOrderGL();
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      gl.useProgram(glProg);
      gl.bindVertexArray(glVao);

      const vp = getViewProjectionMatrix(camera, targetWidth, targetHeight, pointRadius);
      gl.uniformMatrix4fv(glUniforms.uViewProj, false, vp);
      gl.uniform1f(glUniforms.uPointSize, getBasePointSize());
      gl.uniform1f(glUniforms.uDpr, targetDpr);
      gl.uniform4fv(glUniforms.uBgColor, theme.bgRgba);
      gl.uniform4fv(glUniforms.uInkColor, theme.inkRgba);

      const hasSelection = selectedIndices.length > 0;
      const baseAlpha = clamp(display.opacity, 0, 1);

      if (!hasSelection) {
        gl.uniform1f(glUniforms.uSelectedPass, 0);
        gl.uniform1f(glUniforms.uAlphaScale, baseAlpha);
        if (is3d) {
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glAllEbo);
          gl.drawElements(gl.POINTS, points.n, gl.UNSIGNED_INT, 0);
        } else {
          gl.drawArrays(gl.POINTS, 0, points.n);
        }
      } else {
        if (unselectedIndices.length > 0) {
          gl.uniform1f(glUniforms.uSelectedPass, 0);
          gl.uniform1f(glUniforms.uAlphaScale, baseAlpha * 0.22);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glUnselEbo);
          gl.drawElements(gl.POINTS, unselectedIndices.length, gl.UNSIGNED_INT, 0);
        }
        if (selectedIndices.length > 0) {
          gl.uniform1f(glUniforms.uSelectedPass, 1);
          gl.uniform1f(glUniforms.uAlphaScale, baseAlpha);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glSelEbo);
          gl.drawElements(gl.POINTS, selectedIndices.length, gl.UNSIGNED_INT, 0);
        }
      }

      gl.bindVertexArray(null);
    }

    function ensureProjectionScratch(n) {
      if (projX.length < n) {
        projX = new Float32Array(n);
        projY = new Float32Array(n);
        projDepth = new Float32Array(n);
        projVis = new Uint8Array(n);
      }
    }

    function renderPoints2D(ctx, targetWidth, targetHeight, targetDpr, fillBg) {
      if (!ctx) return;
      if (selectionBuffersDirty) rebuildSelectionSplit();

      const pw = Math.max(1, Math.round(targetWidth * targetDpr));
      const ph = Math.max(1, Math.round(targetHeight * targetDpr));
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, pw, ph);
      if (fillBg) {
        ctx.fillStyle = theme.bg;
        ctx.fillRect(0, 0, pw, ph);
      }
      ctx.setTransform(targetDpr, 0, 0, targetDpr, 0, 0);

      const n = points.n;
      if (n === 0) return;

      ensureProjectionScratch(n);
      const c = cloneCamera(camera);
      const is3d = c.mode === "3d";
      const halfMin = Math.min(targetWidth, targetHeight) * 0.5;
      const hx = targetWidth * 0.5;
      const hy = targetHeight * 0.5;
      const { x, y, z } = points;
      const hasZ = Boolean(z);
      const baseSize = getBasePointSize();
      const baseAlpha = clamp(display.opacity, 0, 1);
      const hasSelection = selectedIndices.length > 0;

      if (!is3d) {
        const scale = halfMin / c.span;
        for (let i = 0; i < n; i++) {
          const px = x[i];
          const py = y[i];
          if (!Number.isFinite(px) || !Number.isFinite(py)) {
            projVis[i] = 0;
            continue;
          }
          const sx = hx + (px - c.tx) * scale;
          const sy = hy - (py - c.ty) * scale;
          if (sx < -baseSize * 2 || sx > targetWidth + baseSize * 2 ||
              sy < -baseSize * 2 || sy > targetHeight + baseSize * 2) {
            projVis[i] = 0;
            continue;
          }
          projX[i] = sx;
          projY[i] = sy;
          projVis[i] = 1;
        }
      } else {
        const { right, up, forward, dist } = getCameraBasis(c);
        const near = Math.max(dist * 0.01, 1e-5);
        for (let i = 0; i < n; i++) {
          const px = x[i];
          const py = y[i];
          const pz = hasZ ? z[i] : 0;
          if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
            projVis[i] = 0;
            continue;
          }
          const dx = px - c.tx;
          const dy = py - c.ty;
          const dz = pz - c.tz;
          const vz = dx * forward[0] + dy * forward[1] + dz * forward[2];
          const depth = dist - vz;
          if (!(depth > near)) {
            projVis[i] = 0;
            continue;
          }
          const sc = halfMin / (depth * TAN_HALF_FOV);
          const vx = dx * right[0] + dy * right[1] + dz * right[2];
          const vy = dx * up[0] + dy * up[1] + dz * up[2];
          const sx = hx + vx * sc;
          const sy = hy - vy * sc;
          if (sx < -baseSize * 2 || sx > targetWidth + baseSize * 2 ||
              sy < -baseSize * 2 || sy > targetHeight + baseSize * 2) {
            projVis[i] = 0;
            continue;
          }
          projX[i] = sx;
          projY[i] = sy;
          projDepth[i] = depth;
          projVis[i] = 1;
        }
      }

      const colorCache = new Map();
      const colorAt = (idx) => {
        const o = idx * 4;
        const r = colorData[o];
        const g = colorData[o + 1];
        const b = colorData[o + 2];
        const a = colorData[o + 3];
        const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
        let str = colorCache.get(key);
        if (!str) {
          str = a === 255
            ? `rgb(${r},${g},${b})`
            : `rgba(${r},${g},${b},${(a / 255).toFixed(3)})`;
          colorCache.set(key, str);
        }
        return { key, str };
      };

      const drawGroup = (subset, useFullSubset, alphaScale, drawRings) => {
        const len = useFullSubset ? n : subset.length;
        if (len === 0) return;

        // Collect visible indices
        const visList = new Uint32Array(len);
        let visCount = 0;
        for (let k = 0; k < len; k++) {
          const idx = useFullSubset ? k : subset[k];
          if (projVis[idx]) visList[visCount++] = idx;
        }
        if (visCount === 0) return;

        // 3-D: back to front. 2-D: index order, as the WebGL path draws. One small path per point
        // (one giant multi-arc path per colour measured ~3x slower in Chrome).
        if (is3d) sortIndicesByKeyDesc(visList, projDepth, visCount, sortScratch);
        ctx.globalAlpha = alphaScale;
        let lastStyle = "";
        for (let k = 0; k < visCount; k++) {
          const idx = visList[k];
          const r = Math.max(0.75, 0.5 * baseSize * sizeData[idx]);
          const px = projX[idx];
          const py = projY[idx];
          const str = colorAt(idx).str;
          if (str !== lastStyle) {
            ctx.fillStyle = str;
            lastStyle = str;
          }
          ctx.beginPath();
          ctx.arc(px, py, r, 0, TAU);
          ctx.fill();
          if (drawRings) {
            ctx.globalAlpha = 1;
            ctx.strokeStyle = theme.bg;
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.arc(px, py, r + 1.25, 0, TAU);
            ctx.stroke();
            ctx.strokeStyle = theme.ink;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(px, py, r + 2.0, 0, TAU);
            ctx.stroke();
            ctx.globalAlpha = alphaScale;
          }
        }
      };

      if (!hasSelection) {
        drawGroup(null, true, baseAlpha, false);
      } else {
        drawGroup(unselectedIndices, false, baseAlpha * 0.22, false);
        drawGroup(selectedIndices, false, baseAlpha, true);
      }
      ctx.globalAlpha = 1;
    }

    // Active interaction overlay state (lasso polygon; box uses .plume-box DOM element)
    let activeLasso = null;

    function renderHUD() {
      if (!hudCtx) return;
      const pw = hudCanvas.width;
      const ph = hudCanvas.height;
      hudCtx.setTransform(1, 0, 0, 1, 0, 0);
      hudCtx.clearRect(0, 0, pw, ph);
      hudCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Draw active lasso polygon
      if (activeLasso && activeLasso.length > 1) {
        hudCtx.save();
        hudCtx.beginPath();
        hudCtx.moveTo(activeLasso[0][0], activeLasso[0][1]);
        for (let i = 1; i < activeLasso.length; i++) {
          hudCtx.lineTo(activeLasso[i][0], activeLasso[i][1]);
        }
        hudCtx.closePath();
        hudCtx.fillStyle = theme.ink;
        hudCtx.globalAlpha = 0.08;
        hudCtx.fill();
        hudCtx.globalAlpha = 1;
        hudCtx.strokeStyle = theme.ink;
        hudCtx.lineWidth = 1.25;
        hudCtx.setLineDash([4, 3]);
        hudCtx.stroke();
        hudCtx.restore();
      }

      // Draw axis gizmo in bottom-left corner
      drawAxisGizmo(hudCtx);
    }

    function drawAxisGizmo(ctx) {
      if (width < 80 || height < 80) return;
      const pad = 18;
      const len = 24;
      const labelOff = 9;
      ctx.save();
      ctx.font = `500 ${theme.labelSizePx}px ${theme.fontMono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      if (camera.mode !== "3d") {
        const ox = pad + 4;
        const oy = height - pad - 4;
        const lx = (axes[0] && axes[0].label) || "X";
        const ly = (axes[1] && axes[1].label) || "Y";
        ctx.strokeStyle = theme.edgeStrong;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + len, oy);
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox, oy - len);
        ctx.stroke();

        ctx.fillStyle = theme.ink;
        ctx.beginPath();
        ctx.arc(ox, oy, 2, 0, TAU);
        ctx.fill();

        ctx.textAlign = "left";
        ctx.fillText(lx, ox + len + 4, oy);
        ctx.fillText(ly, ox - 4, oy - len - 8); // left-aligned, so a long label is not cut at the edge
      } else {
        const cx = pad + len + 6;
        const cy = height - pad - len - 6;
        const { right, up, forward } = getCameraBasis(camera);
        const basisAxes = [
          { vec: [1, 0, 0], label: (axes[0] && axes[0].label) || "X" },
          { vec: [0, 1, 0], label: (axes[1] && axes[1].label) || "Y" },
          { vec: [0, 0, 1], label: (axes[2] && axes[2].label) || "Z" }
        ];
        const projected = basisAxes.map((ax) => {
          const v = ax.vec;
          const sx = v[0] * right[0] + v[1] * right[1] + v[2] * right[2];
          const sy = v[0] * up[0] + v[1] * up[1] + v[2] * up[2];
          const sz = v[0] * forward[0] + v[1] * forward[1] + v[2] * forward[2];
          return { sx, sy, sz, label: ax.label };
        }).sort((a, b) => a.sz - b.sz);

        for (let i = 0; i < projected.length; i++) {
          const ax = projected[i];
          const ex = cx + ax.sx * len;
          const ey = cy - ax.sy * len;
          const front = ax.sz >= -0.05;
          ctx.strokeStyle = front ? theme.ink : theme.textMuted;
          ctx.lineWidth = front ? 1.5 : 1;
          ctx.globalAlpha = front ? 1 : 0.65;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(ex, ey);
          ctx.stroke();

          ctx.fillStyle = front ? theme.ink : theme.textMuted;
          ctx.beginPath();
          ctx.arc(ex, ey, 2, 0, TAU);
          ctx.fill();

          const lx = cx + ax.sx * (len + labelOff);
          const ly = cy - ax.sy * (len + labelOff);
          ctx.fillText(ax.label, Math.max(lx, ctx.measureText(ax.label).width / 2 + 2), ly); // keep long labels inside the left edge
        }
      }
      ctx.restore();
    }

    // Sizes are read lazily in syncLabels, when the layer is shown (hidden nodes measure 0).
    let labelsNeedMeasure = true;
    function measureLabelSizes() {
      labelsNeedMeasure = true;
    }
    function measureLabelsNow() {
      for (let i = 0; i < labelNodes.length; i++) labelNodes[i].hidden = false;
      labelBoxes = labelNodes.map((node, i) => ({ index: i, w: node.offsetWidth, h: node.offsetHeight }));
      labelsNeedMeasure = false;
    }

    function syncLabels() {
      if (!display.labels || labelItems.length === 0) {
        labelsEl.hidden = true;
        return;
      }
      labelsEl.hidden = false;
      if (labelsNeedMeasure) measureLabelsNow();
      const boxes = new Array(labelItems.length);
      const projected = new Array(labelItems.length);
      for (let i = 0; i < labelItems.length; i++) {
        const item = labelItems[i];
        const p = worldToScreen(item.x, item.y, item.z || 0, camera, width, height);
        projected[i] = p;
        const dim = labelBoxes[i] || { w: 0, h: 0 };
        const inView = p.visible && p.x >= -20 && p.x <= width + 20 && p.y >= -20 && p.y <= height + 20;
        boxes[i] = { x: p.x, y: p.y, width: dim.w, height: dim.h, visible: inView };
      }
      const visMask = placeLabels(boxes, 6);
      for (let i = 0; i < labelNodes.length; i++) {
        const node = labelNodes[i];
        if (!visMask[i]) {
          node.hidden = true;
        } else {
          node.hidden = false;
          const p = projected[i];
          const dim = labelBoxes[i] || { w: 0, h: 0 };
          const tx = Math.round(p.x - dim.w * 0.5);
          const ty = Math.round(p.y - dim.h * 0.5);
          node.style.transform = `translate3d(${tx}px, ${ty}px, 0)`;
        }
      }
    }

    let renderPending = false;
    function renderNow() {
      renderPending = false;
      if (destroyed) return;
      if (gl) {
        renderPointsGL(width, height, dpr, 1);
      } else {
        renderPoints2D(ctx2d, width, height, dpr, true);
      }
      renderHUD();
      syncLabels();
    }

    function scheduleRender() {
      if (destroyed || renderPending) return;
      renderPending = true;
      requestAnimationFrame(renderNow);
    }

    function prefersReducedMotion() {
      return typeof window !== "undefined" &&
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    }

    function cancelAnimation() {
      if (animFrame) {
        cancelAnimationFrame(animFrame);
        animFrame = 0;
      }
    }

    function moveToCamera(targetCam, animate, fromUser) {
      cancelAnimation();
      const target = cloneCamera(targetCam);
      if (!animate || prefersReducedMotion()) {
        camera = target;
        gridDirty = true;
        renderNow();
        if (fromUser && callbacks.onCamera) callbacks.onCamera(cloneCamera(camera));
        return;
      }
      animFrom = cloneCamera(camera);
      animTo = target;
      animStart = performance.now();
      animNotifyUser = Boolean(fromUser);

      const step = (now) => {
        if (destroyed) return;
        const t = clamp((now - animStart) / ANIM_MS, 0, 1);
        const eased = easeOutCubic(t);
        camera = interpolateCamera(animFrom, animTo, eased);
        gridDirty = true;
        renderNow();
        if (animNotifyUser && callbacks.onCamera) callbacks.onCamera(cloneCamera(camera));
        if (t < 1) {
          animFrame = requestAnimationFrame(step);
        } else {
          animFrame = 0;
          camera = cloneCamera(animTo);
          gridDirty = true;
          renderNow();
        }
      };
      animFrame = requestAnimationFrame(step);
    }

    function commitSelection(indices, op, notify) {
      const changed = history.apply(indices, op);
      if (changed) {
        selectionBuffersDirty = true;
        scheduleRender();
        if (notify && callbacks.onSelect) callbacks.onSelect(history.get());
      }
      return changed;
    }

    // --- Pointer & Keyboard Interaction ---

    const activePointers = new Map();
    let dragState = null;

    function getLocalCoords(e) {
      const rect = hostElement.getBoundingClientRect();
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top
      };
    }

    function selectionModeFromEvent(e) {
      if (e.shiftKey && e.altKey) return "intersect";
      if (e.shiftKey) return "add";
      if (e.altKey) return "subtract";
      return selectionMode || "replace";
    }

    function onPointerDown(e) {
      if (destroyed || e.button !== 0) return;
      if (e.target && e.target.closest && e.target.closest(".plume-label")) return;

      hostElement.focus({ preventScroll: true });
      cancelAnimation();
      const pt = getLocalCoords(e);
      activePointers.set(e.pointerId, pt);
      if (hostElement.setPointerCapture) {
        try { hostElement.setPointerCapture(e.pointerId); } catch (_err) {}
      }

      if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        const midX = 0.5 * (pts[0].x + pts[1].x);
        const midY = 0.5 * (pts[0].y + pts[1].y);
        const dist = Math.max(1, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        boxEl.hidden = true;
        activeLasso = null;
        dragState = {
          kind: "pinch",
          midX,
          midY,
          dist,
          moved: true
        };
        hostElement.dataset.dragging = "true";
        return;
      }

      if (activePointers.size === 1) {
        const isPanModifier = e.ctrlKey || e.metaKey;
        let kind = tool;
        if (tool === "pan") {
          kind = camera.mode === "3d" && !isPanModifier ? "orbit" : "pan";
        }
        dragState = {
          kind,
          startX: pt.x,
          startY: pt.y,
          lastX: pt.x,
          lastY: pt.y,
          startCam: cloneCamera(camera),
          moved: false,
          selOp: selectionModeFromEvent(e)
        };
        if (kind === "lasso") {
          activeLasso = [[pt.x, pt.y]];
        }
        hostElement.dataset.dragging = "true";
      }
    }

    function panByPixels(dx, dy) {
      const halfMin = Math.min(width, height) * 0.5;
      const scale = halfMin / camera.span;
      if (camera.mode !== "3d") {
        camera.tx -= dx / scale;
        camera.ty += dy / scale;
      } else {
        const { right, up } = getCameraBasis(camera);
        const wx = -dx / scale;
        const wy = dy / scale;
        camera.tx += right[0] * wx + up[0] * wy;
        camera.ty += right[1] * wx + up[1] * wy;
        camera.tz += right[2] * wx + up[2] * wy;
      }
      gridDirty = true;
    }

    function onPointerMove(e) {
      if (destroyed || !activePointers.has(e.pointerId)) return;
      const pt = getLocalCoords(e);
      activePointers.set(e.pointerId, pt);

      if (!dragState) return;

      if (dragState.kind === "pinch" && activePointers.size >= 2) {
        const pts = Array.from(activePointers.values());
        const midX = 0.5 * (pts[0].x + pts[1].x);
        const midY = 0.5 * (pts[0].y + pts[1].y);
        const dist = Math.max(1, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        const factor = dist / dragState.dist;
        panByPixels(midX - dragState.midX, midY - dragState.midY);
        zoomAt(factor, midX, midY, true);
        dragState.midX = midX;
        dragState.midY = midY;
        dragState.dist = dist;
        return;
      }

      const dxTotal = pt.x - dragState.startX;
      const dyTotal = pt.y - dragState.startY;
      if (!dragState.moved && Math.hypot(dxTotal, dyTotal) > 4) {
        dragState.moved = true;
      }

      if (dragState.kind === "pan") {
        const dx = pt.x - dragState.lastX;
        const dy = pt.y - dragState.lastY;
        dragState.lastX = pt.x;
        dragState.lastY = pt.y;
        panByPixels(dx, dy);
        scheduleRender();
        if (callbacks.onCamera) callbacks.onCamera(cloneCamera(camera));
      } else if (dragState.kind === "orbit") {
        const sens = 0.0075;
        camera.yaw = dragState.startCam.yaw - dxTotal * sens;
        camera.pitch = clamp(dragState.startCam.pitch + dyTotal * sens, -PITCH_LIMIT, PITCH_LIMIT);
        gridDirty = true;
        scheduleRender();
        if (callbacks.onCamera) callbacks.onCamera(cloneCamera(camera));
      } else if (dragState.kind === "box" && dragState.moved) {
        const x0 = Math.min(dragState.startX, pt.x);
        const y0 = Math.min(dragState.startY, pt.y);
        const w = Math.abs(pt.x - dragState.startX);
        const h = Math.abs(pt.y - dragState.startY);
        boxEl.hidden = false;
        boxEl.style.left = `${x0}px`;
        boxEl.style.top = `${y0}px`;
        boxEl.style.width = `${w}px`;
        boxEl.style.height = `${h}px`;
      } else if (dragState.kind === "lasso" && dragState.moved) {
        if (!activeLasso) activeLasso = [[dragState.startX, dragState.startY]];
        const prev = activeLasso[activeLasso.length - 1];
        if (Math.hypot(pt.x - prev[0], pt.y - prev[1]) >= 3) {
          activeLasso.push([pt.x, pt.y]);
          scheduleRender();
        }
      }
    }

    function performPick(mx, my) {
      if (selectionBuffersDirty) rebuildSelectionSplit();
      if (gridDirty) {
        grid.rebuild(points, camera, width, height);
        gridDirty = false;
      }
      const picked = grid.pick(mx, my, getBasePointSize(), customSizes ? sizeData : null,
        selectedIndices.length > 0 ? selectedMask : null, camera.mode === "3d");
      if (callbacks.onPick) callbacks.onPick(picked);
    }

    function finishPointer(e) {
      if (destroyed) return;
      const hadPointer = activePointers.has(e.pointerId);
      const pt = getLocalCoords(e);
      activePointers.delete(e.pointerId);

      if (hostElement.releasePointerCapture) {
        try { hostElement.releasePointerCapture(e.pointerId); } catch (_err) {}
      }

      if (activePointers.size === 0) {
        delete hostElement.dataset.dragging;
      }
      if (!hadPointer || !dragState) return;

      const ds = dragState;
      if (activePointers.size === 0) {
        dragState = null;
      }

      if (ds.kind === "pinch") return;

      if (!ds.moved) {
        boxEl.hidden = true;
        activeLasso = null;
        scheduleRender();
        performPick(pt.x, pt.y);
        return;
      }

      if (ds.kind === "box") {
        boxEl.hidden = true;
        const hits = selectInRect(points, camera, width, height, {
          x0: ds.startX, y0: ds.startY, x1: pt.x, y1: pt.y
        });
        commitSelection(hits, ds.selOp, true);
      } else if (ds.kind === "lasso") {
        const poly = activeLasso;
        activeLasso = null;
        scheduleRender();
        if (poly && poly.length >= 3) {
          const hits = selectInPolygon(points, camera, width, height, poly);
          commitSelection(hits, ds.selOp, true);
        }
      }
    }

    function zoomAt(factor, sx, sy, notifyUser) {
      if (!(factor > 0) || !Number.isFinite(factor)) return;
      const f = clamp(factor, 0.05, 20);
      const prevSpan = camera.span;
      const nextSpan = clamp(prevSpan / f, 1e-6, Math.max(pointRadius * 1e4, 1e6));
      if (nextSpan === prevSpan) return;

      if (camera.mode !== "3d" && Number.isFinite(sx) && Number.isFinite(sy)) {
        const before = screenToWorld2D(sx, sy, camera, width, height);
        camera.span = nextSpan;
        const after = screenToWorld2D(sx, sy, camera, width, height);
        camera.tx += before.x - after.x;
        camera.ty += before.y - after.y;
      } else {
        camera.span = nextSpan;
      }
      gridDirty = true;
      scheduleRender();
      if (notifyUser && callbacks.onCamera) callbacks.onCamera(cloneCamera(camera));
    }

    function onWheel(e) {
      if (destroyed) return;
      e.preventDefault();
      cancelAnimation();
      const pt = getLocalCoords(e);
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * height : e.deltaY;
      const factor = Math.exp(-delta * (e.ctrlKey ? 0.008 : 0.0018));
      zoomAt(factor, pt.x, pt.y, true);
    }

    function onDblClick(e) {
      if (destroyed) return;
      if (e.target && e.target.closest && e.target.closest(".plume-label")) return;
      e.preventDefault();
      const target = fitCamera(points, camera, width, height, null, 1.15);
      moveToCamera(target, true, true);
    }

    function onKeyDown(e) {
      if (destroyed) return;
      const mod = e.ctrlKey || e.metaKey;

      if (mod && (e.key === "z" || e.key === "Z")) {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
        return;
      }
      if (mod && (e.key === "y" || e.key === "Y")) {
        e.preventDefault();
        redo();
        return;
      }

      if (e.key === "Escape") {
        if (activeLasso || !boxEl.hidden) {
          activeLasso = null;
          boxEl.hidden = true;
          dragState = null;
          scheduleRender();
          return;
        }
        if (history.get().length > 0) {
          e.preventDefault();
          commitSelection(new Uint32Array(0), "replace", true);
        }
        return;
      }

      if (e.key === "0") {
        e.preventDefault();
        const target = fitCamera(points, camera, width, height, null, 1.15);
        moveToCamera(target, true, true);
        return;
      }

      if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        cancelAnimation();
        zoomAt(1.25, width * 0.5, height * 0.5, true);
        return;
      }
      if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        cancelAnimation();
        zoomAt(1 / 1.25, width * 0.5, height * 0.5, true);
        return;
      }

      if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "ArrowUp" || e.key === "ArrowDown") {
        e.preventDefault();
        cancelAnimation();
        if (camera.mode === "3d") {
          const step = Math.PI / 24;
          if (e.key === "ArrowLeft") camera.yaw -= step;
          if (e.key === "ArrowRight") camera.yaw += step;
          if (e.key === "ArrowUp") camera.pitch = clamp(camera.pitch + step, -PITCH_LIMIT, PITCH_LIMIT);
          if (e.key === "ArrowDown") camera.pitch = clamp(camera.pitch - step, -PITCH_LIMIT, PITCH_LIMIT);
        } else {
          const step = camera.span * 0.14;
          if (e.key === "ArrowLeft") camera.tx -= step;
          if (e.key === "ArrowRight") camera.tx += step;
          if (e.key === "ArrowUp") camera.ty += step;
          if (e.key === "ArrowDown") camera.ty -= step;
        }
        gridDirty = true;
        scheduleRender();
        if (callbacks.onCamera) callbacks.onCamera(cloneCamera(camera));
      }
    }

    hostElement.addEventListener("pointerdown", onPointerDown);
    hostElement.addEventListener("pointermove", onPointerMove);
    hostElement.addEventListener("pointerup", finishPointer);
    hostElement.addEventListener("pointercancel", finishPointer);
    hostElement.addEventListener("wheel", onWheel, { passive: false });
    hostElement.addEventListener("dblclick", onDblClick);
    hostElement.addEventListener("keydown", onKeyDown);

    let resizeObserver = null;
    if (typeof ResizeObserver === "function") {
      resizeObserver = new ResizeObserver(() => resize());
      resizeObserver.observe(hostElement);
    }

    // --- Public Methods ---

    function setPoints(data) {
      if (destroyed) return;
      const d = data || {};
      const n = Math.max(0, d.n | 0);
      const x = d.x || new Float32Array(0);
      const y = d.y || new Float32Array(0);
      const z = d.z || null;
      points = { x, y, z, n };
      pointRadius = Math.max(1e-6, computeBounds(points).radius);

      if (Array.isArray(d.axes)) {
        setAxes(d.axes);
      }

      posBufferData = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        posBufferData[i * 3] = x[i];
        posBufferData[i * 3 + 1] = y[i];
        posBufferData[i * 3 + 2] = z ? z[i] : 0;
      }

      if (!customColors || colorData.length !== n * 4) {
        customColors = false;
        fillDefaultColors();
      }

      if (!customSizes || sizeData.length !== n) {
        sizeData = new Float32Array(n);
        sizeData.fill(1);
        customSizes = false;
      }

      history.reset();
      pointsVersion++;
      selectionBuffersDirty = true;
      glDirtyPos = true;
      glDirtyCol = true;
      glDirtySize = true;
      gridDirty = true;
      scheduleRender();
    }

    // Every point in the theme's ink colour (used until the caller supplies colours).
    function fillDefaultColors() {
      const n = points.n;
      if (colorData.length !== n * 4) colorData = new Uint8Array(n * 4);
      const r = Math.round(theme.inkRgba[0] * 255);
      const g = Math.round(theme.inkRgba[1] * 255);
      const b = Math.round(theme.inkRgba[2] * 255);
      for (let i = 0; i < n; i++) {
        const o = i * 4;
        colorData[o] = r; colorData[o + 1] = g; colorData[o + 2] = b; colorData[o + 3] = 255;
      }
      glDirtyCol = true;
    }

    function setColors(rgba) {
      if (destroyed) return;
      const n = points.n;
      if (!rgba) {
        customColors = false;
        fillDefaultColors();
      } else {
        if (rgba.length !== n * 4) throw new Error(`setColors expects ${n * 4} bytes (4 per point), got ${rgba.length}`);
        customColors = true;
        colorData = rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba);
      }
      glDirtyCol = true;
      scheduleRender();
    }

    function setSizes(sizes) {
      if (destroyed) return;
      const n = points.n;
      if (!sizes) {
        customSizes = false;
        sizeData = new Float32Array(n);
        sizeData.fill(1);
      } else {
        if (sizes.length !== n) throw new Error(`setSizes expects ${n} values, got ${sizes.length}`);
        customSizes = true;
        sizeData = sizes instanceof Float32Array ? sizes : new Float32Array(sizes);
      }
      glDirtySize = true;
      gridDirty = true;
      scheduleRender();
    }

    function setAxes(newAxes) {
      if (destroyed || !Array.isArray(newAxes)) return;
      axes = newAxes.map((a, i) => ({
        label: a && a.label != null ? String(a.label) : ["X", "Y", "Z"][i] || ""
      }));
      scheduleRender();
    }

    function setLabels(labels) {
      if (destroyed) return;
      labelItems = Array.isArray(labels) ? labels.slice() : [];
      labelsEl.textContent = "";
      labelNodes = [];
      for (let i = 0; i < labelItems.length; i++) {
        const item = labelItems[i];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "plume-label";
        btn.textContent = item.text != null ? String(item.text) : "";
        btn.addEventListener("pointerdown", (e) => e.stopPropagation());
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          if (callbacks.onLabel) callbacks.onLabel(item.text, item);
        });
        labelsEl.appendChild(btn);
        labelNodes.push(btn);
      }
      measureLabelSizes();
      scheduleRender();
    }

    function setMode(mode) {
      if (destroyed) return;
      const next = mode === "3d" ? "3d" : "2d";
      if (camera.mode === next) return;
      cancelAnimation();
      camera.mode = next;
      gridDirty = true;
      scheduleRender();
    }

    function setTool(nextTool, nextSelMode) {
      if (destroyed) return;
      if (nextTool === "pan" || nextTool === "box" || nextTool === "lasso") {
        tool = nextTool;
        hostElement.dataset.tool = tool;
      }
      if (nextSelMode === "replace" || nextSelMode === "add" || nextSelMode === "subtract" || nextSelMode === "intersect") {
        selectionMode = nextSelMode;
      }
      boxEl.hidden = true;
      activeLasso = null;
      scheduleRender();
    }

    function setSelectionMode(nextSelMode) {
      if (nextSelMode === "replace" || nextSelMode === "add" || nextSelMode === "subtract" || nextSelMode === "intersect") {
        selectionMode = nextSelMode;
      }
    }

    function setDisplay(disp) {
      if (destroyed || !disp) return;
      if (disp.pointSize !== undefined) {
        display.pointSize = Number.isFinite(disp.pointSize) && disp.pointSize > 0 ? disp.pointSize : null;
      }
      if (disp.opacity !== undefined && Number.isFinite(disp.opacity)) {
        display.opacity = clamp(disp.opacity, 0, 1);
      }
      if (disp.labels !== undefined) {
        display.labels = Boolean(disp.labels);
      }
      gridDirty = true;
      scheduleRender();
    }

    // Programmatic selection: recorded in the undo history; fires onSelect only with {notify: true}.
    function setSelection(indices, mode, selOpts) {
      if (destroyed) return false;
      const op = mode || "replace";
      const n = points.n;
      const list = indices ? Array.prototype.filter.call(indices, (i) => i >= 0 && i < n) : [];
      return commitSelection(list, op, Boolean(selOpts && selOpts.notify));
    }

    function getSelection() {
      return history.get();
    }

    function undo() {
      if (destroyed) return false;
      if (!history.undo()) return false;
      selectionBuffersDirty = true;
      scheduleRender();
      if (callbacks.onSelect) callbacks.onSelect(history.get());
      return true;
    }

    function redo() {
      if (destroyed) return false;
      if (!history.redo()) return false;
      selectionBuffersDirty = true;
      scheduleRender();
      if (callbacks.onSelect) callbacks.onSelect(history.get());
      return true;
    }

    function focus(indices, focusOpts) {
      if (destroyed) return;
      const animate = !focusOpts || focusOpts.animate !== false;
      const target = fitCamera(points, camera, width, height, indices, 1.2);
      moveToCamera(target, animate, false);
    }

    function fit(fitOpts) {
      if (destroyed) return;
      const animate = !fitOpts || fitOpts.animate !== false;
      const target = fitCamera(points, camera, width, height, null, 1.15);
      moveToCamera(target, animate, false);
    }

    function setAriaLabel(text) {
      if (!destroyed) hostElement.setAttribute("aria-label", String(text));
    }

    function getCamera() {
      return cloneCamera(camera);
    }

    function setCamera(state) {
      if (destroyed || !state) return;
      cancelAnimation();
      camera = cloneCamera(state);
      gridDirty = true;
      scheduleRender();
    }

    function zoomBy(factor) {
      if (destroyed) return;
      cancelAnimation();
      zoomAt(factor, width * 0.5, height * 0.5, false);
    }

    // The point layer (no gizmo, labels or HUD) re-rendered at `scale`x the CSS size, on the
    // theme background, as a PNG Blob.
    function toPNG(scale) {
      if (destroyed) return Promise.reject(new Error("View has been destroyed"));
      const s = Number.isFinite(scale) && scale > 0 ? scale : 2;
      const outW = Math.max(1, Math.round(width * s));
      const outH = Math.max(1, Math.round(height * s));

      const outCanvas = document.createElement("canvas");
      outCanvas.width = outW;
      outCanvas.height = outH;
      const outCtx = outCanvas.getContext("2d");

      const maxGLDim = gl
        ? Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || DEFAULT_MAX_PNG_DIM, DEFAULT_MAX_PNG_DIM)
        : 0;

      if (gl && outW <= maxGLDim && outH <= maxGLDim) {
        const fbo = gl.createFramebuffer();
        const colorTex = gl.createTexture();

        gl.bindTexture(gl.TEXTURE_2D, colorTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, outW, outH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);


        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, colorTex, 0);

        const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        if (status === gl.FRAMEBUFFER_COMPLETE) {
          renderPointsGL(width, height, s, 1);
          const pixels = new Uint8Array(outW * outH * 4);
          gl.readPixels(0, 0, outW, outH, gl.RGBA, gl.UNSIGNED_BYTE, pixels);

          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.deleteFramebuffer(fbo);
          gl.deleteTexture(colorTex);

          // Restore viewport and display render
          renderPointsGL(width, height, dpr, 1);

          // Flip Y into 2D canvas
          const img = outCtx.createImageData(outW, outH);
          const rowBytes = outW * 4;
          for (let row = 0; row < outH; row++) {
            const srcStart = (outH - 1 - row) * rowBytes;
            img.data.set(pixels.subarray(srcStart, srcStart + rowBytes), row * rowBytes);
          }
          outCtx.putImageData(img, 0, 0);
        } else {
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.deleteFramebuffer(fbo);
          gl.deleteTexture(colorTex);
          renderPoints2D(outCtx, width, height, s, true);
        }
      } else {
        renderPoints2D(outCtx, width, height, s, true);
      }

      return new Promise((resolve, reject) => {
        outCanvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error("PNG encoding failed"));
        }, "image/png");
      });
    }

    function resize() {
      if (destroyed) return;
      syncCanvasSizes();
      renderNow();
    }

    function destroy() {
      if (destroyed) return;
      destroyed = true;
      cancelAnimation();
      hostElement.removeEventListener("pointerdown", onPointerDown);
      hostElement.removeEventListener("pointermove", onPointerMove);
      hostElement.removeEventListener("pointerup", finishPointer);
      hostElement.removeEventListener("pointercancel", finishPointer);
      hostElement.removeEventListener("wheel", onWheel);
      hostElement.removeEventListener("dblclick", onDblClick);
      hostElement.removeEventListener("keydown", onKeyDown);
      plotCanvas.removeEventListener("webglcontextlost", onContextLost);
      if (resizeObserver) resizeObserver.disconnect();
      teardownWebGL2();
      plotCanvas.remove();
      hudCanvas.remove();
      boxEl.remove();
      labelsEl.remove();
      delete hostElement.dataset.tool;
      delete hostElement.dataset.dragging;
    }

    syncCanvasSizes();
    refreshTheme();
    if (callbacks.onRenderer) callbacks.onRenderer(rendererName);
    scheduleRender();

    return {
      setPoints,
      setColors,
      setSizes,
      setAxes,
      setLabels,
      setMode,
      setTool,
      setSelectionMode,
      setDisplay,
      setSelection,
      getSelection,
      undo,
      redo,
      canUndo: () => history.canUndo(),
      canRedo: () => history.canRedo(),
      focus,
      fit,
      getCamera,
      setCamera,
      zoomBy,
      toPNG,
      resize,
      refreshTheme,
      setAriaLabel,
      getRenderer: () => rendererName,
      renderSync: renderNow,
      destroy
    };
  }

  return { create, math };
});
