// node teeth.mjs REC.json CAR.json SECONDS [top=12] [dir=.]: how much of the paint looks jagged at that moment. It counts the drawn
// triangles with an edge more than half as long again as it was, and 1 cm, and sums what those edges grew by, for each drawing.
// What is no longer drawn, as trim that snapped, is counted by itself: leaving things out is not the same as drawing them well.
import { readFileSync } from 'node:fs'; import { inflateSync } from 'node:zlib'; import { resolve } from 'node:path';
const words = process.argv.slice(2), opt = Object.fromEntries(words.filter(w => w.includes('=')).map(w => w.split('='))), [rec, car, seconds] = words.filter(w => !w.includes('='));
const from = f => import(resolve(opt.dir ?? import.meta.dirname, f)), { Scene } = await from('scene.js'), T = +seconds;
// The page's own code, with nothing to draw on: all that is kept is what it would hand to the graphics card.
const s = Object.create(Scene.prototype); let cornersOf = null;
Object.assign(s, { gl: new Proxy({}, { get: (_, k) => k === 'getAttribLocation' ? () => -1 : () => ({}) }), buf: {}, solid: null, program: null, fill() {}, rend() {},
  cloth: () => ({ vb: {}, ib: {}, vao: {} }), numbers: rows => ({ t: {}, rows, v: new Float32Array(4096 * rows) }),
  store(d) { if (s.wear && d instanceof Uint8Array && d.length > s.wear.corners.length) cornersOf = d; return {} } });
const b = Buffer.from(JSON.parse(readFileSync(car)).paint, 'base64'); s.dress(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const r = JSON.parse(readFileSync(rec)), pos = inflateSync(Buffer.from(r.pos, 'base64')), n = 3 * r.points, P = new Uint16Array(n);
for (let f = 0; f < r.t.length && (f === 0 || r.t[f] <= T); f++) for (let i = 0; i < n; i++) P[i] += pos[2 * f * n + i] + 256 * pos[2 * f * n + n + i];
if (r.folds) { const { Folds } = await from('folds.js'), un = k => new Uint8Array(inflateSync(Buffer.from(r.folds[k], 'base64'))), f = r.t.filter(t => t <= T).length - 1; (r.folded = new Folds(r.folds, un('ids'), un('shift'), r.t.length)).at(Math.max(0, f - 1), f ? 1 : 0) }
s.use(r, new Float32Array(3 * r.tris.length)); r.tris.forEach((p, i) => { for (let a = 0; a < 3; a++) s.v[3 * i + a] = r.origin[a] + P[3 * p + a] * r.unit });
s.pose(true, T);
const w = s.wear, h = w.h, corners = cornersOf ?? w.corners, dv = new DataView(corners.buffer, corners.byteOffset), arms = s.swing ?? s.turn;
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], far = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const turned = (q, v) => { const u = cross(q, v).map((x, i) => x + q[3] * v[i]), z = cross(q, u); return v.map((x, i) => x + 2 * z[i]) };
const on = i => dv.getUint16(20 * i, true), slot = (c, i, k) => 4 * (3 * (c * w.all + on(i)) + k);
const place = (i, c) => {
  const x = dv.getUint16(20 * i + 2, true) / 65535, y = dv.getUint16(20 * i + 4, true) / 65535, W = [1 - x - y, x, y], off = [6, 8, 10].map(d => dv.getInt16(20 * i + d, true) * h.unit);
  const at = [0, 1, 2].map(k => w.built.v.subarray(4 * (3 * on(i) + k), 4 * (3 * on(i) + k) + 3)), here = [0, 1, 2].map(j => W[0] * at[0][j] + W[1] * at[1][j] + W[2] * at[2][j]), is = [0, 0, 0], apart = w.hang ? s.place.v[slot(c, i, 0) + 3] : 0;
  // As the shader has it (CARRY in scene.js).
  if (apart < 0) { let j = -apart - 1; if (j > 2) j = W.indexOf(Math.max(...W)); else if (W[j] <= .5) { W[j] = 0; const all = W[0] + W[1] + W[2]; W.forEach((v, k) => W[k] = v / all); j = 3 } if (j < 3) W.forEach((_, k) => W[k] = +(k === j)) }
  const mid = [0, 1, 2].map(j => W[0] * at[0][j] + W[1] * at[1][j] + W[2] * at[2][j]);
  for (let k = 0; k < 3; k++) { const e = slot(c, i, k), g = turned(arms.v.subarray(e, e + 4), off.map((v, j) => v + here[j] - mid[j] + (s.round ?? .6) * (mid[j] - at[k][j]))); for (let j = 0; j < 3; j++) is[j] += W[k] * (s.place.v[e + j] + g[j]) }
  // The folds of the skin.
  const own = w.skins && i < h.corners ? new DataView(w.skins.buffer, w.skins.byteOffset + 8 * i, 8) : null, hangs = own && own.getUint16(0, true) !== 65535, t = c * w.all + (hangs ? own.getUint16(0, true) : on(i));
  const first = s.folds && dv.getUint8(20 * i + 19) >> 5 === 4 ? s.crease.v[4 * t] : 0;
  if (first > 0) {
    const N = s.folds.fine, X = (hangs ? own.getUint16(2, true) / 65535 : x) * N, Y = (hangs ? own.getUint16(4, true) / 65535 : y) * N, a = Math.min(N, Math.floor(X)), b = Math.min(N, Math.floor(Y)), u = X - a, v = Y - b, up = u + v > 1 && a + b + 2 <= N, go = [0, 0, 0]; let much = 0;
    const those = up ? [[a + 1, b + 1, u + v - 1], [a, b + 1, 1 - u], [a + 1, b, 1 - v]] : [[a, b, 1 - u - v], [a + 1, b, u], [a, b + 1, v]];
    for (const [p, q, f] of those) { const [k, l] = p + q > N ? [a, b] : [p, q], e = 4 * (first + 3 * (k * (2 * N + 3 - k) / 2 + l)); for (let j = 0; j < 3; j++) go[j] += f * s.crease.v[e + j]; much += f * s.crease.v[e + 3] }
    for (let j = 0; j < 3; j++) is[j] += go[j] * much * (hangs ? own.getUint16(6, true) / 65535 : 1);
  }
  return [here.map((v, j) => v + off[j]), is];
};
/// Whether a triangle is more than twice as long some way as it was.
const bridge = v => {
  const side = (k, t) => v[k][t].map((x, j) => x - v[0][t][j]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], [a, b, c, d] = [side(1, 0), side(2, 0), side(1, 1), side(2, 1)];
  const A = dot(a, a), B = dot(a, b), C = dot(b, b), l = Math.max(A * C - B * B, 1e-30), E = dot(c, c), F = dot(c, d), G = dot(d, d), t = .5 * (C * E - 2 * B * F + A * G) / l;
  return t + Math.sqrt(Math.max(t * t - (E * G - F * F) / l, 0)) > 4;
};
const by = {}, all = { n: 0, bad: 0, grew: 0, gone: 0, goneBad: 0, goneGrew: 0, area: 0, goneArea: 0 };
s.cars.forEach((_, c) => {
  const known = new Map(), at = i => { let v = known.get(i); if (!v) known.set(i, v = place(i, c)); return v }, cut = new Map((s.cut?.[c]?.cut ?? []).filter(t => t.when <= T).map(t => [t.k, t.pieces]));
  let m = 0; const see = ids => {
    const one = by[h.meshes[m][0]] ??= { n: 0, bad: 0, grew: 0, gone: 0, goneBad: 0, goneGrew: 0, area: 0, goneArea: 0 };
    for (let i = 0; i < ids.length; i += 3) {
      const v = [0, 1, 2].map(k => at(ids[i + k])), lost = w.hang && [0, 1, 2].some(k => s.place.v[slot(c, ids[i + k], 0) + 3] < 0) && bridge(v); let most = 0;
      const [p0, p1, p2] = v.map(x => x[0]), area = Math.hypot(...cross(p1.map((x, k) => x - p0[k]), p2.map((x, k) => x - p0[k]))) / 2;
      for (let k = 0; k < 3; k++) { const p = v[k], q = v[(k + 1) % 3], was = far(p[0], q[0]), is = far(p[1], q[1]); if (is > 1.5 * was + .01) most = Math.max(most, is - was) }
      for (const x of [one, all]) { x.area += area; if (lost) x.goneArea += area; if (lost) { x.gone++; if (most) x.goneBad++; x.goneGrew += most } else { x.n++; if (most) x.bad++; x.grew += most } }
    }
  };
  for (let k = 0; k < h.solid; k++) { while (k >= h.meshes[m][1]) m++; see(cut.get(k) ?? w.ids.subarray(3 * k, 3 * k + 3)) }
});
const tell = (name, x) => console.log(name.padEnd(42), `${x.bad} of ${x.n} jagged, ${x.grew.toFixed(1)} m; not drawn ${x.gone}, of which ${x.goneBad} would be, ${x.goneGrew.toFixed(1)} m; ${(1e4 * x.goneArea).toFixed(0)} cm2, ${(100 * x.goneArea / x.area).toFixed(1)} % of it`);
tell(`${rec.split('/').pop()} at ${T} s`, all);
Object.entries(by).sort(opt.by === 'gone' ? (a, b) => b[1].goneArea - a[1].goneArea : (a, b) => b[1].grew - a[1].grew).slice(0, +(opt.top ?? 12)).forEach(([k, x]) => tell('  ' + k, x));
