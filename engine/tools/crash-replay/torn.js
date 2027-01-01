// Paint on metal that tears. The drawing's triangles are smaller than the metal's and do not end where those do, so where the
// metal parts, each that lies over the crack is cut in pieces, and every piece goes with the metal it lies on.

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const mix = (a, b, s) => a.map((v, k) => v + (b[k] - v) * s), CORNER = 20;
// How far round two pieces of metal may be joined and still count as side by side (m).
const ROUND = .15;

/// Which points of a recording were one, and until when.
export class Torn {
  constructor(r) { this.from = r.torn || []; this.when = r.tore || []; this.first = r.points - this.from.length; this.hit = new Set(this.from.map((_, k) => this.root(this.first + k))) }
  /// The point of the model that this one was.
  root(i) { while (i >= this.first) i = this.from[i - this.first]; return i }
  /// When two that were one parted (s); never if they are one still.
  parted(i, j) {
    let t = Infinity;
    // The younger is not yet there before it was torn off.
    while (i !== j) { if (i < j) [i, j] = [j, i]; if (i < this.first) return -Infinity; t = this.when[i - this.first]; i = this.from[i - this.first] }
    return t;
  }
}

/// The point of the triangle `t` (three places) that is closest to `p`, as shares of its last two corners.
function closest([a, b, c], p) {
  const u = sub(b, a), v = sub(c, a), w = sub(p, a), uu = dot(u, u), uv = dot(u, v), vv = dot(v, v), wu = dot(w, u), wv = dot(w, v), d = uu * vv - uv * uv || 1e-30;
  const x = (vv * wu - uv * wv) / d, y = (uu * wv - uv * wu) / d; if (x >= 0 && y >= 0 && x + y <= 1) return [x, y];
  const on = v => Math.min(1, Math.max(0, v)), e = sub(c, b), s = on(dot(sub(p, b), e) / (dot(e, e) || 1e-30)), all = [[on(wu / (uu || 1e-30)), 0], [0, on(wv / (vv || 1e-30))], [1 - s, s]];
  const far = ([x, y]) => { const o = w.map((v, k) => v - x * u[k] - y * (c[k] - a[k])); return dot(o, o) };
  return all.reduce((m, q) => far(q) < far(m) ? q : m);
}

/// What the tears of a recording `r` make of the drawing on the car whose metal starts at the triangle `car`, and what is cut from the
/// start, because it lies over two pieces of metal that nothing keeps together. `w`: the drawing, with
/// its corners as they are packed; `next`: how many corners there are before those that this adds to `more`. Returns the triangles that
/// are cut, each with when, which it is, and the corners of its pieces.
export function cuts(w, r, torn, car, next, more) {
  const { h, points, tris, ids, corners } = w, dv = new DataView(corners.buffer, corners.byteOffset), T = h.tris, now = r.tris, known = new Map(), out = [];
  const touched = new Uint8Array(T), hit = new Uint8Array(h.points), base = now[3 * car] !== undefined ? torn.root(now[3 * car]) - tris[0] : 0;
  for (const i of torn.from) { const k = torn.root(i) - base; if (k >= 0 && k < h.points) hit[k] = 1 }
  for (let t = 0; t < T; t++) touched[t] = hit[tris[3 * t]] | hit[tris[3 * t + 1]] | hit[tris[3 * t + 2]];
  const place = t => [0, 1, 2].map(k => { const i = 3 * tris[3 * t + k]; return [points[i], points[i + 1], points[i + 2]] });
  // What hangs from the metal counts as on the triangle that it follows the most.
  const net = t => h.nets[t - T - h.whole.length], home = t => net(t) ? h.hangers[net(t)[0]][3] : t;
  // When two triangles of the metal that meet at a point parted there.
  const direct = (a, b) => {
    let t = Infinity, met = false;
    for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) if (tris[3 * a + j] === tris[3 * b + k]) { met = true; t = Math.min(t, torn.parted(now[3 * (car + a) + j], now[3 * (car + b) + k])) }
    return met ? t : null;
  };
  const around = function* (a) { for (let k = 0; k < 3; k++) for (let j = w.start[tris[3 * a + k]]; j < w.start[tris[3 * a + k] + 1]; j++) yield w.around[j] };
  // The middle of each triangle, and the pairs of them that nothing keeps together: the same for every car.
  const mids = w.mids ??= Float32Array.from({ length: 3 * T }, (_, i) => { const t = i / 3 | 0, k = i % 3; return (points[3 * tris[3 * t] + k] + points[3 * tris[3 * t + 1] + k] + points[3 * tris[3 * t + 2] + k]) / 3 }), loose = w.loose ??= new Set();
  const apart = (a, b) => Math.hypot(mids[3 * a] - mids[3 * b], mids[3 * a + 1] - mids[3 * b + 1], mids[3 * a + 2] - mids[3 * b + 2]);
  // Two that do not meet hold together for as long as one of the shortest ways from triangle to triangle between them does. If that is
  // a long way round (a sill and the floor beside it meet at its far end), nothing keeps them side by side, and they part at once.
  const way = (a, b) => {
    const seen = new Set([a]), most = ROUND + 1.5 * apart(a, b); let on = new Map([[a, [Infinity, 0]]]);
    while (on.size && !seen.has(b)) {
      const next = new Map();
      for (const [m, [t, far]] of on) for (const n of around(m)) if (!seen.has(n)) {
        const had = next.get(n) ?? [-Infinity, Infinity], l = far + apart(m, n); if (l > most) continue;
        next.set(n, [Math.max(had[0], Math.min(t, touched[m] || touched[n] ? direct(m, n) : Infinity)), Math.min(had[1], l)]);
      }
      for (const n of next.keys()) seen.add(n);
      on = next;
    }
    return on.get(b)?.[0];
  };
  const parted = (a, b) => {
    if (a === b || a >= T || b >= T) return Infinity;
    const key = a < b ? a * T + b : b * T + a; let t = known.get(key);
    if (t === undefined) { t = loose.has(key) ? 0 : way(a, b); if (t === undefined) { loose.add(key); t = 0 } known.set(key, t) }
    return t;
  };
  const read = i => {
    const o = CORNER * i, t = dv.getUint16(o, true), on = [dv.getUint16(o + 2, true) / 65535, dv.getUint16(o + 4, true) / 65535], [a, b, c] = net(t) ? net(t).map(g => h.hangers[g]) : place(t);
    const f = [dv.getInt16(o + 12, true) / 32767, dv.getInt16(o + 14, true) / 32767], n = [f[0], f[1], 1 - Math.abs(f[0]) - Math.abs(f[1])];
    if (n[2] < 0) [n[0], n[1]] = [(1 - Math.abs(n[1])) * (n[0] < 0 ? -1 : 1), (1 - Math.abs(n[0])) * (n[1] < 0 ? -1 : 1)];
    const l = Math.hypot(...n), p = a.map((v, k) => v + on[0] * (b[k] - v) + on[1] * (c[k] - v) + dv.getInt16(o + 6 + 2 * k, true) * h.unit);
    return { i, t: home(t), p, n: n.map(v => v / l), tint: dv.getUint32(o + 16, true) };
  };
  // A corner more, on the metal that `c` lies on.
  const add = (c, p, n) => {
    const m = place(c.t), on = closest(m, p), b = new Uint8Array(CORNER), o = new DataView(b.buffer), s = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]) || 1;
    let f = [n[0] / s, n[1] / s]; if (n[2] < 0) f = [(1 - Math.abs(f[1])) * (f[0] < 0 ? -1 : 1), (1 - Math.abs(f[0])) * (f[1] < 0 ? -1 : 1)];
    const whole = (v, most) => Math.max(-most, Math.min(most, Math.round(v)));
    o.setUint16(0, c.t, true); on.forEach((v, k) => o.setUint16(2 + 2 * k, whole(v * 65535, 65535), true));
    for (let k = 0; k < 3; k++) o.setInt16(6 + 2 * k, whole((p[k] - m[0][k] - on[0] * (m[1][k] - m[0][k]) - on[1] * (m[2][k] - m[0][k])) / h.unit, 32767), true);
    f.forEach((v, k) => o.setInt16(12 + 2 * k, whole(v * 32767, 32767), true)); o.setUint32(16, c.tint, true);
    more.push(b); return next++;
  };
  const far = (c, p) => { const m = place(c.t), [x, y] = closest(m, p), o = p.map((v, k) => v - m[0][k] - x * (m[1][k] - m[0][k]) - y * (m[2][k] - m[0][k])); return dot(o, o) };
  // How far from `a` to `b` it is as close to the metal of one as of the other.
  const middle = (a, b) => { let [l, r] = [0, 1]; for (let k = 0; k < 8; k++) { const s = (l + r) / 2, p = mix(a.p, b.p, s); if (far(a, p) < far(b, p)) l = s; else r = s } return Math.min(.95, Math.max(.05, l)) };

  // What hangs tears by itself (`hold` in scene.js), if what its corners hang from is one piece: a hose from the engine to the body
  // can be drawn between two that share no hanger.
  const linked = (a, b) => a === b || net(a).some(g => net(b).includes(g)), hangs = t => t.every(net) && [0, 1, 2].filter(c => linked(t[c], t[(c + 1) % 3])).length > 1;

  for (let k = 0; k < h.solid; k++) {
    const t = [0, 1, 2].map(c => dv.getUint16(CORNER * ids[3 * k + c], true)); if (t[0] === t[1] && t[1] === t[2] || hangs(t)) continue;
    const apart = [0, 1, 2].map(c => parted(home(t[c]), home(t[(c + 1) % 3]))), whole = apart.filter(v => v === Infinity).length;
    // Two of the three sides uncut: they all hang together still.
    if (whole > 1) continue;
    const c = [0, 1, 2].map(c => read(ids[3 * k + c])), when = Math.max(0, Math.min(...apart)), pieces = [];
    const at = (i, j) => { const s = middle(c[i], c[j]); return [mix(c[i].p, c[j].p, s), mix(c[i].n, c[j].n, s)] };
    if (whole) {
      const m = apart.indexOf(Infinity), n = (m + 1) % 3, l = (m + 2) % 3, p = at(l, m), q = at(l, n);
      const [a, b] = [add(c[m], ...p), add(c[n], ...q)]; pieces.push(c[l].i, add(c[l], ...p), add(c[l], ...q), a, c[m].i, c[n].i, a, c[n].i, b);
    } else {
      const side = [at(0, 1), at(1, 2), at(2, 0)], mid = [0, 1].map(k => c[0].p.map((_, j) => ['p', 'n'].map(v => (c[0][v][j] + c[1][v][j] + c[2][v][j]) / 3)[k]));
      c.forEach((v, i) => { const [a, g, b] = [add(v, ...side[i]), add(v, ...mid), add(v, ...side[(i + 2) % 3])]; pieces.push(v.i, a, g, v.i, g, b) });
    }
    out.push({ when, k, pieces });
  }
  return out.sort((a, b) => a.when - b.when);
}
