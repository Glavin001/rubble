// node wheels.mjs REC.json [radius=0.325] [by=part] [top=12] [every=1] [json=OUT]: how much of a car's metal is drawn inside its wheels. A wheel is
// the cylinder that its drawing fills when built, and goes and turns as that does. Each triangle of the recording is cut into pieces of
// under a centimetre, and the area of those is summed that lie deeper in a wheel than `DEEP`, for each moment. What touches a wheel as
// built (its knuckle, its shaft) is left out. It reads the recording alone, so it does not know what made it nor what that took a wheel to be.
// A recording has a few corners for a tyre, which stand off the round one of the car's drawing: `radius` tells what that one's is (m).
import { readFileSync, writeFileSync } from 'node:fs'; import { inflateSync } from 'node:zlib'; import { pathToFileURL } from 'node:url';
const PIECE = .01, DEEP = .005, WHEEL = /^wheel_(?!house|arch|well)/;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const mean = p => [0, 1, 2].map(k => p.reduce((s, x) => s + x[k], 0) / p.length);

/// A recording with its places unpacked.
export function read(file) {
  const r = JSON.parse(readFileSync(file)), pos = inflateSync(Buffer.from(r.pos, 'base64')), n = 3 * r.points, P = r.P = new Uint16Array(n * r.t.length);
  for (let f = 0; f < r.t.length; f++) for (let i = 0; i < n; i++) P[f * n + i] = (f ? P[(f - 1) * n + i] : 0) + pos[2 * f * n + i] + 256 * pos[2 * f * n + n + i];
  return r;
}
/// The wheels of a recording: of each its points, and as built its middle, its axle, how wide it is to either side and its radius. A
/// wheel is a ring of pairs of points: the axle is the way that its points are spread the least, for it is wider than it is thick.
export function wheels(r, place) {
  const from = r.cars?.length ? r.cars : [0], out = [];
  from.forEach((first, car) => {
    const by = new Map(); for (let t = first; t < (from[car + 1] ?? r.part.length); t++) { const p = r.parts[r.part[t]]; if (WHEEL.test(p)) { if (!by.has(p)) by.set(p, new Set()); for (let k = 0; k < 3; k++) by.get(p).add(r.tris[3 * t + k]) } }
    for (const [name, own] of by) {
      const points = [...own], x = points.map(i => place(0, i)), mid = mean(x), wide = [0, 1, 2].map(k => Math.max(...x.map(p => Math.abs(p[k] - mid[k])))), a = wide.indexOf(Math.min(...wide));
      out.push({ car, name, points, x, mid, axle: [0, 1, 2].map(k => +(k === a)), half: wide[a], radius: Math.max(...x.map(p => Math.hypot(...sub(p, mid).filter((_, k) => k !== a)))) });
    }
  });
  return out;
}
/// Where a wheel is at a moment, as a whole: the turn that brings its points as built closest to where they are (by polar decomposition).
function stands(w, now) {
  const a = mean(w.x), b = mean(now), M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; w.x.forEach((p, i) => { const u = sub(p, a), v = sub(now[i], b); for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) M[j][k] += v[j] * u[k] });
  let R = M; for (let n = 0; n < 60; n++) { const [x, y, z] = R, c = [cross(y, z), cross(z, x), cross(x, y)], d = dot(x, c[0]), g = Math.cbrt(Math.abs(d)) || 1; R = R.map((row, j) => row.map((v, k) => .5 * (v / g + c[j][k] * g / d))) }
  const turn = v => R.map(row => dot(row, v)); return { mid: turn(sub(w.mid, a)).map((v, k) => v + b[k]), axle: turn(w.axle) };
}
/// For each moment of `r`, what lies in its wheels: the area (m²) and how deep it goes (m) by triangle.
export function inside(r, { every = 1, radius } = {}) {
  const n = r.points, place = (f, i) => [0, 1, 2].map(k => r.origin[k] + r.P[3 * (f * n + i) + k] * r.unit), all = wheels(r, place), still = new Set(r.still ?? []), T = r.part.length;
  const metal = []; for (let t = 0; t < T; t++) { const p = r.parts[r.part[t]]; if (!still.has(r.part[t]) && !WHEEL.test(p) && !/^weight/.test(p)) metal.push(t) }
  const at = f => {
    const hit = new Map(), set = all.map(w => ({ ...stands(w, w.points.map(i => place(f, i))), half: w.half, radius: radius ?? w.radius })), O = 3 * f * n;
    for (const t of metal) for (const w of set) {
      const i = O + 3 * r.tris[3 * t], reach = w.radius + w.half + .3; let near = true; for (let k = 0; k < 3 && near; k++) near = Math.abs(r.origin[k] + r.P[i + k] * r.unit - w.mid[k]) < reach; if (!near) continue;
      const c = [0, 1, 2].map(k => { const d = sub(place(f, r.tris[3 * t + k]), w.mid), l = dot(d, w.axle); return [l, d.map((v, k) => v - l * w.axle[k])] });
      if (c.every(v => v[0] > w.half) || c.every(v => v[0] < -w.half)) continue;
      const p = c.map(([l, d]) => d.map((v, k) => v + l * w.axle[k])), u = sub(p[1], p[0]), v = sub(p[2], p[0]), area = .5 * Math.hypot(...cross(u, v)), long = Math.max(Math.hypot(...u), Math.hypot(...v), Math.hypot(...sub(u, v))), N = Math.max(1, Math.min(200, Math.ceil(long / PIECE)));
      let sum = 0, deep = 0;
      for (let a = 0; a < N; a++) for (let b = 0; b < 2 * (N - a) - 1; b++) {
        // The middles of the pieces, those that stand up and those between.
        const h = b >> 1, e = b & 1 ? 2 / 3 : 1 / 3, s = (a + e) / N, q = (h + e) / N, x = [0, 1, 2].map(k => p[0][k] + s * u[k] + q * v[k]), l = dot(x, w.axle), far = Math.sqrt(Math.max(0, dot(x, x) - l * l)), d = Math.min(w.half - Math.abs(l), w.radius - far);
        if (d > DEEP) { sum += area / (N * N); deep = Math.max(deep, d) }
      }
      if (sum) { const had = hit.get(t) ?? [0, 0]; hit.set(t, [had[0] + sum, Math.max(had[1], deep)]) }
    }
    return hit;
  };
  const built = at(0), out = []; for (let f = 0; f < r.t.length; f += every) { const hit = at(f); for (const t of built.keys()) hit.delete(t); out.push({ f, t: r.t[f], hit }) }
  return { wheels: all, built, moments: out };
}
/// The area (cm²) and the depth (mm) of what a moment has in the wheels, of the triangles that `of` tells.
export const sum = (hit, of = () => true) => { let area = 0, deep = 0; for (const [t, [a, d]] of hit) if (of(t)) { area += 1e4 * a; deep = Math.max(deep, 1e3 * d) } return { area, deep } };

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [file, ...rest] = process.argv.slice(2), o = Object.fromEntries(rest.map(a => a.split('='))), r = read(file), { wheels: all, moments } = inside(r, { every: Number(o.every ?? 1), radius: o.radius && +o.radius });
  const each = moments.map(m => ({ ...m, ...sum(m.hit) })), most = each.reduce((a, b) => b.area > a.area ? b : a), last = each.at(-1), tell = m => `${m.area.toFixed(0)} cm2, ${m.deep.toFixed(0)} mm deep at ${m.t} s`;
  console.log(`${file}: ${all.length} wheels of ${(1e3 * (o.radius ?? all[0]?.radius)).toFixed(0)} by ${(2e3 * all[0]?.half).toFixed(0)} mm; most ${tell(most)}; at the end ${tell(last)}; over all moments ${(each.reduce((s, m) => s + m.area, 0) / each.length).toFixed(0)} cm2`);
  if (o.by) { const parts = new Map(); for (const [k, m] of [[0, most], [1, last]]) for (const [t, [a, d]] of m.hit) { const p = r.parts[r.part[t]], l = parts.get(p) ?? [0, 0, 0, 0]; l[2 * k] += 1e4 * a; l[2 * k + 1] = Math.max(l[2 * k + 1], 1e3 * d); parts.set(p, l) } [...parts].sort((a, b) => b[1][0] + b[1][2] - a[1][0] - a[1][2]).slice(0, Number(o.top ?? 12)).forEach(([p, l]) => console.log(`  ${p.padEnd(24)} ${l[0].toFixed(0)} cm2 ${l[1].toFixed(0)} mm, end ${l[2].toFixed(0)} cm2 ${l[3].toFixed(0)} mm`)) }
  if (o.json) writeFileSync(o.json, JSON.stringify(each.map(m => ({ t: m.t, area: m.area, deep: m.deep }))));
}
