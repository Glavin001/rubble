// What a crash scatters: the dice of toughened panes, splinters of a windscreen, pieces of lamp glass and of plastic panels,
// flakes of paint and bits of metal from torn edges, dirt from under the car. This is the drawing's alone: it is worked out from
// a recording that is already finished, and nothing of it goes back into the physics (the solver that made the recording did not
// know of it, and the car does not weigh less for it). No drawing here either (`litter.js` does that), so that it can be tested.
//
// How much there is follows from what broke: a pane's dice have the area that the pane had, pieces of plastic are pieces cut out
// of the drawn sheet, flakes go by the metres torn, dirt by the speed that was lost. Each piece leaves with the speed that its
// place on the car had, and a little of its own; then it falls, and lands on whatever of the recorded cars, walls and floor it
// meets, moving as they were. It is worked out once, from the start, with the same random numbers in every run: a moment looks
// the same whether it was played up to or jumped to.
import { Torn } from './torn.js';

const G = 9.81, FLOOR = .003; // gravity (m/s²), and how high the middle of what lies on the floor is (m)
const DIE = 1e-4, PANE = .004; // glass to a die of a toughened pane (m²), and how thick the pane is (m)
// A pane breaks once it is stretched by more than glass can take, .2 %, and its rubber or glue can give, 5 mm a side across its short way.
const GLASS = .002, SEAL = .010, STRUCK = 2.5, TOUCH = .02;
const CRACK = .01, FOLD = .14, SPLINTERS = .015; // of a windscreen: the stretch that cracks it, that splinters it, and how much of it then comes off
const LENS = .03, CRUSHED = .15, LENS_PIECE = 2.2e-3; // of a lamp: the stretch that cracks it, that empties it, and a piece of it (m²)
const SHARD_EACH = .35, SHARD = [8e-4, 5e-3], SHARD_MOST = .03; // of plastic: metres torn to a piece, and its size (m²)
const FLAKE_EACH = .035, BIT_EACH = .6; // metres torn to a flake of paint, and to a bit of metal
const DIRT = 9; // crumbs of dirt to a car, for each m/s that it loses
const CELL = .12, SLOTS = 1 << 15;
export const KIND = { glass: 0, paint: 1, metal: 2, dirt: 3, plastic: 4, lens: 5 };
// How each kind falls: the speed at which the air holds it (m/s), how much it bounces, how much it rubs.
const FALL = [[14, .22, .45], [2.2, .05, .6], [16, .3, .4], [9, .05, .8], [6.5, .2, .4], [7, .25, .4]];
const PLASTIC = /bumper_cover|splitter|skirt|wing|spoiler|mirror|grille|lip_|mudflap/, SHEET = /outer|fender|roof_panel|trunk|hood|bumper_cover|skirt|splitter/, UNDER = /arch|wheel_house|sill|floor|apron|skid/;

// The same numbers in every run.
export const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 };
const half = a => a.length ? Float64Array.from(a).sort()[a.length >> 1] : 0;

export class Debris {
  /// `r`: a recording with its places unpacked in `P`; `wear`: the drawing that its cars wear, if they do; `cars`: the first triangle of each that does.
  constructor(r, wear = null, cars = []) {
    this.r = r; this.F = r.t.length; this.next = random(11); this.made = []; this.shards = []; this.shed = [];
    const T = r.tris.length / 3; this.from = r.cars?.length ? r.cars : [0]; this.to = this.from.map((_, c) => this.from[c + 1] ?? T);
    // When each triangle broke, whether it is gone then, and whether that is because it flew off as a piece.
    this.when = new Float64Array(T).fill(Infinity); this.fell = new Uint8Array(T); this.off = new Float64Array(T).fill(Infinity);
    this.frame = Array.from({ length: this.F }); this.area = new Float32Array(T); this.side = new Float32Array(3 * T);
    const x = this.places(0); for (let t = 0; t < T; t++) { const [a, b, c] = [0, 1, 2].map(k => 3 * r.tris[3 * t + k]); this.area[t] = area(x, a, b, c); [[a, b], [b, c], [c, a]].forEach(([p, q], k) => { this.side[3 * t + k] = gap(x, p, q) }) }
    this.still = new Set(r.still || []); this.byPart = new Map();
    this.from.forEach((c, i) => { for (let t = c; t < this.to[i]; t++) { const p = r.part[t]; if (this.still.has(p)) continue; const k = i + ' ' + r.parts[p]; let l = this.byPart.get(k); if (!l) this.byPart.set(k, l = { car: i, name: r.parts[p], own: [] }); l.own.push(t) } });
    this.dye = tints(r, wear, cars);
    // One that tells itself what of its glass broke has its own dice (glass.js).
    if (!r.broke?.length) this.panes(); else for (const [k, t, fell] of r.broke) { this.when[k] = t; this.fell[k] = fell }
    this.torn(); this.dirt(); if (wear) this.lamps(wear, cars);
    this.fly(); this.frame = null;
  }
  /// Where every point is in picture `f` (x, y, z in turn).
  places(f) { let x = this.frame[f]; if (x) return x; const { P, points, origin, unit } = this.r, n = 3 * points; x = this.frame[f] = new Float32Array(n); for (let i = 0; i < n; i++) x[i] = origin[i % 3] + P[f * n + i] * unit; return x }
  /// By how much the sides of the triangle `t` have changed at most by picture `f`, as a share.
  stretch(f, t) { const x = this.places(f), i = 3 * t, T = this.r.tris; let most = 0; for (let k = 0; k < 3; k++) most = Math.max(most, Math.abs(gap(x, 3 * T[i + k], 3 * T[i + (k + 1) % 3]) / (this.side[i + k] || 1) - 1)); return most }
  /// By how much every side of the triangles `own` has, the least first.
  change(f, own) { const x = this.places(f), T = this.r.tris; return Float64Array.from({ length: 3 * own.length }, (_, i) => { const o = 3 * own[i / 3 | 0], k = i % 3; return Math.abs(gap(x, 3 * T[o + k], 3 * T[o + (k + 1) % 3]) / (this.side[o + k] || 1) - 1) }).sort() }
  /// Whether a wall or a pole is up against any of the triangles `own`.
  against(f, own) {
    const T = this.r.tris; if (!this.walls) { const x = this.places(0), by = new Map(); this.r.part.forEach((p, t) => { if (!this.still.has(p) || this.r.parts[p] === 'ground') return; let b = by.get(p); if (!b) by.set(p, b = [[1e9, 1e9, 1e9], [-1e9, -1e9, -1e9]]); for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) { const v = x[3 * T[3 * t + c] + k]; b[0][k] = Math.min(b[0][k], v - TOUCH); b[1][k] = Math.max(b[1][k], v + TOUCH) } }); this.walls = [...by.values()] }
    const x = this.places(f); return this.walls.some(([lo, hi]) => own.some(t => { const m = [0, 0, 0]; for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) m[k] += x[3 * T[3 * t + c] + k] / 3; return m.every((v, k) => v > lo[k] && v < hi[k]) }));
  }
  /// How long a part was, from corner to corner.
  length(own) { const x = this.places(0), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const t of own) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) { const v = x[3 * this.r.tris[3 * t + c] + k]; lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v) } return dist(lo, hi) }
  spot(f, t, w) { const x = this.places(f), T = this.r.tris; return [0, 1, 2].map(k => w[0] * x[3 * T[3 * t] + k] + w[1] * x[3 * T[3 * t + 1] + k] + w[2] * x[3 * T[3 * t + 2] + k]) }
  /// How fast the place `w` on the triangle `t` goes about picture `f`.
  speed(f, t, w) { const g = Math.max(1, f), a = this.spot(g - 1, t, w), b = this.spot(g, t, w), d = this.r.t[g] - this.r.t[g - 1]; return b.map((v, k) => (v - a[k]) / d) }
  /// How fast a car goes as a whole.
  whole(f, car) { const l = this.wholes ??= new Map(), key = f * 64 + car; let v = l.get(key); if (v) return v; const all = [[], [], []]; for (let t = this.from[car]; t < this.to[car]; t += 41) if (!this.still.has(this.r.part[t])) this.speed(f, t, MIDDLE).forEach((v, k) => all[k].push(v)); l.set(key, v = all.map(half)); return v }
  normal(f, t) { const [a, b, c] = [0, 1, 2].map(k => this.spot(f, t, [+(k === 0), +(k === 1), +(k === 2)])); return unit(cross(sub(b, a), sub(c, a))) }
  ball() { const { next } = this, turn = 6.283 * next(), up = 2 * next() - 1, l = Math.cbrt(next()), flat = l * Math.sqrt(1 - up * up); return [flat * Math.cos(turn), l * up, flat * Math.sin(turn)] }
  some() { const { next } = this; let [p, q] = [next(), next()]; if (p + q > 1) [p, q] = [1 - p, 1 - q]; return [1 - p - q, p, q] }
  /// A piece that rides on the triangle `t` from picture `born` and leaves it at `f`, `kick` faster than it.
  add(kind, size, color, t, w, born, f, kick, more) { this.made.push({ kind, size, color, t, w, born, f: Math.min(Math.max(f, born), this.F), kick, id: this.made.length, spin: 10 + 50 * this.next(), ...more }) }

  /// The panes: which break and when, and the dice that they fall to.
  panes() {
    const { r, next, F } = this;
    for (const { name, own } of this.byPart.values()) {
      if (!/^glass/.test(name)) continue;
      const area = own.reduce((a, t) => a + this.area[t], 0), short = area / this.length(own), change = f => this.change(f, own);
      if (/windshield|windscreen/.test(name)) {
        // Two sheets of glass with a foil between: it cracks and hangs together, and where it is folded sharply it splinters.
        for (const t of own) for (let f = 1; f < F; f++) {
          const s = this.stretch(f, t); if (s > CRACK && this.when[t] === Infinity) this.when[t] = r.t[f]; if (s < FOLD) continue;
          for (let n = Math.floor(this.area[t] * SPLINTERS / 9e-6 + next()); n > 0; n--) { const b = .002 + .002 * next(); this.add(KIND.glass, [b, .002, .002 + .002 * next()], [1, 1, 1], t, this.some(), f, f, mul(this.ball(), .9)) }
          break;
        }
        continue;
      }
      const most = GLASS + SEAL / short; let f = 1; // All of it bent that far, a tenth of it struck in, or a wall or pole against it.
      while (f < F) { const c = change(f); if (c[c.length >> 1] >= most || c[Math.floor(.9 * c.length)] >= STRUCK * most || this.against(f, own)) break; f++ } if (f === F) continue;
      const dice = []; for (const t of own) { this.when[t] = r.t[f]; this.fell[t] = 1; for (let n = Math.floor(this.area[t] / DIE + next()); n > 0; n--) dice.push([t, this.some(), .5 + next()]) }
      // As much glass as there was; it stands for a moment, crazed, and then goes from one place outwards.
      const fair = area / DIE / dice.reduce((a, d) => a + d[2], 0), start = dice[next() * dice.length | 0], first = start && this.spot(f, start[0], start[1]);
      for (const [t, w, much] of dice) {
        const wide = Math.sqrt(DIE * much * fair), long = 1 + .5 * (next() - .5), at = this.spot(f, t, w), wait = .004 + .05 * dist(at, first) - .02 * Math.log(1 - .98 * next());
        let g = f; while (g < F && r.t[g] < r.t[f] + wait) g++;
        const out = this.normal(Math.min(g, F - 1), t), push = (next() < .5 ? -1 : 1) * (.15 + .9 * next() * next());
        this.add(KIND.glass, [wide * long, PANE, wide / long], [1, 1, 1], t, w, f, g, this.ball().map((v, k) => .35 * v + push * out[k]));
      }
    }
  }
  /// What comes off torn edges: pieces of plastic, cut out of the sheet, flakes of its paint, bits of metal.
  torn() {
    const { r, next } = this, torn = new Torn(r); if (!torn.from.length) return;
    const at = new Map(), done = new Map(); r.tris.forEach((i, k) => { let l = at.get(i); if (!l) at.set(i, l = []); l.push(k / 3 | 0) });
    torn.from.map((_, k) => k).sort((a, b) => torn.when[a] - torn.when[b] || a - b).forEach(k => {
      const own = at.get(torn.first + k); if (!own) return; const t = own[next() * own.length | 0], p = r.part[t], name = r.parts[p]; if (this.still.has(p) || /^glass|^weight|^lump|^wheel|lamp/.test(name)) return;
      const car = this.from.findLastIndex(c => c <= t), key = car + ' ' + name, d = done.get(key) ?? { shard: .5 * SHARD_EACH, flake: 0, bit: .5 * BIT_EACH }; done.set(key, d);
      const f = r.t.findIndex(x => x >= torn.when[k]), long = Math.min(.06, (this.side[3 * t] + this.side[3 * t + 1] + this.side[3 * t + 2]) / 3), sheet = SHEET.test(name), plastic = PLASTIC.test(name); if (f < 1) return;
      const fast = () => { const w = this.some(), a = this.speed(f, t, w), b = this.whole(Math.max(1, f - 1), car), n = this.normal(f, t), hard = .4 + .05 * Math.hypot(...sub(a, b)), s = (next() < .5 ? -1 : 1) * hard * next(); return [w, this.ball().map((v, k) => hard * v + s * n[k])] };
      if (sheet) for (d.flake += long; d.flake > FLAKE_EACH; d.flake -= FLAKE_EACH * (.5 + next())) { const [w, kick] = fast(), b = .003 + .007 * next() * next(); this.add(KIND.paint, [b * (1 + next()), .0006, b], this.dye(t, w), t, w, f, f, kick) }
      if (!plastic) for (d.bit += long; d.bit > BIT_EACH; d.bit -= BIT_EACH * (.5 + next())) { const [w, kick] = fast(), b = .006 + .012 * next(); this.add(KIND.metal, [b * (1 + 2 * next()), .0012, b * .6], [.34, .34, .35], t, w, f, f, kick) }
      if (plastic) for (d.shard += long; d.shard > SHARD_EACH; d.shard -= SHARD_EACH * (.5 + next())) this.chip(own, f, fast()[1]);
    });
  }
  /// A piece of plastic from round a tear: triangles of the sheet itself, that are gone from it from then on.
  chip(own, f, kick) {
    const { r, next } = this, seed = own.find(t => this.off[t] === Infinity && this.area[t] < SHARD_MOST); if (seed === undefined) return;
    if (!this.beside) { this.beside = new Map(); r.tris.forEach((i, k) => { let l = this.beside.get(i); if (!l) this.beside.set(i, l = []); l.push(k / 3 | 0) }) }
    const want = SHARD[0] * (SHARD[1] / SHARD[0]) ** next(), all = [seed], in_ = new Set(all); let have = this.area[seed];
    while (have < want) {
      const edge = []; for (const t of all) for (let k = 0; k < 3; k++) { const [i, j] = [r.tris[3 * t + k], r.tris[3 * t + (k + 1) % 3]]; for (const n of this.beside.get(i)) if (!in_.has(n) && r.part[n] === r.part[t] && this.off[n] === Infinity && this.area[n] < SHARD_MOST && [0, 1, 2].some(c => r.tris[3 * n + c] === j)) edge.push(n) }
      if (!edge.length) break; const n = edge[next() * edge.length | 0]; in_.add(n); all.push(n); have += this.area[n];
    }
    // Triangles of the metal can be far larger than what plastic breaks to: those are cut smaller, unevenly, and go as several.
    const small = []; for (const t of all) {
      this.off[t] = r.t[f]; const on = [CORNERS]; let much = [this.area[t]];
      while (on.length) { const c = on.pop(), a = much.pop(); if (a < 5e-4) { small.push([t, c]); continue } const p = c.map(w => this.spot(f, t, w)), s = [0, 1, 2].map(k => dist(p[k], p[(k + 1) % 3])), k = s.indexOf(Math.max(...s)), u = .3 + .4 * next(), m = c[k].map((v, i) => v + (c[(k + 1) % 3][i] - v) * u); on.push([c[k], m, c[(k + 2) % 3]], [m, c[(k + 1) % 3], c[(k + 2) % 3]]); much.push(a * u, a * (1 - u)) }
    }
    const mids = small.map(([t, c]) => mean(c.map(w => this.spot(f, t, w)))), seeds = Array.from({ length: Math.max(1, Math.round(have / 3e-3)) }, () => mids[next() * mids.length | 0]);
    const cells = seeds.map(() => []); mids.forEach((m, i) => { let best = 0; seeds.forEach((s, j) => { if (dist(s, m) < dist(seeds[best], m)) best = j }); cells[best].push(i) });
    for (const cell of cells) { if (!cell.length) continue; const v = [], c = []; for (const i of cell) { const [t, on] = small[i]; for (const w of on) { v.push(...this.spot(f, t, w)); c.push(...this.dye(t, w)) } } this.piece(KIND.plastic, small[cell[0]][0], middle(v), v, c, f, f, kick.map(a => a + .5 * (next() - .5))) }
  }
  /// A piece with a shape: corners `v` in the world in picture `f` round `mid`, their colours `c`.
  piece(kind, t, mid, v, c, born, f, kick) {
    const n = [0, 0, 0], p = Float32Array.from(v, (a, i) => a - mid[i % 3]);
    for (let i = 0; i < p.length; i += 9) { const g = cross([0, 1, 2].map(k => p[i + 3 + k] - p[i + k]), [0, 1, 2].map(k => p[i + 6 + k] - p[i + k])), s = dot(g, n) < 0 ? -1 : 1; g.forEach((a, k) => { n[k] += s * a }) }
    const up = unit(n); let low = 0; for (let i = 0; i < p.length; i += 3) low = Math.max(low, -(p[i] * up[0] + p[i + 1] * up[1] + p[i + 2] * up[2]));
    const shape = { p, c: Float32Array.from(c), up, low, kind }; this.shards.push(shape); this.add(kind, [.03, .002, .03], [1, 1, 1], t, MIDDLE, born, f, kick, { start: mid, shape, spin: 4 + 14 * this.next() });
  }
  /// Dirt that was caked under the car, and drops from it as it is stopped.
  dirt() {
    const { r, next, F } = this;
    this.from.forEach((_, car) => {
      const own = [...this.byPart.values()].filter(p => p.car === car && UNDER.test(p.name)).flatMap(p => p.own); if (!own.length) return;
      const v = Array.from({ length: F }, (_, f) => this.whole(Math.max(1, f), car)), lost = f => Math.hypot(...sub(v[f], v[0])); let most = 0; for (let f = 0; f < F; f++) if (r.t[f] < .25) most = Math.max(most, lost(f));
      for (let n = most < 3 ? 0 : Math.floor(DIRT * most); n > 0; n--) {
        const share = .1 + .8 * next(); let f = 1; while (f < F - 1 && lost(f) < share * most) f++;
        const t = own[next() * own.length | 0], b = .003 + .009 * next() ** 3, d = .6 + .7 * next(), w = this.some(), way = sub(v[Math.max(0, f - 2)], this.speed(f, t, w));
        this.add(KIND.dirt, [b * 1.3, b * .7, b], [.13 * d, .105 * d, .08 * d], t, w, f, f, this.ball().map((a, k) => .5 * a + (k === 1 ? -.3 * next() : (.2 + .6 * next()) * way[k])));
      }
    });
  }
  /// The glass of the lamps: cracked where the lamp is bent, and out of it, the more the more it is crushed.
  lamps(w, cars) {
    const { r, next, F } = this, { h, corners, ids } = w, dv = new DataView(corners.buffer, corners.byteOffset), nets = h.tris + h.whole.length;
    cars.forEach((car, c) => {
      const by = new Map(), hide = new Float64Array(h.clear).fill(Infinity); this.shed[c] = hide;
      for (let k = 0; k < h.clear; k++) {
        const i = 20 * ids[3 * (h.solid + k)], t = dv.getUint16(i, true); if (h.looks[dv.getUint8(i + 19) & 31].name !== 'lamp_lens') continue;
        const on = car + (t < h.tris ? t : t >= nets ? h.hangers[h.nets[t - nets][0]][3] : h.whole[t - h.tris][0] / 3 | 0), key = r.part[on]; let l = by.get(key); if (!l) by.set(key, l = []); l.push([k, on]);
      }
      for (const [part, own] of by) {
        const metal = []; for (let t = car; t < car + h.tris; t++) if (r.part[t] === part) metal.push(t); const bent = f => { const c = this.change(f, metal), top = c.subarray(Math.floor(.85 * c.length)); return c[c.length >> 1] < .003 ? 0 : top.reduce((a, v) => a + v, 0) / top.length }; // its worst part, not its worst corner, and only if it is bent as a whole
        let f = 1; while (f < F && bent(f) < LENS) f++; if (f === F) continue; let most = 0; for (let g = f; g < F && r.t[g] < r.t[f] + .1; g++) most = Math.max(most, bent(g));
        // Cut in as many pieces as there is glass for, each round a place on it.
        const built = own.map(([k]) => [0, 1, 2].map(j => corner(w, dv, ids[3 * (h.solid + k) + j]))), mids = built.map(p => mean(p)), much = built.reduce((a, [p, q, s]) => a + .5 * Math.hypot(...cross(sub(q, p), sub(s, p))), 0) / 2;
        const seeds = Array.from({ length: Math.max(3, Math.round(much / LENS_PIECE)) }, () => mids[next() * mids.length | 0]), cells = seeds.map(() => []), goes = Math.min(1, (most - LENS) / (CRUSHED - LENS));
        mids.forEach((m, i) => { let best = 0; seeds.forEach((s, j) => { if (dist(s, m) < dist(seeds[best], m)) best = j }); cells[best].push(i) });
        for (const cell of cells) {
          if (!cell.length || next() > goes) continue; const wait = .03 * next(); let g = f; while (g < F - 1 && r.t[g] < r.t[f] + wait) g++;
          const v = [], col = []; for (const i of cell) { const [k, on] = own[i], way = this.moved(w, car, on, g); hide[k] = r.t[g]; built[i].forEach((p, j) => { v.push(...way(p)); const o = 20 * ids[3 * (h.solid + k) + j] + 16; col.push(...[0, 1, 2].map(a => dv.getUint8(o + a) / 255)) }) }
          const [, on] = own[cell[0]], mid = middle(v), hard = .5 + .05 * Math.hypot(...sub(this.speed(g, on, MIDDLE), this.whole(1, c))), n = this.normal(g, on), s = Math.sign(dot(n, this.whole(1, c))) || 1;
          this.piece(KIND.lens, on, mid, v, col, g, g, this.ball().map((a, k) => hard * (.8 * a + .3 * s * n[k])));
        }
      }
    });
  }
  /// Where what was fixed to the triangle `t` of the metal goes with it in picture `f`, from where it was built.
  moved(w, car, t, f) {
    const p = [0, 1, 2].map(k => { const i = 3 * w.tris[3 * (t - car) + k]; return [w.points[i], w.points[i + 1], w.points[i + 2]] }), q = [0, 1, 2].map(k => this.spot(f, t, [+(k === 0), +(k === 1), +(k === 2)])), a = frame(p), b = frame(q);
    return x => { const d = sub(x, p[0]), l = a.map(e => dot(d, e)); return q[0].map((v, k) => v + l[0] * b[0][k] + l[1] * b[1][k] + l[2] * b[2][k]) };
  }

  /// Follows every piece from where it left to where it comes to lie. Of each picture it keeps those that still move: which they are,
  /// and of each where it is, how far it has turned and how flat it has come to lie.
  fly() {
    const all = this.made.sort((a, b) => a.born - b.born || a.id - b.id), n = this.count = all.length, { r, F } = this; this.pictures = []; this.rest = new Float32Array(5 * n); this.born = Float64Array.from(all, p => r.t[p.born]);
    this.x = new Float64Array(3 * n); this.v = new Float64Array(3 * n); this.y = new Float64Array(3 * n); const turn = new Float32Array(n), lie = new Float32Array(n), free = new Uint8Array(n), low = r.ground ? FLOOR : -Infinity;
    this.head = new Int32Array(SLOTS); let on = [], first = 0; const hit = this.hit = { s: new Float64Array(n), n: new Float64Array(3 * n), at: new Float64Array(3 * n), v: new Float64Array(3 * n) };
    for (let f = 0; f < F; f++) {
      const dt = f ? r.t[f] - r.t[f - 1] : 0, { x, v, y } = this, move = [];
      for (const i of on) {
        if (!free[i]) continue; const [air] = FALL[all[i].kind], s = Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]), slow = 1 / (1 + dt * G * s / (air * air));
        for (let k = 0; k < 3; k++) { const o = 3 * i + k, u = v[o] * slow - (k === 1 ? G * dt : 0); y[o] = x[o] + .5 * (v[o] + u) * dt; v[o] = u } hit.s[i] = 2; move.push(i);
      }
      if (move.length) this.meet(f, dt, move);
      for (const i of move) {
        const o = 3 * i, [, up, rub] = FALL[all[i].kind]; let met = 0, flat = false;
        // It stays where it met it until the next picture: beyond may be another face.
        if (hit.s[i] < 2) { met = this.bounce(i, hit.n.subarray(o, o + 3), hit.v.subarray(o, o + 3), up, rub); flat = Math.abs(hit.n[o + 1]) > .6; for (let k = 0; k < 3; k++) y[o + k] = hit.at[o + k] }
        if (y[o + 1] < low) { y[o + 1] = low; met = Math.max(met, this.bounce(i, UP, NONE, up, rub)); flat = true }
        if (met || flat) { all[i].spin *= flat ? .35 : .7; if (flat) lie[i] = Math.min(1, lie[i] + Math.max(.25, 1 - met)) } turn[i] += all[i].spin * dt;
        for (let k = 0; k < 3; k++) x[o + k] = y[o + k]; if (y[o + 1] <= low && Math.hypot(v[o], v[o + 1], v[o + 2]) < .03) free[i] = 2;
      }
      while (first < n && all[first].born <= f) on.push(first++);
      for (const i of on) {
        const p = all[i]; if (free[i] || p.f > f && p.f > p.born) { if (!free[i]) x.set(this.spot(f, p.t, p.w), 3 * i); continue }
        x.set(p.start ?? this.spot(f, p.t, p.w), 3 * i); v.set(this.speed(f, p.t, p.w).map((a, k) => a + p.kick[k]), 3 * i); free[i] = 1;
      }
      const at = new Float32Array(5 * on.length); on.forEach((i, j) => { at.set([x[3 * i], x[3 * i + 1], x[3 * i + 2], turn[i], lie[i]], 5 * j) });
      this.pictures.push({ on: Uint32Array.from(on), at }); on = on.filter((i, j) => { if (free[i] !== 2 && f < F - 1) return true; this.rest.set(at.subarray(5 * j, 5 * j + 5), 5 * i); return false });
      if (f) this.frame[f - 1] = undefined;
    }
    this.x = this.v = this.y = this.hit = this.head = null;
  }
  /// Off a face with the normal `n` that goes at `w`: returns how hard it was met (m/s).
  bounce(i, n, w, up, rub) {
    const { v } = this, o = 3 * i; let in_ = 0; for (let k = 0; k < 3; k++) in_ += (v[o + k] - w[k]) * n[k]; if (in_ >= 0) return 0;
    const e = in_ < -.6 ? up : 0; let s = 0; const along = [0, 1, 2].map(k => { const a = v[o + k] - w[k] - in_ * n[k]; s += a * a; return a }); s = Math.sqrt(s) || 1;
    const keep = Math.max(0, 1 - rub * (1 + e) * -in_ / s); for (let k = 0; k < 3; k++) v[o + k] = w[k] + along[k] * keep - e * in_ * n[k]; return -in_;
  }
  /// The first face of the recording that each of `move` goes through on its way from `x` to `y`, both moving.
  meet(f, dt, move) {
    const { r, x, y, head, hit } = this, A = this.places(f - 1), B = this.places(f), T = r.tris, now = r.t[f], lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], next = [], who = [];
    const cell = (a, b, c) => (Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) & SLOTS - 1, at = v => Math.floor(v / CELL); head.fill(-1);
    for (const i of move) {
      const o = 3 * i, a = [], b = []; for (let k = 0; k < 3; k++) { const l = Math.min(x[o + k], y[o + k]) - .003, h = Math.max(x[o + k], y[o + k]) + .003; lo[k] = Math.min(lo[k], l); hi[k] = Math.max(hi[k], h); a[k] = at(l); b[k] = at(h) }
      for (let p = a[0]; p <= b[0]; p++) for (let q = a[1]; q <= b[1]; q++) for (let s = a[2]; s <= b[2]; s++) { const c = cell(p, q, s); who.push(i); next.push(head[c]); head[c] = who.length - 1 }
    }
    for (let t = 0, N = T.length / 3; t < N; t++) {
      if (this.fell[t] && this.when[t] <= now || this.off[t] <= now) continue; const p = 3 * T[3 * t], q = 3 * T[3 * t + 1], s = 3 * T[3 * t + 2]; let out = false; const a = [0, 0, 0], b = [0, 0, 0]; let cells = 1;
      for (let k = 0; k < 3 && !out; k++) { const l = Math.max(lo[k], Math.min(A[p + k], A[q + k], A[s + k], B[p + k], B[q + k], B[s + k])), h = Math.min(hi[k], Math.max(A[p + k], A[q + k], A[s + k], B[p + k], B[q + k], B[s + k])); if (l > h) out = true; a[k] = at(l); b[k] = at(h); cells *= b[k] - a[k] + 1 }
      if (out) continue; let seen = false; if (cells > 2 * move.length) { if (face(A, p, q, s, N0) && face(B, p, q, s, N1)) for (const i of move) this.cross(i, A, B, p, q, s, dt); continue }
      for (let u = a[0]; u <= b[0]; u++) for (let v = a[1]; v <= b[1]; v++) for (let w = a[2]; w <= b[2]; w++) for (let j = head[cell(u, v, w)]; j >= 0; j = next[j]) { if (!seen) { if (!face(A, p, q, s, N0) || !face(B, p, q, s, N1)) { u = v = w = 1e9; break } seen = true } this.cross(who[j], A, B, p, q, s, dt) }
    }
  }
  /// Whether the piece `i` goes through the face `p`, `q`, `s`, whose normals are in N0 and N1.
  cross(i, A, B, p, q, s, dt) {
    const { x, y, hit } = this, o = 3 * i;
    const d0 = (x[o] - A[p]) * N0[0] + (x[o + 1] - A[p + 1]) * N0[1] + (x[o + 2] - A[p + 2]) * N0[2], d1 = (y[o] - B[p]) * N1[0] + (y[o + 1] - B[p + 1]) * N1[1] + (y[o + 2] - B[p + 2]) * N1[2];
    if (d0 * d1 > 0 || d0 === d1) return; const u = d0 / (d0 - d1); if (u >= hit.s[i]) return;
    // Where it is on the face as it goes through.
    for (let k = 0; k < 3; k++) { const a = A[p + k] + (B[p + k] - A[p + k]) * u, b = A[q + k] + (B[q + k] - A[q + k]) * u, c = A[s + k] + (B[s + k] - A[s + k]) * u; E1[k] = b - a; E2[k] = c - a; D[k] = x[o + k] + (y[o + k] - x[o + k]) * u - a }
    const uu = dot(E1, E1), uv = dot(E1, E2), vv = dot(E2, E2), du = dot(D, E1), dv = dot(D, E2), l = uu * vv - uv * uv; if (l <= 0) return; const b = (vv * du - uv * dv) / l, c = (uu * dv - uv * du) / l, a = 1 - b - c; if (a < -.01 || b < -.01 || c < -.01) return;
    const side = d0 > 0 ? 1 : -1; hit.s[i] = u; for (let k = 0; k < 3; k++) { const to = a * B[p + k] + b * B[q + k] + c * B[s + k]; hit.at[o + k] = to + side * .002 * N1[k]; hit.n[o + k] = side * N1[k]; hit.v[o + k] = (to - a * A[p + k] - b * A[q + k] - c * A[s + k]) / dt }
  }

  /// How many pieces there are at the time `T`, the first so many of `made`, and in `to` five numbers of each: where, how far turned, how flat it lies.
  now(T, to = this.to_ ??= new Float32Array(5 * this.count)) {
    const t = this.r.t; let a = 0, b = this.F - 2; while (a < b) { const m = a + b + 1 >> 1; if (t[m] <= T) a = m; else b = m - 1 } const u = Math.min(1, Math.max(0, (T - t[a]) / (t[a + 1] - t[a] || 1)));
    let n = 0; while (n < this.count && this.born[n] <= T) n++; to.set(this.rest.subarray(0, 5 * n)); const p = this.pictures[a], q = this.pictures[a + 1]; let j = 0;
    for (let i = 0; i < p.on.length; i++) { const o = p.on[i]; if (o >= n) break; while (j < q.on.length && q.on[j] < o) j++; const same = q.on[j] === o; for (let k = 0; k < 5; k++) { const c = p.at[5 * i + k], d = same ? q.at[5 * j + k] : this.rest[5 * o + k]; to[5 * o + k] = c + (d - c) * u } }
    // One born with the later of the two pictures is where it is first seen.
    return n;
  }
}

const MIDDLE = [1 / 3, 1 / 3, 1 / 3], UP = [0, 1, 0], NONE = [0, 0, 0], [N0, N1, E1, E2, D] = Array.from({ length: 5 }, () => new Float64Array(3));
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], mul = (a, s) => a.map(v => v * s), dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l) };
const CORNERS = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], middle = v => { const m = [0, 0, 0]; v.forEach((a, i) => { m[i % 3] += 3 * a / v.length }); return m };
const mean = p => [0, 1, 2].map(k => p.reduce((a, v) => a + v[k], 0) / p.length), gap = (x, p, q) => Math.hypot(x[p] - x[q], x[p + 1] - x[q + 1], x[p + 2] - x[q + 2]);
const area = (x, a, b, c) => .5 * Math.hypot(...cross([x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]], [x[c] - x[a], x[c + 1] - x[a + 1], x[c + 2] - x[a + 2]]));
/// Three axes of a triangle: along its first side, across it, out of it.
const frame = ([a, b, c]) => { const u = unit(sub(b, a)), n = unit(cross(u, sub(c, a))); return [u, cross(n, u), n] };
function face(x, p, q, s, to) {
  const a = x[q] - x[p], b = x[q + 1] - x[p + 1], c = x[q + 2] - x[p + 2], d = x[s] - x[p], e = x[s + 1] - x[p + 1], g = x[s + 2] - x[p + 2]; to[0] = b * g - c * e; to[1] = c * d - a * g; to[2] = a * e - b * d;
  const l = Math.sqrt(to[0] * to[0] + to[1] * to[1] + to[2] * to[2]); if (l < 1e-9) return false; to[0] /= l; to[1] /= l; to[2] /= l; return true;
}
/// Where the corner `i` of the drawing was built.
function corner(w, dv, i) { const o = 20 * i, t = 12 * dv.getUint16(o, true), u = dv.getUint16(o + 2, true) / 65535, v = dv.getUint16(o + 4, true) / 65535, b = w.built.v; return [0, 1, 2].map(k => (1 - u - v) * b[t + k] + u * b[t + 4 + k] + v * b[t + 8 + k] + dv.getInt16(o + 6 + 2 * k, true) * w.h.unit) }
/// The colour of the drawing at a place of the metal, from the corner of it closest by. Less than nought (-1 and down) says painted, to be in the car's own paint if it has one.
function tints(r, w, cars) {
  if (!w || !cars.length) return () => [.25, .25, .25]; const { h, corners } = w, dv = new DataView(corners.buffer, corners.byteOffset), by = new Map();
  for (let i = 0, n = corners.length / 20; i < n; i++) { const t = dv.getUint16(20 * i, true); if (t >= h.tris || dv.getUint8(20 * i + 19) >> 5 !== 4) continue; let l = by.get(t); if (!l) by.set(t, l = []); l.push(i) }
  return (t, at) => {
    const car = cars.findLast(c => c <= t), l = by.get(t - car); if (!l) return [.05, .05, .05]; let best = l[0], near = 9;
    for (const i of l) { const u = dv.getUint16(20 * i + 2, true) / 65535 - at[1], v = dv.getUint16(20 * i + 4, true) / 65535 - at[2], d = u * u + v * v + u * v; if (d < near) { near = d; best = i } }
    const look = h.looks[dv.getUint8(20 * best + 19) & 31]; return [0, 1, 2].map(k => { const c = dv.getUint8(20 * best + 16 + k) / 255 * look.color[k]; return look.name === 'paint' ? -1 - c : c });
  };
}
