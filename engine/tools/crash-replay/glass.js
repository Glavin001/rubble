// The dice that a shattered window falls to. The solver follows a pane's corner points, each with its share of the glass; the
// drawing fills in the dice between them. While they fly near each other a die is where it was among them, which is also where it
// would fly by itself; later it goes with the corner it was nearest to, and comes down beside it. How the dice spread round the
// points as they fly is the drawing's alone. So is what becomes of them where a point comes down on a ledge: those that would lie
// beside it fall on.
const EACH = .9e-4, APART = .12; // glass (m²) to a die, and how soon each goes its own way (s)
const SPREAD = 1.1, WIDE = .3; // how fast they spread (m/s), and how far at most (m)
const HEAP = .07, HIT = .04; // how much of a heap a ledge holds (m), and how far off its free flight a point has met something (m)

// The same numbers in every run.
const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 };

export class Glass {
  /// `r`: a recording with its places unpacked in `P`.
  constructor(r) {
    this.r = r; const T = r.tris.length / 3, next = random(7), x = [0, 1, 2].map(() => new Float64Array(3)), all = [];
    // When each triangle broke, and whether it is still there then.
    this.when = new Float64Array(T).fill(Infinity); this.fell = new Uint8Array(T);
    for (const [k, t, fell] of r.broke || []) {
      this.when[k] = t; this.fell[k] = fell; if (fell !== 1) continue; // a shred of metal (2) goes without dice
      const v = [0, 1, 2].map(c => r.tris[3 * k + c]); v.forEach((i, c) => this.at(i, t, x[c]));
      const [a, b, c] = x, e = [0, 1, 2].map(k => b[k] - a[k]), g = [0, 1, 2].map(k => c[k] - a[k]);
      const area = .5 * Math.hypot(e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]);
      for (let n = Math.floor(area / EACH + next()); n > 0; n--) {
        let [p, q] = [next(), next()]; if (p + q > 1) [p, q] = [1 - p, 1 - q];
        const w = [1 - p - q, p, q], k = w.indexOf(Math.max(...w)), off = [0, 1, 2].map(j => w[0] * a[j] + w[1] * b[j] + w[2] * c[j] - x[k][j]);
        // Most go little, some far.
        const [turn, up, far] = [6.283 * next(), 2 * next() - 1, .5 * next() * (next() + next()) + .5 * next()], flat = Math.sqrt(1 - up * up);
        all.push({ v, land: this.land(v[k], t), w, k, off, t, seed: next(), way: [far * flat * Math.cos(turn), .6 * far * up, far * flat * Math.sin(turn)] });
      }
    }
    this.all = all.sort((a, b) => a.t - b.t); this.place = new Float32Array(4 * all.length);
  }
  /// When and where a point that has flown freely since `t` first meets something, and how fast it goes just before.
  land(i, t) {
    const known = this.known ??= new Map(), key = i + ':' + t; let l = known.get(key); if (l) return l;
    const x = new Float64Array(3), y = new Float64Array(3), times = this.r.t; this.at(i, t, x); this.at(i, t + .004, y);
    const v = [0, 1, 2].map(k => (y[k] - x[k]) / .004), s = x.slice(); l = { t: Infinity, x: [...s], v: [0, 0, 0] };
    for (const T of times) {
      if (T <= t + .004) continue; const u = T - t; this.at(i, T, y);
      if (Math.hypot(y[0] - s[0] - v[0] * u, y[1] - s[1] - v[1] * u + 4.905 * u * u, y[2] - s[2] - v[2] * u) > HIT * (1 + 5 * u)) { l = { t: T, x: [...y], v: [v[0], v[1] - 9.81 * u, v[2]] }; break }
    }
    known.set(key, l); return l;
  }
  /// Where a point is at the time `T`.
  at(i, T, to) {
    const { t, P, points, origin, unit } = this.r; let a = 0, b = t.length - 2; while (a < b) { const m = a + b + 1 >> 1; if (t[m] <= T) a = m; else b = m - 1 }
    const u = Math.min(1, Math.max(0, (T - t[a]) / (t[a + 1] - t[a] || 1)));
    for (let k = 0; k < 3; k++) { const f = P[(a * points + i) * 3 + k], g = P[((a + 1) * points + i) * 3 + k]; to[k] = origin[k] + (f + (g - f) * u) * unit }
  }
  /// The dice there are at the time `T`: `place` holds that many, each with a number of its own.
  now(T) {
    const { place, all } = this, low = this.r.ground ? .004 : -Infinity, x = [0, 1, 2].map(() => new Float64Array(3)); let n = 0, last = null;
    for (const d of all) {
      if (d.t > T) break;
      if (d.v !== last) { last = d.v; d.v.forEach((i, c) => this.at(i, T, x[c])) }
      const since = T - d.t, near = Math.exp(-since / APART), wide = WIDE * (1 - Math.exp(-since * SPREAD / WIDE)), [a, b, c] = x, w = d.w;
      // On the floor, or on a ledge if near enough, it lies flat; else it goes on down.
      const { t, x: hit, v } = d.land, down = Math.max(0, T - t), lies = down > 0 && (hit[1] < low + .15 || WIDE * Math.hypot(d.way[0], d.way[2]) < HEAP), falls = down > 0 && !lies, flat = lies ? Math.exp(-down / .05) : 1;
      for (let k = 0; k < 3; k++) {
        const among = w[0] * a[k] + w[1] * b[k] + w[2] * c[k], own = falls ? hit[k] + (k === 1 ? v[1] * down - 4.905 * down * down : .4 * v[k] * Math.min(down, .5)) : x[d.k][k];
        place[4 * n + k] = near * (falls ? own : among) + (1 - near) * (own + d.off[k] * (k === 1 ? near : 1)) + wide * d.way[k] * (k === 1 ? flat : 1);
      }
      place[4 * n + 1] = Math.max(place[4 * n + 1], low); place[4 * n + 3] = d.seed; n++;
    }
    return n;
  }
}
