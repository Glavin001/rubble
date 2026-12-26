// The dice that a shattered window falls to. The solver follows a pane's corner points, each with its share of the glass; the
// drawing fills in the dice between them. While they fly near each other a die is where it was among them, which is also where it
// would fly by itself; later it goes with the corner it was nearest to, and comes down beside it. How the dice spread round the
// points as they fly is the drawing's alone.
const EACH = 1.6e-4, APART = .12; // glass (m²) to a die, and how soon each goes its own way (s)
const SPREAD = .7, WIDE = .22; // how fast they spread (m/s), and how far at most (m)

// The same numbers in every run.
const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 };

export class Glass {
  /// `r`: a recording with its places unpacked in `P`.
  constructor(r) {
    this.r = r; const T = r.tris.length / 3, next = random(7), x = [0, 1, 2].map(() => new Float64Array(3)), all = [];
    // When each triangle broke, and whether it is still there then.
    this.when = new Float64Array(T).fill(Infinity); this.fell = new Uint8Array(T);
    for (const [k, t, fell] of r.broke || []) {
      this.when[k] = t; this.fell[k] = fell; if (!fell) continue;
      const v = [0, 1, 2].map(c => r.tris[3 * k + c]); v.forEach((i, c) => this.at(i, t, x[c]));
      const [a, b, c] = x, e = [0, 1, 2].map(k => b[k] - a[k]), g = [0, 1, 2].map(k => c[k] - a[k]);
      const area = .5 * Math.hypot(e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]);
      for (let n = Math.floor(area / EACH + next()); n > 0; n--) {
        let [p, q] = [next(), next()]; if (p + q > 1) [p, q] = [1 - p, 1 - q];
        const w = [1 - p - q, p, q], k = w.indexOf(Math.max(...w)), off = [0, 1, 2].map(j => w[0] * a[j] + w[1] * b[j] + w[2] * c[j] - x[k][j]);
        // Most go little, some far.
        const [turn, up, far] = [6.283 * next(), 2 * next() - 1, next() * (next() + next())], flat = Math.sqrt(1 - up * up);
        all.push({ v, w, k, off, t, seed: next(), way: [far * flat * Math.cos(turn), .6 * far * up, far * flat * Math.sin(turn)] });
      }
    }
    this.all = all.sort((a, b) => a.t - b.t); this.place = new Float32Array(4 * all.length);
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
      for (let k = 0; k < 3; k++) {
        const among = w[0] * a[k] + w[1] * b[k] + w[2] * c[k], beside = x[d.k][k] + d.off[k] * (k === 1 ? near : 1);
        place[4 * n + k] = near * among + (1 - near) * beside + wide * d.way[k] * (k === 1 ? near : 1);
      }
      place[4 * n + 1] = Math.max(place[4 * n + 1], low); place[4 * n + 3] = d.seed; n++;
    }
    return n;
  }
}
