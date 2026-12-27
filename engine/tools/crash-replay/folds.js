// The folds that the metal of a recording is too coarse to show (`fold` example of engine-crash-lab): a
// finer sheet over some of its triangles, row by row from each one's first corner. The paint on such a
// triangle goes with the sheet and shines as it does. A recording without any is drawn as it always was.

// How much shorter some way a triangle of metal has to be to show its folds: none of them up to the first, all from the second. Where it
// only bent, the drawing is as smooth as it is without them.
const SHORT = [.005, .015];

export class Folds {
  /// `ids`, `shift` and `worn`: unpacked bytes of the recording's `folds`; the last is how much paint has come off, if it tells.
  constructor(f, ids, shift, moments, worn) {
    this.fine = f.fine; this.each = (f.fine + 1) * (f.fine + 2) / 2; this.cells = Uint32Array.from(f.cells); this.points = f.points; this.unit = f.unit;
    this.ids = new Uint32Array(ids.buffer.slice(ids.byteOffset, ids.byteOffset + ids.byteLength));
    const n = 3 * f.points, S = this.S = new Int16Array(n * moments);
    for (let m = 0; m < moments; m++) for (let i = 0; i < n; i++) S[m * n + i] = (m ? S[(m - 1) * n + i] : 0) + shift[2 * m * n + i] + 256 * shift[2 * m * n + n + i];
    const W = this.W = worn; if (W) for (let i = f.points; i < W.length; i++) W[i] += W[i - f.points];
    // The small triangles of a cell, and where on it each of its points is.
    const N = f.fine, at = (i, j) => i * (2 * N + 3 - i) / 2 + j, small = []; this.on = new Float32Array(2 * this.each);
    for (let i = 0; i <= N; i++) for (let j = 0; j <= N - i; j++) {
      this.on.set([i / N, j / N], 2 * at(i, j));
      if (i + j < N) small.push(at(i, j), at(i + 1, j), at(i, j + 1)); if (i + j + 2 <= N) small.push(at(i + 1, j + 1), at(i, j + 1), at(i + 1, j));
    }
    this.small = Uint16Array.from(small); this.now = new Float32Array(n); this.x = new Float32Array(n); this.way = new Float32Array(n); this.was = null; this.worn = new Float32Array(f.points);
  }
  /// How far from flat it is a share `u` of the way from the moment `f` to the next.
  at(f, u) { const n = 3 * this.points, { S, now, unit } = this, a = f * n, b = a + n; for (let i = 0; i < n; i++) now[i] = (S[a + i] + (S[b + i] - S[a + i]) * u) * unit;
    const { W, points, worn } = this; if (W) for (let i = 0, a = f * points; i < points; i++) worn[i] = W[a + i] + (W[a + points + i] - W[a + i]) * u }
  /// Which way each point of it looks, evened out over the small triangles there, the corners of the metal's triangles being `v`; `flat` without its folds.
  ways(v, flat, out) {
    const { cells, ids, each, on, small, now, x } = this; out.fill(0);
    for (let c = 0; c < cells.length; c++) {
      const o = 9 * cells[c], e = c * each;
      for (let p = 0; p < each; p++) { const i = 3 * ids[e + p], b = on[2 * p], d = on[2 * p + 1], a = 1 - b - d; for (let k = 0; k < 3; k++) x[i + k] = a * v[o + k] + b * v[o + 3 + k] + d * v[o + 6 + k] + (flat ? 0 : now[i + k]) }
    }
    for (let c = 0; c < cells.length; c++) for (let s = 0, e = c * each; s < small.length; s += 3) {
      const i = 3 * ids[e + small[s]], j = 3 * ids[e + small[s + 1]], k = 3 * ids[e + small[s + 2]];
      const a = x[j] - x[i], b = x[j + 1] - x[i + 1], d = x[j + 2] - x[i + 2], p = x[k] - x[i], q = x[k + 1] - x[i + 1], r = x[k + 2] - x[i + 2], X = b * r - d * q, Y = d * p - a * r, Z = a * q - b * p;
      out[i] += X; out[i + 1] += Y; out[i + 2] += Z; out[j] += X; out[j + 1] += Y; out[j + 2] += Z; out[k] += X; out[k + 1] += Y; out[k + 2] += Z;
    }
    for (let i = 0; i < out.length; i += 3) { const l = 1 / (Math.hypot(out[i], out[i + 1], out[i + 2]) || 1); out[i] *= l; out[i + 1] *= l; out[i + 2] *= l }
    return out;
  }
  /// How much of its folds each point shows, by how much shorter the triangles there are, the most of any side.
  shown(v, built) {
    const { cells, ids, each } = this, sum = this.sum ??= new Float32Array(this.points), n = this.many ??= new Uint8Array(this.points); sum.fill(0); n.fill(0);
    const long = (x, a, b) => Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]);
    for (let c = 0; c < cells.length; c++) {
      const o = 9 * cells[c]; let least = 1; for (let k = 0; k < 3; k++) { const a = o + 3 * k, b = o + 3 * ((k + 1) % 3); least = Math.min(least, long(v, a, b) / long(built, a, b)) }
      const share = Math.min(1, Math.max(0, (1 - least - SHORT[0]) / (SHORT[1] - SHORT[0]))); for (let p = c * each; p < (c + 1) * each; p++) { sum[ids[p]] += share; n[ids[p]]++ }
    }
    for (let i = 0; i < sum.length; i++) sum[i] /= n[i]; return sum;
  }
  /// For the graphics card, from `at` in `to`, for each point of each cell: how far it is from flat, and how much of that shows with twice how much paint has come off, of 127; how it has turned since it was built, its cell
  /// having turned by the quaternion at four times its number in `q`; and how it is turned from the metal evened out, whose three turns
  /// for that cell begin at `even(cell, k)` of `evened`.
  tell(v, built, q, evened, even, to, at) {
    this.was ??= this.ways(built, true, new Float32Array(3 * this.points)); this.ways(v, false, this.way);
    const { cells, ids, each, on, way, was, now } = this, much = this.shown(v, built), own = [0, 0, 0, 0];
    for (let c = 0; c < cells.length; c++) {
      const g = 4 * cells[c], s = even(cells[c], c), [a, b, d, w] = [q[g], q[g + 1], q[g + 2], q[g + 3]];
      for (let p = 0; p < each; p++, at += 12) {
        const i = 3 * ids[c * each + p]; to[at] = now[i]; to[at + 1] = now[i + 1]; to[at + 2] = now[i + 2]; to[at + 3] = much[i / 3] + 2 * Math.round(this.worn[i / 3] / 255 * 127);
        turn(a, b, d, w, was, way, i, own); const [e, f, h, r] = own;
        to[at + 4] = r * a + e * w + f * d - h * b; to[at + 5] = r * b - e * d + f * w + h * a; to[at + 6] = r * d + e * b - f * a + h * w; to[at + 7] = r * w - e * a - f * b - h * d;
        let x = 0, y = 0, z = 0, u = 0;
        for (let k = 0; k < 3; k++) {
          const j = s + 4 * k, m = (k ? on[2 * p + k - 1] : 1 - on[2 * p] - on[2 * p + 1]) * (x * evened[j] + y * evened[j + 1] + z * evened[j + 2] + u * evened[j + 3] < 0 ? -1 : 1);
          x += m * evened[j]; y += m * evened[j + 1]; z += m * evened[j + 2]; u += m * evened[j + 3];
        }
        const l = 1 / (Math.hypot(x, y, z, u) || 1); turn(x * l, y * l, z * l, u * l, was, way, i, own); to.set(own, at + 8);
      }
    }
  }
}

/// The shortest turn from where the way at `i` of `was` looks, turned by a quaternion, to that of `way`.
function turn(a, b, d, w, was, way, i, out) {
  const x = was[i], y = was[i + 1], z = was[i + 2], l = b * z - d * y + w * x, m = d * x - a * z + w * y, n = a * y - b * x + w * z;
  const X = x + 2 * (b * n - d * m), Y = y + 2 * (d * l - a * n), Z = z + 2 * (a * m - b * l), U = way[i], V = way[i + 1], W = way[i + 2];
  const e = Y * W - Z * V, f = Z * U - X * W, h = X * V - Y * U, r = 1 + X * U + Y * V + Z * W, s = 1 / (Math.hypot(e, f, h, r) || 1);
  out[0] = e * s; out[1] = f * s; out[2] = h * s; out[3] = r * s;
}
