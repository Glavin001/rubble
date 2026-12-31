// Draws what a crash scatters (debris.js works out where it is): small pieces as one shape drawn many times over, larger ones each
// in a shape of its own. The glass is drawn as solid bits that shine as glass does, since a heap of dice lets little through.
const TURN = `
vec4 about(vec3 a, float t) { return vec4(a * sin(t * .5), cos(t * .5)); }
vec3 spin(vec4 q, vec3 v) { return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
vec3 lot(float n) { return fract(sin(vec3(n * 12.9898 + 1.3, n * 78.233 + 4.1, n * 39.425 + 2.7)) * vec3(43758.5453, 22578.1459, 19642.3490)); }`;
const FEW = `
uniform mat4 m; in vec3 v; in vec3 at; in vec2 turned; in vec3 size; in vec4 tint; flat out vec4 col; flat out float seed; out vec3 w;
void main() {
  float id = float(gl_InstanceID % 8191); vec3 r = lot(id), a = normalize(lot(id + .37) * 2. - 1. + vec3(0., .001, 0.)); int k = gl_VertexID; vec3 p = v;
  // No two alike: each corner is moved some way along.
  vec3 c = lot(id * 1.7 + 3. * step(0., v.x) + 7. * step(0., v.z)); p.xz *= .72 + .5 * c.xy;
  vec4 q = about(a, turned.x + 6.283 * r.x), flat_ = about(vec3(0., 1., 0.), 6.283 * r.y); if (dot(q, flat_) < 0.) flat_ = -flat_;
  w = at + spin(normalize(mix(q, flat_, turned.y)), p * size); col = tint; seed = r.z; gl_Position = m * vec4(w, 1.);
}`;
const LOOK = `
flat in vec4 col; flat in float seed; in vec3 w; out vec4 o;
void main() {
  vec3 n = normalize(cross(dFdx(w), dFdy(w))), v = normalize(eye - w); n *= sign(dot(n, v) + 1e-5); int kind = int(col.a + .5);
  if (kind == 0) {
    vec3 h = normalize(v + sun); float f = .05 + .95 * pow(1. - max(dot(n, v), 0.), 4.), open = mix(.25, 1., lit(shade1, from1, w + vec3(0., .01, 0.), .02, .0012)), bright = lit(shade0, from0, w + vec3(0., .006, 0.), .0016, .0004);
    // Through it: the hall from behind, greened and dimmed; its broken sides scatter some light.
    vec3 through = hall(normalize(-v + .7 * n * (seed - .5) + vec3(0., .25, 0.)), .35) * vec3(.60, .68, .65), c = through * .55 + vec3(.27, .295, .285) * (ambient(n) * open + 1.1 * max(dot(n, sun), 0.) * bright);
    c = c * mix(.5, 1., open) + f * hall(reflect(-v, n), .05) * open + pow(max(dot(n, h), 0.), 160.) * 9. * bright; o = vec4(film(c), 1.); return;
  }
  o = vec4(film(surface(w, n, col.rgb, kind == 2 ? .9 : 0., kind == 3 ? .95 : kind == 1 ? .3 : .45, kind == 1 ? .6 : 0.)), 1.);
}`;
const OWN = `uniform mat4 m; in vec3 p; in vec4 tint; out vec3 w, col; flat out float kind; void main() { w = p; col = tint.rgb; kind = tint.a; gl_Position = m * vec4(p, 1.); }`;
const OWN_LOOK = `
in vec3 w, col; flat in float kind; out vec4 o;
void main() {
  vec3 n = normalize(cross(dFdx(w), dFdy(w))), v = normalize(eye - w); n *= sign(dot(n, v) + 1e-5);
  if (kind > 4.5) { float f = .05 + .95 * pow(1. - max(dot(n, v), 0.), 4.); o = vec4(film(col * (.22 * ambient(n) + .4 * hall(-v, .3)) + f * hall(reflect(-v, n), .04)), 1.); return; }
  // Its back is the bare plastic.
  o = vec4(film(surface(w, n, gl_FrontFacing ? col : vec3(.035), 0., gl_FrontFacing && dot(col, vec3(1.)) > .3 ? .35 : .75, gl_FrontFacing && dot(col, vec3(1.)) > .3 ? .6 : 0.)), 1.);
}`;
const BOX = (() => { const v = [], q = (a, b, c, d) => v.push(...a, ...b, ...c, ...a, ...c, ...d), s = [-.5, .5]; for (let k = 0; k < 3; k++) for (const e of s) { const at = (i, j) => { const p = [0, 0, 0]; p[k] = e; p[(k + 1) % 3] = i; p[(k + 2) % 3] = j; return p }; q(at(-.5, -.5), at(.5, -.5), at(.5, .5), at(-.5, .5)) } return new Float32Array(v) })();

export class Litter {
  constructor(scene, light) {
    const gl = this.gl = scene.gl; this.scene = scene; this.few = scene.program(TURN + FEW, light + LOOK); this.own = scene.program(OWN, light + OWN_LOOK);
    this.fewDim = scene.program(TURN + FEW, 'void main(){}'); this.ownDim = scene.program(OWN, 'void main(){}'); this.buf = Object.fromEntries(['box', 'at', 'size', 'tint', 'p', 'col'].map(k => [k, gl.createBuffer()]));
    this.fill('box', BOX, gl.STATIC_DRAW);
    const vao = (p, list) => { const a = gl.createVertexArray(); gl.bindVertexArray(a); for (const [name, b, n, wide, from, each] of list) { const l = gl.getAttribLocation(p.p, name); if (l < 0) continue; gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[b]); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, gl.FLOAT, false, wide, from); gl.vertexAttribDivisor(l, each) } gl.bindVertexArray(null); return a };
    const few = [['v', 'box', 3, 0, 0, 0], ['at', 'at', 3, 20, 0, 1], ['turned', 'at', 2, 20, 12, 1], ['size', 'size', 3, 0, 0, 1], ['tint', 'tint', 4, 0, 0, 1]], own = [['p', 'p', 3, 0, 0, 0], ['tint', 'col', 4, 0, 0, 0]];
    this.vao = [vao(this.few, few), vao(this.fewDim, few), vao(this.own, own), vao(this.ownDim, own)];
  }
  fill(b, d, how) { const gl = this.gl; gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[b]); gl.bufferData(gl.ARRAY_BUFFER, d, how) }
  /// `debris`: what a recording scatters, or none.
  use(debris) {
    if (this.d === debris) return; this.d = debris; this.n = this.corners = 0; this.dyed = ''; if (!debris) return; const { made } = debris, gl = this.gl;
    this.at = new Float32Array(5 * made.length); this.size = Float32Array.from(made.flatMap(p => p.shape ? [0, 0, 0] : p.size)); this.fill('size', this.size, gl.STATIC_DRAW); this.fill('at', this.at, gl.DYNAMIC_DRAW);
    this.shaped = made.map((p, i) => [i, p]).filter(([, p]) => p.shape); this.p = new Float32Array(this.shaped.reduce((n, [, p]) => n + p.shape.p.length, 0)); this.fill('p', this.p, gl.DYNAMIC_DRAW);
  }
  /// In the paint of each car, where a piece had its paint.
  dye(body) {
    const key = JSON.stringify(body); if (this.dyed === key) return; this.dyed = key; const { made, from } = this.d, gl = this.gl;
    const of = (c, t) => { if (c[0] >= 0) return [...c]; const b = body[Math.max(0, from.findLastIndex(f => f <= t)) % body.length]; return b[0] < 0 ? c.map(v => -1 - v) : [...b] };
    this.fill('tint', Float32Array.from(made.flatMap(p => [...of(p.color, p.t), p.kind])), gl.STATIC_DRAW);
    const col = []; for (const [, p] of this.shaped) for (let i = 0; i < p.shape.c.length; i += 3) col.push(...of(Array.from(p.shape.c.subarray(i, i + 3)), p.t), p.kind); this.fill('col', new Float32Array(col), gl.STATIC_DRAW);
  }
  pose(T) {
    this.n = this.corners = 0; if (!this.d) return; const gl = this.gl, n = this.n = this.d.now(T, this.at); if (!n) return;
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.at); gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.at, 0, 5 * n);
    let o = 0; for (const [i, { shape: s, id }] of this.shaped) {
      if (i >= n) break; const [x, y, z, turn, lie] = this.at.subarray(5 * i, 5 * i + 5), a = [Math.sin(id * 12.9), Math.sin(id * 78.2 + 1), Math.sin(id * 37.7 + 2)], l = Math.hypot(...a) || 1, h = Math.sin(turn / 2) / l; let q = [a[0] * h, a[1] * h, a[2] * h, Math.cos(turn / 2)];
      // Flat: with its own upper side up, or down, whichever is closer.
      if (lie > 0) { const u = spin(q, s.up), e = u[1] < 0 ? -1 : 1, k = [-e * u[2], 0, e * u[0], 1 + e * u[1]], m = Math.hypot(...k), to = times(k.map(v => v / m), q), g = q[0] * to[0] + q[1] * to[1] + q[2] * to[2] + q[3] * to[3] < 0 ? -1 : 1; q = q.map((v, j) => v + (g * to[j] - v) * lie); const r = Math.hypot(...q); q = q.map(v => v / r) }
      let low = 0; const from = o; for (let c = 0; c < s.p.length; c += 3) { const p = spin(q, s.p.subarray(c, c + 3)); this.p[o++] = x + p[0]; this.p[o++] = y + p[1]; this.p[o++] = z + p[2]; low = Math.min(low, y + p[1]) }
      // None of it is under the floor.
      if (low < .001 && this.d.r.ground) for (let c = from + 1; c < o; c += 3) this.p[c] += .001 - low;
    }
    this.corners = o / 3; if (o) { gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.p); gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.p, 0, o) }
  }
  shadow(m) { this.all(1, { m }) }
  draw(all, body) { if (!this.d) return; this.dye(body); this.all(0, all) }
  all(k, list) {
    const gl = this.gl; if (!this.n) return; gl.bindVertexArray(this.vao[k]); this.scene.set(k ? this.fewDim : this.few, list); gl.drawArraysInstanced(gl.TRIANGLES, 0, BOX.length / 3, this.n);
    if (this.corners) { gl.bindVertexArray(this.vao[2 + k]); this.scene.set(k ? this.ownDim : this.own, list); gl.drawArrays(gl.TRIANGLES, 0, this.corners) }
  }
  /// The clear part of the car `c`, whose triangles `ids` starts with `solid` others, without the lamp glass that has come off by the time `T`. False if all of it is there.
  clear(c, ids, solid, T, buffer) {
    const off = this.d?.shed[c]; if (!off) return false; const gl = this.gl, l = (this.d.bared ??= [])[c] ??= { b: gl.createBuffer(), done: -1, n: 0 }; let done = 0; for (const t of off) if (t <= T) done++; if (!done) return false;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, l.b);
    if (l.done !== done) { const left = new Uint32Array(3 * (off.length - done)); let n = 0; off.forEach((t, k) => { if (t > T) for (let i = 0; i < 3; i++) left[n++] = ids[3 * (solid + k) + i] }); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, left, gl.DYNAMIC_DRAW); l.done = done; l.n = n }
    gl.drawElements(gl.TRIANGLES, l.n, gl.UNSIGNED_INT, 0); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer); return true;
  }
}
const spin = (q, v) => { const [x, y, z, w] = q, a = 2 * (y * v[2] - z * v[1]), b = 2 * (z * v[0] - x * v[2]), c = 2 * (x * v[1] - y * v[0]); return [v[0] + w * a + y * c - z * b, v[1] + w * b + z * a - x * c, v[2] + w * c + x * b - y * a] };
const times = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
