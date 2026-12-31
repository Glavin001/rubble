// node --test engine/tools/crash-replay/debris.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { Debris, KIND } from './debris.js';

// A recording: a pane of 0.7 x 0.5 m standing 1 m up in a car that goes along z at 10 m/s towards a wall at z = 1.2, and is squeezed by `squeeze` from 50 ms on.
function recording(name, squeeze) {
  const S = 6, points = [], tris = [], part = [], parts = [name, 'floor', 'wall_block'], quad = (a, b, c, d, p) => { tris.push(a, b, c, a, c, d); part.push(p, p) };
  for (let i = 0; i <= S; i++) for (let j = 0; j <= S; j++) points.push([.8, 1 + .5 * j / S, -.7 * i / S]);
  for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) quad(i * (S + 1) + j, (i + 1) * (S + 1) + j, (i + 1) * (S + 1) + j + 1, i * (S + 1) + j + 1, 0);
  const pane = points.length; points.push([-1, .3, .2], [-1, .3, -1.5], [1, .3, -1.5], [1, .3, .2]); quad(pane, pane + 1, pane + 2, pane + 3, 1);
  const wall = points.length; points.push([-4, 0, 1.2], [4, 0, 1.2], [4, 3, 1.2], [-4, 3, 1.2]); quad(wall, wall + 1, wall + 2, wall + 3, 2);
  const t = Array.from({ length: 90 }, (_, f) => f / 60), unit = 2e-4, origin = [-6, -1, -4], P = new Uint16Array(t.length * points.length * 3);
  t.forEach((T, f) => points.forEach((p, i) => { const far = i < wall ? Math.min(10 * T, .9) : 0, s = i < pane && T >= .05 ? 1 - squeeze : 1; [p[0], p[1], p[2] * s + far].forEach((v, k) => { P[(f * points.length + i) * 3 + k] = Math.round((v - origin[k]) / unit) }) }));
  return { t, P, tris, part, parts, points: points.length, origin, unit, cars: [0], still: [2], ground: true, torn: [], tore: [] };
}
const glass = d => d.made.filter(p => p.kind === KIND.glass);

test('a pane that breaks goes as dice, as much glass as there was', () => {
  const d = new Debris(recording('glass_door_front_l', .08)), dice = glass(d);
  assert.ok(dice.length > 2500 && dice.length < 4500, `${dice.length}`); assert.ok(Math.abs(dice.reduce((a, p) => a + p.size[0] * p.size[2], 0) - .35) < .002);
  for (let t = 0; t < 72; t++) assert.ok(d.fell[t] === 1 && Math.abs(d.when[t] - .05) < 1e-6);
  assert.equal(d.now(.04), d.made.filter(p => p.born < 3).length);
});
test('a pane that holds stays whole', () => { const d = new Debris(recording('glass_door_front_l', .01)); assert.equal(glass(d).length, 0); assert.ok(d.fell.every(v => !v)) });
test('a windscreen cracks and hangs together, however hard it is hit', () => {
  const d = new Debris(recording('glass_windshield_c', .2)); assert.ok(d.when[0] < .06); assert.ok(d.fell.every(v => !v)); assert.ok(glass(d).reduce((a, p) => a + p.size[0] * p.size[2], 0) < .02 * .35);
});
test('dice keep the speed of the car, fall, and go through neither floor nor wall', () => {
  const d = new Debris(recording('glass_door_front_l', .08)), at = d.now(.12) && d.to_.slice(), early = glass(d).length;
  let ahead = 0; for (let i = 0; i < d.count; i++) ahead += at[5 * i + 2] / d.count; assert.ok(ahead > .2, `${ahead}`);
  for (const T of [.2, .4, .8, 1.4]) { const n = d.now(T); assert.ok(n >= early); for (let i = 0; i < n; i++) { const [x, y, z] = d.to_.subarray(5 * i, 5 * i + 3); assert.ok(y > 0 && x === x, `${T} ${i} ${y}`); if (Math.abs(x) < 3.9 && y < 2.9) assert.ok(z < 1.2005, `${T} ${i} ${z}`) } }
  let low = 0, on = 0; for (let i = 0; i < d.count; i++) { if (d.to_[5 * i + 1] < .02) low++; if (Math.abs(d.to_[5 * i + 1] - .3) < .02) on++ } assert.ok(low + on > .95 * d.count, `${low} on the ground and ${on} on the car's floor of ${d.count}`); assert.ok(on > .2 * d.count);
});
test('a moment is the same however it was come to, and the recording is left as it was', () => {
  const r = recording('glass_door_front_l', .08), was = r.P.slice(), a = new Debris(r), b = new Debris(recording('glass_door_front_l', .08)); for (let T = 0; T < .7; T += .013) a.now(T);
  const n = a.now(.7); assert.equal(b.now(.7), n); assert.deepEqual(a.to_.subarray(0, 5 * n), b.to_.subarray(0, 5 * n)); assert.deepEqual(r.P, was);
});
