// node --test engine/tools/crash-replay/wheels.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { inside, sum } from './wheels.mjs';

// A wheel of 0.3 m by 0.2 m on an axle along x, and a sheet of 1 by 1 m that stands off its middle by `off` along the axle, or, if `flat`,
// lies `off` above the middle. All of it goes away and turns.
function recording(off, flat) {
  const N = 48, points = [], tris = [], part = [];
  for (let k = 0; k < N; k++) for (const x of [-.1, .1]) points.push([x, .3 * Math.sin(2 * Math.PI * k / N), .3 * Math.cos(2 * Math.PI * k / N)]);
  for (let k = 0; k < N; k++) { const [a, b] = [2 * k, 2 * ((k + 1) % N)]; tris.push(a, a + 1, b, b, a + 1, b + 1); part.push(0, 0) }
  const s = points.length, at = flat ? (a, b) => [a, off, b] : (a, b) => [off, a, b]; points.push(at(-.5, -.5), at(.5, -.5), at(.5, .5), at(-.5, .5)); tris.push(s, s + 1, s + 2, s, s + 2, s + 3); part.push(1, 1);
  // As built the sheet is out of the way.
  const t = [0, .1, .2], unit = 1e-4, origin = [-3, -3, -3], P = new Uint16Array(3 * t.length * points.length);
  t.forEach((_, f) => { const [c, w] = [Math.cos(.7 * f), Math.sin(.7 * f)]; points.forEach((p, i) => { const [x, y, z] = i >= s && !f ? [p[0] + 1, p[1], p[2]] : p, q = [c * x - w * y + .3 * f, w * x + c * y, z + .4 * f]; q.forEach((v, k) => { P[3 * (f * points.length + i) + k] = Math.round((v - origin[k]) / unit) }) }) });
  return { t, P, unit, origin, points: points.length, tris, part, parts: ['wheel_fl', 'fender_l'], cars: [0], still: [] };
}
const close = (a, b, by) => assert.ok(Math.abs(a - b) < by, `${a} is not ${b}`);

test('a sheet right across a wheel has a disc in it', () => {
  const { moments, wheels } = inside(recording(.02)); close(wheels[0].radius, .3, 1e-3); close(wheels[0].half, .1, 1e-3); assert.equal(moments[0].hit.size, 0);
  for (const m of moments.slice(1)) { const { area, deep } = sum(m.hit); close(area, 1e4 * Math.PI * .295 ** 2, 15); close(deep, 80, 1) }
});
test('one along its axle has a rectangle in it', () => { const { area, deep } = sum(inside(recording(.18, true)).moments[2].hit); close(area, 1e4 * .19 * 2 * Math.sqrt(.295 ** 2 - .18 ** 2), 12); close(deep, 100, 6) });
test('one that lies against it has nothing in it', () => { for (const r of [recording(.101), recording(.302, true)]) assert.equal(inside(r).moments[2].hit.size, 0) });
