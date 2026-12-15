// Exercise the page's own 55° projection, including the exact camera inverse
// used for sky rays and picking. No browser, vehicle asset or GPU is needed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { mat4Mul } from '../view-math.mjs';

const page = readFileSync(new URL('../vehicle-lab.html', import.meta.url), 'utf8');
const source = page.match(/const sub3 = [\s\S]*?function invert\(a\) [\s\S]*?\n    }/)[0];
const { invert, viewProj } = runInNewContext(source + '\n({invert, viewProj})');

for (const [label, eye, target] of [
  ['front', [0, 1.1, 3.3], [0, 0.75, 1.15]],
  ['corner', [-2.2, 1.48, 3.3], [0, 0.76, 1.1]],
  ['side', [10, 1.15, 1.95], [0, 0.84, 1.95]],
]) {
  test('Vehicle Lab unprojects the ' + label + ' camera', () => {
    const vp = viewProj(eye, target, 1.5, 0.1, 2500);
    const inv = invert(vp);
    for (const m of [mat4Mul(inv, vp), mat4Mul(vp, inv)]) {
      m.forEach((x, i) => assert.ok(Math.abs(x - Number(i % 5 === 0)) < 1e-4, 'entry ' + i + ' = ' + x));
    }
    // Top centre of the far plane must point above the horizon.
    const world = [0, 1, 2, 3].map(i => inv[i + 4] + inv[i + 8] + inv[i + 12]);
    assert.ok(world[1] / world[3] > eye[1]);
  });
}
