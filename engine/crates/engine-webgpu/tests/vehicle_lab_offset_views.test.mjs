import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { cameras, poseHash } from '../vehicle-lab-offset-views.mjs';

test('the fixed overhead cameras look down with travel to the right, side sees travel to the left', () => {
  const page = readFileSync(new URL('../vehicle-lab.html', import.meta.url), 'utf8');
  const math = page.match(/const sub3 = [\s\S]*?function invert\(a\) [\s\S]*?\n    }/)[0];
  const project = runInNewContext(math + '\nviewProj');
  const matrices = {};
  for (const [id, { eye, at, up, fov }] of Object.entries(cameras)) {
    const vp = project(eye, at, 1.5, .1, 2500, up, fov);
    assert.ok(vp.every(Number.isFinite));
    assert.equal(Math.sign(vp[8]), id === '004' ? -1 : 1);
    assert.ok(vp[id === '004' ? 5 : 1] > 0);
    matrices[id] = vp;
  }
  assert.ok(matrices['010'][8] > matrices['009'][8]);
});

test('either car moving or losing a face invalidates a camera replay', () => {
  const sample = { t: .5, cars: [0, 1].map(i => ({ n: [i, 1, 2], collisionFaces: [3] })) };
  const saved = poseHash(sample);
  for (const i of [0, 1]) for (const field of ['n', 'collisionFaces']) {
    const changed = structuredClone(sample);
    changed.cars[i][field][0]++;
    assert.notEqual(poseHash(changed), saved);
  }
  assert.throws(() => poseHash({ t: .5, cars: [sample.cars[0]] }));
});
