import test from 'node:test';
import assert from 'node:assert/strict';
import { pairStart, pairDrive, PAIR_END, pairSample } from '../vehicle-lab-pair.mjs';

test('head speed is per vehicle, the other targets start stationary', () => {
  const { first, second } = pairStart('head', 25);
  assert.equal(second.angle, 180);
  assert.equal(first.kmh + second.kmh, 50);
  assert.equal(first.z, -second.z);
  for (const [kind, angle] of [['side', 90], ['oblique', 63], ['offset', 165]]) {
    const { first, second } = pairStart(kind, 50);
    assert.ok(first.z < 0);
    assert.equal(second.kmh, 0);
    assert.equal(second.angle, angle);
  }
  assert.throws(() => pairStart('wall', 50));
  assert.throws(() => pairStart('head', 0));
});

test('both drivers brake first and withdraw using throttle in their own frame', () => {
  for (const kind of ['side', 'oblique', 'offset', 'head']) {
    assert.equal(pairDrive(kind, .54).phase, 'approach');
    for (const t of [.55, 2.19, 4.1, PAIR_END]) {
      assert.ok(pairDrive(kind, t).cars.every(x => x.forward === 0 && x.brake === 1));
    }
    assert.deepEqual(pairDrive(kind, 2.2).cars, [
      { forward: -1, brake: 0 },
      { forward: ['side', 'oblique'].includes(kind) ? 1 : -1, brake: 0 },
    ]);
  }
});

test('car two gets its own origin and span beyond both beam monitors', () => {
  const plan = { nSize: 144, oSize: 32, cSize: 16, bSize: 32, fSize: 144 };
  const data = Float32Array.from({ length: 92 }, (_, i) => i);
  const first = { t: 2.3, n: [], collisionFaces: [0, 1, 2] };
  const second = { retention: {}, collisionFaces: [2, 0, 1] };
  const sample = () => pairSample(data.buffer, plan, first, {}, second, pairDrive('side', first.t));
  const { cars } = sample();
  assert.deepEqual(cars[1].n, [...data.slice(56), 40, 41, 42, 43]);
  assert.deepEqual(cars[1].collisionFaces, [2, 0, 1]);
  plan.fSize = 0;
  assert.throws(sample, /Missing paired/);
});
