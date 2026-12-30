import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { instrumentLab, lockedQuery, proof } from '../vehicle-lab-paint-lock.mjs';

test('locked capture preserves physics controls and rejects ambiguous options', () => {
  const views = [[0, 0.2, 4]];
  const q = new URLSearchParams(lockedQuery('car=kit_midsize&kmh=50&continuous=1&cam=chase&view=wide', [0, 0.1], views));
  assert.equal(q.get('continuous'), '1');
  assert.equal(q.get('kmh'), '50');
  assert.deepEqual(q.getAll('cam'), ['orbit']);
  assert.equal(q.get('nodeTrace'), '1');
  assert.throws(() => lockedQuery('kmh=144&kmh=50', [1], views), /Duplicate/);
  assert.throws(() => lockedQuery('', [2, 1], views), /increasing/);
  assert.throws(() => lockedQuery('', [1], [[1, 2, 0]]), /distance/);
});

test('the capture hook fits the current lab and fails if the insertion point changes', () => {
  const html = readFileSync(new URL('../vehicle-lab.html', import.meta.url), 'utf8');
  assert.doesNotThrow(() => instrumentLab(html));
  assert.throws(() => instrumentLab(''), /changed lab/);
});

test('a stale pose fails and changing live faces invalidates the frame hash', () => {
  const frame = { t: 1, eye: [1, 1, 0], at: [0, 0, 0], size: [640, 480],
    sample: { t: 1, n: [0, 1, 2], collisionFaces: [1] } };
  const first = proof(frame);
  assert.deepEqual(proof(structuredClone(frame)), first);
  frame.sample.collisionFaces[0] = 0;
  assert.notEqual(proof(frame).sampleHash, first.sampleHash);
  frame.sample.t = 0.95;
  assert.throws(() => proof(frame), /stale/);
});
