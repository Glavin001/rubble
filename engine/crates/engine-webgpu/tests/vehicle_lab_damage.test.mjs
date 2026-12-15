import assert from 'node:assert/strict';
import test from 'node:test';
import { firstCarTrace, inspectDamage } from '../vehicle-lab-damage.mjs';

function fixture() {
  const visual = {
    vertexCount: 6,
    unitKind: [0, 1, 2],
    unitNames: ['door', 'screen', 'left lamp'],
    unitStart: [0, 1, 2, 3],
    unitBeams: [0, 1, 2],
    unit: [0, 1, 1, 2, 2, 0xffffffff],
    material: [1, 25, 25, 17, 18, 0],
    unitStrain: [0.02, 0.02, 0.03],
    beamRest0: [1, 1, 1],
  };
  const state = new Float32Array([1, 0, 0, 1, 1, 0.04, 0, 1, 1, 0, 1, 1]);
  const words = new Uint32Array(6 * 8);
  [0xbc00, 0x251e, 0x251f, 0xbc00, 0xbc00, 0].forEach((d, k) => { words[8 * k + 3] = d << 16; });
  const beams = new Float32Array(3 * 8);
  beams[0] = 1;
  beams[8] = 0.96;
  beams[16] = 1;
  beams[16 + 6] = 1;
  return { visual, state, words, beams };
}

test('a latched pane can stay gone after unloading while a broken lamp goes dark', () => {
  const { visual, state, words, beams } = fixture();
  const { units, issues } = inspectDamage(visual, state, words, beams);
  assert.deepEqual(issues, []);
  assert.equal(units[0].active, false);
  assert.equal(units[0].broken, true);
  assert.equal(units[0].discarded, 1);
  assert.equal(units[1].cracked, 1);
  assert.equal(units[1].discarded, 0);
  assert.equal(units[2].triggers[0].failed, true);
  assert.equal(units[2].discarded, 1);
  assert.equal(units[2].dark, 1);
  assert.equal(units[2].shardsDue, true);
});

test('a stale skinned buffer or stale damage state is visible to the recorder', () => {
  const { visual, state, words, beams } = fixture();
  words[3] = 0;
  words[8 * 4 + 3] = 0;
  state[4] = 0;
  const { issues } = inspectDamage(visual, state, words, beams);
  assert.deepEqual(issues, [
    'screen has a live trigger but no failure',
    'door has inconsistent visible glass or lenses',
    'screen cracked before its frame trigger',
    'left lamp has inconsistent lighting',
  ]);
});

test('a sheet trace takes exactly the first origin and first car beams in a mixed fleet', () => {
  const plan = { nSize: 48, oSize: 32, cSize: 16, bSize: 96 };
  const range = new Float32Array(48).map((_, i) => i);
  const { n, beams } = firstCarTrace(range.buffer, plan, [0, 0, 1, 2], true);
  assert.deepEqual(n, Array.from(range.slice(0, 16)));
  assert.deepEqual(beams, range.slice(24, 40));
  assert.throws(() => firstCarTrace(range.buffer, plan, [0, 0, 1, 4], true), /beam range/);
  assert.equal(firstCarTrace(range.buffer, plan, [0, 0], true).beams.length, 24);
  assert.equal(firstCarTrace(range.buffer, plan, [0, 0], false).beams, undefined);
});
