import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { liveHref } from '../crash-tests.mjs';
import { isKit } from '../vehicle-default.mjs';
import { pairNames } from '../vehicle-lab-pair.mjs';

const read = (f) => readFileSync(new URL(`../${f}`, import.meta.url), 'utf8');
const { tests, cars } = JSON.parse(read('crash-tests.json'));
const lab = read('vehicle-lab.html');
const control = (id) => lab.match(new RegExp(`<(?:input|select)[^>]* id="${id}".*?(?:/>|</select>)`))[0];

test('every crash test is named once and has a car', () => {
  assert.equal(new Set(tests.map((t) => t.id)).size, tests.length);
  for (const t of tests) assert.ok(cars[t.car], t.id);
});

test('the Vehicle Lab can stage every live crash test as its link asks', () => {
  const live = tests.filter((t) => t.live);
  assert.ok(live.length);
  for (const t of live) {
    const q = new URL(liveHref(t), 'http://x/').searchParams;
    assert.ok(isKit(q.get('car')));
    const pair = q.get('mode') === 'drive';
    assert.equal(Number(q.get(pair ? 'startKmh' : 'kmh')), t.kmh, `${t.id}: another speed`);
    if (pair) assert.ok(pairNames.has(q.get('pairTest')), t.id);
    else assert.match(control('crashKind'), new RegExp(`value="${q.get('crashKind')}"`), t.id);
    for (const id of ['kmh', 'startKmh', 'overlap', 'offset', 'angle']) {
      if (!q.has(id)) continue;
      const [lo, hi] = ['min', 'max'].map((k) => Number(control(id).match(new RegExp(`${k}="([^"]+)"`))[1]));
      assert.ok(q.get(id) >= lo && q.get(id) <= hi, `${t.id}: ${id}`);
    }
  }
});
