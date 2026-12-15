const test = require('node:test');
const assert = require('node:assert/strict');
const {topology} = require('./model.js');

// An independent front lamp and a rear lamp sharing a carrier. Each piece
// has one triangle. The carrier alone must never propagate a trigger.
const names = [
  'headlamp_l', 'headlamp_l_projector', 'headlamp_l_lens', 'headlamp_l_bezel',
  'headlamp_r_lens', 'tail_lamp_r', 'tail_lamp_r_lens', 'glass_door', 'glass_windshield',
];
function film(units) {
  const scene = {
    design: 'test', times_ms: [0, 8, 16], frames: 3, units,
    pieces: names.map((name, i) => ['test_body:' + name, i * 3, 3]),
  };
  const vertices = 3 * names.length;
  const bytes = new ArrayBuffer(8 + 16 * vertices);
  new Uint32Array(bytes, 0, 2).set([vertices, names.length]);
  new Uint32Array(bytes, 8 + 12 * vertices).set(Array.from({length:vertices}, (_, i) => i));
  return topology(scene, bytes).parts;
}

test('only the failed lens drops and its emitters darken at the sampled trigger', () => {
  const parts = film([
    {name:'headlamp_l', kind:'lamp', broken_ms:8},
    {name:'headlamp_r', kind:'lamp', broken_ms:null},
    {name:'tail_lamp_r', kind:'lamp', broken_ms:0},
    {name:'glass_door', kind:'tempered', broken_ms:16},
    {name:'glass_windshield', kind:'laminated', broken_ms:8},
  ]);
  const removed = t => parts.filter(p => p.removed <= t).map(p => p.name);
  assert.deepEqual(removed(16), ['headlamp_l_lens','tail_lamp_r_lens','glass_door']);
  assert.deepEqual(removed(8), ['headlamp_l_lens','tail_lamp_r_lens']);
  assert.deepEqual(removed(0), ['tail_lamp_r_lens']);
  const byName = Object.fromEntries(parts.map(p => [p.name,p]));
  for (const key of ['headlamp_l','headlamp_l_projector']) {
    assert.equal(byName[key].damaged, 8);
    assert.equal(byName[key].lamp, true);
  }
  assert.equal(byName.headlamp_l_bezel.damaged, Infinity);
  assert.equal(byName.tail_lamp_r.damaged, 0);
  assert.equal(byName.glass_windshield.damaged, 8);
});

test('a legacy film without damage units keeps all geometry', () => {
  assert.ok(film().every(p => !p.lamp && p.removed === Infinity && p.damaged === Infinity));
});
