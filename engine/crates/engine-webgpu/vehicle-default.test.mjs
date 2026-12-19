// No browser or GPU. The JS route must never silently change the simulated body.
import test from 'node:test';
import assert from 'node:assert/strict';
import { KIT, applyKit, checkKitFiles, selectCar } from './vehicle-default.mjs';

const mods = { kit_midsize: KIT, etk: { name: 'Community', missing: 'local only' } };
const available = { kit_midsize: true, etk: false };

test('demo routes require the kit by default, even when other cars exist', () => {
  assert.equal(selectCar(new URLSearchParams(), mods, available), 'kit_midsize');
  assert.throws(() => selectCar(new URLSearchParams(), mods, { etk: true }), /unavailable/);
  for (const car of ['gen', 'unknown', 'constructor', 'etk', '']) {
    assert.throws(() => selectCar(new URLSearchParams({ car }), mods, available));
  }
  assert.equal(selectCar(new URLSearchParams({ car: 'sedan' }), mods, available), 'sedan');
});

test('direct imports use the same kit, retaining explicit controls', () => {
  for (const input of ['', 'car=kit_midsize', 'mod=/__mods/kit_midsize_new']) {
    const q = new URLSearchParams(input);
    applyKit(q);
    assert.deepEqual(Object.fromEntries(q), {
      mod: '/__mods/kit_midsize_new', pc: 'kit_midsize/kit_midsize.pc', wheels: 'raycast',
    });
  }
  for (const input of ['car=sedan', 'car=import', 'truck=body.truck', 'mod=m&pc=m.pc']) {
    const q = new URLSearchParams(input);
    applyKit(q);
    assert.equal(q.toString(), input);
  }
});

test('a stale or incomplete kit export fails before loading vehicle files', () => {
  const files = ['jbeam', 'pc', 'rskin', 'glb'].map(ext => 'kit_midsize/kit_midsize.' + ext);
  for (const base of [KIT.base, KIT.mod]) {
    checkKitFiles(base, files, KIT.pc);
    for (const missing of files) {
      assert.throws(() => checkKitFiles(base, files.filter(f => f !== missing), KIT.pc), /Missing/);
    }
    assert.throws(() => checkKitFiles(base, files, 'sedan/sedan.pc'), /Missing/);
  }
});
