// No browser or GPU. The JS route must never silently change the simulated body.
import test from 'node:test';
import assert from 'node:assert/strict';
import { KIT, applyKit, checkKitFiles, modModelNames, selectCar, verifyKitSelection } from './vehicle-default.mjs';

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
  files.push('kit_midsize/kit_midsize_body.jbeam');
  assert.throws(() => checkKitFiles(KIT.base, [...files, 'other.pc'], KIT.pc), /ambiguous/);
  for (const base of [KIT.base, KIT.mod]) {
    checkKitFiles(base, files, KIT.pc);
    for (const missing of files) {
      assert.throws(() => checkKitFiles(base, files.filter(f => f !== missing), KIT.pc), /Missing/);
    }
    assert.throws(() => checkKitFiles(base, files, 'sedan/sedan.pc'), /Missing/);
  }
});

test('a stale assembled config or first mesh cannot borrow a kit label', () => {
  const pc = {model: KIT.id, mainPartName: KIT.id, parts: {kit_midsize_body: 'kit_midsize_body'}};
  const names = {glbName: 'kit_midsize/kit_midsize.glb', skinName: 'kit_midsize/kit_midsize.rskin'};
  const verify = (c, assets) => verifyKitSelection(KIT.base, KIT.pc, JSON.stringify(c), assets, ['kit_midsize/kit_midsize_body.jbeam']);
  assert.throws(() => verify({...pc, parts: {...pc.parts, hood: 'kit_midsize_hood'}}, names), /Missing configured part/);
  verify(pc, modModelNames(Object.values(names)));
  const lite = Object.values(names).map(f => f.replace('midsize.', 'midsize.lite.'));
  verify(pc, modModelNames([...Object.values(names), ...lite], 'lite'));
  assert.throws(() => verify(pc, modModelNames(['old/sedan.glb', ...Object.values(names)])), /Mismatched/);
  for (const wrong of [{model: 'sedan'}, {mainPartName: 'sedan'}, {parts: {}}])
    assert.throws(() => verify({...pc, ...wrong}, names), /Mismatched/);
  for (const key of ['glbName', 'skinName'])
    assert.throws(() => verify(pc, {...names, [key]: 'another/model'}), /Mismatched/);
});
