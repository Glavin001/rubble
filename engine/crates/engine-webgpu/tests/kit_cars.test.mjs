// The pages' car menus against the vehicle kit's shipped list (Rust): no browser or GPU.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { KITS, isKit, kitMods, selectCar } from '../vehicle-default.mjs';

test('the pages offer every car the kit ships, and each can be chosen by its name', () => {
  const src = readFileSync(new URL('../../engine-vehiclegen/src/kit/wholes.rs', import.meta.url), 'utf8');
  const shipped = [...src.match(/pub const SHIPPED: &\[&str\] = &\[([^\]]*)\]/)[1].matchAll(/"(\w+)"/g)].map((m) => m[1]);
  assert.deepEqual(KITS.map((k) => k.id), shipped);
  for (const k of KITS) {
    assert.ok(isKit(k.id));
    // The folder and .pc that vehicle_gen_rig --list-json names.
    assert.deepEqual([k.base, k.mod, k.pc], [`./__mods/${k.id}_new`, `/__mods/${k.id}_new`, `${k.id}/${k.id}.pc`]);
    assert.equal(selectCar(new URLSearchParams({ car: k.id }), kitMods(), { [k.id]: true }), k.id);
  }
  assert.ok(!isKit('sedan'));
});

test('car=gen still opens the older generated sedan, which the docs\' links ask for', () => {
  const page = (f) => readFileSync(new URL(`../${f}`, import.meta.url), 'utf8');
  const ring = page('brick-ring-drive.html');
  assert.match(ring, /gen: \{ base: '\.\/__mods\/sedan_new', pc: 'sedan\/sedan\.pc'/);
  assert.match(ring, /\['gen', MODS\.gen\.name\]/); // in the menu
  assert.match(ring, /NAME = \{[^\n]* gen: \[/); // and named on the page
  // The lab lists every generated design, and calls this one `gen`.
  assert.match(page('vehicle-lab.html'), /d\.name === 'sedan' \? 'gen'/);
});
