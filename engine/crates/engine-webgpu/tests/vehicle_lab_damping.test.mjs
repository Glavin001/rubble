// Use Vehicle Lab's actual URL parser, preference storage and display logic
// without loading a world or depending on generated vehicles on disk.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { KIT } from '../vehicle-default.mjs';

const page = readFileSync(new URL('../vehicle-lab.html', import.meta.url), 'utf8');
const jbeam = { jbeam: [] };
const truck = { truck: 'sedan\n; rubble_beamng_profile\nend\n' };
const profiled = { truck: 'sedan\r\nrubble_beamng_profile\r\nend\r\n' };

function setup(query = '') {
  const input = { id: 'centred', type: 'checkbox', checked: false, parentElement: {} };
  const status = {}, label = {};
  const elements = { car: { id: 'car', type: 'select-one' }, centred: input, dampingStatus: status, dampingLabel: label };
  let link;
  function section(start, end) {
    const a = page.indexOf(start), b = page.indexOf(end, a);
    assert.ok(a >= 0 && b > a, start);
    return page.slice(a, b);
  }
  const controls = runInNewContext([
    section('const get = (id)', 'let mode ='),
    section('for (const c of controls) if (qs.has(c.id))', 'if (MODES[qs.get'),
    section('function showDamping(', 'const outs ='),
    '({showDamping, syncUrl, get})',
  ].join('\n'), {
    KIT, controls: [elements.car, input], $: id => elements[id], mode: 'drive',
    URLSearchParams, qs: new URLSearchParams(query), RECORD: false, PLAY: false, REVIEW: false,
    location: { pathname: '/vehicle-lab.html' },
    history: { replaceState: (_, __, url) => { link = new URL(url, 'https://localhost'); } },
  });
  assert.equal(controls.get('car'), 'kit_midsize');
  function build(...vehicles) {
    const spec = vehicles.length === 1 ? { vehicle: vehicles[0] } : { vehicles };
    controls.showDamping(Object.freeze({ ...spec, centredDamping: controls.get('centred') }));
    controls.syncUrl();
    assert.equal(input.disabled, input.parentElement.hidden);
    return link.searchParams.get('centred');
  }
  return { input, status, label, build };
}

test('JBeam always shows the profile setting while preserving the standard truck preference', () => {
  for (const query of ['', 'centred=0', 'centred=1']) {
    const { input, status, build } = setup(query);
    const saved = query === 'centred=1' ? '1' : null;
    assert.equal(build(jbeam), saved);
    assert.equal(status.hidden, false);
    assert.match(status.textContent, /always on .*JBeam/);
    assert.equal(input.disabled, true);
    assert.equal(build(truck), saved);
    assert.equal(status.hidden, true);
    assert.equal(input.disabled, false);
    assert.equal(input.checked, !!saved);
  }
});

test('the active fleet decides the status and switching back restores an edited checkbox', () => {
  const { input, label, status, build } = setup();
  build(truck);
  input.checked = true;
  assert.equal(build(jbeam, jbeam), '1');
  assert.equal(input.disabled, true);
  assert.match(status.textContent, /JBeam/);
  assert.equal(build(profiled), '1');
  assert.equal(input.disabled, true);
  assert.match(status.textContent, /vehicle profile/);
  assert.equal(build(truck, jbeam), '1');
  assert.equal(input.disabled, false);
  assert.match(label.textContent, /standard trucks/);
  assert.equal(status.hidden, false);
  assert.equal(build(truck), '1');
  assert.equal(input.checked, true);
  assert.equal(label.textContent, 'centred damping');
  assert.equal(status.hidden, true);
});
