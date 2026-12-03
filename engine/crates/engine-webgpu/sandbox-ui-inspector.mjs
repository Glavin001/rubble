// @ts-check
// The sandbox's inspector: the selected objects' fields, or the world's when nothing is
// selected. Every edit is one document op (one undo step), committed on change (Enter or
// leaving the field), not on every keystroke. With several objects selected a field shows
// the first one's value and an edit applies to all; a vector field edit changes only the
// component edited, so moving three objects' x does not stack them in one place.
import { objectMass } from './sandbox-doc.mjs';
import { h, fmt, fmt3, quatToEulerDeg, eulerDegToQuat, errorMessage } from './sandbox-ui-dom.mjs';
import { vehicleForm } from './sandbox-ui-vehicles.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {import('./sandbox-view.mjs').View} View */
/** @typedef {{ doc: SceneDoc, view: View, sim: import('./sandbox-world.mjs').Sim, status: (msg: string, bad?: boolean) => void }} InspectorApp */

/** @param {HTMLElement} root @param {InspectorApp} app */
export function buildInspector(root, app) {
  const { doc, view, sim, status } = app;
  const body = h('div', { class: 'inspector-body' });
  root.append(body);

  /** Runs `fn` (doc ops) and reports a refusal in the status line. */
  const commit = (fn) => {
    try { fn(); } catch (e) { status(errorMessage(e), true); render(); }
  };

  const render = () => {
    // Keep the focused field focused across the rebuild (the edit that triggered it).
    const focused = /** @type {HTMLElement | null} */ (document.activeElement)?.dataset?.key;
    const ids = view.selection;
    const objs = ids.map((id) => doc.object(id)).filter(Boolean);
    const cars = ids.map((id) => doc.vehicle(id)).filter(Boolean);
    // Objects and vehicles have different fields: a mixed selection edits the objects.
    let form = worldForm();
    if (objs.length) form = [...objectForm(objs), ...(cars.length ? [h('div', { class: 'muted small' }, `and ${cars.length} vehicle${cars.length > 1 ? 's' : ''} (select only vehicles to edit them)`)] : [])];
    else if (cars.length) form = vehicleForm(cars, { doc, view, sim, commit, field, num, vec });
    body.replaceChildren(...form);
    if (focused) /** @type {HTMLElement | null} */ (body.querySelector(`[data-key="${focused}"]`))?.focus();
  };

  // ---------------------------------------------------------------- field builders
  const num = (key, value, onCommit, attrs = {}) => h('input', {
    type: 'number', step: 'any', value: fmt(value), dataset: { key },
    onchange: (e) => { const v = Number(e.target.value); if (e.target.value !== '' && Number.isFinite(v)) onCommit(v); },
    ...attrs,
  });
  const vec = (key, label, values, onComponent) => h('label', { class: 'field vec' }, h('span', null, label),
    ...[0, 1, 2].map((k) => num(`${key}.${k}`, values[k], (v) => onComponent(k, v), { title: 'xyz'[k] })));
  const field = (label, ...inputs) => h('label', { class: 'field' }, h('span', null, label), ...inputs);

  /** One update op per object (patches that differ per object), as one undo step. */
  const perObject = (objs, label, patchOf) => commit(() => doc.applyAll(objs.map((o) => ({ op: 'update', ids: [o.id], patch: patchOf(o) })), label));
  /** The same patch on every selected object. */
  const all = (objs, label, patch) => commit(() => doc.apply({ op: 'update', ids: objs.map((o) => o.id), patch }, label));

  function objectForm(objs) {
    const o = objs[0], n = objs.length;
    const out = [];
    out.push(h('div', { class: 'section-title' }, n === 1 ? `${o.name}` : `${n} objects`, h('span', { class: 'muted small' }, n === 1 ? ` ${o.id}` : '')));
    if (n === 1) out.push(field('name', h('input', { type: 'text', value: o.name, dataset: { key: 'name' }, onchange: (e) => all(objs, 'Rename object', { name: e.target.value }) })));
    out.push(field('type', h('select', { dataset: { key: 'type' }, onchange: (e) => all(objs, 'Change type', { type: e.target.value }) },
      ...['dynamic', 'static', 'kinematic'].map((t) => h('option', { value: t, selected: t === o.type }, t)))));
    out.push(vec('position', 'position', o.position, (k, v) => commit(() => doc.apply({
      op: 'transform', items: objs.map((x) => ({ id: x.id, position: x.position.map((c, i) => (i === k ? v : c)) })),
    }, 'Move'))));
    out.push(vec('rotation', 'rotation °', quatToEulerDeg(o.rotation), (k, v) => commit(() => doc.apply({
      op: 'transform', items: objs.map((x) => ({ id: x.id, rotation: eulerDegToQuat(quatToEulerDeg(x.rotation).map((c, i) => (i === k ? v : c))) })),
    }, 'Rotate'))));
    out.push(...shapeFields(objs));
    const mass = objs.reduce((m, x) => m + objectMass(x), 0);
    out.push(field('density', num('density', o.density, (v) => all(objs, 'Change density', { density: v }), { min: 0 }),
      h('span', { class: 'muted small mass', title: 'mass from shape and density' }, `${fmt3(mass)} kg`)));
    out.push(field('friction', num('friction', o.friction, (v) => all(objs, 'Change friction', { friction: v }), { min: 0 })));
    out.push(field('restitution', num('restitution', o.restitution, (v) => all(objs, 'Change restitution', { restitution: v }), { min: 0, max: 1 })));
    out.push(field('colour', h('input', { type: 'color', value: o.color, dataset: { key: 'color' }, onchange: (e) => all(objs, 'Change colour', { color: e.target.value }) })));
    out.push(vec('lv', 'velocity', o.linearVelocity, (k, v) => perObject(objs, 'Change velocity', (x) => ({ linearVelocity: x.linearVelocity.map((c, i) => (i === k ? v : c)) }))));
    out.push(vec('av', 'spin rad/s', o.angularVelocity, (k, v) => perObject(objs, 'Change spin', (x) => ({ angularVelocity: x.angularVelocity.map((c, i) => (i === k ? v : c)) }))));
    const ids = objs.map((x) => x.id);
    out.push(h('div', { class: 'row actions' },
      h('button', { onclick: () => commit(() => view.select(doc.apply({ op: 'duplicate', ids, offset: [0.25, 0, 0.25] }, 'Duplicate').ids)), title: 'Ctrl+D' }, 'Duplicate'),
      h('button', { onclick: () => view.frame(ids), title: 'F' }, 'Frame'),
      h('button', { class: 'danger', onclick: () => commit(() => doc.apply({ op: 'remove', ids }, n === 1 ? 'Delete object' : `Delete ${n} objects`)), title: 'Delete' }, 'Delete')));
    return out;
  }

  /** Size fields when every selected object has the same shape kind. */
  function shapeFields(objs) {
    const s = objs[0].shape;
    if (objs.some((x) => x.shape.type !== s.type)) return [h('div', { class: 'muted small' }, 'shapes differ: select one kind to edit sizes')];
    const label = `Resize ${s.type}`;
    if (s.type === 'box') {
      return [vec('half', 'half extents', s.half, (k, v) => perObject(objs, label, (x) => ({ shape: { type: 'box', half: x.shape.half.map((c, i) => (i === k ? v : c)) } })))];
    }
    if (s.type === 'sphere') {
      return [field('radius', num('radius', s.radius, (v) => all(objs, label, { shape: { type: 'sphere', radius: v } }), { min: 0 }))];
    }
    return [
      field('radius', num('radius', s.radius, (v) => perObject(objs, label, (x) => ({ shape: { ...x.shape, radius: v } })), { min: 0 })),
      field('half length', num('halfLen', s.halfLen, (v) => perObject(objs, label, (x) => ({ shape: { ...x.shape, halfLen: v } })), { min: 0 })),
    ];
  }

  function worldForm() {
    const { world, ground, objects, joints, vehicles } = doc.scene;
    return [
      h('div', { class: 'section-title' }, 'World'),
      h('div', { class: 'muted small' }, `${objects.length} objects, ${joints.length} joints, ${vehicles.length} vehicles. Click one to edit it.`),
      vec('gravity', 'gravity m/s²', world.gravity, (k, v) => commit(() => doc.apply({ op: 'setWorld', patch: { gravity: world.gravity.map((c, i) => (i === k ? v : c)) } }, 'Change gravity'))),
      h('div', { class: 'section-title' }, 'Ground'),
      field('kind', h('select', { dataset: { key: 'ground' }, onchange: (e) => commit(() => doc.apply({ op: 'setGround', patch: { kind: e.target.value } }, 'Change ground')) },
        h('option', { value: 'plane', selected: ground.kind === 'plane' }, 'plane'), h('option', { value: 'none', selected: ground.kind === 'none' }, 'none'))),
      field('height y', num('groundY', ground.y, (v) => commit(() => doc.apply({ op: 'setGround', patch: { y: v } }, 'Move ground')))),
      field('friction', num('groundFriction', ground.friction, (v) => commit(() => doc.apply({ op: 'setGround', patch: { friction: v } }, 'Change ground friction')), { min: 0 })),
    ];
  }

  view.onSelection(() => render());
  doc.subscribe((c) => {
    const sel = view.selection;
    if (c.reset || (sel.length === 0 && (c.world || c.ground || c.added?.length || c.removed?.length || c.joints || c.vehicles))) render();
    else if (sel.length && (c.updated?.some((id) => sel.includes(id)) || c.removed?.length || (c.vehicles && sel.some((id) => doc.vehicle(id))))) render();
  });
  render();
  return { render };
}
