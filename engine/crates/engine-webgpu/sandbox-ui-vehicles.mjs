// @ts-check
// The sandbox editor's vehicle parts (sandbox-ui.mjs wires them in): the palette's "Add
// vehicle" button, the inspector's vehicle form, and driving: the keys that drive the
// selected (or first) vehicle while the simulation plays, the drive HUD and the follow camera.
import { VEHICLE_MODELS, wrapYaw } from './sandbox-doc.mjs';
import { h, fmt, errorMessage, typing } from './sandbox-ui-dom.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {import('./sandbox-view.mjs').View} View */
/** @typedef {import('./sandbox-world.mjs').Sim} Sim */
/** @typedef {{ doc: SceneDoc, view: View, status: (msg: string, bad?: boolean) => void }} PanelApp */

/** The outliner's mark for a vehicle (objects show their shape's). */
export const VEHICLE_ICON = '▰';

/** The keys, as the hint and the HUD state them. */
export const DRIVE_KEYS = 'W/S or ↑/↓ throttle, brake/reverse · A/D or ←/→ steer · Space handbrake · P pause · C follow camera';

/**
 * Where a new vehicle goes: on the ground at the camera target, facing away from the camera,
 * moved along +X past anything already standing in its footprint (objects and vehicles), so
 * nothing starts overlapping.
 * @param {SceneDoc} doc @param {View} view @param {string} model
 */
export function vehicleSpot(doc, view, model) {
  const cam = view.getCamera(), t = cam.target;
  const g = doc.scene.ground;
  const y = g.kind === 'plane' ? g.y : 0;
  const dx = t[0] - cam.position[0], dz = t[2] - cam.position[2];
  const yaw = Math.hypot(dx, dz) > 1e-6 ? Math.atan2(dx, dz) : 0;
  const r = Math.hypot(VEHICLE_MODELS[model].size[0], VEHICLE_MODELS[model].size[2]) / 2 + 0.3;
  const blocked = (x, z) => doc.scene.vehicles.some((v) => {
    const m = VEHICLE_MODELS[v.model].size;
    return Math.hypot(v.position[0] - x, v.position[2] - z) < r + Math.hypot(m[0], m[2]) / 2;
  }) || doc.scene.objects.some((o) => {
    const s = o.shape;
    const or = s.type === 'box' ? Math.hypot(...s.half) : s.type === 'sphere' ? s.radius : s.radius + s.halfLen;
    return Math.hypot(o.position[0] - x, o.position[2] - z) < r + or && o.position[1] - or < y + VEHICLE_MODELS[model].size[1];
  });
  let x = t[0];
  for (let i = 0; i < 64 && blocked(x, t[2]); i++) x += 2.5;
  return { position: [x, y, t[2]], yaw: wrapYaw(Math.round(yaw / (Math.PI / 12)) * (Math.PI / 12)) };
}

/** The palette's "Add vehicle" row. @param {HTMLElement} root @param {PanelApp} app */
export function buildVehiclePalette(root, app) {
  const { doc, view, status } = app;
  const add = () => {
    try {
      const spot = vehicleSpot(doc, view, 'sedan');
      const { ids } = doc.apply({ op: 'addVehicles', vehicles: [{ model: 'sedan', ...spot }] }, 'Add vehicle');
      view.select(ids);
      status('added a vehicle: press Play, then drive it with W/A/S/D');
    } catch (e) { status(errorMessage(e), true); }
  };
  root.append(h('div', { class: 'row' }, h('button', {
    class: 'add', id: 'add-vehicle', dataset: { add: 'vehicle' },
    title: `Add a drivable, deformable sedan (${VEHICLE_MODELS.sedan.size[0]} m) on the ground at the camera target`, onclick: add,
  }, h('span', { class: 'icon' }, VEHICLE_ICON), ' vehicle')));
}

/**
 * The inspector's form for selected vehicles. One op per edit; position and yaw edits are
 * one updateVehicles per vehicle in one undo step, so several vehicles keep their own poses.
 * @param {any[]} cars @param {{ doc: SceneDoc, view: View, sim: Sim, commit: (fn: () => void) => void,
 *   field: Function, num: Function, vec: Function }} ui
 */
export function vehicleForm(cars, { doc, view, sim, commit, field, num, vec }) {
  const v = cars[0], n = cars.length, ids = cars.map((c) => c.id);
  const all = (label, patch) => commit(() => doc.apply({ op: 'updateVehicles', ids, patch }, label));
  const each = (label, patchOf) => commit(() => doc.applyAll(cars.map((c) => ({ op: 'updateVehicles', ids: [c.id], patch: patchOf(c) })), label));
  const m = VEHICLE_MODELS[v.model];
  const out = [h('div', { class: 'section-title' }, n === 1 ? v.name : `${n} vehicles`, h('span', { class: 'muted small' }, n === 1 ? ` ${v.id}` : ''))];
  if (n === 1) out.push(field('name', h('input', { type: 'text', value: v.name, dataset: { key: 'vname' }, onchange: (e) => all('Rename vehicle', { name: e.target.value }) })));
  out.push(field('model', h('select', { dataset: { key: 'model' }, onchange: (e) => all('Change model', { model: e.target.value }) },
    ...Object.keys(VEHICLE_MODELS).map((k) => h('option', { value: k, selected: k === v.model }, VEHICLE_MODELS[k].title)))));
  out.push(h('div', { class: 'muted small' }, `${m.size[0]} × ${m.size[2]} × ${m.size[1]} m, ${Math.round(m.mass)} kg: nodes and beams that bend and break`));
  out.push(vec('vpos', 'position', v.position, (k, x) => each('Move vehicle', (c) => ({ position: c.position.map((p, i) => (i === k ? x : p)) }))));
  out.push(field('yaw °', num('yaw', (v.yaw * 180) / Math.PI, (deg) => all('Turn vehicle', { yaw: wrapYaw((deg * Math.PI) / 180) }), { title: '0 faces +Z, 90 faces +X' })));
  out.push(field('colour', h('input', { type: 'color', value: v.color, dataset: { key: 'vcolor' }, onchange: (e) => all('Change colour', { color: e.target.value }) })));
  out.push(h('div', { class: 'row actions' },
    h('button', { class: 'primary', title: 'Play and drive this vehicle with W/A/S/D', onclick: () => commit(() => {
      view.select([v.id]);
      view.setFollow(v.id);
      if (sim.state !== 'playing') sim.play().catch(() => {});
    }) }, 'Drive'),
    h('button', { onclick: () => commit(() => { const r = doc.apply({ op: 'duplicate', ids }, 'Duplicate'); view.select([...r.ids, ...(r.vehicles ?? [])]); }), title: 'Ctrl+D' }, 'Duplicate'),
    h('button', { onclick: () => view.frame(ids), title: 'F' }, 'Frame'),
    h('button', { class: 'danger', onclick: () => commit(() => doc.apply({ op: 'removeVehicles', ids }, n === 1 ? 'Delete vehicle' : `Delete ${n} vehicles`)), title: 'Delete' }, 'Delete')));
  return out;
}

/** The ops that delete a mixed selection (objects and vehicles) in one undo step. @param {SceneDoc} doc @param {string[]} sel */
export function deleteOps(doc, sel) {
  const objs = sel.filter((id) => doc.object(id)), cars = sel.filter((id) => doc.vehicle(id));
  /** @type {any[]} */
  const ops = [];
  if (objs.length) ops.push({ op: 'remove', ids: objs });
  if (cars.length) ops.push({ op: 'removeVehicles', ids: cars });
  return ops;
}

/**
 * Driving from the keyboard: while the simulation plays and the scene has vehicles, W/S
 * (↑/↓), A/D (←/→) and Space drive the selected vehicle (else the first); P pauses. The
 * input goes to the Sim on every change and is released when the window loses focus or
 * the driven vehicle changes. Returns `handles(e)`, which says whether a key is driving's.
 * @param {{ doc: SceneDoc, view: View, sim: Sim }} app @param {(m: string, bad?: boolean) => void} status
 */
export function bindDriving(app, status) {
  const { doc, view, sim } = app;
  const held = new Set();
  /** @type {string | null} */
  let driven = null;
  const KEYS = { w: 'up', arrowup: 'up', s: 'down', arrowdown: 'down', a: 'left', arrowleft: 'left', d: 'right', arrowright: 'right', ' ': 'hand' };
  const send = () => {
    const id = drivenVehicle(doc, view);
    if (driven && driven !== id && doc.vehicle(driven)) safe(() => sim.setVehicleInput(/** @type {string} */ (driven), { throttle: 0, brake: 0, steer: 0, handbrake: false }));
    driven = id;
    if (!id) return;
    safe(() => sim.setVehicleInput(id, {
      throttle: held.has('up') ? 1 : 0,
      brake: held.has('down') ? 1 : 0,
      steer: (held.has('right') ? 1 : 0) - (held.has('left') ? 1 : 0),
      handbrake: held.has('hand'),
    }));
  };
  const safe = (fn) => { try { fn(); } catch (e) { status(errorMessage(e), true); } };
  const active = () => sim.state === 'playing' && doc.scene.vehicles.length > 0;
  /** @param {KeyboardEvent} e */
  const handles = (e) => {
    if (typing(e) || e.ctrlKey || e.metaKey || e.altKey) return false;
    const key = e.key.toLowerCase();
    if (key === 'p') { e.preventDefault(); safe(() => (sim.state === 'playing' ? sim.pause() : sim.play().catch((err) => status(errorMessage(err), true)))); return true; }
    if (key === 'c' && sim.state !== 'edit' && doc.scene.vehicles.length) {
      e.preventDefault();
      view.setFollow(view.follow ? null : drivenVehicle(doc, view));
      return true;
    }
    const k = KEYS[key];
    if (!k || !active()) return false;
    e.preventDefault();
    if (!e.repeat && !held.has(k)) { held.add(k); send(); }
    return true;
  };
  addEventListener('keyup', (e) => {
    const k = KEYS[e.key.toLowerCase()];
    if (k && held.delete(k)) send();
  });
  const release = () => { if (held.size) { held.clear(); send(); } };
  addEventListener('blur', release);
  view.onSelection(() => { if (sim.state !== 'edit') send(); });
  // Play with vehicles: the camera follows the driven one (C lets it go).
  let was = sim.state;
  sim.subscribe(({ state }) => {
    if (state === 'playing' && was === 'edit' && doc.scene.vehicles.length && !view.follow) view.setFollow(drivenVehicle(doc, view));
    if (state === 'edit') { held.clear(); driven = null; view.setFollow(null); }
    was = state;
  });
  return { handles, held };
}

/** The vehicle the keys drive: the first selected vehicle, else the scene's first. @param {SceneDoc} doc @param {View} view */
export function drivenVehicle(doc, view) {
  return view.selection.find((id) => doc.vehicle(id)) ?? doc.scene.vehicles[0]?.id ?? null;
}

/** The drive HUD under the viewport's top bar: which vehicle, its speed, the keys. @param {{ doc: SceneDoc, view: View, sim: Sim }} app */
export function buildDriveHud(app) {
  const { doc, view, sim } = app;
  const el = /** @type {HTMLElement} */ (document.getElementById('drive'));
  return () => {
    if (!el) return;
    const id = drivenVehicle(doc, view);
    if (!id || sim.state === 'edit') { el.hidden = true; return; }
    const v = /** @type {any} */ (doc.vehicle(id));
    const s = sim.vehicleStates().find((x) => x.id === id);
    const kmh = s?.live ? Math.abs(s.forwardSpeed) * 3.6 : 0;
    el.hidden = false;
    el.replaceChildren(
      h('strong', null, v.name),
      h('span', { class: 'speed' }, `${fmt(Math.round(kmh))} km/h`),
      s?.live && s.forwardSpeed < -0.3 ? h('span', { class: 'warn' }, 'R') : null,
      view.follow ? h('span', { class: 'muted' }, 'following') : null,
      h('span', { class: 'muted keys' }, sim.state === 'playing' ? DRIVE_KEYS : 'paused: P or Space plays'),
    );
  };
}
