// @ts-check
// The sandbox's scene document: the one source of truth for the sandbox page. The editor and
// the agent tools change the scene only through `doc.apply(op)`; the viewport draws it and the
// physics World is built from it on Play. Pure: no DOM, no wasm, no three, so it runs (and is
// tested) under `node --test`.
//
// A scene is never edited in place. Every op builds a new scene that shares what did not
// change with the old one (the objects array is copied shallowly, unchanged object records are
// the same frozen objects), so an undo step costs one array of references, not 20,000 deep
// copies. Records are frozen so a caller that mutates the shared scene fails loudly instead of
// corrupting the undo history.

import {
  LIMITS, SandboxError, invalid, at, isPlainObject, record, str, oneOf, vec3, id as checkId,
  objectFields, completeObject, completeJoint, worldFields, groundFields, cameraFields,
  emptyScene, validateScene, idNumber, vehicleFields, completeVehicle, groundHeight, vehicleAabb,
} from './sandbox-validate.mjs';
import { GENERATORS, generate } from './sandbox-generators.mjs';

export { LIMITS, SandboxError, emptyScene, validateScene, GENERATORS, generate };
export { PALETTE, RANGES, VEHICLE_MODELS, vehicleAabb, wrapYaw } from './sandbox-validate.mjs';

/** @typedef {import('./sandbox-validate.mjs').Vec3} Vec3 */
/** @typedef {import('./sandbox-validate.mjs').Quat} Quat */
/** @typedef {import('./sandbox-validate.mjs').SandboxShape} SandboxShape */
/** @typedef {import('./sandbox-validate.mjs').SandboxObject} SandboxObject */
/** @typedef {import('./sandbox-validate.mjs').SandboxJoint} SandboxJoint */
/** @typedef {import('./sandbox-validate.mjs').SandboxScene} SandboxScene */
/** @typedef {import('./sandbox-validate.mjs').SandboxVehicle} SandboxVehicle */
/**
 * @typedef {{ revision: number, reset: boolean, added: string[], updated: string[], removed: string[],
 *   joints: boolean, vehicles: boolean, world: boolean, ground: boolean, camera: boolean, name: boolean }} SandboxChange
 * @typedef {{ joints: boolean, vehicles: boolean, world: boolean, ground: boolean, camera: boolean, name: boolean, reset: boolean }} Flags
 * @typedef {{ label: string, before: SandboxScene, after: SandboxScene, touched: Set<string>, flags: Flags }} Step
 */

/** Undo keeps at most this many steps; the oldest are dropped. */
export const MAX_UNDO = 200;

const OP_FIELDS = {
  add: ['objects'], update: ['ids', 'patch'], transform: ['items'], remove: ['ids'], duplicate: ['ids', 'offset'],
  addJoints: ['joints'], removeJoints: ['ids'], generate: ['generator', 'params', 'at'], setWorld: ['patch'],
  setGround: ['patch'], setCamera: ['camera'], rename: ['name'], clear: [], load: ['scene'],
  addVehicles: ['vehicles'], updateVehicles: ['ids', 'patch'], removeVehicles: ['ids'],
};
export const OP_NAMES = Object.keys(OP_FIELDS);

/** id -> index of a records array, built once per array (arrays are never mutated after an op). */
const indexCache = new WeakMap();
/** @param {readonly { id: string }[]} list @returns {Map<string, number>} */
function indexOf(list) {
  let m = indexCache.get(list);
  if (!m) {
    m = new Map();
    for (let i = 0; i < list.length; i++) m.set(list[i].id, i);
    indexCache.set(list, m);
  }
  return m;
}

/** @param {SandboxScene} s @returns {SandboxScene} */
function freezeScene(s) {
  Object.freeze(s.objects); Object.freeze(s.joints); Object.freeze(s.vehicles);
  Object.freeze(s.world.gravity); Object.freeze(s.world); Object.freeze(s.ground);
  Object.freeze(s.camera.position); Object.freeze(s.camera.target); Object.freeze(s.camera);
  return Object.freeze(s);
}

/** A list of existing ids: each must name a record in `index`; repeats are dropped. */
function idList(v, path, index, what = 'object') {
  if (!Array.isArray(v) || v.length === 0) invalid(path, `expected a non-empty array of ${what} ids`);
  const seen = new Set();
  /** @type {string[]} */
  const out = [];
  v.forEach((x, i) => {
    checkId(x, at(path, i));
    if (!index.has(x)) throw new SandboxError('notFound', `no ${what} '${x}'`, at(path, i));
    if (!seen.has(x)) { seen.add(x); out.push(x); }
  });
  return out;
}

/** The state of one apply or applyAll while it runs; nothing reaches the doc unless all ops pass. */
class Draft {
  /** @param {SandboxScene} scene @param {number} nextObject @param {number} nextJoint @param {number} nextVehicle */
  constructor(scene, nextObject, nextJoint, nextVehicle) {
    this.scene = scene;
    this.nextObject = nextObject;
    this.nextJoint = nextJoint;
    this.nextVehicle = nextVehicle;
    /** @type {Set<string>} */
    this.touched = new Set();
    /** @type {Flags} */
    this.flags = { joints: false, vehicles: false, world: false, ground: false, camera: false, name: false, reset: false };
    /** False while only the camera changed: that is not an undo step. */
    this.undoable = false;
  }
  /** @param {Partial<SandboxScene>} patch */
  set(patch) { this.scene = { ...this.scene, ...patch }; }
  /** Objects and vehicles share one id space: a new id is free in both. */
  objectId(index, fresh) {
    const vehicles = indexOf(this.scene.vehicles);
    while (index.has(`o${this.nextObject}`) || fresh.has(`o${this.nextObject}`) || vehicles.has(`o${this.nextObject}`)) this.nextObject++;
    return `o${this.nextObject++}`;
  }
  vehicleId(index, fresh) {
    const objects = indexOf(this.scene.objects);
    while (index.has(`v${this.nextVehicle}`) || fresh.has(`v${this.nextVehicle}`) || objects.has(`v${this.nextVehicle}`)) this.nextVehicle++;
    return `v${this.nextVehicle++}`;
  }
  jointId(index, fresh) {
    while (index.has(`j${this.nextJoint}`) || fresh.has(`j${this.nextJoint}`)) this.nextJoint++;
    return `j${this.nextJoint++}`;
  }
}

/** @param {Draft} d */
function opAdd(d, list, path) {
  if (!Array.isArray(list) || list.length === 0) invalid(path, 'expected a non-empty array of objects');
  const objects = d.scene.objects;
  if (objects.length + list.length > LIMITS.maxObjects) {
    throw new SandboxError('limit', `${objects.length} + ${list.length} objects; a scene holds at most ${LIMITS.maxObjects}`, path);
  }
  const index = indexOf(objects);
  const fresh = new Set();
  const created = list.map((raw, i) => {
    const p = at(path, i);
    const f = objectFields(raw, p);
    let oid = f.id;
    if (oid !== undefined && (index.has(oid) || fresh.has(oid) || indexOf(d.scene.vehicles).has(oid))) invalid(at(p, 'id'), `id '${oid}' is already used`);
    if (oid === undefined) oid = d.objectId(index, fresh);
    fresh.add(oid);
    return completeObject(f, oid, idNumber(oid, 'o') || objects.length + i + 1, p);
  });
  d.set({ objects: objects.concat(created) });
  for (const o of created) d.touched.add(o.id);
  return { ids: created.map((o) => o.id) };
}

/** @param {Draft} d */
function opUpdate(d, op, path) {
  const index = indexOf(d.scene.objects);
  const ids = idList(op.ids, at(path, 'ids'), index);
  if (isPlainObject(op.patch) && 'id' in op.patch) invalid(at(at(path, 'patch'), 'id'), 'an object\'s id cannot change');
  const patch = objectFields(op.patch, at(path, 'patch'), { allowId: false });
  const objects = d.scene.objects.slice();
  for (const oid of ids) {
    const i = /** @type {number} */ (index.get(oid));
    objects[i] = completeObject({ ...objects[i], ...patch }, oid, 1, path);
    d.touched.add(oid);
  }
  d.set({ objects });
  return { ids };
}

/** @param {Draft} d */
function opTransform(d, op, path) {
  const items = op.items;
  const p0 = at(path, 'items');
  if (!Array.isArray(items) || items.length === 0) invalid(p0, 'expected a non-empty array of { id, position?, rotation? }');
  const index = indexOf(d.scene.objects);
  const objects = d.scene.objects.slice();
  const seen = new Set();
  items.forEach((it, k) => {
    const p = at(p0, k);
    const r = record(it, p, ['id', 'position', 'rotation']);
    const oid = checkId(r.id, at(p, 'id'));
    const i = index.get(oid);
    if (i === undefined) throw new SandboxError('notFound', `no object '${oid}'`, at(p, 'id'));
    if (seen.has(oid)) invalid(at(p, 'id'), `'${oid}' appears twice`);
    seen.add(oid);
    const f = objectFields({ position: r.position, rotation: r.rotation }, p);
    objects[i] = completeObject({ ...objects[i], ...f }, oid, 1, p);
    d.touched.add(oid);
  });
  d.set({ objects });
  return { ids: [...seen] };
}

/** @param {Draft} d */
function opRemove(d, op, path) {
  const ids = idList(op.ids, at(path, 'ids'), indexOf(d.scene.objects));
  const gone = new Set(ids);
  const joints = d.scene.joints.filter((j) => gone.has(j.a) || gone.has(j.b)).map((j) => j.id);
  d.set({ objects: d.scene.objects.filter((o) => !gone.has(o.id)) });
  if (joints.length) {
    d.set({ joints: d.scene.joints.filter((j) => !gone.has(j.a) && !gone.has(j.b)) });
    d.flags.joints = true;
  }
  for (const oid of ids) d.touched.add(oid);
  return { ids, joints };
}

/** @param {Draft} d */
function opDuplicate(d, op, path) {
  const index = indexOf(d.scene.objects), vindex = indexOf(d.scene.vehicles);
  // Objects and vehicles alike: one id space, so a mixed selection copies as one.
  const both = { has: (x) => index.has(x) || vindex.has(x) };
  const all = idList(op.ids, at(path, 'ids'), both, 'object or vehicle');
  const ids = all.filter((x) => index.has(x));
  const vids = all.filter((x) => vindex.has(x));
  const originals = ids.map((oid) => d.scene.objects[/** @type {number} */ (index.get(oid))]);
  const vehicles = vids.map((vid) => d.scene.vehicles[/** @type {number} */ (vindex.get(vid))]);
  // By default the copies sit beside the originals along +X, clear of them by 0.1 m, so a
  // duplicate never starts overlapping what it was copied from.
  let offset;
  if (op.offset !== undefined) offset = vec3(op.offset, at(path, 'offset'));
  else {
    const b = /** @type {{ min: Vec3, max: Vec3 }} */ (sceneBounds({ objects: originals, vehicles }));
    offset = [b.max[0] - b.min[0] + 0.1, 0, 0];
  }
  const shift = (p) => [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
  let vehicleCopies = [];
  if (vehicles.length) {
    vehicleCopies = opAddVehicles(d, vehicles.map(({ id: _id, ...rest }) => ({ ...rest, position: shift(rest.position) })), at(path, 'ids')).ids;
  }
  if (!originals.length) return { ids: [], joints: [], vehicles: vehicleCopies };
  const parts = originals.map((o) => {
    const { id: _id, ...rest } = o;
    return { ...rest, position: shift(o.position) };
  });
  const { ids: copies } = opAdd(d, parts, at(path, 'ids'));
  const copyOf = new Map(ids.map((oid, i) => [oid, copies[i]]));
  const inner = d.scene.joints.filter((j) => copyOf.has(j.a) && copyOf.has(j.b));
  let joints = [];
  if (inner.length) {
    const made = opAddJoints(d, inner.map((j) => ({
      type: j.type, a: copyOf.get(j.a), b: copyOf.get(j.b), axis: j.axis, length: j.length,
      anchor: [j.anchor[0] + offset[0], j.anchor[1] + offset[1], j.anchor[2] + offset[2]],
    })), at(path, 'ids'));
    joints = made.ids;
  }
  return { ids: copies, joints, ...(vehicles.length ? { vehicles: vehicleCopies } : {}) };
}

/** @param {Draft} d */
function opAddVehicles(d, list, path) {
  if (!Array.isArray(list) || list.length === 0) invalid(path, 'expected a non-empty array of vehicles');
  const existing = d.scene.vehicles;
  if (existing.length + list.length > LIMITS.maxVehicles) {
    throw new SandboxError('limit', `${existing.length} + ${list.length} vehicles; a scene holds at most ${LIMITS.maxVehicles}`, path);
  }
  const index = indexOf(existing), objects = indexOf(d.scene.objects);
  const fresh = new Set();
  const created = list.map((raw, i) => {
    const p = at(path, i);
    const f = vehicleFields(raw, p);
    let vid = f.id;
    if (vid !== undefined && (index.has(vid) || fresh.has(vid) || objects.has(vid))) invalid(at(p, 'id'), `id '${vid}' is already used`);
    if (vid === undefined) vid = d.vehicleId(index, fresh);
    fresh.add(vid);
    return completeVehicle(f, vid, idNumber(vid, 'v') || existing.length + i + 1, groundHeight(d.scene.ground));
  });
  d.set({ vehicles: existing.concat(created) });
  d.flags.vehicles = true;
  return { ids: created.map((v) => v.id) };
}

/** @param {Draft} d */
function opUpdateVehicles(d, op, path) {
  const index = indexOf(d.scene.vehicles);
  const ids = idList(op.ids, at(path, 'ids'), index, 'vehicle');
  if (isPlainObject(op.patch) && 'id' in op.patch) invalid(at(at(path, 'patch'), 'id'), 'a vehicle\'s id cannot change');
  const patch = vehicleFields(op.patch, at(path, 'patch'), { allowId: false });
  const vehicles = d.scene.vehicles.slice();
  for (const vid of ids) {
    const i = /** @type {number} */ (index.get(vid));
    vehicles[i] = completeVehicle({ ...vehicles[i], ...patch }, vid, 1, 0);
  }
  d.set({ vehicles });
  d.flags.vehicles = true;
  return { ids };
}

/** @param {Draft} d */
function opRemoveVehicles(d, op, path) {
  const ids = idList(op.ids, at(path, 'ids'), indexOf(d.scene.vehicles), 'vehicle');
  const gone = new Set(ids);
  d.set({ vehicles: d.scene.vehicles.filter((v) => !gone.has(v.id)) });
  d.flags.vehicles = true;
  return { ids };
}

/** @param {Draft} d */
function opAddJoints(d, list, path) {
  if (!Array.isArray(list) || list.length === 0) invalid(path, 'expected a non-empty array of joints');
  const existing = d.scene.joints;
  if (existing.length + list.length > LIMITS.maxJoints) {
    throw new SandboxError('limit', `${existing.length} + ${list.length} joints; a scene holds at most ${LIMITS.maxJoints}`, path);
  }
  const index = indexOf(existing);
  const objIndex = indexOf(d.scene.objects);
  const objects = d.scene.objects;
  const lookup = (s) => { const i = objIndex.get(s); return i === undefined ? undefined : objects[i]; };
  const fresh = new Set();
  const created = list.map((raw, i) => {
    const p = at(path, i);
    let jid;
    if (isPlainObject(raw) && raw.id !== undefined) {
      jid = checkId(raw.id, at(p, 'id'));
      if (index.has(jid) || fresh.has(jid)) invalid(at(p, 'id'), `id '${jid}' is already used`);
    } else jid = d.jointId(index, fresh);
    fresh.add(jid);
    return completeJoint(raw, p, jid, lookup);
  });
  d.set({ joints: existing.concat(created) });
  d.flags.joints = true;
  return { ids: created.map((j) => j.id) };
}

/** @param {Draft} d */
function opRemoveJoints(d, op, path) {
  const ids = idList(op.ids, at(path, 'ids'), indexOf(d.scene.joints), 'joint');
  const gone = new Set(ids);
  d.set({ joints: d.scene.joints.filter((j) => !gone.has(j.id)) });
  d.flags.joints = true;
  return { ids };
}

/** @param {Draft} d */
function opGenerate(d, op, path) {
  if (typeof op.generator !== 'string' || !Object.hasOwn(GENERATORS, op.generator)) {
    invalid(at(path, 'generator'), `unknown generator (known: ${Object.keys(GENERATORS).join(', ')})`);
  }
  const ground = d.scene.ground;
  const base = op.at !== undefined ? vec3(op.at, at(path, 'at')) : [0, ground.kind === 'plane' ? ground.y : 0, 0];
  const g = generate(op.generator, op.params, at(path, 'params'));
  const shifted = g.objects.map((o) => ({
    ...o, position: [o.position[0] + base[0], o.position[1] + base[1], o.position[2] + base[2]],
  }));
  const { ids } = opAdd(d, shifted, at(path, 'params'));
  let joints = [];
  if (g.joints.length) {
    const ref = (s) => ids[Number(s.slice(1))];
    const made = opAddJoints(d, g.joints.map((j) => ({
      ...j, a: ref(j.a), b: ref(j.b),
      ...(j.anchor ? { anchor: [j.anchor[0] + base[0], j.anchor[1] + base[1], j.anchor[2] + base[2]] } : {}),
    })), at(path, 'params'));
    joints = made.ids;
  }
  return { ids, joints };
}

/**
 * Runs one op on the draft. `path` prefixes every error path ('' for apply, 'ops[3]' for
 * applyAll) so a refusal names the field in the caller's own input.
 * @param {Draft} d @param {unknown} op @param {string} path
 */
function runOp(d, op, path) {
  if (!isPlainObject(op)) invalid(path || 'op', 'expected an op object { op: ... }');
  const kind = oneOf(op.op, at(path, 'op'), OP_NAMES);
  record(op, path, ['op', ...OP_FIELDS[kind]]);
  if (kind !== 'setCamera') d.undoable = true;
  switch (kind) {
    case 'add': return opAdd(d, op.objects, at(path, 'objects'));
    case 'update': return opUpdate(d, op, path);
    case 'transform': return opTransform(d, op, path);
    case 'remove': return opRemove(d, op, path);
    case 'duplicate': return opDuplicate(d, op, path);
    case 'addJoints': return opAddJoints(d, op.joints, at(path, 'joints'));
    case 'removeJoints': return opRemoveJoints(d, op, path);
    case 'generate': return opGenerate(d, op, path);
    case 'setWorld':
      d.set({ world: { ...d.scene.world, ...worldFields(op.patch, at(path, 'patch')) } }); d.flags.world = true; return {};
    case 'setGround':
      d.set({ ground: { ...d.scene.ground, ...groundFields(op.patch, at(path, 'patch')) } }); d.flags.ground = true; return {};
    case 'setCamera':
      d.set({ camera: { ...d.scene.camera, ...cameraFields(op.camera, at(path, 'camera')) } }); d.flags.camera = true; return {};
    case 'rename': d.set({ name: str(op.name, at(path, 'name')) }); d.flags.name = true; return {};
    case 'clear': d.set({ objects: [], joints: [], vehicles: [] }); d.flags.reset = true; return {};
    case 'addVehicles': return opAddVehicles(d, op.vehicles, at(path, 'vehicles'));
    case 'updateVehicles': return opUpdateVehicles(d, op, path);
    case 'removeVehicles': return opRemoveVehicles(d, op, path);
    case 'load': {
      const s = validateScene(op.scene, at(path, 'scene'));
      d.scene = s;
      d.flags.reset = true;
      for (const o of s.objects) d.nextObject = Math.max(d.nextObject, idNumber(o.id, 'o') + 1);
      for (const j of s.joints) d.nextJoint = Math.max(d.nextJoint, idNumber(j.id, 'j') + 1);
      for (const v of s.vehicles) d.nextVehicle = Math.max(d.nextVehicle, idNumber(v.id, 'v') + 1);
      return {};
    }
  }
  return {};
}

/** Which touched ids were added, updated or removed going from one scene to another. */
function classify(from, to, touched) {
  const fi = indexOf(from.objects), ti = indexOf(to.objects);
  /** @type {string[]} */ const added = [];
  /** @type {string[]} */ const updated = [];
  /** @type {string[]} */ const removed = [];
  for (const oid of touched) {
    const inF = fi.has(oid), inT = ti.has(oid);
    if (inF && inT) updated.push(oid); else if (inT) added.push(oid); else if (inF) removed.push(oid);
  }
  return { added, updated, removed };
}

export class SceneDoc {
  /** @param {SandboxScene} [scene] */
  constructor(scene = emptyScene()) {
    /** @type {SandboxScene} */
    this._scene = freezeScene(validateScene(scene));
    this._revision = 0;
    this._nextObject = 1;
    this._nextJoint = 1;
    this._nextVehicle = 1;
    this._bumpCounters(this._scene);
    /** @type {Step[]} */ this._undo = [];
    /** @type {Step[]} */ this._redo = [];
    /** @type {Set<(c: SandboxChange) => void>} */ this._listeners = new Set();
  }

  /** The current scene. Treat as read-only: never mutate it; it is replaced, not edited, by an op. */
  get scene() { return this._scene; }
  /** Increases by one on every change (apply, undo, redo). */
  get revision() { return this._revision; }
  /** @param {string} oid @returns {SandboxObject | undefined} */
  object(oid) { const i = indexOf(this._scene.objects).get(oid); return i === undefined ? undefined : this._scene.objects[i]; }
  /** @param {string} jid @returns {SandboxJoint | undefined} */
  joint(jid) { const i = indexOf(this._scene.joints).get(jid); return i === undefined ? undefined : this._scene.joints[i]; }
  /** @param {string} vid @returns {SandboxVehicle | undefined} */
  vehicle(vid) { const i = indexOf(this._scene.vehicles).get(vid); return i === undefined ? undefined : this._scene.vehicles[i]; }

  /** Apply one op as one undo step labelled `label ?? op.op`. Throws SandboxError and changes nothing when refused. */
  apply(op, label) {
    const fallback = isPlainObject(op) && typeof op.op === 'string' ? op.op : 'edit';
    return this._commit([op], label ?? fallback, false)[0];
  }

  /** Apply several ops as one undo step, all or nothing. @returns {object[]} */
  applyAll(ops, label) {
    if (!Array.isArray(ops)) invalid('ops', 'expected an array of ops');
    if (ops.length > LIMITS.maxOpsPerCall) throw new SandboxError('limit', `${ops.length} ops; at most ${LIMITS.maxOpsPerCall} in one call`, 'ops');
    if (ops.length === 0) return [];
    const fallback = ops.length === 1 && isPlainObject(ops[0]) ? String(ops[0].op) : `${ops.length} edits`;
    return this._commit(ops, label ?? fallback, true);
  }

  _commit(ops, label, batch) {
    if (typeof label !== 'string') label = String(label);
    const before = this._scene;
    const d = new Draft(before, this._nextObject, this._nextJoint, this._nextVehicle);
    const results = ops.map((op, i) => runOp(d, op, batch ? `ops[${i}]` : ''));
    const after = freezeScene(d.scene === before ? { ...before } : d.scene);
    this._scene = after;
    this._nextObject = d.nextObject;
    this._nextJoint = d.nextJoint;
    this._nextVehicle = d.nextVehicle;
    if (d.undoable) {
      this._undo.push({ label, before, after, touched: d.touched, flags: d.flags });
      if (this._undo.length > MAX_UNDO) this._undo.shift();
      this._redo.length = 0;
    }
    this._emit(before, after, d.touched, d.flags);
    return results;
  }

  /** @returns {boolean} false when there is nothing to undo */
  undo() {
    const step = this._undo.pop();
    if (!step) return false;
    this._redo.push(step);
    this._restore(step.before, step.touched, step.flags);
    return true;
  }

  /** @returns {boolean} false when there is nothing to redo */
  redo() {
    const step = this._redo.pop();
    if (!step) return false;
    this._undo.push(step);
    this._restore(step.after, step.touched, step.flags);
    return true;
  }

  /** Moves to a stored scene, keeping the current camera: the camera is a view, not an edit. */
  _restore(target, touched, flags) {
    const from = this._scene;
    const to = target.camera === from.camera ? target : freezeScene({ ...target, camera: from.camera });
    this._scene = to;
    this._emit(from, to, touched, { ...flags, camera: false });
  }

  get canUndo() { return this._undo.length > 0; }
  get canRedo() { return this._redo.length > 0; }
  /** Labels for the UI: `undo` newest last (the next undo is its last entry), `redo` likewise (the next redo is its last entry). */
  get history() { return { undo: this._undo.map((s) => s.label), redo: this._redo.map((s) => s.label) }; }

  /** @param {(c: SandboxChange) => void} fn @returns {() => void} unsubscribe */
  subscribe(fn) {
    this._listeners.add(fn);
    return () => { this._listeners.delete(fn); };
  }

  _emit(from, to, touched, flags) {
    this._revision++;
    const { added, updated, removed } = flags.reset ? { added: [], updated: [], removed: [] } : classify(from, to, touched);
    /** @type {SandboxChange} */
    const change = { revision: this._revision, reset: flags.reset, added, updated, removed, joints: flags.joints || flags.reset,
      vehicles: Boolean(flags.vehicles) || flags.reset, world: flags.world, ground: flags.ground, camera: flags.camera, name: flags.name };
    // A listener that throws must not stop the others or undo the change, which is already made.
    for (const fn of [...this._listeners]) {
      try { fn(change); } catch (e) { console.error('sandbox: a scene listener failed', e); }
    }
  }

  _bumpCounters(s) {
    for (const o of s.objects) this._nextObject = Math.max(this._nextObject, idNumber(o.id, 'o') + 1);
    for (const j of s.joints) this._nextJoint = Math.max(this._nextJoint, idNumber(j.id, 'j') + 1);
    for (const v of s.vehicles) this._nextVehicle = Math.max(this._nextVehicle, idNumber(v.id, 'v') + 1);
  }

  /** @returns {SandboxScene} a deep, unfrozen, JSON-serialisable copy */
  toJSON() { return structuredClone(this._scene); }
}

/** Body mass of an object from its shape and density (kg). */
export function objectMass(object) {
  const s = object.shape;
  let volume;
  if (s.type === 'box') volume = 8 * s.half[0] * s.half[1] * s.half[2];
  else if (s.type === 'sphere') volume = (4 / 3) * Math.PI * s.radius ** 3;
  else volume = Math.PI * s.radius ** 2 * 2 * s.halfLen + (4 / 3) * Math.PI * s.radius ** 3;
  return volume * object.density;
}

/**
 * World-space axis-aligned bounds of one object, rotation included.
 * @param {Pick<SandboxObject, 'position' | 'rotation' | 'shape'>} o
 * @returns {{ min: Vec3, max: Vec3 }}
 */
export function objectAabb(o) {
  const [x, y, z, w] = o.rotation ?? [0, 0, 0, 1];
  // Rows of the rotation matrix.
  const m = [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
  const s = o.shape;
  /** @type {Vec3} */
  const e = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    if (s.type === 'box') e[i] = Math.abs(m[i][0]) * s.half[0] + Math.abs(m[i][1]) * s.half[1] + Math.abs(m[i][2]) * s.half[2];
    else if (s.type === 'sphere') e[i] = s.radius;
    else e[i] = Math.abs(m[i][1]) * s.halfLen + s.radius;  // capsule along local Y
  }
  const p = o.position;
  return { min: [p[0] - e[0], p[1] - e[1], p[2] - e[2]], max: [p[0] + e[0], p[1] + e[1], p[2] + e[2]] };
}

/**
 * Axis-aligned bounds of the scene's objects and vehicles (their undeformed boxes), or null
 * when it has neither.
 * @param {{ objects: readonly Pick<SandboxObject, 'position' | 'rotation' | 'shape'>[],
 *   vehicles?: readonly Pick<SandboxVehicle, 'position' | 'yaw' | 'model'>[] }} scene
 * @returns {{ min: Vec3, max: Vec3 } | null}
 */
export function sceneBounds(scene) {
  const vehicles = scene.vehicles ?? [];
  if (!scene.objects.length && !vehicles.length) return null;
  /** @type {Vec3} */ const min = [Infinity, Infinity, Infinity];
  /** @type {Vec3} */ const max = [-Infinity, -Infinity, -Infinity];
  const grow = (b) => {
    for (let i = 0; i < 3; i++) { if (b.min[i] < min[i]) min[i] = b.min[i]; if (b.max[i] > max[i]) max[i] = b.max[i]; }
  };
  for (const o of scene.objects) grow(objectAabb(o));
  for (const v of vehicles) grow(vehicleAabb(v));
  return { min, max };
}
