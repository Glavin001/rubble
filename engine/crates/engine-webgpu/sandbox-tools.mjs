// @ts-check
// The sandbox's tool list: one definition used by WebMCP (sandbox-agent.mjs), by
// `window.sandbox.call` and by the page's own UI, so a person and an agent change the scene
// the same way, through `doc.apply`.
//
// Every tool validates its input against its own inputSchema (browsers do not, and the
// polyfill leaves it to the page), refuses unknown fields, and never throws: success is
// `{ ok: true, ... }`, failure `{ ok: false, error: { code, message, path? } }`. Results are
// compact (ids and counts) unless the caller asks for records.

import { SandboxError, LIMITS, GENERATORS, OP_NAMES, objectMass, sceneBounds } from './sandbox-doc.mjs';
import { vehicleTools } from './sandbox-tools-vehicles.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {import('./sandbox-doc.mjs').SandboxObject} SandboxObject */
/**
 * @typedef {{ name: string, title: string, description: string, inputSchema: object,
 *   annotations: { readOnlyHint: boolean }, execute: (input: object) => Promise<object> }} SandboxTool
 * @typedef {{ code: string, message: string, path?: string }} ToolError
 */

export const TOOL_NAME_RE = /^[A-Za-z0-9_.-]{1,128}$/;
const ERROR_CODES = ['invalid', 'notFound', 'limit', 'unavailable'];

// ------------------------------------------------------------------ schema validation

const at = (path, key) => (typeof key === 'number' ? `${path}[${key}]` : path ? `${path}.${key}` : key);

function typeOk(type, v) {
  switch (type) {
    case 'object': return typeof v === 'object' && v !== null && !Array.isArray(v);
    case 'array': return Array.isArray(v);
    case 'string': return typeof v === 'string';
    case 'number': return typeof v === 'number' && Number.isFinite(v);
    case 'integer': return Number.isInteger(v);
    case 'boolean': return typeof v === 'boolean';
    case 'null': return v === null;
    default: return true;
  }
}

/**
 * Checks `value` against the subset of JSON Schema the tools use: type (one or a list), enum,
 * minimum / maximum, minLength / maxLength, items, minItems / maxItems, properties, required,
 * additionalProperties (false or a schema). Returns the first problem, or null.
 * @param {any} schema @param {unknown} value @param {string} [path]
 * @returns {ToolError | null}
 */
export function checkSchema(schema, value, path = '') {
  const fail = (message) => ({ code: 'invalid', message, path });
  if (schema.type !== undefined) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type];
    if (!types.some((t) => typeOk(t, value))) {
      const finite = types.includes('number') && typeof value === 'number' ? 'a finite ' : '';
      return fail(`expected ${finite}${types.join(' or ')}`);
    }
  }
  if (schema.enum && !schema.enum.includes(value)) return fail(`expected one of ${schema.enum.map((e) => JSON.stringify(e)).join(', ')}`);
  if (typeof value === 'number') {
    if (schema.minimum !== undefined && value < schema.minimum) return fail(`must be at least ${schema.minimum}`);
    if (schema.maximum !== undefined && value > schema.maximum) return fail(`must be at most ${schema.maximum}`);
  }
  if (typeof value === 'string') {
    if (schema.minLength !== undefined && value.length < schema.minLength) return fail(`must have at least ${schema.minLength} characters`);
    if (schema.maxLength !== undefined && value.length > schema.maxLength) return fail(`must have at most ${schema.maxLength} characters`);
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) return fail(`must have at least ${schema.minItems} items`);
    if (schema.maxItems !== undefined && value.length > schema.maxItems) return fail(`must have at most ${schema.maxItems} items`);
    if (schema.items) {
      for (let i = 0; i < value.length; i++) {
        const e = checkSchema(schema.items, value[i], at(path, i));
        if (e) return e;
      }
    }
  }
  if (typeOk('object', value)) {
    const v = /** @type {Record<string, unknown>} */ (value);
    const props = schema.properties ?? {};
    for (const k of schema.required ?? []) if (v[k] === undefined) return { code: 'invalid', message: 'required', path: at(path, k) };
    for (const k of Object.keys(v)) {
      if (Object.hasOwn(props, k)) {
        if (v[k] === undefined) continue;
        const e = checkSchema(props[k], v[k], at(path, k));
        if (e) return e;
      } else if (schema.additionalProperties === false) {
        const allowed = Object.keys(props);
        return { code: 'invalid', message: `unknown field${allowed.length ? ` (allowed: ${allowed.join(', ')})` : ' (this tool takes no input)'}`, path: at(path, k) };
      } else if (typeof schema.additionalProperties === 'object') {
        const e = checkSchema(schema.additionalProperties, v[k], at(path, k));
        if (e) return e;
      }
    }
  }
  return null;
}

/** A failure result from anything thrown: a SandboxError keeps its code and path, the rest is 'error'. */
export function errorResult(e) {
  const err = /** @type {any} */ (e);
  if (err instanceof SandboxError || (err && ERROR_CODES.includes(err.code) && typeof err.message === 'string')) {
    /** @type {ToolError} */
    const out = { code: err.code, message: err.detail ?? err.message };
    if (err.path) out.path = err.path;
    return { ok: false, error: out };
  }
  return { ok: false, error: { code: 'error', message: String(err?.message ?? err) } };
}

// ------------------------------------------------------------------ schema pieces

const obj = (properties, required = [], description) => ({
  type: 'object', ...(description ? { description } : {}), properties, required, additionalProperties: false,
});
const num = (description, extra = {}) => ({ type: 'number', description, ...extra });
const int = (description, extra = {}) => ({ type: 'integer', description, ...extra });
const str = (description, extra = {}) => ({ type: 'string', description, ...extra });
const bool = (description) => ({ type: 'boolean', description });
const vec3 = (description) => ({ type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3, description });
/** @param {string} description @param {number} [maxItems] */
const ids = (description, maxItems = LIMITS.maxObjects) => ({ type: 'array', items: { type: 'string' }, minItems: 1, maxItems, description });

const SHAPE = obj({
  type: str('Shape kind.', { enum: ['box', 'sphere', 'capsule'] }),
  half: vec3('Box only: half extents [x, y, z] in metres (a 1 m cube is [0.5, 0.5, 0.5]); each 0.001..1000.'),
  radius: num('Sphere and capsule: radius in metres, 0.001..1000.'),
  halfLen: num('Capsule only: half length of the straight segment along the local Y axis, metres, 0..1000 (total height is 2·halfLen + 2·radius).'),
}, ['type'], 'The collision shape, centred on the object position. Box: { type: "box", half }. Sphere: { type: "sphere", radius }. Capsule: { type: "capsule", radius, halfLen } (along local Y).');

const OBJECT_PROPS = {
  name: str('Display name (default "<shape> <n>").', { maxLength: 200 }),
  type: str('Body type: dynamic moves under gravity and contact; static never moves; kinematic moves only by its velocity. Default dynamic.', { enum: ['dynamic', 'static', 'kinematic'] }),
  position: vec3('Centre in world space [x, y, z], metres, Y up. Default [0, 0, 0]. The ground plane is at y = 0 by default, so a resting 1 m cube has y = 0.5.'),
  rotation: { type: 'array', items: { type: 'number' }, minItems: 4, maxItems: 4, description: 'Orientation quaternion [x, y, z, w] (normalised on the way in). Default [0, 0, 0, 1] (no rotation).' },
  linearVelocity: vec3('Initial velocity [x, y, z] in m/s. Default [0, 0, 0].'),
  angularVelocity: vec3('Initial angular velocity [x, y, z] in rad/s. Default [0, 0, 0].'),
  shape: SHAPE,
  density: num('Density in kg/m³ (> 0, default 1000, water). Mass = density × volume.', { minimum: 0 }),
  friction: num('Friction coefficient, 0..10 (default 0.6).', { minimum: 0, maximum: 10 }),
  restitution: num('Bounciness, 0 (none, default) to 1.', { minimum: 0, maximum: 1 }),
  color: str("Colour '#rrggbb' (default from a palette)."),
};
const NEW_OBJECT = obj({ id: str('Optional id to give the object (1-64 letters, digits, _ . : -); assigned as "o<n>" when absent.'), ...OBJECT_PROPS }, ['shape']);
const PATCH = obj(OBJECT_PROPS, [], 'Fields to set on every listed object; fields not given stay as they are. A shape replaces the whole shape.');

const JOINT = obj({
  id: str('Optional joint id; assigned as "j<n>" when absent.'),
  type: str('spherical: a ball joint (free rotation about the anchor). revolute: a hinge about `axis`. weld: no relative motion. distance: keeps the anchor points `length` apart. prismatic: slides along `axis`.', { enum: ['revolute', 'spherical', 'weld', 'distance', 'prismatic'] }),
  a: str('Id of the first object.'),
  b: str('Id of the second object (different from a).'),
  anchor: vec3('World-space point where the joint is built, metres (default: midpoint of the two objects\' centres).'),
  axis: vec3('World-space axis for revolute and prismatic joints (default [0, 0, 1]); normalised.'),
  length: { type: ['number', 'null'], minimum: 0, description: 'Distance joints only: rest length in metres (default: the current distance between the objects\' centres).' },
}, ['type', 'a', 'b']);

const GROUND = obj({
  kind: str('plane: an infinite static floor; none: no floor (objects fall forever).', { enum: ['plane', 'none'] }),
  y: num('Height of the floor, metres (default 0).'),
  friction: num('Floor friction, 0..10 (default 0.6).', { minimum: 0, maximum: 10 }),
}, [], 'The ground.');

// ------------------------------------------------------------------ helpers

/** Scene summary: what an agent needs to orient itself, without the object records. */
function summary(doc) {
  const s = doc.scene;
  const byType = { dynamic: 0, static: 0, kinematic: 0 };
  const byShape = { box: 0, sphere: 0, capsule: 0 };
  let mass = 0;
  for (const o of s.objects) {
    byType[o.type]++;
    byShape[o.shape.type]++;
    if (o.type === 'dynamic') mass += objectMass(o);
  }
  const jointsByType = {};
  for (const j of s.joints) jointsByType[j.type] = (jointsByType[j.type] ?? 0) + 1;
  const vehiclesByModel = {};
  for (const v of s.vehicles) vehiclesByModel[v.model] = (vehiclesByModel[v.model] ?? 0) + 1;
  return {
    name: s.name, revision: doc.revision,
    counts: { objects: s.objects.length, joints: s.joints.length, vehicles: s.vehicles.length, ...byType, byShape, jointsByType, vehiclesByModel },
    dynamicMassKg: mass, bounds: sceneBounds(s), world: s.world, ground: s.ground, camera: s.camera,
    limits: LIMITS,
  };
}

/** Refuses ids the document does not have, naming the first one. */
function requireObjects(doc, list, path = 'ids') {
  list.forEach((id, i) => {
    if (!doc.object(id)) throw new SandboxError('notFound', `no object '${id}'`, `${path}[${i}]`);
  });
}

/** The same for the view tools, which take objects and vehicles alike. */
function requireItems(doc, list, path = 'ids') {
  list.forEach((id, i) => {
    if (!doc.object(id) && !doc.vehicle(id)) throw new SandboxError('notFound', `no object or vehicle '${id}'`, `${path}[${i}]`);
  });
}

function copy(v) { return v === undefined ? undefined : JSON.parse(JSON.stringify(v)); }

/**
 * @param {{ doc: SceneDoc, sim: any, view: any }} app
 * @returns {SandboxTool[]}
 */
export function createTools(app) {
  const { doc } = app;

  /** Run tools need physics; answer 'unavailable' with the reason where it cannot run. */
  async function needSim() {
    if (!app.sim) throw new SandboxError('unavailable', 'no physics on this page');
    const a = await app.sim.availability();
    if (!a.ok) throw new SandboxError('unavailable', a.reason || 'physics is unavailable here');
    return app.sim;
  }
  function needView() {
    if (!app.view) throw new SandboxError('unavailable', 'no viewport on this page');
    return app.view;
  }
  const simInfo = () => (app.sim ? { state: app.sim.state, stats: app.sim.stats() } : { state: 'edit', stats: null });

  /**
   * @param {{ name: string, title: string, description: string, inputSchema: object, readOnly: boolean,
   *   run: (input: any) => any }} spec
   * @returns {SandboxTool}
   */
  const define = (spec) => ({
    name: spec.name,
    title: spec.title,
    description: spec.description,
    inputSchema: spec.inputSchema,
    annotations: { readOnlyHint: spec.readOnly },
    async execute(input) {
      try {
        const v = input === undefined || input === null ? {} : input;
        const bad = checkSchema(spec.inputSchema, v);
        if (bad) return { ok: false, error: bad.path ? bad : { code: bad.code, message: bad.message } };
        return { ok: true, ...(await spec.run(v)) };
      } catch (e) {
        return errorResult(e);
      }
    },
  });

  return [
    ...readTools(doc, app, define, simInfo),
    ...editTools(doc, define),
    ...vehicleTools({ doc, app, define, needSim, schema: { obj, num, int, str, bool, vec3, ids } }),
    ...runTools(app, define, needSim, simInfo),
    ...viewTools(doc, define, needView),
  ];
}

// ------------------------------------------------------------------ read

function readTools(doc, app, define, simInfo) {
  return [
    define({
      name: 'sandbox_get_scene', title: 'Get the scene', readOnly: true,
      description: 'Describes the scene being edited. By default a summary: name, revision (increases on every edit), counts of objects by body type and shape, joints and vehicles (by model), total dynamic mass of the objects (kg), axis-aligned bounds { min, max } of all objects and vehicles (null when empty), world gravity (m/s²), ground, camera and the scene limits. With include: "objects" it also returns a page of full object records (offset, limit ≤ 500) and the total; with include: "joints", a page of joints; with include: "vehicles", a page of vehicle records (sandbox_get_vehicles adds their live state). Units: metres, kilograms, seconds, Y up.',
      inputSchema: obj({
        include: str('"summary" (default), "objects", "joints" or "vehicles".', { enum: ['summary', 'objects', 'joints', 'vehicles'] }),
        offset: int('First record of the page (default 0).', { minimum: 0 }),
        limit: int('Records per page, 1..500 (default 100).', { minimum: 1, maximum: 500 }),
      }),
      run: ({ include = 'summary', offset = 0, limit = 100 }) => {
        const out = summary(doc);
        if (include === 'summary') return out;
        const list = include === 'objects' ? doc.scene.objects : include === 'joints' ? doc.scene.joints : doc.scene.vehicles;
        return { ...out, offset, total: list.length, [include]: copy(list.slice(offset, offset + limit)) };
      },
    }),
    define({
      name: 'sandbox_get_objects', title: 'Get objects', readOnly: true,
      description: 'Full records of the given objects: id, name, type, position, rotation [x, y, z, w], velocities, shape, density, friction, restitution, colour, plus massKg. These are the edited (document) values; while the simulation runs use sandbox_read_bodies for live poses. Ids not in the scene are listed in `missing`. At most 500 ids per call.',
      inputSchema: obj({ ids: ids('Object ids, e.g. ["o1", "o2"].', 500) }, ['ids']),
      run: ({ ids: list }) => {
        const objects = [], missing = [];
        for (const id of list) {
          const o = doc.object(id);
          if (o) objects.push({ ...copy(o), massKg: objectMass(o) }); else missing.push(id);
        }
        return { objects, missing };
      },
    }),
    define({
      name: 'sandbox_find_objects', title: 'Find objects', readOnly: true,
      description: 'Ids of the objects matching every filter given (no filter: all objects), in scene order. Filters: nameContains (case-insensitive substring), type (dynamic / static / kinematic), shape (box / sphere / capsule), region (objects whose centre lies inside the box { min: [x, y, z], max: [x, y, z] }). Returns { ids, total, truncated }; at most `limit` ids (default 1000, up to 20000).',
      inputSchema: obj({
        nameContains: str('Substring of the name, any case.'),
        type: str('Body type.', { enum: ['dynamic', 'static', 'kinematic'] }),
        shape: str('Shape kind.', { enum: ['box', 'sphere', 'capsule'] }),
        region: obj({ min: vec3('Lower corner [x, y, z], metres.'), max: vec3('Upper corner [x, y, z], metres.') }, ['min', 'max'], 'Axis-aligned box the centre must be in.'),
        limit: int('Most ids returned, 1..20000 (default 1000).', { minimum: 1, maximum: LIMITS.maxObjects }),
      }),
      run: ({ nameContains, type, shape, region, limit = 1000 }) => {
        const needle = nameContains?.toLowerCase();
        const found = [];
        let total = 0;
        for (const o of doc.scene.objects) {
          if (needle !== undefined && !o.name.toLowerCase().includes(needle)) continue;
          if (type && o.type !== type) continue;
          if (shape && o.shape.type !== shape) continue;
          if (region && !o.position.every((c, i) => c >= region.min[i] && c <= region.max[i])) continue;
          total++;
          if (found.length < limit) found.push(o.id);
        }
        return { ids: found, total, truncated: total > found.length };
      },
    }),
    define({
      name: 'sandbox_list_generators', title: 'List generators', readOnly: true,
      description: 'The layout generators sandbox_generate can run (stack, wall, pyramid, grid, pile, chain), each with a title, description and its parameters (type, default, minimum, maximum, allowed values). Generators make resting, non-overlapping layouts standing on the ground; one call can make up to 20000 objects.',
      inputSchema: obj({}),
      run: () => ({ generators: copy(GENERATORS) }),
    }),
    define({
      name: 'sandbox_get_state', title: 'Get the simulation state', readOnly: true,
      description: 'The simulation state: "edit" (no physics running; the scene shows the edited poses), "playing" or "paused"; stats { steps, bodies, awake, lastStepMs, simulatedSeconds }; and physics { ok, reason }: whether physics can run in this browser (it needs WebGPU) and why not. Editing works either way.',
      inputSchema: obj({}),
      run: async () => {
        const physics = app.sim ? await app.sim.availability() : { ok: false, reason: 'no physics on this page' };
        return { ...simInfo(), physics };
      },
    }),
    define({
      name: 'sandbox_read_bodies', title: 'Read live bodies', readOnly: true,
      description: 'Live state of objects from the simulation: [{ id, position, rotation [x, y, z, w], linearVelocity (m/s), angularVelocity (rad/s), awake }]. In "edit" state it answers from the scene document. At most 1000 ids per call.',
      inputSchema: obj({ ids: ids('Object ids.', 1000) }, ['ids']),
      run: async ({ ids: list }) => {
        requireObjects(doc, list);
        if (!app.sim) return { bodies: list.map((id) => { const o = doc.object(id); return { id, position: o.position, rotation: o.rotation, linearVelocity: o.linearVelocity, angularVelocity: o.angularVelocity, awake: o.type === 'dynamic' }; }) };
        return { bodies: copy(await app.sim.readStates(list)) };
      },
    }),
    define({
      name: 'sandbox_get_history', title: 'Get the undo history', readOnly: true,
      description: 'The undo and redo stacks as labels (newest last: the last undo label is what sandbox_undo reverts next), canUndo, canRedo, and the scene revision. Undo keeps 200 steps.',
      inputSchema: obj({}),
      run: () => ({ ...doc.history, canUndo: doc.canUndo, canRedo: doc.canRedo, revision: doc.revision }),
    }),
  ];
}

// ------------------------------------------------------------------ edit

function editTools(doc, define) {
  /** One doc op; the result carries the revision so a caller can tell its edit landed. */
  const apply = (op, label) => ({ ...doc.apply(op, label), revision: doc.revision });
  return [
    define({
      name: 'sandbox_add_objects', title: 'Add objects', readOnly: false,
      description: `Adds rigid bodies to the scene in one undo step (all or nothing: one bad object refuses the whole call and nothing changes). Each object needs a shape; everything else has a default (dynamic, at [0, 0, 0], no rotation, density 1000 kg/m³, friction 0.6, restitution 0). Positions are object centres in metres, Y up, ground at y = 0: rest a box of half extents h at y = h[1], a sphere of radius r at y = r. Up to ${LIMITS.maxObjects} objects in one call and in the scene. Returns { ids, count }.`,
      inputSchema: obj({ objects: { type: 'array', items: NEW_OBJECT, minItems: 1, maxItems: LIMITS.maxObjects, description: 'The objects to add.' } }, ['objects']),
      run: ({ objects }) => { const r = apply({ op: 'add', objects }); return { ...r, count: r.ids.length }; },
    }),
    define({
      name: 'sandbox_update_objects', title: 'Update objects', readOnly: false,
      description: 'Sets the same fields on every listed object (one undo step): e.g. { ids: ["o1", "o2"], patch: { color: "#ff0000", type: "static" } }. A shape in the patch replaces the whole shape. Ids cannot change. To move objects to different places use sandbox_transform_objects. Returns { ids }.',
      inputSchema: obj({ ids: ids('Objects to change.'), patch: PATCH }, ['ids', 'patch']),
      run: ({ ids: list, patch }) => apply({ op: 'update', ids: list, patch }),
    }),
    define({
      name: 'sandbox_transform_objects', title: 'Move and rotate objects', readOnly: false,
      description: 'Sets the position and/or rotation of many objects, each to its own value, in one undo step: { items: [{ id: "o1", position: [0, 0.5, 0] }, { id: "o2", rotation: [0, 0.383, 0, 0.924] }] }. Positions are centres in metres; rotations quaternions [x, y, z, w]. Returns { ids }.',
      inputSchema: obj({
        items: { type: 'array', minItems: 1, maxItems: LIMITS.maxObjects, description: 'One entry per object.',
          items: obj({ id: str('Object id.'), position: OBJECT_PROPS.position, rotation: OBJECT_PROPS.rotation }, ['id']) },
      }, ['items']),
      run: ({ items }) => apply({ op: 'transform', items }),
    }),
    define({
      name: 'sandbox_remove_objects', title: 'Remove objects', readOnly: false,
      description: 'Removes objects and every joint attached to them (one undo step). Returns { ids, joints: the removed joint ids }.',
      inputSchema: obj({ ids: ids('Objects to remove.') }, ['ids']),
      run: ({ ids: list }) => apply({ op: 'remove', ids: list }),
    }),
    define({
      name: 'sandbox_duplicate_objects', title: 'Duplicate objects', readOnly: false,
      description: 'Copies objects (and the joints between them), moved by `offset` metres. Without an offset the copies are placed beside the originals along +X, 0.1 m clear of them, so nothing starts overlapping. Returns { ids: the copies, joints: copied joint ids }.',
      inputSchema: obj({ ids: ids('Objects to copy.'), offset: vec3('Shift of the copies [x, y, z], metres.') }, ['ids']),
      run: ({ ids: list, offset }) => apply({ op: 'duplicate', ids: list, ...(offset ? { offset } : {}) }),
    }),
    define({
      name: 'sandbox_add_joints', title: 'Add joints', readOnly: false,
      description: `Joins pairs of objects (one undo step, all or nothing). Anchors and axes are in world space at the objects' current poses. Up to ${LIMITS.maxJoints} joints in a scene. Returns { ids }.`,
      inputSchema: obj({ joints: { type: 'array', items: JOINT, minItems: 1, maxItems: LIMITS.maxJoints, description: 'The joints to add.' } }, ['joints']),
      run: ({ joints }) => apply({ op: 'addJoints', joints }),
    }),
    define({
      name: 'sandbox_remove_joints', title: 'Remove joints', readOnly: false,
      description: 'Removes joints by id (one undo step). Returns { ids }.',
      inputSchema: obj({ ids: ids('Joint ids, e.g. ["j1"].', LIMITS.maxJoints) }, ['ids']),
      run: ({ ids: list }) => apply({ op: 'removeJoints', ids: list }),
    }),
    define({
      name: 'sandbox_generate', title: 'Generate a layout', readOnly: false,
      description: `Runs a layout generator and adds its objects (and joints) in one undo step. Generators: ${Object.entries(GENERATORS).map(([k, g]) => `${k} (${g.description})`).join(' ')} Parameters are listed by sandbox_list_generators; unknown ones are refused, absent ones take their defaults. The layout is centred on x = z = 0 with its bottom at the ground; \`at\` moves it (default [0, ground y, 0]). Returns { ids, joints, count }.`,
      inputSchema: obj({
        generator: str('Generator name.', { enum: Object.keys(GENERATORS) }),
        params: { type: 'object', description: 'Generator parameters, e.g. { "count": 20, "size": 0.5 } for stack.' },
        at: vec3('Where the layout\'s base centre goes [x, y, z], metres.'),
      }, ['generator']),
      run: ({ generator, params, at: where }) => {
        const r = apply({ op: 'generate', generator, ...(params ? { params } : {}), ...(where ? { at: where } : {}) }, `generate ${generator}`);
        return { ...r, count: r.ids.length };
      },
    }),
    define({
      name: 'sandbox_set_world', title: 'Set gravity and ground', readOnly: false,
      description: 'Changes gravity and/or the ground in one undo step. Gravity is [x, y, z] in m/s² (default [0, -9.81, 0]). Ground: { kind: "plane" | "none", y, friction }; fields not given stay.',
      inputSchema: obj({ gravity: vec3('Gravity [x, y, z], m/s².'), ground: GROUND }),
      run: ({ gravity, ground }) => {
        const ops = [];
        if (gravity) ops.push({ op: 'setWorld', patch: { gravity } });
        if (ground) ops.push({ op: 'setGround', patch: ground });
        if (!ops.length) throw new SandboxError('invalid', 'give gravity, ground or both', '');
        doc.applyAll(ops, 'set world');
        const s = doc.scene;
        return { world: s.world, ground: s.ground, revision: doc.revision };
      },
    }),
    define({
      name: 'sandbox_clear_scene', title: 'Clear the scene', readOnly: false,
      description: 'Removes every object, joint and vehicle (one undo step; sandbox_undo brings them back). Gravity, ground, camera and name stay.',
      inputSchema: obj({}),
      run: () => apply({ op: 'clear' }),
    }),
    define({
      name: 'sandbox_load_scene', title: 'Load a scene', readOnly: false,
      description: 'Replaces the whole scene with the given scene JSON (one undo step), the same format sandbox_get_scene pages out and the page saves: { version: 1, name, world: { gravity }, ground: { kind, y, friction }, objects: [...], joints: [...], vehicles: [...], camera: { position, target } }. Absent fields take defaults; unknown fields are refused. Returns the new counts.',
      inputSchema: obj({ scene: { type: 'object', description: 'The scene document.' } }, ['scene']),
      run: ({ scene }) => {
        apply({ op: 'load', scene }, 'load scene');
        return { name: doc.scene.name, objects: doc.scene.objects.length, joints: doc.scene.joints.length, vehicles: doc.scene.vehicles.length, revision: doc.revision };
      },
    }),
    define({
      name: 'sandbox_apply_ops', title: 'Apply raw edit ops', readOnly: false,
      description: `Applies a list of document ops as ONE undo step, all or nothing (nothing changes if any op is refused; the error path names it as ops[i]). Ops: { op: "add", objects } · { op: "update", ids, patch } · { op: "transform", items: [{ id, position?, rotation? }] } · { op: "remove", ids } · { op: "duplicate", ids (objects and/or vehicles), offset? } · { op: "addJoints", joints } · { op: "removeJoints", ids } · { op: "generate", generator, params?, at? } · { op: "setWorld", patch: { gravity } } · { op: "setGround", patch: { kind?, y?, friction? } } · { op: "setCamera", camera: { position?, target? } } · { op: "rename", name } · { op: "clear" } · { op: "load", scene } · { op: "addVehicles", vehicles } · { op: "updateVehicles", ids, patch } · { op: "removeVehicles", ids }. Field formats are as in the other tools. At most ${LIMITS.maxOpsPerCall} ops. Returns { results: one result per op }.`,
      inputSchema: obj({
        ops: { type: 'array', minItems: 1, maxItems: LIMITS.maxOpsPerCall, description: 'The ops, applied in order.',
          items: { type: 'object', properties: { op: { type: 'string', enum: OP_NAMES } }, required: ['op'] } },
        label: str('Undo label shown in the history (default: the op name or "<n> edits").', { maxLength: 200 }),
      }, ['ops']),
      run: ({ ops, label }) => ({ results: doc.applyAll(ops, label), revision: doc.revision }),
    }),
    define({
      name: 'sandbox_undo', title: 'Undo', readOnly: false,
      description: 'Reverts the last edit (camera moves are not edits). Returns { changed: false } when there is nothing to undo, and the history labels after it.',
      inputSchema: obj({}),
      run: () => ({ changed: doc.undo(), revision: doc.revision, ...doc.history }),
    }),
    define({
      name: 'sandbox_redo', title: 'Redo', readOnly: false,
      description: 'Re-applies the last undone edit. Returns { changed: false } when there is nothing to redo, and the history labels after it.',
      inputSchema: obj({}),
      run: () => ({ changed: doc.redo(), revision: doc.revision, ...doc.history }),
    }),
  ];
}

// ------------------------------------------------------------------ run

function runTools(app, define, needSim, simInfo) {
  const unavailableNote = 'Needs WebGPU: where physics cannot run the answer is { ok: false, error: { code: "unavailable", message: <why> } } and the scene can still be edited.';
  return [
    define({
      name: 'sandbox_play', title: 'Play', readOnly: false,
      description: `Builds the physics world from the scene (if not built) and runs it in real time, 60 steps of 1/60 s per second. Any edit to the scene stops the simulation and returns to "edit" (the scene document is never changed by simulating). ${unavailableNote} Returns { state, stats }.`,
      inputSchema: obj({}),
      run: async () => { const sim = await needSim(); await sim.play(); return simInfo(); },
    }),
    define({
      name: 'sandbox_pause', title: 'Pause', readOnly: false,
      description: `Pauses a running simulation, keeping the bodies where they are. ${unavailableNote} Returns { state, stats }.`,
      inputSchema: obj({}),
      run: async () => { const sim = await needSim(); sim.pause(); return simInfo(); },
    }),
    define({
      name: 'sandbox_step', title: 'Step', readOnly: false,
      description: `Takes exactly \`steps\` physics steps of 1/60 s (1..600, default 1; builds the world first if needed), waits for their results, then stays paused. Use with sandbox_read_bodies to check what happened. ${unavailableNote} Returns { state, stats } after the steps.`,
      inputSchema: obj({ steps: int('Number of 1/60 s steps, 1..600.', { minimum: 1, maximum: 600 }) }),
      run: async ({ steps = 1 }) => { const sim = await needSim(); await sim.step(steps); return simInfo(); },
    }),
    define({
      name: 'sandbox_reset', title: 'Reset', readOnly: false,
      description: `Throws the simulation away and returns to "edit": every object is shown at its edited pose again. ${unavailableNote} Returns { state, stats }.`,
      inputSchema: obj({}),
      run: async () => { const sim = await needSim(); sim.reset(); return simInfo(); },
    }),
  ];
}

// ------------------------------------------------------------------ view

function viewTools(doc, define, needView) {
  return [
    define({
      name: 'sandbox_set_camera', title: 'Set the camera', readOnly: false,
      description: 'Moves the viewport camera: position (eye) and/or target (the point looked at and orbited around), world space, metres. Saved with the scene but not an undo step. Returns { camera }.',
      inputSchema: obj({ position: vec3('Eye position [x, y, z].'), target: vec3('Point looked at [x, y, z].') }),
      run: ({ position, target }) => {
        if (!position && !target) throw new SandboxError('invalid', 'give position, target or both', '');
        const camera = { ...(position ? { position } : {}), ...(target ? { target } : {}) };
        // The camera lives in the document; the view follows the document's camera changes,
        // so this one op moves the viewport too (and works without a viewport).
        doc.apply({ op: 'setCamera', camera });
        return { camera: doc.scene.camera };
      },
    }),
    define({
      name: 'sandbox_frame_objects', title: 'Frame objects', readOnly: false,
      description: 'Points the camera so the given objects and vehicles (or the whole scene when ids is absent) fill the view. Returns { camera }.',
      inputSchema: obj({ ids: ids('Objects or vehicles to frame.') }),
      run: ({ ids: list }) => {
        const view = needView();
        if (list) requireItems(doc, list);
        view.frame(list);
        return { camera: view.getCamera() };
      },
    }),
    define({
      name: 'sandbox_select_objects', title: 'Select objects', readOnly: false,
      description: 'Sets the editor selection (highlighted in the viewport and shown in the inspector): objects and vehicles. An empty list clears it; additive: true adds to the current selection. While playing, the selected vehicle is the one the keyboard drives. Returns { selection }.',
      inputSchema: obj({ ids: { type: 'array', items: { type: 'string' }, maxItems: LIMITS.maxObjects, description: 'Objects or vehicles to select.' }, additive: bool('Add to the selection instead of replacing it.') }, ['ids']),
      run: ({ ids: list, additive = false }) => {
        const view = needView();
        requireItems(doc, list);
        view.select(list, { additive });
        return { selection: view.selection };
      },
    }),
    define({
      name: 'sandbox_screenshot', title: 'Screenshot', readOnly: true,
      description: 'A PNG of the viewport as drawn now, as a data URL ("data:image/png;base64,..."), the canvas size. Returns { dataUrl }.',
      inputSchema: obj({}),
      run: async () => ({ dataUrl: await needView().screenshot() }),
    }),
  ];
}
