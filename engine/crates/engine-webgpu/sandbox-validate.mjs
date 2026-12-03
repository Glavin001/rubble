// @ts-check
// Validation and normalisation of the sandbox's scene document (sandbox-doc.mjs re-exports
// what the contract names). Every refusal is a SandboxError with a code and the path of the
// field, so the editor and the agent tools can point at what was wrong. Unknown fields are
// errors, never ignored: a misspelt field silently dropped would build a different scene than
// the one asked for.

/** @typedef {[number, number, number]} Vec3 */
/** @typedef {[number, number, number, number]} Quat */
/**
 * @typedef {{ type: 'box', half: Vec3 } | { type: 'sphere', radius: number }
 *   | { type: 'capsule', radius: number, halfLen: number }} SandboxShape
 * @typedef {object} SandboxObject
 * @property {string} id
 * @property {string} name
 * @property {'dynamic' | 'static' | 'kinematic'} type
 * @property {Vec3} position
 * @property {Quat} rotation
 * @property {Vec3} linearVelocity
 * @property {Vec3} angularVelocity
 * @property {SandboxShape} shape
 * @property {number} density
 * @property {number} friction
 * @property {number} restitution
 * @property {string} color
 *
 * @typedef {object} SandboxJoint
 * @property {string} id
 * @property {'revolute' | 'spherical' | 'weld' | 'distance' | 'prismatic'} type
 * @property {string} a
 * @property {string} b
 * @property {Vec3} anchor
 * @property {Vec3} axis
 * @property {number | null} length
 *
 * @typedef {{ kind: 'plane' | 'none', y: number, friction: number }} SandboxGround
 * @typedef {{ position: Vec3, target: Vec3 }} SandboxCamera
 * @typedef {object} SandboxScene
 * @property {1} version
 * @property {string} name
 * @property {{ gravity: Vec3 }} world
 * @property {SandboxGround} ground
 * @property {SandboxObject[]} objects
 * @property {SandboxJoint[]} joints
 * @property {SandboxCamera} camera
 */

export const LIMITS = Object.freeze({ maxObjects: 20000, maxJoints: 4000, maxOpsPerCall: 1000 });

/** Bounds that keep a number inside what the World and the viewport handle sensibly. */
export const RANGES = Object.freeze({
  coord: 1e5,        // |position|, |anchor| (m)
  size: 1000,        // a half extent, radius or half length (m)
  minSize: 1e-3,     // smallest half extent or radius (m): smaller bodies are not simulated well
  speed: 1e4,        // |velocity component| (m/s or rad/s)
  density: 1e6,      // kg/m^3 (above osmium by far; below it nothing meaningful is lost)
  friction: 10,
  gravity: 1000,     // |gravity component| (m/s^2)
  name: 200,         // characters
});

export const OBJECT_TYPES = /** @type {const} */ (['dynamic', 'static', 'kinematic']);
export const SHAPE_TYPES = /** @type {const} */ (['box', 'sphere', 'capsule']);
export const JOINT_TYPES = /** @type {const} */ (['revolute', 'spherical', 'weld', 'distance', 'prismatic']);
export const GROUND_KINDS = /** @type {const} */ (['plane', 'none']);
export const OBJECT_FIELDS = ['id', 'name', 'type', 'position', 'rotation', 'linearVelocity', 'angularVelocity', 'shape', 'density', 'friction', 'restitution', 'color'];
export const JOINT_FIELDS = ['id', 'type', 'a', 'b', 'anchor', 'axis', 'length'];
const SCENE_FIELDS = ['version', 'name', 'world', 'ground', 'objects', 'joints', 'camera'];

/** Distinct colours that read on the dark viewport; objects without a colour take one by index. */
export const PALETTE = ['#e07a5f', '#81b29a', '#f2cc8f', '#6d9dc5', '#c08497', '#9a8c98', '#f4a261', '#90be6d'];

/** Ids the doc hands out and ids a person or agent chooses share one pattern; '#' is kept for generator references. */
const ID_RE = /^[A-Za-z0-9_.:-]{1,64}$/;
const COLOR_RE = /^#[0-9a-fA-F]{6}$/;

/** Thrown for every refused input: `code` is 'invalid' | 'notFound' | 'limit' | 'unavailable'; `path` names the field. */
export class SandboxError extends Error {
  /** @param {'invalid' | 'notFound' | 'limit' | 'unavailable'} code @param {string} message @param {string} [path] */
  constructor(code, message, path) {
    super(path ? `${path}: ${message}` : message);
    this.name = 'SandboxError';
    this.code = code;
    this.path = path ?? '';
    /** The message without the path, for results that carry the path separately. */
    this.detail = message;
  }
}

/** @param {string} path @param {string} message @returns {never} */
export function invalid(path, message) { throw new SandboxError('invalid', message, path); }

/** Joins a path and a key the way the tools print them: `objects[3].shape.half`. */
export function at(path, key) {
  if (typeof key === 'number') return `${path}[${key}]`;
  return path ? `${path}.${key}` : key;
}

/** @param {unknown} v @returns {v is Record<string, unknown>} */
export function isPlainObject(v) {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** Refuses a non-object or one with fields outside `allowed`. @returns {Record<string, unknown>} */
export function record(v, path, allowed) {
  if (!isPlainObject(v)) invalid(path, 'expected an object');
  for (const k of Object.keys(v)) {
    if (!allowed.includes(k)) invalid(at(path, k), `unknown field (allowed: ${allowed.join(', ')})`);
  }
  return v;
}

/** A finite number within [min, max]; `above` makes the lower bound exclusive. */
export function num(v, path, { min = -Infinity, max = Infinity, above = false } = {}) {
  if (v === undefined) invalid(path, 'required');
  if (typeof v !== 'number' || !Number.isFinite(v)) invalid(path, 'expected a finite number');
  if (above ? !(v > min) : v < min) invalid(path, `must be ${above ? 'greater than' : 'at least'} ${min}`);
  if (v > max) invalid(path, `must be at most ${max}`);
  return v;
}

export function int(v, path, opts = {}) {
  num(v, path, opts);
  if (!Number.isInteger(v)) invalid(path, 'expected an integer');
  return /** @type {number} */ (v);
}

/** @param {unknown} v @param {string} path @param {number} [maxLen] @returns {string} */
export function str(v, path, maxLen = RANGES.name) {
  if (typeof v !== 'string') invalid(path, 'expected a string');
  if (v.length > maxLen) invalid(path, `longer than ${maxLen} characters`);
  return v;
}

export function oneOf(v, path, values) {
  if (!values.includes(v)) invalid(path, `expected one of ${values.map((x) => JSON.stringify(x)).join(', ')}`);
  return v;
}

/** @param {unknown} v @param {string} path @param {number} [bound] @returns {Vec3} */
export function vec3(v, path, bound = RANGES.coord) {
  if (!Array.isArray(v) || v.length !== 3) invalid(path, 'expected [x, y, z]');
  return [num(v[0], at(path, 0), { min: -bound, max: bound }), num(v[1], at(path, 1), { min: -bound, max: bound }),
    num(v[2], at(path, 2), { min: -bound, max: bound })];
}

/** A unit direction; a zero vector has none. @returns {Vec3} */
export function unitVec3(v, path) {
  const [x, y, z] = vec3(v, path);
  const n = Math.hypot(x, y, z);
  if (!(n > 1e-9)) invalid(path, 'a direction cannot be zero');
  return [x / n, y / n, z / n];
}

/** A rotation, normalised on the way in so callers may pass a slightly unnormalised one. @returns {Quat} */
export function quat(v, path) {
  if (!Array.isArray(v) || v.length !== 4) invalid(path, 'expected a quaternion [x, y, z, w]');
  const q = v.map((c, i) => num(c, at(path, i), { min: -1e6, max: 1e6 }));
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(n > 1e-9)) invalid(path, 'a rotation quaternion cannot be zero');
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

export function id(v, path) {
  if (typeof v !== 'string' || !ID_RE.test(v)) invalid(path, 'expected an id: 1-64 letters, digits or _ . : -');
  return v;
}

export function color(v, path) {
  if (typeof v !== 'string' || !COLOR_RE.test(v)) invalid(path, "expected a colour '#rrggbb'");
  return v.toLowerCase();
}

const sizeOpts = { min: RANGES.minSize, max: RANGES.size };

/** @returns {SandboxShape} */
export function shape(v, path) {
  if (!isPlainObject(v)) invalid(path, 'expected a shape: { type: "box", half } | { type: "sphere", radius } | { type: "capsule", radius, halfLen }');
  const type = oneOf(v.type, at(path, 'type'), SHAPE_TYPES);
  if (type === 'box') {
    record(v, path, ['type', 'half']);
    if (!Array.isArray(v.half) || v.half.length !== 3) invalid(at(path, 'half'), 'expected half extents [x, y, z]');
    const h = /** @type {unknown[]} */ (v.half);
    return { type, half: [num(h[0], at(at(path, 'half'), 0), sizeOpts), num(h[1], at(at(path, 'half'), 1), sizeOpts), num(h[2], at(at(path, 'half'), 2), sizeOpts)] };
  }
  if (type === 'sphere') {
    record(v, path, ['type', 'radius']);
    return { type, radius: num(v.radius, at(path, 'radius'), sizeOpts) };
  }
  record(v, path, ['type', 'radius', 'halfLen']);
  return { type: 'capsule', radius: num(v.radius, at(path, 'radius'), sizeOpts),
    halfLen: num(v.halfLen, at(path, 'halfLen'), { min: 0, max: RANGES.size }) };
}

/**
 * Checks the fields present in a partial object (an add's input or an update's patch) and
 * returns them normalised. Fields that are absent stay absent.
 * @param {unknown} v @param {string} path @param {{ allowId?: boolean }} [opts]
 * @returns {Partial<SandboxObject>}
 */
export function objectFields(v, path, { allowId = true } = {}) {
  const allowed = allowId ? OBJECT_FIELDS : OBJECT_FIELDS.filter((f) => f !== 'id');
  const r = record(v, path, allowed);
  /** @type {Partial<SandboxObject>} */
  const o = {};
  if (r.id !== undefined) o.id = id(r.id, at(path, 'id'));
  if (r.name !== undefined) o.name = str(r.name, at(path, 'name'));
  if (r.type !== undefined) o.type = oneOf(r.type, at(path, 'type'), OBJECT_TYPES);
  if (r.position !== undefined) o.position = vec3(r.position, at(path, 'position'));
  if (r.rotation !== undefined) o.rotation = quat(r.rotation, at(path, 'rotation'));
  if (r.linearVelocity !== undefined) o.linearVelocity = vec3(r.linearVelocity, at(path, 'linearVelocity'), RANGES.speed);
  if (r.angularVelocity !== undefined) o.angularVelocity = vec3(r.angularVelocity, at(path, 'angularVelocity'), RANGES.speed);
  if (r.shape !== undefined) o.shape = shape(r.shape, at(path, 'shape'));
  if (r.density !== undefined) o.density = num(r.density, at(path, 'density'), { min: 0, above: true, max: RANGES.density });
  if (r.friction !== undefined) o.friction = num(r.friction, at(path, 'friction'), { min: 0, max: RANGES.friction });
  if (r.restitution !== undefined) o.restitution = num(r.restitution, at(path, 'restitution'), { min: 0, max: 1 });
  if (r.color !== undefined) o.color = color(r.color, at(path, 'color'));
  return o;
}

/** Freezes a finished record and its arrays, so a caller that mutates the shared scene fails loudly. */
export function freezeObject(o) {
  Object.freeze(o.position); Object.freeze(o.rotation); Object.freeze(o.linearVelocity);
  Object.freeze(o.angularVelocity);
  if (o.shape.type === 'box') Object.freeze(o.shape.half);
  Object.freeze(o.shape);
  return Object.freeze(o);
}

/**
 * A complete object from checked fields and the defaults. `n` numbers the default name and
 * picks the default colour.
 * @param {Partial<SandboxObject>} f @param {string} objId @param {number} n @param {string} path
 * @returns {SandboxObject}
 */
export function completeObject(f, objId, n, path) {
  if (!f.shape) invalid(at(path, 'shape'), 'required');
  return freezeObject({
    id: objId,
    name: f.name ?? `${f.shape.type} ${n}`,
    type: f.type ?? 'dynamic',
    position: f.position ?? [0, 0, 0],
    rotation: f.rotation ?? [0, 0, 0, 1],
    linearVelocity: f.linearVelocity ?? [0, 0, 0],
    angularVelocity: f.angularVelocity ?? [0, 0, 0],
    shape: f.shape,
    density: f.density ?? 1000,
    friction: f.friction ?? 0.6,
    restitution: f.restitution ?? 0,
    color: f.color ?? PALETTE[(n - 1 + PALETTE.length) % PALETTE.length],
  });
}

/** The ground, world and camera records with defaults for what is absent. */
export function groundFields(v, path) {
  const r = record(v, path, ['kind', 'y', 'friction']);
  /** @type {Partial<SandboxGround>} */
  const g = {};
  if (r.kind !== undefined) g.kind = oneOf(r.kind, at(path, 'kind'), GROUND_KINDS);
  if (r.y !== undefined) g.y = num(r.y, at(path, 'y'), { min: -RANGES.coord, max: RANGES.coord });
  if (r.friction !== undefined) g.friction = num(r.friction, at(path, 'friction'), { min: 0, max: RANGES.friction });
  return g;
}

export function worldFields(v, path) {
  const r = record(v, path, ['gravity']);
  /** @type {{ gravity?: Vec3 }} */
  const w = {};
  if (r.gravity !== undefined) w.gravity = vec3(r.gravity, at(path, 'gravity'), RANGES.gravity);
  return w;
}

export function cameraFields(v, path) {
  const r = record(v, path, ['position', 'target']);
  /** @type {Partial<SandboxCamera>} */
  const c = {};
  if (r.position !== undefined) c.position = vec3(r.position, at(path, 'position'));
  if (r.target !== undefined) c.target = vec3(r.target, at(path, 'target'));
  return c;
}

/** Centre of an object (its origin: every shape is centred on it). */
function midpoint(a, b) {
  return /** @type {Vec3} */ ([(a.position[0] + b.position[0]) / 2, (a.position[1] + b.position[1]) / 2, (a.position[2] + b.position[2]) / 2]);
}

/**
 * A complete joint from a partial one. `lookup` finds the objects it names (the scene as it
 * will be once the op is done), so the defaults (anchor at the midpoint, length the current
 * distance) come from where the bodies are.
 * @param {unknown} v @param {string} path @param {string} jointId
 * @param {(id: string) => SandboxObject | undefined} lookup
 * @returns {SandboxJoint}
 */
export function completeJoint(v, path, jointId, lookup) {
  const r = record(v, path, JOINT_FIELDS);
  const type = /** @type {SandboxJoint['type']} */ (oneOf(r.type, at(path, 'type'), JOINT_TYPES));
  const aId = id(r.a, at(path, 'a'));
  const bId = id(r.b, at(path, 'b'));
  if (aId === bId) invalid(at(path, 'b'), 'a joint joins two different objects');
  const a = lookup(aId);
  if (!a) throw new SandboxError('notFound', `no object '${aId}'`, at(path, 'a'));
  const b = lookup(bId);
  if (!b) throw new SandboxError('notFound', `no object '${bId}'`, at(path, 'b'));
  const anchor = r.anchor !== undefined ? vec3(r.anchor, at(path, 'anchor')) : midpoint(a, b);
  const axis = r.axis !== undefined ? unitVec3(r.axis, at(path, 'axis')) : /** @type {Vec3} */ ([0, 0, 1]);
  let length = null;
  if (type === 'distance') {
    length = r.length !== undefined && r.length !== null
      ? num(r.length, at(path, 'length'), { min: 0, max: 2 * RANGES.coord })
      : Math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1], a.position[2] - b.position[2]);
  } else if (r.length !== undefined && r.length !== null) {
    invalid(at(path, 'length'), 'only distance joints have a length');
  }
  return /** @type {SandboxJoint} */ (Object.freeze({ id: jointId, type, a: aId, b: bId, anchor: Object.freeze(anchor), axis: Object.freeze(axis), length }));
}

/** @returns {SandboxScene} */
export function emptyScene() {
  return {
    version: 1,
    name: 'Untitled',
    world: { gravity: [0, -9.81, 0] },
    ground: { kind: 'plane', y: 0, friction: 0.6 },
    objects: [],
    joints: [],
    camera: { position: [12, 8, 12], target: [0, 1, 0] },
  };
}

/** The number in an id the doc hands out ('o12' -> 12), or 0 for any other id. */
export function idNumber(s, prefix) {
  if (!s.startsWith(prefix)) return 0;
  const rest = s.slice(prefix.length);
  return /^[1-9][0-9]{0,8}$/.test(rest) ? Number(rest) : 0;
}

/**
 * Checks a whole scene and returns a normalised deep copy (frozen records). Absent fields take
 * their defaults; objects and joints without ids get the next free ones.
 * @param {unknown} value @param {string} [path]
 * @returns {SandboxScene}
 */
export function validateScene(value, path = '') {
  if (!isPlainObject(value)) invalid(path || 'scene', 'expected a scene object');
  const r = record(value, path, SCENE_FIELDS);
  const base = emptyScene();
  if (r.version !== undefined && r.version !== 1) invalid(at(path, 'version'), 'only version 1 is known');
  const name = r.name !== undefined ? str(r.name, at(path, 'name')) : base.name;
  const world = { ...base.world, ...(r.world !== undefined ? worldFields(r.world, at(path, 'world')) : {}) };
  const ground = { ...base.ground, ...(r.ground !== undefined ? groundFields(r.ground, at(path, 'ground')) : {}) };
  const camera = { ...base.camera, ...(r.camera !== undefined ? cameraFields(r.camera, at(path, 'camera')) : {}) };
  const rawObjects = r.objects ?? [];
  const rawJoints = r.joints ?? [];
  if (!Array.isArray(rawObjects)) invalid(at(path, 'objects'), 'expected an array');
  if (!Array.isArray(rawJoints)) invalid(at(path, 'joints'), 'expected an array');
  if (rawObjects.length > LIMITS.maxObjects) throw new SandboxError('limit', `${rawObjects.length} objects; at most ${LIMITS.maxObjects}`, at(path, 'objects'));
  if (rawJoints.length > LIMITS.maxJoints) throw new SandboxError('limit', `${rawJoints.length} joints; at most ${LIMITS.maxJoints}`, at(path, 'joints'));

  const fields = rawObjects.map((o, i) => objectFields(o, at(at(path, 'objects'), i)));
  const ids = new Map();
  let next = 1;
  fields.forEach((f, i) => {
    if (f.id === undefined) return;
    if (ids.has(f.id)) invalid(at(at(at(path, 'objects'), i), 'id'), `duplicate id '${f.id}'`);
    ids.set(f.id, i);
    next = Math.max(next, idNumber(f.id, 'o') + 1);
  });
  /** @type {SandboxObject[]} */
  const objects = fields.map((f, i) => {
    let objId = f.id;
    if (objId === undefined) { while (ids.has(`o${next}`)) next++; objId = `o${next++}`; ids.set(objId, i); }
    return completeObject(f, objId, i + 1, at(at(path, 'objects'), i));
  });

  const lookup = (s) => { const i = ids.get(s); return i === undefined ? undefined : objects[i]; };
  // Explicit joint ids first, so an id handed out below never takes one a later joint names.
  const explicit = new Set();
  let nextJ = 1;
  rawJoints.forEach((j, i) => {
    if (!isPlainObject(j) || j.id === undefined) return;
    const jid = id(j.id, at(at(at(path, 'joints'), i), 'id'));
    if (explicit.has(jid)) invalid(at(at(at(path, 'joints'), i), 'id'), `duplicate id '${jid}'`);
    explicit.add(jid);
    nextJ = Math.max(nextJ, idNumber(jid, 'j') + 1);
  });
  const joints = rawJoints.map((j, i) => {
    const p = at(at(path, 'joints'), i);
    let jid;
    if (isPlainObject(j) && j.id !== undefined) jid = /** @type {string} */ (j.id);
    else { while (explicit.has(`j${nextJ}`)) nextJ++; jid = `j${nextJ++}`; }
    return completeJoint(j, p, jid, lookup);
  });
  return { version: 1, name, world, ground, objects, joints, camera };
}
