// @ts-check
// The sandbox's vehicles in the physics World (sandbox-world.mjs builds it): the model's
// files fetched once, the fleet placed and added to the World, the driver's input, and the
// vehicles' nodes read back each frame (where they are, how fast, their deformed skin).
//
// The model is Rubble's generated sedan as the site serves it (engine/scripts/build-web.sh
// runs the generator into __mods/sedan_new; the vehicle lab, the brick ring drive and the
// crash lab load the same folder). Only its physics files are fetched: the .jbeam parts and
// the .pc (about 1 MB), not the render model (.glb, .rskin: over 100 MB), which the
// sandbox does not draw. Everything about the vehicle's physics is the engine's: the wasm
// builds the car from those files (JBeam mode on raycast wheels, self-collision on) and
// couples it two way with the World's bodies (WebWorld.prepareVehicleFleet,
// addVehicleFleet).
import { SandboxError } from './sandbox-validate.mjs';

/** @typedef {import('./sandbox-validate.mjs').SandboxVehicle} SandboxVehicle */
/** @typedef {[number, number, number]} Vec3 */
/**
 * @typedef {object} VehicleInput
 * @property {number} throttle   0..1
 * @property {number} brake      0..1: brakes; held once stopped it reverses (the engine's reverse braking)
 * @property {number} steer      -1..1, positive right
 * @property {boolean} handbrake
 *
 * @typedef {object} VehicleState
 * @property {string} id
 * @property {Vec3} position         the vehicle's centre of mass (its nodes' mass-weighted mean), m
 * @property {Vec3} velocity         its nodes' mass-weighted mean velocity, m/s
 * @property {number} speed          |velocity|, m/s
 * @property {number} forwardSpeed   velocity along its heading (negative: reversing), m/s
 * @property {number} yaw            its heading about +Y (radians; 0 faces +Z), from its rear and front skin nodes
 * @property {Vec3} forward          that heading as a horizontal unit vector
 * @property {number} step           the World step the read was taken after
 * @property {VehicleInput} input    the input it is driving with
 */

/** Where each model's files are served (the site build's folder; a local server links it). */
export const MODEL_FILES = Object.freeze({
  sedan: { base: './__mods/sedan_new', pc: 'sedan/sedan.pc' },
});

/** What makes the model's folder: named in the error when it is missing. */
export const MODEL_BUILD_HINT = 'the site build makes it (engine/scripts/build-web.sh, the "site" part, runs the vehicle generator into __mods/sedan_new); for a local server: cd engine && cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- sedan --out "$PWD/out/gen/sedan_new", then link engine/crates/engine-webgpu/__mods/sedan_new to that folder';

/** Bytes per node in the World's node buffer: position + mass, velocity, force (vec4 each). */
const NODE_BYTES = 48;
const NODE_FLOATS = NODE_BYTES / 4;

/** @type {Map<string, Promise<{ jbeam: [string, string][], pc: string }>>} */
const modelCache = new Map();

/**
 * The model's physics files (cached; a failed fetch is forgotten so a later Play retries).
 * Rejects with an `unavailable` SandboxError naming what is missing.
 * @param {string} model
 */
export function loadVehicleModel(model) {
  let p = modelCache.get(model);
  if (!p) {
    p = fetchModel(model);
    modelCache.set(model, p);
    p.catch(() => modelCache.delete(model));
  }
  return p;
}

/** @param {string} model */
async function fetchModel(model) {
  const where = /** @type {Record<string, { base: string, pc: string }>} */ (MODEL_FILES)[model];
  if (!where) throw new SandboxError('unavailable', `no files are known for the vehicle model '${model}'`);
  const missing = (what) => new SandboxError('unavailable', `the ${model} vehicle model is not on this server (${what}): ${MODEL_BUILD_HINT}`);
  let list;
  try {
    const r = await fetch(`${where.base}/files.json`);
    if (!r.ok) throw missing(`${where.base}/files.json answered ${r.status}`);
    list = await r.json();
  } catch (e) {
    if (e instanceof SandboxError) throw e;
    throw missing(`${where.base}/files.json did not load: ${e?.message ?? e}`);
  }
  if (!Array.isArray(list)) throw missing(`${where.base}/files.json is not a list of files`);
  const text = async (f) => {
    const r = await fetch(`${where.base}/${f}`);
    if (!r.ok) throw missing(`${where.base}/${f} answered ${r.status}`);
    return r.text();
  };
  const names = [...new Set(list.filter((f) => typeof f === 'string' && f.endsWith('.jbeam')))];
  if (!names.length) throw missing(`${where.base}/files.json lists no .jbeam part`);
  if (!list.includes(where.pc)) throw missing(`${where.base}/files.json lists no ${where.pc}`);
  const [jbeam, pc] = await Promise.all([Promise.all(names.map(async (f) => /** @type {[string, string]} */ ([f, await text(f)]))), text(where.pc)]);
  return { jbeam, pc };
}

/**
 * The fleet spec for `WebWorld.prepareVehicleFleet`: one model entry per model used,
 * each vehicle at its document pose, the vehicles' own flat ground at the document's
 * ground plane, and coupling room for what they may meet.
 * @param {readonly SandboxVehicle[]} vehicles
 * @param {Map<string, { jbeam: [string, string][], pc: string }>} files model name -> files
 * @param {{ kind: string, y: number }} ground
 * @param {number} objects bodies in the scene
 */
export function fleetSpec(vehicles, files, ground, objects) {
  const models = [...new Set(vehicles.map((v) => v.model))];
  return {
    models: models.map((m) => { const f = /** @type {any} */ (files.get(m)); return { jbeam: f.jbeam, pc: f.pc }; }),
    vehicles: vehicles.map((v) => ({ model: models.indexOf(v.model), at: [...v.position], yaw: v.yaw })),
    // The World's ground is a plane, which the coupling does not take: the vehicles stand
    // on their own flat ground at the same height (absent: none, as the scene has none).
    ground: ground.kind === 'plane' ? ground.y : null,
    // Room for every body the scene has (up to the engine's 1024 a vehicle): a step that
    // needs more fails naming the limit, it never drops a contact.
    shapes: Math.min(1024, Math.max(64, 2 ** Math.ceil(Math.log2(objects + 16)))),
  };
}

/** @param {VehicleInput} i */
const inputKey = (i) => `${i.throttle}|${i.brake}|${i.steer}|${i.handbrake}`;
/** @returns {VehicleInput} */
export const NO_INPUT = () => ({ throttle: 0, brake: 0, steer: 0, handbrake: false });

/**
 * Checks a driver's input (each field optional; absent ones stay as they are in `base`).
 * @param {unknown} v @param {VehicleInput} base @returns {VehicleInput}
 */
export function checkInput(v, base) {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SandboxError('invalid', 'expected { throttle, brake, steer, handbrake }', 'input');
  const r = /** @type {Record<string, unknown>} */ (v);
  for (const k of Object.keys(r)) if (!['throttle', 'brake', 'steer', 'handbrake'].includes(k)) throw new SandboxError('invalid', 'unknown field (allowed: throttle, brake, steer, handbrake)', k);
  const range = (k, lo, hi) => {
    const x = r[k];
    if (x === undefined) return /** @type {any} */ (base)[k];
    if (typeof x !== 'number' || !Number.isFinite(x)) throw new SandboxError('invalid', 'expected a finite number', k);
    if (x < lo || x > hi) throw new SandboxError('invalid', `must be within ${lo}..${hi}`, k);
    return x;
  };
  let handbrake = base.handbrake;
  if (r.handbrake !== undefined) {
    if (typeof r.handbrake !== 'boolean') throw new SandboxError('invalid', 'expected true or false', 'handbrake');
    handbrake = r.handbrake;
  }
  return { throttle: range('throttle', 0, 1), brake: range('brake', 0, 1), steer: range('steer', -1, 1), handbrake };
}

/** The vehicles of one built World: their input, their read-back nodes and states. */
export class VehicleRig {
  /**
   * @param {any} world the WebWorld (vehicles added)
   * @param {readonly SandboxVehicle[]} vehicles the document's, in World order
   * @param {{ vehicles: any[] }} info `addVehicleFleet`'s result
   */
  constructor(world, vehicles, info) {
    this.world = world;
    this.ids = vehicles.map((v) => v.id);
    /** @type {Map<string, number>} id -> World vehicle index */
    this.index = new Map(this.ids.map((id, i) => [id, i]));
    this.info = info.vehicles;
    this.yaws = vehicles.map((v) => v.yaw);
    /** @type {VehicleInput[]} */
    this.inputs = vehicles.map(() => NO_INPUT());
    /** @type {string[]} what the World was last given per vehicle */
    this.sent = vehicles.map(() => '');
    const last = this.info[this.info.length - 1];
    this.nodeCount = last.nodeOffset + last.nodes;
    /** World positions, xyz per node (every vehicle's, in node-buffer order). */
    this.positions = new Float32Array(this.nodeCount * 3);
    /** @type {(VehicleState | null)[]} */
    this.states = vehicles.map(() => null);
    /** Bumped when a read arrives: the view redraws the skins. */
    this.version = 0;
    this._busy = false;
    this._device = world.device();
    const GPU = /** @type {any} */ (globalThis).GPUBufferUsage;
    this._nodeRead = this._device.createBuffer({ size: this.nodeCount * NODE_BYTES, usage: GPU.MAP_READ | GPU.COPY_DST });
    this._miscRead = this._device.createBuffer({ size: 16 * this.ids.length, usage: GPU.MAP_READ | GPU.COPY_DST });
    /** @type {Promise<void> | null} */
    this._reading = null;
    this._dead = false;
  }

  /** @param {string} id @param {VehicleInput} input */
  setInput(id, input) {
    const i = this.index.get(id);
    if (i === undefined) throw new SandboxError('notFound', `no vehicle '${id}'`, 'id');
    this.inputs[i] = input;
    this._send(i);
  }

  /** Hands the World the input it has not had yet (from its next step on). */
  _send(i) {
    const inp = this.inputs[i];
    const k = inputKey(inp);
    if (this.sent[i] === k) return;
    if (!this.world.explicitDrivable(i)) return;
    // forward: the throttle less the brake, as the drive pages' W and S keys give it: a
    // negative forward brakes while the car rolls forward and reverses once it is nearly
    // stopped (engine_softbody::explicit_drive's reverse braking).
    this.world.setExplicitDriveInput(i, inp.throttle - inp.brake, inp.steer, 0, inp.handbrake ? 1 : 0);
    this.sent[i] = k;
  }

  /**
   * Starts a copy of every vehicle's nodes and origin to the map buffers, if none is in
   * flight: the copy sees the World as of the steps submitted so far. Never waits.
   * @returns {Promise<void> | null} the read's promise (the one in flight when busy)
   */
  read() {
    if (this._dead) return null;
    if (this._reading) return this._reading;
    const world = this.world, device = this._device;
    const step = world.stepCount();
    const enc = device.createCommandEncoder({ label: 'sandbox vehicles read' });
    enc.copyBufferToBuffer(world.explicitNodesBuffer(), 0, this._nodeRead, 0, this.nodeCount * NODE_BYTES);
    enc.copyBufferToBuffer(world.explicitMiscBuffer(), 0, this._miscRead, 0, 16 * this.ids.length);
    device.queue.submit([enc.finish()]);
    const MAP_READ = /** @type {any} */ (globalThis).GPUMapMode.READ;
    this._reading = Promise.all([this._nodeRead.mapAsync(MAP_READ), this._miscRead.mapAsync(MAP_READ)]).then(() => {
      if (this._dead) return;
      const f = new Float32Array(this._nodeRead.getMappedRange());
      const o = new Float32Array(this._miscRead.getMappedRange());
      this._take(f, o, step);
      this._nodeRead.unmap();
      this._miscRead.unmap();
    }).finally(() => { this._reading = null; });
    return this._reading;
  }

  /** States and world positions from one read. */
  _take(f, o, step) {
    const pos = this.positions;
    this.info.forEach((v, i) => {
      const ox = o[4 * i], oy = o[4 * i + 1], oz = o[4 * i + 2];
      let m = 0;
      const c = [0, 0, 0], vel = [0, 0, 0];
      for (let k = 0; k < v.nodes; k++) {
        const b = (v.nodeOffset + k) * NODE_FLOATS, w = f[b + 3];
        const x = f[b] + ox, y = f[b + 1] + oy, z = f[b + 2] + oz;
        pos[(v.nodeOffset + k) * 3] = x; pos[(v.nodeOffset + k) * 3 + 1] = y; pos[(v.nodeOffset + k) * 3 + 2] = z;
        m += w; c[0] += w * x; c[1] += w * y; c[2] += w * z;
        vel[0] += w * f[b + 4]; vel[1] += w * f[b + 5]; vel[2] += w * f[b + 6];
      }
      const inv = m > 0 ? 1 / m : 0;
      const position = /** @type {Vec3} */ (c.map((x) => x * inv));
      const velocity = /** @type {Vec3} */ (vel.map((x) => x * inv));
      const [rear, front] = v.axisNodes;
      const dx = pos[(v.nodeOffset + front) * 3] - pos[(v.nodeOffset + rear) * 3];
      const dz = pos[(v.nodeOffset + front) * 3 + 2] - pos[(v.nodeOffset + rear) * 3 + 2];
      const len = Math.hypot(dx, dz);
      const forward = /** @type {Vec3} */ (len > 1e-6 ? [dx / len, 0, dz / len] : [Math.sin(this.yaws[i]), 0, Math.cos(this.yaws[i])]);
      this.states[i] = {
        id: this.ids[i], position, velocity,
        speed: Math.hypot(...velocity),
        forwardSpeed: velocity[0] * forward[0] + velocity[2] * forward[2],
        yaw: Math.atan2(forward[0], forward[2]),
        forward, step, input: { ...this.inputs[i] },
      };
    });
    this.version++;
  }

  /** Releases the map buffers (the World is freed by its owner). */
  free() {
    this._dead = true;
    const done = () => { try { this._nodeRead.destroy(); this._miscRead.destroy(); } catch { /* gone */ } };
    if (this._reading) this._reading.finally(done); else done();
  }
}
