// @ts-check
// The sandbox's physics (sandbox.html): a rubble World built from the scene document when
// Play or Step is pressed, and thrown away on Reset. The document stays the source of truth:
// the World is a disposable copy of it, so the editor works fully where WebGPU or the wasm
// is missing, and only Play / Step need them.
//
// `rubble-world.mjs` (the wasm) is imported lazily, inside availability() / build: a static
// import would fail the whole page where the wasm or WebGPU is absent.
import { SandboxError } from './sandbox-doc.mjs';
import { loadVehicleModel, fleetSpec, VehicleRig, checkInput, NO_INPUT } from './sandbox-vehicles.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {[number, number, number]} Vec3 */
/** @typedef {[number, number, number, number]} Quat */
/** @typedef {{ position: Vec3, rotation: Quat, asleep: boolean }} Pose */
/** @typedef {'edit' | 'playing' | 'paused'} SimState */
/** @typedef {import('./sandbox-vehicles.mjs').VehicleInput} VehicleInput */
/** @typedef {import('./sandbox-vehicles.mjs').VehicleState} VehicleState */
/**
 * @typedef {object} SimStats
 * @property {SimState} state
 * @property {number} steps             steps taken since the World was built
 * @property {number} bodies            bodies in the World (the ground included), 0 in 'edit'
 * @property {number} awake             awake bodies as of the last frame's counters
 * @property {number} vehicles          vehicles in the World, 0 in 'edit'
 * @property {number | null} lastStepMs GPU ms of the last step (null where the adapter has no timestamp queries)
 * @property {number} simulatedSeconds  steps / 60
 * @property {number} [lostEvents]      the last frame's overflow flags, when non-zero (a capacity ran out)
 */

/** The World's fixed step (s): the default WorldDef steps 1/60 s. */
export const STEP_SECONDS = 1 / 60;
/** At most this many steps per animation frame: a slow GPU runs the scene slower than real
 * time rather than queueing an ever-growing backlog. */
const MAX_STEPS_PER_FRAME = 3;
/** The World's surface material table (SurfaceMaterial docs: 64 distinct triples). */
const MAX_MATERIALS = 64;

const MOVE_STRIDE = 16, MOVE_ASLEEP = 1, MOVE_WOKE = 2;

const pow2 = (n) => 2 ** Math.ceil(Math.log2(Math.max(1, n)));

// ---------------------------------------------------------------- quaternion helpers
/** @param {Quat} q @returns {Quat} */
const qInv = (q) => [-q[0], -q[1], -q[2], q[3]];
/** @param {Quat} a @param {Quat} b @returns {Quat} */
function qMul(a, b) {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
/** @param {Quat} q @param {Vec3} v @returns {Vec3} */
function qRot(q, v) {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
/** The shortest rotation taking unit vector `from` to unit vector `to`. @returns {Quat} */
function qFromTo(from, to) {
  const d = from[0] * to[0] + from[1] * to[1] + from[2] * to[2];
  if (d < -0.999999) {
    // Opposite: a half turn about any axis perpendicular to `from`.
    const axis = Math.abs(from[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const c = [from[1] * axis[2] - from[2] * axis[1], from[2] * axis[0] - from[0] * axis[2], from[0] * axis[1] - from[1] * axis[0]];
    const l = Math.hypot(...c);
    return [c[0] / l, c[1] / l, c[2] / l, 0];
  }
  const c = [from[1] * to[2] - from[2] * to[1], from[2] * to[0] - from[0] * to[2], from[0] * to[1] - from[1] * to[0]];
  const q = [c[0], c[1], c[2], 1 + d];
  const l = Math.hypot(...q);
  return /** @type {Quat} */ (q.map((v) => v / l));
}

/**
 * A joint's frame on one body from the document's world-space anchor and frame rotation:
 * the World takes frames local to each body's origin (JointBase.localFrameA/B).
 * @param {{ position: Vec3, rotation: Quat }} body
 * @param {Vec3} anchor
 * @param {Quat} frame world rotation of the joint frame
 */
function localFrame(body, anchor, frame) {
  const inv = qInv(body.rotation);
  const d = /** @type {Vec3} */ ([anchor[0] - body.position[0], anchor[1] - body.position[1], anchor[2] - body.position[2]]);
  return { position: qRot(inv, d), rotation: qMul(inv, frame) };
}

/**
 * The World's JointDef for a document joint. Revolute hinges about the frames' z axis and
 * prismatic slides along frame A's x axis (types/rubble-world.d.ts), so the frame is turned
 * to put that axis on the document's world `axis`. A distance joint links the two bodies'
 * origins (the document's `length`, default their current distance); the anchor does not
 * apply to it.
 * @param {import('./sandbox-doc.mjs').SandboxJoint} j
 * @param {any} a document object a
 * @param {any} b document object b
 * @param {number} bodyA @param {number} bodyB World handles
 */
export function jointDef(j, a, b, bodyA, bodyB) {
  if (j.type === 'distance') {
    const length = j.length ?? Math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1], a.position[2] - b.position[2]);
    return { type: 'distance', base: { bodyA, bodyB }, length };
  }
  const local = j.type === 'prismatic' ? [1, 0, 0] : [0, 0, 1];
  const frame = qFromTo(local, j.axis);
  const base = { bodyA, bodyB, localFrameA: localFrame(a, j.anchor, frame), localFrameB: localFrame(b, j.anchor, frame) };
  return { type: j.type, base };
}

/** The World's Geometry for a document shape. @param {import('./sandbox-doc.mjs').SandboxShape} s */
function geometry(s) {
  if (s.type === 'box') return { type: 'box', half: s.half };
  if (s.type === 'sphere') return { type: 'sphere', radius: s.radius };
  return { type: 'capsule', radius: s.radius, halfLen: s.halfLen };
}

/**
 * Capacity sized from the document with headroom, so a scene never silently loses bodies or
 * contacts; the document's own LIMITS cap its size.
 * @param {number} objects @param {number} joints
 */
export function capacityFor(objects, joints) {
  const bodies = pow2(Math.max(1024, objects + 64));
  const contacts = pow2(Math.max(32768, bodies * 16));
  return {
    maxBodies: bodies,
    maxColliders: bodies,
    maxContacts: contacts,
    maxCandidates: contacts * 2,
    maxJoints: pow2(Math.max(64, joints + 16)),
  };
}

export class Sim {
  /** @param {SceneDoc} doc */
  constructor(doc) {
    this.doc = doc;
    /** @type {SimState} */
    this._state = 'edit';
    /** @type {any} the WebWorld */
    this._world = null;
    /** @type {Map<string, number>} object id -> body slot */
    this._slotOf = new Map();
    /** @type {Map<string, number>} object id -> body handle */
    this._bodyOf = new Map();
    /** Latest pose per slot: position xyz, rotation xyzw. */
    this._pose = new Float32Array(0);
    this._asleep = new Uint8Array(0);
    /** Bumped on every frame that moved something: the View redraws from `_pose` when it changes. */
    this.poseVersion = 0;
    /** Bumped on every build and reset: the View re-reads slots when it changes. */
    this.buildVersion = 0;
    /** @type {Map<string, Pose> | null} */
    this._posesCache = null;
    this._posesCacheVersion = -1;
    /** @type {Set<(e: { state: SimState, poses: Map<string, Pose>, stats: SimStats }) => void>} */
    this._listeners = new Set();
    this._counters = { awake: 0, overflow: 0 };
    /** @type {number | null} */
    this._lastStepMs = null;
    this._raf = 0;
    this._acc = 0;
    this._lastTime = 0;
    /** @type {Promise<{ ok: boolean, reason: string }> | null} */
    this._avail = null;
    /** @type {Promise<any> | null} */
    this._building = null;
    this._gpuTiming = false;
    /** Set when the last run failed (shown by the UI). @type {string | null} */
    this.lastError = null;
    /** The vehicles of the World while one exists. @type {VehicleRig | null} */
    this._rig = null;
    /** The driver's input per vehicle id: held until changed or reset, given to a World built later. @type {Map<string, VehicleInput>} */
    this._inputs = new Map();
    // Any change of the document while a World exists sends the sim back to 'edit': simple
    // and always correct (the World is rebuilt on the next Play). Camera and name changes
    // do not touch physics, so they leave a running World alone.
    doc.subscribe((c) => {
      const physical = c.reset || c.added?.length || c.updated?.length || c.removed?.length || c.joints || c.vehicles || c.world || c.ground;
      if (physical && (this._world || this._building)) this.reset();
    });
  }

  /** @returns {SimState} */
  get state() { return this._state; }

  /**
   * Whether physics can run here: WebGPU with an adapter, and the World's wasm module.
   * Probed once; never throws.
   * @returns {Promise<{ ok: boolean, reason: string }>}
   */
  availability() {
    this._avail ??= (async () => {
      try {
        const gpu = /** @type {any} */ (navigator).gpu;
        if (!gpu) return { ok: false, reason: 'WebGPU is not available in this browser (try desktop Chrome or Edge)' };
        // Asked again after a moment when the first request comes back empty: Chrome on a
        // software adapter (SwiftShader) answered null once while the renderer's own device
        // was being set up ("A valid external Instance reference no longer exists"), then
        // found it.
        let adapter = null;
        for (let i = 0; i < 3 && !adapter; i++) {
          if (i) await new Promise((r) => setTimeout(r, 150));
          adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
        }
        if (!adapter) return { ok: false, reason: 'WebGPU is present but no GPU adapter was found' };
        this._gpuTiming = adapter.features?.has?.('timestamp-query') ?? false;
        try {
          await (await import('./rubble-world.mjs')).loadWasm();
        } catch (e) {
          return { ok: false, reason: `the physics module (generated/world-wasm) did not load: ${e?.message ?? e}` };
        }
        return { ok: true, reason: '' };
      } catch (e) {
        return { ok: false, reason: `WebGPU probe failed: ${e?.message ?? e}` };
      }
    })();
    return this._avail;
  }

  /** Builds the World from the document (only in 'edit'). */
  async _ensureWorld() {
    if (this._world) return this._world;
    if (this._building) return this._building;
    const avail = await this.availability();
    if (!avail.ok) throw new SandboxError('unavailable', avail.reason);
    this._building = this._build().finally(() => { this._building = null; });
    return this._building;
  }

  async _build() {
    const revision = this.doc.revision;
    const scene = this.doc.scene;
    checkMaterials(scene);
    // The vehicles' model files first: where they are missing Play fails before a World exists.
    const models = new Map();
    for (const m of new Set(scene.vehicles.map((v) => v.model))) models.set(m, await loadVehicleModel(m));
    const { createWorld } = await import('./rubble-world.mjs');
    const def = {
      gravity: scene.world.gravity,
      capacity: capacityFor(scene.objects.length + 1, scene.joints.length),
      ...(this._gpuTiming ? { gpuTiming: 'step' } : {}),
    };
    const world = await createWorld(def);
    try {
      if (this.doc.revision !== revision) throw new SandboxError('invalid', 'the document changed while the World was being built; press Play again');
      this._populate(world, scene);
      if (scene.vehicles.length) await this._addVehicles(world, scene, models, revision);
    } catch (e) {
      this._rig?.free();
      this._rig = null;
      world.free?.();
      throw e;
    }
    this._world = world;
    this.lastError = null;
    this._counters = { awake: scene.objects.length, overflow: 0 };
    this._lastStepMs = null;
    this.buildVersion++;
    this.poseVersion++;
    return world;
  }

  /** Bodies, shapes and joints of `scene` into `world`; the pose table starts at the document's poses. */
  _populate(world, scene) {
    if (scene.ground.kind === 'plane') {
      const g = world.createBody({ type: 'static' });
      world.createShape(g, { material: { friction: scene.ground.friction, restitution: 0 } }, { type: 'plane', normal: [0, 1, 0], offset: scene.ground.y });
    }
    const slots = new Map(), bodies = new Map();
    for (const o of scene.objects) {
      const body = world.createBody({
        type: o.type, position: o.position, rotation: o.rotation,
        linearVelocity: o.linearVelocity, angularVelocity: o.angularVelocity,
      });
      world.createShape(body, { density: o.density, material: { friction: o.friction, restitution: o.restitution } }, geometry(o.shape));
      bodies.set(o.id, body);
      slots.set(o.id, world.bodySlot(body));
    }
    const byId = new Map(scene.objects.map((o) => [o.id, o]));
    for (const j of scene.joints) {
      world.createJoint(jointDef(j, byId.get(j.a), byId.get(j.b), bodies.get(j.a), bodies.get(j.b)));
    }
    let maxSlot = 0;
    for (const s of slots.values()) maxSlot = Math.max(maxSlot, s);
    this._pose = new Float32Array((maxSlot + 1) * 7);
    this._asleep = new Uint8Array(maxSlot + 1);
    for (const o of scene.objects) {
      const s = slots.get(o.id);
      this._pose.set(o.position, s * 7);
      this._pose.set(o.rotation, s * 7 + 3);
    }
    this._slotOf = slots;
    this._bodyOf = bodies;
  }

  /** Build if needed, then run steps in real time until paused. */
  async play() {
    if (this._state === 'playing') return;
    try {
      await this._ensureWorld();
    } catch (e) {
      this._fail(e);
      throw e;
    }
    this._state = 'playing';
    this._lastTime = performance.now();
    this._acc = 0;
    this._raf = requestAnimationFrame((t) => this._tick(t));
    this._emit();
  }

  pause() {
    if (this._state !== 'playing') return;
    cancelAnimationFrame(this._raf);
    this._state = 'paused';
    this._emit();
  }

  /** One animation frame of real-time play: poll what arrived, then take the steps due. */
  _tick(now) {
    const world = this._world;
    if (this._state !== 'playing' || !world) return;
    try {
      this._poll(world);
      this._acc += Math.min(now - this._lastTime, 100);
      this._lastTime = now;
      const dt = STEP_SECONDS * 1000;
      let taken = 0;
      while (this._acc >= dt && taken < MAX_STEPS_PER_FRAME && world.canStep()) {
        if (!world.step()) break;
        this._acc -= dt;
        taken++;
      }
      // Behind (a slow GPU or readbacks in flight): drop the backlog instead of catching up.
      if (this._acc > dt * MAX_STEPS_PER_FRAME) this._acc = 0;
      this._rig?.read()?.catch((e) => this._fail(e));
    } catch (e) {
      this._fail(e);
      return;
    }
    this._raf = requestAnimationFrame((t) => this._tick(t));
  }

  /**
   * Exactly `n` steps (building the World first in 'edit'), then 'paused'. Resolves when
   * their results arrived.
   * @param {number} [n]
   */
  async step(n = 1) {
    if (!(Number.isInteger(n) && n >= 1)) throw new SandboxError('invalid', 'steps must be a whole number >= 1', 'steps');
    if (this._state === 'playing') this.pause();
    let world;
    try {
      world = await this._ensureWorld();
    } catch (e) {
      this._fail(e);
      throw e;
    }
    this._state = 'paused';
    this._emit();
    const target = world.stepCount() + n;
    // The World can be reset (a document edit) while we wait: stop as soon as it is gone.
    while (this._world === world && world.stepCount() < target) {
      if (world.canStep()) world.step();
      else await macrotask();
      if (this._world === world) this._poll(world);
    }
    while (this._world === world && (world.lastPolledStep ?? -1) < world.stepCount() - 1) {
      await macrotask();
      if (this._world === world) this._poll(world);
    }
    // The vehicles' nodes as of the last step (a read already in flight may be older).
    const rig = this._rig;
    if (rig && this._world === world) {
      await rig._reading?.catch(() => {});
      if (this._world === world) await rig.read();
    }
    this._emit();
  }

  /** Destroy the World; back to 'edit' and the document's poses. */
  reset() {
    cancelAnimationFrame(this._raf);
    const world = this._world;
    this._world = null;
    this._rig?.free();
    this._rig = null;
    this._inputs.clear();
    this._slotOf = new Map();
    this._bodyOf = new Map();
    this._pose = new Float32Array(0);
    this._asleep = new Uint8Array(0);
    this._lastStepMs = null;
    this._state = 'edit';
    this.buildVersion++;
    this.poseVersion++;
    // Freed after the current task, so a poll or step already running on it returns first.
    if (world) setTimeout(() => { try { world.free?.(); } catch { /* already gone */ } }, 0);
    this._emit();
  }

  _fail(e) {
    this.lastError = String(e?.message ?? e);
    console.warn('sandbox physics:', e);
    if (this._world) this.reset();
    else this._emit();
  }

  /** Applies every frame that arrived to the pose table. */
  _poll(world) {
    const f = world.poll();
    try {
      if (f.empty) return;
      world.lastPolledStep = f.lastStep;
      const m = f.moves();
      const pose = this._pose, asleep = this._asleep;
      for (let o = 0; o < m.length; o += MOVE_STRIDE) {
        const s = m[o], flags = m[o + 1];
        if (s * 7 + 7 > pose.length) continue; // the ground and other bodies the document does not draw
        pose.set(m.subarray(o + 2, o + 9), s * 7);
        if (flags & MOVE_ASLEEP) asleep[s] = 1;
        if (flags & MOVE_WOKE) asleep[s] = 0;
      }
      const c = f.counters();
      if (c) this._counters = { awake: c.awake, overflow: c.overflow };
      if (this._gpuTiming) for (const t of f.gpuTimes() ?? []) this._lastStepMs = t.totalMs;
      this.poseVersion++;
    } finally {
      f.free();
    }
    this._emit();
  }

  /** The pose slot of an object while a World exists (-1 otherwise): the View's fast path. */
  slotOf(id) { return this._slotOf.get(id) ?? -1; }
  /** The pose table (7 floats a slot: position xyz, rotation xyzw). */
  get poseTable() { return this._pose; }

  /** @returns {Map<string, Pose>} the latest pose of every object; empty in 'edit'. */
  get poses() {
    if (this._state === 'edit') return new Map();
    if (this._posesCache && this._posesCacheVersion === this.poseVersion) return this._posesCache;
    const out = new Map();
    for (const [id, s] of this._slotOf) {
      const p = this._pose;
      out.set(id, {
        position: [p[s * 7], p[s * 7 + 1], p[s * 7 + 2]],
        rotation: [p[s * 7 + 3], p[s * 7 + 4], p[s * 7 + 5], p[s * 7 + 6]],
        asleep: this._asleep[s] === 1,
      });
    }
    this._posesCache = out;
    this._posesCacheVersion = this.poseVersion;
    return out;
  }

  /** @returns {SimStats} */
  stats() {
    const world = this._world;
    const steps = world ? world.stepCount() : 0;
    /** @type {SimStats} */
    const s = {
      state: this._state,
      steps,
      bodies: world ? world.bodyCount() : 0,
      awake: world ? this._counters.awake : 0,
      vehicles: this._rig ? this._rig.ids.length : 0,
      lastStepMs: this._lastStepMs,
      simulatedSeconds: steps * STEP_SECONDS,
    };
    if (world && this._counters.overflow) s.lostEvents = this._counters.overflow;
    return s;
  }

  /**
   * Fresh state of objects (never blocks). In 'edit', the document's values.
   * @param {string[]} ids
   */
  async readStates(ids) {
    for (const id of ids) if (!this.doc.object(id)) throw new SandboxError('notFound', `no object ${id}`, 'ids');
    const world = this._world;
    if (!world) {
      return ids.map((id) => {
        const o = this.doc.object(id);
        return { id, position: o.position, rotation: o.rotation, linearVelocity: o.linearVelocity, angularVelocity: o.angularVelocity, awake: o.type === 'dynamic' };
      });
    }
    const read = await world.readBodyStates(ids.map((id) => this._bodyOf.get(id)));
    return ids.map((id, i) => ({
      id,
      position: read[i].transform.position,
      rotation: read[i].transform.rotation,
      linearVelocity: read[i].linearVelocity,
      angularVelocity: read[i].angularVelocity,
      awake: read[i].awake,
    }));
  }

  // ---------------------------------------------------------------- vehicles
  /**
   * The driver's input for vehicle `id` from the next step on, held until changed (fields
   * not given stay as they were) or until the simulation is reset. Set in 'edit', it is
   * given to the World Play builds.
   * @param {string} id @param {Partial<VehicleInput>} input @returns {VehicleInput} the input now
   */
  setVehicleInput(id, input) {
    if (!this.doc.vehicle(id)) throw new SandboxError('notFound', `no vehicle '${id}'`, 'id');
    const next = checkInput(input, this._inputs.get(id) ?? NO_INPUT());
    this._inputs.set(id, next);
    this._rig?.setInput(id, next);
    return next;
  }

  /** @param {string} id @returns {VehicleInput} */
  vehicleInput(id) { return { ...(this._inputs.get(id) ?? NO_INPUT()) }; }

  /**
   * Every vehicle's state: live (`live: true`, from the World's nodes as last read back;
   * `step` says after which step) while a World exists, else the document's pose at rest.
   * @returns {(VehicleState & { live: boolean })[]}
   */
  vehicleStates() {
    const rig = this._rig;
    return this.doc.scene.vehicles.map((v) => {
      const i = rig?.index.get(v.id);
      const s = i === undefined ? null : rig?.states[i];
      if (s) return { ...s, live: true };
      const forward = /** @type {Vec3} */ ([Math.sin(v.yaw), 0, Math.cos(v.yaw)]);
      return { id: v.id, live: false, position: [...v.position], velocity: [0, 0, 0], speed: 0, forwardSpeed: 0, yaw: v.yaw, forward, step: rig ? -1 : 0, input: this.vehicleInput(v.id) };
    });
  }

  /**
   * What the view draws the vehicles' deformed skins from while a World exists (null
   * otherwise): node world positions (xyz per node, every vehicle's), each vehicle's
   * node offset and collision triangles, and a version bumped by each read.
   */
  vehicleSkins() {
    const rig = this._rig;
    if (!rig || rig.version === 0) return null;
    return { version: rig.version, positions: rig.positions, vehicles: rig.ids.map((id, i) => ({ id, nodeOffset: rig.info[i].nodeOffset, nodes: rig.info[i].nodes, triangles: rig.info[i].triangles })) };
  }

  /**
   * Places the scene's vehicles in a World being built. Their kernels compile without
   * blocking first (seconds to minutes the first time). A kernel this GPU refuses (a
   * software adapter's smaller workgroup limit, say) would fail again at every step and leave
   * the World stuck, so the first refusal fails Play at once with `unavailable`, without
   * waiting for the rest to compile.
   */
  async _addVehicles(world, scene, models, revision) {
    if (typeof world.prepareVehicleFleet !== 'function') throw new SandboxError('unavailable', 'this build of the physics module (generated/world-wasm) cannot place vehicles: rebuild it (build-web.sh, the "world" part)');
    /** @type {(e: Error) => void} */
    let refuse = () => {};
    const refused = new Promise((_, reject) => { refuse = reject; });
    const hear = (line) => {
      console.debug('sandbox vehicles:', line);
      if (typeof line !== 'string' || !line.startsWith('failed ')) return;
      refuse(new SandboxError('unavailable', `this browser's GPU cannot run the vehicles' kernels (${line.slice(7, 320).trim()}). Remove the vehicles to run the scene's objects here`));
    };
    const pending = world.prepareVehicleFleet(fleetSpec(scene.vehicles, models, scene.ground, scene.objects.length), hear);
    let fleet;
    try {
      fleet = await Promise.race([pending, refused]);
    } catch (e) {
      // The warm-up goes on in the background; its fleet, if it comes, is not used.
      pending.then((f) => f?.free?.(), () => {});
      throw e;
    }
    try {
      if (this.doc.revision !== revision) throw new SandboxError('invalid', 'the document changed while the World was being built; press Play again');
      this._rig = new VehicleRig(world, scene.vehicles, world.addVehicleFleet(fleet));
    } finally {
      fleet.free?.();
    }
    for (const [id, inp] of this._inputs) if (this._rig.index.has(id)) this._rig.setInput(id, inp);
  }

  /** @param {(e: { state: SimState, poses: Map<string, Pose>, stats: SimStats }) => void} fn */
  subscribe(fn) {
    this._listeners.add(fn);
    return () => { this._listeners.delete(fn); };
  }

  _emit() {
    if (!this._listeners.size) return;
    const sim = this;
    // `poses` is built only if a listener reads it (a Map of every object per frame).
    const e = { state: this._state, get poses() { return sim.poses; }, stats: this.stats() };
    for (const fn of this._listeners) {
      try { fn(e); } catch (err) { console.error('sandbox sim listener:', err); }
    }
  }
}

/** Refuses a scene with more distinct friction / restitution pairs than the World's material
 * table holds, naming the limit (the World would fail on the 65th). */
function checkMaterials(scene) {
  const keys = new Set();
  if (scene.ground.kind === 'plane') keys.add(`${Math.fround(scene.ground.friction)}/0`);
  for (const o of scene.objects) keys.add(`${Math.fround(o.friction)}/${Math.fround(o.restitution)}`);
  if (keys.size > MAX_MATERIALS) {
    throw new SandboxError('limit', `the scene uses ${keys.size} distinct friction/restitution pairs (ground included); the World holds at most ${MAX_MATERIALS}`, 'objects');
  }
}

// One macrotask: lets the browser run GPU map callbacks (world-loop.mjs does the same; it is
// not imported here so this module loads without it).
const channel = typeof MessageChannel === 'function' ? new MessageChannel() : null;
/** @type {(() => void)[]} */
let waiting = [];
if (channel) {
  channel.port1.onmessage = () => { const w = waiting; waiting = []; for (const r of w) r(); };
  // Node (unit tests): an open port would keep the process alive.
  /** @type {any} */ (channel.port1).unref?.();
}
/** @returns {Promise<void>} */
function macrotask() {
  return new Promise((r) => {
    if (!channel) { setTimeout(r, 0); return; }
    waiting.push(r);
    if (waiting.length === 1) channel.port2.postMessage(0);
  });
}
