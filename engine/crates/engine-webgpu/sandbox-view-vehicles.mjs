// @ts-check
// The sandbox viewport's vehicles (sandbox-view.mjs owns one): in edit mode each vehicle is a
// car-shaped stand-in of its model's true size (body, cabin, four wheels) in its paint, at
// its position and yaw; while a World exists each is drawn from the World's nodes as last read
// back (the collision skin's triangles, deformed as the car crumples). The skin is read back
// rather than drawn on the GPU because the viewport's renderer has its own device: the World
// lives on another, and a buffer cannot be shared between devices.
import * as THREE from 'three/webgpu';
import { VEHICLE_MODELS } from './sandbox-doc.mjs';
import { pickVehicle } from './sandbox-pick.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {import('./sandbox-world.mjs').Sim} Sim */
/** @typedef {[number, number, number]} Vec3 */
/** @typedef {{ position: Vec3, yaw: number }} VehiclePose */

const SELECT_TINT = new THREE.Color('#ffc640');
const SELECT_MIX = 0.55;
const TYRE = new THREE.Color('#1d1f24');
const GLASS = new THREE.Color('#9fb6cc');

/** A stand-in car for one model, built facing +Z with its ground point at the origin. */
function proxyCar(model) {
  const m = VEHICLE_MODELS[model];
  const [len, height, width] = m.size;
  const w = m.wheels;
  const group = new THREE.Group();
  const paint = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.2 });
  const glass = new THREE.MeshStandardMaterial({ color: GLASS, roughness: 0.15, metalness: 0.3 });
  const tyre = new THREE.MeshStandardMaterial({ color: TYRE, roughness: 0.9 });
  // The lower body runs the whole length from above the wheels' bottoms to the belt line;
  // the cabin (glass) sits on it behind the middle, as a sedan's does.
  const sill = w.radius * 0.95, belt = height * 0.62, roofT = 0.05;
  const body = new THREE.Mesh(new THREE.BoxGeometry(width, belt - sill, len), paint);
  body.position.set(0, (sill + belt) / 2, 0);
  const cabinLen = len * 0.48;
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(width * 0.86, height - roofT - belt, cabinLen), glass);
  cabin.position.set(0, (belt + height - roofT) / 2, -len * 0.06);
  const roof = new THREE.Mesh(new THREE.BoxGeometry(width * 0.86, roofT, cabinLen * 0.86), paint);
  roof.position.set(0, height - roofT / 2, -len * 0.06);
  group.add(body, cabin, roof);
  const wheel = new THREE.CylinderGeometry(w.radius, w.radius, w.width, 20);
  wheel.rotateZ(Math.PI / 2);
  for (const z of [w.front, w.rear]) {
    for (const side of [-1, 1]) {
      const t = new THREE.Mesh(wheel, tyre);
      // Drawn just proud of the body's side so they show (the stand-in has no wheel arches).
      t.position.set(side * (width / 2 - w.width / 2 + 0.03), w.radius, z);
      group.add(t);
    }
  }
  group.traverse((o) => { o.castShadow = o.receiveShadow = true; });
  return { group, paint };
}

/** One vehicle's live skin: the collision triangles over its read-back nodes. */
function skinMesh(nodes, triangles) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nodes * 3), 3));
  geo.setIndex(Array.from(triangles));
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.2, side: THREE.DoubleSide, flatShading: true });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = mesh.receiveShadow = true;
  // Its vertices move every read: the bounds would go stale.
  mesh.frustumCulled = false;
  return mesh;
}

export class VehicleLayer {
  /** @param {THREE.Scene} scene @param {SceneDoc} doc @param {Sim} sim */
  constructor(scene, doc, sim) {
    this.doc = doc;
    this.sim = sim;
    this.group = new THREE.Group();
    scene.add(this.group);
    /** @type {Map<string, { group: THREE.Group, paint: THREE.MeshStandardMaterial, model: string }>} */
    this.proxies = new Map();
    /** @type {Map<string, THREE.Mesh>} */
    this.skins = new Map();
    /** Poses shown instead of the document's during a gizmo drag. @type {Map<string, VehiclePose>} */
    this.preview = new Map();
    /** @type {Set<string>} */
    this.selected = new Set();
    this._seenSkin = -1;
    this._skinWorld = null;
  }

  /** Proxies for the document's vehicles (added, removed, changed). */
  sync() {
    const live = new Set();
    for (const v of this.doc.scene.vehicles) {
      live.add(v.id);
      let p = this.proxies.get(v.id);
      if (p && p.model !== v.model) { this.group.remove(p.group); p = undefined; }
      if (!p) {
        const car = proxyCar(v.model);
        p = { ...car, model: v.model };
        this.proxies.set(v.id, p);
        this.group.add(p.group);
      }
      this._place(v.id);
      this._paint(v.id);
    }
    for (const [id, p] of this.proxies) {
      if (live.has(id)) continue;
      this.group.remove(p.group);
      this.proxies.delete(id);
    }
  }

  _place(id) {
    const p = this.proxies.get(id), v = this.doc.vehicle(id);
    if (!p || !v) return;
    const pose = this.preview.get(id) ?? v;
    p.group.position.set(pose.position[0], pose.position[1], pose.position[2]);
    p.group.rotation.set(0, pose.yaw, 0);
  }

  _paint(id) {
    const v = this.doc.vehicle(id);
    if (!v) return;
    const c = new THREE.Color(v.color);
    if (this.selected.has(id)) c.lerp(SELECT_TINT, SELECT_MIX);
    this.proxies.get(id)?.paint.color.copy(c);
    const skin = this.skins.get(id);
    if (skin) /** @type {THREE.MeshStandardMaterial} */ (skin.material).color.copy(c);
  }

  /** @param {Set<string>} ids */
  setSelected(ids) {
    const before = this.selected;
    this.selected = new Set([...ids].filter((id) => this.doc.vehicle(id)));
    for (const id of new Set([...before, ...this.selected])) this._paint(id);
  }

  /** @param {string} id @param {VehiclePose} pose */
  setPreview(id, pose) {
    this.preview.set(id, pose);
    this._place(id);
  }

  clearPreview() {
    const ids = [...this.preview.keys()];
    this.preview.clear();
    for (const id of ids) this._place(id);
  }

  /**
   * Live skins from the World's latest read (proxies hidden while they show). Returns true
   * when something changed and the frame must be drawn again.
   */
  update() {
    const skins = this.sim.state === 'edit' ? null : this.sim.vehicleSkins?.();
    if (!skins) {
      if (!this.skins.size && this._seenSkin === -1) return false;
      for (const m of this.skins.values()) { this.group.remove(m); m.geometry.dispose(); }
      this.skins.clear();
      this._seenSkin = -1;
      this._skinWorld = null;
      for (const p of this.proxies.values()) p.group.visible = true;
      return true;
    }
    // A new World (a rebuild after an edit) brings new arrays: start the meshes again.
    if (this._skinWorld !== skins.positions) {
      for (const m of this.skins.values()) { this.group.remove(m); m.geometry.dispose(); }
      this.skins.clear();
      this._skinWorld = skins.positions;
      this._seenSkin = -1;
    }
    if (skins.version === this._seenSkin) return false;
    this._seenSkin = skins.version;
    for (const v of skins.vehicles) {
      let mesh = this.skins.get(v.id);
      if (!mesh) {
        mesh = skinMesh(v.nodes, v.triangles);
        this.skins.set(v.id, mesh);
        this.group.add(mesh);
        this._paint(v.id);
      }
      const attr = /** @type {THREE.BufferAttribute} */ (mesh.geometry.getAttribute('position'));
      /** @type {Float32Array} */ (attr.array).set(skins.positions.subarray(v.nodeOffset * 3, (v.nodeOffset + v.nodes) * 3));
      attr.needsUpdate = true;
      const proxy = this.proxies.get(v.id);
      if (proxy) proxy.group.visible = false;
    }
    return true;
  }

  /** Where a vehicle is drawn now: its live state while a World has read it, else the document's. @returns {VehiclePose | null} */
  poseOf(id) {
    const v = this.doc.vehicle(id);
    if (!v) return null;
    if (this.sim.state !== 'edit') {
      const s = this.sim.vehicleStates?.().find((x) => x.id === id);
      if (s?.live) return { position: [s.position[0], s.position[1] - VEHICLE_MODELS[v.model].size[1] / 2, s.position[2]], yaw: s.yaw };
    }
    return this.preview.get(id) ?? { position: [...v.position], yaw: v.yaw };
  }

  /** The nearest vehicle under a world ray. @param {Vec3} origin @param {Vec3} dir */
  pick(origin, dir) {
    const list = this.doc.scene.vehicles.map((v) => {
      const p = /** @type {VehiclePose} */ (this.poseOf(v.id));
      return { id: v.id, position: p.position, yaw: p.yaw, size: VEHICLE_MODELS[v.model].size };
    });
    return pickVehicle(list, origin, dir);
  }

  /** Expands `box` by each listed vehicle's bounds (every vehicle when ids is absent). @param {THREE.Box3} box @param {string[]} [ids] */
  expand(box, ids) {
    const list = ids ? ids.filter((id) => this.doc.vehicle(id)) : this.doc.scene.vehicles.map((v) => v.id);
    for (const id of list) {
      const v = /** @type {any} */ (this.doc.vehicle(id)), p = /** @type {VehiclePose} */ (this.poseOf(id));
      const [len, height, width] = VEHICLE_MODELS[v.model].size, r = Math.hypot(len, width) / 2;
      box.expandByPoint(new THREE.Vector3(p.position[0] - r, p.position[1], p.position[2] - r));
      box.expandByPoint(new THREE.Vector3(p.position[0] + r, p.position[1] + height, p.position[2] + r));
    }
  }
}
