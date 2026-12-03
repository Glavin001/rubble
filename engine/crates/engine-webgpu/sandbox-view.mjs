// @ts-check
// The sandbox's viewport (sandbox.html): three.js draws the scene document, or the World's
// poses while the sim runs. One InstancedMesh per shape kind keeps 10,000 objects to a few
// draw calls. three's WebGPURenderer runs on its own device (not the World's: the World
// exists only while playing) and falls back to WebGL2 by itself where WebGPU is missing
// (its constructor sets `getFallback` unless `forceWebGL`), so the editor draws everywhere.
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { pickRayHit } from './sandbox-pick.mjs';
import { VehicleLayer } from './sandbox-view-vehicles.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {import('./sandbox-world.mjs').Sim} Sim */
/** @typedef {[number, number, number]} Vec3 */
/** @typedef {[number, number, number, number]} Quat */
/** @typedef {'box' | 'sphere' | 'capsule'} Kind */

const SELECT_TINT = new THREE.Color('#ffc640');
const SELECT_MIX = 0.55;
const BACKGROUND = 0x161a22;

/** One instanced mesh and the object id behind each instance. */
class Batch {
  /** @param {THREE.BufferGeometry} geometry @param {THREE.Material} material @param {number} per instances per object */
  constructor(geometry, material, per) {
    this.geometry = geometry;
    this.material = material;
    this.per = per;
    this.capacity = 0;
    /** @type {THREE.InstancedMesh | null} */
    this.mesh = null;
    /** @type {string[]} */
    this.ids = [];
  }
  /** Sizes the mesh for `n` objects; returns true when it was replaced (the caller re-adds it). */
  ensure(n, parent) {
    const need = n * this.per;
    if (this.mesh && need <= this.capacity) {
      this.mesh.count = need;
      this.mesh.visible = need > 0;
      return false;
    }
    if (this.mesh) { parent.remove(this.mesh); this.mesh.dispose(); }
    this.capacity = 2 ** Math.ceil(Math.log2(Math.max(64, need)));
    const mesh = new THREE.InstancedMesh(this.geometry, this.material, this.capacity);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.setColorAt(0, new THREE.Color(1, 1, 1)); // allocates instanceColor
    mesh.castShadow = mesh.receiveShadow = true;
    // Instances move every frame while playing: the mesh's bounds would go stale.
    mesh.frustumCulled = false;
    mesh.count = need;
    mesh.visible = need > 0;
    parent.add(mesh);
    this.mesh = mesh;
    return true;
  }
}

const _m = new THREE.Matrix4(), _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _s = new THREE.Vector3();
const _v = new THREE.Vector3(), _c = new THREE.Color();

export class View {
  /** @param {HTMLElement} container @param {SceneDoc} doc @param {Sim} sim */
  constructor(container, doc, sim) {
    this.container = container;
    this.doc = doc;
    this.sim = sim;
    /** @type {string[]} */
    this._selection = [];
    /** The same ids as a set: colouring 10,000 objects asks once per object. */
    this._selected = new Set();
    /** @type {Set<(ids: string[]) => void>} */
    this._selectionListeners = new Set();
    /** @type {Map<string, { kind: Kind, index: number }>} */
    this._where = new Map();
    /** Poses shown instead of the document's while a gizmo drag is in progress. @type {Map<string, { position: Vec3, rotation: Quat }>} */
    this._preview = new Map();
    this._dirty = true;
    this._raf = 0;
    this._seenPose = -1;
    this._seenBuild = -1;
    /** @type {'translate' | 'rotate' | 'none'} */
    this._gizmoMode = 'translate';
    /** 'WebGPU' or 'WebGL2', once init() ran. */
    this.backend = '';
    /** @type {(() => void)[]} */
    this._off = [];
    /** The vehicle the camera follows while playing (null: the orbit camera is free). @type {string | null} */
    this.follow = null;
  }

  async init() {
    const renderer = new THREE.WebGPURenderer({ antialias: true });
    await renderer.init();
    this.renderer = renderer;
    this.backend = /** @type {any} */ (renderer.backend).isWebGPUBackend ? 'WebGPU' : 'WebGL2';
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    const canvas = renderer.domElement;
    canvas.style.cssText = 'display:block;width:100%;height:100%;touch-action:none;outline:none';
    canvas.tabIndex = 0;
    this.container.prepend(canvas);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BACKGROUND);
    // The ground fades into the background instead of ending at a hard horizon line.
    scene.fog = new THREE.Fog(BACKGROUND, 80, 260);
    scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a3428, 1.4));
    const sun = new THREE.DirectionalLight(0xfff3e0, 2.4);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0005;
    scene.add(sun, sun.target);
    this.scene = scene;
    this.sun = sun;

    this.camera = new THREE.PerspectiveCamera(50, 1, 0.05, 5000);
    const orbit = new OrbitControls(this.camera, canvas);
    orbit.enableDamping = true;
    orbit.addEventListener('change', () => { this._dirty = true; });
    // The camera is part of the document (saved with it), recorded when a drag ends.
    orbit.addEventListener('end', () => this._storeCamera());
    this.orbit = orbit;

    this._makeGround();
    this._makeBatches();
    this.vehicles = new VehicleLayer(scene, this.doc, this.sim);
    this._makeGizmo(canvas);
    this._makeJointLines();
    this._bindPicking(canvas);

    this._applyCamera(this.doc.scene.camera);
    this._rebuild();
    this._off.push(this.doc.subscribe((c) => this._onDoc(c)));
    this._off.push(this.sim.subscribe(() => { this._dirty = true; this._syncGizmo(); }));

    const resize = new ResizeObserver(() => this._resize());
    resize.observe(this.container);
    this._off.push(() => resize.disconnect());
    this._resize();
    const loop = () => { this._raf = requestAnimationFrame(loop); this._frame(); };
    loop();
  }

  _makeGround() {
    // The grid is a texture on the ground plane rather than line geometry: thin GL lines
    // vanish on some WebGL2 rasterisers (SwiftShader drew none), and the texture's mipmaps
    // fade distant lines instead of aliasing them. One tile is 10 m: a line every metre and a
    // brighter one every 10 m.
    const size = 256, canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext('2d'));
    g.fillStyle = '#2a303b';
    g.fillRect(0, 0, size, size);
    g.fillStyle = '#3a4250';
    for (let i = 1; i < 10; i++) {
      g.fillRect(Math.round((i * size) / 10), 0, 1, size);
      g.fillRect(0, Math.round((i * size) / 10), size, 1);
    }
    g.fillStyle = '#566175';
    g.fillRect(0, 0, 2, size);
    g.fillRect(0, 0, size, 2);
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(40, 40);
    tex.anisotropy = 8;
    tex.colorSpace = THREE.SRGBColorSpace;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.95 }));
    plane.rotation.x = -Math.PI / 2;
    plane.receiveShadow = true;
    const ground = new THREE.Group();
    ground.add(plane);
    this.scene.add(ground);
    this.groundPlane = plane;
    this.ground = ground;
  }

  _makeBatches() {
    const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6, metalness: 0.05 });
    const capsuleBody = new THREE.CylinderGeometry(1, 1, 1, 24, 1, true);
    /** @type {Record<string, Batch>} */
    this.batches = {
      box: new Batch(new THREE.BoxGeometry(1, 1, 1), mat, 1),
      sphere: new Batch(new THREE.SphereGeometry(1, 28, 18), mat, 1),
      // A capsule is a cylinder and two sphere caps: each scales uniformly or along one axis,
      // so any radius and length share one mesh (a scaled capsule would stretch its caps).
      capsuleBody: new Batch(capsuleBody, mat, 1),
      capsuleCap: new Batch(new THREE.SphereGeometry(1, 24, 14), mat, 2),
    };
    this.objects = new THREE.Group();
    this.scene.add(this.objects);
  }

  _makeGizmo(canvas) {
    const gizmo = new TransformControls(this.camera, canvas);
    gizmo.setSize(0.9);
    this.pivot = new THREE.Object3D();
    this.scene.add(this.pivot);
    this.scene.add(gizmo.getHelper());
    gizmo.addEventListener('dragging-changed', (e) => {
      this.orbit.enabled = !e.value;
      if (e.value) this._beginDrag();
      else this._endDrag();
    });
    gizmo.addEventListener('objectChange', () => this._dragMoved());
    gizmo.addEventListener('change', () => { this._dirty = true; });
    this.gizmo = gizmo;
  }

  _makeJointLines() {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    this.jointLines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0x7fd4ff }));
    this.jointLines.frustumCulled = false;
    this.scene.add(this.jointLines);
  }

  // ---------------------------------------------------------------- document -> instances
  _onDoc(c) {
    if (c.camera && !this._storingCamera) this._applyCamera(this.doc.scene.camera);
    if (c.reset || c.added?.length || c.removed?.length) this._rebuild();
    else if (c.updated?.length) {
      // A shape kind change moves the object to another batch: rebuild then.
      let moved = false;
      for (const id of c.updated) {
        const o = this.doc.object(id), w = this._where.get(id);
        if (!o || !w || w.kind !== o.shape.type) { moved = true; break; }
      }
      if (moved) this._rebuild();
      else for (const id of c.updated) this._writeObject(this.doc.object(id), true);
      this._flagUpdates();
    }
    if (c.ground || c.reset) this._placeGround();
    if (c.joints || c.reset || c.removed?.length || c.updated?.length) this._jointsDirty = true;
    if (c.vehicles || c.reset) {
      this.vehicles.sync();
      this._fitShadow();
    }
    if (this.follow && !this.doc.vehicle(this.follow)) this.follow = null;
    const pruned = this._selection.filter((id) => this._has(id));
    if (pruned.length !== this._selection.length) this._setSelection(pruned);
    else this._syncGizmo();
    this._dirty = true;
  }

  _placeGround() {
    const g = this.doc.scene.ground;
    this.ground.position.y = g.kind === 'plane' ? g.y : 0;
    this.groundPlane.visible = g.kind === 'plane';
  }

  /** Every instance from the document (counts or membership changed). */
  _rebuild() {
    const objects = this.doc.scene.objects;
    /** @type {Record<Kind, string[]>} */
    const lists = { box: [], sphere: [], capsule: [] };
    this._where = new Map();
    for (const o of objects) {
      const list = lists[o.shape.type];
      this._where.set(o.id, { kind: o.shape.type, index: list.length });
      list.push(o.id);
    }
    const b = this.batches;
    b.box.ensure(lists.box.length, this.objects);
    b.sphere.ensure(lists.sphere.length, this.objects);
    b.capsuleBody.ensure(lists.capsule.length, this.objects);
    b.capsuleCap.ensure(lists.capsule.length, this.objects);
    b.box.ids = lists.box;
    b.sphere.ids = lists.sphere;
    b.capsuleBody.ids = lists.capsule;
    b.capsuleCap.ids = lists.capsule;
    for (const o of objects) this._writeObject(o, true);
    this.vehicles.sync();
    this._flagUpdates();
    this._placeGround();
    this._fitShadow();
    this._jointsDirty = true;
    this._seenBuild = -1;
    this._dirty = true;
  }

  _flagUpdates() {
    for (const b of Object.values(this.batches)) {
      if (!b.mesh) continue;
      b.mesh.instanceMatrix.needsUpdate = true;
      if (b.mesh.instanceColor) b.mesh.instanceColor.needsUpdate = true;
    }
  }

  /**
   * One object's instance matrices (from `pose`, else a drag preview, else the document)
   * and, when `colour` is set, its colour with the selection tint.
   * @param {any} o @param {boolean} colour @param {{ position: ArrayLike<number>, rotation: ArrayLike<number> }} [pose]
   */
  _writeObject(o, colour, pose) {
    const w = this._where.get(o.id);
    if (!w) return;
    const p = pose ?? this._preview.get(o.id) ?? o;
    _p.set(p.position[0], p.position[1], p.position[2]);
    _q.set(p.rotation[0], p.rotation[1], p.rotation[2], p.rotation[3]);
    const s = o.shape, b = this.batches;
    if (s.type === 'box') {
      _m.compose(_p, _q, _s.set(2 * s.half[0], 2 * s.half[1], 2 * s.half[2]));
      b.box.mesh.setMatrixAt(w.index, _m);
    } else if (s.type === 'sphere') {
      _m.compose(_p, _q, _s.setScalar(s.radius));
      b.sphere.mesh.setMatrixAt(w.index, _m);
    } else {
      _m.compose(_p, _q, _s.set(s.radius, 2 * s.halfLen, s.radius));
      b.capsuleBody.mesh.setMatrixAt(w.index, _m);
      _s.setScalar(s.radius);
      for (const k of [0, 1]) {
        _v.set(0, k ? -s.halfLen : s.halfLen, 0).applyQuaternion(_q).add(_p);
        _m.compose(_v, _q, _s);
        b.capsuleCap.mesh.setMatrixAt(2 * w.index + k, _m);
      }
    }
    if (!colour && pose) return;
    _c.set(o.color);
    if (this._selected.has(o.id)) _c.lerp(SELECT_TINT, SELECT_MIX);
    if (s.type === 'box') b.box.mesh.setColorAt(w.index, _c);
    else if (s.type === 'sphere') b.sphere.mesh.setColorAt(w.index, _c);
    else {
      b.capsuleBody.mesh.setColorAt(w.index, _c);
      b.capsuleCap.mesh.setColorAt(2 * w.index, _c);
      b.capsuleCap.mesh.setColorAt(2 * w.index + 1, _c);
    }
  }

  /** The pose an object is drawn at now: the World's while it exists, else the document's. */
  _poseOf(o) {
    const slot = this.sim.state === 'edit' ? -1 : this.sim.slotOf(o.id);
    if (slot < 0) return this._preview.get(o.id) ?? o;
    const t = this.sim.poseTable;
    return { position: t.subarray(slot * 7, slot * 7 + 3), rotation: t.subarray(slot * 7 + 3, slot * 7 + 7) };
  }

  /** Instances from the World's poses when they changed (or back to the document's after a reset). */
  _syncPoses() {
    const sim = this.sim;
    if (sim.poseVersion === this._seenPose && sim.buildVersion === this._seenBuild) return;
    this._seenPose = sim.poseVersion;
    this._seenBuild = sim.buildVersion;
    for (const o of this.doc.scene.objects) this._writeObject(o, false, this._poseOf(o));
    for (const b of Object.values(this.batches)) if (b.mesh) b.mesh.instanceMatrix.needsUpdate = true;
    this._jointsDirty = true;
    this._dirty = true;
  }

  _updateJointLines() {
    if (!this._jointsDirty) return;
    this._jointsDirty = false;
    const joints = this.doc.scene.joints;
    const geo = this.jointLines.geometry;
    let attr = /** @type {THREE.BufferAttribute} */ (geo.getAttribute('position'));
    if (attr.count < joints.length * 2) {
      attr = new THREE.BufferAttribute(new Float32Array(2 ** Math.ceil(Math.log2(joints.length * 2)) * 3), 3);
      geo.setAttribute('position', attr);
    }
    const arr = /** @type {Float32Array} */ (attr.array);
    joints.forEach((j, i) => {
      const a = this.doc.object(j.a), b = this.doc.object(j.b);
      if (!a || !b) return;
      arr.set(this._poseOf(a).position, i * 6);
      arr.set(this._poseOf(b).position, i * 6 + 3);
    });
    geo.setDrawRange(0, joints.length * 2);
    attr.needsUpdate = true;
    this.jointLines.visible = joints.length > 0;
  }

  /** The sun's shadow box covers the scene's objects (at least 20 m around the origin). */
  _fitShadow() {
    let r = 20, cx = 0, cz = 0;
    const objs = [...this.doc.scene.objects, ...this.doc.scene.vehicles];
    if (objs.length) {
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (const o of objs) {
        minX = Math.min(minX, o.position[0]); maxX = Math.max(maxX, o.position[0]);
        minZ = Math.min(minZ, o.position[2]); maxZ = Math.max(maxZ, o.position[2]);
      }
      cx = (minX + maxX) / 2; cz = (minZ + maxZ) / 2;
      r = Math.max(20, Math.hypot(maxX - minX, maxZ - minZ) / 2 + 8);
    }
    const sun = this.sun;
    sun.position.set(cx + r * 0.6, r * 1.6, cz + r * 0.8);
    sun.target.position.set(cx, 0, cz);
    const s = sun.shadow.camera;
    s.left = s.bottom = -r;
    s.right = s.top = r;
    s.near = 0.1;
    s.far = r * 5;
    s.updateProjectionMatrix();
  }

  // ---------------------------------------------------------------- frame loop
  _frame() {
    if (!this.renderer) return;
    if (this.vehicles.update()) this._dirty = true;
    this._followVehicle();
    if (this.orbit.update()) this._dirty = true;
    this._syncPoses();
    this._updateJointLines();
    if (!this._dirty) return;
    this._dirty = false;
    this.renderer.render(this.scene, this.camera);
  }

  _resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h || !this.renderer) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this._dirty = true;
    // Draw now: a resized canvas is cleared, and the next frame may be a while away.
    this.renderer.render(this.scene, this.camera);
  }

  // ---------------------------------------------------------------- selection and picking
  /** @returns {string[]} */
  get selection() { return [...this._selection]; }

  /** An object or a vehicle of the document. */
  _has(id) { return Boolean(this.doc.object(id) || this.doc.vehicle(id)); }

  /** @param {string[]} ids objects and/or vehicles @param {{ additive?: boolean }} [opts] */
  select(ids, { additive = false } = {}) {
    const valid = ids.filter((id) => this._has(id));
    let next;
    if (additive) {
      next = [...this._selection];
      for (const id of valid) {
        const i = next.indexOf(id);
        if (i >= 0) next.splice(i, 1);
        else next.push(id);
      }
    } else next = [...new Set(valid)];
    this._setSelection(next);
  }

  /** @param {(ids: string[]) => void} fn */
  onSelection(fn) {
    this._selectionListeners.add(fn);
    return () => { this._selectionListeners.delete(fn); };
  }

  _setSelection(next) {
    const before = this._selection;
    this._selection = next;
    this._selected = new Set(next);
    // Re-colour only the objects whose selection changed.
    for (const id of new Set([...before, ...next])) {
      const o = this.doc.object(id);
      if (o) this._writeObject(o, true, this._poseOf(o));
    }
    this.vehicles.setSelected(this._selected);
    this._flagUpdates();
    this._syncGizmo();
    this._dirty = true;
    for (const fn of this._selectionListeners) {
      try { fn(this.selection); } catch (e) { console.error('sandbox selection listener:', e); }
    }
  }

  _bindPicking(canvas) {
    let down = null;
    canvas.addEventListener('pointerdown', (e) => {
      // A press on the gizmo's handles drags it; it is not a pick.
      down = e.button === 0 && !this.gizmo.dragging && this.gizmo.axis === null ? { x: e.clientX, y: e.clientY } : null;
    });
    canvas.addEventListener('pointerup', (e) => {
      if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
      down = null;
      const id = this.pick(e.clientX, e.clientY);
      const additive = e.shiftKey || e.ctrlKey || e.metaKey;
      if (id) this.select([id], { additive });
      else if (!additive) this.select([]);
    });
  }

  /** The id of the object or vehicle under a client point (or null): analytic ray tests against each shape. */
  pick(clientX, clientY) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const o = ray.ray.origin, d = ray.ray.direction;
    /** @type {Vec3} */
    const origin = [o.x, o.y, o.z], dir = /** @type {Vec3} */ ([d.x, d.y, d.z]);
    const obj = pickRayHit(this.doc.scene.objects, origin, dir, (x) => this._poseOf(x));
    const car = this.vehicles.pick(origin, dir);
    return car.t < obj.t ? car.id : obj.id;
  }

  // ---------------------------------------------------------------- gizmo
  /** @param {'translate' | 'rotate' | 'none'} mode */
  setGizmo(mode) {
    this._gizmoMode = mode;
    this._syncGizmo();
  }

  get gizmoMode() { return this._gizmoMode; }

  /**
   * The gizmo sits on the selection's centre in edit mode (rotation: a single object's own
   * axes). A vehicle stands on the ground and turns only about +Y: with one selected, the
   * gizmo moves on the ground plane and rotates about Y alone, for the whole selection.
   */
  _syncGizmo() {
    if (!this.gizmo || this.gizmo.dragging) return;
    const objs = this._selection.map((id) => this.doc.object(id)).filter(Boolean);
    const cars = this._selection.map((id) => this.doc.vehicle(id)).filter(Boolean);
    const all = [...objs, ...cars];
    if (this._gizmoMode === 'none' || !all.length || this.sim.state !== 'edit') {
      this.gizmo.detach();
      this._dirty = true;
      return;
    }
    const c = [0, 0, 0];
    for (const o of all) for (let k = 0; k < 3; k++) c[k] += o.position[k] / all.length;
    this.pivot.position.set(c[0], c[1], c[2]);
    if (objs.length === 1 && !cars.length) this.pivot.quaternion.set(...objs[0].rotation);
    else if (cars.length === 1 && !objs.length) this.pivot.quaternion.setFromAxisAngle(_v.set(0, 1, 0), cars[0].yaw);
    else this.pivot.quaternion.identity();
    this.pivot.updateMatrixWorld();
    const ground = cars.length > 0;
    this.gizmo.showX = this.gizmo.showZ = !(ground && this._gizmoMode === 'rotate');
    this.gizmo.showY = !(ground && this._gizmoMode === 'translate');
    this.gizmo.setMode(this._gizmoMode);
    this.gizmo.setSpace(all.length === 1 && this._gizmoMode === 'rotate' ? 'local' : 'world');
    this.gizmo.attach(this.pivot);
    this._dirty = true;
  }

  _beginDrag() {
    this._drag = {
      pos: this.pivot.position.clone(),
      quat: this.pivot.quaternion.clone(),
      items: this._selection.map((id) => this.doc.object(id)).filter(Boolean).map((o) => ({ id: o.id, position: o.position, rotation: o.rotation })),
      cars: this._selection.map((id) => this.doc.vehicle(id)).filter(Boolean).map((v) => ({ id: v.id, position: v.position, yaw: v.yaw })),
    };
  }

  /** Where each dragged vehicle is: moved with the pivot, turned by its turn about Y. */
  _dragCars() {
    const d = this._drag;
    const dq = this.pivot.quaternion.clone().multiply(d.quat.clone().invert());
    // A vehicle's gizmo turns about Y only, so dq is a turn about Y: its angle is the yaw change.
    const turn = 2 * Math.atan2(dq.y, dq.w);
    return d.cars.map((it) => {
      const p = new THREE.Vector3(...it.position).sub(d.pos).applyQuaternion(dq).add(this.pivot.position);
      return { id: it.id, position: /** @type {Vec3} */ ([p.x, it.position[1] + (this.pivot.position.y - d.pos.y), p.z]), yaw: it.yaw + turn };
    });
  }

  /** Where each dragged object is for the pivot's current pose. */
  _dragItems() {
    const d = this._drag;
    const dq = this.pivot.quaternion.clone().multiply(d.quat.clone().invert());
    return d.items.map((it) => {
      const p = new THREE.Vector3(...it.position).sub(d.pos).applyQuaternion(dq).add(this.pivot.position);
      const q = dq.clone().multiply(new THREE.Quaternion(...it.rotation)).normalize();
      return { id: it.id, position: /** @type {Vec3} */ (p.toArray()), rotation: /** @type {Quat} */ (q.toArray()) };
    });
  }

  _dragMoved() {
    if (!this._drag) return;
    for (const it of this._dragItems()) {
      this._preview.set(it.id, it);
      this._writeObject(this.doc.object(it.id), false, it);
    }
    for (const it of this._dragCars()) this.vehicles.setPreview(it.id, it);
    this._flagUpdates();
    this._jointsDirty = true;
    this._dirty = true;
  }

  /** A finished drag is one document op. */
  _endDrag() {
    if (!this._drag) return;
    const items = this._dragItems(), cars = this._dragCars();
    const moved = this._preview.size > 0 || this.vehicles.preview.size > 0;
    this._drag = null;
    this._preview.clear();
    this.vehicles.clearPreview();
    if (!moved) return;
    // One undo step: the objects' transform and one updateVehicles per vehicle (each has its own pose).
    /** @type {any[]} */
    const ops = items.length ? [{ op: 'transform', items }] : [];
    for (const c of cars) ops.push({ op: 'updateVehicles', ids: [c.id], patch: { position: c.position, yaw: c.yaw } });
    try {
      this.doc.applyAll(ops, this._gizmoMode === 'rotate' ? 'Rotate' : 'Move');
    } catch (e) {
      console.warn('sandbox gizmo:', e);
      this._rebuild();
    }
  }

  // ---------------------------------------------------------------- camera
  /** @returns {{ position: Vec3, target: Vec3 }} */
  getCamera() {
    return { position: /** @type {Vec3} */ (this.camera.position.toArray()), target: /** @type {Vec3} */ (this.orbit.target.toArray()) };
  }

  /** Moves the camera and records it in the document (not an undo step). */
  setCamera({ position, target }) {
    this._applyCamera({ position: position ?? this.getCamera().position, target: target ?? this.getCamera().target });
    this._storeCamera();
  }

  _applyCamera(cam) {
    if (!cam || !this.camera) return;
    this.camera.position.set(...cam.position);
    this.orbit.target.set(...cam.target);
    this.orbit.update();
    this._dirty = true;
  }

  _storeCamera() {
    // A click (or a gizmo drag) ends an orbit gesture without moving the camera: no change.
    const cam = this.getCamera(), was = this.doc.scene.camera;
    const same = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-6);
    if (same(cam.position, was.position) && same(cam.target, was.target)) return;
    this._storingCamera = true;
    try {
      this.doc.apply({ op: 'setCamera', camera: this.getCamera() });
    } catch (e) {
      console.warn('sandbox camera:', e);
    } finally {
      this._storingCamera = false;
    }
  }

  /** Frame the given objects (or every object): keeps the view direction, fits their bounds. @param {string[]} [ids] */
  frame(ids) {
    const objs = (ids?.length ? ids.map((id) => this.doc.object(id)) : this.doc.scene.objects).filter(Boolean);
    const box = new THREE.Box3();
    this.vehicles.expand(box, ids?.length ? ids : undefined);
    for (const o of objs) {
      const p = this._poseOf(o).position, s = o.shape;
      const r = s.type === 'box' ? Math.hypot(...s.half) : s.type === 'sphere' ? s.radius : s.radius + s.halfLen;
      box.expandByPoint(_v.set(p[0] - r, p[1] - r, p[2] - r));
      box.expandByPoint(_v.set(p[0] + r, p[1] + r, p[2] + r));
    }
    if (box.isEmpty()) box.set(new THREE.Vector3(-3, 0, -3), new THREE.Vector3(3, 3, 3));
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const fov = (this.camera.fov * Math.PI) / 180;
    const fit = Math.min(fov, 2 * Math.atan(Math.tan(fov / 2) * this.camera.aspect));
    const dist = Math.max(1, sphere.radius / Math.sin(fit / 2)) * 1.15;
    const dir = this.camera.position.clone().sub(this.orbit.target).normalize();
    if (!Number.isFinite(dir.x)) dir.set(0.6, 0.45, 0.65).normalize();
    const pos = sphere.center.clone().addScaledVector(dir, dist);
    this.setCamera({ position: /** @type {Vec3} */ (pos.toArray()), target: /** @type {Vec3} */ (sphere.center.toArray()) });
  }

  /**
   * Follow a vehicle while playing: the camera keeps its offset from the car and turns with
   * it, so the view looks along the way it drives (the orbit still works around it).
   * @param {string | null} id
   */
  setFollow(id) {
    this.follow = id && this.doc.vehicle(id) ? id : null;
    this._followYaw = null;
    this._dirty = true;
  }

  _followVehicle() {
    if (!this.follow || this.sim.state === 'edit') { this._followYaw = null; return; }
    const pose = this.vehicles.poseOf(this.follow);
    if (!pose) return;
    const target = new THREE.Vector3(pose.position[0], pose.position[1] + 1, pose.position[2]);
    if (this._followYaw == null) {
      // First frame: put the camera behind and above the car.
      const back = new THREE.Vector3(-Math.sin(pose.yaw), 0, -Math.cos(pose.yaw));
      this.camera.position.copy(target).addScaledVector(back, 9).add(_v.set(0, 3.5, 0));
    } else {
      // Then carry it with the car: translate by the car's move, turn by its turn.
      const turn = pose.yaw - this._followYaw;
      const off = this.camera.position.clone().sub(this.orbit.target).applyAxisAngle(_v.set(0, 1, 0), turn);
      this.camera.position.copy(target).add(off);
    }
    this.orbit.target.copy(target);
    this._followYaw = pose.yaw;
    this._dirty = true;
  }

  /** A PNG data URL of the viewport as drawn now. */
  async screenshot() {
    // Drawn and read in one task: the canvas keeps no drawing buffer between frames.
    this.vehicles.update();
    this._syncPoses();
    this._updateJointLines();
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL('image/png');
  }

  dispose() {
    cancelAnimationFrame(this._raf);
    for (const off of this._off) off();
    this.gizmo?.dispose();
    this.orbit?.dispose();
    this.renderer?.dispose();
    this.renderer?.domElement.remove();
  }
}
