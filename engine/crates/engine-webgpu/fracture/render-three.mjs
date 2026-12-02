// three.js draw of the fracture lab (and the pages built on it: compare, Broadside, the
// timber yard), the same interface as render.mjs. The scene's render vertices come from
// Rust (engine-fracture: body-local position, normal, colour and body id, 10 floats each);
// each vertex is posed in TSL from the live body records (the World's body buffer, or the
// stress models' pose stream), read in place on the World's device. The camera is Rust's
// (engine-fracture view.rs `Orbit`: orbit, first-person walk and fly, shot rays); three.js
// draws from its eye with lights, shadows and PBR.
import * as THREE from 'three/webgpu';
import {
  storage, attribute, instanceIndex, vertexIndex, vec3, vec4, float, uint, varying, uniform, select, mix, normalize, cross,
  dot, length, abs, fract, sin, cos, positionWorld, smoothstep, max, min, step, floatBitsToUint, cameraViewMatrix,
} from 'three/tsl';
import { Orbit, IndexedMesh, sceneHandle } from './wasm.mjs';
import { attachCameraInput } from './camera-input.mjs';
import { externalStorage, BODY_VEC4 } from '../rubble-three.mjs';

const JOINT_WORDS = 72, JOINT_FLAG_BROKEN = 1;
const qrot = (q, v) => v.add(cross(q.xyz, cross(q.xyz, v).add(v.mul(q.w))).mul(2));
const qconj = (q) => vec4(q.xyz.negate(), q.w);
const qmul = (a, b) => vec4(
  b.xyz.mul(a.w).add(a.xyz.mul(b.w)).add(cross(a.xyz, b.xyz)),
  a.w.mul(b.w).sub(dot(a.xyz, b.xyz)),
);

// The bodies view's colour of `slot` (fracture_draw.slang `slotColor`): hues a golden-ratio
// step apart.
const slotColor = (slot) => {
  const h = fract(float(slot).mul(0.6180339887)).mul(6);
  const s = 0.62, v = 0.92, f = fract(h);
  const p = v * (1 - s), q = float(v).mul(float(1).sub(f.mul(s))), t = float(v).mul(float(1).sub(float(1).sub(f).mul(s)));
  const k = h.floor();
  return select(k.lessThan(1), vec3(v, t, p), select(k.lessThan(2), vec3(q, v, p), select(k.lessThan(3), vec3(p, v, t),
    select(k.lessThan(4), vec3(p, q, v), select(k.lessThan(5), vec3(t, p, v), vec3(v, p, q))))));
};
// Load over strength as a colour (fracture_draw.slang `stressColor`).
const stressColor = (u) => {
  const t = u.clamp(0, 1).mul(4);
  const c = [vec3(0.10, 0.32, 0.86), vec3(0.10, 0.74, 0.86), vec3(0.30, 0.82, 0.36), vec3(0.96, 0.84, 0.16), vec3(0.93, 0.36, 0.10)];
  return select(t.lessThan(1), mix(c[0], c[1], t), select(t.lessThan(2), mix(c[1], c[2], t.sub(1)), select(t.lessThan(3), mix(c[2], c[3], t.sub(2)), mix(c[3], c[4], t.sub(3)))));
};

export async function createRenderer(device, canvas, simulation, scene, onShoot = () => {}) {
  const renderer = new THREE.WebGPURenderer({ device, canvas, antialias: true });
  await renderer.init();
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap; // r186 WebGPURenderer has no PCFSoftShadowMap (it fell back to this with a warning)
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const view = new THREE.Scene();
  const extent = Math.max(10, scene.extent ?? 50);
  view.backgroundNode = mix(vec3(0.72, 0.78, 0.84), vec3(0.36, 0.52, 0.72), smoothstep(0, 0.6, normalize(positionWorld).y));
  view.background = new THREE.Color(0xb7c6d6);
  view.fog = new THREE.Fog(0xb7c6d6, extent * 4, extent * 30);
  view.add(new THREE.HemisphereLight(0xe8f0ff, 0x4a4032, 1.3));
  const sun = new THREE.DirectionalLight(0xfff1dc, 2.6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.0005;
  sun.position.set(-0.5 * extent * 2, extent * 2, 0.7 * extent * 2);
  const sc = sun.shadow.camera;
  sc.left = sc.bottom = -extent * 1.2; sc.right = sc.top = extent * 1.2; sc.near = 0.1; sc.far = extent * 8;
  view.add(sun, sun.target);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.02, 1000);

  // Owned GPU buffers allocated by this renderer (destroyed in dispose()).
  const ownedBuffers = [];
  const makeBuffer = (data, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
    const byteLength = Math.max(16, data.byteLength);
    const buf = device.createBuffer({ size: byteLength, usage });
    if (data.byteLength) device.queue.writeBuffer(buf, 0, data);
    ownedBuffers.push(buf);
    return buf;
  };

  // The body records the vertices are posed from; a buffer can be replaced as it grows.
  const tg = simulation.thresholdGpu ?? null;
  const bodyBufferOf = () => tg?.bodies ?? simulation.renderBodyBuffer ?? simulation.bodyBuffer;
  // A lab run's body records stay one buffer for the run (lab-sim.mjs).
  const bodies = externalStorage(renderer, bodyBufferOf(), 'vec4');
  const joints = simulation.jointBuffer ? externalStorage(renderer, simulation.jointBuffer, 'uint') : null;
  const jointsPerCopy = simulation.jointBuffer && scene.jointCount ? scene.jointCount / (scene.copies || 1) : 0;
  const stride = scene.instanceStride || 0;
  const colorMode = uniform(0, 'uint');
  const poseStream = simulation.poseDraw ? 1 : 0;

  // Threshold GPU-direct chunk indirection (used by range pages sharing the simulation device).
  const tgChunkBody = tg ? externalStorage(renderer, tg.chunkBody, 'uint') : null;
  const tgFrames = tg ? externalStorage(renderer, tg.frames, 'vec4') : null;
  const tgCrush = tg?.crush ? externalStorage(renderer, tg.crush, 'vec4') : null;
  const tgStructures = tg ? externalStorage(renderer, makeBuffer(tg.structures), 'vec4') : null;
  const tgChunkRest = tg ? externalStorage(renderer, makeBuffer(tg.chunkRest), 'vec4') : null;

  // A mesh of render vertices (10 floats each). `copies`: house copies drawn instanced
  // (copy k on bodies id + k × instance stride; body 0, the ground, shared).
  const meshes = [];
  function bodyMesh(data, { indices = null, copies = 1, lines = false, lit = true, useThreshold = false } = {}) {
    const n = data.length / 10;
    const g = new THREE.InstancedBufferGeometry();
    const pos = new Float32Array(n * 3), nrm = new Float32Array(n * 3), col = new Float32Array(n * 3), body = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      pos.set(data.subarray(i * 10, i * 10 + 3), i * 3);
      nrm.set(data.subarray(i * 10 + 3, i * 10 + 6), i * 3);
      col.set(data.subarray(i * 10 + 6, i * 10 + 9), i * 3);
      body[i] = data[i * 10 + 9];
    }
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.setAttribute('rubbleBody', new THREE.BufferAttribute(body, 1));
    if (indices) g.setIndex(new THREE.BufferAttribute(indices, 1));
    g.instanceCount = copies;
    const id = attribute('rubbleBody', 'uint');
    const local = attribute('position', 'vec3'), nl = attribute('normal', 'vec3');
    let world, qFinal, invI, v, index, slotForColor;
    if (useThreshold && tg) {
      const isChunk = id.greaterThan(uint(0)).and(id.lessThan(uint(tg.renderBodies)));
      const c = select(isChunk, id.sub(uint(1)), uint(0));
      const bSlot = tgChunkBody.element(c.add(uint(tg.chunkBodyOffset)));
      // Current solver pose only. BodyState words +5/+6 are initialPos/initialRot:
      // the step's x⁻ scratch, and they stay at the upload default (origin, identity)
      // on any body the solver did not predict (static, asleep, or reframed between
      // steps). Mixing them with the live pose by the frame's leftover credit spins
      // and teleports the whole structure. A real previous pose lives in a different
      // row and is not a renderable pair with this step's principal axes.
      const solverP = bodies.element(bSlot.mul(BODY_VEC4)).xyz;
      const solverQ = bodies.element(bSlot.mul(BODY_VEC4).add(1));
      invI = bodies.element(bSlot.mul(BODY_VEC4).add(2));
      v = bodies.element(bSlot.mul(BODY_VEC4).add(3));
      const f0 = tgFrames.element(bSlot.mul(uint(2)));
      const f1 = tgFrames.element(bSlot.mul(uint(2)).add(uint(1)));
      const sIdx = floatBitsToUint(f0.w);
      const sq = tgStructures.element(sIdx.mul(uint(2)));
      const st = tgStructures.element(sIdx.mul(uint(2)).add(uint(1))).xyz;
      const center = st.add(qrot(sq, f0.xyz));
      const axes = normalize(qmul(sq, f1));
      const originQ = qmul(solverQ, qconj(axes));
      const originP = solverP.sub(qrot(originQ, center));
      const restP = tgChunkRest.element(id.mul(uint(2))).xyz;
      const restQ = tgChunkRest.element(id.mul(uint(2)).add(uint(1)));
      const chunkQ = qmul(originQ, restQ);
      const chunkP = originP.add(qrot(originQ, restP));
      const crushed = tgCrush ? floatBitsToUint(tgCrush.element(c).w).bitAnd(uint(1)).notEqual(uint(0)) : uint(0).notEqual(uint(0));
      const parkedPos = vec3(0, -1e4, 0);
      const activeP = select(id.equal(uint(0)), vec3(0, 0, 0), select(isChunk.and(crushed.not()), chunkP, parkedPos));
      qFinal = select(isChunk, chunkQ, vec4(0, 0, 0, 1));
      world = activeP.add(qrot(qFinal, local));
      index = id;
      slotForColor = bSlot.add(uint(1));
    } else {
      index = select(id.equal(uint(0)), uint(0), id.add(instanceIndex.mul(uint(stride))));
      const p = bodies.element(index.mul(BODY_VEC4));
      qFinal = bodies.element(index.mul(BODY_VEC4).add(1));
      invI = bodies.element(index.mul(BODY_VEC4).add(2));
      v = bodies.element(index.mul(BODY_VEC4).add(3));
      world = p.xyz.add(qrot(qFinal, local));
      if (lines) {
        // A bond line: normal = (-(partner + 2), rest distance, rest height). Hidden once its
        // joint breaks, or (no joints) once its pieces part.
        let parted;
        if (jointsPerCopy > 0) {
          const j = vertexIndex.div(uint(2)).add(instanceIndex.mul(uint(jointsPerCopy)));
          parted = joints.element(j.mul(uint(JOINT_WORDS)).add(uint(2))).bitAnd(uint(JOINT_FLAG_BROKEN)).notEqual(uint(0));
        } else {
          const partner = uint(nl.x.negate().sub(2).add(0.5));
          const slack = nl.y.mul(0.02).add(0.02);
          const other = bodies.element(partner.add(instanceIndex.mul(uint(stride))).mul(BODY_VEC4)).xyz;
          parted = select(partner.equal(uint(0)), abs(p.y.sub(nl.z)).greaterThan(slack), abs(length(other.sub(p.xyz)).sub(nl.y)).greaterThan(slack));
        }
        world = select(parted, vec3(0, -1e6, 0), world);
      }
      slotForColor = poseStream ? floatBitsToUint(p.w) : index.add(uint(1));
    }
    const material = lit ? new THREE.MeshStandardNodeMaterial({ roughness: 0.8, metalness: 0.05 }) : new THREE.LineBasicNodeMaterial();
    material.positionNode = world;
    if (lit) material.normalNode = varying(normalize(cameraViewMatrix.mul(vec4(qrot(qFinal, nl), 0)).xyz));
    const base = attribute('color', 'vec3');
    const flags = floatBitsToUint(invI.w);
    const asleep = flags.bitAnd(uint(4)).notEqual(uint(0));
    const sleepC = select(flags.bitAnd(uint(1)).notEqual(uint(0)).and(asleep.not()), vec3(1, 0.45, 0.12), select(asleep, vec3(0.25, 0.45, 0.85), vec3(0.45, 0.45, 0.48)));
    const bodiesC = select(slotForColor.notEqual(uint(0)), slotColor(slotForColor.sub(uint(1))), base);
    const stressC = poseStream ? select(v.x.greaterThan(0), stressColor(v.x.sub(1)), vec3(0.42, 0.44, 0.47)) : base;
    const ground = index.equal(uint(0));
    material.colorNode = varying(select(ground.or(colorMode.equal(uint(0))), base,
      select(colorMode.equal(uint(1)), sleepC, select(colorMode.equal(uint(2)), bodiesC, stressC))));
    const mesh = lines ? new THREE.LineSegments(g, material) : new THREE.Mesh(g, material);
    mesh.frustumCulled = false;
    mesh.castShadow = !lines;
    mesh.receiveShadow = !lines;
    view.add(mesh);
    meshes.push(mesh);
    return mesh;
  }

  // Streams drawn once name their bodies by the simulation's slots (`remap`: the World's).
  const once = (data) => (simulation.remap ? simulation.remap(data) : data);
  const indexed = new IndexedMesh(scene.vertices);
  const main = bodyMesh(indexed.vertices(), { indices: indexed.index(), copies: scene.copies || 1, useThreshold: !!tg });
  indexed.free();
  const projectiles = bodyMesh(once(scene.projectileVertices));
  const perBall = scene.projectileCount ? scene.projectileVertices.length / 10 / scene.projectileCount : 0;
  if (scene.propVertices?.length) bodyMesh(once(scene.propVertices));
  if (scene.roadVertices?.length) {
    // Road decals lie millimetres above the ground: a depth offset keeps them in front.
    const m = bodyMesh(scene.roadVertices).material;
    Object.assign(m, { polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -16 });
  }
  const bonds = scene.lines?.length ? bodyMesh(scene.lines, { lines: true, lit: false, copies: scene.copies || 1 }) : null;
  if (bonds) bonds.visible = false;

  // GPU-instanced cannonballs & crush debris for thresholdGpu (zero CPU pose loops, zero O(N^2) rebuilds).
  let ballSlotBuf = null, particleDescBuf = null, boxDescBuf = null;
  let particleMesh = null, boxMesh = null, particleCount = 0, boxCount = 0;
  const SPLINTER_CAP = 65536, SPLINTER_FLOATS = 16;
  if (tg) {
    const maxBalls = tg.maxBalls || 256;
    const initSlots = new Uint32Array(maxBalls).fill(0xFFFFFFFF);
    ballSlotBuf = makeBuffer(initSlots);
    const ballSlots = externalStorage(renderer, ballSlotBuf, 'uint');
    const sg = new THREE.SphereGeometry(tg.ballRadius || 0.06, 16, 8);
    const bg = new THREE.InstancedBufferGeometry();
    bg.setAttribute('position', sg.getAttribute('position'));
    bg.setAttribute('normal', sg.getAttribute('normal'));
    bg.setIndex(sg.getIndex());
    bg.instanceCount = maxBalls;
    sg.dispose();
    const bSlot = ballSlots.element(instanceIndex);
    const bActive = bSlot.notEqual(uint(0xFFFFFFFF));
    const bSafe = select(bActive, bSlot, uint(0));
    const bPos = bodies.element(bSafe.mul(BODY_VEC4)).xyz;
    const bRot = bodies.element(bSafe.mul(BODY_VEC4).add(1));
    const bMat = new THREE.MeshStandardNodeMaterial({ roughness: 0.8, metalness: 0.05 });
    bMat.positionNode = select(bActive, bPos.add(qrot(bRot, attribute('position', 'vec3'))), vec3(0, -1e4, 0));
    bMat.normalNode = varying(normalize(cameraViewMatrix.mul(vec4(qrot(bRot, attribute('normal', 'vec3')), 0)).xyz));
    bMat.colorNode = vec3(0.16, 0.16, 0.17);
    const ballMesh = new THREE.Mesh(bg, bMat);
    ballMesh.frustumCulled = false; ballMesh.castShadow = true; ballMesh.receiveShadow = true;
    view.add(ballMesh); meshes.push(ballMesh);

    const makeDebrisMesh = (geom, isParticle) => {
      const buf = makeBuffer(new Float32Array(SPLINTER_CAP * SPLINTER_FLOATS));
      const desc = externalStorage(renderer, buf, 'vec4');
      const base = instanceIndex.mul(uint(4));
      const d0 = desc.element(base);
      const d1 = desc.element(base.add(uint(1)));
      const d2 = desc.element(base.add(uint(2)));
      const d3 = desc.element(base.add(uint(3)));
      const dSlot = floatBitsToUint(d0.w);
      const dPos = bodies.element(dSlot.mul(BODY_VEC4)).xyz;
      let dRot;
      if (isParticle) {
        const angle = length(dPos.sub(d1.xyz)).mul(d1.w).mul(0.5);
        const qTumble = vec4(d2.xyz.mul(sin(angle)), cos(angle));
        dRot = qmul(qTumble, d3);
      } else {
        dRot = bodies.element(dSlot.mul(BODY_VEC4).add(1));
      }
      const scale = d0.xyz;
      const loc = attribute('position', 'vec3').mul(scale);
      const nrm = normalize(attribute('normal', 'vec3').div(max(scale, vec3(1e-5))));
      const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.8, metalness: 0.05 });
      mat.positionNode = dPos.add(qrot(dRot, loc));
      mat.normalNode = varying(normalize(cameraViewMatrix.mul(vec4(qrot(dRot, nrm), 0)).xyz));
      mat.colorNode = varying(min(vec3(0.80, 0.64, 0.42).mul(d2.w), vec3(1, 1, 1)));
      geom.instanceCount = 0;
      const m = new THREE.Mesh(geom, mat);
      m.frustumCulled = false; m.castShadow = true; m.receiveShadow = true; m.visible = false;
      view.add(m); meshes.push(m);
      return { buf, mesh: m };
    };

    // 12-vertex unit tetrahedron wedge matching stage.rs `splinter_vertices` (0 degenerate verts).
    const wp = [[0.75, 0, 0], [-0.25, 1, 0], [-0.25, -0.5, 0.87], [-0.25, -0.5, -0.87]];
    const wPos = new Float32Array(12 * 3), wNrm = new Float32Array(12 * 3);
    let wi = 0;
    for (const [a, b0, c0] of [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]) {
      const pa = wp[a], pb = wp[b0], pc = wp[c0];
      const e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
      const e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
      let nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
      const inv = 1 / Math.max(1e-6, Math.hypot(nx, ny, nz));
      nx *= inv; ny *= inv; nz *= inv;
      let b = b0, c = c0;
      if (nx * pa[0] + ny * pa[1] + nz * pa[2] < 0) { nx = -nx; ny = -ny; nz = -nz; [b, c] = [c, b]; }
      for (const vIdx of [a, b, c]) {
        wPos.set(wp[vIdx], wi * 3);
        wNrm.set([nx, ny, nz], wi * 3);
        wi++;
      }
    }
    const wg = new THREE.InstancedBufferGeometry();
    wg.setAttribute('position', new THREE.BufferAttribute(wPos, 3));
    wg.setAttribute('normal', new THREE.BufferAttribute(wNrm, 3));
    ({ buf: particleDescBuf, mesh: particleMesh } = makeDebrisMesh(wg, true));

    // 24-vertex indexed unit box (half-extents 1) for box fragments.
    const boxSrc = new THREE.BoxGeometry(2, 2, 2);
    const boxG = new THREE.InstancedBufferGeometry();
    boxG.setAttribute('position', boxSrc.getAttribute('position'));
    boxG.setAttribute('normal', boxSrc.getAttribute('normal'));
    boxG.setIndex(boxSrc.getIndex());
    boxSrc.dispose();
    ({ buf: boxDescBuf, mesh: boxMesh } = makeDebrisMesh(boxG, false));
  }

  // The ground: a large plane with a world-space grid.
  {
    const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.95 });
    const uv = positionWorld.xz;
    const gr = abs(fract(uv.sub(0.5)).sub(0.5));
    const line = smoothstep(0.46, 0.5, max(gr.x, gr.y));
    material.colorNode = mix(vec3(0.33, 0.35, 0.37), vec3(0.45, 0.48, 0.5), line.mul(0.6));
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(extent * 60, extent * 60), material);
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.002;
    plane.receiveShadow = true;
    view.add(plane);
  }

  // Trails (8 floats per vertex: xyz, pad, rgba) and zone outlines (render vertices).
  const trails = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true, transparent: true }));
  trails.frustumCulled = false;
  view.add(trails);

  // Zero-readback GPU ball trails: a 1-workgroup WGSL compute pass appends ball positions
  // directly from `bodies` into a pre-allocated ring buffer (zero mapAsync stalls).
  const TRAIL_MAX_SHOTS = Math.max(1, scene.projectileCount || 0);
  const TRAIL_LEN = 256;
  const TRAIL_SEGS = TRAIL_LEN - 1;
  let gpuTrailMesh = null, trailMetaBuf = null, trailPtsBuf = null, trailUniformBuf = null;
  let trailPipe = null, trailBind = null, trailBoundBodyBuf = null;
  const trailMetaCpu = new Uint32Array(TRAIL_MAX_SHOTS * 4);
  if (scene.projectileCount > 0 && !tg) {
    trailMetaBuf = makeBuffer(trailMetaCpu, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    trailPtsBuf = makeBuffer(new Float32Array(TRAIL_MAX_SHOTS * TRAIL_LEN * 4), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    trailUniformBuf = makeBuffer(new Uint32Array([0, TRAIL_LEN, BODY_VEC4, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const trailCode = /* wgsl */`
struct Params { shotCount: u32, maxLen: u32, bodyVec4: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> trailMeta: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> pts: array<vec4f>;
@compute @workgroup_size(64)
fn recordTrails(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= params.shotCount) { return; }
  var m = trailMeta[k];
  if (m.w == 0xFFFFFFFFu) { return; }
  let p = bodies[m.w * params.bodyVec4].xyz;
  if (p.y <= -100.0) { return; }
  let base = k * params.maxLen;
  let cnt = m.y;
  if (cnt > 0u) {
    let lastIdx = (m.x + params.maxLen - 1u) % params.maxLen;
    if (length(p - pts[base + lastIdx].xyz) <= 0.01) { return; }
  }
  pts[base + m.x] = vec4f(p, 1.0);
  m.x = (m.x + 1u) % params.maxLen;
  m.y = min(cnt + 1u, params.maxLen);
  trailMeta[k] = m;
}`;
    const tMod = device.createShaderModule({ label: 'gpu trails', code: trailCode });
    trailPipe = device.createComputePipeline({ layout: 'auto', compute: { module: tMod, entryPoint: 'recordTrails' } });
    const tMeta = externalStorage(renderer, trailMetaBuf, 'uvec4');
    const tPts = externalStorage(renderer, trailPtsBuf, 'vec4');
    const segG = new THREE.InstancedBufferGeometry();
    segG.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0]), 3));
    segG.instanceCount = TRAIL_MAX_SHOTS * TRAIL_SEGS;
    const shotIdx = instanceIndex.div(uint(TRAIL_SEGS));
    const segIdx = instanceIndex.mod(uint(TRAIL_SEGS));
    const endIdx = vertexIndex.bitAnd(uint(1));
    const m = tMeta.element(shotIdx);
    const cnt = m.y;
    const valid = m.w.notEqual(uint(0xFFFFFFFF)).and(segIdx.add(uint(1)).lessThan(cnt));
    const startRing = select(cnt.lessThan(uint(TRAIL_LEN)), uint(0), m.x);
    const ringPos = startRing.add(segIdx).add(endIdx).mod(uint(TRAIL_LEN));
    const pt = tPts.element(shotIdx.mul(uint(TRAIL_LEN)).add(ringPos)).xyz;
    const tMat = new THREE.LineBasicNodeMaterial({ transparent: true });
    tMat.positionNode = select(valid, pt, vec3(0, -1e6, 0));
    const isCcd = m.z.notEqual(uint(0));
    tMat.colorNode = varying(select(isCcd, vec3(0.2, 0.95, 1.0), vec3(1.0, 0.25, 0.2)));
    const alphaT = float(segIdx.add(endIdx)).div(max(float(cnt), float(1.0))).mul(0.75).add(0.25);
    tMat.opacityNode = varying(select(valid, alphaT, float(0.0)));
    gpuTrailMesh = new THREE.LineSegments(segG, tMat);
    gpuTrailMesh.frustumCulled = false;
    gpuTrailMesh.visible = false;
    view.add(gpuTrailMesh);
    meshes.push(gpuTrailMesh);
  }
  let zones = null, dyn = null, dynData = null, shadowRendered = false;

  const orbit = new Orbit(sceneHandle(scene));
  const aspect = () => canvas.clientWidth / Math.max(1, canvas.clientHeight);
  const shotAt = (u, v) => orbit.aim(u, v, aspect(), scene.projectileRadius);
  const input = attachCameraInput(canvas, orbit, (u, v) => onShoot(shotAt(u, v)));
  let width = 0, height = 0, gpuMs = null;

  return {
    aim(clientX, clientY) { const r = canvas.getBoundingClientRect(); return shotAt((clientX - r.left) / r.width, (clientY - r.top) / r.height); },
    setZones(vertices) { if (zones) { view.remove(zones); meshes.splice(meshes.indexOf(zones), 1); } zones = vertices.length ? bodyMesh(vertices, { lines: true, lit: false }) : null; },
    setTrails(data) {
      const n = data.length / 8, pos = new Float32Array(n * 3), col = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) { pos.set(data.subarray(i * 8, i * 8 + 3), i * 3); col.set(data.subarray(i * 8 + 4, i * 8 + 8), i * 4); }
      trails.geometry.dispose();
      trails.geometry = new THREE.BufferGeometry();
      trails.geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      trails.geometry.setAttribute('color', new THREE.BufferAttribute(col, 4));
    },
    clearGpuTrails() {
      if (!trailMetaBuf) return;
      trailMetaCpu.fill(0);
      for (let i = 0; i < TRAIL_MAX_SHOTS; i++) trailMetaCpu[i * 4 + 3] = 0xFFFFFFFF;
      device.queue.writeBuffer(trailMetaBuf, 0, trailMetaCpu);
      if (gpuTrailMesh) gpuTrailMesh.visible = false;
    },
    resetGpuTrail(k, bodySlot, ccd) {
      if (!trailMetaBuf || k < 0 || k >= TRAIL_MAX_SHOTS) return;
      const o = k * 4;
      trailMetaCpu[o] = 0; trailMetaCpu[o + 1] = 0; trailMetaCpu[o + 2] = ccd ? 1 : 0; trailMetaCpu[o + 3] = bodySlot >>> 0;
      device.queue.writeBuffer(trailMetaBuf, o * 4, trailMetaCpu.subarray(o, o + 4));
      if (gpuTrailMesh) gpuTrailMesh.visible = true;
    },
    recordGpuTrails(activeCount) {
      if (!trailPipe || activeCount <= 0) return;
      const n = Math.min(activeCount, TRAIL_MAX_SHOTS);
      const bBuf = bodyBufferOf();
      if (bBuf !== trailBoundBodyBuf) {
        trailBoundBodyBuf = bBuf;
        trailBind = device.createBindGroup({
          layout: trailPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: trailUniformBuf } },
            { binding: 1, resource: { buffer: bBuf } },
            { binding: 2, resource: { buffer: trailMetaBuf } },
            { binding: 3, resource: { buffer: trailPtsBuf } },
          ],
        });
      }
      device.queue.writeBuffer(trailUniformBuf, 0, new Uint32Array([n, TRAIL_LEN, BODY_VEC4, 0]));
      const enc = device.createCommandEncoder({ label: 'gpu trails' });
      const pass = enc.beginComputePass();
      pass.setPipeline(trailPipe);
      pass.setBindGroup(0, trailBind);
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.end();
      device.queue.submit([enc.finish()]);
      if (gpuTrailMesh) gpuTrailMesh.visible = true;
    },
    setDynamic(data) {
      if (dyn) { view.remove(dyn); meshes.splice(meshes.indexOf(dyn), 1); dyn.geometry.dispose(); dyn.material.dispose(); }
      dynData = data.slice();
      dyn = data.length ? bodyMesh(dynData) : null;
    },
    appendDynamic(data, at) {
      // Rebuilt whole (cheap at debris sizes): the kept prefix plus the new vertices.
      const keep = dynData ? dynData.subarray(0, at * 10) : new Float32Array(0);
      const next = new Float32Array(keep.length + data.length);
      next.set(keep); next.set(data, keep.length);
      this.setDynamic(next);
      return true;
    },
    // GPU-direct pages draw the current solver pose. The leftover-step fraction is
    // not a blend against BodyState.initialPos (that pair teleports static pieces).
    setAlpha(_alpha) {},
    setBallSlots(slots) { if (ballSlotBuf && slots?.byteLength) device.queue.writeBuffer(ballSlotBuf, 0, slots); },
    resetSplinters() {
      particleCount = 0; boxCount = 0;
      if (particleMesh) { particleMesh.geometry.instanceCount = 0; particleMesh.visible = false; }
      if (boxMesh) { boxMesh.geometry.instanceCount = 0; boxMesh.visible = false; }
    },
    appendSplinters(desc) {
      if (!particleDescBuf || !desc?.length) return;
      const n = (desc.length / SPLINTER_FLOATS) | 0;
      let pAdd = 0, bAdd = 0;
      for (let i = 0; i < n; i++) {
        if (desc[i * SPLINTER_FLOATS + 7] > 0) pAdd++; else bAdd++;
      }
      if (pAdd > 0 && particleCount < SPLINTER_CAP) {
        const take = Math.min(pAdd, SPLINTER_CAP - particleCount);
        const tmp = new Float32Array(take * SPLINTER_FLOATS);
        let o = 0;
        for (let i = 0; i < n && o < take; i++) {
          if (desc[i * SPLINTER_FLOATS + 7] > 0) { tmp.set(desc.subarray(i * SPLINTER_FLOATS, (i + 1) * SPLINTER_FLOATS), o * SPLINTER_FLOATS); o++; }
        }
        device.queue.writeBuffer(particleDescBuf, particleCount * SPLINTER_FLOATS * 4, tmp);
        particleCount += take;
        particleMesh.geometry.instanceCount = particleCount;
        particleMesh.visible = particleCount > 0;
      }
      if (bAdd > 0 && boxCount < SPLINTER_CAP) {
        const take = Math.min(bAdd, SPLINTER_CAP - boxCount);
        const tmp = new Float32Array(take * SPLINTER_FLOATS);
        let o = 0;
        for (let i = 0; i < n && o < take; i++) {
          if (!(desc[i * SPLINTER_FLOATS + 7] > 0)) { tmp.set(desc.subarray(i * SPLINTER_FLOATS, (i + 1) * SPLINTER_FLOATS), o * SPLINTER_FLOATS); o++; }
        }
        device.queue.writeBuffer(boxDescBuf, boxCount * SPLINTER_FLOATS * 4, tmp);
        boxCount += take;
        boxMesh.geometry.instanceCount = boxCount;
        boxMesh.visible = boxCount > 0;
      }
    },
    orbit(dx, dy) { orbit.drag(dx, dy); }, zoom(delta) { orbit.zoom(delta); },
    lookAt(eye, target) { orbit.lookAt(eye[0], eye[1], eye[2], target[0], target[1], target[2]); input.modeChanged(); },
    orbitFrom(eye, target) { orbit.orbitFrom(eye[0], eye[1], eye[2], target[0], target[1], target[2]); input.modeChanged(); },
    get viewMode() { return orbit.mode; },
    set viewMode(mode) { orbit.setMode(mode | 0, aspect()); input.modeChanged(); },
    get gpuFrameMs() { return gpuMs; },
    set colorMode(mode) { colorMode.value = mode | 0; },
    async profileDraw(showBonds = false) {
      const t = performance.now();
      this.draw(showBonds);
      await device.queue.onSubmittedWorkDone();
      return performance.now() - t;
    },
    draw(showBonds) {
      // A canvas with no size (hidden, not laid out yet) is not drawn: a zero-sized
      // swapchain texture fails the frame's command buffer.
      if (!canvas.clientWidth || !canvas.clientHeight) return;
      const dpr = Math.min(devicePixelRatio, 2), w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (w !== width || h !== height) { width = w; height = h; renderer.setPixelRatio(dpr); renderer.setSize(canvas.clientWidth, canvas.clientHeight, false); }
      input.update();
      const [ex, ey, ez, fx, fy, fz, fov, near, far] = orbit.camera(w / h);
      camera.fov = (fov * 180) / Math.PI; camera.near = near; camera.far = far; camera.aspect = w / h;
      camera.position.set(ex, ey, ez);
      camera.lookAt(ex + fx, ey + fy, ez + fz);
      camera.updateProjectionMatrix();
      projectiles.visible = !!simulation.shots;
      projectiles.geometry.setDrawRange(0, Math.min(simulation.shots, scene.projectileCount) * perBall);
      if (bonds) bonds.visible = !!showBonds;
      // Decouple shadow map updates when the scene is completely quiet after first shadow render.
      const quiet = shadowRendered && Boolean(simulation.isQuiet?.());
      renderer.shadowMap.autoUpdate = !quiet;
      if (!quiet) shadowRendered = true;
      const t = performance.now();
      renderer.render(view, camera);
      gpuMs = performance.now() - t;
    },
    dispose() {
      input.dispose(); orbit.free();
      for (const m of meshes) { m.geometry.dispose(); m.material.dispose(); }
      for (const b of ownedBuffers) b.destroy();
      renderer.dispose();
    },
  };
}
