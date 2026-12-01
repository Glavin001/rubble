// @ts-check
// brick-ring-drive.html's page script, kept out of the HTML so tsc checks it against the world wasm's
// generated declarations (npm run typecheck).
// Thin page: the scene is rubble::brick_ring_drive (Rust), all physics Rust/Slang in
// one World: the demos' 110k brick ring and 2 kHz node-beam cars on raycast wheels
// (engine_softbody::explicit_drive). This page forwards the keys, paces the steps,
// places the camera and draws: the bricks from the World's buffers
// (one-world-render.mjs), the cars' textured bodies skinned on its explicit node buffer
// (showcase-car-render.mjs).
//
// ?car=etk (the BeamNG community ETK K-series in __mods, never committed) | sedan
// (Rubble's authored sedan); ?n=1|2; ?sleep=0 the demo's no-sleep ring; ?timing=step|
// phases the GPU split; ?auto=1 a scripted run at the wall; ?record=1 frame-locked
// (the recorder); ?runUp= m; ?speed= m/s at spawn; ?inspect=auto the post-crash
// inspect orbit once the cars stand still (key I by hand; ?inspectSecs= per car).
import { createBrickRingDrive, loadWasm, showcaseCar, pollFrame, stepFrames, errorText, FramePacer } from './rubble-world.mjs';
import { createLoading } from './load-progress.mjs';
import { createStabilityStop } from './stability-stop.mjs';
import { createShowcaseCarRenderer } from './showcase-car-render.mjs';
import { loadMod, modVisual, modTextures, LOCAL_MODS } from './beamng-mod.mjs';
import { createSceneRenderer } from './one-world-render.mjs';
import { measureCrush } from './crash-measure.mjs';

const qs = new URLSearchParams(location.search);
const RECORD = qs.has('record');
const AUTO = qs.get('auto') === '1' || RECORD;
const CLEAN = qs.has('clean') || RECORD;
if (CLEAN) document.body.classList.add('clean');
const SAMPLES = Number(qs.get('msaa') || 4);
const N = Math.max(1, Math.min(2, Number(qs.get('n')) || 1));
const statusEl = document.getElementById('status');
const errEl = document.getElementById('err');
const fail = (e) => { errEl.textContent = errorText(e); window.__failed = String(e?.message ?? e); console.error(e); };
const go = (k, v) => { qs.set(k, v); location.search = qs.toString(); };
if (!navigator.gpu) { fail('WebGPU is not available in this browser'); throw new Error('no WebGPU'); }

// ---------------------------------------------------------------- the car
const MODS = { etk: { base: './__mods/etkk_tex', pc: 'etkk/kc6.pc', name: 'ETK K-series' } };
let kind = MODS[qs.get('car')] || qs.get('car') === 'sedan' ? qs.get('car') : 'etk';
const carSel = document.getElementById('carSel');
for (const [k, v] of [['etk', 'ETK K-series'], ['sedan', 'Soft-body sedan']]) carSel.add(new Option(v, k, k === kind, k === kind));
carSel.onchange = () => go('car', carSel.value);
document.getElementById('again').onclick = () => location.reload();
statusEl.textContent = 'loading…';
const loading = createLoading({ title: 'Loading Rubble' });
loading.stage('Loading the physics engine (wasm)');
const t0 = performance.now();
await loadWasm();
let mod = null;
if (kind !== 'sedan') {
  statusEl.textContent = `loading the ${MODS[kind].name}…`;
  loading.stage(`Loading the ${MODS[kind].name}`);
  try { mod = await loadMod(MODS[kind].base, { pc: qs.get('pc') || MODS[kind].pc }); } catch (e) { console.warn(`${e.message} The sedan instead.`); kind = 'sedan'; }
  // Without the local mod (a deployed site, a fresh clone): the sedan, and the menu says so.
  if (kind === 'sedan') { carSel.value = 'sedan'; const o = carSel.options[0]; o.text += ' (local mod not found)'; o.disabled = true; carSel.title = LOCAL_MODS; }
}
const NAME = { sedan: ['soft-body sedan', 'soft-body sedans'], etk: ['ETK K-series', 'ETK K-series cars'] }[kind];
const PAINTS = [[0.6, 0.04, 0.03], [0.02, 0.12, 0.42]];
statusEl.textContent = 'building the car\'s body…';
loading.stage('Building the car\'s body (Rust)');
await loading.paint();
// Each car's visual on its raycast-wheel spawn (the wheels ride the drive state).
const visuals = Array.from({ length: N }, (_, i) => {
  const paint = PAINTS[i % PAINTS.length];
  if (kind === 'sedan') { const c = showcaseCar({ style: qs.get('style') || 'sedan', resolution: qs.get('res') || 'low', paint, wheels: 'raycast' }); c.visual.lod = [c.visualLod, c.visualFar]; return c; }
  return modVisual(mod, { native: true, raycast: true, paint });
});

// ---------------------------------------------------------------- the world
const TIMING = qs.get('timing');
const spec = {
  vehicles: [mod ? { jbeam: mod.files, pc: mod.pc } : { truck: visuals[0].truck }],
  count: N,
  runUp: Number(qs.get('runUp') || 100),
  speed: Number(qs.get('speed') || 0),
  sleep: qs.get('sleep') !== '0',
  // ?drag=0: the explicit solver's air drag and turbulence off (the authored sedan's
  // drag holds it near 41 km/h on full throttle; the ETK reaches 111 km/h with it).
  drag: qs.get('drag') !== '0',
  ring: Object.fromEntries(['scale', 'radius', 'courses', 'tier', 'rows', 'density'].filter((k) => qs.has(k)).map((k) => [k, Number(qs.get(k))])),
  ...(qs.has('shapes') ? { shapes: Number(qs.get('shapes')) } : {}),
  ...(TIMING ? { gpuTiming: TIMING } : {}),
};
statusEl.textContent = 'building 110,440 bricks and the car…';
loading.stage('Building 110,440 bricks and opening the GPU');
await loading.paint();
let made;
try { made = await createBrickRingDrive(spec, loading.progress); } catch (e) { loading.fail({ detail: errorText(e) }); fail(e); throw e; }
const { world, layout } = made;
loading.stage('Building the renderers');
const buildMs = performance.now() - t0;
document.getElementById('capSub').textContent = `${N > 1 ? 'two ' + NAME[1] : 'the ' + NAME[0]} through ${layout.bricks.toLocaleString('en-US')} rigid bricks`;
const device = world.device();
// The stop on an unstable simulation or a lost device (stability-stop.mjs; the
// judgement is Rust's, read-only): once stopped the page takes no more steps and
// draws no more frames, and never rebuilds by itself.
const stop = createStabilityStop(world.explicitHealth() ?? null, { params: { query: location.search } });
device.lost.then((i) => { stop.lost(`${i.reason}: ${i.message}`); fail('device lost: ' + i.message); });
device.addEventListener('uncapturederror', (e) => fail('gpu: ' + ((e.error && e.error.message) || e.error)));
const G = layout.ground;

// ---------------------------------------------------------------- renderers
const canvas = document.getElementById('c');
const context = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
const configure = () => {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  context.configure({ device, format, alphaMode: 'opaque' });
};
configure();
addEventListener('resize', configure);
const DEPTH = 'depth32float';
// Bricks only: 12 triangles a collider, the ground slab (collider 0) left to the
// renderer's ground, every brick shaded as brick whatever its density.
const env = createSceneRenderer(device, { format, depthFormat: DEPTH, sampleCount: SAMPLES, hullTris: 12, firstCollider: 1, brick: true });
// The sun from inside the ring toward the struck wall (+z), so its inner face is lit.
env.sun = (() => { const v = [-0.45, 0.62, -0.64]; const l = Math.hypot(...v); return v.map((x) => x / l); })();
const cars = createShowcaseCarRenderer(device, { format, depthFormat: DEPTH, sampleCount: SAMPLES, perfSkip: ['reflect'] });
cars.setSolver(world.explicitNodesBuffer(), world.explicitMiscBuffer(), world.explicitBeamsBuffer());
const spans = world.explicitSpans();
const nodesPer = visuals.map((v) => v.visual.nodeCount), beamsPer = visuals.map((v) => v.visual.beamRest0.length);
if (mod && qs.get('tex') !== '0') {
  statusEl.textContent = 'decoding the textures…';
  const vis = visuals[0].visual;
  const [colour, data] = await Promise.all([modTextures(mod, vis.textures), modTextures(mod, vis.dataTextures)]);
  if (colour.length) cars.setTextures(colour, 1024);
  if (data.length) cars.setDataTextures(data, 1024);
}
const carIds = [];
for (let i = 0; i < N; i++) carIds.push(cars.addCar(visuals[i].visual, { nodeOffset: spans[2 * i], beamOffset: spans[2 * i + 1], vehicle: i, lod: visuals[i].visual.lod, wheelRecords: world.explicitWheelRecords(i) }));

// ---------------------------------------------------------------- readbacks
// The cars' nodes (centroid and velocity: the camera and the speedometer) and beams
// (broken beams), copied to mappable buffers; one map in flight each.
const nodeBytes = (spans[2 * (N - 1)] + nodesPer[N - 1]) * 48;
const beamBytes = (spans[2 * (N - 1) + 1] + beamsPer[N - 1]) * 32;
const nodeRead = device.createBuffer({ size: nodeBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const miscRead = device.createBuffer({ size: 16 * N, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const beamRead = device.createBuffer({ size: beamBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
let nodeBusy = false, beamBusy = false;
const carState = layout.cars.map((c) => ({ c: [c.front[0], G + 0.7, c.front[2] - 2.3], v: [0, 0, c.speed], fwd: [0, 0, 1] }));
let beamsBroken = 0;
const carBeamsBroken = new Array(N).fill(0);
// Two nodes along the car (its first and last nodes in z at the start) give its heading.
let headNodes = null;
// Each car's node positions (world) from the next node readback: inspect mode's crush.
let posRequests = [];
const requestPositions = () => new Promise((r) => posRequests.push(r));
async function readNodes(enc) {
  if (nodeBusy) return null;
  nodeBusy = true;
  const reqs = posRequests; posRequests = [];
  enc.copyBufferToBuffer(world.explicitNodesBuffer(), 0, nodeRead, 0, nodeBytes);
  enc.copyBufferToBuffer(world.explicitMiscBuffer(), 0, miscRead, 0, 16 * N);
  return async () => {
    await Promise.all([nodeRead.mapAsync(GPUMapMode.READ), miscRead.mapAsync(GPUMapMode.READ)]);
    const f = new Float32Array(nodeRead.getMappedRange());
    const o = new Float32Array(miscRead.getMappedRange());
    if (!headNodes) headNodes = Array.from({ length: N }, (_, i) => {
      let lo = 0, hi = 0; const a = spans[2 * i];
      for (let k = 0; k < nodesPer[i]; k++) { const z = f[(a + k) * 12 + 2]; if (z < f[(a + lo) * 12 + 2]) lo = k; if (z > f[(a + hi) * 12 + 2]) hi = k; }
      return [lo, hi];
    });
    for (let i = 0; i < N; i++) {
      const c = [0, 0, 0], v = [0, 0, 0];
      const a = spans[2 * i];
      for (let k = 0; k < nodesPer[i]; k++) for (let j = 0; j < 3; j++) { c[j] += f[(a + k) * 12 + j]; v[j] += f[(a + k) * 12 + 4 + j]; }
      const [lo, hi] = headNodes[i];
      const d = [0, 1, 2].map((j) => f[(a + hi) * 12 + j] - f[(a + lo) * 12 + j]);
      const l = Math.hypot(d[0], d[2]) || 1;
      carState[i] = { c: c.map((x, j) => x / nodesPer[i] + o[4 * i + j]), v: v.map((x) => x / nodesPer[i]), fwd: [d[0] / l, 0, d[2] / l] };
    }
    if (reqs.length) {
      const pos = Array.from({ length: N }, (_, i) => Array.from({ length: nodesPer[i] }, (_, k) => [0, 1, 2].map((j) => f[(spans[2 * i] + k) * 12 + j] + o[4 * i + j])));
      for (const r of reqs) r(pos);
    }
    nodeRead.unmap(); miscRead.unmap();
    nodeBusy = false;
  };
}
async function readBeams(enc) {
  if (beamBusy) return null;
  beamBusy = true;
  enc.copyBufferToBuffer(world.explicitBeamsBuffer(), 0, beamRead, 0, beamBytes);
  return async () => {
    await beamRead.mapAsync(GPUMapMode.READ);
    const f = new Float32Array(beamRead.getMappedRange());
    let n = 0;
    for (let i = 0; i < N; i++) { const a = spans[2 * i + 1]; let m = 0; for (let k = 0; k < beamsPer[i]; k++) if (f[(a + k) * 8 + 6] !== 0) m++; carBeamsBroken[i] = m; n += m; }
    beamsBroken = n;
    beamRead.unmap();
    beamBusy = false;
  };
}

// ---------------------------------------------------------------- input
const keys = new Set();
addEventListener('keydown', (e) => {
  keys.add(e.code);
  if (e.code === 'Space' || e.code.startsWith('Arrow')) e.preventDefault();
  if (e.code === 'KeyR') location.reload();
  if (e.code === 'KeyT') manualSlow = !manualSlow;
  if (e.code === 'KeyI') { if (inspect) stopInspect(); else startInspect(); }
  if (e.code === 'Escape' && inspect) stopInspect();
  if (e.code === 'KeyC') { const ks = Object.keys(CAMS); camMode = ks[(ks.indexOf(camMode) + 1) % ks.length]; camSel.value = camMode; cam.init = false; }
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());
const key = (...c) => c.some((k) => keys.has(k));
function readInput() {
  let forward = (key('KeyW', 'ArrowUp') ? 1 : 0) - (key('KeyS', 'ArrowDown') ? 1 : 0);
  let steer = (key('KeyD', 'ArrowRight') ? 1 : 0) - (key('KeyA', 'ArrowLeft') ? 1 : 0);
  let handbrake = key('Space') ? 1 : 0;
  for (const pad of navigator.getGamepads ? navigator.getGamepads() : []) {
    if (!pad) continue;
    if (Math.abs(pad.axes[0] || 0) > 0.12) steer = pad.axes[0];
    const rt = pad.buttons[7]?.value || 0, lt = pad.buttons[6]?.value || 0;
    if (rt > 0.05 || lt > 0.05) forward = rt - lt;
    if (pad.buttons[0]?.pressed) handbrake = 1;
  }
  return { forward, steer, brake: 0, handbrake };
}
// The scripted run (?auto=1, the recorder): full throttle from 0.3 s, straight at the
// wall, off the throttle and on the brakes `brakeAfter` m past the wall's inner face.
const BRAKE_AFTER = Number(qs.get('brakeAfter') || 9);
let autoOverride = null;
function autoInput(t, i) {
  const pastWall = Math.hypot(carState[i].c[0], carState[i].c[2]) - layout.inner;
  if (t < 0.3 + 0.25 * i) return { forward: 0, steer: 0, brake: 0, handbrake: 0 };
  if (pastWall > BRAKE_AFTER) return { forward: 0, steer: 0, brake: 1, handbrake: 0 };
  return { forward: 1, steer: 0, brake: 0, handbrake: 0 };
}
const lastInput = [];
function applyInputs(t) {
  for (let i = 0; i < N; i++) {
    const inp = autoOverride ?? (AUTO || i > 0 ? autoInput(t, i) : readInput());
    const k = `${inp.forward}|${inp.steer}|${inp.brake}|${inp.handbrake}`;
    if (lastInput[i] === k) continue;
    lastInput[i] = k;
    world.setExplicitDriveInput(i, inp.forward, inp.steer, inp.brake, inp.handbrake);
  }
}

// ---------------------------------------------------------------- camera
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const norm3 = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const FOV = Number(qs.get('fov') || 55) * Math.PI / 180;
function viewProj(eye, at, aspect, near, far) {
  const z = norm3(sub3(eye, at)), x = norm3(cross3([0, 1, 0], z)), y = cross3(z, x);
  const v = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
    -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]), -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]), -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1];
  const f = 1 / Math.tan(FOV / 2), nf = 1 / (near - far);
  const p = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far * nf, -1, 0, 0, far * near * nf, 0];
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = p[r] * v[c * 4] + p[4 + r] * v[c * 4 + 1] + p[8 + r] * v[c * 4 + 2] + p[12 + r] * v[c * 4 + 3];
  return o;
}
function invert(a) {
  const o = new Float32Array(16);
  const b00 = a[0] * a[5] - a[1] * a[4], b01 = a[0] * a[6] - a[2] * a[4], b02 = a[0] * a[7] - a[3] * a[4], b03 = a[1] * a[6] - a[2] * a[5];
  const b04 = a[1] * a[7] - a[3] * a[5], b05 = a[2] * a[7] - a[3] * a[6], b06 = a[8] * a[13] - a[9] * a[12], b07 = a[8] * a[14] - a[10] * a[12];
  const b08 = a[8] * a[15] - a[11] * a[12], b09 = a[9] * a[14] - a[10] * a[13], b10 = a[9] * a[15] - a[11] * a[13], b11 = a[10] * a[15] - a[11] * a[14];
  const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  o[0] = (a[5] * b11 - a[6] * b10 + a[7] * b09) * d; o[1] = (a[2] * b10 - a[1] * b11 - a[3] * b09) * d;
  o[2] = (a[13] * b05 - a[14] * b04 + a[15] * b03) * d; o[3] = (a[10] * b04 - a[9] * b05 - a[11] * b03) * d;
  o[4] = (a[6] * b08 - a[4] * b11 - a[7] * b07) * d; o[5] = (a[0] * b11 - a[2] * b08 + a[3] * b07) * d;
  o[6] = (a[14] * b02 - a[12] * b05 - a[15] * b01) * d; o[7] = (a[8] * b05 - a[10] * b02 + a[11] * b01) * d;
  o[8] = (a[4] * b10 - a[5] * b08 + a[7] * b06) * d; o[9] = (a[1] * b08 - a[0] * b10 - a[3] * b06) * d;
  o[10] = (a[12] * b04 - a[13] * b02 + a[15] * b00) * d; o[11] = (a[9] * b02 - a[8] * b04 - a[11] * b00) * d;
  o[12] = (a[5] * b07 - a[4] * b09 - a[6] * b06) * d; o[13] = (a[0] * b09 - a[1] * b07 + a[2] * b06) * d;
  o[14] = (a[13] * b01 - a[12] * b03 - a[14] * b00) * d; o[15] = (a[8] * b03 - a[9] * b01 + a[10] * b00) * d;
  return o;
}
// The wall point the first car heads for (the inner face on its start line).
const WALL = [layout.cars[0].front[0], G, layout.inner];
const CAMS = { director: 'Director', chase: 'Chase', side: 'Wall side', outside: 'Outside the ring', exit: 'Beside, outside', hood: 'Bumper', orbit: 'Orbit', aerial: 'Aerial', free: 'Free' };
const camSel = document.getElementById('camSel');
let camMode = CAMS[qs.get('cam')] ? qs.get('cam') : (AUTO ? 'director' : 'chase');
for (const [k, v] of Object.entries(CAMS)) camSel.add(new Option(v, k, k === camMode, k === camMode));
camSel.onchange = () => { camMode = camSel.value; cam.init = false; canvas.focus(); };
// The chase camera's heading: the car's velocity when it moves, else its body's.
let chaseHead = [0, 0, 1];
function shot(mode, t, wall, wallDt) {
  const s = carState[0];
  const c = N > 1 ? mul3(add3(s.c, carState[1].c), 0.5) : s.c;
  const vh = [s.v[0], 0, s.v[2]];
  const want = Math.hypot(...vh) > 3 && (vh[0] * s.fwd[0] + vh[2] * s.fwd[2]) > 0 ? norm3(vh) : s.fwd;
  chaseHead = norm3(mix3(chaseHead, want, 1 - Math.exp(-wallDt / 0.25)));
  const h = chaseHead, left = [h[2], 0, -h[0]];
  switch (mode) {
    case 'chase': return [add3(s.c, add3(mul3(h, -7.5), [0, 2.4, 0])), add3(s.c, add3(mul3(h, 6), [0, 0.5, 0]))];
    case 'hood': return [add3(s.c, add3(mul3(h, 2.6), add3(mul3(left, 0.9), [0, 0.2, 0]))), add3(s.c, add3(mul3(h, 12), [0, 0.4, 0]))];
    case 'side': return [add3(WALL, [-7, 1.9, -5]), mix3(add3(WALL, [0, 1.2, 0.8]), c, 0.25)];
    // Outside the ring, facing the wall where the car comes out.
    case 'outside': return [add3(WALL, [7.5, 2.2, 15]), add3(WALL, [0, 1.3, 2.5])];
    case 'aerial': return [add3(c, [-9, 13, -14]), add3(c, [0, 0, 3])];
    // Beside the car outside the ring, the wall behind it (after the break-out).
    case 'exit': return [add3(s.c, [8, 2.6, -3]), add3(s.c, [0, 0.6, 1.5])];
    case 'orbit': {
      // A slow swing inside the ring about the hole (the wall stands 20 m high).
      const a = Math.PI + 0.9 * Math.sin(wall * 0.3);
      const around = add3(WALL, [0, 1.5, 1.5]);
      return [add3(around, [16 * Math.sin(a), 5.5, 16 * Math.cos(a)]), around];
    }
  }
  return null;
}
// The director: chase on the run-up, the wall side through the strike, then the
// chase again behind the car (a cut, not a blend).
let impactAt = null;
function direct(t) {
  const toWall = layout.inner - Math.hypot(carState[0].c[0], carState[0].c[2]);
  if (!cam.sideAt && toWall < 12 && Math.hypot(...carState[0].v) > 2) cam.sideAt = t;
  if (!cam.sideAt) return 'chase';
  // The entry from inside, the break-out from outside, then beside the car out there.
  if (t < cam.sideAt + 1.1) return 'side';
  if (t < cam.sideAt + 4.5) return 'outside';
  return 'exit';
}
const cam = { eye: [0, 0, 0], at: [0, 0, 0], init: false, lastMode: null, orbitWall: 0, sideAt: null };
const free = { yaw: 0.8, pitch: 0.35, dist: 18, target: [WALL[0], G + 1, WALL[2]] };
let drag = null;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  canvas.focus();
  if (inspect) stopInspect();
  if (camMode !== 'free') {
    const d = sub3(cam.eye, cam.at);
    free.dist = Math.hypot(...d); free.yaw = Math.atan2(d[0], d[2]); free.pitch = Math.asin(d[1] / free.dist); free.target = [...cam.at];
    camMode = 'free'; camSel.value = 'free';
  }
  drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
});
addEventListener('pointerup', () => { drag = null; });
addEventListener('pointermove', (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) {
    const s = free.dist * 0.0016, cy = Math.cos(free.yaw), sy = Math.sin(free.yaw);
    free.target[0] -= (cy * dx - sy * dy) * s; free.target[2] -= (-sy * dx - cy * dy) * s;
  } else { free.yaw -= dx * 0.005; free.pitch = Math.max(0.03, Math.min(1.5, free.pitch + dy * 0.005)); }
});
canvas.addEventListener('wheel', (e) => { e.preventDefault(); free.dist = Math.max(3, Math.min(600, free.dist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
function updateCamera(t, wallDt) {
  if (inspect) { inspectCamera(wallDt); return; }
  if (camMode === 'free') {
    const cp = Math.cos(free.pitch);
    cam.eye = [free.target[0] + free.dist * cp * Math.sin(free.yaw), free.target[1] + free.dist * Math.sin(free.pitch), free.target[2] + free.dist * cp * Math.cos(free.yaw)];
    cam.at = [...free.target];
    return;
  }
  const mode = camMode === 'director' ? direct(t) : camMode;
  if (mode === 'orbit') cam.orbitWall += wallDt; else cam.orbitWall = 0;
  const [eye, at] = shot(mode, t, cam.orbitWall, wallDt);
  // A cut on a new shot; within a shot a critically damped follow in wall time
  // (1 − e^(−dt/τ): the same path at any frame rate).
  if (!cam.init || mode !== cam.lastMode) { cam.eye = eye; cam.at = at; cam.init = true; cam.lastMode = mode; return; }
  const tauE = mode === 'chase' ? 0.18 : mode === 'hood' ? 0.03 : 0.5, tauA = mode === 'chase' ? 0.1 : mode === 'hood' ? 0.03 : 0.35;
  cam.eye = mix3(cam.eye, eye, 1 - Math.exp(-wallDt / tauE)); cam.at = mix3(cam.at, at, 1 - Math.exp(-wallDt / tauA));
  cam.eye[1] = Math.max(cam.eye[1], G + 0.35);
}

// ---------------------------------------------------------------- slow motion
// The strike: the first car beams broken (the readback) or the car within 0.3 m of
// the wall's face. ?slowmo=1 (the recorder's replay): ×4 slower from 0.15 s before
// it for SLOW_FOR simulated seconds; T toggles it by hand.
let manualSlow = false;
const AUTO_SLOW = qs.get('slowmo') === '1';
const SLOW_FOR = 1.6;
const PRE = Number(qs.get('pre') || 0.15);
let impactHint = qs.has('impactAt') ? Number(qs.get('impactAt')) : null;
function detect(t) {
  if (impactAt != null) return;
  const toWall = layout.inner - (Math.hypot(carState[0].c[0], carState[0].c[2]) + 2.3);
  if (beamsBroken >= 3 || toWall < 0.3) impactAt = Math.max(0, t - 1 / 60);
}
const slowAt = (t) => {
  if (manualSlow) return 0.25;
  const at = impactHint ?? impactAt;
  return AUTO_SLOW && at != null && t >= at - PRE && t < at + SLOW_FOR ? 0.25 : 1;
};

// ---------------------------------------------------------------- inspect (rendering only)
// After the crash: the bricks on, around and in front of the car ghosted (the scene
// renderer's cut: outlines over a faint fill, no shadows), the camera once around the
// car in INSPECT_SECS wall seconds from its front three-quarter, the HUD its impact
// speed, broken beams and crush (crash-measure.mjs: its nodes now against the same
// car at 0.25 s, before the throttle). The World steps on unchanged. Two cars: each in
// turn. I starts and ends it, Esc ends it; ?inspect=auto starts it once every car has
// struck and stood still for 1 s (or 8 s after the strike).
const INSPECT_SECS = Number(qs.get('inspectSecs') || 12);
const INSPECT_AUTO = qs.get('inspect') === 'auto';
const inEls = { title: document.getElementById('inTitle'), sub: document.getElementById('inSub'), stats: document.getElementById('inStats'), note: document.getElementById('inNote') };
let inspect = null, inspectDone = false;
let restPos = null, restAsked = false, lastTrackT = 0;
const track = Array.from({ length: N }, () => ({ hist: [], impactAt: null, kmh: null, still: 0 }));
function trackCars(t, simDt) {
  if (!restAsked && t >= 0.25) { restAsked = true; requestPositions().then((p) => { restPos = p; }); }
  for (let i = 0; i < N; i++) {
    const s = carState[i], k = track[i];
    const kmh = 3.6 * Math.abs(s.v[0] * s.fwd[0] + s.v[2] * s.fwd[2]);
    // carState is the readback of the last frame drawn: its speed is that frame's.
    k.hist.push([lastTrackT, kmh]); if (k.hist.length > 30) k.hist.shift();
    // This car's strike: the page's for car 0, else its front within 0.3 m of the
    // wall's inner face; the speed on the frame nearest it.
    const toWall = layout.inner - (Math.hypot(s.c[0], s.c[2]) + 2.3);
    if (k.impactAt == null && (i === 0 ? impactAt != null : toWall < 0.3)) {
      k.impactAt = i === 0 ? impactAt : Math.max(0, t - 1 / 60);
      k.kmh = k.hist.reduce((b, h) => (Math.abs(h[0] - k.impactAt) < Math.abs(b[0] - k.impactAt) ? h : b))[1];
    }
    k.still = Math.hypot(...s.v) < 0.3 ? k.still + simDt : 0;
  }
  lastTrackT = t;
  if (INSPECT_AUTO && !inspect && !inspectDone && impactAt != null && track.every((k) => k.impactAt != null || t > impactAt + 3)
    && (track.every((k) => k.still >= 1) || t > impactAt + 8)) startInspect();
}
function startInspect(car = 0) {
  inspectDone = true;
  inspect = { car, wall: 0, metrics: null, heading: null };
  document.body.classList.add('inspecting');
  cam.init = false;
  measureInspected();
}
function stopInspect() {
  inspect = null;
  env.setCut(null);
  document.body.classList.remove('inspecting');
  cam.init = false;
}
function measureInspected() {
  const ins = inspect;
  requestPositions().then((p) => {
    if (inspect !== ins) return;
    // The car's length along its rest heading (+z) sizes the cut and the orbit.
    const rest = restPos?.[ins.car];
    try { ins.metrics = rest ? measureCrush(rest, p[ins.car]) : null; } catch (e) { console.warn(e); ins.metrics = null; }
    inspectHud();
  });
  inspectHud();
}
const carLen = (i) => { const r = restPos?.[i]; if (!r) return 4.5; let lo = Infinity, hi = -Infinity; for (const p of r) { lo = Math.min(lo, p[2]); hi = Math.max(hi, p[2]); } return hi - lo; };
function inspectCamera(wallDt) {
  const i = inspect.car, s = carState[i];
  inspect.wall += wallDt;
  // Each car once around, then the next.
  if (inspect.wall >= INSPECT_SECS && N > 1) { inspect = { car: (i + 1) % N, wall: inspect.wall - INSPECT_SECS, metrics: null, heading: null }; cam.init = false; measureInspected(); return inspectCamera(0); }
  inspect.heading ??= Math.atan2(s.fwd[0], s.fwd[2]);
  const len = carLen(i);
  const a = inspect.heading + 35 * Math.PI / 180 + 2 * Math.PI * inspect.wall / INSPECT_SECS;
  const pitch = 20 * Math.PI / 180, dist = 1.1 * len + 1.9;
  const at = [s.c[0], Math.max(s.c[1] - 0.15, G + 0.45), s.c[2]];
  const eye = [at[0] + dist * Math.cos(pitch) * Math.sin(a), Math.max(at[1] + dist * Math.sin(pitch), G + 0.5), at[2] + dist * Math.cos(pitch) * Math.cos(a)];
  if (!cam.init) { cam.eye = eye; cam.at = at; cam.init = true; cam.lastMode = 'inspect'; }
  else { cam.eye = mix3(cam.eye, eye, 1 - Math.exp(-wallDt / 0.08)); cam.at = mix3(cam.at, at, 1 - Math.exp(-wallDt / 0.15)); }
  env.setCut({ centre: s.c, radius: 0.5 * len + 1.3, towardEye: 2.2, opacity: 0.05 });
}
function inspectHud() {
  if (!inspect) return;
  const i = inspect.car, k = track[i], m = inspect.metrics;
  inEls.title.textContent = `${NAME[0].replace(/^./, (c) => c.toUpperCase())}${N > 1 ? ` · car ${i + 1} of ${N}` : ''}`;
  inEls.sub.textContent = k.impactAt != null ? `after the wall, ${(simSteps / RATE - k.impactAt).toFixed(1)} s past the strike` : 'no strike yet';
  // The car's own frame: x is its left when it heads +z with y up (right = fwd × up).
  const side = (w) => w.replace('+x side', 'left side').replace('−x side', 'right side');
  const rows = [
    ['impact speed', k.kmh != null ? `${k.kmh.toFixed(0)} km/h` : '–'],
    ['beams broken', `${nf(carBeamsBroken[i])} / ${nf(beamsPer[i])} (${(100 * carBeamsBroken[i] / beamsPer[i]).toFixed(1)} %)`],
    ...(m ? [
      ['front crush', `${(100 * m.frontCrush).toFixed(0)} cm (max ${(100 * m.frontCrushMax).toFixed(0)} cm)`],
      ['length lost', `${(100 * m.lengthLoss).toFixed(0)} cm`],
      ['most displaced', `${(100 * m.bodyMaxDisp).toFixed(0)} cm, ${side(m.bodyMaxWhere)}`],
      ['nodes moved > 10 cm', `${nf(m.nodesMoved.over10cm)} / ${nf(m.nodesMoved.of)}`],
      ...(m.detached.length ? [['nodes torn off', nf(m.detached.length)]] : []),
    ] : [['crush', restPos ? 'measuring…' : 'no rest shape']]),
  ];
  inEls.stats.innerHTML = rows.map(([a, b]) => `<span class="k">${a}</span><span class="v">${b}</span>`).join('');
  inEls.note.textContent = `Inspect: bricks within ${(0.5 * carLen(i) + 1.3).toFixed(1)} m and toward the camera ghosted (drawing only; the World runs on). I or Esc: back.`;
}
window.__inspect = (on = true, car = 0) => { if (on) startInspect(car); else stopInspect(); return true; };
window.__inspectState = () => inspect && { car: inspect.car, wall: inspect.wall, metrics: inspect.metrics, impactKmh: track[inspect.car].kmh, impactAt: track[inspect.car].impactAt, beamsBroken: carBeamsBroken[inspect.car] };

// ---------------------------------------------------------------- frame
let depthTex = null, msaaTex = null;
let simSteps = 0;
const RATE = 1 / world.solver().dt;
let lastBeamRead = 0;
function draw(lead, simDt, wallDt) {
  if (!depthTex || depthTex.width !== canvas.width || depthTex.height !== canvas.height) {
    depthTex?.destroy(); msaaTex?.destroy();
    depthTex = device.createTexture({ size: [canvas.width, canvas.height], format: DEPTH, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    msaaTex = SAMPLES > 1 ? device.createTexture({ size: [canvas.width, canvas.height], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT }) : null;
  }
  const t = simSteps / RATE + lead;
  detect(t);
  trackCars(t, simDt);
  updateCamera(t, wallDt);
  const aspect = canvas.width / canvas.height;
  const vp = viewProj(cam.eye, cam.at, aspect, 0.1, 2500);
  const focus = mix3(cam.at, carState[0].c, 0.5);
  env.frame({ viewProj: vp, invViewProj: invert(vp), eye: cam.eye, focus: [focus[0], G, focus[2]], ground: G, lead, time: performance.now() / 1000,
    road: [3.2, layout.cars[0].front[0], 400], fogDist: 220 });
  const enc = device.createCommandEncoder();
  cars.update(enc, { dt: simDt, floorY: G, lead });
  env.shadowPass(enc, world, (pass, lvp) => cars.drawDepth(pass, { viewProj: lvp, format: 'depth32float' }));
  const tex = context.getCurrentTexture().createView();
  const pass = enc.beginRenderPass({
    colorAttachments: [msaaTex ? { view: msaaTex.createView(), resolveTarget: tex, loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] } : { view: tex, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  });
  env.draw(pass, world);
  cars.draw(pass, { viewProj: vp, eye: cam.eye, light: env.sun, height: canvas.height });
  env.drawGhosts(pass, world);
  pass.end();
  const finishNodes = readNodes(enc);
  const now = performance.now();
  const finishBeams = now - lastBeamRead > 300 || RECORD ? readBeams(enc) : null;
  if (finishBeams) lastBeamRead = now;
  device.queue.submit([enc.finish()]);
  return Promise.all([finishNodes.then((f) => f?.()), finishBeams?.then((f) => f?.())]);
}

// ---------------------------------------------------------------- HUD
const statsEl = document.getElementById('stats');
const slowTag = document.getElementById('slowTag');
const kmhEl = document.getElementById('kmh');
let fps = 0, frames = 0, fpsAt = performance.now(), simAt = performance.now(), simCount = 0, simRate = 0, awake = 0;
// GPU ms per World step: the whole step and its segments (?timing=phases: the rigid
// passes against the vehicles' coupling and 2 kHz frame).
const gpuSeg = new Map(); let gpuTotal = [];
const median = (a) => a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : 0;
function gpuSplit() {
  let veh = 0, rigid = 0;
  for (const [n, a] of gpuSeg) { const m = a.reduce((x, y) => x + y, 0) / a.length; if (n.startsWith('cpl_') || n.startsWith('explicit')) veh += m; else rigid += m; }
  return { total: median(gpuTotal), vehicle: veh, rigid };
}
window.__gpu = () => ({ total: [...gpuTotal], split: gpuSplit(), segments: Object.fromEntries([...gpuSeg].map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length])) });
window.__gpuReset = () => { gpuSeg.clear(); gpuTotal = []; };
const onFrame = (f) => {
  const c = f.counters();
  if (c) awake = c.awake;
  for (const t of f.gpuTimes() || []) {
    gpuTotal.push(t.totalMs); if (gpuTotal.length > 120) gpuTotal.shift();
    pacer.reportGpu(t.totalMs, 1);
    const per = new Map();
    for (const [n, ms] of t.segments) per.set(n, (per.get(n) || 0) + ms);
    for (const [n, ms] of per) { const a = gpuSeg.get(n) || []; a.push(ms); if (a.length > 120) a.shift(); gpuSeg.set(n, a); }
  }
};
const nf = (x) => x.toLocaleString('en-US');
function hud(scale) {
  const [xs] = world.explicitSteps();
  const rt = simRate / RATE / scale;
  const g = gpuSplit();
  const rows = [
    ['bodies', nf(world.bodyCount())],
    ['awake bodies', nf(awake)],
    ['car beams broken', nf(beamsBroken)],
    ['soft-body steps', `${nf(xs)} (2 kHz)`],
    ['World steps/s', RECORD ? '60 (frame-locked)' : `${simRate.toFixed(0)} · ${Math.min(100, 100 * rt).toFixed(0)} % real time`],
    ...(RECORD ? [] : [['FPS', fps.toFixed(0)]]),
    ...(TIMING && gpuTotal.length ? [['GPU / step', `${g.total.toFixed(2)} ms`]] : []),
    ...(TIMING === 'phases' && gpuTotal.length ? [['  rigid · vehicle', `${g.rigid.toFixed(2)} · ${g.vehicle.toFixed(2)} ms`]] : []),
  ];
  statsEl.innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join('');
  slowTag.style.display = scale < 1 ? 'block' : 'none';
  if (inspect) inspectHud();
  const s = carState[0];
  kmhEl.textContent = (3.6 * Math.abs(s.v[0] * s.fwd[0] + s.v[2] * s.fwd[2])).toFixed(0);
}
window.__world = world;
window.__layout = layout;
window.__state = () => ({ impactAt, beamsBroken, awake, steps: world.explicitSteps(), bodies: world.bodyCount(), simRate, fps, t: simSteps / RATE, cars: carState, gpu: TIMING ? window.__gpu() : null });
window.__drive = (i) => { autoOverride = i; };
// A snapshot of car `i` as it stands (crash-orbit.mjs; crash-orbit.html draws it):
// its explicit nodes (world positions: local + the vehicle's origin), its broken
// beams, and the buffers the renderer skins from (its node and beam spans, the whole
// misc buffer with the raycast wheels' records, the renderer's node state), base64.
window.__snapshot = async (i = 0) => {
  await device.queue.onSubmittedWorkDone();
  const nb = nodesPer[i] * 48, bb = beamsPer[i] * 32, misc = world.explicitMiscBuffer();
  const bufs = [[world.explicitNodesBuffer(), spans[2 * i] * 48, nb], [misc, 0, misc.size], [world.explicitBeamsBuffer(), spans[2 * i + 1] * 32, bb]];
  const enc = device.createCommandEncoder();
  const reads = bufs.map(([src, off, size]) => { const rb = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); enc.copyBufferToBuffer(src, off, rb, 0, size); return rb; });
  const state = cars.readNodeState(enc, carIds[i]);
  device.queue.submit([enc.finish()]);
  const [nodes, miscB, beams] = await Promise.all(reads.map(async (rb) => { await rb.mapAsync(GPUMapMode.READ); const b = new Uint8Array(rb.getMappedRange().slice(0)); rb.destroy(); return b; }));
  const nodeState = new Uint8Array((await state()).buffer);
  const b64 = (u8) => { let s = ''; for (let k = 0; k < u8.length; k += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(k, k + 0x8000)); return btoa(s); };
  const f = new Float32Array(nodes.buffer), o = new Float32Array(miscB.buffer, 16 * i, 4), bf = new Float32Array(beams.buffer);
  const origin = [o[0], o[1], o[2]];
  const positions = Array.from({ length: nodesPer[i] }, (_, k) => [0, 1, 2].map((j) => +(f[k * 12 + j] + origin[j]).toFixed(5)));
  const broken = []; for (let k = 0; k < beamsPer[i]; k++) if (bf[k * 8 + 6] !== 0) broken.push(k);
  return { format: 'rubble-crash-snapshot/1', car: kind, carName: NAME[0], vehicle: i, paint: PAINTS[i % PAINTS.length], query: location.search, t: simSteps / RATE, impactAt, ground: G,
    nodeCount: nodesPer[i], beamCount: beamsPer[i], origin, positions, broken, beamsBroken: broken.length,
    gpu: { nodes: b64(nodes), misc: b64(miscB), beams: b64(beams), nodeState: b64(nodeState), wheelRecords: Array.from(world.explicitWheelRecords(i)) } };
};
statusEl.textContent = `built in ${(buildMs / 1000).toFixed(1)} s`;
canvas.focus();

// ---------------------------------------------------------------- loops
const pacer = new FramePacer(RATE, Number(qs.get('minFps')) || 0);
if (RECORD) {
  // Frame-locked (the recorder): one video frame of 1/fps wall seconds a call, whole
  // World steps, the rest shown as lead.
  let acc = 0;
  window.__rec = {
    async frame(fpsV = 60, scaleOverride = null) {
      const scale = scaleOverride ?? slowAt(simSteps / RATE);
      acc += RATE * scale / fpsV;
      const k = Math.floor(acc + 1e-6); acc -= k;
      let s = 0;
      if (k > 0) await stepFrames(world, k, onFrame, () => applyInputs((simSteps + s++) / RATE));
      simSteps += k;
      await draw(acc / RATE, k / RATE, 1 / fpsV);
      await device.queue.onSubmittedWorkDone();
      simRate = RATE;
      hud(scale);
      return { t: simSteps / RATE, scale, beamsBroken, impactAt, cars: carState };
    },
    set(o) {
      if ('cam' in o) { camMode = o.cam; cam.init = false; }
      if ('inspect' in o) { if (o.inspect) startInspect(o.car ?? 0); else stopInspect(); }
      return true;
    },
  };
  hud(1);
  window.__loadTimes = loading.done();
  window.__ready = true;
} else {
  let lastNow = null, hudAt = 0;
  async function frame(now) {
    frames++;
    if (now - fpsAt > 1000) { fps = frames * 1000 / (now - fpsAt); frames = 0; fpsAt = now; }
    const dt = lastNow === null ? 0 : (now - lastNow) / 1000;
    lastNow = now;
    if (stop.stopped) return;
    stop.check(simSteps / RATE);
    try {
      const scale = slowAt(simSteps / RATE);
      applyInputs(simSteps / RATE);
      const owed = pacer.advance(dt, scale, 4);
      let taken = 0;
      for (let k = 0; k < owed; k++) {
        if (!world.canStep()) break;
        world.step();
        taken++;
      }
      simSteps += taken; simCount += taken;
      if (now - simAt > 1000) { simRate = simCount * 1000 / (now - simAt); simCount = 0; simAt = now; }
      pollFrame(world, onFrame);
      draw(Math.min(pacer.lead(), 1 / RATE), taken / RATE, pacer.shownDt() || dt);
      if (now - hudAt > 250) { hud(scale); hudAt = now; }
    } catch (e) { fail(e); return; }
    requestAnimationFrame(frame);
  }
  window.__loadTimes = loading.done();
  window.__ready = true;
  requestAnimationFrame(frame);
}
