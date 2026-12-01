// @ts-check
// one-world.html's page script, kept out of the HTML so tsc checks it against the world wasm's
// generated declarations (npm run typecheck).
// Thin page: the scenes are rubble::showcase_scene (Rust), all physics is Rust/Slang
// in one World. This page orchestrates (preset, pacing, camera) and draws: the
// World's colliders and sky (one-world-render.mjs), the cars' textured bodies skinned
// on the World's explicit node buffer (showcase-car-render.mjs). The cars: converted
// BeamNG community vehicles (beamng-mod.mjs: the files are fetched here, parsed and
// built in Rust), or Rubble's authored sedan.
import { createShowcase, loadWasm, showcaseCar, pollFrame, stepFrames, errorText, FramePacer } from './rubble-world.mjs';
import { createLoading } from './load-progress.mjs';
import { createStabilityStop } from './stability-stop.mjs';
import { createShowcaseCarRenderer } from './showcase-car-render.mjs';
import { loadMod, modVisual, modTextures } from './beamng-mod.mjs';
import { createSceneRenderer } from './one-world-render.mjs';

const qs = new URLSearchParams(location.search);
const PRESETS = {
  house: { label: 'Into the house', title: 'Into the house', sub: (car) => `${car} at 120 km/h into a prefractured brick wall` },
  crates: { label: 'Crate wall', title: 'Crate wall', sub: (car) => `${car} at 50 km/h into a wall of 30 loose crates` },
  twoway: { label: 'Two-way', title: 'Rigid on soft', sub: (car) => `a 3 t slab and a 4.5 t wrecking ball on a parked ${car}` },
  convoy: { label: 'Convoy', title: 'Convoy', sub: (car, n, cars) => `${['', '', 'two', 'three', 'four'][n]} ${cars} side by side, each into its own house` },
};
// The cars (?car=): a converted BeamNG community vehicle in __mods (community_cache;
// never committed) on its JBeam pressure wheels in JBeam mode, or ?car=sedan
// Rubble's authored sedan. ?pc= another configuration. A missing vehicle folder
// falls back to the sedan. (The Hirochi CCF does not fit: into a house it meets more
// than a vehicle's 1,024 proxy shapes, CouplingCapacity's limit.)
// `strength`: the houses' bond capacity scale for these cars. The authored sedan's
// houses have ShowcaseHouses::showcase()'s lime mortar (0.25, 75 kPa in tension);
// a 1.3 t ETK at 120 km/h goes through that wall whole and out of sight (and at the
// cuboid house's own 0.3 MPa nearly so), so its houses have a cement mortar's
// 0.45 MPa (1.5): it stops with its front in the wall.
const MODS = {
  etk: { base: './__mods/etkk_tex', pc: 'etkk/kc6.pc', name: 'ETK K-series', strength: 1.5 },
};
const PRESET = PRESETS[qs.get('preset')] ? qs.get('preset') : 'house';
const N = PRESET === 'convoy' ? Math.max(2, Math.min(4, Number(qs.get('n')) || 4)) : 1;
const RECORD = qs.has('record');
const CLEAN = qs.has('clean') || RECORD;
if (CLEAN) document.body.classList.add('clean');
const SAMPLES = Number(qs.get('msaa') || 4);
const statusEl = document.getElementById('status');
const errEl = document.getElementById('err');
const fail = (e) => { errEl.textContent = errorText(e); window.__failed = String(e?.message ?? e); console.error(e); };
document.getElementById('capTitle').textContent = PRESETS[PRESET].title;

// ---------------------------------------------------------------- controls
const go = (k, v) => { qs.set(k, v); location.search = qs.toString(); };
const presetsEl = document.getElementById('presets');
for (const [k, p] of Object.entries(PRESETS)) {
  const b = document.createElement('button');
  b.textContent = p.label; if (k === PRESET) b.className = 'on';
  b.onclick = () => go('preset', k);
  presetsEl.appendChild(b);
}
const nSel = document.getElementById('nSel');
for (const n of [2, 3, 4]) nSel.add(new Option(String(n), String(n), n === N, n === N));
nSel.onchange = () => go('n', nSel.value);
if (PRESET !== 'convoy') document.getElementById('nRow').style.display = 'none';
const CAMS = { director: 'Director', chase: 'Chase', side: 'Impact side', orbit: 'Orbit', top: 'Drone', free: 'Free' };
const camSel = document.getElementById('camSel');
let camMode = CAMS[qs.get('cam')] ? qs.get('cam') : 'director';
for (const [k, v] of Object.entries(CAMS)) camSel.add(new Option(v, k, k === camMode, k === camMode));
camSel.onchange = () => { camMode = camSel.value; };
let autoSlow = qs.get('slowmo') !== '0';
const slowBtn = document.getElementById('slowBtn');
const showSlow = () => { slowBtn.className = autoSlow ? 'on' : ''; };
showSlow();
slowBtn.onclick = () => { autoSlow = !autoSlow; showSlow(); };
document.getElementById('again').onclick = () => location.reload();
let manualSlow = false;
addEventListener('keydown', (e) => {
  if (e.key === 's' || e.key === 'S') manualSlow = !manualSlow;
  if (e.key === 'r' || e.key === 'R') location.reload();
});
if (!navigator.gpu) { fail('WebGPU is not available in this browser'); throw new Error('no WebGPU'); }

// ---------------------------------------------------------------- world
statusEl.textContent = 'building the car and the scene…';
const loading = createLoading({ title: 'Loading Rubble' });
loading.stage('Loading the physics engine (wasm)');
const t0 = performance.now();
await loadWasm();
// The car, and each one's paint (a convoy's cars differ; visual only).
const PAINTS = [[0.6, 0.04, 0.03], [0.02, 0.12, 0.42], [0.85, 0.55, 0.05], [0.05, 0.3, 0.12]];
let kind = MODS[qs.get('car')] || qs.get('car') === 'sedan' ? qs.get('car') : 'etk';
let mod = null;
if (kind !== 'sedan') {
  statusEl.textContent = `loading the ${MODS[kind].name}…`;
  loading.stage(`Loading the ${MODS[kind].name}`);
  try { mod = await loadMod(MODS[kind].base, { pc: qs.get('pc') || MODS[kind].pc }); } catch (e) { console.warn(`${e.message} The sedan instead.`); kind = 'sedan'; }
}
const NAMES = { sedan: ['soft-body sedan', 'soft-body sedans'], etk: ['ETK K-series', 'ETK K-series cars'] };
document.getElementById('capSub').textContent = PRESETS[PRESET].sub(NAMES[kind][0], N, NAMES[kind][1]);
// Each car's visual: the sedan's (wasm showcaseCar) or the vehicle's flexbodies
// bound to its solver nodes (wasm jbeamVisual), in its paint.
statusEl.textContent = 'building the cars\' bodies…';
loading.stage('Building the cars\' bodies (Rust)');
await loading.paint();
const RES = qs.get('res') || 'low';
const visuals = Array.from({ length: N }, (_, i) => {
  const paint = PAINTS[i % PAINTS.length];
  if (kind === 'sedan') { const c = showcaseCar({ style: qs.get('style') || 'sedan', resolution: RES, paint }); c.visual.lod = [c.visualLod, c.visualFar]; return c; }
  const r = modVisual(mod, { native: true, paint });
  if (i === 0) console.log('flexbodies', JSON.stringify(r.report));
  return r;
});
// The World's vehicle: the mod's files (Rust parses and builds it), or the sedan's .truck.
const spec = { vehicles: [mod ? { jbeam: mod.files, pc: mod.pc } : { truck: visuals[0].truck }], preset: PRESET, count: N };
if (qs.has('speed')) spec.speed = Number(qs.get('speed'));
if (qs.has('runUp')) spec.runUp = Number(qs.get('runUp'));
if (qs.has('strength')) spec.strength = Number(qs.get('strength'));
else if (mod) spec.strength = MODS[kind].strength;
if (qs.has('supportLoss')) spec.supportLoss = qs.get('supportLoss') === '1';
statusEl.textContent = 'building the scene…';
loading.stage('Opening the GPU');
await loading.paint();
let made;
try { made = await createShowcase(spec, loading.progress); } catch (e) { loading.fail({ detail: errorText(e) }); fail(e); throw e; }
const { world, layout } = made;
loading.stage('Building the renderers');
const buildMs = performance.now() - t0;
const device = world.device();
const TIMING = qs.get('timing');
if (TIMING) { try { world.setGpuTiming(TIMING); } catch (e) { console.warn('gpu timing', e); } }
const gpuSeg = new Map(); let gpuTotal = [];
window.__gpu = () => ({ total: [...gpuTotal], segments: Object.fromEntries([...gpuSeg].map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length])) });
window.__gpuReset = () => { gpuSeg.clear(); gpuTotal = []; };
// The stop on an unstable simulation or a lost device (stability-stop.mjs; the
// judgement is Rust's, read-only): once stopped the page takes no more steps and
// draws no more frames, and never rebuilds by itself.
const stop = createStabilityStop(world.explicitHealth() ?? null, { params: { query: location.search } });
device.lost.then((i) => { stop.lost(`${i.reason}: ${i.message}`); fail('device lost: ' + i.message); });
device.addEventListener('uncapturederror', (e) => fail('gpu: ' + ((e.error && e.error.message) || e.error)));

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
const env = createSceneRenderer(device, { format, depthFormat: DEPTH, sampleCount: SAMPLES });
const cars = createShowcaseCarRenderer(device, { format, depthFormat: DEPTH, sampleCount: SAMPLES, perfSkip: ['reflect'] });
cars.setSolver(world.explicitNodesBuffer(), world.explicitMiscBuffer(), world.explicitBeamsBuffer());
const spans = world.explicitSpans();
const nodesPer = visuals.map((v) => v.visual.nodeCount), beamsPer = visuals.map((v) => v.visual.beamRest0.length);
// The vehicle's colour and data maps (decoded in the wasm), shared by every car.
if (mod && qs.get('tex') !== '0') {
  statusEl.textContent = 'decoding the textures…';
  loading.stage('Decoding the textures');
  const vis = visuals[0].visual;
  const [colour, data] = await Promise.all([modTextures(mod, vis.textures), modTextures(mod, vis.dataTextures)]);
  if (colour.length) cars.setTextures(colour, 1024);
  if (data.length) cars.setDataTextures(data, 1024);
}
for (let i = 0; i < N; i++) cars.addCar(visuals[i].visual, { nodeOffset: spans[2 * i], beamOffset: spans[2 * i + 1], vehicle: i, lod: visuals[i].visual.lod });
const G = layout.ground;
// The road under the cars (the convoy: a wide apron).
const xs = layout.vehicles.map((v) => v.front[0]);
const roadHalf = PRESET === 'convoy' ? (Math.max(...xs) - Math.min(...xs)) / 2 + 3.6 : 3.4;
const roadX = (Math.max(...xs) + Math.min(...xs)) / 2;

// ---------------------------------------------------------------- readbacks
// The cars' nodes (the camera follows their centroid) and beams (the HUD's broken
// beams), copied to mappable buffers; one map in flight each.
const nodeBytes = (spans[2 * (N - 1)] + nodesPer[N - 1]) * 48;
const beamBytes = (spans[2 * (N - 1) + 1] + beamsPer[N - 1]) * 32;
const nodeRead = device.createBuffer({ size: nodeBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const miscRead = device.createBuffer({ size: 16 * N, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const beamRead = device.createBuffer({ size: beamBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
let nodeBusy = false, beamBusy = false;
const DIRS = [[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]];
const carState = layout.vehicles.map((v) => { const d = DIRS[v.turns % 4]; return { c: [v.front[0] - 2.3 * d[0], G + 0.7, v.front[2] - 2.3 * d[2]], v: d.map((x) => x * v.speed) }; });
let beamsBroken = 0;
async function readNodes(enc) {
  if (nodeBusy) return null;
  nodeBusy = true;
  enc.copyBufferToBuffer(world.explicitNodesBuffer(), 0, nodeRead, 0, nodeBytes);
  enc.copyBufferToBuffer(world.explicitMiscBuffer(), 0, miscRead, 0, 16 * N);
  return async () => {
    await Promise.all([nodeRead.mapAsync(GPUMapMode.READ), miscRead.mapAsync(GPUMapMode.READ)]);
    const f = new Float32Array(nodeRead.getMappedRange());
    const o = new Float32Array(miscRead.getMappedRange());
    for (let i = 0; i < N; i++) {
      const c = [0, 0, 0], v = [0, 0, 0];
      const a = spans[2 * i];
      for (let k = 0; k < nodesPer[i]; k++) for (let j = 0; j < 3; j++) { c[j] += f[(a + k) * 12 + j]; v[j] += f[(a + k) * 12 + 4 + j]; }
      carState[i] = { c: c.map((x, j) => x / nodesPer[i] + o[4 * i + j]), v: v.map((x) => x / nodesPer[i]) };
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
    for (let i = 0; i < N; i++) { const a = spans[2 * i + 1]; for (let k = 0; k < beamsPer[i]; k++) if (f[(a + k) * 8 + 6] !== 0) n++; }
    beamsBroken = n;
    beamRead.unmap();
    beamBusy = false;
  };
}

// ---------------------------------------------------------------- camera
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const norm3 = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const FOV = Number(qs.get('fov') || 50) * Math.PI / 180;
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
function invert(m) {
  const a = m, o = new Float32Array(16);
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
const T = layout.impactTime;
// The first car's approach: its heading and the side a camera stands on.
const D0 = DIRS[layout.vehicles[0].turns % 4], L0 = [D0[2], 0, -D0[0]];
const H0 = D0[2];
const I = layout.impact;
const centroid = () => mul3(carState.reduce((a, s) => add3(a, s.c), [0, 0, 0]), 1 / N);
const houseMid = layout.houses.length ? mul3(layout.houses.reduce((a, h) => add3(a, h), [0, 0, 0]), 1 / layout.houses.length) : [0, G, 0];
// Slow motion (time scale) at simulated time t: ×4 slower through the strike.
// The impact: given (?impactAt=, a replay's pre-roll) or seen (the first car beams
// or house bonds the strike breaks, as the readbacks report them). Slow motion ×4
// runs from it for SLOW_FOR simulated seconds.
let impactAt = qs.has('impactAt') ? Number(qs.get('impactAt')) : null;
const PRE = impactAt != null ? 0.08 : 0;
const SLOW_FOR = { house: 1.1, crates: 1.0, twoway: 1.3, convoy: 1.2 }[PRESET];
let bonds0 = null;
function detect(t) {
  if (impactAt != null) return;
  if (bonds0 === null && t > 0.25) bonds0 = broken;
  if (beamsBroken >= 3 || (bonds0 !== null && broken > bonds0 + 3)) impactAt = Math.max(0, t - 1 / 60);
}
const slowAt = (t) => (manualSlow || (autoSlow && impactAt != null && t >= impactAt - PRE && t < impactAt + SLOW_FOR)) ? 0.25 : 1;
// The first car's distance to the impact point (the chase cuts to the impact shot near it).
const toImpact = () => Math.hypot(carState[0].c[0] - I[0], carState[0].c[2] - I[2]) - 2.3;
// Shots: [eye, target] for a mode at simulated time t (`orbitT` wall seconds of orbit).
function shot(mode, t, wall) {
  const c = centroid();
  const v = carState[0].v;
  const head = Math.hypot(v[0], v[2]) > 2 ? norm3([v[0], 0, v[2]]) : [0, 0, 1];
  switch (mode) {
    case 'chase': {
      if (PRESET === 'convoy') return [add3(c, [-4, 6.5, -15 * H0]), add3(c, [0, 0, 9 * H0])];
      if (PRESET === 'twoway') return [add3(c, [-6, 3.5, -9]), add3(c, [0, 0.6, 0])];
      return [add3(c, add3(mul3(head, -8.5), [1.6, 2.4, 0])), add3(c, add3(mul3(head, 6), [0, 0.6, 0]))];
    }
    case 'side': {
      if (PRESET === 'house') return [add3(I, add3(add3(mul3(L0, 6.8), mul3(D0, -4.6)), [0, 1.3, 0])), add3(I, add3(add3(mul3(L0, -0.8), mul3(D0, -0.6)), [0, -0.2, 0]))];
      if (PRESET === 'crates') return [add3(I, [7.5, 1.1, 0.6]), mix3(add3(I, [0, 0.8, 1.6]), c, 0.35)];
      if (PRESET === 'twoway') return [[5.2, G + 2.1, 6.4], [-0.3, G + 1.1, 0]];
      return [add3(houseMid, [Math.max(...xs) - houseMid[0] + 9, 4.5, 13 * -H0]), add3(houseMid, [0, 1.2, 3.5 * -H0])];
    }
    case 'top': return [add3(c, add3(add3(mul3(L0, -5), mul3(D0, -7.5)), [0, PRESET === 'convoy' ? 16 : 9, 0])), add3(c, mul3(D0, 2))];
    case 'orbit': {
      const around = PRESET === 'twoway' ? [0, G + 1.0, 0] : mix3(houseMid[0] !== undefined && layout.houses.length ? add3(houseMid, [0, 1.2, 0]) : add3(I, [0, 0.5, 2]), c, 0.5);
      const r = PRESET === 'convoy' ? 26 : PRESET === 'twoway' ? 9.5 : 15;
      const a = 0.6 + wall * 0.12;
      return [add3(around, [r * Math.sin(a), PRESET === 'convoy' ? 9 : 4.2, -r * Math.cos(a)]), around];
    }
  }
  return null;
}
// The director: chase, then the impact side, then a slow orbit (cuts, not blends).
function direct(t) {
  if (PRESET === 'twoway') return t < 0.55 ? 'chase' : t < T + 2.6 ? 'side' : 'orbit';
  const near = impactAt != null ? t >= impactAt - 0.35 : toImpact() < 8;
  if (!near) return 'chase';
  cam.sideAt ??= t;
  return t < cam.sideAt + 3.2 ? 'side' : 'orbit';
}
const cam = { eye: [0, 0, 0], at: [0, 0, 0], init: false, lastMode: null, orbitWall: 0 };
const free = { yaw: 0.8, pitch: 0.35, dist: 18, target: [I[0], G + 1, I[2]] };
let drag = null;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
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
canvas.addEventListener('wheel', (e) => { e.preventDefault(); free.dist = Math.max(3, Math.min(400, free.dist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
function updateCamera(t, wallDt) {
  if (camMode === 'free') {
    const cp = Math.cos(free.pitch);
    cam.eye = [free.target[0] + free.dist * cp * Math.sin(free.yaw), free.target[1] + free.dist * Math.sin(free.pitch), free.target[2] + free.dist * cp * Math.cos(free.yaw)];
    cam.at = [...free.target];
    return;
  }
  const mode = camMode === 'director' ? direct(t) : camMode;
  if (mode === 'orbit') cam.orbitWall += wallDt; else cam.orbitWall = 0;
  const [eye, at] = shot(mode, t, cam.orbitWall);
  // A cut on a new shot; within a shot, a soft follow (time constants in wall s).
  if (!cam.init || mode !== cam.lastMode) { cam.eye = eye; cam.at = at; cam.init = true; cam.lastMode = mode; return; }
  const ke = 1 - Math.exp(-wallDt / (mode === 'chase' ? 0.12 : 0.5)), ka = 1 - Math.exp(-wallDt / (mode === 'chase' ? 0.08 : 0.35));
  cam.eye = mix3(cam.eye, eye, ke); cam.at = mix3(cam.at, at, ka);
  cam.eye[1] = Math.max(cam.eye[1], G + 0.4);
}

// ---------------------------------------------------------------- frame
let depthTex = null, msaaTex = null;
let simSteps = 0;
const RATE = 1 / world.solver().dt;
let lastDraw = 0;
function draw(lead, simDt, wallDt) {
  if (!depthTex || depthTex.width !== canvas.width || depthTex.height !== canvas.height) {
    depthTex?.destroy(); msaaTex?.destroy();
    depthTex = device.createTexture({ size: [canvas.width, canvas.height], format: DEPTH, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    msaaTex = SAMPLES > 1 ? device.createTexture({ size: [canvas.width, canvas.height], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT }) : null;
  }
  const t = simSteps / RATE + lead;
  detect(t);
  updateCamera(t, wallDt);
  const aspect = canvas.width / canvas.height;
  const vp = viewProj(cam.eye, cam.at, aspect, 0.1, 1500);
  const focus = mix3(cam.at, centroid(), 0.3);
  env.frame({ viewProj: vp, invViewProj: invert(vp), eye: cam.eye, focus: [focus[0], G, focus[2]], ground: G, lead, time: performance.now() / 1000,
    road: [roadHalf, roadX, 400], rod: layout.ropes[0] || null });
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
  pass.end();
  const finishNodes = readNodes(enc);
  const now = performance.now();
  const finishBeams = now - lastDraw > 400 || RECORD ? readBeams(enc) : null;
  if (finishBeams) lastDraw = now;
  device.queue.submit([enc.finish()]);
  return Promise.all([finishNodes.then((f) => f?.()), finishBeams?.then((f) => f?.())]);
}

// ---------------------------------------------------------------- HUD
const statsEl = document.getElementById('stats');
const slowTag = document.getElementById('slowTag');
let broken = 0, fps = 0, frames = 0, fpsAt = performance.now(), simAt = performance.now(), simCount = 0, simRate = 0;
const onFrame = (f) => {
  broken += f.bondsBroken();
  if (TIMING) for (const t of f.gpuTimes() || []) {
    gpuTotal.push(t.totalMs); if (gpuTotal.length > 120) gpuTotal.shift();
    pacer.reportGpu(t.totalMs, 1);
    const per = new Map();
    for (const [n, ms] of t.segments) per.set(n, (per.get(n) || 0) + ms);
    for (const [n, ms] of per) { const a = gpuSeg.get(n) || []; a.push(ms); if (a.length > 120) a.shift(); gpuSeg.set(n, a); }
  }
};
const nf = (x) => x.toLocaleString('en-US');
function hud(scale) {
  const [xs2] = world.explicitSteps();
  const rt = simRate / RATE / scale;
  const rows = [
    ['bonds broken', nf(broken)],
    ['rigid bodies', nf(world.bodyCount())],
    [layout.chunks ? 'house chunks' : 'crates', layout.chunks ? `${nf(layout.chunks)} in ${layout.houses.length}` : layout.crates ? nf(layout.crates) : '—'],
    ['car beams broken', nf(beamsBroken)],
    ['soft-body steps', `${nf(xs2)} (2 kHz)`],
    ['World steps/s', RECORD ? '60 (frame-locked)' : `${simRate.toFixed(0)} · ${Math.min(100, 100 * rt).toFixed(0)} % real time`],
    ...(RECORD ? [] : [['FPS', fps.toFixed(0)]]),
    ...(TIMING && gpuTotal.length ? [['GPU / step', `${[...gpuTotal].sort((a, b) => a - b)[gpuTotal.length >> 1].toFixed(2)} ms`]] : []),
  ];
  statsEl.innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join('');
  slowTag.style.display = scale < 1 ? 'block' : 'none';
}
window.__world = world;
window.__layout = layout;
window.__state = () => ({ impactAt, broken, beamsBroken, steps: world.explicitSteps(), bodies: world.bodyCount(), simRate, fps, t: simSteps / RATE, cars: carState, gpu: TIMING ? window.__gpu() : null });
statusEl.textContent = `built in ${(buildMs / 1000).toFixed(1)} s`;

// ---------------------------------------------------------------- loops
const pacer = new FramePacer(RATE, Number(qs.get('minFps')) || 0);
if (RECORD) {
  // Frame-locked (the recorder): one video frame of 1/fps wall seconds a call, at the
  // director's time scale; whole World steps, the rest shown as lead.
  let acc = 0;
  window.__rec = {
    async frame(fpsV = 60, scaleOverride = null) {
      const scale = scaleOverride ?? slowAt(simSteps / RATE);
      acc += RATE * scale / fpsV;
      const k = Math.floor(acc + 1e-6); acc -= k;
      if (k > 0) { await stepFrames(world, k, onFrame); simSteps += k; }
      await draw(acc / RATE, k / RATE, 1 / fpsV);
      await device.queue.onSubmittedWorkDone();
      simRate = RATE;
      hud(scale);
      return { t: simSteps / RATE, scale, broken, beamsBroken };
    },
    set(o) { if ('cam' in o) { camMode = o.cam; cam.init = false; } if ('slow' in o) autoSlow = o.slow; return true; },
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
