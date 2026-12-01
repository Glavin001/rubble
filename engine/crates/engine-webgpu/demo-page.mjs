// @ts-check
// demo.html's page script (the physics demo scenes), kept out of the HTML so tsc checks it
// against the world wasm's generated declarations (npm run typecheck).
// The physics is rubble's World (engine-world-wasm) on the browser's WebGPU:
// the host native and Unreal run. The step is `World::step` (engine-exec's
// rigid_plan); this page builds the scene through World, renders the world's
// body and collider buffers in place, and keeps the camera, input, HUD,
// benchmark protocol and checks.
import { createWorld, createScene, sceneFromQuery, pollFrame, stepFrames, drain, macrotask, saveState, errorText, FramePacer } from './rubble-world.mjs';
import { parseDemoQuery, demoSolver, SLEEP_OFF_TIME } from './demo-config.mjs';
import { restoreSceneOrder } from './spatial-order.mjs';
import { runRingRegression } from './ring-regression.mjs';
import { runGablesRegression } from './gables-regression.mjs';
// @ts-ignore: a cache-busting query on the specifier, which tsc cannot resolve
import { measurePhysicsBatches, assertBenchmarkWorkload } from './physics-benchmark.mjs?v=3';
import { installJointControls } from './joint-interaction.mjs';
import { createRigidLayer } from './layers.mjs';
const statusEl = document.getElementById('status');
const errEl = document.getElementById('err');
const warnEl = document.getElementById('warn');
const canvas = /** @type {HTMLCanvasElement} */ (document.getElementById('c'));
// The first failure stays on the page with what was running when it came (the status
// line) and the device's limits; later ones (a GPU error is often followed by a
// failed readback map) are appended, so the cause is not overwritten by its effects.
let diagLimits = '';
const fail = (e) => {
  const text = `${errorText(e)}\n  [while: ${statusEl.textContent}]`;
  errEl.textContent = errEl.textContent ? `${errEl.textContent}\n${text}` : `${text}${diagLimits ? `\n  [device: ${diagLimits}]` : ''}`;
  statusEl.textContent = 'stopped';
  window.__failed = window.__failed ? `${window.__failed}\n${String(e)}` : String(e);
};
// A GPUError's whole text: its type and message (WebKit's message can be terse; the
// type and the status line say more), and a device loss's reason and message.
const gpuErrorText = (err) => err ? `${err.constructor?.name ?? 'GPUError'}: ${err.message || String(err)}` : 'unknown GPU error';
// Setup runs at module top level (scene snapshots, world, pipelines); show
// its failures on the page instead of only in the console.
addEventListener('unhandledrejection', (e) => { fail(e.reason); e.preventDefault(); });
addEventListener('error', (e) => fail(e.error || e.message));
const warnOnce = (() => {
  const seen = new Set();
  return (msg) => {
    if (seen.has(msg)) return;
    seen.add(msg);
    warnEl.style.display = 'block';
    warnEl.textContent = (warnEl.textContent ? warnEl.textContent + '\n' : '') + msg;
  };
})();

// Scene, World configuration and page switches (demo-config.mjs): every
// kernel switch maps onto World's ContactStorage / EngineFeatures.
const Q = parseDemoQuery(location.search);
const { qs, scene, cfg } = Q;
const benchmarkOnly = Q.benchOnly, benchmarkEnabled = Q.bench;
const regressionKind = Q.check;
const regressionEnabled = !!regressionKind;
const regressionSteps = regressionKind === 'gables' ? 240 : 480;
if (regressionEnabled || benchmarkEnabled) {
  const modeEl = document.getElementById('mode');
  modeEl.hidden = false;
  modeEl.append(regressionEnabled
    ? `Automated check: rendering pauses during ${regressionSteps} physics steps, then stops after the result. `
    : benchmarkOnly ? 'Physics benchmark: fixed lead-in and timing window, then stops. '
    : 'Benchmark mode: playback pauses for measurement, then restarts. ');
  const liveLink = document.createElement('a');
  const liveUrl = new URL(location.href);
  liveUrl.searchParams.delete('check');
  liveUrl.searchParams.delete('bench');
  liveLink.href = liveUrl.href;
  liveLink.textContent = 'Open uninterrupted live demo';
  liveLink.style.color = '#b8d7ff';
  modeEl.append(liveLink);
}
const sceneSelect = /** @type {HTMLSelectElement} */ (document.getElementById('sceneSelect'));
for (const [id, s] of Object.entries(Q.scenes)) {
  const opt = document.createElement('option');
  opt.value = id;
  opt.textContent = s.title;
  if (id === scene) opt.selected = true;
  sceneSelect.appendChild(opt);
}
sceneSelect.addEventListener('change', () => {
  const next = new URL(location.href);
  next.searchParams.set('scene', sceneSelect.value);
  next.searchParams.delete('check');
  if (sceneSelect.value !== 'pyramid') next.searchParams.delete('levels');
  location.href = next.href;
});

// RUBSNAP1 scenes (engine-scenes scene_export): the records go to World,
// which builds them (`importSnapshot`); the page reads the metadata and the
// collider radii it picks with.
async function loadSnapshot(id) {
  const base = `./generated/scenes/${id}`;
  const metaRes = await fetch(`${base}.json`);
  if (!metaRes.ok) throw new Error(`missing ${base}.json; run: cargo run -p engine-scenes --release --bin scene_export`);
  const meta = await metaRes.json();
  const bytes = new Uint8Array(await (await fetch(`${base}.bin`)).arrayBuffer());
  const [nb, nc, nm, nj] = new Uint32Array(bytes.buffer, 8, 4);
  const view = (off, n) => bytes.subarray(off, off + n);
  const bodiesAt = 24, collidersAt = bodiesAt + nb * 112, jointsAt = collidersAt + nc * 64 + nm * 16;
  return {
    meta, bytes,
    bodies: view(bodiesAt, nb * 112), colliders: view(collidersAt, nc * 64), joints: view(jointsAt, nj * meta.jointLayout.stride),
    counts: { bodies: nb, colliders: nc, joints: nj },
  };
}
const snap = cfg.snapshot ? await loadSnapshot(cfg.snapshot) : null;
if (snap) {
  cfg.iterations = cfg.iterations ?? snap.meta.iterations;
  cfg.cap = snap.meta.cap;
  cfg.title = `${cfg.title}, ${cfg.iterations} iterations`;
}
const lead = cfg.lead;
const eye0 = cfg.eye;
const look0 = cfg.look;
document.querySelector('h1').textContent = `Slang → WGSL · ${cfg.title}`;
let target = look0.slice();
const toEye = [eye0[0] - look0[0], eye0[1] - look0[1], eye0[2] - look0[2]];
let orbitDist = Math.hypot(...toEye);
let orbitYaw = Math.atan2(toEye[0], toEye[2]);
let orbitPitch = Math.asin(Math.max(-1, Math.min(1, toEye[1] / orbitDist)));
function cameraEye() {
  const cp = Math.cos(orbitPitch), sp = Math.sin(orbitPitch);
  const sy = Math.sin(orbitYaw), cy = Math.cos(orbitYaw);
  return [target[0] + orbitDist * cp * sy, target[1] + orbitDist * sp, target[2] + orbitDist * cp * cy];
}
let drag = null;
let jointControls = null;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  if (jointControls && (e.ctrlKey || e.altKey || e.metaKey) && e.button === 0) {
    try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events have no capture */ }
    jointControls.startGrab(e).catch(fail);
    return;
  }
  drag = { id: e.pointerId, x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
  try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events have no capture */ }
});
canvas.addEventListener('pointerup', (e) => {
  if (jointControls && jointControls.endGrab(e)) return;
  if (drag && drag.id === e.pointerId) drag = null;
});
canvas.addEventListener('pointermove', (e) => {
  if (jointControls && jointControls.moveGrab(e)) return;
  if (!drag || drag.id !== e.pointerId) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) {
    const eyeNow = cameraEye();
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const z = norm(sub(eyeNow, target));
    const x = norm(cross([0, 1, 0], z));
    const y = cross(z, x);
    const s = orbitDist * 0.0016;
    target = target.map((v, i) => v - (x[i] * dx + y[i] * dy) * s);
  } else {
    orbitYaw -= dx * 0.005;
    orbitPitch = Math.max(-1.2, Math.min(1.2, orbitPitch + dy * 0.005));
  }
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  orbitDist = Math.max(2, Math.min(cfg.far, orbitDist * Math.exp(e.deltaY * 0.0012)));
}, { passive: false });

// Sleep toggle. Scenes matching three-avbd (no sleeping) default to a 1e6 s
// timer; ?sleep=on|off overrides the scene default and stays in the URL.
// Changes apply from the next step; turning sleep off keeps already-sleeping
// bodies asleep until something wakes them.
let sleepTime = Q.sleepOn ? Q.sleepEnabledTime : SLEEP_OFF_TIME;
const solver = demoSolver(cfg, sleepTime, snap?.meta);
const dt = solver.dt;

// The world. Live play times each step on the GPU (timestamp queries) when the
// adapter has them, as the JS host's HUD did.
if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
const probe = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!probe) throw new Error('no WebGPU adapter');
const wantTimestamps = probe.features.has('timestamp-query');
const info = probe.info || {};
const liveTiming = wantTimestamps ? 'step' : 'off';
statusEl.textContent = `building ${scene}…`;
const killParam = new URLSearchParams(location.search).get('kill');
const killBelow = killParam === 'off' ? null : Number(killParam ?? -50);
if (killBelow !== null && !Number.isFinite(killBelow)) throw new Error(`kill=${killParam}: a height or off`);
// The page's switches over the scene's world (contact storage, engine features, solver
// constants, GPU timing) and where the world ends: bodies thrown off the ground fall
// forever and never sleep, so a fully settled scene could never stop stepping. Below
// this they are destroyed (reported in each frame's leftWorld). ?kill=<y>, ?kill=off.
const settings = {
  contacts: Q.contacts,
  features: Q.features,
  solver,
  gpuTiming: liveTiming,
  readbackPoses: false,
  ...(killBelow === null ? {} : { killBelow }),
};
// Built scenes are a SceneDef placed in Rust (rubble::play, the rigid family: its world
// from the scene table); snapshots are imported records on a world sized for them.
const sceneDef = snap ? null : await sceneFromQuery('rigid', location.search);
const world = snap
  ? await createWorld({ gravity: [0, snap.meta.params?.gravityY ?? -10, 0], capacity: cfg.cap, ...settings })
  : await createScene(sceneDef, settings);
const device = world.device();
diagLimits = world.deviceLimits?.() ?? '';
console.info(`rubble device limits: ${diagLimits}`);
device.lost.then((i) => fail(`device lost (${i.reason ?? 'unknown'}): ${i.message}`));
device.addEventListener('uncapturederror', (e) => fail('gpu: ' + gpuErrorText(e.error)));

// Bodies: slot k draws with collider k (body 0 and collider 0: the ground).
let handles, sceneBodies = null, order = null;
if (snap) {
  handles = world.importSnapshot(snap.bytes);
  jointControls = installJointControls({
    world, snap, handles, canvas, ccd: Q.ccd,
    camera: { eye: cameraEye, target: () => target, fovY: Math.PI / 5 },
  });
} else {
  // Built in Rust (engine-scenes `web`, engine-world `play::rigid::place`): the ground
  // slab, the scene's pieces, uploaded in Morton order with ?order=morton.
  const placed = world.placeScene(sceneDef);
  // Each scene body's starting position (scene order): the checks' reference.
  sceneBodies = Array.from({ length: placed.initial.length / 3 }, (_, i) => ({ p: Array.from(placed.initial.subarray(3 * i, 3 * i + 3)) }));
  if (scene === 'pyramid')
    document.querySelector('h1').textContent = `Slang → WGSL · settled pyramid ${cfg.levels} levels (~${sceneBodies.length - 1}), 10 iterations`;
  order = Q.spatialOrder ? { gpuToScene: placed.gpuToScene } : null;
  handles = { bodies: placed.bodies };
}
const bodyCount = world.bodyCount();
const drawCount = world.colliderCount() - 1;
const projectileSlot = jointControls ? jointControls.projectileSlot : 0xffffffff;
// The scene's first state: reset (R), and the benchmark's and checks' restarts.
const initialState = await saveState(world);
const initialMaxY = sceneBodies ? sceneBodies.reduce((m, b, i) => (i > 0 ? Math.max(m, b.p[1]) : m), 0) : 0;

// Frames: counters (named as the JS host's), GPU step times, overflow.
let last = { contact: 0, candidate: 0, awake: bodyCount - 1, color: 0, manifold: 0, overflow: 0, colorRounds: 0 };
const submitted = new Map();
let lastCompletion = 0;
let leftWorld = 0;
function onFrame(f) {
  leftWorld += f.leftWorld().length / 5;
  const c = f.counters();
  if (c) last = { contact: c.contacts, candidate: c.candidates, awake: c.awake, color: c.colors, manifold: c.manifolds, overflow: c.overflow, colorRounds: c.colorRounds };
  if (f.empty) return;
  const completedAt = performance.now();
  const times = f.gpuTimes();
  for (const t of times) {
    addStepCost(liveStepSample({ gpuMs: t.totalMs, submittedAt: submitted.get(t.step), completedAt, previousCompletedAt: lastCompletion }));
    frameTimes.push(t);
  }
  if (!times.length && submitted.has(f.lastStep))
    addStepCost(liveStepSample({ gpuMs: 0, submittedAt: submitted.get(f.lastStep), completedAt, previousCompletedAt: lastCompletion }));
  for (const s of submitted.keys()) if (s <= f.lastStep) submitted.delete(s);
  lastCompletion = completedAt;
}
let frameTimes = [];
const simStep = () => world.simSteps();
// One step as soon as a readback slot is free (benchmarks and checks).
async function stepOne() {
  while (!world.canStep()) { await macrotask(); pollFrame(world, onFrame); }
  if (jointControls) jointControls.beforeStep(simStep() * dt);
  world.step();
  pollFrame(world, onFrame);
}
const drainAll = () => drain(world, onFrame);

const sleepToggle = /** @type {HTMLInputElement} */ (document.getElementById('sleepToggle'));
const sleepLabel = document.getElementById('sleepLabel');
function setSleepEnabled(on) {
  sleepTime = on ? Q.sleepEnabledTime : SLEEP_OFF_TIME;
  world.setSolver({ sleepTime });
}
function syncSleepToggle(locked) {
  sleepToggle.checked = sleepTime < SLEEP_OFF_TIME;
  sleepToggle.disabled = !!locked;
  sleepLabel.classList.toggle('locked', !!locked);
}
syncSleepToggle(false);
sleepToggle.addEventListener('change', () => {
  setSleepEnabled(sleepToggle.checked);
  const next = new URL(location.href);
  next.searchParams.set('sleep', sleepToggle.checked ? 'on' : 'off');
  history.replaceState(null, '', next.href);
});

// Resting contacts (?rest=archive|carry|drop): the sleep archive by default (a world
// created with sleep on has it already; one created without gets it here, for the
// sleep toggle), and the resting-pair carry switched live (World::set_carry_rest),
// which takes over from the archive while it is on.
const carryRest = /** @type {HTMLInputElement} */ (document.getElementById('carryRest'));
const rest = Q.qs.get('rest') || 'archive';
if (rest === 'archive' && Q.contacts !== 'compact') world.enableSleepArchive();
carryRest.checked = world.carryRest();
carryRest.addEventListener('change', () => {
  world.setCarryRest(carryRest.checked);
  const next = new URL(location.href);
  next.searchParams.set('rest', carryRest.checked ? 'carry' : 'archive');
  history.replaceState(null, '', next.href);
});

function lookAt(eye, at, up) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const z = norm(sub(eye, at));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]),
    -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]),
    -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]),
    1,
  ]);
}

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, (near * far) / (near - far), 0,
  ]);
}

function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}


const context = /** @type {any} */ (canvas.getContext('webgpu'));
const format = navigator.gpu.getPreferredCanvasFormat();
const configure = () => {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, canvas.clientWidth * dpr);
  canvas.height = Math.max(1, canvas.clientHeight * dpr);
  context.configure({ device, format, alphaMode: 'opaque' });
};
configure();
addEventListener('resize', configure);

function restoreScene() {
  world.restoreState(initialState);
  // The saved state carries the solver as the page loaded; keep the sleep toggle's.
  world.setSolver({ sleepTime });
  leftWorld = 0;
  if (jointControls) jointControls.reset();
  last = { ...last, awake: bodyCount - 1 };
}

// Raw body records in scene order (body 0 the ground), as the queue leaves them.
async function readSceneBodies() {
  const words = await world.readBodyRecords(0, bodyCount);
  const bytes = words.buffer.slice(words.byteOffset, words.byteOffset + words.byteLength);
  return order ? restoreSceneOrder(bytes, order.gpuToScene) : bytes;
}

// Read outside the throughput window: bucket distribution determines how
// many cooperative lanes execute each body's primal solve.
async function readColorBuckets() {
  const counts = Array.from(await world.readColorCounts()).slice(0, cfg.cap.maxColors);
  const total = counts.reduce((sum, count) => sum + count, 0);
  if (total !== last.awake) throw new Error(`Color buckets cover ${total} bodies, but awake count is ${last.awake}; refusing invalid benchmark coverage.`);
  return counts;
}

// Fair three-avbd protocol (blind lead-in + median of 10-step batches). Runs only
// after the user has watched the impact, then restores for continued viewing.
// Each step goes through World (its readback included, as every page's).
let timingSamples;
async function benchWall() {
  for (let i = 0; i < lead; i++) {
    await stepOne();
    if (i % 10 === 9) {
      await drainAll();
      statusEl.textContent = `timing lead-in ${i + 1}/${lead} · contacts ${last.contact}`;
    }
  }
  await drainAll();
  const workloadStart = { ...last, colorBuckets: await readColorBuckets() };
  const sleepOn = sleepTime < SLEEP_OFF_TIME;
  const validateWorkload = stage => assertBenchmarkWorkload({
    scene, totalBodies: bodyCount, iterations: solver.iterations, dt, counters: last, stage, allowSleep: sleepOn,
  });
  validateWorkload('after lead-in');
  timingSamples = await measurePhysicsBatches({ step: stepOne, drain: drainAll });
  Object.assign(timingSamples, {
    measuredAt: new Date().toISOString(),
    leadSteps: lead,
    totalBodies: bodyCount,
    dynamicBodies: bodyCount - 1,
    iterations: solver.iterations,
    sleep: sleepOn,
    host: 'World (engine-world-wasm)',
    ...Q.modes,
    dt,
    adapter: { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description },
    userAgent: navigator.userAgent,
  });
  await drainAll();
  validateWorkload('after timed window');
  timingSamples.workload = { start: workloadStart, end: { ...last, colorBuckets: await readColorBuckets() } };
  return timingSamples.wallMs;
}

let phaseSamples;
// GPU split of the step: World times each phase of its plan in its own pass
// (gpuTiming: phases) for 10 steps, each waited for. Per step, a phase that
// repeats (each iteration's primal and dual) is summed.
function summarizePhases(samples) {
  const median = values => values.slice().sort((a, b) => a - b)[values.length >> 1];
  const names = [...new Set(samples.flatMap((s) => Object.keys(s.phasesMs)))];
  const phasesMs = Object.fromEntries(names.map((name) => [name, median(samples.map((s) => s.phasesMs[name] ?? 0))]));
  const totals = Object.fromEntries(['gpuPhasesMs', 'gpuSpanMs', 'completionMs'].map((k) => [k, median(samples.map((s) => s[k]))]));
  return { phasesMs, /** @type {number} */ gpuPhasesMs: totals.gpuPhasesMs, gpuSpanMs: totals.gpuSpanMs, completionMs: totals.completionMs };
}
function phaseSample(t, completionMs) {
  const phasesMs = {};
  for (const [name, ms] of t.segments) phasesMs[name] = (phasesMs[name] ?? 0) + ms;
  return { step: t.step, phasesMs, gpuPhasesMs: t.totalMs, gpuSpanMs: t.spanMs, completionMs };
}
async function profilePhases() {
  phaseSamples = undefined;
  if (!wantTimestamps) return '';
  world.setGpuTiming('phases');
  const samples = [];
  try {
    for (let i = 0; i < 10; i++) {
      await drainAll();
      frameTimes = [];
      const t0 = performance.now();
      await stepOne();
      await drainAll();
      const t = frameTimes.find((x) => x.segments.length > 1);
      // A step that dispatched nothing (World skips the GPU step once nothing is awake
      // or written) has no phases: every phase reads zero.
      if (!t) samples.push({ step: null, phasesMs: {}, gpuPhasesMs: 0, gpuSpanMs: 0, completionMs: performance.now() - t0, skipped: true });
      else samples.push(phaseSample(t, performance.now() - t0));
    }
  } finally {
    world.setGpuTiming(liveTiming);
  }
  const summary = summarizePhases(samples);
  phaseSamples = {
    protocol: 'world-phase-timestamps-v1',
    detail: 'plan phases',
    caveat: 'One pass per plan phase and a wait per step perturb execution. These are not the batched throughput window. Phase medians need not sum to the median total.',
    measuredAt: new Date().toISOString(), ...summary, samples,
  };
  return Object.entries(summary.phasesMs).map(([name, value]) => `${name} ${value.toFixed(2)}`).join(' · ')
    + ` · profiled GPU span ${summary.gpuSpanMs.toFixed(2)} / completion ${summary.completionMs.toFixed(2)} ms`;
}

// Live HUD step cost. Playback steps once per rAF, so completion-to-completion
// intervals are pinned to the display refresh, not the engine. With
// 'timestamp-query' World times each live step's pass (GPU time, render
// excluded). Otherwise (Safari/iOS) busy time stands in: frame arrival
// minus the later of submit and the previous arrival. Arrivals are seen at
// polls (once per frame), so the estimate reads high and is labelled as one.
function liveStepSample({ gpuMs, submittedAt, completedAt, previousCompletedAt }) {
  if (gpuMs > 0) return { ms: gpuMs, source: 'gpu' };
  return { ms: completedAt - Math.max(submittedAt ?? completedAt, previousCompletedAt ?? 0), source: 'estimate' };
}
// Median over a rate window; GPU samples win, so an occasional untimed step
// cannot mix estimate latency into a GPU-timed readout.
function summarizeStepCost(samples) {
  const gpu = samples.filter(sample => sample.source === 'gpu');
  const used = (gpu.length ? gpu : samples).map(sample => sample.ms).filter(ms => ms > 0).sort((a, b) => a - b);
  if (!used.length) return { stepMs: 0, maxTps: 0, source: 'none' };
  const stepMs = used[used.length >> 1];
  return { stepMs, maxTps: 1000 / stepMs, source: gpu.length ? 'gpu' : 'estimate' };
}
function stepCostLabels({ stepMs, maxTps, source }) {
  if (source === 'gpu') return { step: `${stepMs.toFixed(1)} ms/step GPU`, maxTps: maxTps.toFixed(0), maxTpsSub: 'GPU-timed' };
  if (source === 'estimate') return { step: `≈${stepMs.toFixed(1)} ms/step est.`, maxTps: `≈${maxTps.toFixed(0)}`, maxTpsSub: 'estimate' };
  return { step: '', maxTps: '—', maxTpsSub: '' };
}
// End of the step-cost helpers (tests/demo_profiling.test.mjs slices to here).

let settle = { ke: 0, maxV: 0, maxY: 0, minY: 0, sleeping: 0, sampleStep: 0 };
async function sampleSettle() {
  const dv = new DataView(await readSceneBodies());
  let ke = 0, maxV = 0, maxY = -Infinity, minY = Infinity, sleeping = 0;
  for (let i = 1; i < bodyCount; i++) {
    const o = i * 112;
    const invM = dv.getFloat32(o + 12, true);
    if (!(invM > 0)) continue;
    const y = dv.getFloat32(o + 4, true);
    const flags = dv.getUint32(o + 44, true);
    const vx = dv.getFloat32(o + 48, true), vy = dv.getFloat32(o + 52, true), vz = dv.getFloat32(o + 56, true);
    const wx = dv.getFloat32(o + 64, true), wy = dv.getFloat32(o + 68, true), wz = dv.getFloat32(o + 72, true);
    const speed = Math.hypot(vx, vy, vz);
    const mass = 1 / invM;
    ke += 0.5 * mass * (vx * vx + vy * vy + vz * vz + wx * wx + wy * wy + wz * wz);
    maxV = Math.max(maxV, speed);
    maxY = Math.max(maxY, y);
    minY = Math.min(minY, y);
    if (flags & 4) sleeping++;
  }
  settle = { ke, maxV, maxY, minY, sleeping, sampleStep: simStep() };
  return settle;
}

let colorMode = 1;
// The view the rigid layer draws (rubble's slang/render/rigid_bodies.slang).
function cameraView(aspect) {
  const cam = cameraEye();
  return {
    viewProj: mul(perspective(Math.PI / 5, aspect, 0.2, cfg.far), lookAt(cam, target, [0, 1, 0])),
    eye: cam, look: { colors: colorMode }, projectile: projectileSlot,
    ground: { half: cfg.ground, y: cfg.groundY ?? 0.5 }, count: drawCount,
  };
}
const colorNames = ['position tint (red −X/down, yellow +X/up)', 'awake amber, sleeping blue', 'speed: blue still, red above 3 m/s'];
function showLegend() {
  document.getElementById('legend').textContent = `Color: ${colorNames[colorMode]}. Keys 1 position, 2 awake/sleep, 3 speed, R reset. Friction μ ${cfg.frictionLabel ?? cfg.friction}. Drag to orbit, scroll to zoom, right-drag to pan.` + (jointControls ? ` ${jointControls.legend}.` : '');
}
showLegend();
// Reset: restart the scene from its first step without reloading the page.
const resetBtn = /** @type {HTMLButtonElement} */ (document.getElementById('resetBtn'));
let resetting = false;
let measuring = false;
let manual = false;
async function resetScene() {
  if (resetting || measuring) return;
  resetting = true;
  resetBtn.disabled = true;
  try {
    await drainAll();
    restoreScene();
    lastCompletion = 0;
    resetRates();
  } catch (e) { fail(e); } finally {
    resetting = false;
    resetBtn.disabled = false;
  }
}
window.__resetScene = resetScene;
resetBtn.addEventListener('click', () => { resetScene(); resetBtn.blur(); });
addEventListener('keydown', (e) => {
  if ((e.key === 'r' || e.key === 'R') && !e.metaKey && !e.ctrlKey) { resetScene(); return; }
  if (e.key === '1') colorMode = 0;
  else if (e.key === '2') colorMode = 1;
  else if (e.key === '3') colorMode = 2;
  else return;
  showLegend();
});
statusEl.textContent = 'render shader…';
const rigid = await createRigidLayer(device, format, { status: (m) => { statusEl.textContent = m; } });
let depth = device.createTexture({ size: [canvas.width, canvas.height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });

function drawWorld() {
  if (depth.width !== canvas.width || depth.height !== canvas.height) {
    depth.destroy();
    depth = device.createTexture({ size: [canvas.width, canvas.height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  }
  const aspect = canvas.width / Math.max(1, canvas.height);
  const enc = device.createCommandEncoder();
  const rp = enc.beginRenderPass({
    colorAttachments: [{ view: context.getCurrentTexture().createView(), clearValue: [0.12, 0.16, 0.22, 1], loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  rigid.draw(rp, world, cameraView(aspect));
  rp.end();
  device.queue.submit([enc.finish()]);
}
drawWorld();
// Render cost alone (renderer comparisons, three.html): `n` draws of the current
// state, each waited for on the GPU; ms per draw.
window.__renderBench = async (n = 60) => {
  const ts = [];
  for (let i = 0; i < n; i++) {
    const t = performance.now();
    drawWorld();
    await device.queue.onSubmittedWorkDone();
    ts.push(performance.now() - t);
  }
  ts.sort((a, b) => a - b);
  return { p50: ts[n >> 1], p90: ts[Math.floor(n * 0.9)], min: ts[0] };
};

const tpsVal = document.getElementById('tpsVal');
const fpsVal = document.getElementById('fpsVal');
const maxTpsVal = document.getElementById('maxTpsVal');
const maxTpsSub = document.getElementById('maxTpsSub');
const maxFpsVal = document.getElementById('maxFpsVal');
const stepMsVal = document.getElementById('stepMsVal');
const frameMsVal = document.getElementById('frameMsVal');
let running = true;
let wallMs = 0;
let phases = '';
let benchStarted = false;
// Rolling 1 s windows: TPS = physics steps/s, FPS = rAF presents/s (observed,
// so display-bound). Max TPS = 1000 / measured physics step cost (see
// liveStepSample); Max FPS = 1000 / CPU time per rAF callback.
let rateWindowStart = performance.now();
let rateSteps = 0;
let rateFrames = 0;
let rateFrameMsSum = 0;
let rateStepCosts = [];
function resetRates() {
  rateWindowStart = performance.now();
  rateSteps = 0;
  rateFrames = 0;
  rateFrameMsSum = 0;
  rateStepCosts = [];
}
function addStepCost(sample) {
  if (!measuring) rateStepCosts.push(sample);
}
// benchWall pauses live steps and saturates the queue: no live rate means anything.
function showMeasuring() {
  for (const el of [tpsVal, maxTpsVal, fpsVal, maxFpsVal]) el.textContent = '—';
  stepMsVal.textContent = 'paused';
  maxTpsSub.textContent = 'measuring…';
  frameMsVal.textContent = '';
  window.__RATES__ = { measuring: true };
}
function bumpRates(didStep, frameMs) {
  rateFrames++;
  rateFrameMsSum += frameMs;
  if (didStep) rateSteps++;
  const elapsed = performance.now() - rateWindowStart;
  if (elapsed < 1000) return;
  const sec = elapsed / 1000;
  const tps = rateSteps / sec;
  const fps = rateFrames / sec;
  const frameMsAvg = rateFrames > 0 ? rateFrameMsSum / rateFrames : 0;
  const maxFps = frameMsAvg > 1e-6 ? 1000 / frameMsAvg : 0;
  const cost = summarizeStepCost(rateStepCosts);
  const labels = stepCostLabels(cost);
  tpsVal.textContent = tps.toFixed(0);
  fpsVal.textContent = fps.toFixed(0);
  maxTpsVal.textContent = labels.maxTps;
  maxTpsSub.textContent = labels.maxTpsSub;
  maxFpsVal.textContent = maxFps > 0 ? maxFps.toFixed(0) : '—';
  stepMsVal.textContent = labels.step;
  frameMsVal.textContent = frameMsAvg > 0 ? `${frameMsAvg.toFixed(1)} ms/frame` : '';
  window.__RATES__ = {
    tps, fps, maxTps: cost.maxTps, maxFps,
    stepMs: cost.stepMs, stepSource: cost.source, frameMs: frameMsAvg,
  };
  resetRates();
}
// End of the live rate window (tests/demo_profiling.test.mjs slices to here).
// ?stopAt=N freezes live playback at step N (still rendering) so runs can be
// compared at the same step, e.g. sleep=on vs sleep=off screenshots.
const stopAt = Q.stopAt;
// Diagnostic: current body positions (x, y, z per body, scene order), for run comparisons.
window.__bodyPositions = async () => {
  const f = new Float32Array(await readSceneBodies());
  const out = new Float32Array(bodyCount * 3);
  for (let i = 0; i < bodyCount; i++) out.set(f.subarray(i * 28, i * 28 + 3), i * 3);
  return { step: simStep(), positions: Array.from(out), initial: sceneBodies ? sceneBodies.map((b) => b.p) : null };
};
// Every body's raw record (scene order), for investigations.
window.__bodyStates = async () => ({ step: simStep(), bytes: await readSceneBodies() });
window.__last = () => ({ ...last, steps: simStep() });
// Wall ms per step over `n` steps taken as fast as readbacks allow (pipelined, as the
// live loop steps when it is not pinned to the display), with GPU timing `timing`
// ('off', or the live 'step' timestamps): the throughput the profile's GPU span is
// compared against. Pauses the live loop meanwhile.
window.__wallNow = async (n = 60, timing = 'off') => {
  measuring = true;
  try {
    world.setGpuTiming(timing);
    await drainAll();
    const s0 = simStep(), t0 = performance.now();
    // CPU time in World's step() (encode and submit) and poll() (readback), and time
    // spent waiting for a free readback slot.
    let stepCpu = 0, pollCpu = 0, slotWait = 0;
    const poll = () => { const t = performance.now(); pollFrame(world, onFrame); pollCpu += performance.now() - t; };
    for (let i = 0; i < n; i++) {
      const w0 = performance.now();
      while (!world.canStep()) { await macrotask(); poll(); }
      slotWait += performance.now() - w0;
      if (jointControls) jointControls.beforeStep(simStep() * dt);
      const t = performance.now();
      world.step();
      stepCpu += performance.now() - t;
      poll();
    }
    await drainAll();
    const steps = Math.max(1, simStep() - s0);
    const wallMs = (performance.now() - t0) / steps;
    return { wallMs, steps, awake: last.awake, stepCpuMs: stepCpu / steps, pollCpuMs: pollCpu / steps, slotWaitMs: slotWait / steps };
  } finally { world.setGpuTiming(liveTiming); measuring = false; }
};
// The per-phase GPU split of 10 steps now (pauses the live loop meanwhile).
window.__profileNow = async () => {
  measuring = true;
  try { await drainAll(); const summary = await profilePhases(); return { summary, phasesMs: phaseSamples?.phasesMs }; }
  finally { measuring = false; }
};

function statusLine(timingLabel, settleLabel = '') {
  const dyn = bodyCount - 1;
  return `${info.vendor || 'gpu'} · ${scene} · ${dyn} bodies · ${solver.iterations} iters · ${timingLabel} · step ${simStep()} · contacts ${last.contact} · awake ${last.awake}${leftWorld ? ` · ${leftWorld} left the world` : ''}${settleLabel} · ov 0x${last.overflow.toString(16)}`;
}

const pacer = new FramePacer(1 / dt, 30);
let lastFrameAt = 0;
const demoPerf = window.__rubbleDemoPerf = { frames: [], stepMs: [], drawMs: [], stepsPerFrame: [] };

async function frame(now) {
  if (!running) return;
  // Benchmark windows and automation step the world themselves.
  if (measuring || manual) { requestAnimationFrame(frame); return; }
  try {
    const frozen = stopAt > 0 && simStep() >= stopAt;
    if (frozen) {
      pollFrame(world, onFrame);
      drawWorld();
      statusEl.textContent = `${info.vendor || 'gpu'} · ${scene} · ${bodyCount - 1} bodies · stopped at step ${simStep()} (stopAt) · contacts ${last.contact} · awake ${last.awake}${leftWorld ? ` · ${leftWorld} left the world` : ''} · ov 0x${last.overflow.toString(16)}`;
      requestAnimationFrame(frame);
      return;
    }
    const t0 = performance.now();
    const wallDt = lastFrameAt ? Math.min(0.1, (now - lastFrameAt) / 1000) : dt;
    lastFrameAt = now;
    const singleStepMode = benchmarkEnabled || stopAt > 0 || Q.qs.get('pace') === 'single';
    const wantSteps = singleStepMode ? 1 : pacer.advance(wallDt, 1.0, 4);
    const tStep0 = performance.now();
    let stepped = 0;
    pollFrame(world, onFrame);
    for (let s = 0; s < wantSteps && world.canStep(); s++) {
      if (jointControls) jointControls.beforeStep(simStep() * dt);
      submitted.set(world.stepCount(), performance.now());
      world.step();
      stepped++;
      pollFrame(world, onFrame);
    }
    if (!singleStepMode && frameTimes.length) {
      const latest = frameTimes[frameTimes.length - 1];
      if (latest && latest.totalMs > 0) pacer.reportGpu(latest.totalMs, 1);
    }
    const tDraw0 = performance.now();
    // Always draw so camera interaction and display stay smooth even on backpressure.
    drawWorld();
    const tEnd = performance.now();
    if (demoPerf.frames.length < 1200) {
      demoPerf.frames.push(tEnd - t0);
      demoPerf.stepMs.push(tDraw0 - tStep0);
      demoPerf.drawMs.push(tEnd - tDraw0);
      demoPerf.stepsPerFrame.push(stepped);
    }
    bumpRates(stepped > 0, tEnd - t0);
    if (cfg.settled && stepped > 0 && (simStep() === 1 || simStep() % 30 === 0 || simStep() === lead)) await sampleSettle();
    const dyn = bodyCount - 1;
    const settleLabel = cfg.settled && settle.sampleStep
      ? ` · sleep ${settle.sleeping}/${dyn} · KE ${settle.ke.toFixed(1)} · max|v| ${settle.maxV.toFixed(3)} · h ${settle.maxY.toFixed(2)}/${initialMaxY.toFixed(2)}`
      : '';
    // Sleep on: the production configuration, not the all-awake three-avbd comparison.
    const sleepLabel = sleepTime < SLEEP_OFF_TIME ? ' (sleep on, not comparable to three-avbd)' : '';
    const timingLabel = wallMs > 0 ? `wall ${wallMs.toFixed(2)} ms${sleepLabel} ${phases}`
      : benchmarkEnabled ? (cfg.settled ? 'timing after settle…' : 'timing after impact…')
      : 'live playback';
    statusEl.textContent = statusLine(timingLabel, settleLabel);

    // Smash: watch impact first. Settled: watch lead-in settle, then fair wall timing.
    // After measuring, restore so playback continues from the start again.
    if (benchmarkEnabled && !benchStarted && simStep() >= lead) {
      benchStarted = true;
      measuring = true;
      showMeasuring();
      await drainAll();
      lastCompletion = 0;
      statusEl.textContent = cfg.settled
        ? `settled · measuring wall time (${dyn} bodies)…`
        : `impact shown · measuring wall time (${dyn} bodies)…`;
      try {
        if (cfg.settled) await sampleSettle();
        const pre = { ...settle };
        restoreScene();
        wallMs = await benchWall();
        phases = await profilePhases();
        if (cfg.settled) await sampleSettle();
        const report = {
          scene, bodies: dyn, iterations: solver.iterations, wallMs, phases, timingSamples, phaseSamples,
          host: 'World (engine-world-wasm)', ...Q.modes, colors: last.color,
          contacts: last.contact, awake: last.awake, overflow: last.overflow,
          settle: pre, initialMaxY,
        };
        window.__BENCH__ = report;
        console.log('BENCH', JSON.stringify(report));
        restoreScene();
        drawWorld();
        const ok = !cfg.settled || (pre.ke < dyn * 0.05 && pre.maxV < 0.5 && pre.maxY > initialMaxY * 0.7);
        statusEl.textContent = `wall ${wallMs.toFixed(2)} ms ${phases}${cfg.settled ? ` · settle KE ${pre.ke.toFixed(1)} sleep ${pre.sleeping}/${dyn} h ${pre.maxY.toFixed(2)}/${initialMaxY.toFixed(2)} ${ok ? 'STABLE' : 'UNSTABLE'}` : ''} · replaying…`;
      } finally {
        measuring = false;
        lastCompletion = 0;
        resetRates();
      }
    }
    requestAnimationFrame(frame);
  } catch (e) { running = false; measuring = false; fail(e); }
}

// Automation: n steps, frame-locked, then the counters (tools/page-bench.mjs).
window.__step = async (n = 1) => {
  manual = true;
  await stepFrames(world, n, onFrame, jointControls ? () => jointControls.beforeStep(simStep() * dt) : null);
  drawWorld();
  return { steps: simStep(), counters: { ...last } };
};
window.__world = world;

if (regressionEnabled) {
  const expectedScene = regressionKind === 'gables' ? 'gables506k' : 'ring110k';
  if (scene !== expectedScene) throw new Error(`${regressionKind} regression requires scene=${expectedScene}`);
  setSleepEnabled(false);
  syncSleepToggle(true); // regression oracles assume no sleeping
  const readSnapshot = async () => {
    await drainAll();
    return { bytes: await readSceneBodies(), counters: { ...last } };
  };
  const runRegression = regressionKind === 'gables' ? runGablesRegression : runRingRegression;
  const report = await runRegression({
    initial: sceneBodies, submit: stepOne, read: readSnapshot,
    batchSize: Q.batchSize,
    progress: async n => { statusEl.textContent = `checking active ${scene} · step ${n}/${regressionSteps}`; await macrotask(); },
  });
  Object.assign(report, { host: 'World (engine-world-wasm)', ...Q.modes, sleepTime });
  // Exercise reset too: stale warm-start data from the completed run must not
  // contaminate the first frame or the benchmark's lead-in.
  restoreScene();
  await stepOne();
  const reset = await readSnapshot();
  const resetContactsOk = regressionKind === 'gables' ? reset.counters.contact === 3916802 : reset.counters.contact >= 1_250_000;
  if (!resetContactsOk || reset.counters.overflow)
    throw new Error(`${regressionKind} reset lost first-frame contacts or overflowed (${reset.counters.contact} contacts)`);
  restoreScene();
  if (benchmarkEnabled) {
    report.wallMs = await benchWall();
    report.timingSamples = timingSamples;
    report.phases = await profilePhases();
    report.phaseSamples = phaseSamples;
  }
  window.__CHECK__ = report;
  console.log('REGRESSION', JSON.stringify(report));
  statusEl.textContent = `PASS · ${report.bodies} active bodies · ${report.steps} steps${benchmarkEnabled ? ` · wall ${report.wallMs.toFixed(2)} ms · ${report.phases}` : ''}`;
  drawWorld();
} else if (benchmarkOnly) {
  const wallMs = await benchWall();
  const phases = await profilePhases();
  const report = {
    scene, bodies: bodyCount - 1, iterations: solver.iterations, wallMs, phases, timingSamples, phaseSamples,
    host: 'World (engine-world-wasm)', ...Q.modes, colors: last.color,
    contacts: last.contact, awake: last.awake, overflow: last.overflow,
  };
  window.__BENCH__ = report;
  console.log('BENCH', JSON.stringify(report));
  statusEl.textContent = `Measured · ${report.bodies} active bodies · physics wall ${wallMs.toFixed(2)} ms/step · ${phases}`;
  drawWorld();
} else {
  statusEl.textContent = `playing ${bodyCount - 1} bodies from the start…`;
  resetBtn.disabled = false;
  window.__ready = true;
  requestAnimationFrame(frame);
}
