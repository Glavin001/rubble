// The web World's physics in Node on Dawn (Chrome's WebGPU implementation, the npm
// `webgpu` package): the pages without their drawing. Loads the release World wasm
// (kernels embedded), builds a page's World (the vehicle lab's mountain or derby, or the
// brick ring drive), steps it through a list of moments, and at each moment runs the
// requested same-state A/Bs (every state word compared), hashes the cars' state, and
// reports the GPU time of every step from the World's own timestamps.
//
//   BUNDLE=<dir> CAR=<Vehicle Kit midsize sedan dir> node --experimental-wasm-jspi \
//     --import ./loader.mjs world_ab.mjs [options]
//
// Scene:
//   --page lab|derby|ring   the vehicle lab (default), its demolition derby, or the brick
//                           ring drive (110,440 bricks, the page's scripted drive, ?auto=1)
//   --scene mountain|flat   the lab's scene (default mountain); --terrain NAME (ledges)
//   --cars N                lab cars, derby cars, or ring cars (1 or 2)
//   --car kit_midsize|sedan         the Vehicle Kit midsize sedan (CAR, default) or the authored sedan
//   --bit-exact 0|1         the cars' bit-exact results (default 1; the pages ship 0)
//   --gpu-timing step|phases (default step)
// Moments (World steps of 1/60 s; each moment steps on from the last):
//   --at S1,S2,...          moments (default: --until SECONDS converted at 60 Hz, 2 s)
// At each moment (each A/B: --frames N frames of --steps M substeps from the moment's state,
// the state and settings put back after):
//   --ab MASK               the perf word's mask on, then off (world.explicitAb)
//   --ab2 MASK              the second perf word's mask on, then off (world.explicitAb2)
//   --ab-sched NAME         a schedule A/B: selfsplit (self split on, then off), wide,
//                           widelist, groupsplit, widefused
//   --ab-cpl-bits MASK      the coupling header's bits clear (feature on), then set
//   --ab-sides JSON         any two sides (world.explicitAbSides)
//   --side JSON             one side's settings for the whole run (world.setExplicitSide): a
//                           timing run of a switch (compare with a run of the other side)
//   --alternate '[A, B]'    two sides' settings in turn (steps A B B A): a switch's GPU-time
//                           ratio within one run (two runs on Modal's T4s differ by up to 1.6x)
//   --hash                  the cars' state hashed per car (nodes + origin, beams): a
//                           two-build comparison at fixed steps (bit-exact on)
// Timing: every step's GPU time (the World's timestamps) is kept; the report gives median
// / p90 / p99 / max per window (first load to the first moment, then between moments),
// the worst step's phase split, plus --time-frames N more steps after the last moment.
// Guards (exit 3, the RESULT's `fail`): a device loss, an uncaptured GPU error (Tint's
// validation included), a step that does not return within --step-timeout-s (120), a
// kernel compiled after the first step (runConfig.coldPipelines > 0), explicit errors.
//   --max-compile-s S       stop (exit 4) once a kernel compiles longer than S (cold cache)
//   --wait-cap S            how long to wait for deferred kernels before the first moment
//
// BUNDLE holds the web build's files at their places under crates/engine-webgpu:
// rubble-world.mjs, world-loop.mjs, fracture/gpu-wait.mjs, generated/world-wasm/.
// Prints one `RESULT {json}` line.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { create, globals } from 'webgpu';

const argv = process.argv;
const arg = (name, def) => {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : def;
};
const page = arg('--page', 'lab');
const cars = Number(arg('--cars', page === 'ring' ? 1 : 8));
const scene = arg('--scene', 'mountain');
const carKind = arg('--car', 'kit_midsize');
const bitExact = arg('--bit-exact', '1') !== '0';
const frames = Number(arg('--frames', 20));
const steps = Number(arg('--steps', 34));
const timeFrames = Number(arg('--time-frames', 0));
const stepTimeout = Number(arg('--step-timeout-s', 120)) * 1000;
const RATE = 60;
const at = arg('--at', '') ? arg('--at').split(',').map(Number) : [Math.round(Number(arg('--until', 2)) * RATE)];
const abMask = Number(arg('--ab', 0));
const ab2Mask = Number(arg('--ab2', 0));
const SCHED = {
  selfsplit: [{ schedule: { selfSplit: true } }, { schedule: { selfSplit: false } }],
  groupsplit: [{ schedule: { groupSplit: true } }, { schedule: { groupSplit: false } }],
  wide: [{ schedule: { wide: true } }, { schedule: { wide: false } }],
  widelist: [{ schedule: { wideList: true } }, { schedule: { wideList: false } }],
  widefused: [{ schedule: { wideFused: true } }, { schedule: { wideFused: false } }],
};
const abSched = arg('--ab-sched', '');
if (abSched && !SCHED[abSched]) throw new Error(`--ab-sched: one of ${Object.keys(SCHED).join(', ')}`);
const cplBits = Number(arg('--ab-cpl-bits', 0));
const abSides = arg('--ab-sides', '') ? JSON.parse(arg('--ab-sides')) : null;
const doHash = argv.includes('--hash');
const B = process.env.BUNDLE;
const CAR = process.env.CAR;
if (!B || (!CAR && carKind === 'kit_midsize')) throw new Error('BUNDLE and CAR must be set');

// Dawn as the browser's WebGPU: wgpu's wasm backend checks for a Window (or worker) global,
// then reads navigator.gpu.
Object.assign(globalThis, globals);
globalThis.Window ??= class Window {};
// --dawn-features a,b: Dawn toggles for create() (e.g. skip_validation, to measure what
// validation costs; never for a bit-for-bit verdict's own setup).
const dawnFeatures = arg('--dawn-features', '');
const gpu = create(dawnFeatures ? [`enable-dawn-features=${dawnFeatures}`] : []);
if (globalThis.navigator) Object.defineProperty(globalThis.navigator, 'gpu', { value: gpu, configurable: true });
else globalThis.navigator = { gpu };

const out = { t: {}, args: argv.slice(2), page, cars, car: carKind, bitExact, moments: [], fail: [] };
const t0 = performance.now();
const stamp = () => `[+${((performance.now() - t0) / 1000).toFixed(1)} s]`;
const lap = (k) => { out.t[k] = Math.round(performance.now() - t0); };
const finish = (code) => {
  console.log('RESULT ' + JSON.stringify(out));
  process.exit(code);
};
// Anything thrown (a pipeline Tint rejected, a lost device, a wasm error) ends the run
// with a RESULT naming it.
const failNow = (what) => {
  console.log(stamp(), `FAIL: ${what}`);
  out.fail.push(String(what));
  finish(3);
};
process.on('unhandledRejection', (e) => failNow(`unhandled rejection: ${e?.stack ?? e}`));
process.on('uncaughtException', (e) => failNow(`uncaught exception: ${e?.stack ?? e}`));

const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
// (GPUAdapterInfo's fields are getters: copied by name, a spread gives {}.)
out.adapter = adapter
  ? Object.fromEntries(['vendor', 'architecture', 'device', 'description'].map((k) => [k, adapter.info?.[k]]))
  : null;

const W = join(B, 'generated/world-wasm');
const glue = await import(pathToFileURL(join(W, 'engine_world_wasm.js')).href);
await glue.default({ module_or_path: readFileSync(join(W, 'engine_world_wasm_bg.wasm')) });
lap('wasm');
console.log(`${stamp()} wasm loaded; adapter ${JSON.stringify(out.adapter)}`);
const rw = await import(pathToFileURL(join(B, 'rubble-world.mjs')).href);
// --in-flight N (default 4, the most): World steps kept in flight while readbacks come back.
// Pacing only, the same steps; Node plus Dawn lands a map hundreds of ms after the GPU is
// done, so more in flight is most of the wall time back.
rw.setStepsInFlight?.(Number(arg('--in-flight', 4)));

// The car as the pages load it: the Vehicle Kit midsize sedan's every .jbeam text and its .pc
// (beamng-mod.mjs loadMod), or the authored sedan's .truck (explicit regression,
// showcaseCar style sedan, low resolution, raycast wheels).
let vehicle;
if (carKind === 'kit_midsize') {
  const list = JSON.parse(readFileSync(join(CAR, 'files.json'), 'utf8'));
  const files = list.filter((f) => f.endsWith('.jbeam')).map((f) => [f, readFileSync(join(CAR, f), 'utf8')]);
  const pcName = 'kit_midsize/kit_midsize.pc';
  if (!list.includes(pcName)) throw Error('Expected a kit_midsize export in CAR');
  vehicle = { jbeam: files, pc: readFileSync(join(CAR, pcName), 'utf8') };
} else if (carKind === 'sedan') {
  vehicle = { truck: glue.showcaseCarTruck({ style: 'sedan', resolution: 'low', wheels: 'raycast' }) };
} else throw new Error(`--car kit_midsize|sedan, not ${carKind}`);

// Every progress line the World reports (each kernel's compile, as the page's loading card
// shows them), with the time since the harness began.
const pending = new Set();
out.compileMs = {};
// --max-compile-s S: a kernel still compiling after S seconds means this driver's cache
// is cold for it: stop at once, naming the driver and the kernel.
const maxCompile = Number(arg('--max-compile-s', 0)) * 1000;
const timers = new Map();
const progress = (...m) => {
  const text = m.map((x) => (typeof x === 'string' ? x : JSON.stringify(x))).join(' ');
  console.log(stamp(), 'world:', text);
  const c = /^compiling (\S+)/.exec(text);
  if (c) {
    pending.add(c[1]);
    if (maxCompile) timers.set(c[1], setTimeout(() => {
      out.coldCache = { kernel: c[1], driver: out.adapter?.description, limitS: maxCompile / 1000 };
      finish(4);
    }, maxCompile));
  }
  const d = /^compiled (\S+) (\d+)/.exec(text);
  if (d) {
    pending.delete(d[1]);
    out.compileMs[d[1]] = Number(d[2]);
    clearTimeout(timers.get(d[1]));
  }
};

const gpuTiming = arg('--gpu-timing', 'step');
let world, lab = null, layout = null;
if (page === 'ring') {
  // brick-ring-drive.html's spec (?car=…&auto=1&timing=step): run-up 100 m from rest,
  // sleep on unless --sleep 0, the bricks' moves not reported (the page draws from the GPU).
  const made = await rw.createBrickRingDrive({
    vehicles: [vehicle], count: cars, runUp: Number(arg('--run-up', 100)), speed: Number(arg('--speed', 0)),
    sleep: arg('--sleep', '1') !== '0', warmup: true, wideList: true, drag: true, bricksReportMoves: false,
    ring: {}, gpuTiming, bitExact,
  }, progress);
  ({ world, layout } = made);
} else {
  const derby = page === 'derby';
  const spec = { vehicle, scene: derby ? 'derby' : scene, cars, bitExact, gpuTiming,
    ...(scene === 'mountain' && !derby ? { mountain: { terrain: arg('--terrain', 'ledges') } } : {}),
    // vehicle-lab.html's derby defaults: obstacles, car 1 the player's (idle here), AI
    // aggression 0.6, seed 1.
    ...(derby ? { derby: { obstacles: true, player: true, aggression: 0.6, seed: 1 } } : {}) };
  ({ world, lab } = await rw.createVehicleLab(spec, progress));
}
console.log(stamp(), 'world built');
lap('built');

// Guards: a lost device or an uncaptured error (validation, out of memory) fails the run.
const device = world.device();
device.lost?.then((i) => failNow(`device lost: ${i?.reason} ${i?.message}`));
const onErr = (e) => failNow(`uncaptured GPU error: ${e?.error?.message ?? e?.error ?? e}`);
if (device.addEventListener) device.addEventListener('uncapturederror', onErr);
else device.onuncapturederror = onErr;

// --side JSON: one A/B side's settings ({ perfOn, perfOff, perf2On, perf2Off, schedule,
// couplingBits }) kept for the whole run: a timing run of that setting. With bit-exact
// results on, runs of two lossless settings are the same physics step for step, so their
// windows' GPU times compare directly.
if (arg('--side', '')) {
  out.side = JSON.parse(arg('--side'));
  world.setExplicitSide(out.side);
}
const runConfig = () => { try { return JSON.parse(world.runConfig()); } catch { return null; } };
out.runConfig = runConfig();
out.schedule = world.setExplicitSchedule({});
out.vehicles = world.explicitSpans().length / 2;

// --- the ring's scripted drive (brick-ring-drive.html autoInput): no throttle until
// 0.3 s (+0.25 s a car), full throttle at the wall, brakes once the car's centre is
// `brakeAfter` (9) m past the wall's inner face. The page reads the car's position from an
// asynchronous readback; here it is read every `DRIVE_EVERY` steps at fixed steps, so the
// inputs depend on the state alone and two builds drive alike.
const DRIVE_EVERY = 4;
const BRAKE_AFTER = Number(arg('--brake-after', 9));
const spans = world.explicitSpans();
const nodesPer = (out.runConfig?.cars ?? []).map((c) => c.nodes);
const beamsPer = (out.runConfig?.cars ?? []).map((c) => c.beams);
const readBuffer = async (src, offset, size) => {
  const buf = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, offset, buf, 0, size);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const copy = new Uint8Array(buf.getMappedRange()).slice();
  buf.unmap();
  buf.destroy();
  return copy;
};
const n = out.vehicles;
const carCentres = async () => {
  const nodeBytes = (spans[2 * (n - 1)] + nodesPer[n - 1]) * 48;
  const [nb, ob] = await Promise.all([readBuffer(world.explicitNodesBuffer(), 0, nodeBytes), readBuffer(world.explicitMiscBuffer(), 0, 16 * n)]);
  const f = new Float32Array(nb.buffer), o = new Float32Array(ob.buffer);
  return Array.from({ length: n }, (_, i) => {
    const c = [0, 0, 0];
    for (let k = 0; k < nodesPer[i]; k++) for (let j = 0; j < 3; j++) c[j] += f[(spans[2 * i] + k) * 12 + j];
    return c.map((x, j) => x / nodesPer[i] + o[4 * i + j]);
  });
};
const lastInput = [];
let impactStep = null;
const driveRing = async () => {
  const s = world.stepCount();
  const t = s / RATE;
  const centres = await carCentres();
  for (let i = 0; i < n; i++) {
    const pastWall = Math.hypot(centres[i][0], centres[i][2]) - layout.inner;
    if (impactStep === null && pastWall > -2.5) impactStep = s;
    const inp = t < 0.3 + 0.25 * i ? [0, 0, 0, 0] : pastWall > BRAKE_AFTER ? [0, 0, 1, 0] : [1, 0, 0, 0];
    const k = inp.join('|');
    if (lastInput[i] === k) continue;
    lastInput[i] = k;
    console.log(stamp(), `step ${s}: car ${i} input ${k} (${pastWall.toFixed(1)} m past the wall)`);
    world.setExplicitDriveInput(i, ...inp);
  }
};

// --- GPU time a step (the World's timestamps), kept per step.
const stepTimes = [];
const onFrame = (f) => {
  for (const t of f.gpuTimes?.() ?? []) stepTimes.push({ step: t.step, ms: t.totalMs, seg: t.segments });
};
// --alternate '[A, B]': two lossless sides (setExplicitSide JSON) taken in turn, steps in
// groups of four A B B A, in one process on one GPU. Separate runs of one setting on Modal's
// T4s differed by up to 1.6x (other hosts, clocks), so a ratio between two runs is noise;
// with bit-exact results on both sides compute the same states, and a group's B steps over
// its A steps is the switch's ratio on that host (alternating may itself add a cost on a
// switch's first step, the same for both sides).
const alternate = arg('--alternate', '') ? JSON.parse(arg('--alternate')) : null;
// --alternate-block N: each A or B is N steps (default 1): a switch whose work carries from
// step to step (kept lists, hoisted detection) is timed in runs of N steps, not single steps.
const ABBA = [0, 1, 1, 0];
const block = Number(arg('--alternate-block', 1));
let sideNow = -1;
const sideOf = new Map();
const pickSide = () => {
  if (!alternate) return;
  const s = world.stepCount();
  const k = ABBA[Math.floor(s / block) % 4];
  sideOf.set(s, k);
  if (k !== sideNow) { world.setExplicitSide(alternate[k]); sideNow = k; }
};
const before = lab ? () => { pickSide(); lab.beforeStep(world); } : pickSide;
// Steps `k` World steps (the page's lab hooks before each), bounded: a step that does not
// come back within the bound fails the run.
const bounded = async (k) => {
  let timer;
  const hang = new Promise((_, rej) => { timer = setTimeout(() => rej(new Error(`no step back within ${stepTimeout / 1000} s at step ${world.stepCount()}`)), stepTimeout * Math.max(1, k / 8)); });
  try {
    await Promise.race([rw.stepFrames(world, k, onFrame, before), hang]);
  } finally {
    clearTimeout(timer);
  }
};
const stepTo = async (target) => {
  while (world.stepCount() < target) {
    if (page === 'ring') {
      await driveRing();
      await bounded(Math.min(DRIVE_EVERY, target - world.stepCount()));
    } else {
      // (The derby's AI reads every car's pose: handed over at fixed steps, as above.)
      if (page === 'derby') {
        const p = lab.derbyPlan(world);
        if (p.length === 4) {
          const [a, b] = await Promise.all([readBuffer(world.explicitMiscBuffer(), p[0], p[1]), readBuffer(world.explicitMiscBuffer(), p[2], p[3])]);
          lab.ingestDerby(world, new Uint32Array(a.buffer), new Uint32Array(b.buffer));
        }
      }
      // (The mountain needs no reading: steps go in batches, several in flight.)
      await bounded(Math.min(page === 'derby' ? DRIVE_EVERY : 30, target - world.stepCount()));
    }
  }
};

// Per car: a hash of its nodes (position, velocity, force words) with its origin record,
// and one of its beams.
const hashCars = async () => {
  const nodeBytes = (spans[2 * (n - 1)] + nodesPer[n - 1]) * 48;
  const beamBytes = (spans[2 * (n - 1) + 1] + beamsPer[n - 1]) * 32;
  const [nb, ob, bb] = await Promise.all([readBuffer(world.explicitNodesBuffer(), 0, nodeBytes),
    readBuffer(world.explicitMiscBuffer(), 0, 16 * n), readBuffer(world.explicitBeamsBuffer(), 0, beamBytes)]);
  const h = (u8) => createHash('sha256').update(u8).digest('hex').slice(0, 16);
  return Array.from({ length: n }, (_, i) => ({
    nodes: h(Buffer.concat([nb.subarray(spans[2 * i] * 48, (spans[2 * i] + nodesPer[i]) * 48), ob.subarray(16 * i, 16 * i + 16)])),
    beams: h(bb.subarray(spans[2 * i + 1] * 32, (spans[2 * i + 1] + beamsPer[i]) * 32)),
  }));
};

const stats = (list) => {
  if (!list.length) return null;
  const ms = list.map((x) => x.ms).sort((a, b) => a - b);
  const q = (p) => ms[Math.min(ms.length - 1, Math.floor(p * ms.length))];
  const worst = list.reduce((a, b) => (b.ms > a.ms ? b : a));
  return { n: ms.length, median: +q(0.5).toFixed(3), p90: +q(0.9).toFixed(3), p99: +q(0.99).toFixed(3), max: +ms[ms.length - 1].toFixed(3),
    over8: ms.filter((x) => x > 8).length, worstStep: worst.step,
    worstSegments: [...worst.seg].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, v]) => [k, +v.toFixed(3)]),
    meanSegments: (() => {
      const m = new Map();
      for (const x of list) for (const [k, v] of x.seg) m.set(k, (m.get(k) ?? 0) + v);
      return [...m.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, v]) => [k, +(v / list.length).toFixed(3)]);
    })() };
};

// --- the deferred kernels (compiled in the background once the frames reach them): at each
// moment, before its A/Bs, wait for them without stepping, so the moments stay where they
// were asked and no A/B side runs without its modules. --wait-cap S bounds the whole run's
// waiting.
const waitCap = Number(arg('--wait-cap', 300)) * 1000;
let waited = 0;
const waitKernels = async () => {
  if (!pending.size) return;
  console.log(stamp(), `waiting for ${[...pending].join(', ')} to finish compiling`);
  const w0 = performance.now();
  while (pending.size && waited + performance.now() - w0 < waitCap) { await rw.macrotask(); rw.pollFrame(world, onFrame); }
  waited += performance.now() - w0;
  if (pending.size) console.log(stamp(), `still compiling after the wait: ${[...pending].join(', ')}`);
};

const abReport = (kind, diff, ms, extra = {}) => {
  const lines = Array.isArray(diff) ? diff : diff.differences;
  const r = { kind, frames, steps, bitForBit: lines.length === 0, differences: lines.slice(0, 8), ms, ...extra };
  if (!Array.isArray(diff)) r.sides = diff.sides;
  console.log(stamp(), `A/B ${kind}: ${r.bitForBit ? 'bit for bit' : `${lines.length} differing runs: ${lines.slice(0, 3).join('; ')}`}` +
    (r.sides ? ` (sides ran ${JSON.stringify(r.sides)})` : ''));
  return r;
};
let windowStart = 0;
for (const m of at) {
  console.log(stamp(), `stepping to step ${m}`);
  await stepTo(m);
  await rw.drain(world, onFrame);
  await waitKernels();
  const mo = { stillCompiling: [...pending], step: world.stepCount(), simTime: +(world.stepCount() / RATE).toFixed(3), ab: [] };
  if (lab) mo.labTime = lab.time();
  mo.timing = stats(stepTimes.filter((x) => x.step >= windowStart && x.step < m));
  windowStart = m;
  if (mo.timing) console.log(stamp(), `GPU ms a step up to ${m}: median ${mo.timing.median}, p90 ${mo.timing.p90}, max ${mo.timing.max} (step ${mo.timing.worstStep}: ${mo.timing.worstSegments.slice(0, 4).map(([k, v]) => `${k} ${v}`).join(', ')})`);
  if (doHash) {
    mo.hash = await hashCars();
    console.log(stamp(), `hash at step ${m}: ${mo.hash.map((h) => h.nodes).join(' ')}`);
  }
  const a0 = () => performance.now();
  if (abMask) { const s = a0(); mo.ab.push(abReport(`perf ${abMask}`, await world.explicitAb(abMask, frames, steps), Math.round(performance.now() - s))); }
  if (ab2Mask) {
    if (!world.explicitAb2) failNow('--ab2: this build has no explicitAb2 (the second perf word)');
    const s = a0(); mo.ab.push(abReport(`perf2 ${ab2Mask}`, await world.explicitAb2(ab2Mask, frames, steps), Math.round(performance.now() - s)));
  }
  const sides = [];
  if (abSched) sides.push([`schedule ${abSched}`, SCHED[abSched]]);
  if (cplBits) sides.push([`coupling bits ${cplBits} clear/set`, [{ couplingBits: 0 }, { couplingBits: cplBits }]]);
  if (abSides) sides.push(['sides', abSides]);
  for (const [kind, sd] of sides) {
    if (!world.explicitAbSides) failNow('this build has no explicitAbSides');
    const s = a0(); mo.ab.push(abReport(kind, await world.explicitAbSides(sd, frames, steps), Math.round(performance.now() - s)));
  }
  mo.errors = world.explicitErrors?.() ?? [];
  if (page === 'ring') mo.impactStep = impactStep;
  if (page === 'derby') mo.derby = lab.derby();
  out.moments.push(mo);
  lap(`step${m}`);
}
if (timeFrames) {
  console.log(stamp(), `timing ${timeFrames} more steps`);
  const f0 = performance.now();
  const from = world.stepCount();
  await stepTo(from + timeFrames);
  await rw.drain(world, onFrame);
  out.msPerFrameWall = (performance.now() - f0) / timeFrames;
  out.timed = stats(stepTimes.filter((x) => x.step >= from));
}
out.timing = stats(stepTimes.filter((x) => x.step >= Number(arg('--time-skip', 0))));
out.stepsTimed = stepTimes.length;
// Every step's GPU ms and its explicit_frame ms: two runs of lossless settings with
// bit-exact results on are the same steps, so they pair step by step (compare.py).
const frameMs = (x) => x.seg.find(([k]) => k === 'explicit_frame')?.[1] ?? 0;
out.perStep = stepTimes.map((x) => [x.step, +x.ms.toFixed(3), +frameMs(x).toFixed(3), ...(alternate ? [sideOf.get(x.step) ?? -1] : [])]);
if (alternate) {
  // Per window (first load to the first moment, then between moments, then all after
  // --time-skip): over the A B B A groups, B's sum over A's (whole step and explicit_frame),
  // the median of the groups' ratios, and each side's median / p90 / max.
  out.alternate = { sides: alternate, windows: [] };
  const byStep = new Map(stepTimes.map((x) => [x.step, x]));
  const bounds = [[0, at[0]], ...at.slice(1).map((m, i) => [at[i], m]), [Number(arg('--time-skip', 0)), 1 << 30]];
  for (const [lo, hi] of bounds) {
    const r = { from: lo, to: hi === 1 << 30 ? 'end' : hi, groups: 0 };
    const sum = { a: [0, 0], b: [0, 0] }, ratios = [[], []], side = [[], []];
    // (A group is 4 blocks of `block` steps: A B B A.)
    const G = 4 * block;
    for (let s = Math.ceil(lo / G) * G; s + G - 1 < hi; s += G) {
      const g = Array.from({ length: G }, (_, i) => byStep.get(s + i));
      if (g.some((x) => !x)) continue;
      r.groups++;
      const of = (k) => g.filter((_, i) => ABBA[Math.floor(i / block)] === k);
      for (const [j, f] of [[0, (x) => x.ms], [1, frameMs]]) {
        const a = of(0).reduce((p, x) => p + f(x), 0), b = of(1).reduce((p, x) => p + f(x), 0);
        sum.a[j] += a; sum.b[j] += b;
        if (a > 0) ratios[j].push(b / a);
      }
      side[0].push(...of(0)); side[1].push(...of(1));
    }
    const med = (xs) => { const v = [...xs].sort((p, q) => p - q); return v.length ? +v[Math.floor(v.length / 2)].toFixed(3) : null; };
    if (!r.groups) continue;
    r.step = { sumRatio: +(sum.b[0] / sum.a[0]).toFixed(3), medianRatio: med(ratios[0]) };
    r.frame = { sumRatio: sum.a[1] ? +(sum.b[1] / sum.a[1]).toFixed(3) : null, medianRatio: med(ratios[1]) };
    r.A = stats(side[0]); r.B = stats(side[1]);
    for (const k of ['A', 'B']) if (r[k]) { delete r[k].meanSegments; r[k].frameMedian = med(side[k === 'A' ? 0 : 1].map(frameMs)); }
    out.alternate.windows.push(r);
    console.log(stamp(), `alternate ${r.from}..${r.to}: B/A step sum ${r.step.sumRatio} (median ${r.step.medianRatio}), explicit_frame sum ${r.frame.sumRatio} (median ${r.frame.medianRatio}); A median ${r.A.median} max ${r.A.max}, B median ${r.B.median} max ${r.B.max}`);
  }
}
out.runConfig = runConfig();
if (out.timing) console.log(stamp(), `GPU ms a step over the run: median ${out.timing.median}, p90 ${out.timing.p90}, p99 ${out.timing.p99}, max ${out.timing.max} (step ${out.timing.worstStep})`);
// Fail loudly: kernels created after the first step (a first-load stall in a page), and
// the explicit solver's own errors.
const cold = out.runConfig?.coldPipelines;
// (A count, or the list of the kernels created cold.)
const coldN = Array.isArray(cold) ? cold.length : Number(cold ?? 0);
if (coldN > 0) out.fail.push(`coldPipelines ${JSON.stringify(cold)}: kernels created after the first step`);
const errs = out.moments.flatMap((m) => m.errors);
if (errs.length) out.fail.push(`explicit errors: ${errs.slice(0, 4).join('; ')}`);
const abFail = out.moments.flatMap((m) => m.ab).filter((a) => !a.bitForBit);
out.verdict = { bitForBit: out.moments.flatMap((m) => m.ab).length ? abFail.length === 0 : null, fail: out.fail };
lap('done');
finish(out.fail.length ? 3 : 0);
