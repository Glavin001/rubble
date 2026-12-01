// @ts-check
// vehicle-lab.html's page script, kept out of the HTML so tsc checks it against the world wasm's
// generated declarations (npm run typecheck).
// Thin page: the lab is rubble::vehicle_lab (Rust): the scene, the shots, plates,
// obstacles, mountain and crash presets, the scripts, the in-place restart and every
// number shown. This page forwards its controls as JSON, paces the steps, copies the
// car's buffers back for the lab to read, places the camera and draws (the World's
// colliders: one-world-render.mjs; the car: showcase-car-render.mjs).
//
// Every option is a control on the page, and the URL mirrors the controls (a control's
// id is its query key), so a run can be shared. A control is one of:
//   live     applied as it runs (launcher, compactor, camera, slow motion);
//   restart  restarts the test in place (Lab::restart: the car back to rest, the
//            scene laid out again; no device, pipeline or network);
//   build    rebuilds the simulation in place (the car, surface contact, a second car,
//            drag, centred damping, sleep, timing, the coupling's room: other kernels
//            or another World definition), with progress shown; parsed cars are kept.
// Only ?record=1 (the frame-locked recorder's harness, vehicle-lab-record.mjs) has no
// control: it is not an option of the lab.
import { createVehicleLab, loadWasm, showcaseCar, pollFrame, stepFrames, errorText, FramePacer, DrawPacer, setStepsInFlight } from './rubble-world.mjs';
import { createShowcaseCarRenderer } from './showcase-car-render.mjs';
import { createCrashLabRenderer } from './crash-lab-render.mjs';
import { createNodeBlend } from './node-blend.mjs';
import { loadMod, modFromFiles, modModelSizesOf, modVisual, modVisualApart, modModels, releaseModels, modTextures, modModelSizes, modFootprint, footprintCheck } from './beamng-mod.mjs';
import { createDesignPanel } from './vehicle-design-ui.mjs';
import { trackGpuAllocations, gpuErrorText, gpuPhase } from './gpu-errors.mjs';
import { createSceneRenderer } from './one-world-render.mjs';
import { createLoading } from './load-progress.mjs';
import { createStabilityStop } from './stability-stop.mjs';

const qs = new URLSearchParams(location.search);
const RECORD = qs.has('record');
const $ = (id) => document.getElementById(id);
const statusEl = $('status'), errEl = $('err'), busyEl = $('busy');
const fail = (e) => { errEl.textContent = errorText(e); window.__failed = String(e?.message ?? e); console.error(e); };
const warn = (e) => { errEl.textContent = String(e?.message ?? e); setTimeout(() => { if (!window.__failed) errEl.textContent = ''; }, 5000); };
if (!navigator.gpu) { fail('WebGPU is not available in this browser'); throw new Error('no WebGPU'); }
// Every buffer and texture's label and size, for a GPU error's words (gpu-errors.mjs).
trackGpuAllocations();
const progress = (text) => { busyEl.textContent = text; busyEl.style.display = text ? 'block' : 'none'; statusEl.textContent = text || statusEl.textContent; };

// ---------------------------------------------------------------- options: controls ↔ URL
const MODES = { shoot: 'Shoot', compactor: 'Compactor', mountain: 'Mountain', drive: 'Drive', crash: 'Crash test', derby: 'Derby' };
// The derby's camera per mode (Derby: the chase camera on the player's car).
const modeCam = (k) => (k === 'mountain' ? 'overhead' : k === 'drive' || k === 'derby' ? 'chase' : 'orbit');
const SCRIPTS = ['shoot-box', 'shoot-sphere', 'shoot-cylinder', 'compactor-top', 'compactor-sides', 'compactor-ends', 'mountain', 'drive-wall', 'drive-bricks', 'drive-ramp-bricks'];
$('script').add(new Option('none (free play)', ''));
for (const s of SCRIPTS) $('script').add(new Option(s, s));
const CAMS = { overhead: 'Overhead chase', orbit: 'Orbit (drag)', chase: 'Chase', tumble: 'Tumble', side: 'Side', top: 'Top' };
for (const [k, v] of Object.entries(CAMS)) $('cam').add(new Option(v, k));
// The cars: the generated sedan (__mods/sedan_new, which build-web.sh makes by running
// the generator: missing only where the page is served without that build), the
// BeamNG community ETK (a community mod, never shipped: local only), the repo's
// authored sedan always.
const MODS = {
  gen: { base: './__mods/sedan_new', pc: 'sedan/sedan.pc', design: 'sedan', name: 'Generated sedan', missing: 'not generated: run engine/scripts/build-web.sh' },
  etk: { base: './__mods/etkk_tex', pc: 'etkk/kc6.pc', name: 'ETK K-series', missing: 'community mod: local only' },
};
// Every generated design this build made (__mods/designs.json, from the registry:
// build-web.sh); the generated sedan is `gen` above, the others each a car of their own.
const GENERATED = ['gen'];
try {
  const list = await (await fetch('./__mods/designs.json')).json();
  for (const d of list) {
    const base = `./__mods/${d.folder}`;
    if (base === MODS.gen.base) continue;
    const key = d.name in MODS || d.name === 'sedan' ? `design-${d.name}` : d.name;
    MODS[key] = { base, pc: d.pc, design: d.name, name: d.title, missing: 'not generated: run engine/scripts/build-web.sh' };
    GENERATED.push(key);
  }
} catch { /* an older build: the generated sedan only */ }
// This server's converted local vehicles (__mods/index.json, the crash lab's list:
// community_cache's BeamNG cars, engine/tools/fe-import/web_view.sh's cars converted
// from a finite-element model; local only, never shipped): each configuration a car
// named `local:<folder>/<pc>`, the crash lab's and crash_ref's name for it.
try {
  const r = await fetch('./__mods/index.json');
  if (r.ok) for (const c of await r.json()) for (const g of c.configs ?? []) {
    MODS[`local:${c.folder}/${g.pc}`] = { base: `./__mods/${c.folder}`, pc: g.pc, name: `${c.label} · ${g.pc.split('/').pop().replace(/\.pc$/, '')} (local)`, missing: 'local only' };
  }
} catch { /* no local vehicles on this server */ }
const have = {};
await Promise.all(Object.entries(MODS).map(async ([k, m]) => { try { have[k] = (await fetch(`${m.base}/files.json`, { method: 'HEAD' })).ok; } catch { have[k] = false; } }));
$('car').add(new Option('Soft-body sedan (authored)', 'sedan'));
for (const [k, m] of Object.entries(MODS)) { const o = new Option(have[k] ? m.name : `${m.name} (${m.missing})`, k); o.disabled = !have[k]; $('car').add(o); }
const controls = [.../** @type {NodeListOf<HTMLInputElement>} */ (document.querySelectorAll('[data-opt]'))];
const get = (id) => { const c = $(id); return c.type === 'checkbox' ? c.checked : c.type === 'number' || c.type === 'range' ? (c.value === '' ? null : Number(c.value)) : c.value; };
const put = (id, v) => { const c = $(id); if (!c || v == null) return; if (c.type === 'checkbox') c.checked = v === true || v === '1' || v === 'true'; else c.value = v; };
const defaults = Object.fromEntries(controls.map((c) => [c.id, get(c.id)]));
let mode = 'shoot';
// The run's vehicle types. Mixed (the derby and the mountain, when more than one
// generated design is built): every generated design that is there, the cars taking
// turns through them (car i is of type i % n); otherwise the one under Car.
const available = () => GENERATED.filter((k) => have[k]);
const mixedOn = () => get('vehicles') === 'mixed' && (mode === 'derby' || mode === 'mountain') && available().length > 1;
const kindsOf = () => (mixedOn() ? available() : [get('car')]);
// The followed car from the URL, kept until the build lists the cars.
let followWant = qs.get('follow');
// The URL first; then what the URL leaves open: the car (the generated sedan when it
// is there) and surface contact (on for generated cars).
for (const c of controls) if (qs.has(c.id)) put(c.id, qs.get(c.id));
if (MODES[qs.get('mode')]) mode = qs.get('mode');
if (!qs.has('car') || $('car').selectedOptions[0]?.disabled) put('car', have.gen ? 'gen' : 'sedan');
let surfaceChosen = qs.has('surface');
// Surface contact (the skin's triangles against rigid shapes) by default for the
// generated car, except on the mountain: there node contact keeps the steps in real
// time (with it on the mountain ran at half real time, measured 2026-11-15), and the
// self-collision passes across the GPU run only on frames without it. A control.
// The kernels' lossless schedule switches (explicit_plan::PERF_*).
const perfFlags = () => (get('hitCache') ? 1 : 0) | (get('driveAhead') ? 2 : 0) | (get('vvStream') ? 64 : 0) | (get('vvBigGrid') ? 128 : 0) | (get('memberList') ? 256 : 0) | (get('vvBeamSum') ? 512 : 0) | (get('hitRoles') ? 1024 : 0) | (get('wideGeo') ? 2048 : 0) | (get('fleetState') ? 4096 : 0) | (get('fleetFront') ? 8192 : 0) | (get('fleetAny') ? 16384 : 0) | (get('fleetPost') ? 65536 : 0) | (get('fleetLevels') ? 524288 : 0) | (get('fleetHitLat') ? 8388608 : 0) | (get('levelsOnce') ? 4 : 0) | (get('fleetFuse') ? 16777216 : 0) | (get('fleetKeep') ? 32768 : 0) | (get('aheadApart') ? 131072 : 0) | (get('tyreAhead') ? 262144 : 0) | (get('hitsLocal') ? 1048576 : 0) | (get('tyreEarly') ? 2097152 : 0) | (get('wheelsApart') ? 4194304 : 0) | (get('selfHitsLocal') ? 33554432 : 0) | (get('splitWheelsAhead') ? 67108864 : 0) | (get('hitSlotMap') ? 134217728 : 0) | (get('fleetWalkBox') ? 536870912 : 0);
// (The derby too: its walls and ramps are the cars' own static shapes, and the
// fleet-wide passes keep many cars in real time without it.)
const surfaceDefault = () => GENERATED.includes(get('car')) && mode !== 'mountain' && mode !== 'derby';
if (!surfaceChosen) put('surface', surfaceDefault());
// Edge contact between cars by default for up to three generated cars on the flat arena:
// it costs two cars 1 to 3 ms a frame and an 8-car pile three times its frame (CUDA T4,
// docs/contact-design.md). A control, kept as chosen once it is.
let edgeChosen = qs.has('edge');
const edgeDefault = () => GENERATED.includes(get('car')) && mode !== 'mountain' && mode !== 'derby' && get('cars') + (get('parked') ? 1 : 0) <= 3;
const edgeFollow = () => { const on = edgeDefault(); if (edgeChosen || get('edge') === on) return false; put('edge', on); return true; };
edgeFollow();
function syncUrl() {
  const q = new URLSearchParams();
  q.set('mode', mode);
  for (const c of controls) { const v = get(c.id); if (c.id === 'car' && v === 'custom') continue; // (a design made on this page: not a link)
  if (c.id === 'edge' ? edgeChosen : v !== defaults[c.id] || c.id === 'car' || c.id === 'surface') q.set(c.id, typeof v === 'boolean' ? (v ? '1' : '0') : v ?? ''); }
  if (RECORD) q.set('record', '1');
  history.replaceState(null, '', `${location.pathname}?${q}`);
}
const outs = { speed: (v) => `${v} m/s`, pspeed: (v) => `${v.toFixed(2)} m/s`, steepness: (v) => `${v}°`, roughness: (v) => v.toFixed(2), launch: (v) => `${(3.6 * v).toFixed(0)} km/h`,
  aggression: (v) => `${(100 * v).toFixed(0)} %`,
  startKmh: (v) => `${v} km/h`, kmh: (v) => `${v} km/h`, overlap: (v) => `${(100 * v).toFixed(0)} %`, offset: (v) => `${v.toFixed(2)} m`, angle: (v) => `${v}°` };
const showOuts = () => { for (const [k, f] of Object.entries(outs)) $(`${k}Out`).textContent = f(get(k)); };
const shapeUi = () => {
  // The model detail is the authored sedan's; the generated sedan and the mods have one version.
  $('res').disabled = get('car') !== 'sedan';
  $('visual').disabled = get('car') === 'sedan' && !mixedOn();
  $('vehiclesRow').style.display = (mode === 'derby' || mode === 'mountain') && GENERATED.filter((k) => have[k]).length > 1 ? '' : 'none';
  const s = get('shape'); $('dimBox').style.display = s === 'box' ? '' : 'none'; $('dimR').style.display = s === 'box' ? 'none' : ''; $('dimL').style.display = $('cylAxis').style.display = s === 'cylinder' ? '' : 'none';
  const k = get('crashKind'); $('rowOverlap').style.display = k === 'offset' ? '' : 'none'; $('rowOffset').style.display = k === 'pole' || k === 'sidepole' ? '' : 'none'; $('rowAngle').style.display = k === 'wall' || k === 'offset' ? '' : 'none';
  document.body.classList.toggle('clean', get('clean') || RECORD);
};
// The scene the simulation was last built for (null: none yet).
let builtScene = null, builtMixed = null;
function setMode(m) {
  for (const k of Object.keys(MODES)) document.body.classList.toggle(k, k === m);
  mode = m;
  for (const b of $('modes').children) b.classList.toggle('on', b.dataset.mode === m);
  // Returns whether the simulation must be rebuilt (surface contact is a build option,
  // and the derby's arena is a build of its own).
  let rebuild = builtScene !== null && (m === 'derby') !== (builtScene === 'derby');
  // (The cars' types are a build's: Mixed applies in the derby and on the mountain only.)
  if (builtMixed !== null && mixedOn() !== builtMixed) rebuild = true;
  if (!surfaceChosen && $('surface').checked !== surfaceDefault()) { put('surface', surfaceDefault()); rebuild = true; }
  if (edgeFollow()) rebuild = true;
  return rebuild;
}
for (const [k, v] of Object.entries(MODES)) {
  const b = document.createElement('button'); b.textContent = v; b.dataset.mode = k;
  b.onclick = () => { put('script', ''); script = null; const rebuild = setMode(k); put('cam', modeCam(k)); if (k === 'derby') put('follow', '0'); syncUrl(); if (rebuild && W) build(); else restart(); };
  $('modes').append(b);
}
// (?cars=N with the derby: its cars control, so `vehicle-lab.html?mode=derby&cars=8` links.)
if (qs.get('mode') === 'derby' && qs.has('cars') && !qs.has('derbyCars')) put('derbyCars', qs.get('cars'));
if (!qs.has('cam')) put('cam', modeCam(mode));
setMode(mode); showOuts(); shapeUi();
let restartTimer = null;
for (const c of controls) {
  const on = async () => {
    showOuts(); shapeUi(); syncUrl();
    if (c.id === 'surface') surfaceChosen = true;
    if (c.id === 'edge') { edgeChosen = true; syncUrl(); }
    if (['car', 'cars', 'parked'].includes(c.id)) edgeFollow();
    if (c.id === 'car' && !surfaceChosen) { put('surface', surfaceDefault()); syncUrl(); }
    if (c.id === 'car' && MODS[get('car')]?.design && MODS[get('car')].design !== 'custom') designPanel?.setDesign(MODS[get('car')].design);
    if (c.id === 'script') { await loadScript(); restart(); return; }
    if (c.dataset.opt === 'build') { if (c.type === 'number') { clearTimeout(restartTimer); restartTimer = setTimeout(build, 400); } else build(); }
    else if (c.dataset.opt === 'restart') { clearTimeout(restartTimer); restartTimer = setTimeout(restart, c.type === 'range' || c.type === 'number' ? 120 : 0); }
    else if (c.id === 'cam' || c.id === 'follow') cam.init = false;
    else if (c.id === 'derbyPlayer' || c.id === 'aggression') { cmd({ derby: derbySpec() }); if (c.id === 'derbyPlayer') { lastDrive = ''; canvas.focus(); } }
    else if (c.id === 'ownTravel') cmd({ ownTravel: get('ownTravel') });
    else if (c.id === 'bitExact') cmd({ bitExact: get('bitExact') });
    else if (c.id === 'wheelsHitBodies') cmd({ wheelsHitBodies: get('wheelsHitBodies') });
    else if (c.id === 'pieceLabels') cmd({ pieceLabels: get('pieceLabels') });
    else if (c.id === 'pieceWindows') cmd({ pieceWindows: get('pieceWindows') });
    else if (c.id === 'selfSplit') cmd({ selfSplit: get('selfSplit') });
    else if (c.id === 'groupSplit') cmd({ groupSplit: get('groupSplit') });
    else if (c.id === 'hitCache' || c.id === 'driveAhead' || c.id === 'vvStream' || c.id === 'vvBigGrid' || c.id === 'memberList' || c.id === 'vvBeamSum' || c.id === 'hitRoles' || c.id === 'wideGeo' || c.id === 'fleetState' || c.id === 'fleetFront' || c.id === 'fleetAny' || c.id === 'fleetPost' || c.id === 'fleetLevels' || c.id === 'fleetHitLat' || c.id === 'levelsOnce' || c.id === 'fleetFuse' || c.id === 'fleetKeep' || c.id === 'aheadApart' || c.id === 'tyreAhead' || c.id === 'hitsLocal' || c.id === 'tyreEarly' || c.id === 'wheelsApart' || c.id === 'selfHitsLocal' || c.id === 'splitWheelsAhead' || c.id === 'hitSlotMap' || c.id === 'fleetWalkBox') cmd({ perfFlags: perfFlags() });
    else if (c.id === 'surfaceFast' || c.id === 'vvWide') { const r = cmd({ surfaceFast: get('surfaceFast'), vvWide: get('vvWide') }); if (r?.rebuild) build(); }
    else if (c.id === 'wide' || c.id === 'wideList' || c.id === 'wideFused') cmd({ wide: get('wide'), wideList: get('wideList'), wideFused: get('wideFused') });
    else if (c.id === 'renderScale' || c.id === 'drawYield' || c.id === 'drawFloor') { drawPacerSync(); configure(); }
    else if (c.id === 'inFlight') setStepsInFlight(Number(get('inFlight')) || 3);
    else if (c.id === 'skinBatch') { if (W) { W.cars.setSkinBatch(get('skinBatch')); W.skinGen++; } }
    else if (c.id.startsWith('debris')) cmd({ debris: debrisSpec() });
    else if (['vehicleSleep', 'sleepSpeed', 'sleepReach', 'sleepDwell'].includes(c.id)) cmd({ vehicleSleep: sleepSpec() });
    else if (['beams', 'nodes', 'beamColor'].includes(c.id)) structureOpts();
  };
  c.addEventListener(c.type === 'range' ? 'input' : 'change', on);
}

// ---------------------------------------------------------------- the script
let script = null;
async function loadScript() {
  const name = get('script');
  script = null;
  if (!name) return;
  try {
    const r = await fetch(`./vehicle-lab-scripts/${name}.json`, { cache: 'no-store' });
    if (!r.ok) throw new Error(`scenario ${name}: HTTP ${r.status}`);
    script = await r.json();
    // The scenario's own settings become the controls' (and so the URL's).
    if (MODES[script.mode]) setMode(script.mode);
    for (const [k, v] of Object.entries(script.mountain || {})) put(k, v);
    if ('surface' in script && !surfaceChosen) put('surface', script.surface);
    showOuts(); syncUrl();
  } catch (e) { warn(e); put('script', ''); }
}
await loadScript();

// ---------------------------------------------------------------- the cars (parsed once, kept)
statusEl.textContent = 'loading…';
const tLoad = performance.now();
await loadWasm();
const PAINTS = [[0.6, 0.04, 0.03], [0.02, 0.12, 0.42], [0.7, 0.45, 0.02], [0.03, 0.3, 0.1], [0.55, 0.55, 0.57], [0.25, 0.03, 0.35], [0.02, 0.35, 0.4], [0.05, 0.05, 0.06]];
const carCache = new Map();
const waived = new Set();
// The drawn mesh of a generated car (the "Car detail" control): 'full' or 'lite'
// (beamng-mod.mjs modModelNames: the same design meshed coarser, bound to the same
// nodes; the physics files are the same). Auto picks full unless this device cannot
// hold it: its footprint (modFootprint) over the memory the browser reports or the
// GPU's buffer limits; or a phone or tablet's WebKit (iOS: every browser there),
// which reports no memory and closes a tab, or refuses its GPU buffers
// (GPUOutOfMemoryError), well before the full car's ~1.5 GB with its GPU memory
// (engine/docs/measurements/lab-load-memory.md); or the full car's build ran out
// of GPU memory here before (`outOfMemory`). `{ detail, why }`.
const outOfMemory = new Set();
const appleMobile = () => /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
// Cars on a device the auto detail found short of memory (the status line says so).
const SMALL_DEVICE_CARS = 1;
let smallDevice = '';
async function detailOf(kind) {
  const m = MODS[kind], want = get('visual');
  // A design rigged in this page has the lighter render only (the full art's 140 MB are not built in a browser).
  if (m.memory) return { detail: 'lite', why: '' };
  const full = await modModelSizes(m.base, 'full');
  if (!full.hasLite) return { detail: 'full', why: '' };
  if (want === 'full' || want === 'lite') return { detail: want, why: '' };
  if (outOfMemory.has(kind)) return { detail: 'lite', why: `the full ${m.name} ran out of GPU memory on this device` };
  const adapter = await navigator.gpu.requestAdapter().catch(() => null);
  const check = footprintCheck(modFootprint(full), { deviceMemory: navigator.deviceMemory, limits: adapter?.limits ?? null, name: m.name });
  if (!check.fits) return { detail: 'lite', why: check.message };
  if (!navigator.deviceMemory && appleMobile()) return { detail: 'lite', why: 'this phone or tablet does not say how much memory a tab may use, and iOS closes the tab or refuses its GPU memory before the full car fits' };
  return { detail: 'full', why: '' };
}
async function carOf(kind, paint = 0) {
  // The authored sedan has three model details (its node and beam counts): each is its own car.
  // A generated car's two drawn meshes are two entries (the physics files are the same).
  const chosen = kind === 'sedan' ? null : await detailOf(kind);
  if (chosen?.why) smallDevice = chosen.why;
  const key = kind === 'sedan' ? `sedan:${get('res')}` : `${kind}:${chosen.detail}`;
  if (carCache.has(key)) return carCache.get(key);
  // The other drawn mesh of this car, if it was loaded, is dropped (a phone cannot keep both).
  for (const k of [...carCache.keys()]) if (k.startsWith(`${kind}:`)) carCache.delete(k);
  const t = performance.now();
  /** @type {any} */ let entry;
  if (kind === 'sedan') {
    progress('building the sedan\'s body…'); await new Promise((r) => setTimeout(r));
    const make = (paint) => { const c = showcaseCar({ style: 'sedan', resolution: get('res'), paint, wheels: 'raycast' }); c.visual.lod = [c.visualLod, c.visualFar]; return c; };
    const first = make(PAINTS[0]);
    entry = { kind, name: `soft-body sedan (${get('res')} detail)`, visuals: [first], paints: [0], make, vehicle: { truck: first.truck }, mod: null };
  } else {
    const m = MODS[kind];
    // Before downloading it: whether it fits this device (its estimated footprint
    // against navigator.deviceMemory, where given, and the GPU's limits). A car
    // that does not is refused with the numbers (fail(), the banner) and a button
    // to load it anyway. (Its drawn mesh is the one detailOf chose: auto picks the
    // lighter one only where the full one does not fit; the physics is the same.)
    if (!waived.has(kind)) {
      progress(`checking that the ${m.name} fits this device…`);
      const adapter = await navigator.gpu.requestAdapter().catch(() => null);
      const check = footprintCheck(modFootprint(m.memory ? modModelSizesOf(m.memory) : await modModelSizes(m.base, chosen.detail)), { deviceMemory: navigator.deviceMemory, limits: adapter?.limits ?? null, name: m.name });
      if (!check.fits) throw Object.assign(new Error(check.message), { footprint: kind });
    }
    progress(m.memory ? `loading the ${m.name}…` : `downloading the ${m.name}…`);
    const mod = m.memory ?? await loadMod(m.base, { pc: m.pc, detail: chosen.detail });
    progress(`binding the ${m.name}'s body to its nodes…`); await new Promise((r) => setTimeout(r));
    // The model files (a generated car's glb and rskin, ~140 MB) are dropped once a
    // visual is built and fetched again (the HTTP cache) for another paint.
    // Each visual is built in a worker of its own (modVisualApart): the wasm heap
    // the build grows (~530 MB for the generated sedan) goes with the worker.
    // (A design of the Design panel is painted its own colour, the first paint.)
    const make = async (paint) => {
      if (m.paint && paint === PAINTS[0]) paint = m.paint;
      await modModels(mod);
      try { return await modVisualApart(mod, { native: true, raycast: true, paint }); }
      catch (e) { console.warn('the visual\'s worker failed; building it on the page', e); await modModels(mod); return modVisual(mod, { native: true, raycast: true, paint }); }
      finally { releaseModels(mod); }
    };
    entry = { kind, name: m.name, visuals: [await make(PAINTS[paint])], paints: [paint], make, vehicle: { jbeam: mod.files, pc: mod.pc }, mod, textures: null, bytes: mod.modelBytes, detail: mod.detail };
  }
  entry.loadMs = performance.now() - t;
  carCache.set(key, entry);
  return entry;
}

// ---------------------------------------------------------------- build (in place)
const canvas = $('c');
const context = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
const DEPTH = 'depth32float', SAMPLES = 4;
// Physics first (rubble::DrawPacer, draw_pacer.rs: the policy is Rust's): which
// display frames are drawn while the World steps, and the automatic render scale.
// The page tells it each frame's steps taken and refused and whether the last
// picture is still on the GPU; the controls "drawing gives way to physics", its
// floor and the render scale set it, as it runs. Made with the first build (wasm).
let drawPacer = null, drawBusy = false, drawScale = 1;
const drawPacerSync = () => {
  if (!drawPacer) return;
  drawPacer.setGivesWay(get('drawYield'));
  drawPacer.setFloorFps(Number(get('drawFloor')) || 30);
  drawPacer.setAutoScale((get('renderScale') ?? 'auto') === 'auto');
};
const renderScale = () => { const v = $('renderScale')?.value ?? 'auto'; return v === 'auto' ? (drawPacer ? drawPacer.scale() : 1) : Number(v); };
let W = null, building = false, buildAgain = false, firstLoadMs = null, lastBuildMs = 0, buildGen = 0;
const scene = () => (mode === 'mountain' ? 'mountain' : mode === 'derby' ? 'derby' : 'flat');
// The derby's settings (rubble::vehicle_lab::derby::DerbySpec).
const derbySpec = () => ({ obstacles: get('derbyObstacles'), player: get('derbyPlayer'), aggression: get('aggression'), seed: get('derbySeed') ?? 1 });
const mountainSpec = () => ({ terrain: get('terrain'), seed: get('seed'), steepness: get('steepness'), roughness: get('roughness'), launch: get('launch'), loose: get('loose'), rockslide: get('rockslide'), start: get('start') });
const configure = () => {
  // The drawing's resolution: the display's pixels times the render scale (the
  // renderScale control; "auto": the draw pacer's scale, lowered only while the
  // drawing gives way to physics at its floor, raised again when steps are no longer
  // refused).
  drawScale = renderScale();
  const dpr = Math.min(devicePixelRatio || 1, 2) * drawScale;
  canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
  canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
  if (W) context.configure({ device: W.device, format, alphaMode: 'opaque' });
};
addEventListener('resize', configure);
async function build() {
  if (building) { buildAgain = true; return; }
  building = true;
  const t0 = performance.now();
  // The loading card: each kernel's compile as Rust reports it (load-progress.mjs).
  const loading = createLoading({ title: 'Loading the vehicle lab' });
  loading.stage('Building the car');
  let buildingCar = null;
  try {
    // The run's vehicle types (one, or every generated design): the first loads first,
    // since its device check sets how many cars fit.
    const kinds = kindsOf();
    smallDevice = '';
    const first = buildingCar = await carOf(kinds[0], 0);
    // A device the auto detail found short of memory runs SMALL_DEVICE_CARS (the status says so).
    // (The derby: its own cars control, up to 32 cars; no parked car.)
    const derby = mode === 'derby';
    const asked = derby ? Math.min(32, Math.max(2, Number(get('derbyCars')) || 4)) : Math.min(32, Math.max(1, Math.round(get('cars') || 1)));
    const nCars = smallDevice ? Math.min(derby ? 2 : SMALL_DEVICE_CARS, asked) : asked, n = nCars + (get('parked') && !derby ? 1 : 0);
    // Car i is of type i % used (the parked car, the first type); with fewer cars than
    // designs only the first `nCars` types are in the run. Its paint is PAINTS[i % 8].
    const used = Math.min(kinds.length, nCars), typeOf = (i) => (i < nCars ? i % used : 0);
    const entries = [first];
    for (let t = 1; t < used; t++) entries.push(buildingCar = await carOf(kinds[t], t % PAINTS.length));
    const car = entries[0];
    const w_paints = (i) => i % PAINTS.length;
    // Each paint a car asks for: built when first asked for (kept, like the first).
    for (let i = 0; i < n; i++) {
      const e = entries[typeOf(i)], p = w_paints(i);
      if (e.paints.includes(p)) continue;
      progress(`building another ${e.name}'s body…`); await new Promise((r) => setTimeout(r));
      e.visuals.push(await e.make(PAINTS[p])); e.paints.push(p);
    }
    const vis0 = car.visuals[0].visual;
    const timing = get('timing');
    // (Continuous contact: edge contact and touching cars across the GPU on, self-collision
    // across the GPU and the wide passes off; the World applies the same.)
    if (get('continuous')) {
      for (const [id, on] of /** @type {[string, boolean][]} */ ([['edge', true], ['groupSplit', true], ['selfSplit', false], ['wide', false]])) {
        const el = document.getElementById(id);
        if (el) el.checked = on;
      }
    }
    const spec = {
      ...(used > 1 ? { vehicles: entries.slice(0, used).map((e) => e.vehicle) } : { vehicle: car.vehicle }), drag: get('drag'), centredDamping: get('centred'), sleep: get('sleep'), scene: scene(), surface: get('surface'), edge: get('edge'), vvBandMm: get('vvBandMm') === 25 ? 0 : get('vvBandMm'), ownTravel: get('ownTravel'), wheelsHitBodies: get('wheelsHitBodies'), pieceLabels: get('pieceLabels'), pieceWindows: get('pieceWindows'), selfSplit: get('selfSplit'), groupSplit: get('groupSplit'), surfaceFast: get('surfaceFast'), vvWide: get('vvWide'), continuous: get('continuous'), wide: get('wide'), wideList: get('wideList'), wideFused: get('wideFused'), debris: debrisSpec(), vehicleSleep: sleepSpec(), bitExact: get('bitExact'), parked: get('parked') && !derby, cars: nCars, mountain: mountainSpec(), shapes: get('shapes'), derby: derbySpec(),
      // The car's named parts: the renderer's damage units (beam lists), when it has them.
      ...(vis0.unitNames?.length ? { parts: { names: [...vis0.unitNames], start: [...vis0.unitStart], beams: [...vis0.unitBeams] } } : {}),
      ...(timing !== 'off' ? { gpuTiming: timing } : {}),
    };
    progress(`compiling the ${car.name}'s kernels and building the lab…`);
    const old = W; W = null;
    // The previous World and renderers go first: a phone cannot hold two.
    try { old?.cars.destroy(); old?.blend?.destroy(); old?.lab.free(); old?.world.free(); } catch (e) { console.warn(e); }
    const { world, lab, materials } = await createVehicleLab(spec, loading.progress);
    loading.stage('Building the renderers');
    const device = world.device();
    device.lost.then((i) => { if (W?.device === device) lost(i.message); });
    // An error after the build: its kind, the browser's text (WebKit's out-of-memory
    // error can have none), what was created last, the device's buffer limits.
    // (Errors of a device a later build replaced are not this one's.)
    const gen = ++buildGen;
    device.addEventListener('uncapturederror', (e) => { if (gen !== buildGen) return; fail(gpuErrorText(e.error, device)); if (e.error?.constructor?.name === 'GPUOutOfMemoryError') outOfMemoryRetry(car); });
    // The ground slab (the World's first collider) is left to the renderer's ground.
    // The nodes as drawn between World steps: interpolated between the last two
    // stepped states (node-blend.mjs: carried forward by their velocities, a crash's
    // ringing metal was drawn up to 25 cm from where it was, into the wall).
    const labRec = world.explicitLabRecords();
    const blend = labRec ? createNodeBlend(device, { nodes: world.explicitNodesBuffer(), misc: world.explicitMiscBuffer(), nodeVehicles: labRec.nodeVehicles }) : null;
    const { env, cars, texBase, dataBase } = await gpuPhase(device, `building the ${car.name}'s renderers`, async () => {
      const env = createSceneRenderer(device, { format, depthFormat: DEPTH, sampleCount: SAMPLES, firstCollider: 1, sphereCols: 2048 });
      const cars = createShowcaseCarRenderer(device, { format, depthFormat: DEPTH, sampleCount: SAMPLES, perfSkip: ['reflect'], skinBatch: get('skinBatch') });
      cars.setSolver(blend?.out ?? world.explicitNodesBuffer(), world.explicitMiscBuffer(), world.explicitBeamsBuffer());
      // The types' texture layers, one array each for the colour and the data maps (a
      // type's car draws from its own layers: addCar's texBase and dataBase).
      const colour = [], data = [], texBase = [], dataBase = [];
      for (const e of entries) {
        texBase.push(colour.length); dataBase.push(data.length);
        if (!e.mod) continue;
        progress('decoding the textures…');
        const v = e.visuals[0].visual;
        e.textures ??= await Promise.all([modTextures(e.mod, v.textures), modTextures(e.mod, v.dataTextures)]);
        colour.push(...e.textures[0]); data.push(...e.textures[1]);
      }
      if (colour.length) cars.setTextures(colour, 1024);
      if (data.length) cars.setDataTextures(data, 1024);
      return { env, cars, texBase, dataBase };
    }).catch((e) => { try { world.free(); lab.free(); } catch {} throw e; });
    const spans = world.explicitSpans();
    const [nOff, nSize, oOff, oSize, cOff, cSize, bOff, bSize, fOff, fSize] = lab.readPlan();
    const w = { world, lab, device, env, cars, blend, car, entries, typeOf, texBase, dataBase, paintOf: w_paints, n, spans, hidden: new Set(), carIds: [], timing, RATE: 1 / world.solver().dt, pacer: null,
      plan: { nOff, nSize, oOff, oSize, cOff, cSize, bOff, bSize, fOff, fSize }, depthTex: null, msaaTex: null,
      pool: Array.from({ length: 3 }, () => ({ buf: device.createBuffer({ size: nSize + oSize + cSize + bSize + fSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false })),
      // The camera's own readback of the car it follows, every drawn frame (its nodes
      // and origin record: tens of kB), apart from the measurements, which are taken
      // less often and skipped while the GPU is busy (a camera on them stopped, then
      // jumped to catch up).
      camPool: Array.from({ length: 3 }, () => ({ buf: device.createBuffer({ size: nSize + 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false })) };
    // The cars the camera can follow.
    const nv = lab.vehicleCount(), was = followWant ?? get('follow');
    followWant = null;
    $('follow').textContent = '';
    for (let k = 0; k < nv; k++) $('follow').add(new Option(k === 0 ? (derby ? 'car 1 (yours; readouts)' : 'car 1 (readouts)') : get('parked') && !derby && k === nv - 1 ? `car ${k + 1} (parked)` : `car ${k + 1}`, String(k)));
    put('follow', Number(was) >= 0 && Number(was) < nv ? String(Number(was)) : '0');
    $('followRow').style.display = nv > 1 ? '' : 'none';
    w.pacer = new FramePacer(w.RATE, 0);
    // The derby's readback every drawn frame: every car's origin and wheel records
    // (a few kB), for the AI and the round (Rust).
    const dp = lab.derbyPlan(world);
    w.derbyPlan = dp.length === 4 ? dp : null;
    w.derbyPool = w.derbyPlan ? Array.from({ length: 3 }, () => ({ buf: device.createBuffer({ size: dp[1] + dp[3], usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false })) : [];
    w.wire = structureView(device, world, blend);
    await gpuPhase(device, `uploading ${n === 1 ? 'the car' : `${n} cars`} to the GPU (${car.detail === 'lite' ? 'the lighter' : 'the full'} mesh)`, () => { for (let i = 0; i < n; i++) w.carIds.push(addCar(w, i)); })
      .catch((e) => { try { w.cars.destroy(); w.env?.destroy?.(); world.free(); lab.free(); } catch {} throw e; });
    // (Cars with one level of detail each: their skin does not follow the eye.)
    w.singleLevel = cars.stats().every((c) => c.levels.length === 1);
    // Cutaway (drawing only): material groups left out of the car's triangles.
    $('cutaway').textContent = '';
    for (const [id, name] of (vis0.materials || []).entries()) {
      const l = document.createElement('label'); const c = document.createElement('input'); c.type = 'checkbox'; c.checked = true;
      c.onchange = () => { if (c.checked) w.hidden.delete(id); else w.hidden.add(id); w.cars.removeCar(w.carIds[0]); w.carIds[0] = addCar(w, 0); };
      l.append(c, ` ${name}`); $('cutaway').append(l);
    }
    if (!vis0.materials?.length) $('cutaway').textContent = 'this car has no material groups';
    if (!$('material').options.length) for (const [name, density] of materials) $('material').add(new Option(`${name} (${density} kg/m³)`, name));
    if (qs.has('material')) put('material', qs.get('material'));
    W = w;
    drawPacer ??= new DrawPacer();
    drawPacer.reset(); drawBusy = false; drawPacerSync();
    setStepsInFlight(Number(get('inFlight')) || 3);
    cmd({ perfFlags: perfFlags() });
    cmd({ wide: get('wide'), wideList: get('wideList'), wideFused: get('wideFused') });
    W.spec = spec;
    builtScene = spec.scene; builtMixed = mixedOn();
    configure();
    structureOpts();
    gpuSeg.clear(); gpuTotal = []; gpuRun = [];
    window.__world = world; window.__lab = lab;
    await restart(true);
    lastBuildMs = performance.now() - t0;
    firstLoadMs ??= performance.now() - tLoad;
    statusEl.textContent = `built in ${(lastBuildMs / 1000).toFixed(1)} s (first load ${(firstLoadMs / 1000).toFixed(1)} s${car.bytes ? `; the car's model ${(car.bytes / 1e6).toFixed(0)} MB, parsed once` : ''})`
      + (used > 1 ? `; ${used} vehicle types` : '')
      + (car.detail === 'lite' ? `; car detail: lighter${smallDevice ? ` (auto: ${smallDevice})` : ''}` : '')
      + (nCars < asked ? `; ${nCars} car${nCars > 1 ? 's' : ''} on this device (its memory), not ${asked}` : '');
    window.__carDetail = car.detail ?? null;
    progress('');
    window.__loadTimes = loading.done();
    window.__ready = true;
  } catch (e) {
    progress(''); if (loading.active()) loading.fail({ detail: e.footprint || e.name === 'GpuError' ? e.message : errorText(e) });
    // The full mesh ran out of GPU memory (auto detail): the lighter one, once.
    if ((e.outOfMemory || /out ?of ?memory/i.test(String(e?.message))) && outOfMemoryRetry(buildingCar)) return;
    if (e.footprint) {
      // Too big for this device: the reason, and the choice to load it anyway.
      errEl.textContent = `Not loaded: ${e.message} `; window.__failed = e.message;
      const b = document.createElement('button'); b.textContent = 'Load it anyway';
      b.onclick = () => { waived.add(e.footprint); errEl.textContent = ''; window.__failed = null; build(); };
      errEl.append(b);
    } else fail(e?.name === 'GpuError' ? e.message : e);
  } finally { building = false; if (buildAgain) { buildAgain = false; build(); } }
}
// The full drawn mesh ran out of GPU memory and the detail is auto: rebuild with the
// lighter one (once per car), saying why. Whether it did.
function outOfMemoryRetry(car) {
  if (!car?.kind || car.kind === 'sedan' || car.detail !== 'full' || get('visual') !== 'auto' || outOfMemory.has(car.kind)) return false;
  outOfMemory.add(car.kind);
  carCache.delete(`${car.kind}:full`);
  buildGen++;
  setTimeout(() => { window.__failed = null; warn(`The full ${MODS[car.kind]?.name ?? 'car'} ran out of GPU memory here: rebuilding with the lighter car detail.`); build(); });
  return true;
}
// The GPU device was lost (a driver reset, the GPU process restarted, memory): the
// simulation is gone with it. Say so, and offer the rebuild (the parsed car is kept).
function lost(message) {
  W = null; window.__lost = message;
  errEl.textContent = `The GPU device was lost (${message || 'no reason given'}). `;
  const b = document.createElement('button'); b.textContent = 'Rebuild'; b.onclick = () => { errEl.textContent = ''; window.__failed = null; build(); };
  errEl.append(b);
  console.warn('device lost: ' + message);
}
// The beams and nodes views: the crash lab's renderer (crash-lab-render.mjs) on the
// World's explicit buffers and the wasm's render records (explicitLabRecords).
function structureView(device, world, blend) {
  const rec = world.explicitLabRecords();
  if (!rec) return null;
  const up = (words) => {
    const b = device.createBuffer({ size: Math.max(16, words.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (words.byteLength) device.queue.writeBuffer(b, 0, words);
    return b;
  };
  const frameBuf = device.createBuffer({ size: 240, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // The studio backdrop's shadow map is not drawn here: a stand-in to bind.
  const shadowTex = device.createTexture({ size: [1, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const r = createCrashLabRenderer({ device, format, sampleCount: SAMPLES, frameBuf, shadowView: shadowTex.createView(), shadowSampler: device.createSampler({ compare: 'less' }), depthFormat: DEPTH });
  const bufs = { recs: up(rec.recs), labBeams: up(rec.labBeams), tris: up(rec.tris) };
  r.setSim({
    labNodeVehicles: () => rec.nodeVehicles, beamRecordsBuffer: () => bufs.recs, labBeamsBuffer: () => bufs.labBeams, trisBuffer: () => bufs.tris,
    nodesBuffer: () => blend?.out ?? world.explicitNodesBuffer(), miscBuffer: () => world.explicitMiscBuffer(), beamsBuffer: () => world.explicitBeamsBuffer(),
  }, { nodes: rec.nodes, beams: rec.beams, triangles: rec.triangles });
  return { r, frameBuf };
}
function structureOpts() {
  W?.wire?.r.set({ skeleton: get('beams'), nodes: get('nodes'), colorMode: get('beamColor'), skin: 'off', stubs: false, tyres: true, studio: false });
}
const without = (w, v) => {
  if (!w.hidden.size || !v?.material) return v;
  const idx = v.indices, keep = [];
  for (let k = 0; k < idx.length; k += 3) if (!w.hidden.has(v.material[idx[k]])) keep.push(idx[k], idx[k + 1], idx[k + 2]);
  return { ...v, indices: new Uint32Array(keep) };
};
function addCar(w, i) {
  const t = w.typeOf(i), e = w.entries[t], cut = i === 0 && w.hidden.size > 0;
  const v = e.visuals[e.paints.indexOf(w.paintOf(i))].visual;
  // A generated car's paints are one model: the cars of a type share the skin's bind
  // buffer (showcase-car-render.mjs bindsLike; the same bytes, one copy on the GPU).
  // Not a cutaway's car (another mesh); never another type's (another model).
  const like = e.mod && !cut ? w.carIds.find((id, k) => id != null && k !== i && w.typeOf(k) === t && !(k === 0 && w.hidden.size > 0)) : undefined;
  w.skinGen = (w.skinGen ?? 0) + 1;
  return w.cars.addCar(cut ? without(w, v) : v, { nodeOffset: w.spans[2 * i], beamOffset: w.spans[2 * i + 1], vehicle: i, lod: cut ? null : v.lod, texBase: w.texBase[t], dataBase: w.dataBase[t], wheelRecords: w.world.explicitWheelRecords(i), retireAt: w.world.explicitRetireRecord(), labelAt: w.world.explicitPieceLabelRecord(), bindsLike: like ?? null });
}

// ---------------------------------------------------------------- restart (in place)
let restartMs = 0, againMs = 0, restartAt = null, restarts = 0;
// The stop on an unstable simulation (stability-stop.mjs; Rust judges, read-only):
// a new one per restart, since a restart moves the car. Modes where rigid bodies
// put energy into the car that the check does not read (shots, the compactor's
// plates, a crash sled, the mountain's shots and rockslide boulders) keep only its
// non-finite check.
function watch() {
  document.getElementById('stopped')?.remove();
  W.stop = createStabilityStop(W.world.explicitHealth() ?? null, { params: { mode, script: script?.name ?? null, spec: { ...W.spec, vehicle: undefined, vehicles: undefined, parts: undefined } } });
  W.stop.unbounded(mode === 'shoot' || mode === 'compactor' || mode === 'crash' || mode === 'mountain' || mode === 'derby');
}
async function restart(first = false) {
  if (!W) return;
  const t0 = performance.now();
  const k = get('crashKind');
  const spec = { scene: scene(), mountain: mountainSpec(),
    crash: mode === 'crash' ? { kind: k, kmh: get('kmh'), overlap: get('overlap'), offset: get('offset'), angle: get('angle') } : null,
    start: mode === 'drive' && get('startKmh') > 0 && !script ? { kmh: get('startKmh') } : null,
    ...(mode === 'derby' ? { derby: derbySpec() } : {}) };
  try {
    W.lab.restart(W.world, spec);
    W.blend?.invalidate();
    if (script) W.lab.setScript(script);
  } catch (e) { warn(errorText(e)); return; }
  watch();
  W.skinGen = (W.skinGen ?? 0) + 1;
  simSteps = 0; pageAt = 0; lastDrive = ''; paused = false; $('pause').classList.remove('on'); cam.init = false; window.__done = false;
  pose = { c: scene() === 'mountain' ? [0, 1, 3] : [0, 0.6, 0], v: [0, 0, 0], h: [0, 0, 1], speed: 0 };
  if (RECORD) orbit.auto = 0.35;
  $('ppause').textContent = 'Pause';
  for (const p of W.pool) p.stale = p.busy;
  for (const p of W.camPool) p.stale = p.busy;
  for (const p of W.derbyPool) p.stale = p.busy;
  derbyShown = null; $('derbyFeed').textContent = '';
  restartMs = performance.now() - t0; restartAt = t0; if (!first) restarts++;
  const name = W.entries.length > 1 ? `${W.entries.length} vehicle types (${W.entries.map((e) => e.name).join(', ')})` : W.car.name;
  $('subtitle').textContent = `${name}${get('surface') ? ', surface contact on' : ''} · ${scene() === 'derby' ? `demolition derby, ${W.lab.vehicleCount()} cars${get('derbyObstacles') ? ', obstacles' : ''}` : scene() === 'mountain' ? `${get('terrain') === 'ledges' ? 'ledged ' : ''}mountain seed ${get('seed')}, ${get('steepness')}°, roughness ${get('roughness')}` : 'flat arena'}`;
  $('capTitle').textContent = script?.title || `Vehicle Lab · ${MODES[mode]}${mode === 'crash' ? `: ${$('crashKind').selectedOptions[0].text}, ${get('kmh')} km/h` : ''}`;
  $('capSub').textContent = `${name}, 2 kHz node–beam, in one GPU World${get('surface') ? ' · surface contact on' : ''}`;
  // The first reading, before any step: the aim, the plates and the camera need the car.
  await draw(0, 0, 0, true);
}
$('restart').onclick = () => restart();

// ---------------------------------------------------------------- readback
// The car's nodes, origin and coupling records every step read, its beams a few
// times a second: copied to a mappable buffer and handed to the lab (Rust) as words.
let readsTaken = 0, readsSkipped = 0, lastBeamRead = -1e9;
function readback(w, enc, wantBeams) {
  const slot = w.pool.find((p) => !p.busy);
  if (!slot) { readsSkipped++; return null; }
  slot.busy = true; slot.stale = false; readsTaken++;
  const { nOff, nSize, oOff, oSize, cOff, cSize, bOff, bSize, fOff, fSize } = w.plan;
  enc.copyBufferToBuffer(w.world.explicitNodesBuffer(), nOff, slot.buf, 0, nSize);
  enc.copyBufferToBuffer(w.world.explicitMiscBuffer(), oOff, slot.buf, nSize, oSize);
  enc.copyBufferToBuffer(w.world.explicitMiscBuffer(), cOff, slot.buf, nSize + oSize, cSize);
  if (wantBeams) enc.copyBufferToBuffer(w.world.explicitBeamsBuffer(), bOff, slot.buf, nSize + oSize + cSize, bSize);
  // (With the beams, the other cars' nodes: the mountain keeps ground under their parts.)
  if (wantBeams && fSize) enc.copyBufferToBuffer(w.world.explicitNodesBuffer(), fOff, slot.buf, nSize + oSize + cSize + bSize, fSize);
  // The state copied is this moment's: the reading carries its time (it arrives later).
  const taken = w.lab.time();
  return async () => {
    // (A map that fails because its world was rebuilt or its device lost is not an error.)
    try { await slot.buf.mapAsync(GPUMapMode.READ); } catch (e) { slot.busy = false; if (W === w) console.warn(e); return; }
    try {
      // (A reading taken before a restart is not the new run's.)
      if (W === w && !slot.stale) {
        const a = slot.buf.getMappedRange();
        w.lab.ingest(new Uint32Array(a, 0, nSize / 4), new Uint32Array(a, nSize, oSize / 4), new Uint32Array(a, nSize + oSize, cSize / 4),
          wantBeams ? new Uint32Array(a, nSize + oSize + cSize, bSize / 4) : undefined, taken,
          wantBeams && fSize ? new Uint32Array(a, nSize + oSize + cSize + bSize, fSize / 4) : undefined);
      }
    } catch (e) { fail(e); } finally { slot.buf.unmap(); slot.busy = false; }
  };
}

// ---------------------------------------------------------------- commands
// Vehicle sleep and its thresholds (the engine's defaults: 0.25 m/s, 0.1 mm, 1000 steps).
const sleepSpec = () => ({ on: get('vehicleSleep'), speed: get('sleepSpeed') ?? 0.25, reachMm: get('sleepReach') ?? 0.1, dwell: get('sleepDwell') ?? 1000 });
const debrisSpec = () => ({ on: get('debris'), seconds: get('debrisTtl') ?? 5, maxKg: get('debrisKg') ?? 10, maxNodes: get('debrisNodes') ?? 40 });
const cmd = (c) => { if (!W) return null; try { return W.lab.command(W.world, c); } catch (e) { warn(errorText(e)); return null; } };
const shotSpec = () => ({ shape: get('shape'), size: [get('bx'), get('by'), get('bz')], radius: get('radius'), length: get('length'), material: get('material'),
  ...(get('mass') ? { mass: get('mass') } : {}), speed: get('speed'), spinRate: get('spin'), count: Math.max(1, get('burst')), interval: 0.12, axis: get('cylAxis') });
// A shot along the view ray `d` through screen point (sx, sy): it leaves the launcher
// (below the camera, so it is seen flying) toward the ray's point at the car's distance.
function fire(d, sx, sy) {
  if (!W) return;
  // The lab (Rust) picks what the ray meets (the car's skin as last read, else the
  // ground) and launches from just ahead of the camera at the elevation that carries
  // the shot, falling under gravity, through that point.
  const r = cmd({ fire: { ...shotSpec(), pick: { origin: add3(cam.eye, mul3(d, 0.8)), dir: d } } });
  const pk = r?.pick;
  if (pk && !pk.reachable) warn(`${get('speed')} m/s does not reach that point: fired straight at it`);
  $('aimOut').textContent = pk ? `aimed at the ${pk.on === 'air' ? 'air beside the car' : pk.on}, ${Math.hypot(...sub3(pk.target, cam.eye)).toFixed(1)} m away${pk.reachable ? '' : ' (out of reach at this speed)'}` : '';
  tracer(sx, sy, !!r && (pk?.reachable ?? true));
  hud();
  canvas.focus();
}
const tracerEl = $('tracer');
function tracer(sx, sy, ok) {
  const r = canvas.getBoundingClientRect();
  tracerEl.setAttribute('viewBox', `0 0 ${r.width} ${r.height}`);
  // A ring where the shot is aimed (the predicted impact: the picked point).
  tracerEl.innerHTML = `<circle cx="${sx}" cy="${sy}" r="14" fill="none" stroke="${ok ? '#ffd166' : '#ff6b6b'}" stroke-width="2.5"/><circle cx="${sx}" cy="${sy}" r="3" fill="${ok ? '#ffd166' : '#ff6b6b'}"/>`;
  tracerEl.style.transition = 'none'; tracerEl.style.opacity = '1';
  requestAnimationFrame(() => { tracerEl.style.transition = 'opacity 1.6s'; tracerEl.style.opacity = '0'; });
}
$('fire').onclick = () => { const r = canvas.getBoundingClientRect(); fire(norm3(sub3(cam.at, cam.eye)), r.width / 2, r.height / 2); };
$('clearShots').onclick = () => cmd({ clear: 'shots' });
$('pstart').onclick = () => cmd({ plates: { axis: get('axis'), speed: get('pspeed'), gap: get('gap') } });
$('ppause').onclick = () => { const held = $('ppause').textContent === 'Resume'; cmd({ plateControl: held ? 'resume' : 'pause' }); $('ppause').textContent = held ? 'Pause' : 'Resume'; };
$('preverse').onclick = () => cmd({ plateControl: 'reverse' });
$('premove').onclick = () => cmd({ plateControl: 'remove' });
for (const b of /** @type {NodeListOf<HTMLElement>} */ (document.querySelectorAll('[data-ob]'))) b.onclick = () => { cmd({ obstacle: { kind: b.dataset.ob, ahead: get('ahead') } }); canvas.focus(); };
$('clearObs').onclick = () => cmd({ clear: 'obstacles' });

// ---------------------------------------------------------------- time
let paused = false, stepOnce = false;
const slow = () => Number(get('slow'));
const setSlow = (s) => { put('slow', s); syncUrl(); };
$('pause').onclick = () => { paused = !paused; $('pause').classList.toggle('on', paused); };
$('step').onclick = () => { paused = true; $('pause').classList.add('on'); stepOnce = true; };
// (The recorder's Chrome A/B, vehicle-lab-record.mjs --ab: the World held while it runs;
// `at`: held by the loop itself before the first step at or past World time `at`, so
// that two runs are held at the same step.)
let holdAt = null;
window.__hold = (on, at = null) => { holdAt = at; paused = on; $('pause').classList.toggle('on', on); };
window.__held = () => paused;

// ---------------------------------------------------------------- input
const keys = new Set();
addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  keys.add(e.code);
  if (e.code === 'Space' || e.code.startsWith('Arrow')) e.preventDefault();
  if (e.code === 'KeyR') restart();
  if (e.code === 'KeyH') togglePanel('hideHud');
  if (e.code === 'KeyJ') togglePanel('hideRight');
  if (e.code === 'KeyT') setSlow(slow() === 1 ? 0.25 : slow() === 0.25 ? 0.0625 : 1);
  if (e.code === 'KeyP') $('pause').click();
  if (e.code === 'Period') $('step').click();
  if (e.code === 'KeyF' && (mode === 'shoot' || mode === 'mountain')) $('fire').click();
  if (e.code === 'KeyV' && $('follow').options.length > 1) { put('follow', String((Number(get('follow')) + 1) % $('follow').options.length)); cam.init = false; syncUrl(); }
  if (e.code === 'KeyC') { const ks = Object.keys(CAMS); put('cam', ks[(ks.indexOf(get('cam')) + 1) % ks.length]); cam.init = false; syncUrl(); }
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());
const key = (...c) => c.some((k) => keys.has(k));
let lastDrive = '';
function applyDrive() {
  if (script || mode === 'mountain' || mode === 'crash') return;
  // (The derby with no player: every car is the AI's.)
  if (mode === 'derby' && !get('derbyPlayer')) return;
  const d = { forward: (key('KeyW', 'ArrowUp') ? 1 : 0) - (key('KeyS', 'ArrowDown') ? 1 : 0), steer: (key('KeyD', 'ArrowRight') ? 1 : 0) - (key('KeyA', 'ArrowLeft') ? 1 : 0), brake: 0, handbrake: key('Space') ? 1 : 0 };
  const k = JSON.stringify(d);
  if (k !== lastDrive) { lastDrive = k; cmd({ drive: d }); }
}

// ---------------------------------------------------------------- camera
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const norm3 = (a) => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); };
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const FOV = 55 * Math.PI / 180;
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
  o[14] = (a[13] * b01 - a[12] * b03 - a[14] * b00) * d; o[15] = (a[8] * b03 - a[10] * b02 + a[11] * b01) * d;
  return o;
}
// The car as the lab last read it (its centre, velocity, heading), carried forward by
// the frame's lead along its velocity.
let pose = { c: [0, 0.6, 0], v: [0, 0, 0], h: [0, 0, 1], speed: 0 };
function readPose() {
  // The followed car from the camera's own readback (Lab::follow_pose); before its
  // first reading, the first car from the measurements.
  let p = W.lab.followPose();
  if (!(p[11] > 0 && Number(p[12]) === Number(get('follow')))) p = Number(get('follow')) === 0 ? W.lab.pose() : null;
  if (p && p[11] > 0 && p.slice(0, 12).every(Number.isFinite)) pose = { c: [p[0], p[1], p[2]], v: [p[3], p[4], p[5]], h: [p[6], p[7], p[8]], speed: p[9], t: p[10] };
}
// The camera's readback of the followed car (w.camPool), encoded with a frame.
function camReadback(w, enc) {
  const k = Number(get('follow'));
  const plan = w.lab.followPlan(k);
  const slot = w.camPool.find((p) => !p.busy);
  if (!slot || plan.length < 3 || plan[1] + 16 > slot.buf.size) return null;
  slot.busy = true; slot.stale = false;
  enc.copyBufferToBuffer(w.world.explicitNodesBuffer(), plan[0], slot.buf, 0, plan[1]);
  enc.copyBufferToBuffer(w.world.explicitMiscBuffer(), plan[2], slot.buf, plan[1], 16);
  const taken = w.lab.time(), len = plan[1];
  return async () => {
    try { await slot.buf.mapAsync(GPUMapMode.READ); } catch { slot.busy = false; return; }
    try {
      if (W === w && !slot.stale && Number(get('follow')) === k) {
        const a = slot.buf.getMappedRange();
        w.lab.ingestFollow(k, new Uint32Array(a, 0, len / 4), new Uint32Array(a, len, 4), taken);
      }
    } catch (e) { console.warn(e); } finally { slot.buf.unmap(); slot.busy = false; }
  };
}
// The derby's readback (w.derbyPool): every car's origin and wheel records, handed to
// the lab (Rust) for the AI and the round.
function derbyReadback(w, enc) {
  const p = w.derbyPlan, slot = p && w.derbyPool.find((s) => !s.busy);
  if (!slot) return null;
  slot.busy = true; slot.stale = false;
  enc.copyBufferToBuffer(w.world.explicitMiscBuffer(), p[0], slot.buf, 0, p[1]);
  enc.copyBufferToBuffer(w.world.explicitMiscBuffer(), p[2], slot.buf, p[1], p[3]);
  return async () => {
    try { await slot.buf.mapAsync(GPUMapMode.READ); } catch { slot.busy = false; return; }
    try {
      if (W === w && !slot.stale) { const a = slot.buf.getMappedRange(); w.lab.ingestDerby(w.world, new Uint32Array(a, 0, p[1] / 4), new Uint32Array(a, p[1], p[3] / 4)); }
    } catch (e) { console.warn(e); } finally { slot.buf.unmap(); slot.busy = false; }
  };
}
const cam = { eye: [6, 3, -7], at: [0, 0.6, 0], init: false, target: [0, 0.6, 0] };
const orbit = { yaw: 0.9, pitch: 0.3, dist: 8.5, auto: RECORD ? 0.35 : 0 };
let chaseHead = [0, 0, 1];
let drag = null;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => { canvas.focus(); drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: 0, button: e.button }; try { canvas.setPointerCapture(e.pointerId); } catch {} });
canvas.addEventListener('pointerup', (e) => {
  // A click without a drag in Shoot or on the mountain: fire along the ray through the pixel.
  if (drag && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 8 && drag.button === 0 && (mode === 'shoot' || mode === 'mountain')) {
    const r = canvas.getBoundingClientRect();
    const nx = ((e.clientX - r.left) / r.width) * 2 - 1, ny = 1 - ((e.clientY - r.top) / r.height) * 2;
    const inv = lastInv;
    const un = (z) => { const w = inv[3] * nx + inv[7] * ny + inv[11] * z + inv[15]; return [0, 1, 2].map((k) => (inv[k] * nx + inv[4 + k] * ny + inv[8 + k] * z + inv[12 + k]) / w); };
    fire(norm3(sub3(un(0.9), un(0.1))), e.clientX - r.left, e.clientY - r.top);
  }
  drag = null;
});
canvas.addEventListener('pointermove', (e) => {
  // The reticle follows the pointer in Shoot (a click fires through it).
  $('cross').style.left = `${e.clientX}px`; $('cross').style.top = `${e.clientY}px`;
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY; drag.moved += Math.abs(dx) + Math.abs(dy);
  if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 8) return;
  if (get('cam') !== 'orbit') { const d = sub3(cam.eye, cam.at); orbit.dist = Math.hypot(...d); orbit.yaw = Math.atan2(d[0], d[2]); orbit.pitch = Math.asin(d[1] / orbit.dist); put('cam', 'orbit'); syncUrl(); }
  orbit.yaw -= dx * 0.005; orbit.pitch = Math.max(-0.2, Math.min(1.5, orbit.pitch + dy * 0.005)); orbit.auto = 0;
});
// The wheel zooms every camera: the orbit's distance, or the fixed cameras' offset
// from the car (camZoom times their own).
let camZoom = 1;
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const k = Math.exp(e.deltaY * 0.001);
  if (get('cam') === 'orbit') orbit.dist = Math.max(2.5, Math.min(120, orbit.dist * k));
  else camZoom = Math.max(0.2, Math.min(8, camZoom * k));
}, { passive: false });
let lastInv = new Float32Array(16);
// How far the eye may stand from the car (m): Bench::clear_view, eased out.
let camFree = Infinity;
// The camera's reading age (simulated s) each drawn frame: __state().camAge.
const camAges = [];
function updateCamera(lead, wallDt) {
  // The reading is of an earlier step: carried forward by its age in simulated time
  // (and the frame's lead), so the camera moves with the car drawn, not behind it.
  // (With the camera's own readback every frame the reading is a frame or two old;
  // the bound only matters if readings stop, as when the GPU is lost.)
  const rawAge = W.lab.time() - (pose.t ?? W.lab.time());
  camAges.push(rawAge); if (camAges.length > 600) camAges.shift();
  const age = Math.max(0, Math.min(0.5, rawAge)) + lead;
  const c = add3(pose.c, mul3(pose.v, age));
  // The target follows the car with no lag at any speed: it is moved by the car's own
  // movement since the last frame first, and only what is left (a new reading's
  // correction) is eased in. Easing the position itself left the camera v x 0.12 s
  // behind (5 m at 150 km/h) and swung the view whenever the speed changed.
  let moved = cam.init && cam.last ? sub3(c, cam.last) : [0, 0, 0];
  if (Math.hypot(...moved) > 8) { cam.init = false; moved = [0, 0, 0]; }
  cam.last = c;
  cam.target = cam.init ? mix3(add3(cam.target, moved), c, 1 - Math.exp(-wallDt / 0.12)) : c;
  const t = cam.target;
  let eye, at = t;
  const vh = [pose.v[0], 0, pose.v[2]];
  const want = Math.hypot(...vh) > 3 && (vh[0] * pose.h[0] + vh[2] * pose.h[2]) > 0 ? norm3(vh) : pose.h;
  chaseHead = norm3(mix3(chaseHead, want, 1 - Math.exp(-wallDt / 0.25)));
  const camMode = get('cam');
  switch (camMode) {
    case 'chase': eye = add3(t, mul3(add3(mul3(chaseHead, -7.5), [0, 2.2, 0]), camZoom)); at = add3(t, mul3(chaseHead, 4)); break;
    // Above the car, looking down at it. On the mountain the frame is the fall line's
    // (fixed: a tumbling car does not swing it): 9 m over the slope, 10 m up it,
    // looking a little down the slope; on the flat arena behind the car's travel.
    case 'overhead': {
      if (scene() === 'mountain') {
        const th = get('steepness') * Math.PI / 180;
        const n = [0, Math.cos(th), Math.sin(th)], up = [0, Math.sin(th), -Math.cos(th)];
        eye = add3(t, mul3(add3(mul3(n, 9), mul3(up, 10)), camZoom)); at = add3(t, mul3(up, -3));
      } else { eye = add3(t, mul3(add3(mul3(chaseHead, -7), [0, 9, 0]), camZoom)); at = add3(t, mul3(chaseHead, 2)); }
      break;
    }
    // Down the mountain: beside and above the car, looking down the fall line.
    case 'tumble': eye = add3(t, mul3([9, 5.5, -11], camZoom)); at = add3(t, [0, -0.5, 2]); break;
    case 'side': eye = add3(t, mul3([9, 1.6, 0], camZoom)); break;
    case 'top': eye = add3(t, mul3([0.01, 14, -0.01], camZoom)); break;
    default: {
      orbit.yaw += orbit.auto * wallDt;
      const cp = Math.cos(orbit.pitch);
      eye = add3(t, [orbit.dist * cp * Math.sin(orbit.yaw), orbit.dist * Math.sin(orbit.pitch), orbit.dist * cp * Math.cos(orbit.yaw)]);
    }
  }
  if (scene() !== 'mountain') eye[1] = Math.max(eye[1], 0.3);
  if (!cam.init) { cam.eye = eye; cam.at = at; cam.init = true; camFree = Infinity; }
  // Orbit: the eye and the point looked at are one rigid pair on the target (the
  // drag sets the angle directly), so the view's direction never changes by itself.
  // The other cameras ease their own offsets, on top of the car's movement.
  else if (camMode === 'orbit') { cam.eye = eye; cam.at = at; }
  else { cam.eye = mix3(add3(cam.eye, moved), eye, 1 - Math.exp(-wallDt / 0.35)); cam.at = mix3(add3(cam.at, moved), at, 1 - Math.exp(-wallDt / 0.1)); }
  // Nothing drawn between the camera and the car: the lab (Rust) casts the view ray
  // from the car to the eye against the mountain's rock and the arena's ground, and
  // the eye comes in in front of what it meets. It comes in at once (the car is
  // never hidden) and goes back out eased, so a rock passing by does not jerk it.
  const off = sub3(cam.eye, t), dist = Math.hypot(...off);
  const free = W.lab.clearView(t[0], t[1], t[2], cam.eye[0], cam.eye[1], cam.eye[2]);
  camFree = free < camFree ? free : camFree + (free - camFree) * (1 - Math.exp(-wallDt / 0.5));
  if (dist > 1e-6 && camFree < dist) cam.eye = add3(t, mul3(off, camFree / dist));
}

// ---------------------------------------------------------------- the script's page events
let pageAt = 0;
function runPageEvents(t) {
  const ev = script?.pageEvents ?? (script ? (script.pageEvents = (script.events || []).filter((e) => 'cam' in e || 'slow' in e).sort((a, b) => a.t - b.t)) : []);
  while (pageAt < ev.length && ev[pageAt].t <= t + 1e-9) {
    const e = ev[pageAt++];
    if ('cam' in e && CAMS[e.cam]) { put('cam', e.cam); cam.init = false; }
    if ('slow' in e) put('slow', e.slow);
  }
}

// ---------------------------------------------------------------- frame
let simSteps = 0;
function draw(lead, simDt, wallDt, read) {
  const w = W;
  if (!w) return Promise.resolve();
  const { device, env, cars, world, blend } = w;
  // What the frame shows (node-blend.mjs): `alpha` of the way from the state the last
  // World step started from to the one it left, so `shown` seconds from the last step
  // (at most one step back; paused: the last step itself). The cars' nodes are
  // interpolated; the rigid bodies, the camera and the shadow are carried by `shown`
  // along their velocities (for a body whose last step moved it by its velocity, the
  // same place). Without the blend (no explicit vehicles): carried forward by `lead`.
  const alpha = !blend || !blend.valid || paused ? 1 : Math.min(1, Math.max(0, lead * w.RATE));
  const shown = blend ? (alpha - 1) / w.RATE : lead;
  if (!w.depthTex || w.depthTex.width !== canvas.width || w.depthTex.height !== canvas.height) {
    w.depthTex?.destroy(); w.msaaTex?.destroy();
    w.depthTex = device.createTexture({ size: [canvas.width, canvas.height], format: DEPTH, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    w.msaaTex = device.createTexture({ size: [canvas.width, canvas.height], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
  }
  readPose();
  updateCamera(shown, wallDt);
  const M = scene() === 'mountain';
  const vp = viewProj(cam.eye, cam.at, canvas.width / canvas.height, 0.1, 2500);
  lastInv = invert(vp);
  // The mountain has no ground plane: the renderer's lies far below, in the haze.
  env.setCut(mode === 'compactor' && get('ghost') ? { centre: cam.target, radius: 0.01, towardEye: 0, opacity: 0.1 } : null);
  env.frame({ viewProj: vp, invViewProj: lastInv, eye: cam.eye, focus: [cam.target[0], M ? cam.target[1] - 1 : 0, cam.target[2]], ground: M ? cam.target[1] - 400 : 0, lead: shown, time: performance.now() / 1000,
    road: [0, 0, 0], fogDist: M ? 70 : 220 });
  const enc = device.createCommandEncoder();
  // The drawing's GPU time (when GPU timing is on: the device has timestamp queries):
  // an empty pass marks its start, the picture's pass its own start and end. So the
  // report has the car's skinning and the shadow map (before the picture) and the
  // picture itself, a drawn frame.
  const dq = drawTimer(device);
  const stamp = (k) => (dq ? { timestampWrites: { querySet: dq.set, beginningOfPassWriteIndex: 2 * k, endOfPassWriteIndex: 2 * k + 1 } } : {});
  // The cars' skin and the shadow map only when what they show changed: a World step
  // since the last, another lead, a restart or a car added (skinGen), or (the shadow)
  // another light focus. A level-of-detail pick follows the eye: cars with more than
  // one level are skinned every drawn frame. The same picture, without the work.
  const skinKey = `${world.stepCount()}|${shown}|${w.skinGen}`, focusKey = `${cam.target[0]}|${M ? cam.target[1] : 0}|${cam.target[2]}`;
  const skinSame = skinKey === w.skinKey && w.singleLevel && !forceSkin;
  const shadowSame = skinSame && focusKey === w.focusKey;
  w.skinKey = skinKey; w.focusKey = focusKey;
  // (The blend first: the skin and the structure view draw from its nodes; unchanged
  // with the skin.)
  if (blend && !skinSame) blend.update(enc, alpha);
  if (skinSame) { if (dq) enc.beginComputePass(stamp(0)).end(); }
  else {
    // (The debris effects' time step: the simulated time since the cars were last
    // skinned, which spans the steps of frames not drawn.)
    const at = world.stepCount(), since = simDt > 0 && w.skinAt != null && at > w.skinAt ? (at - w.skinAt) / w.RATE : simDt;
    w.skinAt = at;
    cars.update(enc, { dt: since, floorY: M ? -1e5 : 0, lead: blend ? 0 : lead, ...stamp(0) });
  }
  const wire = (get('beams') || get('nodes')) ? w.wire : null;
  if (wire) {
    const f = new Float32Array(60);
    f.set(vp, 0); f.set([...cam.eye, 1], 16); f.set([...env.sun, 0], 20); f.set(lastInv, 44);
    device.queue.writeBuffer(wire.frameBuf, 0, f);
    wire.r.gather(enc, blend ? 0 : lead);
  }
  if (shadowSame) { if (dq) enc.beginComputePass(stamp(1)).end(); }
  else env.shadowPass(enc, world, (pass, lvp) => cars.drawDepth(pass, { viewProj: lvp, format: 'depth32float' }), { ...stamp(1), perfSkip: drawSkip });
  const tex = context.getCurrentTexture().createView();
  const pass = enc.beginRenderPass({
    colorAttachments: [{ view: w.msaaTex.createView(), resolveTarget: tex, loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] }],
    depthStencilAttachment: { view: w.depthTex.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    ...stamp(2),
  });
  env.draw(pass, world, { perfSkip: drawSkip });
  if (get('body')) cars.draw(pass, { viewProj: vp, eye: cam.eye, light: env.sun, height: canvas.height });
  wire?.r.drawOpaque(pass);
  env.drawGhosts(pass, world);
  pass.end();
  const camFinish = camReadback(w, enc);
  const { finish, derbyFinish } = reads(w, enc, read, simDt);
  if (dq) { enc.resolveQuerySet(dq.set, 0, 6, dq.resolve, 0); enc.copyBufferToBuffer(dq.resolve, 0, dq.read, 0, 48); }
  device.queue.submit([enc.finish()]);
  // The picture is on the GPU until its work is done: no other is queued behind it
  // (DrawPacer's busy).
  drawBusy = true;
  device.queue.onSubmittedWorkDone().then(() => { if (W === w) drawBusy = false; }, () => { drawBusy = false; });
  if (dq) {
    dq.busy = true;
    dq.read.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(dq.read.getMappedRange().slice(0));
      dq.read.unmap(); dq.busy = false;
      const ms = [0, 1, 2].map((k) => Number(t[2 * k + 1] - t[2 * k]) / 1e6);
      if (ms.every((x) => x >= 0 && x < 1000)) { drawGpu.skin.push(ms[0]); drawGpu.shadow.push(ms[1]); drawGpu.picture.push(ms[2]); if (drawGpu.skin.length > 120) { drawGpu.skin.shift(); drawGpu.shadow.shift(); drawGpu.picture.shift(); } }
    }).catch(() => { dq.busy = false; });
  }
  // (The recorder waits for both; the live page lets the camera's land when it does.)
  const cf = camFinish ? camFinish() : null;
  const df = derbyFinish ? derbyFinish() : null;
  return Promise.all([finish ? finish() : null, RECORD ? cf : null, RECORD ? df : null]);
}
// What a frame's steps left, read back for the lab (Rust), encoded into `enc` (a drawn
// frame's or, for a frame not drawn, one of its own): the measurements (when `read`:
// a step was taken; every step or 15 a second, the Measurements control) and the
// derby's AI and round. Returns their finishers (the live page lets the derby's land
// when it does; a finisher handed back here is called by the caller).
function reads(w, enc, read, simDt) {
  let finish = null;
  const every = RECORD ? 1 : get('monitor') === 'auto' ? (w.lab.busy() ? 1 : 4) : Number(get('monitor'));
  if (read && every > 0 && (simSteps % every === 0 || simDt === 0)) {
    const now = performance.now();
    const wantBeams = RECORD ? simSteps % 6 === 0 : now - lastBeamRead > 250;
    finish = readback(w, enc, wantBeams);
    if (finish && wantBeams) lastBeamRead = now;
  }
  const derbyFinish = derbyReadback(w, enc);
  return { finish, derbyFinish };
}
// The draw timer's queries and buffers, one set a device; null without timestamp
// queries or while the last reading is still out (that frame is not timed).
const drawGpu = { skin: [], shadow: [], picture: [] };
// Profiling (window.__drawSkip): parts of the drawing left out, to measure them;
// drawHold: the frame loop stands still (window.__drawCost draws alone).
let drawSkip = null, drawHold = false, forceSkin = false;
let drawQ = null;
function drawTimer(device) {
  if (!device.features.has('timestamp-query')) return null;
  if (!drawQ || drawQ.device !== device) {
    drawQ = { device, busy: false, set: device.createQuerySet({ type: 'timestamp', count: 6 }),
      resolve: device.createBuffer({ size: 48, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
      read: device.createBuffer({ size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) };
    drawGpu.skin.length = 0; drawGpu.shadow.length = 0; drawGpu.picture.length = 0;
  }
  return drawQ.busy ? null : drawQ;
}

// ---------------------------------------------------------------- HUD
const stepHist = [];
// Per frame, over the last 600 frames: World steps taken, and steps owed that the
// World was not ready for (its readbacks still out: the GPU is behind).
const takenHist = [], refusedHist = [];
// The perf report (the "Copy perf report" button): one row a second of the frame loop,
// for the last 180 s. Per second: display frames, steps taken and refused, frames
// drawn and not drawn, frames with nothing owed, the frame interval, and the page's
// CPU time in the step calls, the readback poll and the draw call (ms, mean a frame
// and worst), the GPU time a step when GPU timing is on, the readback slots.
const perfLog = []; let perfSec = null;
const perfNew = (now) => ({ at: now, frames: 0, taken: 0, refused: 0, drawn: 0, undrawn: 0, idle: 0, dtMax: 0, dts: [], stepMs: 0, stepMax: 0, pollMs: 0, pollMax: 0, drawMs: 0, drawMax: 0, hidden: 0 });
function perfTick(now, dtMs, taken, refused, owed, drew, stepMs, pollMs, drawMs) {
  if (!perfSec) perfSec = perfNew(now);
  const r = perfSec;
  r.frames++; r.taken += taken; r.refused += refused; r.idle += owed === 0 ? 1 : 0; r.drawn += drew ? 1 : 0; r.undrawn += drew ? 0 : 1;
  r.dts.push(dtMs); r.dtMax = Math.max(r.dtMax, dtMs);
  r.stepMs += stepMs; r.stepMax = Math.max(r.stepMax, stepMs); r.pollMs += pollMs; r.pollMax = Math.max(r.pollMax, pollMs); r.drawMs += drawMs; r.drawMax = Math.max(r.drawMax, drawMs);
  if (document.hidden) r.hidden++;
  if (now - r.at >= 1000) {
    const d = [...r.dts].sort((x, y) => x - y), n = r.frames, f1 = (x) => +x.toFixed(2);
    perfLog.push({ page: +(r.at / 1000).toFixed(1), sim: +(W?.lab.time() ?? 0).toFixed(2), fps: n, steps: r.taken, refused: r.refused, drawn: r.drawn, undrawn: r.undrawn, idle: r.idle,
      dt: [f1(d[n >> 1] ?? 0), f1(d[Math.floor(0.95 * (n - 1))] ?? 0), f1(r.dtMax)], cpuStep: [f1(r.stepMs / n), f1(r.stepMax)], cpuPoll: [f1(r.pollMs / n), f1(r.pollMax)], cpuDraw: [f1(r.drawMs / Math.max(1, r.drawn)), f1(r.drawMax)],
      gpu: W?.timing !== 'off' && gpuTotal.length ? f1(median(gpuTotal)) : null, gpuDraw: drawGpu.skin.length ? [f1(median(drawGpu.skin)), f1(median(drawGpu.shadow)), f1(median(drawGpu.picture))] : null, bodies: W?.world.bodyCount() ?? 0, readsSkipped, hidden: r.hidden });
    perfLog[perfLog.length - 1].scale = +drawScale.toFixed(3) + (drawPacer?.levelFps() ? '@' + drawPacer.levelFps() + '/s' : '');
    if (perfLog.length > 180) perfLog.shift();
    perfSec = perfNew(now);
  }
}
const pct = (q) => { const a = [...stepHist].sort((x, y) => x - y); return a.length ? a[Math.min(a.length - 1, Math.floor(q * a.length))] : 0; };
let fps = 0, frames = 0, fpsAt = performance.now(), simAt = performance.now(), simCount = 0, simRate = 0;
const gpuSeg = new Map(); let gpuTotal = [];
let gpuRun = [];
const median = (a) => a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : 0;
function gpuSplit() {
  let veh = 0, rigid = 0;
  for (const [n, a] of gpuSeg) { const m = a.reduce((x, y) => x + y, 0) / a.length; if (n.startsWith('cpl_') || n.startsWith('explicit')) veh += m; else rigid += m; }
  return { total: median(gpuTotal), vehicle: veh, rigid };
}
const onFrame = (f) => {
  for (const t of f.gpuTimes() || []) {
    gpuTotal.push(t.totalMs); if (gpuTotal.length > 120) gpuTotal.shift();
    W?.pacer.reportGpu(t.totalMs, 1);
    const per = new Map();
    for (const [n, ms] of t.segments) per.set(n, (per.get(n) || 0) + ms);
    for (const [n, ms] of per) { const a = gpuSeg.get(n) || []; a.push(ms); if (a.length > 120) a.shift(); gpuSeg.set(n, a); }
    // The whole run, a row a step: (lab time, the step's GPU ms, the vehicles' part).
    let veh = 0; for (const [n, ms] of per) if (n.startsWith('cpl_') || n.startsWith('explicit')) veh += ms;
    if (gpuRun.length < 60000) gpuRun.push([W?.lab.time() ?? 0, t.totalMs, veh]);
  }
};
const nf = (x, d = 0) => Number(x).toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d });
const grid = (el, rows) => { el.innerHTML = rows.map(([k, v, bad]) => `<span class="k">${k}</span><span class="v${bad ? ' bad' : ''}">${v}</span>`).join(''); };
const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const plot = $('plot'), pctx = plot.getContext('2d');
const COLORS = ['#ffb454', '#7fd1ff'];
function drawPlot(plates) {
  const PW = plot.width, PH = plot.height;
  pctx.clearRect(0, 0, PW, PH);
  const series = plates.map((_, i) => W.lab.plateSeries(i));
  let xm = 0.05, ym = 1000;
  for (const s of series) for (let k = 0; k < s.length; k += 2) { xm = Math.max(xm, s[k]); ym = Math.max(ym, s[k + 1]); }
  pctx.strokeStyle = 'rgba(255,255,255,0.15)'; pctx.lineWidth = 1; pctx.font = '20px ui-sans-serif, system-ui'; pctx.fillStyle = '#9aa5b8';
  for (let g = 0; g <= 4; g++) { const y = PH - 30 - (PH - 50) * g / 4; pctx.beginPath(); pctx.moveTo(70, y); pctx.lineTo(PW - 10, y); pctx.stroke(); pctx.fillText(`${nf(ym * g / 4 / 1000)} kN`, 2, y + 6); }
  pctx.fillText('0', 70, PH - 6); pctx.fillText(`${xm.toFixed(2)} m`, PW - 90, PH - 6);
  series.forEach((s, i) => {
    pctx.strokeStyle = COLORS[i % COLORS.length]; pctx.lineWidth = 2.5; pctx.beginPath();
    for (let k = 0; k < s.length; k += 2) { const x = 70 + (PW - 80) * s[k] / xm, y = PH - 30 - (PH - 50) * Math.max(0, s[k + 1]) / ym; if (k) pctx.lineTo(x, y); else pctx.moveTo(x, y); }
    pctx.stroke();
  });
}
// The always-visible performance bar: frame rate and frame time (the last 600
// frames: median, 95th percentile, worst), the World's step rate against real time,
// how many frames took 0, 1 or 2+ World steps (uneven counts are judder), steps the
// GPU was not ready for, and a trace of the frame times (16.7 ms and 33.3 ms marked).
// The drawing's level as the pacer has it (physics first): nothing while every frame
// is drawn at full scale.
const drawLevelText = () => {
  if (!drawPacer || !get('drawYield') || drawPacer.level() === 0) return '';
  const fps = drawPacer.levelFps(), sc = drawScale;
  return ` (giving way: ${fps ? `≤ ${fps}/s` : 'every frame'}${sc < 1 ? `, ${Math.round(100 * sc)} %` : ''})`;
};
function perfBar(rt) {
  const el = $('perf');
  if (RECORD) { el.style.display = 'none'; return; }
  const n = Math.max(1, takenHist.length), worst = stepHist.length ? Math.max(...stepHist) : 0;
  const c0 = takenHist.filter((k) => k === 0).length, c1 = takenHist.filter((k) => k === 1).length, c2 = n - c0 - c1;
  const refused = refusedHist.reduce((a, b) => a + b, 0), owedAll = takenHist.reduce((a, b) => a + b, 0) + refused;
  const g = gpuSplit();
  const cls = (bad) => bad ? ' class="bad"' : '';
  let cv = el.querySelector('canvas');
  if (!cv) { el.innerHTML = '<span id="perfText"></span><canvas width="360" height="56"></canvas>'; cv = el.querySelector('canvas'); }
  el.querySelector('#perfText').innerHTML =
    `<b${cls(fps < 50)}>${fps.toFixed(0)} FPS</b> · frame <b>${pct(0.5).toFixed(1)}</b> / <b${cls(pct(0.95) > 25)}>${pct(0.95).toFixed(1)}</b> / <b${cls(worst > 50)}>${worst.toFixed(0)}</b> ms (p50 / p95 / worst)`
    + ` · World <b${cls(!paused && rt < 0.9)}>${paused ? 'paused' : `${simRate.toFixed(0)}/s, ${Math.min(100, 100 * rt).toFixed(0)} % real time`}</b>`
    + ` · steps a frame 0: ${(100 * c0 / n).toFixed(0)} %, 1: ${(100 * c1 / n).toFixed(0)} %, 2+: ${(100 * c2 / n).toFixed(0)} %`
    + ` · <span${cls(refused > 0.02 * owedAll)}>GPU not ready ${owedAll ? (100 * refused / owedAll).toFixed(1) : '0.0'} %</span>`
    + ` · drawn ${perfLog.length ? perfLog[perfLog.length - 1].drawn : '–'}/s${drawLevelText()}`
    + (W.timing !== 'off' && gpuTotal.length ? ` · GPU ${g.total.toFixed(2)} ms/step` : '');
  const x = cv.getContext('2d'), w = cv.width, h = cv.height, top = 50;
  x.clearRect(0, 0, w, h);
  x.strokeStyle = 'rgba(255,255,255,0.25)'; x.lineWidth = 1;
  for (const ms of [16.7, 33.3]) { const y = h - h * ms / top; x.beginPath(); x.moveTo(0, y); x.lineTo(w, y); x.stroke(); }
  x.strokeStyle = '#7fd4ff'; x.beginPath();
  stepHist.forEach((ms, i) => { const px = w * i / 600, py = h - h * Math.min(top, ms) / top; if (i) x.lineTo(px, py); else x.moveTo(px, py); });
  x.stroke();
}
// The derby's round on screen (every number from the lab's DerbyGame::json): cars
// left, the player's damage, the clock, the knock-outs as they happen, the result.
let derbyShown = null;
const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
function derbyHud() {
  const g = mode === 'derby' ? W.lab.derby() : null;
  window.__derbyState = g;
  if (!g) { $('derbyOver').style.display = 'none'; return; }
  const me = g.player != null ? g.cars[g.player] : null;
  const shown = g.player != null ? me : null;
  $('derbyHud').innerHTML = `<span><span class="big">${g.left}</span> / ${g.cars.length} cars left</span>`
    + (shown ? `<span>${shown.out ? `<span class="bad">OUT: ${esc(shown.out)}</span>` : `damage <span class="bar"><i style="width:${(100 * shown.damage).toFixed(0)}%"></i></span> ${(100 * shown.damage).toFixed(0)} %`}</span><span>${nf(Math.abs(shown.kmh))} km/h</span>` : '<span class="muted">spectating</span>')
    + `<span class="big">${clock(g.t)}</span><span class="muted">of ${clock(g.limit)}</span>`;
  // New events (knock-outs, the result) for the feed, newest at the bottom.
  const feed = $('derbyFeed');
  const key = g.events.map((e) => e.t + e.text).join('|');
  if (key !== derbyShown) {
    derbyShown = key;
    feed.innerHTML = g.events.slice(0, 6).reverse().map((e) => `<div>${clock(e.t)} · ${esc(e.text)}</div>`).join('');
  }
  const over = $('derbyOver');
  over.style.display = g.over ? 'block' : 'none';
  if (g.over) {
    const w = g.winner;
    $('derbyResult').textContent = w == null ? 'No winner' : w === g.player ? 'You win!' : `Car ${w + 1} wins`;
    const place = me ? 1 + g.cars.filter((c, k) => k !== g.player && (!c.out || (me.out && c.outAt > me.outAt))).length : null;
    $('derbyResultSub').textContent = `after ${clock(g.t)}` + (me && w !== g.player ? ` · you came ${place} of ${g.cars.length}${me.out ? ` (${me.out})` : ''}` : '');
  }
}
$('derbyAgain').onclick = () => { restart(); canvas.focus(); };
$('derbyNew').onclick = () => { restart(); canvas.focus(); };
window.__derby = () => W?.lab.derby();
let lastStats = null;
function hud() {
  if (!W) return;
  derbyHud();
  const s = W.lab.stats(); lastStats = s;
  const c = s.car, p = c.penetration, g = gpuSplit(), RATE = W.RATE;
  const rt = simRate / RATE / (slow() || 1);
  grid($('stats'), [
    ['speed', `${nf(c.kmh, 1)} km/h`],
    ['kinetic energy', `${nf(c.kineticJ / 1000, 1)} kJ`],
    ['mechanical energy lost', `${nf(c.mechanicalLostJ / 1000, 1)} kJ`],
    ['acceleration · peak', `${nf(c.g, 1)} · ${nf(c.gPeak, 1)} g`],
    ['beams yielded · broken', `${nf(c.beams.yielded)} · ${nf(c.beams.broken)} of ${nf(c.beams.total)}`],
    ['deformation · peak', `${nf(100 * c.deform)} · ${nf(100 * c.deformPeak)} cm`],
    ['nodes moved > 10 cm', `${nf(c.nodesMoved10cm)} of ${nf(c.nodes)}`],
    ['mass on the main body', `${nf(100 * c.attachedMass, 1)} %`, c.attachedMass < 0.995],
    ['debris retired', s.retired.pieces ? `${nf(s.retired.pieces)} pieces · ${nf(s.retired.nodes)} nodes · ${nf(s.retired.mass, 2)} kg` : (s.debris.on ? 'none yet' : 'off')],
    ['energy ledger', 'CPU reference only'],
    ['World steps/s', RECORD ? `${Math.round(RATE)} (frame-locked)` : paused ? 'paused' : `${simRate.toFixed(0)} · ${Math.min(100, 100 * rt).toFixed(0)} % real time`, !RECORD && !paused && rt < 0.9],
    ...(RECORD ? [] : [['FPS · frame p50 / p95', `${fps.toFixed(0)} · ${pct(0.5).toFixed(1)} / ${pct(0.95).toFixed(1)} ms`]]),
    ...(W.timing !== 'off' && gpuTotal.length ? [['GPU / step', `${g.total.toFixed(2)} ms`]] : []),
    ...(W.timing === 'phases' && gpuTotal.length ? [['  rigid · vehicle', `${g.rigid.toFixed(2)} · ${g.vehicle.toFixed(2)} ms`]] : []),
    ['coupling: shapes (peak)', `${c.coupling.shapes} (${c.coupling.peak[1]}) of ${s.limits.coupling.shapes}`, c.coupling.peak[1] > 0.8 * s.limits.coupling.shapes],
    ['windows read', `${nf(100 * readsTaken / Math.max(1, readsTaken + readsSkipped), 1)} %`, readsSkipped > 0.05 * readsTaken],
    ['restart in place', restarts ? `${restartMs.toFixed(1)} ms · running again in ${againMs.toFixed(0)} ms` : 'R, or any restart control'],
    ...(c.nonFinite ? [['state', 'NON-FINITE (NaN)', true]] : []),
  ]);
  grid($('pen'), [
    ['deepest node in a rigid body', `${nf(1000 * p.nodeDepth)} mm (peak ${nf(1000 * p.nodeDepthPeak)} mm)`, p.nodeDepthPeak > 0.05],
    ['nodes inside rigid bodies', nf(p.nodesInside), p.nodesInside > 0],
    ['body points in the car\'s hull', `${nf(p.bodyPointsInside)} · ${nf(1000 * p.bodyDepth)} mm (peak ${nf(1000 * p.bodyDepthPeak)} mm)`, p.bodyDepthPeak > 0.05],
    ['shapes checked', nf(p.shapesChecked)],
  ]);
  $('shots').innerHTML = s.shots.length ? '<tr><th>shot</th><th>kg</th><th>impact m/s</th><th>p given N·s</th><th>of own</th><th>peak kN</th><th>result</th></tr>'
    + s.shots.slice(-8).reverse().map((h) => `<tr><td>${h.id} ${esc(h.what.replace(/ m$/, ''))}</td><td>${nf(h.mass, 1)}</td><td>${h.impactSpeed == null ? '–' : nf(h.impactSpeed, 1)}</td><td>${nf(h.momentum)}</td><td>${nf(100 * h.momentumAlong / Math.max(1e-6, h.momentumOwn))} %</td><td>${nf(h.peakForce / 1000, 1)}</td><td>${h.outcome}</td></tr>`).join('') : '<tr><td class="muted">none fired</td></tr>';
  $('shotsBox').style.display = mode === 'shoot' || mode === 'mountain' || s.shots.length ? '' : 'none';
  if (mode === 'compactor' || s.plates.length) {
    $('plates').innerHTML = s.plates.length ? '<tr><th>plate</th><th>travel m</th><th>force kN</th><th>peak kN</th><th>work kJ</th><th>node in plate</th></tr>'
      + s.plates.map((q, i) => `<tr><td style="color:${COLORS[i % 2]}">${q.name} (${q.state})</td><td>${nf(q.travel, 3)} / ${nf(q.stroke, 2)}</td><td>${nf(q.force / 1000, 1)}</td><td>${nf(q.forcePeak / 1000, 1)}</td><td>${nf(q.work / 1000, 2)}</td><td>${nf(1000 * q.nodeDepth)} mm</td></tr>`).join('') : '<tr><td class="muted">no plates: Start</td></tr>';
    drawPlot(s.plates);
  }
  if (s.mountain) {
    const m = s.mountain;
    grid($('mstats'), [['time', `${nf(s.t, 1)} s`], ['fallen', `${nf(m.fallen)} m (${nf(m.along)} m along the slope)`], ['speed', `${nf(c.kmh, 1)} km/h`], ['peak', `${nf(c.gPeak, 1)} g`],
      ['parts detached', nf(c.partsDetached)], ['mass on the main body', `${nf(100 * c.attachedMass, 1)} %`],
      ['debris retired', `${nf(s.retired.pieces)} pieces · ${nf(s.retired.mass, 2)} kg`], ['energy dissipated', `${nf(c.mechanicalLostJ / 1000)} kJ`],
      ['chunks live · made · dropped', `${m.chunksLive} · ${m.chunksMade} · ${m.chunksDropped}`], ['rockslides', nf(m.rockslides)]]);
  }
  grid($('cstats'), [['stated speed', s.targetKmh == null ? '–' : `${nf(s.targetKmh, 1)} km/h`], ['speed at first contact', s.arrivalKmh == null ? '–' : `${nf(s.arrivalKmh, 1)} km/h`, s.arrivalKmh != null && Math.abs(s.arrivalKmh - s.targetKmh) > 1.5],
    ['peak', `${nf(c.gPeak, 1)} g`], ['deformation', `${nf(100 * c.deform)} cm`], ['beams yielded · broken', `${nf(c.beams.yielded)} · ${nf(c.beams.broken)}`]]);
  $('parts').innerHTML = c.parts.length ? '<tr><th>part</th><th>yielded</th><th>broken</th><th>of</th><th></th></tr>' + c.parts.slice(0, 14).map((q) => `<tr><td>${esc(q.name)}</td><td>${q.yielded}</td><td>${q.broken}</td><td>${q.beams}</td><td>${q.detached ? 'detached' : ''}</td></tr>`).join('')
    : `<tr><td class="muted">${W.car.visuals[0].visual.unitNames?.length ? 'no part damaged' : 'this car names no parts'}</td></tr>`;
  $('log').innerHTML = s.events.slice(-30).reverse().map((e) => `<div>${e.t.toFixed(2)} s · ${esc(e.text)}</div>`).join('') || '<span class="muted">nothing yet</span>';
  perfBar(rt);
  $('drawLevel').textContent = drawLevelText();
  const tag = $('slowTag');
  tag.style.display = paused || slow() < 1 ? 'block' : 'none';
  tag.textContent = paused ? 'PAUSED' : `SLOW MOTION ×${slow() === 0.25 ? '¼' : '1⁄16'}`;
}
window.__stats = () => W.lab.stats();
window.__table = () => W.lab.table();
window.__cmd = (c) => W.lab.command(W.world, c);
window.__restart = () => restart();
window.__set = async (o) => { for (const [k, v] of Object.entries(o)) { if (k === 'mode') setMode(v); else put(k, v); } showOuts(); shapeUi(); syncUrl(); };
window.__build = () => build();
// What the page holds on the CPU, by owner (bytes; engine/tools/vehicle-lab/lab-memory.mjs).
window.__mem = () => {
  const bytes = (o, seen = new Set()) => {
    if (!o || typeof o !== 'object' || seen.has(o)) return typeof o === 'string' ? 2 * o.length : 0;
    seen.add(o);
    if (ArrayBuffer.isView(o)) return o.byteLength;
    if (o instanceof ArrayBuffer) return o.byteLength;
    let s = 0; for (const v of Array.isArray(o) ? o : Object.values(o)) s += bytes(v, seen); return s;
  };
  const out = {};
  for (const [kind, c] of carCache) {
    out[`${kind}: model files (glb + rskin)`] = (c.mod?.glb?.byteLength || 0) + (c.mod?.skin?.byteLength || 0);
    out[`${kind}: jbeam + pc text`] = bytes(c.vehicle);
    c.visuals.forEach((v, i) => { out[`${kind}: visual ${i} (paint ${i})`] = bytes(v); });
    out[`${kind}: textures`] = bytes(c.textures);
  }
  return out;
};
// Everything a slow run needs to be explained, as text: the device and display, the
// page's options (its URL), the run's state, and the per-second log above.
async function perfReport() {
  let adapter = null;
  try { const a = await navigator.gpu.requestAdapter(); adapter = a && { ...(a.info ? { vendor: a.info.vendor, architecture: a.info.architecture, device: a.info.device, description: a.info.description } : {}), fallback: !!a.isFallbackAdapter }; } catch {}
  const c = $('c'), hz = perfLog.length ? Math.max(...perfLog.slice(-20).map((r) => r.fps)) : null;
  const head = {
    report: 'rubble vehicle lab perf', when: new Date().toISOString(), url: location.href, userAgent: navigator.userAgent, adapter,
    display: { canvas: [c.width, c.height], css: [c.clientWidth, c.clientHeight], dpr: devicePixelRatio, screen: [screen.width, screen.height], framesASecondSeen: hz, visibility: document.visibilityState, focused: document.hasFocus() },
    cores: navigator.hardwareConcurrency, deviceMemory: navigator.deviceMemory ?? null,
    worldRate: W ? Math.round(W.RATE) : null, gpuTiming: W?.timing ?? null,
    state: window.__state?.(), gpu: W && W.timing !== 'off' ? window.__gpu() : 'GPU timing is off: set "GPU timing" to "rigid · vehicle" (rebuilds) for GPU ms a step',
    load: window.__loadTimes ?? null, failed: window.__failed ?? null,
    columns: 'page s, sim s, display frames, steps taken, steps refused (GPU not ready), frames drawn, frames not drawn, frames with nothing owed, frame interval ms [p50, p95, max], CPU ms in step calls [mean a frame, max], in readback poll [mean, max], in draw [mean a drawn frame, max], GPU ms a step (median) or null, bodies, readback windows skipped (total), frames while hidden, render scale, GPU ms a drawn frame [skinning / shadow map / the picture] (median; needs GPU timing on)',
  };
  const rows = perfLog.map((r) => [r.page, r.sim, r.fps, r.steps, r.refused, r.drawn, r.undrawn, r.idle, r.dt.join('/'), r.cpuStep.join('/'), r.cpuPoll.join('/'), r.cpuDraw.join('/'), r.gpu ?? '-', r.bodies, r.readsSkipped, r.hidden, r.scale, r.gpuDraw ? r.gpuDraw.join('/') : '-'].join('\t'));
  return JSON.stringify(head, null, 1) + '\n\nper second (last ' + rows.length + ' s):\n' + rows.join('\n') + '\n';
}
window.__perfReport = perfReport;
// The per-second rows (perfLog) as objects; window.__drawOff = true: nothing drawn
// (a measurement: the World alone, engine/tools/vehicle-lab/physics-first.js).
window.__perfLog = () => perfLog.map((r) => { const { dts, ...o } = r; return o; });
// The drawing's cost, measured (engine/tools/vehicle-lab/draw-cost.js): parts left
// out (the car renderer's setPerfSkip names; boxes, spheres: the scene's), the
// medians of the last drawn frames' GPU ms, what is drawn (a car's levels), and the
// wall time of `n` draws alone, each waited for (pause the World first).
window.__drawSkip = (names) => { if (W) W.skinGen++; drawSkip = names?.length ? new Set(names) : null; W.cars.setPerfSkip(['reflect', ...(names ?? [])]); drawGpu.skin.length = 0; drawGpu.shadow.length = 0; drawGpu.picture.length = 0; };
window.__recut = () => { W.skinGen++; W.cars.recut(); };
window.__drawGpu = () => ({ n: drawGpu.skin.length, skin: median(drawGpu.skin), shadow: median(drawGpu.shadow), picture: median(drawGpu.picture) });
window.__drawStats = () => ({ canvas: [canvas.width, canvas.height], colliders: W.world.colliderCount(), bodies: W.world.bodyCount(), cars: W.cars.stats() });
window.__drawCost = async (n = 30, batch = 1) => {
  const w = W;
  // (Every draw skinned and shadowed, as a drawn frame of a stepping World: the
  // parts' costs, not the skip of unchanged state.)
  drawHold = true; forceSkin = true;
  try {
    await w.device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    for (let i = 0; i < n; i += batch) { for (let k = 0; k < batch; k++) draw(0, 0, 0, false); await w.device.queue.onSubmittedWorkDone(); }
    return (performance.now() - t0) / (Math.ceil(n / batch) * batch);
  } finally { drawHold = false; forceSkin = false; }
};
// Checks: every car's skinned vertices (level 0) as the last draw left them, read
// back after one draw (skinned whatever changed): per car its SHA-256 and byte count.
// Pause the World first; compare across the "skin cars of one model" settings.
// Checks: the one-by-one skin from another build's kernel source (null: this one's).
window.__skinCode = (code) => { W.cars.setSkinCode(code); W.skinGen++; };
window.__skinOut = async () => {
  const w = W;
  await window.__drawCost(1, 1);
  const enc = w.device.createCommandEncoder(), reads = [];
  for (const id of w.carIds) {
    const r = w.cars.outRange(id);
    const rb = w.device.createBuffer({ size: r.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(r.buffer, r.offset, rb, 0, r.size);
    reads.push(rb);
  }
  w.device.queue.submit([enc.finish()]);
  const out = [];
  for (const rb of reads) {
    await rb.mapAsync(GPUMapMode.READ);
    const bytes = rb.getMappedRange().slice(0);
    rb.destroy();
    const h = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    out.push({ bytes: bytes.byteLength, sha: [...h].map((b) => b.toString(16).padStart(2, '0')).join('') });
  }
  return out;
};
$('perfCopy').onclick = async () => {
  const b = $('perfCopy'), text = await perfReport();
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch {}
  if (!ok) { const t = document.createElement('textarea'); t.value = text; document.body.appendChild(t); t.select(); try { ok = document.execCommand('copy'); } catch {} t.remove(); }
  b.textContent = ok ? 'Copied' : 'Copy failed: see console'; if (!ok) console.log(text);
  setTimeout(() => { b.textContent = 'Copy perf report'; }, 1500);
};
// The run's GPU time a World step since the last build or restart (GPU timing on):
// median, p95 and worst of the whole step and of the vehicles' part (needs "rigid ·
// vehicle" timing), for steps at lab time `from` (s) or later, and the steps refused.
window.__gpuRun = (from = 0) => {
  const rows = gpuRun.filter((r) => r[0] >= from);
  const stat = (k) => { const a = rows.map((r) => r[k]).sort((x, y) => x - y); if (!a.length) return null; const q = (p) => a[Math.round((a.length - 1) * p)]; const w = rows.reduce((m, r) => (r[k] > m[k] ? r : m), rows[0]); return { median: q(0.5), p95: q(0.95), p99: q(0.99), worst: w[k], worstAt: w[0] }; };
  return { steps: rows.length, total: stat(1), vehicle: stat(2), refused: perfLog.reduce((a, r) => a + r.refused, 0), taken: perfLog.reduce((a, r) => a + r.steps, 0) };
};
window.__gpu = () => ({ total: [...gpuTotal], split: gpuSplit(), segments: Object.fromEntries([...gpuSeg].map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length])) });
window.__state = () => ({ t: W?.lab.time(), simRate, fps, bodies: W?.world.bodyCount(), readsTaken, readsSkipped, camAge: camAges.length ? { p50: [...camAges].sort((a, b) => a - b)[camAges.length >> 1], max: Math.max(...camAges) } : null, mode, car: get('car'), surface: get('surface'), restartMs, againMs, restarts, firstLoadMs, lastBuildMs, frameMs: { p50: pct(0.5), p95: pct(0.95), worst: stepHist.length ? Math.max(...stepHist) : 0 }, stepsAFrame: [0, 1, 2].map((k) => takenHist.filter((t) => (k < 2 ? t === k : t >= 2)).length), refused: refusedHist.reduce((a, b) => a + b, 0), carLoadMs: W?.car.loadMs, carBytes: W?.car.bytes, gpu: W && W.timing !== 'off' ? window.__gpu() : null });

// ---------------------------------------------------------------- loops
const before = () => { runPageEvents(W.lab.time()); applyDrive(); W.lab.beforeStep(W.world); };
syncUrl();
// The Design panel: edit a registered design's parameters, preview it, rig it and drive
// it (vehicle-design-ui.mjs). Its car is the type 'custom': the Car select's "Your
// design", and one more type in Mixed. Each Apply replaces it.
let designPanel = null;
try {
  designPanel = createDesignPanel($('designRoot'), {
    async onApply({ design, title, params, files, ms, setStatus }) {
      const mod = modFromFiles(files, { detail: 'lite', label: `${design} (Design panel)` });
      MODS.custom = { base: null, memory: mod, pc: mod.pcName, design: 'custom', name: `Your ${title}`, paint: params.paint, missing: '' };
      have.custom = true;
      if (!GENERATED.includes('custom')) GENERATED.push('custom');
      let o = [...$('car').options].find((x) => x.value === 'custom');
      if (!o) { o = new Option('', 'custom'); $('car').add(o); }
      o.text = `Your ${title} (Design panel)`; o.disabled = false;
      for (const k of [...carCache.keys()]) if (k.startsWith('custom:')) carCache.delete(k);
      surfaceChosen = surfaceChosen || false;
      put('car', 'custom');
      if (!surfaceChosen) put('surface', surfaceDefault());
      shapeUi(); syncUrl();
      setStatus('building the lab with it…');
      await build();
      setStatus(`driving: ${(ms / 1000).toFixed(1)} s to rig. Drive with the arrow keys or WASD in Drive, Derby or the mountain.`);
    },
  });
} catch (e) { console.warn('the Design panel did not start', e); }
await build();
canvas.focus();
if (RECORD) {
  // Frame-locked (the recorder): one video frame of 1/fps wall seconds a call, whole
  // World steps (each read back), the rest shown as lead.
  let acc = 0;
  window.__rec = {
    async frame(fpsV = 60) {
      const w = W;
      runPageEvents(w.lab.time());
      const scale = paused ? 0 : slow();
      acc += w.RATE * scale / fpsV;
      const k = Math.floor(acc + 1e-6); acc -= k;
      for (let i = 0; i < k; i++) {
        w.blend?.keep(w.device.queue);
        await stepFrames(w.world, 1, onFrame, before);
        simSteps++;
        const enc = w.device.createCommandEncoder();
        const fin = readback(w, enc, simSteps % 6 === 0);
        w.device.queue.submit([enc.finish()]);
        await fin?.();
      }
      await draw(acc / w.RATE, k / w.RATE, 1 / fpsV, false);
      await w.device.queue.onSubmittedWorkDone();
      simRate = w.RATE;
      hud();
      return { t: w.lab.time(), scale, done: lastStats.scriptDone, failed: window.__failed || null };
    },
  };
  hud();
} else {
  let lastNow = null, hudAt = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    const w = W;
    // Stopped (an unstable state): no more steps or frames until a restart.
    if (!w || window.__failed || w.stop?.stopped || drawHold) { lastNow = null; return; }
    w.stop?.check(w.lab.time());
    frames++;
    if (now - fpsAt > 1000) { fps = frames * 1000 / (now - fpsAt); frames = 0; fpsAt = now; }
    const dt = lastNow === null ? 0 : (now - lastNow) / 1000;
    lastNow = now;
    try {
      const scale = paused ? 0 : slow();
      // (The pacer takes how many times slower than real time.)
      let owed = scale > 0 ? w.pacer.advance(dt, 1 / scale, 4) : 0;
      if (stepOnce) { owed = 1; stepOnce = false; }
      let taken = 0;
      let refused = 0;
      const t0 = performance.now();
      for (let k = 0; k < owed; k++) {
        if (holdAt !== null && w.lab.time() >= holdAt - 1e-9) { window.__hold(true); break; }
        // (A readback that landed since the last frame is taken back first: until it
        // is polled it counts as in flight, and the step would be refused for a
        // reading already here.)
        if (!w.world.canStep()) pollFrame(w.world, onFrame);
        if (!w.world.canStep()) { refused = owed - k; break; }
        before();
        w.blend?.keep(w.device.queue);
        w.world.step();
        taken++;
      }
      const t1 = performance.now();
      // A step the World was not ready for (its last readback still out) is not
      // owed later: a GPU that falls behind shows the run slower, it is never
      // sent more work to catch up (at most 2 steps in flight, WebWorld.canStep).
      stepHist.push(dt * 1000); if (stepHist.length > 600) stepHist.shift();
      takenHist.push(taken); if (takenHist.length > 600) takenHist.shift();
      refusedHist.push(refused); if (refusedHist.length > 600) refusedHist.shift();
      if (taken && restartAt != null) { againMs = performance.now() - restartAt; restartAt = null; }
      simSteps += taken; simCount += taken;
      if (now - simAt > 1000) { simRate = simCount * 1000 / (now - simAt); simCount = 0; simAt = now; }
      const t2 = performance.now();
      pollFrame(w.world, onFrame);
      const t3 = performance.now();
      // Physics first (DrawPacer, the module above): whether this frame is drawn.
      // A display faster than the World (120 Hz: a step every other frame) draws the
      // frames between steps only while the GPU has room for them; a picture is never
      // queued behind one still on the GPU or in a frame whose step was refused.
      let drew = drawPacer.frame(now / 1000, taken, refused, scale > 0, drawBusy);
      if (window.__drawOff) drew = false;
      if (drawScale !== renderScale()) configure();
      if (drew) draw(paused ? 0 : Math.min(w.pacer.lead(), 1 / w.RATE), taken / w.RATE, w.pacer.shownDt() || dt, taken > 0);
      // A frame not drawn still reads back what its steps left (the lab's
      // measurements and the derby's AI): the lab's inputs do not follow the drawing.
      else if (taken > 0) {
        const enc = w.device.createCommandEncoder(), r = reads(w, enc, true, taken / w.RATE);
        w.device.queue.submit([enc.finish()]);
        r.finish?.(); r.derbyFinish?.();
      }
      perfTick(now, dt * 1000, taken, refused, owed, drew, t1 - t0, t3 - t2, drew ? performance.now() - t3 : 0);
      if (now - hudAt > 250) { hud(); hudAt = now; if (lastStats?.scriptDone) window.__done = true; }
    } catch (e) { fail(e); }
  }
  requestAnimationFrame(frame);
}
