// @ts-check
// The pages' physics: rubble's Rust World (engine-world-wasm) on the browser's WebGPU,
// the same host native and Unreal run. This file only loads it and keeps per-frame
// bookkeeping the pages share; all physics logic is in Rust.
//
// Types: the wasm module's own declarations (generated/world-wasm/*.d.ts, by wasm-bindgen),
// with the data every binding shares generated from the Rust types (types/rubble-play.d.ts;
// C reads the same JSON). `npm run typecheck` checks this file against them.
//
// Pages need an import map for the wasm's GPU-wait import:
//   <script type="importmap">{ "imports": { "rubble-gpu-wait": "./fracture/gpu-wait.mjs" } }</script>
import init, {
  WebWorld, WebCity, solverFlags, softCalibratedSettings, terrainSettings, terrainPredictImpact, terrainPredictExplosion, terrainLayout,
  hiresCarJbeam, explicitSedanTruck, showcaseCar, jbeamVisual, jbeamVisualSkinned, decodeTexture, vehicleTownLayout, FramePacer, DrawPacer, setStepsInFlight,
  showcaseLayout, brickRingLayout, createVehicleLab as createVehicleLabWasm, vehicleLabMaterials,
  sceneFromQuery as wasmSceneFromQuery, presetScene as wasmPresetScene, presetList as wasmPresetList, setHostProfile, hostSpans, setRigidPlanLog, rigidPlanLog,
  crashReferenceRegistry as wasmCrashReferenceRegistry, crashReferenceScenario as wasmCrashReferenceScenario, crashLabCatalog as wasmCrashLabCatalog,
} from './generated/world-wasm/engine_world_wasm.js';
// The profilers' host spans (engine_webgpu::host_profile; profiler.mjs).
export { setHostProfile, hostSpans, setRigidPlanLog, rigidPlanLog };

// hiresCarJbeam: the high-resolution test car (engine_softbody::hires) as JBeam text, once loaded.
// explicitSedanTruck(tyres): the explicit solver's procedural sedan as .truck text.
// showcaseCar(params): an authored vehicle (engine_softbody::authoring): { truck, counts, visual }.
// jbeamVisual(spec, meshes): an imported JBeam vehicle's flexbodies and props (engine_softbody::flexmesh).
// decodeTexture(bytes, size): a PNG or DDS as one mipped RGBA8 layer (engine_softbody::flextex).
// jbeamVisualSkinned(spec, meshes, glb, skin): the same for a vehicle whose
// flexbodies are a glTF render model with weighted skins (flexskin, `.rskin`).
// FramePacer(rate, gpuBudget): fixed steps per displayed frame (engine-world-wasm frame_pacer.rs).
// setStepsInFlight(n): World steps kept ahead of their readbacks (pacing only; lib.rs).
// DrawPacer(): which displayed frames are drawn while the World steps, physics first (draw_pacer.rs).
export { WebWorld, WebCity, softCalibratedSettings, hiresCarJbeam, explicitSedanTruck, showcaseCar, jbeamVisual, jbeamVisualSkinned, decodeTexture, FramePacer, DrawPacer, setStepsInFlight };
let ready = null;

/** The crash reference suite's registry (engine-world-wasm crash_ref.rs: every scenario of
 * `engine_softbody::crash_reference::all()`, its cameras, moments and criteria), parsed. */
export async function crashReferenceRegistry() {
  ready ??= init();
  await ready;
  return JSON.parse(wasmCrashReferenceRegistry());
}

/** One crash reference scenario as the registry lists it, for `{ id | family, params }`: a
 * reference crash with family values changed (marked `modifiedFrom`, the law-based criteria
 * only) or a scenario family opened directly (crash_ref.rs `crashReferenceScenario`). */
export async function crashReferenceScenario(spec) {
  ready ??= init();
  await ready;
  return JSON.parse(wasmCrashReferenceScenario(JSON.stringify(spec)));
}

/** The crash lab's own scenes (each with its parameters) and one-click presets
 * (engine-world-wasm lab_scenes.rs), parsed. */
export async function crashLabCatalog() {
  ready ??= init();
  await ready;
  return JSON.parse(wasmCrashLabCatalog());
}

/**
 * `world` with the solver's flag bits (`solverFlags()`) as `world.flags`.
 * @template {object} T
 * @param {T} world
 * @returns {T & { flags: Record<string, number> }}
 */
function withFlags(world) {
  return Object.assign(world, { flags: solverFlags() });
}

/** The wasm's world-less functions (terrain settings, predictions, buffer layout), once loaded. */
export async function worldWasm() {
  ready ??= init();
  await ready;
  return { terrainSettings, terrainPredictImpact, terrainPredictExplosion, terrainLayout };
}

/** A World on its own WebGPU device (`WorldDef` fields, camelCase). Render on `world.device()`. */
export async function createWorld(def = {}) {
  ready ??= init();
  await ready;
  const world = await WebWorld.create(def);
  return withFlags(world);
}

/**
 * A demo scene placed in Rust (`rubble::play::SceneDef`: `{ family, ... }` from
 * `sceneFromQuery(family, location.search)` or `presetScene(name)`), its world on its own
 * device with `settings` (`WorldDef` fields, as `createWorld` takes them) over the scene's
 * own; place it with `world.placeScene(def)`.
 * @param {import('./types/rubble-play').SceneDef} def
 * @param {object} [settings]
 * @returns {Promise<WebWorld & { flags: Record<string, number> }>}
 */
export async function createScene(def, settings = undefined) {
  ready ??= init();
  await ready;
  const world = await WebWorld.createScene(def, settings);
  return withFlags(world);
}

/**
 * The scene a family's page builds from its URL query (`rubble::play::api::scene_from_query`).
 * @param {string} family
 * @param {string} query
 * @returns {Promise<import('./types/rubble-play').SceneDef>}
 */
export async function sceneFromQuery(family, query) {
  ready ??= init();
  await ready;
  return wasmSceneFromQuery(family, query);
}

/**
 * Every preset (`rubble::play::api::preset_list`).
 * @returns {Promise<import('./types/rubble-play').PresetInfo[]>}
 */
export async function presetList() {
  ready ??= init();
  await ready;
  return wasmPresetList();
}

/**
 * Preset `name`'s scene (`rubble::play::api::preset_scene`).
 * @param {string} name
 * @returns {Promise<import('./types/rubble-play').SceneDef>}
 */
export async function presetScene(name) {
  ready ??= init();
  await ready;
  return wasmPresetScene(name);
}

/**
 * The large-maps city (`rubble::city`, as the native benchmark builds it): `opts`
 * `{ houses, map, sleep, pool }`, `page` the WorldDef fields a page may set (`gpuTiming`,
 * `killBelow`, `readbackFrames`, ...). Place the houses with `world.cityBegin(city)` then
 * `world.cityPlace(city, n)` over frames; `world.cityRebuild(city, page)` starts over.
 */
export async function createCity(opts, page = {}) {
  ready ??= init();
  await ready;
  const city = new WebCity(opts);
  const world = await WebWorld.createCity(city, page);
  withFlags(world);
  return { city, world };
}

/**
 * The most houses a city of `opts` holds in one world (`CityDef::max_houses`: the world's
 * fracture chunk limit, `rubble::THRESHOLD_CHUNKS_MAX`). A page offers no more.
 */
export async function cityMaxHouses(opts = {}) {
  ready ??= init();
  await ready;
  const city = new WebCity(opts);
  try { return city.maxHouses(); } finally { city.free(); }
}

/**
 * The explicit vehicles' crash town (`rubble::explicit_scene::crash_town`, as the native
 * benchmark builds it): `spec` `{ truck, count, houses, speed, runUp, drag }` (`truck`
 * .truck text; absent, the procedural sedan with tyres). Returns the world and
 * `{ houses, ground, centres }`.
 */
export async function createVehicleTown(spec, progress) {
  ready ??= init();
  await ready;
  const world = await WebWorld.createVehicleTown({ ...spec, truck: spec.truck ?? explicitSedanTruck(true) }, progress);
  withFlags(world);
  return { world, layout: vehicleTownLayout(spec.houses ?? 0, spec.count ?? 4) };
}

/**
 * The one-World showcase (`rubble::showcase_scene`): `spec` `{ vehicles: [{ truck } |
 * { jbeam: [[name, text]], pc }] (cycled over the preset's cars), preset: 'house' |
 * 'crates' | 'twoway' | 'convoy', count, speed, runUp, drag }` (or `truck`: one .truck
 * vehicle). Returns the world and its layout (`showcaseLayout`). `progress` (optional,
 * here and in the other create functions): a loading card's `loading.progress`
 * (load-progress.mjs), which hears the load's stages and each GPU kernel's compile.
 */
export async function createShowcase(spec, progress) {
  ready ??= init();
  await ready;
  const { truck, vehicles, ...rest } = spec;
  const layout = showcaseLayout(rest);
  const world = await WebWorld.createShowcase(spec, progress);
  withFlags(world);
  return { world, layout };
}

/**
 * The brick ring drive (`rubble::brick_ring_drive`): the 110k brick ring with drivable
 * soft-body cars on raycast wheels in one World on its own device (spec as
 * `WebWorld.createBrickRingDrive`), and its layout (`brickRingLayout`).
 */
export async function createBrickRingDrive(spec, progress) {
  ready ??= init();
  await ready;
  const { vehicles, ...rest } = spec;
  const layout = brickRingLayout(rest);
  const world = await WebWorld.createBrickRingDrive(spec, progress);
  withFlags(world);
  return { world, layout };
}

/**
 * The vehicle test lab (`rubble::vehicle_lab`, vehicle-lab.html): one soft-body car on a
 * flat arena or the infinite mountain in one World on its own device, and the lab's
 * state beside it (spec as the wasm's `createVehicleLab`).
 */
export async function createVehicleLab(spec, progress) {
  ready ??= init();
  await ready;
  const [world, lab] = await createVehicleLabWasm(spec, progress);
  withFlags(world);
  return { world, lab, materials: vehicleLabMaterials() };
}

/** The wasm, once loaded (pages that call its free functions before a world). */
export async function loadWasm() {
  ready ??= init();
  await ready;
}

/**
 * A compact snapshot for `world.restoreState` (`World::measure_state`): each GPU
 * buffer copied up to its last non-zero word, the same bytes on restore. A scene
 * saved before it runs needs a fraction of `world.saveState()`'s GPU memory, which
 * copies every buffer whole (phones run out). Take it before stepping again.
 */
export async function saveState(world) {
  const measure = world.measureState();
  try {
    return world.saveStateMeasured(measure, await measure.extents());
  } finally {
    measure.free();
  }
}

/** An error for a page's error line: its message, then its stack (Safari's stack
 * leaves the message out). */
export function errorText(e) {
  if (!e || !e.stack) return String(e);
  const stack = String(e.stack);
  return e.message && !stack.includes(e.message) ? `${e.name || 'Error'}: ${e.message}\n${stack}` : stack;
}

/** Bytes of the wasm heap (its linear memory), once loaded. */
/** The wasm module's raw exports (profiler.mjs wraps a waiting export in WebAssembly.promising). */
export async function wasmExports() {
  ready ??= init();
  return await ready;
}

export async function wasmHeapBytes() {
  return (await ready)?.memory?.buffer.byteLength ?? 0;
}

/** Floats per body move in `WebFrame.moves()` (engine-world-wasm frame.rs). */
export const MOVE_STRIDE = 16;
export const MOVE_ASLEEP = 1, MOVE_WOKE = 2, MOVE_FIRST = 4;

/** The latest origin pose and sleep state of every body slot, kept from frames. */
export class Poses {
  constructor(capacity) {
    this.pose = new Float32Array(capacity * 7); // position xyz, rotation xyzw
    this.asleep = new Uint8Array(capacity);
  }
  apply(frame) {
    const m = frame.moves();
    for (let o = 0; o < m.length; o += MOVE_STRIDE) {
      const s = m[o], flags = m[o + 1];
      this.pose.set(m.subarray(o + 2, o + 9), s * 7);
      if (flags & MOVE_ASLEEP) this.asleep[s] = 1;
      if (flags & MOVE_WOKE) this.asleep[s] = 0;
    }
    return m.length / MOVE_STRIDE;
  }
  position(slot) { return Array.from(this.pose.subarray(slot * 7, slot * 7 + 3)); }
  rotation(slot) { return Array.from(this.pose.subarray(slot * 7 + 3, slot * 7 + 7)); }
}

// The frame helpers every page shares (no wasm: unit tests import them alone).
export { macrotask, pollFrame, stepFrames, drain } from './world-loop.mjs';
