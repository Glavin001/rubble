# One engine, thin bindings: plan

**Goal.** Whatever a host uses (C for Unreal and other game engines, the web with
three.js, Rust on its own or with Bevy), it calls the same Rust code through a thin
wrapper. Anything a host can do, the others can do too. The TypeScript library the
website uses stays, but as a typed layer over the wasm module, with its types
generated from Rust rather than written by hand.

This continues [playground-plan.md](playground-plan.md), whose phases moved the
scenes, the Director and the render manifest into Rust (`rubble::play`,
`World::render_manifest`). Its status table showed these gaps:

| Check | Before this plan |
|---|---|
| Physics is the Rust `World` (wasm on every migrated page) | ✅ |
| Scenes built in Rust (`SceneDef`), the same code C's `rbCreatePlay` uses | ✅ rigid, vehicle, motion, terrain |
| Scene scripts and player actions in Rust (`Director`) | ✅ wasm; ❌ C has only `rbCreatePlay`, `rbPlay_Step`, `rbPlay_GetStats` |
| What to draw decided in Rust (`render_manifest`) | ✅ wasm; ❌ not in C |
| Joints, ragdoll and legacy scenes | ⚠️ world settings assembled in JS (`demo-config.mjs`) |
| Settings described once in Rust, UI generated from that | ❌ each family module wires its own controls |
| Generated TypeScript types | ❌ the world wasm is built `--no-typescript`; JS objects cross as untyped JSON |
| One wasm module | ⚠️ the shell loads only the world wasm; old pages still load a second one |

## Rules

- **One implementation.** Each operation (place a scene, act, run a frame's scripts,
  read events, get the render manifest) is one Rust function in `engine-world`. A
  binding converts arguments and errors and does nothing else: no defaults of its
  own, no logic, no second copy of a struct.
- **Same names everywhere.** `WebWorld.placeScene` ↔ `rbWorld_PlaceScene` ↔
  `rubble::play::place`; `act` ↔ `rbWorld_Act` ↔ `Director::act`, and so on. A test
  checks that every scene operation has a C function and a wasm method
  (`engine-world/src/play/api.rs`, `HOST_API`).
- **One data contract.** Structured data (scene definitions, actions, events, presets,
  stats, the render manifest) is the Rust serde type. The web gets it as JS objects
  with generated `.d.ts` types (`ts-rs`). C gets the same JSON, documented by the same
  generated file. Hot data (poses, transforms, buffers) stays typed arrays or POD
  structs. The `World`'s own methods and the data types in their signatures
  (`BodyDef`, `ShapeDef`, `Filter`, joint definitions) take the same route by a second
  mechanism: `engine-api-gen` reads them from the Rust and writes their `.d.ts`
  ([The generator](#the-generator-engine-api-gen)).
- **Generated files are checked in, and a test fails if they're stale** (as
  `engine-ffi/tests/header.rs` does for `rubble.h`, `engine-world/tests/api_types.rs`
  for `rubble-play.d.ts` and `engine-api-gen/tests/current.rs` for the World's
  bindings). CI and fresh clones need no extra tool to read the types.
- **Coordinates.** C converts at the boundary, as every existing `rbWorld_*` call does.
  Scene JSON, actions, events and the manifest are in the world's coordinates
  (`RbCoordinates`). The web and Rust are native (Y up, metres). This is why the C ABI
  is not generated yet: its per-field conversion of axes and units
  (`engine-ffi/src/coords.rs`) is not something the generator can express.

## Phases

| Phase | What | Done when |
|---|---|---|
| 1 | **Generated types.** `ts-rs` on `SceneDef` (every family), `Action`, `Event`, `PlayStats`, `PresetInfo`, `RenderManifest`; written to `engine-webgpu/types/rubble-play.d.ts`. | A Rust test regenerates the file and fails on any difference |
| 2 | **One scene API.** `rubble::play::place` (place + Director) used by `Playground`, wasm `placeScene` and C. `presetList` returns `PresetInfo` (typed), not ad hoc JSON. | wasm keeps only conversion; `play_presets` passes |
| 3 | **C parity.** On `RbWorld`: `rbCreateSceneWorld`, `rbWorld_PlaceScene`, `rbWorld_Act`, `rbWorld_BeforeFrame`, `rbWorld_AfterFrame`, `rbWorld_PrepareFrame`, `rbWorld_ScriptPending`, `rbWorld_SetPlayer`, `rbWorld_SetAutofire`, `rbWorld_GetScriptState`, `rbWorld_TakeEvents`, `rbWorld_GetRenderManifest`; and `rbPresetList`, `rbSceneFromQuery`. JSON in caller-sized buffers. | An ABI test runs a preset through C with actions and events and compares it with Rust; the `HOST_API` test passes |
| 4 | **Typed web layer.** The world wasm built with TypeScript; its `JsValue` arguments typed (`typescript_type`); `rubble-world.mjs` and the shell's modules checked with `tsc --checkJs` against the generated types. | `npm run typecheck` passes in `engine-webgpu` |
| 5 | **World types once.** The `World`'s public methods and the serde types in their signatures generate the wasm methods, the `.d.ts` and a C++ wrapper (`engine-api-gen`). Then `WorldDef` and its parts get serde and the same route; the wasm's hand-read `defs.rs` and C's `RbWorldDef` field copies go through it; `demo-config.mjs`'s settings for the joints, ragdoll and legacy scenes move into their `SceneDef`. | Every `World` method is generated or listed with why not; `defs.rs` field reading deleted; demo scenes from C |
| 6 | **Settings described once, UI generated.** Each `SceneDef` field carries its control (range, choices, label) in Rust (`SettingsSchema`); the shell builds its menu from it instead of each family module. | Family modules have no hand-wired scene controls |
| 7 | **One wasm module.** The old pages' second module (`engine-vehicle-wasm`) goes through the world wasm. | One wasm download on every page |

Phases 1–4 are the branch dated below (2026-11-18). Phase 5 has started: its generator
is in, the world definition and the staged areas are not. Each later phase ships on its
own.

## Status (2026-11-18, branch `claude/unified-engine-bindings-1afddd`, on `claude/playground-threejs`)

| Phase | State |
|---|---|
| 1 | Done. `play::api::typescript()` writes `engine-webgpu/types/rubble-play.d.ts` (25 types, from `ts-rs` derives on the Rust types). `engine-world/tests/api_types.rs` fails when it is stale (`BLESS=1` rewrites it) or names a type it doesn't declare. Inputs the Rust side defaults (`{action: 'fire'}` with no aim) are optional in TS; the render manifest's arrays are `ArrayLike<number>`, true of the web's typed arrays and of C's JSON arrays. |
| 2 | Done. `play::api::{place, preset_list, preset_scene, scene_from_query}`; `Playground`, wasm and C all place through `place`. `presetList` returns `PresetInfo` instead of hand-built JSON. |
| 3 | Done. The C functions above on `RbWorld`, plus `rbCreateSceneWorldOnMetal` (Unreal shares its Metal device, as `rbCreateWorldOnMetal`). `rbWorld_Step` runs the placed scene's script first, as `WebWorld.step` does. An action's positions and directions convert from the host's coordinates (unit test for Unreal's); scene JSON, script state, events and the manifest are in Rubble's frame, as `rbWorld_ExportPoses`' poses are. JSON out stays valid until the next JSON call on the same world (or thread, for the world-less calls). `tests/scene_abi.rs`: the `bullets` preset through C and through `Playground` gives the same scene JSON, the same events at the same steps (the player's fire and the script's own) and the same draw groups. `HOST_API` lists the 16 operations; `tests/header.rs` checks each has its C function, `api_types.rs` its wasm method. |
| 4 | Done for the scene API. The world wasm is built with TypeScript (`build-web.sh`, no `--no-typescript`); `createScene`, `placeScene`, `act`, `sceneFromQuery`, `presetList`, `presetScene`, `takeEvents` and `renderManifest` carry the generated types, which the module's own `.d.ts` includes. `rubble-world.mjs` is `// @ts-check`; `npm run typecheck` in `engine-webgpu` (CI's web job) checks it. The other wasm methods still take untyped `JsValue`s (their types come with phase 5). |
| 5 | Started (2026-12-02, branch `claude/gifted-brahmagupta-5ywofw`). `engine-api-gen` generates three checked-in files from the Rust `World`: the wasm methods of `WebWorld`, `rubble-world.d.ts` (types and the `WorldApi` interface) and the C++ wrapper `rubble.hpp`. Bodies, shapes, joints, forces and impulses, ray batches, AABB overlaps, `explode` and `setGravity` are bound; each wasm method is typed in the module's own `.d.ts`. The box3d filter names are the Rust names on every side (`Filter { category_bits, mask_bits, group_index }`, `QueryFilter`, `ExplosionDef::mask_bits`; `categoryBits`, `maskBits`, `groupIndex` in JS). Not done: see below. |
| 6–7 | Not started. |

What phase 5 does not do yet:

- **The C ABI is still hand-written.** `engine-ffi` (and cbindgen's `rubble.h`) is Rust
  written per function, with the coordinate and unit conversion in each. Only the C++
  wrapper over it is generated, from the header's prototypes.
- **`WorldDef`** is still read by hand in `engine-world-wasm/src/defs.rs`, and C's
  `RbWorldDef` is still copied field by field.
- **Frames.** Stepping, polling and a frame's contents are written per binding (the web
  must not block). The web frame has `rayResults()` and `WebWorld.readBodyStates(ids)`
  by hand; overlap and cast results and events are not typed there yet.
- **Staged areas** (`RUST_ONLY` in `engine-api-gen/src/repo.rs`): vehicles, destruction,
  characters and projectiles, terrain and guidance are listed with that reason and join
  the generated API in changes of their own.
- **Some JS signatures changed for the pages** where a hand-written method took a
  different shape than the Rust: `bodySetTransform(body, { position, rotation })`,
  `bodySetType(body, type, transform, linVel, angVel)`,
  `bodySetMassData(body, { mass, center, rotationalInertia })`,
  `createShape(body, def, { type: 'box', half })`, hull points as triples.
  `readBodies(slots)` still returns the solver's raw records; `readBodyStates(ids)`
  returns body-origin poses.

Still untyped across the boundary: a family's placement (`placeScene`'s return,
`rbWorld_PlaceScene`'s JSON: `Placed::to_json`), the Director's script state
(`serde_json::Value`) and an event's `data`, and the arguments and results of the wasm
methods that are still hand-written (they take `JsValue`). Each becomes a type when a
host needs to read it, or moves to the generated API by deleting its hand-written
version; the shell reads them today by name.

## The generator (`engine-api-gen`)

The source of truth for the `World`'s API is the Rust itself. `engine/crates/engine-api-gen`
reads every `pub fn` of `impl World` in `engine-world/src` (and the shared types in
`engine-schema`'s `convex.rs` and `convex_api.rs`, where `Filter` and hulls are declared)
and the serde types their signatures name, and writes:

| File | What |
|---|---|
| `engine-world-wasm/src/generated/world_api.rs` | One `#[wasm_bindgen]` method of `WebWorld` per bound method |
| `engine-webgpu/types/rubble-world.d.ts` | The data types and the `WorldApi` interface (the module's own `.d.ts` includes it) |
| `engine-ffi/include/rubble.hpp` | `rb::World`, a C++ owner of an `RbWorld` with a method per C function |
| `docs/api-reference.md` | Every operation's name in each language, and why a method has no binding (generated; do not edit) |

The crate depends on `syn` only and nothing depends on it, so it adds nothing to a
build; it runs as a test. A method is **bound as soon as every type in its signature can
cross**: numbers, `bool`, strings, `[f32; N]`, handles (`BodyId`, `ShapeId`, `JointId`,
`RayBatchId`), slices and `Vec`s, `Option`, tuples, and structs and enums that pass the
checks below. A method that cannot cross is not an error: it is listed in the reference
with the first reason. `RUST_ONLY` (`src/repo.rs`) names the ones kept out on purpose, each
with its reason: staged areas (above), and per-binding ones (stepping and frames, GPU
objects, snapshots, blocking reads, engine diagnostics). A name in `RUST_ONLY` that
matches no method fails the run, so the list cannot go stale.

**Names.** One rule (`src/names.rs`): `body_set_transform` is `bodySetTransform` in
TypeScript and C++, and `rbBody_SetTransform` in C (`create_*` and `destroy_*` are
`rbCreateBody`; a body, shape or joint method carries its object; the rest are
`rbWorld_*`; a read that Rust names without a verb is `Get*` in C). The C++ names come
from the C header's own prototypes, so the wrapper has what C has.

**Wire rules** (`engine-world-wasm/src/api.rs`). Handles are numbers. `[f32; 3]`
parameters are number arrays (typed or plain), lists of `f32` and `u32` are typed arrays,
and every data type is a plain object read through serde with unknown fields refused. A
generated method throws an `Error` with a `code`: `'unsupported'`, `'staleHandle'`,
`'invalid'` (an argument did not read as its type) or `'error'`. In C++ a failing
`RbResult` throws `rb::Error` with the same `code` and `rbGetLastError()` as its message.

**Checks on a data type** (`src/parse.rs`). A struct or enum crosses only if it has a
serde derive and:

- `#[serde(rename_all = "camelCase")]`, so a field has one name everywhere (a Rust
  `body_type` field may be renamed on the wire: `BodyDef` sends `type`);
- `#[serde(deny_unknown_fields)]` when it is an input (a unit-only enum is exempt): an
  unknown field is an error, never ignored;
- a data enum is tagged `#[serde(tag = "type", rename_all_fields = "camelCase")]`;
- it has named fields (no tuple structs or tuple variants), and every type under it can
  travel in the direction it is used (`Deserialize` into the World, `Serialize` out).

A type that fails is reported with the check, and the methods that name it are listed as
unbound with that reason.

**Add a method.** Write the `pub fn` on `World` in `engine-world` and run
`BLESS=1 cargo test -p engine-api-gen`. Its types decide the rest: if they cross it is in
the wasm module, the `.d.ts` and the reference at once. C and C++ are not automatic: the
C function (`rbBody_SetTransform` and the like) is written by hand in `engine-ffi/src`
with its coordinate conversion, `rubble.h` is regenerated by cbindgen, and then
`rubble.hpp` has the method. `engine-api-gen/tests/c_parity.rs` checks that every bound
method has its C function in the header (named by the rule above, or listed in
`C_RENAMED`), or is listed in `C_MISSING` as a method C has no function for yet; both
lists must stay exact.

**Add a type.** Give the struct or enum `serde::Deserialize` and/or `Serialize` with the
attributes above and doc comments (they become the TypeScript comments). A type the
generator is to declare although no bound method names it (what a hand-written part
returns, such as a polled frame's contents) goes in `EXTRA_TYPES`; a type exported under
another name goes in `EXPORTED_AS`, both in `src/repo.rs`.

**Regenerate.** From `engine/`: `BLESS=1 cargo test -p engine-api-gen` rewrites every
generated file. Without `BLESS`, `cargo test -p engine-api-gen` (`tests/current.rs`)
fails and names each file that differs from what the generator writes today. The
generated files are checked in, so a fresh clone and CI read them without running it.

**Hand-written wins.** The generated glue leaves out any method whose JS name is already a
public method of `WebWorld` written by hand in `engine-world-wasm/src` (outside
`generated/`). A hand-written method that does something the Rust does not (a
non-blocking read, a frame's contents) stays. A method moves to the generated API by
deleting its hand-written version and running the regeneration; the binding then has
the Rust's types, names and documentation, and the pages call the new signature.

`rbCreatePlay`/`rbPlay_*` (a preset with its own world, steps and counts) stay for hosts
that only run a preset; a host that draws or acts uses `rbCreateSceneWorld`.
