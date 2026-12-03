# Sandbox page

`engine/crates/engine-webgpu/sandbox.html` builds scenes of rigid bodies and drivable
vehicles at runtime and runs them on Rubble's World (WebGPU). People use it as an editor; agents use the same editor through
WebMCP tools. Plain HTML and ES modules, no bundler, like the other pages in that folder.

## How it is built

The scene document is the source of truth. The UI and the agent tools change the scene only
by `doc.apply(op)`; the viewport draws the document; the World is built from the document
when Play or Step is pressed and destroyed on Reset. Any edit while a World exists sends the
page back to edit mode (the World is rebuilt on the next Play). So adding, moving, undo, save
and every edit tool work where WebGPU or the wasm module is missing; only Play and Step need
them, and the page says why they are unavailable.

| File | What it holds |
| --- | --- |
| `sandbox-doc.mjs` (+ `sandbox-validate.mjs`, `sandbox-generators.mjs`) | The scene document: types, validation, ops, undo/redo, generators. Pure, tested under `node --test` (`tests/sandbox_doc.test.mjs`). |
| `sandbox-world.mjs` | `Sim`: builds the World from the document (`createWorld`, `createBody`, `createShape`, `createJoint`), steps it in real time or n steps, keeps the latest poses. Imports `rubble-world.mjs` lazily. |
| `sandbox-vehicles.mjs` | The vehicles in the World: the model's files (fetched once), the fleet spec, the driver's input, the nodes read back each frame (`VehicleRig`). |
| `sandbox-view.mjs`, `sandbox-view-vehicles.mjs`, `sandbox-pick.mjs` | `View`: three.js viewport. One `InstancedMesh` per shape kind, the vehicles (stand-ins in edit mode, live skins while playing), selection tint, analytic picking, move/rotate gizmo (`TransformControls`), camera, follow camera. |
| `sandbox-tools.mjs`, `sandbox-tools-vehicles.mjs` | The tool list, one definition used by WebMCP, `window.sandbox` and the page (`tests/sandbox_tools.test.mjs`). |
| `sandbox-agent.mjs` | Registers the tools with `document.modelContext` (native, or the vendored `@w3c/webmcp-polyfill`) and installs `window.sandbox`. |
| `sandbox.mjs`, `sandbox-ui*.mjs`, `sandbox.html` | The page: start-up, toolbar, palette, outliner, inspector, HUD, agent panel, shortcuts, autosave. |
| `sandbox-scenes/` | Example scenes (`index.json` lists them). |

Rendering: three's `WebGPURenderer` on its own device. Where WebGPU is missing it falls back
to WebGL2 by itself, so the editor draws in any current browser. The World runs on a
separate device of its own while playing; the viewport draws the poses it reports each frame.

## The scene document

Units: metres, kilograms, seconds, Y up. Rotations are unit quaternions `[x, y, z, w]`.

```json
{
  "version": 1,
  "name": "Tower",
  "world": { "gravity": [0, -9.81, 0] },
  "ground": { "kind": "plane", "y": 0, "friction": 0.6 },
  "objects": [
    { "id": "o1", "name": "box 1", "type": "dynamic", "position": [0, 0.5, 0], "rotation": [0, 0, 0, 1],
      "linearVelocity": [0, 0, 0], "angularVelocity": [0, 0, 0],
      "shape": { "type": "box", "half": [0.5, 0.5, 0.5] },
      "density": 1000, "friction": 0.6, "restitution": 0, "color": "#e07a5f" }
  ],
  "joints": [
    { "id": "j1", "type": "spherical", "a": "o1", "b": "o2", "anchor": [0, 1, 0], "axis": [0, 0, 1], "length": null }
  ],
  "vehicles": [
    { "id": "v1", "name": "sedan 1", "model": "sedan", "position": [0, 0, -12], "yaw": 0, "color": "#c0392b" }
  ],
  "camera": { "position": [12, 8, 12], "target": [0, 1, 0] }
}
```

- Object `type`: `dynamic`, `static` or `kinematic`. Shapes: `box` (`half` extents), `sphere`
  (`radius`), `capsule` (`radius`, `halfLen`, along local Y). Every field but `shape` has a
  default; unknown fields and non-finite numbers are refused, never ignored.
- Joints: `revolute` (hinge about `axis`), `prismatic` (slides along `axis`), `spherical`,
  `weld`, `distance` (keeps the two bodies' origins `length` apart). `anchor` and `axis` are in
  world space; the World is given each body's local frame computed from them.
- Vehicles: `model` (`sedan`, the default: Rubble's generated sedan, 4.886 m long, 1.889 m
  wide, 1.433 m high, 1,448 kg, 548 nodes and 3,548 beams), `position` (the ground point under
  its middle; `y` is the height it stands on), `yaw` (heading in radians about +Y: 0 faces +Z,
  forward is `(sin yaw, 0, cos yaw)`, so π/2 faces +X; stored wrapped to [-π, π)), `name`,
  `color`. Objects and vehicles share one id space (vehicles default to `v<n>`).
  `VEHICLE_MODELS` in `sandbox-validate.mjs` holds each model's measured size and wheel
  layout. `vehicles` defaults to `[]`; the document's `version` stays 1.
- Limits: 20,000 objects, 4,000 joints, 32 vehicles (the most the vehicle lab and its
  fixtures run in one World, `rubble::vehicle_lab::MAX_CARS`), 1,000 ops per call. The World's capacity is sized from
  the document. The World holds at most 64 distinct friction/restitution pairs; Play refuses
  a scene with more and names the limit.
- Generators (`stack`, `wall`, `pyramid`, `grid`, `pile`, `chain`) lay objects out at rest
  with 1 mm gaps, so nothing starts overlapping.
- Ops for vehicles: `addVehicles { vehicles }`, `updateVehicles { ids, patch }`,
  `removeVehicles { ids }`; `duplicate` takes objects and vehicles, `clear` removes them,
  `load` brings them. Change notifications carry `vehicles: true` when they changed.

## Vehicles

A vehicle is the engine's deformable car: nodes and beams that bend and break in a crash,
self-collision on, two-way coupled with every object (spheres, capsules, boxes), on raycast
wheels. The page builds it from the model's physics files only (the `.jbeam` parts and the
`.pc`, about 1 MB, never the render model): `WebWorld.prepareVehicleFleet(spec)` (warms
the kernels, async) then `WebWorld.addVehicleFleet(fleet)` place each vehicle at its
position and yaw (`engine-world-wasm/src/placed_vehicles.rs`). Things to know:

- The vehicles stand on their own flat ground at the document's ground height (the World's
  ground plane is not a collider the coupling takes); with `ground.kind: "none"` they have
  none. Their tyre and ground friction are the vehicle solver's, not the ground's `friction`.
- Wheels roll on that ground only (the engine's `wheels_hit_bodies` is off by default): a car
  can push, hit and climb into boxes with its body, but its wheels do not ride up ramps made
  of objects.
- While playing, the viewport draws each vehicle from its nodes read back from the World
  every frame (the collision skin, deformed). The viewport's renderer runs on its own device,
  so the World's buffers cannot be drawn directly. In edit mode a vehicle is a stand-in of its
  true size (body, cabin, wheels) in its colour.
- Without the model's files Play and Step answer `unavailable` naming the folder and how to
  make it; editing, saving and the tools keep working.

Driving: the selected vehicle (else the first) is driven while the simulation plays. W/S or
↑/↓ throttle and brake (held at a standstill, the brake reverses), A/D or ←/→ steer, Space
handbrake; P pauses and plays (Space is the handbrake while driving), C toggles the follow
camera (on when Play starts). The drive HUD (bottom left) shows the vehicle, its speed in
km/h and the keys. Keys do nothing while a text field has focus.

## Tools

Every tool returns `{ ok: true, ... }` or `{ ok: false, error: { code, message, path? } }`
(codes `invalid`, `notFound`, `limit`, `unavailable`, `error`) and never throws. Input is
checked against the tool's schema by the tool; unknown fields are refused. Each tool's
description (units, defaults, limits, what comes back) is in `sandbox-tools.mjs` and on the
page's agent panel.

Read:
- `sandbox_get_scene`: summary (name, counts with vehicles, bounds, world, ground, camera); pages objects, joints or vehicles with `include`.
- `sandbox_get_objects`: full records for ids.
- `sandbox_find_objects`: ids matching a name, type, shape type or box region.
- `sandbox_list_generators`: the generators and their parameters.
- `sandbox_get_state`: simulation state and stats.
- `sandbox_read_bodies`: live poses and velocities from the GPU.
- `sandbox_get_history`: undo and redo labels.
- `sandbox_list_vehicle_models`: the models, their sizes and masses, the vehicle limit.
- `sandbox_get_vehicles`: vehicle records and their state (the edited pose, or live: centre
  of mass, velocity, speed, forward speed, yaw, the input).

Edit (each call is one undo step):
- `sandbox_add_objects`: add objects (thousands per call).
- `sandbox_update_objects`: one patch on many objects.
- `sandbox_transform_objects`: per-object positions and rotations.
- `sandbox_remove_objects`: remove objects and their joints.
- `sandbox_duplicate_objects`: copy objects with an offset.
- `sandbox_add_joints`: add joints between objects.
- `sandbox_remove_joints`: remove joints.
- `sandbox_generate`: run a generator at a point.
- `sandbox_set_world`: gravity and ground.
- `sandbox_clear_scene`: remove every object and joint.
- `sandbox_load_scene`: replace the scene with a whole document.
- `sandbox_apply_ops`: a list of raw document ops as one step.
- `sandbox_add_vehicles` (a batch), `sandbox_update_vehicles`, `sandbox_remove_vehicles`.
- `sandbox_undo`, `sandbox_redo`.

Run (answer `unavailable` with the reason where physics cannot run):
- `sandbox_play`, `sandbox_pause`, `sandbox_reset`.
- `sandbox_step`: exactly n steps of 1/60 s (at most 600), then the stats.
- `sandbox_drive_vehicle`: `{ id, throttle, brake, steer, handbrake, steps? }` sets the
  vehicle's input (held until changed or Reset) and, with `steps` (at most 600), advances
  exactly that many steps and returns the vehicle's state after them: a closed loop for an
  agent, independent of real time.

View:
- `sandbox_set_camera`, `sandbox_frame_objects`, `sandbox_select_objects` (objects and vehicles).
- `sandbox_screenshot`: the viewport as a PNG data URL.

## Driving it from an agent or a script

A browser with WebMCP exposes the tools on `document.modelContext`; elsewhere the page
installs the polyfill in a secure context (https or localhost). The agent panel's badge says
which ("WebMCP: native" or "WebMCP: polyfill").

```js
// WebMCP (the draft the page follows is noted in sandbox-agent.mjs)
const tools = await document.modelContext.getTools();
const gen = tools.find((t) => t.name === 'sandbox_generate');
await document.modelContext.executeTool(gen, { generator: 'wall', params: { columns: 8, rows: 5 }, at: [0, 0, 0] });

// The same tools without WebMCP (tests, the console, automation)
await window.sandbox.call('sandbox_add_objects', { objects: [{ shape: { type: 'sphere', radius: 0.5 }, position: [0, 4, 0] }] });
await window.sandbox.call('sandbox_step', { steps: 120 });

// Place a vehicle and drive it for two simulated seconds
await window.sandbox.call('sandbox_add_vehicles', { vehicles: [{ position: [0, 0, -12], yaw: 0 }] });
const { state } = await window.sandbox.call('sandbox_drive_vehicle', { id: 'v1', throttle: 1, steps: 120 });
```

Every call, from any path, appears in the agent panel's log (click a row for its input and
result). The panel's "Try" box runs a tool by name with JSON input through
`window.sandbox.call`. Automated checks wait for `window.__sandboxReady === true`
(`window.__sandboxError` holds the message when start-up failed).

## The editor

- Toolbar: Play/Pause, Step, Reset; Undo/Redo (tooltips name the step); New, Open (.json),
  Save (.json download), Examples; Move/Rotate gizmo; Frame; the scene name.
- Left: add a box, sphere or capsule at the camera target (resting on the ground or on what
  is already there), or a vehicle (on the ground at the camera target, facing away from the
  camera, moved clear of what stands there); the generator form; the outliner (vehicles,
  then objects; filter box; only visible rows exist, so 20,000 objects stay responsive).
- Right: the inspector (one object, or several at once; vehicles: name, model, position, yaw,
  colour, Drive, Duplicate, Delete; with nothing selected, gravity and ground), and the agent
  panel.
- The gizmo moves a selection holding a vehicle on the ground plane only and turns it about Y
  only; one drag is one undo step.
- Viewport: click selects, shift-click adds, drag orbits; the HUD shows state, steps, bodies,
  awake bodies and the last step's GPU time against the 8 ms budget.
- Keys: Delete, Ctrl/Cmd+Z, Shift+Ctrl/Cmd+Z, Ctrl/Cmd+D, W (move), E (rotate), F (frame),
  Space (play/pause), P (play/pause), Escape (clear selection); while playing with vehicles,
  the driving keys above.
- The document is autosaved to `localStorage`. `?scene=<name>` opens an example
  (`tower`, `wall-and-ball`, `chain`, `drive`); `?new` starts empty; a first visit opens the first example.

## Running it locally

The page needs `generated/three` and `generated/webmcp` (vendored from `node_modules`), and
for Play the World's wasm in `generated/world-wasm`:

```bash
cd engine/crates/engine-webgpu
npm ci && node vendor-three.mjs && node vendor-webmcp.mjs
# the wasm (optional: without it the editor works and Play says why not); vehicles also need
# the kernels part
RUBBLE_WEB_PROFILE=fast RUBBLE_WEB_PARTS="kernels world" bash ../../scripts/build-web.sh
# vehicles: the generated sedan, linked where the page loads it (gitignored)
(cd ../.. && cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- sedan --out "$PWD/out/gen/sedan_new")
mkdir -p __mods && ln -sfn "$PWD/../../out/gen/sedan_new" __mods/sedan_new
python3 -m http.server 8123     # then open http://localhost:8123/sandbox.html
```

The full site build (`engine/scripts/build-web.sh`) copies the page and `sandbox-scenes/`,
and its "site" part generates `__mods/sedan_new`, the vehicle model the page loads.
