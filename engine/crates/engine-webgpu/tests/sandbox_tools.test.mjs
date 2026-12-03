// The sandbox's tool list (sandbox-tools.mjs) and its WebMCP wiring (sandbox-agent.mjs), with
// small fakes for the physics (Sim) and the viewport (View).
//   node --test sandbox-tools.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { SceneDoc, LIMITS, SandboxError } from '../sandbox-doc.mjs';
import { createTools, checkSchema, TOOL_NAME_RE } from '../sandbox-tools.mjs';
import { installAgent } from '../sandbox-agent.mjs';

/** A Sim stand-in: `ok` decides availability; it counts what it was asked to do. */
function fakeSim(doc, { ok = true, reason = 'WebGPU is not available in this browser' } = {}) {
  return {
    state: 'edit', steps: 0, calls: [],
    async availability() { return ok ? { ok: true, reason: '' } : { ok: false, reason }; },
    async play() { this.calls.push('play'); this.state = 'playing'; },
    pause() { this.calls.push('pause'); this.state = 'paused'; },
    async step(n) { this.calls.push(`step ${n}`); this.steps += n; this.state = 'paused'; },
    reset() { this.calls.push('reset'); this.state = 'edit'; this.steps = 0; },
    stats() { return { state: this.state, steps: this.steps, bodies: doc.scene.objects.length, awake: 0, lastStepMs: 0, simulatedSeconds: this.steps / 60 }; },
    inputs: {},
    setVehicleInput(id, input) {
      if (!doc.vehicle(id)) throw new SandboxError('notFound', `no vehicle '${id}'`, 'id');
      this.calls.push(`input ${id}`);
      this.inputs[id] = { throttle: 0, brake: 0, steer: 0, handbrake: false, ...this.inputs[id], ...input };
      return { ...this.inputs[id] };
    },
    vehicleStates() {
      return doc.scene.vehicles.map((v) => ({ id: v.id, live: this.state !== 'edit', position: [v.position[0], 0.6, v.position[2] + this.steps * 0.1], velocity: [0, 0, 6], speed: 6, forwardSpeed: 6, yaw: v.yaw, forward: [0, 0, 1], step: this.steps, input: { ...(this.inputs[v.id] ?? {}) } }));
    },
    async readStates(ids) { return ids.map((id) => ({ id, position: doc.object(id).position, rotation: [0, 0, 0, 1], linearVelocity: [0, 0, 0], angularVelocity: [0, 0, 0], awake: true })); },
  };
}

function fakeView() {
  let camera = { position: [1, 2, 3], target: [0, 0, 0] };
  return {
    selection: [], framed: null,
    select(ids, { additive = false } = {}) { this.selection = additive ? [...new Set([...this.selection, ...ids])] : [...ids]; },
    frame(ids) { this.framed = ids ?? 'all'; },
    getCamera() { return camera; },
    setCamera(c) { camera = { ...camera, ...c }; },
    async screenshot() { return 'data:image/png;base64,AAAA'; },
  };
}

function setup(simOpts) {
  const doc = new SceneDoc();
  const sim = fakeSim(doc, simOpts);
  const view = fakeView();
  const tools = createTools({ doc, sim, view });
  const byName = Object.fromEntries(tools.map((t) => [t.name, t]));
  const call = (name, input) => byName[name].execute(input);
  return { doc, sim, view, tools, call };
}

const box = (x = 0) => ({ shape: { type: 'box', half: [0.5, 0.5, 0.5] }, position: [x, 0.5, 0] });

test('every tool has a valid name, title, description, annotations and object schema', () => {
  const { tools } = setup();
  const names = new Set();
  assert.ok(tools.length >= 20, `${tools.length} tools`);
  /** Walks a schema: every object node is closed (except free-form params / scene / ops). */
  const walk = (s, where) => {
    assert.ok(typeof s === 'object' && s, `${where}: schema`);
    if (s.type === 'object' && s.properties && Object.keys(s.properties).length && !['op'].every((k) => k in s.properties)) {
      assert.equal(s.additionalProperties, false, `${where}: closed object`);
      assert.ok(Array.isArray(s.required), `${where}: required list`);
      for (const r of s.required) assert.ok(r in s.properties, `${where}: required ${r} is a property`);
    }
    for (const [k, p] of Object.entries(s.properties ?? {})) walk(p, `${where}.${k}`);
    if (s.items) walk(s.items, `${where}[]`);
  };
  for (const t of tools) {
    assert.match(t.name, TOOL_NAME_RE);
    assert.ok(t.name.startsWith('sandbox_'), t.name);
    assert.ok(!names.has(t.name), `duplicate ${t.name}`);
    names.add(t.name);
    assert.ok(t.title.length > 0 && t.description.length > 40, `${t.name}: title and a real description`);
    assert.equal(typeof t.annotations.readOnlyHint, 'boolean');
    assert.equal(t.inputSchema.type, 'object');
    assert.equal(t.inputSchema.additionalProperties, false, `${t.name} refuses unknown fields`);
    assert.ok(Array.isArray(t.inputSchema.required));
    walk(t.inputSchema, t.name);
    assert.doesNotThrow(() => JSON.stringify(t.inputSchema));
  }
  for (const n of ['sandbox_get_scene', 'sandbox_get_objects', 'sandbox_find_objects', 'sandbox_list_generators', 'sandbox_get_state',
    'sandbox_read_bodies', 'sandbox_get_history', 'sandbox_add_objects', 'sandbox_update_objects', 'sandbox_transform_objects',
    'sandbox_remove_objects', 'sandbox_duplicate_objects', 'sandbox_add_joints', 'sandbox_remove_joints', 'sandbox_generate',
    'sandbox_set_world', 'sandbox_clear_scene', 'sandbox_load_scene', 'sandbox_apply_ops', 'sandbox_undo', 'sandbox_redo',
    'sandbox_play', 'sandbox_pause', 'sandbox_step', 'sandbox_reset', 'sandbox_set_camera', 'sandbox_frame_objects',
    'sandbox_select_objects', 'sandbox_screenshot']) assert.ok(names.has(n), `missing ${n}`);
});

test('bad input answers { ok: false, error: { code: "invalid" } } and never throws', async () => {
  const { tools, call, doc } = setup();
  const junk = [null, undefined, 42, 'x', [], { bogus: 1 }, { ids: 'o1' }, { objects: [{}] }, { steps: 0 }, { ids: [1] }];
  for (const t of tools) {
    for (const input of junk) {
      const r = await t.execute(input);
      assert.equal(typeof r.ok, 'boolean', `${t.name}(${JSON.stringify(input)})`);
      if (!r.ok) assert.ok(['invalid', 'notFound', 'unavailable', 'limit'].includes(r.error.code), `${t.name}: ${JSON.stringify(r)}`);
      assert.doesNotThrow(() => JSON.stringify(r));
    }
  }
  assert.deepEqual(await call('sandbox_add_objects', { objects: [box(), { shape: { type: 'box', half: [1, 1] } }] }),
    { ok: false, error: { code: 'invalid', message: 'must have at least 3 items', path: 'objects[1].shape.half' } });
  const r = await call('sandbox_add_objects', { objects: [{ shape: { type: 'box', half: [1, 1, 0] } }] });
  assert.equal(r.error.code, 'invalid'); assert.equal(r.error.path, 'objects[0].shape.half[2]');
  assert.equal((await call('sandbox_add_objects', { objects: [box()], extra: true })).error.path, 'extra');
  assert.equal((await call('sandbox_step', { steps: 601 })).error.code, 'invalid');
  assert.equal((await call('sandbox_get_scene', { limit: 501 })).error.code, 'invalid');
  assert.equal((await call('sandbox_remove_objects', { ids: ['o404'] })).error.code, 'notFound');
  assert.equal(doc.scene.objects.length, 0, 'nothing was added by a refused call');
});

test('checkSchema: types, required, enum, bounds, items, maxItems, additionalProperties', () => {
  const s = { type: 'object', properties: { a: { type: 'integer', minimum: 1, maximum: 3 }, b: { type: 'array', items: { type: 'string', enum: ['x'] }, maxItems: 2 }, c: { type: ['number', 'null'] } }, required: ['a'], additionalProperties: false };
  assert.equal(checkSchema(s, { a: 2, b: ['x'], c: null }), null);
  assert.equal(checkSchema(s, {}).path, 'a');
  assert.equal(checkSchema(s, { a: 1.5 }).path, 'a');
  assert.equal(checkSchema(s, { a: 4 }).message, 'must be at most 3');
  assert.equal(checkSchema(s, { a: 1, b: ['y'] }).path, 'b[0]');
  assert.equal(checkSchema(s, { a: 1, b: ['x', 'x', 'x'] }).path, 'b');
  assert.equal(checkSchema(s, { a: 1, c: Infinity }).path, 'c');
  assert.equal(checkSchema(s, { a: 1, d: 0 }).path, 'd');
});

test('edit tools: add, update, transform, duplicate, joints, generate, world, apply_ops, undo / redo', async () => {
  const { call, doc } = setup();
  const add = await call('sandbox_add_objects', { objects: [box(0), box(2), box(4)] });
  assert.deepEqual(add, { ok: true, ids: ['o1', 'o2', 'o3'], count: 3, revision: 1 });
  assert.equal((await call('sandbox_update_objects', { ids: ['o1'], patch: { name: 'base', type: 'static' } })).ok, true);
  assert.equal(doc.object('o1').name, 'base');
  assert.equal((await call('sandbox_transform_objects', { items: [{ id: 'o2', position: [2, 3, 0] }] })).ok, true);
  assert.deepEqual([...doc.object('o2').position], [2, 3, 0]);
  const dup = await call('sandbox_duplicate_objects', { ids: ['o3'], offset: [0, 0, 5] });
  assert.equal(dup.ids.length, 1);
  const j = await call('sandbox_add_joints', { joints: [{ type: 'revolute', a: 'o1', b: 'o2', anchor: [1, 1, 0], axis: [0, 0, 1] }] });
  assert.deepEqual(j.ids, ['j1']);
  assert.equal((await call('sandbox_remove_joints', { ids: ['j1'] })).ok, true);
  const g = await call('sandbox_generate', { generator: 'pyramid', params: { base: 3 }, at: [20, 0, 0] });
  assert.equal(g.count, 6);
  assert.equal((await call('sandbox_generate', { generator: 'pyramid', params: { bas: 3 } })).error.path, 'params.bas');
  const w = await call('sandbox_set_world', { gravity: [0, -3, 0], ground: { friction: 0.9 } });
  assert.deepEqual(w.world.gravity, [0, -3, 0]); assert.equal(w.ground.friction, 0.9);
  assert.equal(doc.history.undo.at(-1), 'set world');
  const ops = await call('sandbox_apply_ops', { ops: [{ op: 'rename', name: 'demo' }, { op: 'remove', ids: ['o2'] }], label: 'tidy' });
  assert.equal(ops.results.length, 2);
  const bad = await call('sandbox_apply_ops', { ops: [{ op: 'rename', name: 'no' }, { op: 'remove', ids: ['o2'] }] });
  assert.deepEqual(bad.error, { code: 'notFound', message: "no object 'o2'", path: 'ops[1].ids[0]' });
  assert.equal(doc.scene.name, 'demo', 'the refused batch changed nothing');
  const h = await call('sandbox_get_history', {});
  assert.equal(h.undo.at(-1), 'tidy');
  assert.equal((await call('sandbox_undo', {})).changed, true);
  assert.equal(doc.scene.name, 'Untitled');
  assert.equal((await call('sandbox_redo', {})).changed, true);
  assert.equal((await call('sandbox_redo', {})).changed, false);
  assert.equal((await call('sandbox_clear_scene', {})).ok, true);
  assert.equal(doc.scene.objects.length, 0);
  const load = await call('sandbox_load_scene', { scene: { name: 'x', objects: [box()] } });
  assert.deepEqual(load, { ok: true, name: 'x', objects: 1, joints: 0, vehicles: 0, revision: doc.revision });
  assert.equal((await call('sandbox_load_scene', { scene: { objects: [{ shape: { type: 'blob' } }] } })).error.path, 'scene.objects[0].shape.type');
});

test('read tools: summary, paging, records, find, generators, state, bodies', async () => {
  const { call } = setup();
  await call('sandbox_generate', { generator: 'grid', params: { nx: 10, nz: 10 } });
  await call('sandbox_add_objects', { objects: [{ name: 'Red ball', shape: { type: 'sphere', radius: 0.5 }, position: [50, 0.5, 0] }] });
  const s = await call('sandbox_get_scene', {});
  assert.equal(s.counts.objects, 101); assert.equal(s.counts.byShape.sphere, 1);
  assert.ok(s.bounds && s.dynamicMassKg > 0); assert.equal(s.objects, undefined);
  const page = await call('sandbox_get_scene', { include: 'objects', offset: 95, limit: 10 });
  assert.equal(page.objects.length, 6); assert.equal(page.total, 101);
  const recs = await call('sandbox_get_objects', { ids: ['o1', 'o999'] });
  assert.equal(recs.objects[0].id, 'o1'); assert.ok(recs.objects[0].massKg > 0); assert.deepEqual(recs.missing, ['o999']);
  assert.deepEqual((await call('sandbox_find_objects', { nameContains: 'red' })).ids, ['o101']);
  assert.equal((await call('sandbox_find_objects', { shape: 'box', limit: 5 })).truncated, true);
  assert.equal((await call('sandbox_find_objects', { region: { min: [49, 0, -1], max: [51, 1, 1] } })).total, 1);
  assert.deepEqual(Object.keys((await call('sandbox_list_generators', {})).generators).sort(), ['chain', 'grid', 'pile', 'pyramid', 'stack', 'wall']);
  const st = await call('sandbox_get_state', {});
  assert.equal(st.state, 'edit'); assert.equal(st.physics.ok, true);
  const b = await call('sandbox_read_bodies', { ids: ['o101'] });
  assert.deepEqual(b.bodies[0].position, [50, 0.5, 0]);
  assert.equal((await call('sandbox_read_bodies', { ids: ['nope'] })).error.code, 'notFound');
});

test('one call adds 10,000 objects quickly', async () => {
  const { call, doc } = setup();
  const objects = Array.from({ length: 10000 }, (_, i) => ({ shape: { type: 'box', half: [0.2, 0.2, 0.2] }, position: [(i % 100) * 0.5, 0.2, Math.floor(i / 100) * 0.5] }));
  const t0 = performance.now();
  const r = await call('sandbox_add_objects', { objects });
  const ms = performance.now() - t0;
  assert.equal(r.ok, true); assert.equal(r.count, 10000); assert.equal(doc.scene.objects.length, 10000);
  assert.ok(ms < 1500, `10,000 objects in ${ms.toFixed(0)} ms`);
  const over = await call('sandbox_add_objects', { objects: objects.concat(objects).slice(0, LIMITS.maxObjects - 9999) });
  assert.equal(over.error.code, 'limit');
});

test('run tools drive the sim; unavailable physics answers code "unavailable" with the reason', async () => {
  const { call, sim } = setup();
  assert.equal((await call('sandbox_play', {})).state, 'playing');
  assert.equal((await call('sandbox_pause', {})).state, 'paused');
  const st = await call('sandbox_step', { steps: 30 });
  assert.equal(st.stats.steps, 30);
  assert.equal((await call('sandbox_step', {})).stats.steps, 31, 'one step by default');
  assert.equal((await call('sandbox_reset', {})).state, 'edit');
  assert.deepEqual(sim.calls, ['play', 'pause', 'step 30', 'step 1', 'reset']);

  const off = setup({ ok: false, reason: 'WebGPU is not available in this browser' });
  for (const name of ['sandbox_play', 'sandbox_pause', 'sandbox_step', 'sandbox_reset']) {
    assert.deepEqual(await off.call(name, {}), { ok: false, error: { code: 'unavailable', message: 'WebGPU is not available in this browser' } });
  }
  assert.deepEqual(off.sim.calls, []);
  assert.equal((await off.call('sandbox_add_objects', { objects: [box()] })).ok, true, 'editing still works');
  assert.equal((await off.call('sandbox_get_state', {})).physics.ok, false);
});

test('a sim that throws is reported, not thrown', async () => {
  const { call, sim } = setup();
  sim.play = async () => { throw new Error('device lost'); };
  assert.deepEqual(await call('sandbox_play', {}), { ok: false, error: { code: 'error', message: 'device lost' } });
});

test('view tools: camera, frame, select, screenshot; no viewport answers unavailable', async () => {
  const { call, doc, view } = setup();
  await call('sandbox_add_objects', { objects: [box(), box(3)] });
  const cam = await call('sandbox_set_camera', { position: [5, 5, 5] });
  assert.deepEqual(cam.camera.position, [5, 5, 5]); assert.deepEqual(doc.scene.camera.position, [5, 5, 5]);
  assert.equal(doc.canUndo && doc.history.undo.length, 1, 'not an undo step');
  assert.equal((await call('sandbox_frame_objects', { ids: ['o2'] })).ok, true); assert.deepEqual(view.framed, ['o2']);
  assert.equal((await call('sandbox_frame_objects', {})).ok, true); assert.equal(view.framed, 'all');
  assert.deepEqual((await call('sandbox_select_objects', { ids: ['o1'] })).selection, ['o1']);
  assert.deepEqual((await call('sandbox_select_objects', { ids: ['o2'], additive: true })).selection, ['o1', 'o2']);
  assert.equal((await call('sandbox_select_objects', { ids: ['zz'] })).error.code, 'notFound');
  assert.match((await call('sandbox_screenshot', {})).dataUrl, /^data:image\/png;base64,/);
  const tools = createTools({ doc, sim: fakeSim(doc), view: null });
  const shot = await tools.find((t) => t.name === 'sandbox_screenshot').execute({});
  assert.equal(shot.error.code, 'unavailable');
});

test('installAgent: window.sandbox, onCall from every path, WebMCP registration with a fake modelContext', async () => {
  const g = globalThis;
  const saved = { document: g.document, sandbox: g.sandbox, isSecureContext: g.isSecureContext };
  try {
    // No document (as in node): nothing to register with, window.sandbox still works.
    delete g.document;
    const a = setup();
    const log = [];
    const res = await installAgent(a.tools, { onCall: (c) => log.push(c) });
    assert.deepEqual({ native: res.native, registered: res.registered, mode: res.mode }, { native: false, registered: 0, mode: 'none' });
    assert.equal(g.sandbox.tools, a.tools);
    assert.deepEqual(g.sandbox.webmcp, { native: false, registered: 0, mode: 'none' });
    assert.equal((await g.sandbox.call('sandbox_add_objects', { objects: [box()] })).ok, true);
    assert.equal((await g.sandbox.call('no_such_tool', {})).error.code, 'notFound');
    await a.tools.find((t) => t.name === 'sandbox_get_scene').execute({});
    assert.deepEqual(log.map((c) => [c.name, c.via, c.result.ok]), [['sandbox_add_objects', 'script', true], ['sandbox_get_scene', 'page', true]]);
    assert.ok(log.every((c) => typeof c.ms === 'number' && typeof c.at === 'number'));

    // A native-looking document.modelContext: tools are registered with the draft's fields and
    // an execute that takes (input, { signal }) and returns the plain result object.
    const registered = new Map();
    let aborted = 0;
    g.document = { modelContext: {
      async registerTool(tool, { signal }) {
        if (registered.has(tool.name)) throw new Error('duplicate');
        registered.set(tool.name, tool);
        signal.addEventListener('abort', () => { aborted++; registered.delete(tool.name); });
      },
    } };
    const b = setup();
    const log2 = [];
    const res2 = await installAgent(b.tools, { onCall: (c) => log2.push(c) });
    assert.equal(res2.native, true); assert.equal(res2.mode, 'native'); assert.equal(res2.registered, b.tools.length);
    const add = registered.get('sandbox_add_objects');
    assert.deepEqual(Object.keys(add).sort(), ['annotations', 'description', 'execute', 'inputSchema', 'name', 'title']);
    const out = await add.execute({ objects: [box()] }, { signal: new AbortController().signal });
    assert.equal(out.ok, true);
    assert.doesNotThrow(() => JSON.parse(JSON.stringify(out)));
    assert.equal(log2.at(-1).via, 'webmcp');
    assert.equal((await registered.get('sandbox_get_scene').execute(undefined, {})).ok, true, 'absent input is {}');
    res2.unregister();
    assert.equal(aborted, b.tools.length); assert.equal(registered.size, 0);
  } finally {
    for (const [k, v] of Object.entries(saved)) { if (v === undefined) delete g[k]; else g[k] = v; }
  }
});

// ---------------------------------------------------------------- vehicles
test('vehicle tools: list models, add (batch), update, remove, get; get_scene and apply_ops know vehicles', async () => {
  const { doc, call } = setup();
  const models = await call('sandbox_list_vehicle_models', {});
  assert.equal(models.ok, true);
  assert.deepEqual(models.models.map((m) => m.name), ['sedan']);
  assert.equal(models.limit, LIMITS.maxVehicles);
  assert.equal(models.models[0].size.length, 3);
  const add = await call('sandbox_add_vehicles', { vehicles: [{}, { name: 'b', position: [6, 0, 0], yaw: 1 }] });
  assert.deepEqual({ ok: add.ok, ids: add.ids, count: add.count }, { ok: true, ids: ['v1', 'v2'], count: 2 });
  assert.equal(typeof add.revision, 'number');
  const upd = await call('sandbox_update_vehicles', { ids: ['v2'], patch: { yaw: 0.5, color: '#112233' } });
  assert.equal(upd.ok, true);
  assert.equal(doc.vehicle('v2').color, '#112233');
  const got = await call('sandbox_get_vehicles', {});
  assert.equal(got.state, 'edit');
  assert.deepEqual(got.vehicles.map((v) => v.id), ['v1', 'v2']);
  assert.ok(got.vehicles[0].massKg > 1000 && got.vehicles[0].size[0] > 4);
  assert.equal(got.vehicles[1].state.yaw, 0.5);
  assert.deepEqual((await call('sandbox_get_vehicles', { ids: ['v2', 'zz'] })).missing, ['zz']);
  const sum = await call('sandbox_get_scene', {});
  assert.equal(sum.counts.vehicles, 2);
  assert.deepEqual(sum.counts.vehiclesByModel, { sedan: 2 });
  assert.ok(sum.bounds.max[0] > 6, 'bounds include vehicles');
  const page = await call('sandbox_get_scene', { include: 'vehicles' });
  assert.equal(page.total ?? page.vehicles?.length ?? page.items?.length, 2, JSON.stringify(Object.keys(page)));
  const ops = await call('sandbox_apply_ops', { ops: [
    { op: 'addVehicles', vehicles: [{ position: [0, 0, 12] }] },
    { op: 'updateVehicles', ids: ['v3'], patch: { yaw: -1 } },
    { op: 'removeVehicles', ids: ['v1'] },
  ] });
  assert.equal(ops.ok, true, JSON.stringify(ops));
  assert.deepEqual(doc.scene.vehicles.map((v) => v.id), ['v2', 'v3']);
  assert.equal((await call('sandbox_remove_vehicles', { ids: ['v2'] })).ok, true);
  await call('sandbox_undo', {});
  assert.ok(doc.vehicle('v2'));
  // select and frame take vehicle ids.
  assert.deepEqual((await call('sandbox_select_objects', { ids: ['v2'] })).selection, ['v2']);
  assert.equal((await call('sandbox_frame_objects', { ids: ['v3'] })).ok, true);
});

test('vehicle tools refuse bad input with a code and path, and the limit loudly', async () => {
  const { call } = setup();
  const bad = async (name, input, code, path) => {
    const r = await call(name, input);
    assert.equal(r.ok, false, `${name} ${JSON.stringify(input)}`);
    assert.equal(r.error.code, code, JSON.stringify(r));
    if (path !== undefined) assert.equal(r.error.path, path, JSON.stringify(r));
  };
  await bad('sandbox_add_vehicles', {}, 'invalid', 'vehicles');
  await bad('sandbox_add_vehicles', { vehicles: [] }, 'invalid', 'vehicles');
  await bad('sandbox_add_vehicles', { vehicles: [{ model: 'bus' }] }, 'invalid', 'vehicles[0].model');
  await bad('sandbox_add_vehicles', { vehicles: [{ seats: 4 }] }, 'invalid', 'vehicles[0].seats');
  await bad('sandbox_add_vehicles', { vehicles: [{ yaw: '1' }] }, 'invalid', 'vehicles[0].yaw');
  await bad('sandbox_update_vehicles', { ids: ['v1'], patch: {} }, 'notFound', 'ids[0]');
  await bad('sandbox_remove_vehicles', { ids: ['nope'] }, 'notFound', 'ids[0]');
  await bad('sandbox_drive_vehicle', { id: 'nope' }, 'notFound', 'id');
  const full = Array.from({ length: LIMITS.maxVehicles }, (_, i) => ({ position: [i * 6, 0, 0] }));
  assert.equal((await call('sandbox_add_vehicles', { vehicles: full })).ok, true);
  await bad('sandbox_add_vehicles', { vehicles: [{}] }, 'limit', 'vehicles');
  await bad('sandbox_drive_vehicle', { id: 'v1', throttle: 2 }, 'invalid', 'throttle');
  await bad('sandbox_drive_vehicle', { id: 'v1', steer: -1.5 }, 'invalid', 'steer');
  await bad('sandbox_drive_vehicle', { id: 'v1', steps: 601 }, 'invalid', 'steps');
  await bad('sandbox_drive_vehicle', { id: 'v1', gear: 2 }, 'invalid', 'gear');
});

test('sandbox_drive_vehicle passes the input, advances the steps and returns the state', async () => {
  const { sim, call } = setup();
  await call('sandbox_add_vehicles', { vehicles: [{}] });
  const r = await call('sandbox_drive_vehicle', { id: 'v1', throttle: 0.8, steer: -0.25, steps: 120 });
  assert.equal(r.ok, true, JSON.stringify(r));
  assert.deepEqual(r.input, { throttle: 0.8, brake: 0, steer: -0.25, handbrake: false });
  assert.deepEqual(sim.calls, ['input v1', 'step 120']);
  assert.equal(sim.steps, 120);
  assert.equal(r.state.step, 120);
  assert.equal(r.state.live, true);
  assert.equal(r.sim.state, 'paused');
  // Without steps: the input only (held), no step.
  const r2 = await call('sandbox_drive_vehicle', { id: 'v1', brake: 1 });
  assert.deepEqual(r2.input, { throttle: 0.8, brake: 1, steer: -0.25, handbrake: false });
  assert.equal(sim.steps, 120);
});

test('vehicle physics unavailable: drive answers code "unavailable"; editing still works', async () => {
  const off = setup({ ok: false });
  assert.equal((await off.call('sandbox_add_vehicles', { vehicles: [{}] })).ok, true);
  assert.deepEqual(await off.call('sandbox_drive_vehicle', { id: 'v1', throttle: 1, steps: 10 }),
    { ok: false, error: { code: 'unavailable', message: 'WebGPU is not available in this browser' } });
  // The model's files missing: the Sim's build refuses with "unavailable", passed through as is.
  const { sim, call } = setup();
  sim.step = async () => { throw new SandboxError('unavailable', "the vehicle model 'sedan' is not served here"); };
  await call('sandbox_add_vehicles', { vehicles: [{}] });
  const r = await call('sandbox_drive_vehicle', { id: 'v1', throttle: 1, steps: 10 });
  assert.equal(r.ok, false);
  assert.equal(r.error.code, 'unavailable');
  assert.match(r.error.message, /not served/);
});

test('the vehicle model loader: physics files only, missing files answer "unavailable"; input checks', async () => {
  const { loadVehicleModel, checkInput, NO_INPUT, fleetSpec, MODEL_FILES } = await import('../sandbox-vehicles.mjs');
  const real = globalThis.fetch;
  const asked = [];
  try {
    globalThis.fetch = async (url) => { asked.push(String(url)); return { ok: false, status: 404 }; };
    await assert.rejects(loadVehicleModel('sedan'), (e) => e.code === 'unavailable' && /files\.json answered 404/.test(e.message) && /build-web\.sh/.test(e.message));
    const files = { 'files.json': JSON.stringify(['sedan/a.jbeam', 'sedan/b.jbeam', 'sedan/sedan.pc', 'sedan/sedan.glb', 'sedan/sedan.rskin']), 'sedan/a.jbeam': 'A', 'sedan/b.jbeam': 'B', 'sedan/sedan.pc': 'PC' };
    asked.length = 0;
    globalThis.fetch = async (url) => {
      asked.push(String(url));
      const f = String(url).slice(MODEL_FILES.sedan.base.length + 1);
      return f in files ? { ok: true, status: 200, json: async () => JSON.parse(files[f]), text: async () => files[f] } : { ok: false, status: 404 };
    };
    const m = await loadVehicleModel('sedan');
    assert.deepEqual(m, { jbeam: [['sedan/a.jbeam', 'A'], ['sedan/b.jbeam', 'B']], pc: 'PC' });
    assert.ok(!asked.some((u) => /\.(glb|rskin)$/.test(u)), 'the render model is never fetched');
    await assert.rejects(loadVehicleModel('bus'), (e) => e.code === 'unavailable');
  } finally {
    globalThis.fetch = real;
  }
  assert.deepEqual(checkInput({ throttle: 1 }, NO_INPUT()), { throttle: 1, brake: 0, steer: 0, handbrake: false });
  assert.throws(() => checkInput({ throttle: 1.5 }, NO_INPUT()), (e) => e.code === 'invalid' && e.path === 'throttle');
  assert.throws(() => checkInput({ handbrake: 1 }, NO_INPUT()), (e) => e.code === 'invalid' && e.path === 'handbrake');
  assert.throws(() => checkInput({ clutch: 1 }, NO_INPUT()), (e) => e.code === 'invalid' && e.path === 'clutch');
  const spec = fleetSpec([{ id: 'v1', name: 'a', model: 'sedan', position: [1, 0, 2], yaw: 0.5, color: '#ffffff' }], new Map([['sedan', { jbeam: [], pc: 'PC' }]]), { kind: 'plane', y: 0 }, 55);
  assert.deepEqual(spec.vehicles, [{ model: 0, at: [1, 0, 2], yaw: 0.5 }]);
  assert.equal(spec.ground, 0);
  assert.equal(spec.shapes, 128);
  assert.equal(fleetSpec([], new Map(), { kind: 'none', y: 0 }, 0).ground, null);
});
