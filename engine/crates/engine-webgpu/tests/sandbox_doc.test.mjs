// The sandbox's scene document (sandbox-doc.mjs): every op, all-or-nothing refusals, undo and
// redo, validation, limits, and each generator against its own definition (counts, no
// overlaps, determinism, joints naming existing objects).
//   node --test sandbox-doc.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SceneDoc, SandboxError, LIMITS, GENERATORS, generate, emptyScene, validateScene, objectMass,
  sceneBounds, objectAabb, MAX_UNDO,
} from '../sandbox-doc.mjs';

const box = (x = 0, y = 0.5, z = 0, extra = {}) => ({ shape: { type: 'box', half: [0.5, 0.5, 0.5] }, position: [x, y, z], ...extra });
const plain = (v) => JSON.parse(JSON.stringify(v));

/** Asserts `fn` throws a SandboxError with this code and path. */
function refuses(fn, code, path) {
  assert.throws(fn, (e) => {
    assert.ok(e instanceof SandboxError, `a SandboxError, got ${e}`);
    assert.equal(e.code, code, e.message);
    if (path !== undefined) assert.equal(e.path, path, e.message);
    return true;
  });
}

/** Strictly overlapping axis-aligned boxes (touching faces do not count). */
function overlaps(a, b, eps = 1e-9) {
  for (let i = 0; i < 3; i++) if (a.max[i] <= b.min[i] + eps || b.max[i] <= a.min[i] + eps) return false;
  return true;
}

/** No two objects' AABBs overlap and none is below the ground (sort-and-sweep along X). */
function assertNoOverlaps(objects, groundY = 0) {
  const boxes = objects.map((o) => objectAabb({ rotation: [0, 0, 0, 1], ...o })).map((b, i) => ({ ...b, i }));
  for (const b of boxes) assert.ok(b.min[1] >= groundY - 1e-9, `object ${b.i} is below the ground (${b.min[1]})`);
  boxes.sort((p, q) => p.min[0] - q.min[0]);
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length && boxes[j].min[0] < boxes[i].max[0]; j++) {
      assert.ok(!overlaps(boxes[i], boxes[j]), `objects ${boxes[i].i} and ${boxes[j].i} overlap`);
    }
  }
}

test('emptyScene and validateScene fill the contract defaults', () => {
  const s = validateScene({ objects: [{ shape: { type: 'sphere', radius: 1 } }] });
  assert.deepEqual(plain(s.world), { gravity: [0, -9.81, 0] });
  assert.deepEqual(plain(s.ground), { kind: 'plane', y: 0, friction: 0.6 });
  assert.deepEqual(plain(s.camera), { position: [12, 8, 12], target: [0, 1, 0] });
  const o = s.objects[0];
  assert.equal(o.id, 'o1'); assert.equal(o.name, 'sphere 1'); assert.equal(o.type, 'dynamic');
  assert.deepEqual(plain(o.rotation), [0, 0, 0, 1]); assert.equal(o.density, 1000);
  assert.equal(o.friction, 0.6); assert.equal(o.restitution, 0); assert.match(o.color, /^#[0-9a-f]{6}$/);
  assert.deepEqual(plain(emptyScene()), plain(validateScene(emptyScene())));
});

test('validation refuses with a code and the field path', () => {
  refuses(() => validateScene({ bogus: 1 }), 'invalid', 'bogus');
  refuses(() => validateScene({ version: 2 }), 'invalid', 'version');
  refuses(() => validateScene({ objects: [{ shape: { type: 'box', half: [1, NaN, 1] } }] }), 'invalid', 'objects[0].shape.half[1]');
  refuses(() => validateScene({ objects: [{ shape: { type: 'cone' } }] }), 'invalid', 'objects[0].shape.type');
  refuses(() => validateScene({ objects: [{ shape: { type: 'sphere', radius: 1, half: [1, 1, 1] } }] }), 'invalid', 'objects[0].shape.half');
  refuses(() => validateScene({ objects: [{ position: [0, 0, 0] }] }), 'invalid', 'objects[0].shape');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { density: 0 })] }), 'invalid', 'objects[0].density');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { restitution: 1.5 })] }), 'invalid', 'objects[0].restitution');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { rotation: [0, 0, 0, 0] })] }), 'invalid', 'objects[0].rotation');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { color: 'red' })] }), 'invalid', 'objects[0].color');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { position: [0, Infinity, 0] })] }), 'invalid', 'objects[0].position[1]');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { id: 'a' }), box(0, 0, 0, { id: 'a' })] }), 'invalid', 'objects[1].id');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { id: 'a' })], joints: [{ type: 'weld', a: 'a', b: 'zz' }] }), 'notFound', 'joints[0].b');
  refuses(() => validateScene({ objects: [box(0, 0, 0, { id: 'a' })], joints: [{ type: 'weld', a: 'a', b: 'a' }] }), 'invalid', 'joints[0].b');
  refuses(() => validateScene({ ground: { kind: 'plane', height: 1 } }), 'invalid', 'ground.height');
  refuses(() => validateScene('nope'), 'invalid', 'scene');
});

test('rotation is normalised on the way in', () => {
  const doc = new SceneDoc();
  const { ids } = doc.apply({ op: 'add', objects: [box(0, 0.5, 0, { rotation: [0, 0, 0, 2] })] });
  assert.deepEqual(plain(doc.object(ids[0]).rotation), [0, 0, 0, 1]);
});

test('add assigns ids and names, update / transform / remove / duplicate do what they say', () => {
  const doc = new SceneDoc();
  const seen = [];
  doc.subscribe((c) => seen.push(c));
  const { ids } = doc.apply({ op: 'add', objects: [box(0), box(2), { shape: { type: 'capsule', radius: 0.2, halfLen: 0.5 }, id: 'pole' }] });
  assert.deepEqual(ids, ['o1', 'o2', 'pole']);
  assert.equal(doc.object('o2').name, 'box 2');
  assert.deepEqual(seen.at(-1).added, ids);
  assert.equal(doc.revision, 1);

  assert.deepEqual(doc.apply({ op: 'update', ids: ['o1', 'o2'], patch: { color: '#FF0000', type: 'static' } }), { ids: ['o1', 'o2'] });
  assert.equal(doc.object('o1').color, '#ff0000'); assert.equal(doc.object('o2').type, 'static');
  assert.deepEqual(seen.at(-1).updated, ['o1', 'o2']);
  doc.apply({ op: 'update', ids: ['o1'], patch: { shape: { type: 'sphere', radius: 0.3 } } });
  assert.deepEqual(plain(doc.object('o1').shape), { type: 'sphere', radius: 0.3 });
  refuses(() => doc.apply({ op: 'update', ids: ['o1'], patch: { id: 'x' } }), 'invalid', 'patch.id');

  doc.apply({ op: 'transform', items: [{ id: 'o1', position: [5, 1, 0] }, { id: 'o2', rotation: [0, 1, 0, 1] }] });
  assert.deepEqual(plain(doc.object('o1').position), [5, 1, 0]);
  assert.ok(Math.abs(doc.object('o2').rotation[1] - Math.SQRT1_2) < 1e-12);

  const j = doc.apply({ op: 'addJoints', joints: [{ type: 'distance', a: 'o1', b: 'o2' }, { type: 'revolute', a: 'o2', b: 'pole', axis: [0, 2, 0] }] });
  assert.deepEqual(j.ids, ['j1', 'j2']);
  assert.ok(Math.abs(doc.joint('j1').length - Math.hypot(3, 0.5, 0)) < 1e-12);
  assert.deepEqual(plain(doc.joint('j2').axis), [0, 1, 0]);
  assert.deepEqual(plain(doc.joint('j1').anchor), [3.5, 0.75, 0]);
  assert.equal(doc.joint('j2').length, null);

  const dup = doc.apply({ op: 'duplicate', ids: ['o1', 'o2'], offset: [0, 0, 10] });
  assert.equal(dup.ids.length, 2);
  assert.deepEqual(plain(doc.object(dup.ids[0]).position), [5, 1, 10]);
  assert.equal(dup.joints.length, 1, 'the joint between the copied pair is copied');
  assert.deepEqual([doc.joint(dup.joints[0]).a, doc.joint(dup.joints[0]).b], dup.ids);

  const removed = doc.apply({ op: 'remove', ids: ['o2'] });
  assert.deepEqual(removed, { ids: ['o2'], joints: ['j1', 'j2'] });
  assert.equal(doc.object('o2'), undefined);
  assert.deepEqual(seen.at(-1).removed, ['o2']);
  assert.equal(seen.at(-1).joints, true);

  doc.apply({ op: 'removeJoints', ids: [dup.joints[0]] });
  assert.equal(doc.scene.joints.length, 0);
});

test('duplicate without an offset places copies clear of the originals', () => {
  const doc = new SceneDoc();
  const { ids } = doc.apply({ op: 'generate', generator: 'stack', params: { count: 3 } });
  const dup = doc.apply({ op: 'duplicate', ids });
  assertNoOverlaps(doc.scene.objects);
  assert.equal(dup.ids.length, 3);
});

test('generate, setWorld, setGround, setCamera, rename, clear, load', () => {
  const doc = new SceneDoc();
  const g = doc.apply({ op: 'generate', generator: 'chain', params: { links: 4 }, at: [10, 0, 0] });
  assert.equal(g.ids.length, 4); assert.equal(g.joints.length, 3);
  assert.ok(doc.scene.objects.every((o) => o.position[0] > 8), 'moved to `at`');
  doc.apply({ op: 'setWorld', patch: { gravity: [0, -1.62, 0] } });
  assert.deepEqual(plain(doc.scene.world.gravity), [0, -1.62, 0]);
  doc.apply({ op: 'setGround', patch: { y: -2 } });
  assert.deepEqual(plain(doc.scene.ground), { kind: 'plane', y: -2, friction: 0.6 });
  const s = doc.apply({ op: 'generate', generator: 'stack', params: { count: 1, size: 1 } });
  assert.equal(doc.object(s.ids[0]).position[1], -1.5, 'default `at` is on the ground');
  const undoDepth = doc.history.undo.length;
  doc.apply({ op: 'setCamera', camera: { target: [1, 2, 3] } });
  assert.deepEqual(plain(doc.scene.camera), { position: [12, 8, 12], target: [1, 2, 3] });
  assert.equal(doc.history.undo.length, undoDepth, 'a camera move is not an undo step');
  doc.apply({ op: 'rename', name: 'moon' });
  assert.equal(doc.scene.name, 'moon');
  let last;
  doc.subscribe((c) => { last = c; });
  doc.apply({ op: 'clear' });
  assert.equal(doc.scene.objects.length, 0); assert.equal(doc.scene.joints.length, 0);
  assert.equal(doc.scene.name, 'moon'); assert.equal(doc.scene.ground.y, -2);
  assert.equal(last.reset, true);
  doc.apply({ op: 'load', scene: { name: 'loaded', objects: [box(0, 0.5, 0, { id: 'o40' })] } });
  assert.equal(doc.scene.name, 'loaded'); assert.equal(doc.scene.ground.y, 0);
  assert.deepEqual(doc.apply({ op: 'add', objects: [box()] }).ids, ['o41'], 'ids continue after the loaded ones');
});

test('ids are never reused after a remove or an undo', () => {
  const doc = new SceneDoc();
  doc.apply({ op: 'add', objects: [box()] });
  doc.apply({ op: 'remove', ids: ['o1'] });
  assert.deepEqual(doc.apply({ op: 'add', objects: [box()] }).ids, ['o2']);
  doc.undo();
  assert.deepEqual(doc.apply({ op: 'add', objects: [box()] }).ids, ['o3']);
});

test('a refused op changes nothing (all or nothing), in apply and applyAll', () => {
  const doc = new SceneDoc();
  doc.apply({ op: 'add', objects: [box()] });
  const before = doc.scene, rev = doc.revision, hist = doc.history;
  let calls = 0;
  doc.subscribe(() => calls++);
  refuses(() => doc.apply({ op: 'add', objects: [box(), box(0, 0, 0, { shape: { type: 'box', half: [1, -1, 1] } })] }), 'invalid', 'objects[1].shape.half[1]');
  refuses(() => doc.apply({ op: 'update', ids: ['o1', 'nope'], patch: { name: 'x' } }), 'notFound', 'ids[1]');
  refuses(() => doc.apply({ op: 'transform', items: [{ id: 'o1', position: [1, 1, 1] }, { id: 'o1', position: [2, 2, 2] }] }), 'invalid', 'items[1].id');
  refuses(() => doc.apply({ op: 'remove', ids: [] }), 'invalid', 'ids');
  refuses(() => doc.apply({ op: 'explode' }), 'invalid', 'op');
  refuses(() => doc.apply({ op: 'clear', now: true }), 'invalid', 'now');
  refuses(() => doc.apply({ op: 'generate', generator: 'tower' }), 'invalid', 'generator');
  refuses(() => doc.apply({ op: 'generate', generator: 'stack', params: { count: 0 } }), 'invalid', 'params.count');
  refuses(() => doc.apply({ op: 'generate', generator: 'stack', params: { height: 3 } }), 'invalid', 'params.height');
  refuses(() => doc.apply({ op: 'addJoints', joints: [{ type: 'spherical', a: 'o1', b: 'o9' }] }), 'notFound', 'joints[0].b');
  refuses(() => doc.apply({ op: 'addJoints', joints: [{ type: 'weld', a: 'o1', b: 'o1' }] }), 'invalid', 'joints[0].b');
  refuses(() => doc.applyAll([{ op: 'rename', name: 'half done' }, { op: 'add', objects: [box()] }, { op: 'remove', ids: ['o77'] }]), 'notFound', 'ops[2].ids[0]');
  refuses(() => doc.applyAll([{ op: 'clear' }, { op: 'setWorld', patch: { gravity: [0, 0] } }]), 'invalid', 'ops[1].patch.gravity');
  assert.equal(doc.scene, before, 'the same scene object');
  assert.equal(doc.revision, rev);
  assert.deepEqual(doc.history, hist);
  assert.equal(calls, 0, 'no change was announced');
});

test('undo and redo round trip to deeply equal scenes', () => {
  const doc = new SceneDoc();
  const states = [doc.toJSON()];
  const ops = [
    { op: 'generate', generator: 'pyramid', params: { base: 4 } },
    { op: 'update', ids: ['o1', 'o3'], patch: { color: '#123456', friction: 0.2 } },
    { op: 'transform', items: [{ id: 'o2', position: [9, 9, 9] }] },
    { op: 'addJoints', joints: [{ type: 'weld', a: 'o1', b: 'o2' }] },
    { op: 'duplicate', ids: ['o1', 'o2'] },
    { op: 'remove', ids: ['o1'] },
    { op: 'setWorld', patch: { gravity: [1, -5, 0] } },
    { op: 'setGround', patch: { kind: 'none' } },
    { op: 'rename', name: 'r' },
    { op: 'clear' },
    { op: 'load', scene: { objects: [box()] } },
  ];
  for (const op of ops) { doc.apply(op); states.push(doc.toJSON()); }
  doc.applyAll([{ op: 'add', objects: [box(3)] }, { op: 'remove', ids: ['o1'] }], 'pair');
  states.push(doc.toJSON());
  assert.deepEqual(doc.history.undo.at(-1), 'pair');
  for (let i = states.length - 2; i >= 0; i--) { assert.equal(doc.undo(), true); assert.deepEqual(doc.toJSON(), states[i], `after undo to ${i}`); }
  assert.equal(doc.undo(), false);
  assert.equal(doc.canUndo, false);
  for (let i = 1; i < states.length; i++) { assert.equal(doc.redo(), true); assert.deepEqual(doc.toJSON(), states[i], `after redo to ${i}`); }
  assert.equal(doc.redo(), false);
  doc.undo();
  doc.apply({ op: 'rename', name: 'branch' });
  assert.equal(doc.canRedo, false, 'a new edit drops the redo stack');
});

test('undo announces the inverse change', () => {
  const doc = new SceneDoc();
  doc.apply({ op: 'add', objects: [box(), box(2)] });
  doc.apply({ op: 'remove', ids: ['o1'] });
  const seen = [];
  doc.subscribe((c) => seen.push(c));
  doc.undo();
  assert.deepEqual(seen[0].added, ['o1']);
  doc.undo();
  assert.deepEqual(seen[1].removed.sort(), ['o1', 'o2']);
  doc.redo();
  assert.deepEqual(seen[2].added.sort(), ['o1', 'o2']);
  assert.equal(seen[2].revision, doc.revision);
});

test('undo keeps the current camera and at most MAX_UNDO steps', () => {
  const doc = new SceneDoc();
  doc.apply({ op: 'add', objects: [box()] });
  doc.apply({ op: 'setCamera', camera: { position: [1, 1, 1] } });
  doc.undo();
  assert.deepEqual(plain(doc.scene.camera.position), [1, 1, 1]);
  for (let i = 0; i < MAX_UNDO + 20; i++) doc.apply({ op: 'rename', name: `n${i}` });
  assert.equal(doc.history.undo.length, MAX_UNDO);
});

test('the scene is shared structurally and frozen', () => {
  const doc = new SceneDoc();
  doc.apply({ op: 'generate', generator: 'grid', params: { nx: 50, nz: 50 } });
  const before = doc.scene;
  doc.apply({ op: 'update', ids: ['o7'], patch: { color: '#000000' } });
  const after = doc.scene;
  assert.notEqual(before.objects, after.objects);
  assert.equal(before.objects[0], after.objects[0], 'unchanged records are shared');
  assert.notEqual(before.objects[6], after.objects[6]);
  assert.throws(() => { after.objects[0].position[0] = 5; }, TypeError);
  assert.throws(() => { after.objects.push(after.objects[0]); }, TypeError);
  const json = doc.toJSON();
  json.objects[0].position[0] = 5;
  assert.equal(doc.scene.objects[0].position[0] !== 5, true, 'toJSON is a deep copy');
});

test('limits: objects, joints and ops per call', () => {
  const doc = new SceneDoc();
  const t0 = performance.now();
  const g = doc.apply({ op: 'generate', generator: 'grid', params: { nx: 200, nz: 100 } });
  assert.equal(g.ids.length, LIMITS.maxObjects);
  assert.ok(performance.now() - t0 < 2000, `20,000 objects in ${(performance.now() - t0).toFixed(0)} ms`);
  refuses(() => doc.apply({ op: 'add', objects: [box()] }), 'limit', 'objects');
  refuses(() => doc.apply({ op: 'duplicate', ids: ['o1'] }), 'limit');
  refuses(() => validateScene({ objects: new Array(LIMITS.maxObjects + 1).fill(box()) }), 'limit', 'objects');
  refuses(() => doc.apply({ op: 'generate', generator: 'grid', params: { nx: 200, ny: 200, nz: 200 } }), 'limit');
  refuses(() => doc.applyAll(new Array(LIMITS.maxOpsPerCall + 1).fill({ op: 'rename', name: 'x' })), 'limit', 'ops');
  const d2 = new SceneDoc();
  d2.apply({ op: 'generate', generator: 'chain', params: { links: 2000 } });
  d2.apply({ op: 'generate', generator: 'chain', params: { links: 2000 } });
  assert.equal(d2.scene.joints.length, 3998);
  refuses(() => d2.apply({ op: 'generate', generator: 'chain', params: { links: 4 } }), 'limit', 'params');
  refuses(() => d2.apply({ op: 'addJoints', joints: [{ type: 'weld', a: 'o1', b: 'o3' }, { type: 'weld', a: 'o1', b: 'o4' }, { type: 'weld', a: 'o1', b: 'o5' }] }), 'limit', 'joints');
});

test('objectMass and sceneBounds', () => {
  assert.equal(objectMass({ shape: { type: 'box', half: [0.5, 0.5, 0.5] }, density: 1000 }), 1000);
  assert.ok(Math.abs(objectMass({ shape: { type: 'sphere', radius: 1 }, density: 3 }) - 4 * Math.PI) < 1e-9);
  assert.ok(Math.abs(objectMass({ shape: { type: 'capsule', radius: 1, halfLen: 1 }, density: 3 }) - (6 * Math.PI + 4 * Math.PI)) < 1e-9);
  assert.equal(sceneBounds(emptyScene()), null);
  const s = 0.5 * Math.SQRT2;
  const b = sceneBounds({ objects: [
    { position: [0, 1, 0], rotation: [0, Math.sin(Math.PI / 8), 0, Math.cos(Math.PI / 8)], shape: { type: 'box', half: [0.5, 1, 0.5] } },
    { position: [5, 0, 0], rotation: [0, 0, -Math.SQRT1_2, Math.SQRT1_2], shape: { type: 'capsule', radius: 0.1, halfLen: 1 } },
  ] });
  const close = (a, e) => a.forEach((v, i) => assert.ok(Math.abs(v - e[i]) < 1e-9, `${a} vs ${e}`));
  close(b.min, [-s, -0.1, -s]);
  close(b.max, [6.1, 2, s]);
});

// ------------------------------------------------------------------ generators

for (const kind of Object.keys(GENERATORS)) {
  test(`generator ${kind}: definition, defaults, determinism, no overlaps`, () => {
    const def = GENERATORS[kind];
    assert.ok(def.title && def.description);
    for (const [name, p] of Object.entries(def.params)) {
      assert.ok(['integer', 'number', 'boolean', 'string'].includes(p.type), `${kind}.${name} type`);
      assert.ok(p.description, `${kind}.${name} description`);
      if (p.type === 'integer' || p.type === 'number') assert.ok(p.default >= p.minimum && p.default <= p.maximum, `${kind}.${name} default within range`);
      if (p.type === 'string') assert.ok(p.enum.includes(p.default));
    }
    const a = generate(kind, {});
    assert.deepEqual(a, generate(kind, {}), 'deterministic');
    assert.ok(a.objects.length > 0);
    assertNoOverlaps(a.objects);
    // A doc accepts the layout as is.
    const doc = new SceneDoc();
    const r = doc.apply({ op: 'generate', generator: kind });
    assert.equal(r.ids.length, a.objects.length);
    for (const j of doc.scene.joints) assert.ok(doc.object(j.a) && doc.object(j.b), 'joints name existing objects');
  });
}

test('generators make the counts their definitions promise', () => {
  assert.equal(generate('stack', { count: 7 }).objects.length, 7);
  assert.equal(generate('wall', { columns: 9, rows: 4 }).objects.length, 36);
  assert.equal(generate('pyramid', { base: 10 }).objects.length, 55);
  assert.equal(generate('grid', { nx: 3, ny: 4, nz: 5 }).objects.length, 60);
  assert.equal(generate('pile', { count: 321 }).objects.length, 321);
  const c = generate('chain', { links: 9 });
  assert.equal(c.objects.length, 9); assert.equal(c.joints.length, 8);
});

test('stack, wall, pyramid, grid rest on the ground with 1 mm gaps', () => {
  const s = generate('stack', { count: 3, size: 2 }).objects.map((o) => o.position[1]);
  assert.deepEqual(s, [1, 3.001, 5.002]);
  for (const kind of ['stack', 'wall', 'pyramid', 'grid']) {
    const objs = generate(kind, {}).objects;
    const lowest = Math.min(...objs.map((o) => objectAabb({ rotation: [0, 0, 0, 1], ...o }).min[1]));
    assert.ok(Math.abs(lowest) < 1e-12, `${kind} stands on y = 0 (${lowest})`);
  }
  for (const shape of ['box', 'sphere', 'capsule']) {
    const objs = generate('grid', { nx: 4, ny: 3, nz: 2, shape }).objects;
    assertNoOverlaps(objs);
    assert.ok(Math.abs(Math.min(...objs.map((o) => objectAabb({ rotation: [0, 0, 0, 1], ...o }).min[1]))) < 1e-12);
  }
  assertNoOverlaps(generate('wall', { stagger: false }).objects);
});

test('pile: seeded, varied, non-overlapping at scale', () => {
  const a = generate('pile', { count: 2000, seed: 7 });
  assert.deepEqual(a, generate('pile', { count: 2000, seed: 7 }));
  assert.notDeepEqual(a, generate('pile', { count: 2000, seed: 8 }));
  const kinds = new Set(a.objects.map((o) => o.shape.type));
  assert.deepEqual([...kinds].sort(), ['box', 'capsule', 'sphere']);
  assertNoOverlaps(a.objects);
  for (const shape of ['box', 'sphere', 'capsule']) assertNoOverlaps(generate('pile', { count: 500, shape, sizeVariation: 0 }).objects);
});

test('chain: first link static, joints between neighbours at their touching ends', () => {
  for (const shape of ['capsule', 'box']) {
    const c = generate('chain', { links: 5, shape, linkLength: 1, radius: 0.1, height: 3 });
    assert.equal(c.objects[0].type, 'static');
    assert.ok(c.objects.slice(1).every((o) => o.type === undefined), 'the rest are dynamic by default');
    c.joints.forEach((j, i) => {
      assert.equal(j.type, 'spherical');
      assert.deepEqual([j.a, j.b], [`#${i}`, `#${i + 1}`]);
      assert.ok(Math.abs(j.anchor[0] - (c.objects[i].position[0] + 0.5)) < 1e-12);
    });
    assertNoOverlaps(c.objects);
    const first = objectAabb(c.objects[0]), second = objectAabb(c.objects[1]);
    assert.ok(Math.abs(second.min[0] - first.max[0] - 0.001) < 1e-9, `${shape} links 1 mm apart`);
  }
  assert.throws(() => generate('chain', { linkLength: 0.1, radius: 0.08 }), (e) => e.code === 'invalid' && e.path === 'params.radius');
});

test('one generate call can make 10,000+ objects', () => {
  for (const [kind, params] of [['grid', { nx: 100, nz: 101 }], ['pile', { count: 12000 }], ['pyramid', { base: 150 }], ['wall', { columns: 200, rows: 60 }]]) {
    const doc = new SceneDoc();
    const r = doc.apply({ op: 'generate', generator: kind, params });
    assert.ok(r.ids.length >= 10000, `${kind}: ${r.ids.length}`);
  }
});

// ---------------------------------------------------------------- vehicles
import { VEHICLE_MODELS, vehicleAabb, wrapYaw } from '../sandbox-doc.mjs';
import { readFileSync } from 'node:fs';

test('vehicles: defaults, ids shared with objects, model sizes', () => {
  assert.deepEqual(emptyScene().vehicles, []);
  assert.deepEqual(validateScene({}).vehicles, []);
  const doc = new SceneDoc();
  doc.apply({ op: 'setGround', patch: { y: 0.5 } });
  const changes = [];
  doc.subscribe((c) => changes.push(c));
  const { ids } = doc.apply({ op: 'addVehicles', vehicles: [{}, { name: 'blue', position: [5, 0.5, 0], yaw: Math.PI / 2, color: '#0000ff' }] });
  assert.deepEqual(ids, ['v1', 'v2']);
  const v1 = doc.vehicle('v1');
  assert.deepEqual(plain(v1), { id: 'v1', name: 'sedan 1', model: 'sedan', position: [0, 0.5, 0], yaw: 0, color: v1.color });
  assert.match(v1.color, /^#[0-9a-f]{6}$/);
  assert.equal(doc.vehicle('v2').yaw, Math.PI / 2);
  assert.equal(changes.at(-1).vehicles, true);
  // One id space: an object cannot take a vehicle's id, nor a vehicle an object's.
  refuses(() => doc.apply({ op: 'add', objects: [box(0, 0.5, 0, { id: 'v1' })] }), 'invalid', 'objects[0].id');
  doc.apply({ op: 'add', objects: [box(0, 0.5, 9, { id: 'crate' })] });
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [{ id: 'crate' }] }), 'invalid', 'vehicles[0].id');
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [{ id: 'v1' }] }), 'invalid', 'vehicles[0].id');
  // The model's size is the real sedan's (548 nodes: 4.9 m long, 1.9 m wide, 1.4 m high).
  const m = VEHICLE_MODELS.sedan;
  assert.ok(m.size[0] > 4.5 && m.size[0] < 5.2 && m.size[2] > 1.7 && m.size[2] < 2.0 && m.size[1] > 1.3 && m.size[1] < 1.6, String(m.size));
  assert.ok(m.wheels.front - m.wheels.rear > 2.6 && m.wheels.front - m.wheels.rear < 3.0, 'wheelbase');
  const b = vehicleAabb(doc.vehicle('v2'));
  // Turned to face +X: its length runs along x.
  assert.ok(Math.abs(b.max[0] - b.min[0] - m.size[0]) < 1e-9 && Math.abs(b.max[2] - b.min[2] - m.size[2]) < 1e-9, JSON.stringify(b));
  assert.equal(b.min[1], 0.5);
  const all = sceneBounds(doc.scene);
  assert.ok(all.max[0] >= b.max[0] && all.min[1] <= 0.5, 'sceneBounds includes the vehicles');
});

test('vehicles: refusals name the code and path', () => {
  const doc = new SceneDoc();
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [] }), 'invalid', 'vehicles');
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [{ model: 'tank' }] }), 'invalid', 'vehicles[0].model');
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [{ position: [0, NaN, 0] }] }), 'invalid', 'vehicles[0].position[1]');
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [{}, { yaw: 'north' }] }), 'invalid', 'vehicles[1].yaw');
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [{ color: 'red' }] }), 'invalid', 'vehicles[0].color');
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: [{ wheels: 6 }] }), 'invalid', 'vehicles[0].wheels');
  assert.equal(doc.scene.vehicles.length, 0, 'all or nothing');
  doc.apply({ op: 'addVehicles', vehicles: [{}] });
  refuses(() => doc.apply({ op: 'updateVehicles', ids: ['v9'], patch: { yaw: 1 } }), 'notFound', 'ids[0]');
  refuses(() => doc.apply({ op: 'updateVehicles', ids: ['v1'], patch: { id: 'x' } }), 'invalid', 'patch.id');
  refuses(() => doc.apply({ op: 'removeVehicles', ids: ['v1', 'nope'] }), 'notFound', 'ids[1]');
  refuses(() => doc.applyAll([{ op: 'removeVehicles', ids: ['v1'] }, { op: 'updateVehicles', ids: ['v1'], patch: {} }]), 'notFound', 'ops[1].ids[0]');
  assert.equal(doc.scene.vehicles.length, 1, 'a refused batch changes nothing');
  refuses(() => validateScene({ vehicles: [{ id: 'a' }, { id: 'a' }] }), 'invalid', 'vehicles[1].id');
  refuses(() => validateScene({ objects: [box(0, 0.5, 0, { id: 'a' })], vehicles: [{ id: 'a' }] }), 'invalid', 'vehicles[0].id');
});

test('vehicles: update, yaw wrapping, remove, duplicate, clear, load, undo round trips', () => {
  const doc = new SceneDoc();
  const snaps = [plain(doc.scene)];
  const step = (op) => { const r = doc.apply(op); snaps.push(plain(doc.scene)); return r; };
  step({ op: 'addVehicles', vehicles: [{ position: [0, 0, 0] }] });
  step({ op: 'updateVehicles', ids: ['v1'], patch: { position: [2, 0, -3], yaw: 7, name: 'mine' } });
  const v = doc.vehicle('v1');
  assert.deepEqual(plain(v.position), [2, 0, -3]);
  assert.ok(Math.abs(v.yaw - wrapYaw(7)) < 1e-12 && v.yaw >= -Math.PI && v.yaw < Math.PI, String(v.yaw));
  assert.equal(v.name, 'mine');
  const dup = step({ op: 'duplicate', ids: ['v1'] });
  assert.deepEqual(dup.ids, []);
  assert.deepEqual(dup.vehicles, ['v2']);
  // Placed clear of the original along +X.
  const a = vehicleAabb(doc.vehicle('v1')), b = vehicleAabb(doc.vehicle('v2'));
  assert.ok(b.min[0] >= a.max[0], `${a.max[0]} <= ${b.min[0]}`);
  step({ op: 'add', objects: [box(0, 0.5, 20)] });
  const mixed = step({ op: 'duplicate', ids: ['o1', 'v1'], offset: [0, 0, 10] });
  assert.equal(mixed.ids.length, 1);
  assert.equal(mixed.vehicles.length, 1);
  step({ op: 'removeVehicles', ids: ['v1'] });
  assert.equal(doc.vehicle('v1'), undefined);
  step({ op: 'clear' });
  assert.deepEqual(doc.scene.vehicles, []);
  // Every step undoes to the scene before it and redoes to the scene after it.
  for (let i = snaps.length - 2; i >= 0; i--) { doc.undo(); assert.deepEqual(plain(doc.scene), snaps[i], `undo to ${i}`); }
  for (let i = 1; i < snaps.length; i++) { doc.redo(); assert.deepEqual(plain(doc.scene), snaps[i], `redo to ${i}`); }
  // load: vehicles round trip; new ids continue after the loaded ones.
  doc.apply({ op: 'load', scene: { vehicles: [{ id: 'v7' }, { position: [6, 0, 0] }] } });
  assert.deepEqual(doc.scene.vehicles.map((x) => x.id), ['v7', 'v8']);
  assert.deepEqual(doc.apply({ op: 'addVehicles', vehicles: [{ position: [0, 0, 9] }] }).ids, ['v9']);
  assert.deepEqual(validateScene(doc.toJSON()).vehicles, plain(doc.scene.vehicles));
});

test('vehicles: undo announces the change and the limit is loud', () => {
  const doc = new SceneDoc();
  const seen = [];
  doc.subscribe((c) => seen.push(c.vehicles));
  doc.apply({ op: 'addVehicles', vehicles: [{}] });
  doc.undo();
  doc.redo();
  assert.deepEqual(seen, [true, true, true]);
  assert.equal(LIMITS.maxVehicles, 32);
  const many = Array.from({ length: LIMITS.maxVehicles }, (_, i) => ({ position: [i * 6, 0, 0] }));
  refuses(() => doc.apply({ op: 'addVehicles', vehicles: many }), 'limit', 'vehicles');
  doc.apply({ op: 'addVehicles', vehicles: many.slice(1) });
  assert.equal(doc.scene.vehicles.length, LIMITS.maxVehicles);
  refuses(() => doc.apply({ op: 'duplicate', ids: ['v1'] }), 'limit');
  refuses(() => validateScene({ vehicles: [...many, {}] }), 'limit', 'vehicles');
});

test('the drive example validates and its vehicles stand clear of its objects', () => {
  const raw = JSON.parse(readFileSync(new URL('../sandbox-scenes/drive.json', import.meta.url), 'utf8'));
  const s = validateScene(raw);
  assert.ok(s.vehicles.length >= 1);
  const index = JSON.parse(readFileSync(new URL('../sandbox-scenes/index.json', import.meta.url), 'utf8'));
  assert.ok(index.examples.some((e) => e.name === 'drive'));
  for (const v of s.vehicles) {
    const b = vehicleAabb(v);
    for (const o of s.objects) assert.ok(!overlaps(b, objectAabb(o)), `${v.id} overlaps ${o.id}`);
  }
});
