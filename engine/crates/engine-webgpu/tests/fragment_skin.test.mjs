import { inspectDamage } from '../vehicle-lab-damage.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { fractureTables, loadSheet, sheetGraph, sheetBinds, sheetOverlap } from '../fragment-skin.mjs';

function fixture() {
  const v = {
    nodeCount: 4,
    nodeRest: [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0.1],
    // Order differs from input. The zero-rest entry is not a structural beam.
    nodeBeamStart: [0, 3, 7, 9, 10],
    nodeBeamList: new Uint32Array([1, 2, 4, 0, 2, 3, 4, 0, 1, 3]),
    beamRest0: [Math.SQRT2, 1, 1, 0.1, 0],
    vertexCount: 4,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 4, 5, 6]),
    wtStart: [0, 1, 3, 4, 4],
    wtNode16: [0, 1, 3, 2],
    wtQ: [8192, 0, 0, 8192, 0, 0, 0, 1, 1, 8192, 0, 0],
    wtGrid: [1 / 8192, 1 / 512],
  };
  const part = {
    nodes: [[], ['a', 0, 0, 0], ['b', 1, 0, 0], ['c', 0, 0, 1], ['d', 1, -0.1, 0]],
    beams: [[], ['a', 'b'], ['a', 'c'], ['c', 'b'], ['b', 'd'], ['d', 'frame']],
    triangles: [[], ['c', 'a', 'b']],
  };
  return { v, part };
}

test('graph locates structural edges in solver order and anchors off-sheet nodes by rest distance', () => {
  const { v, part } = fixture();
  const g = sheetGraph(v, part);
  assert.equal(g.words[3], 2);
  assert.deepEqual(g.links, [
    [0, 1, 2],
    [0, 2, 1],
    [1, 2, 0],
    [1, 3, 3],
  ]);
  assert.deepEqual([...g.words.slice(8, 12)], [0, 1, 2, 1]);
  assert.deepEqual([...g.words.slice(-6)], [2, 0, 1, 1, 2, 0]);
  v.nodeRest[9] = 0;
  v.nodeRest[11] = 0;
  assert.throws(() => sheetGraph(v, part), /Ambiguous/);
});

test('reject missing, duplicate and oversized topology before dispatch', () => {
  const { v, part } = fixture();
  assert.throws(() => loadSheet({ files: [['folder/demo.jbeam', JSON.stringify({ demo: part })]] }, 'demo'), /rupture/);
  assert.throws(() => sheetGraph(v, { ...part, nodes: Array(34).fill([]) }), /3–32/);
  assert.throws(() => sheetGraph(v, { ...part, beams: part.beams.slice(0, 4) }), /links differ/);
  const repeated = part.beams.slice();
  repeated[2] = ['b', 'a'];
  assert.throws(() => sheetGraph(v, { ...part, beams: repeated }), /links differ/);
  v.beamRest0[4] = 1;
  assert.throws(() => sheetGraph(v, part), /Parallel/);
});

test('an isolated brace cannot silently start as part of the sheet', () => {
  const { v, part } = fixture();
  v.beamRest0[3] = 0;
  part.beams.splice(4, 1);
  assert.throws(() => sheetGraph(v, part), /Disconnected/);
});

test('both lists map to original vertices, including zero position votes with texture gradients', () => {
  const { v, part } = fixture();
  const g = sheetGraph(v, part);
  const meshes = [v.positions.slice(0, 9)];
  const t = sheetBinds(v, meshes, g.ids, [1, 2, 0], [2, 0, 1]);
  assert.deepEqual([...t.slice(0, 4)], [3, 1, 2, 24]);
  assert.deepEqual([...t.slice(24)], [0, 1, 2, 0, 0, 2, 0, 1]);
  assert.equal(t[10], 2);
  assert.equal(t[20], 3);
  assert.equal(t[21], 0);
  assert.throws(() => sheetBinds(v, meshes, g.ids, [0, 1, 3], []), /boundary/);
  v.wtNode16[2] = 5;
  assert.throws(() => sheetBinds(v, meshes, g.ids, [0, 1, 2], []), /Foreign/);
});

test('recorded damage uses the exact sheet links, including single-sided local failures', () => {
  const { v, part } = fixture();
  v.unitKind = []; v.unit = Array(v.vertexCount).fill(0xffffffff);
  v.sheetFracture = { part };
  const beams = new Float32Array(40);
  beams[8 * 2 + 6] = 1;
  const read = () => inspectDamage(v, [], new Uint32Array(v.vertexCount * 8), beams).sheet;
  assert.deepEqual(read().broken, [['a', 'b', 2]]);
  assert.deepEqual(read().unsupported, [['c', 'a', 'b']]);
  beams.fill(0);
  beams[8 * 3 + 6] = 1;
  assert.deepEqual(read().unsupported, []);
});

test('a breakable clip alone does not make a cover a fracturing sheet', () => {
  const { part } = fixture();
  part.beams.at(-1).push({ rubbleBreakAtExpansion: true });
  const mod = { files: [['kit/cover.jbeam', JSON.stringify({ cover: part })]] };
  assert.equal(loadSheet(mod, 'cover', true), null);
  assert.throws(() => loadSheet(mod, 'cover'), /rupture/);
});

test('two panels address their own beam, vertex and draw ranges', () => {
  const { v, part } = fixture();
  // Add a three-node second sheet, far from the first. Both orderings
  // deliberately disagree so an absolute index cannot be reused.
  const panel = {
    nodes: [[], ['x', 2, 0, 0], ['y', 3, 0, 0], ['z', 2, 0, 1]],
    beams: [[], ['x', 'y'], ['x', 'z'], ['y', 'z']],
    triangles: [[], ['x', 'y', 'z']],
  };
  const second = Float32Array.of(2, 0, 0, 3, 0, 0, 2, 1, 0);
  v.nodeCount += 3;
  v.nodeRest.push(...second);
  v.nodeBeamStart.push(12, 14, 16);
  v.nodeBeamList = Uint32Array.of(...v.nodeBeamList, 5, 6, 5, 7, 6, 7);
  v.beamRest0.push(1, 1, Math.SQRT2);
  v.vertexCount += 3;
  v.positions = Float32Array.of(...v.positions, ...second);
  v.wtStart.push(5, 6, 7);
  v.wtNode16.push(4, 5, 6);
  v.wtQ.push(8192, 0, 0, 8192, 0, 0, 8192, 0, 0);
  v.sheetFracture = { part, meshes: [v.positions.slice(0, 9)], additional: { cover: { part: panel, meshes: [second] } } };
  const ordered = [1, 2, 0, 4, 5, 6], floor = [6, 5, 4, 2, 0, 1];
  const [hood, cover] = fractureTables(v, ordered, floor);
  assert.deepEqual(cover.graph.ids, [4, 5, 6]);
  assert.deepEqual([...hood.table.slice(-8)], [0, 1, 2, 0, 3, 2, 0, 1]);
  assert.deepEqual([...cover.table.slice(-8)], [3, 0, 1, 2, 0, 2, 1, 0]);
  const beams = new Float32Array(8 * 8);
  beams[8 * 6 + 6] = 1;
  v.unitKind = [];
  v.unit = Array(v.vertexCount).fill(0xffffffff);
  const damage = inspectDamage(v, [], new Uint32Array(v.vertexCount * 8), beams).sheet;
  assert.deepEqual(damage.broken, []);
  assert.deepEqual(damage.additional.cover.broken, [['x', 'z', 6]]);
  v.sheetFracture.additional.cover.part = part;
  assert.throws(() => fractureTables(v, ordered, floor), /Multiple sheets/);
});

test('a point at a tear is no longer a full seam on an edge-connected sheet', () => {
  const faces = [[0, 1, 2], [2, 3, 4], [1, 2, 3]];
  assert.equal(sheetOverlap(faces), 2);
  assert.equal(sheetOverlap(faces.slice(0, 2)), 1, 'preserve point joints present at rest');
});
