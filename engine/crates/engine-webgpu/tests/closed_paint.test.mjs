import assert from 'node:assert/strict';
import test from 'node:test';
import { closedPaint, markClosedPaint } from '../closed-paint.mjs';

// A thin pressing with a split normal at every edge. Duplicate vertices
// model what reaches the renderer after material and normal processing.
const points = [[0,0,0], [1,0,0], [0,1,0], [0,0,0.0007]];
const sides = [[0,2,1], [0,1,3], [1,2,3], [2,0,3]];
function panel(faces = sides, offset = 0) {
  const positions = new Float32Array(faces.flatMap(face => face.flatMap(i => {
    const [x,y,z] = points[i];
    return [x + offset, y, z];
  })));
  const material = new Uint8Array(positions.length / 3);
  const indices = Uint32Array.from(material, (_, i) => i);
  return { positions, indices, material };
}

test('a closed painted pressing and a separate open sheet keep different back-face rules', () => {
  const solid = panel(), sheet = panel(sides.slice(0, 3), 2);
  const positions = Float32Array.of(...solid.positions, ...sheet.positions);
  const material = new Uint8Array(positions.length / 3);
  const mesh = { positions, indices: Uint32Array.from(material, (_, i) => i), material };
  const original = structuredClone(mesh);
  assert.deepEqual(closedPaint(mesh), new Uint8Array(21).fill(1, 0, 12));
  assert.deepEqual(mesh, original);
});

test('exact seams close, a micron gap, inconsistent winding or missing paint stays open', () => {
  const seam = panel();
  seam.positions[0] = -0;
  assert.ok(closedPaint(seam).every(Boolean));
  seam.positions[0] = 1e-6;
  const metal = panel();
  metal.material.fill(7, 3, 6);
  for (const mesh of [seam, metal, panel([[0,1,2], ...sides.slice(1)]),
    panel(sides.map(face => face.toReversed())), panel([[0,1,2], [2,1,0]])]) {
    assert.ok(!closedPaint(mesh).some(Boolean));
  }
});

test('classification follows each level of detail and handles shared indices', () => {
  const visual = { positions: Float32Array.from(points.flat()), indices: Uint32Array.from(sides.flat()), material: new Uint8Array(4) };
  const result = { visual, visualLod: panel(sides.slice(1)), visualFar: panel() };
  markClosedPaint(result);
  assert.deepEqual(visual.closedPaint, Uint8Array.of(1, 1, 1, 1));
  assert.equal(result.visualLod.closedPaint, undefined);
  assert.equal(result.visualFar.closedPaint.length, 12);
});
