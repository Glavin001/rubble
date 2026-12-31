import test from 'node:test';
import assert from 'node:assert/strict';
import { locateSheet, sheetTable, sheetPositions, sheetPrimitives } from '../panel-detail.mjs';

function sheetFixture() {
  // One unrelated triangle precedes two 7x7 grids with opposite winding.
  const positions = [1, 2, 3, 4, 5, 6, 7, 8, 9], normals = Array(9).fill(0), tris = [0, 1, 2];
  for (const side of [0, 1]) {
    for (let z = 0; z < 7; z++) {
      for (let x = 0; x < 7; x++) {
        const i = positions.length / 3;
        positions.push(x / 100, -0.0014 * side, z / 100);
        normals.push(0, side ? -1 : 1, 0);
        if (x && z) {
          const q = [i - 8, i - 1, i, i, i - 7, i - 8];
          tris.push(...(side ? q.reverse() : q));
        }
      }
    }
  }
  const v = { positions: new Float32Array(positions), normals };
  return { v, tris, sheet: v.positions.slice(9) };
}

test('paired sheet uses one displacement, retains returns, and points into the live triangle list', () => {
  const { v, tris, sheet } = sheetFixture();
  const table = sheetTable(v, tris, sheet, true);
  const f = new Float32Array(table.buffer);
  assert.deepEqual([...table.subarray(0, 3)], [3, 98, 6]);
  for (let i = 0; i < 98; i++) {
    const j = i % 49, x = j % 7, z = Math.floor(j / 7);
    const row = 4 + 8 * i;
    assert.equal(table[row + 2], j);
    assert.ok(Math.abs(f[row + 3] - Math.min(x, z, 6 - x, 6 - z) / 3) < 1e-6);
    for (let k = 0; k < table[row + 1]; k++) {
      const offset = table[row] + k * 3;
      const face = table[offset + 2];
      assert.ok(face >= 3 && face % 3 === 0);
      const indices = tris.slice(face, face + 3);
      assert.deepEqual(new Set(indices), new Set([i + 3, table[offset] + 3, table[offset + 1] + 3]));
    }
  }
  const normals = new Float32Array(sheetTable(v, tris, sheet, false).buffer);
  for (let i = 0; i < 98; i++) assert.equal(normals[7 + 8 * i], 0);
});

test('unpaired faces stay in place and invalid geometry fails explicitly', () => {
  const { v, tris, sheet } = sheetFixture();
  v.normals.fill(0);
  const table = new Float32Array(sheetTable(v, tris, sheet, true).buffer);
  assert.equal(table[7 + 8 * 24], 0);
  assert.throws(() => sheetTable(v, [0, 1, 4], sheet, true), /outside/);
  assert.throws(() => sheetTable(v, Array(129).fill([3, 4, 5]).flat(), sheet, false), /incident/);
  sheet[sheet.length - 1] = 100;
  assert.throws(() => locateSheet(v.positions, sheet), /geometry/);
});

test('panel identity is independent of source model buffer lifetime', () => {
  const data = new TextEncoder().encode(JSON.stringify({
    meshes: [{ name: 'panel', primitives: [{ attributes: { POSITION: 0 } }] }],
    accessors: [{ componentType: 5126, type: 'VEC3', count: 1, bufferView: 0 }],
    bufferViews: [{ buffer: 0 }],
  }));
  const size = (data.length + 3) & ~3;
  const glb = new Uint8Array(40 + size + 4).subarray(4);
  new DataView(glb.buffer, 4).setUint32(12, size, true);
  glb.fill(32, 20, size + 20);
  glb.set(data, 20);
  new Float32Array(glb.buffer, 32 + size).set([1, 2, 3]);
  const panel = sheetPositions(glb, 'panel');
  assert.equal(sheetPositions(glb, 'other'), null);
  assert.throws(() => sheetPositions(glb.slice(0, -1), 'panel'), /buffer/);
  structuredClone(glb, { transfer: [glb.buffer] });
  assert.deepEqual([...panel], [1, 2, 3]);
});

test('distinct painted inserts are kept once per position buffer across materials', () => {
  const data = new TextEncoder().encode(JSON.stringify({
    meshes: [{ name: 'cover', primitives: [0, 1, 0].map(POSITION => ({ attributes: { POSITION } })) }],
    accessors: [0, 12].map(byteOffset => ({ byteOffset, componentType: 5126, type: 'VEC3', count: 1, bufferView: 0 })),
    bufferViews: [{ buffer: 0 }],
  }));
  const size = (data.length + 3) & ~3;
  const glb = new Uint8Array(size + 52);
  new DataView(glb.buffer).setUint32(12, size, true);
  glb.fill(32, 20, size + 20);
  glb.set(data, 20);
  new Float32Array(glb.buffer, size + 28).set([1, 2, 3, 4, 5, 6]);
  assert.deepEqual(sheetPrimitives(glb, ['cover']).map(p => [...p]), [[1, 2, 3], [4, 5, 6]]);
});
