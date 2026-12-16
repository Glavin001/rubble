// GPU counterpart of engine_softbody_authoring::fragment_skin. Full local
// connectivity matters: the collision broad phase aliases small pieces.
// The renderer samples failures at draw time and never changes solver state.
import { locateSheet, sheetPrimitives } from './panel-detail.mjs';
import { rimTable } from './rim-tear.mjs';
import { FRAGMENT_WGSL } from './fragment-skin-wgsl.mjs';

// Only generated, single-part JSON. Keep just the panel while the model
// transfers to the visual worker.
export function loadSheet(mod, name, optional = false) {
  const file = mod.files.find(([path]) => path.endsWith('/' + name + '.jbeam'));
  if (!file && optional) return null;
  if (!file) throw Error('Missing generated sheet ' + name);
  const part = JSON.parse(file[1])[name];
  // A clip with a finite pull-through stroke is not a tear in the sheet.
  const nodes = new Set(part.nodes.slice(1).map(([id]) => id));
  const internal = part.beams.slice(1).filter(([a,b]) => nodes.has(a) && nodes.has(b));
  if (!internal.some((row) => row[2]?.rubbleBreakAtExpansion)) {
    if (optional) return null;
    throw Error('Export this panel with tensile rupture enabled');
  }
  const meshes = sheetPrimitives(mod.glb, part.flexbodies.slice(1).map(([mesh]) => mesh));
  if (!meshes?.length) throw Error('Expected all full-resolution sheet meshes');
  return { part, meshes };
}

// Keep the primary hood for measurement scripts. New exports add a separate
// graph and release history for each independently fracturing assembly.
export function loadKitSheets(mod, rimTear = false, hoodRim = false) {
  const hood = loadSheet(mod, 'kit_midsize_hood');
  if (hoodRim) hood.hoodRim = true;
  const cover = loadSheet(mod, 'kit_midsize_bumper_F', true);
  if (rimTear && !cover) throw Error('rimTear requires a fracturing cover');
  if (rimTear) cover.rimTear = true;
  if (cover) hood.additional = { bumper_F: cover };
  return hood;
}

export function fractureTables(v, ordered, floor) {
  const seen = new Set();
  const sheets = [v.sheetFracture, ...Object.values(v.sheetFracture.additional ?? {})];
  return sheets.map(({part, meshes, rimTear, hoodRim}) => {
    const graph = sheetGraph(v, part);
    for (const id of graph.ids) {
      if (seen.has(id)) throw Error('Multiple sheets claim the same support');
      seen.add(id);
    }
    // sheetBinds rejects foreign support nodes, so these disjoint graphs
    // cannot write the same vertex or a triangle in either draw list.
    const table = sheetBinds(v, meshes, graph.ids, ordered, floor);
    return { graph, table: rimTear || hoodRim ? rimTable(table, part, graph, v, hoodRim) : table };
  });
}

// Preserve existing point joints on legacy panels. Continuous sheets
// need a shared edge: a lone tip left at a tear cannot carry paint across it.
export function sheetOverlap(faces) {
  const connected = new Set([0]);
  for (const i of connected) {
    for (let j = 0; j < faces.length; j++) {
      if (connected.has(j)) continue;
      if (faces[j].filter((k) => faces[i].includes(k)).length >= 2) connected.add(j);
    }
  }
  return connected.size === faces.length ? 2 : 1;
}

export function sheetGraph(v, part) {
  const nodes = part.nodes.slice(1),
    n = nodes.length;
  if (n < 3 || n > 32) throw Error('Local fracture rendering supports one sheet of 3–32 nodes');
  const names = nodes.map((row) => row[0]);
  // Match the converted coordinates and check uniqueness. Beam numbers are
  // solver indices from the two incidence lists, never JBeam row numbers.
  const ids = nodes.map(([name, x, y, z]) => {
    const matches = [];
    for (let i = 0; i < v.nodeCount; i++) {
      if (
        Math.abs(v.nodeRest[3 * i] - x) < 1e-6 &&
        Math.abs(v.nodeRest[3 * i + 1] - z) < 1e-6 &&
        Math.abs(v.nodeRest[3 * i + 2] + y) < 1e-6
      )
        matches.push(i);
    }
    if (matches.length !== 1) throw Error('Ambiguous sheet node ' + name);
    return matches[0];
  });
  if (new Set(ids).size !== n || new Set(names).size !== n) throw Error('Duplicate sheet node');
  const incident = ids.map((i) => new Set(v.nodeBeamList.subarray(v.nodeBeamStart[i], v.nodeBeamStart[i + 1])));
  const links = [],
    pairs = new Map(),
    key = (a, b) => Math.min(a, b) * 32 + Math.max(a, b);
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++) {
      for (const id of incident[a])
        if (incident[b].has(id) && v.beamRest0[id] > 0) {
          if (pairs.has(key(a, b))) throw Error('Parallel sheet links are ambiguous');
          pairs.set(key(a, b), id);
          links.push([a, b, id]);
        }
    }
  const expected = part.beams
    .slice(1)
    .map(([a, b]) => [names.indexOf(a), names.indexOf(b)])
    .filter(([a, b]) => a >= 0 && b >= 0);
  const expectedPairs = new Set(expected.map(([a, b]) => key(a, b)));
  if (links.length !== expected.length || expectedPairs.size !== links.length ||
      !expected.every(([a, b]) => pairs.has(key(a, b))))
    throw Error('Sheet links differ from solver');
  const faces = part.triangles.slice(1).map((row) => row.slice(0, 3).map((x) => names.indexOf(x)));
  const surface = new Set(faces.flat());
  if (!faces.length || surface.has(-1) || faces.some((t) => new Set(t).size !== 3))
    throw Error('Invalid sheet contact faces');
  // The shader skips connectivity work until the first break. Both graphs
  // must therefore start as one piece, even when hidden braces tie two
  // otherwise disconnected surface patches together.
  function requireConnected(rows, count) {
    const seen = new Set([faces[0][0]]);
    for (const i of seen) {
      for (const row of rows) if (row.includes(i)) for (const j of row) seen.add(j);
    }
    if (seen.size !== count) throw Error('Disconnected sheet at rest');
  }
  requireConnected(faces, surface.size);
  requireConnected(expected, n);
  const anchor = nodes.map((p, i) => {
    if (surface.has(i)) return i;
    const d = (j) => (p[1] - nodes[j][1]) ** 2 + (p[2] - nodes[j][2]) ** 2 + (p[3] - nodes[j][3]) ** 2;
    return [...surface].sort((a, b) => d(a) - d(b) || ids[a] - ids[b])[0];
  });
  const supported = faces.map(([a, b, c]) => {
    const sides = [
      [a, b],
      [b, c],
      [c, a],
    ].map(([i, j]) => pairs.get(key(i, j)) ?? 0xffffffff);
    if (sides.filter((i) => i !== 0xffffffff).length < 2) throw Error('Unsupported sheet face');
    return [a, b, c, ...sides];
  });
  // Each graph array has a fixed row width. The GPU loops over the exact
  // counts checked here. No asset is truncated to fit.
  if (supported.length > 256) throw Error('Sheet exceeds 256 faces');
  return {
    ids,
    links,
    faces,
    words: Uint32Array.from([
      n,
      links.length,
      faces.length,
      sheetOverlap(faces),
      ...ids,
      ...anchor,
      ...links.flat(),
      ...supported.flat(),
    ]),
  };
}

export function sheetBinds(v, meshes, ids, ordered, floor) {
  const local = new Map(ids.map((x, i) => [x, i]));
  const packed = !!v.wtQ,
    ns = packed ? v.wtNode16 : v.wtNode;
  const ranges = meshes.map((s) => [locateSheet(v.positions, s), s.length / 3]);
  const count = ranges.reduce((s, [, n]) => s + n, 0);
  const toLocal = new Int32Array(v.vertexCount).fill(-1);
  const words = [count, 0, 0, 0],
    weights = [];
  const buf = new ArrayBuffer(4),
    f = new Float32Array(buf),
    u = new Uint32Array(buf);
  let slot = 0;
  for (const [base, length] of ranges)
    for (let i = base; i < base + length; i++) {
      const lo = v.wtStart[i],
        hi = v.wtStart[i + 1];
      if (hi <= lo || hi - lo > 32 || toLocal[i] !== -1) throw Error('Invalid sheet supports');
      toLocal[i] = slot++;
      words.push(i, 4 + count * 4 + weights.length, hi - lo, 0);
      let positive = false,
        mask = 0;
      for (let j = lo; j < hi; j++) {
        const k = local.get(ns[j]);
        if (k === undefined || mask & (1 << k)) throw Error('Foreign or duplicate sheet support');
        mask |= 1 << k;
        f[0] = packed ? v.wtQ[3 * j] * v.wtGrid[0] : v.wtW[3 * j];
        if (!Number.isFinite(f[0])) throw Error('Invalid sheet weight');
        positive ||= f[0] > 0;
        weights.push(k, u[0]);
      }
      if (!positive) throw Error('Sheet vertex has no owner');
    }
  const entries = [];
  for (const list of [ordered, floor]) {
    for (let i = 0; i < list.length; i += 3) {
      const a = toLocal[list[i]],
        b = toLocal[list[i + 1]],
        c = toLocal[list[i + 2]];
      if (a < 0 && b < 0 && c < 0) continue;
      if (a < 0 || b < 0 || c < 0) throw Error('Triangle crosses a mesh boundary');
      entries.push(i, a, b, c);
    }
    if (list === ordered) words[1] = entries.length / 4;
  }
  words[2] = entries.length / 4;
  words[3] = words.length + weights.length;
  const table = new Uint32Array(words[3] + entries.length);
  table.set(words);
  table.set(weights, words.length);
  table.set(entries, words[3]);
  return table;
}

export function fragmentPass(device, upload, rng) {
  const module = device.createShaderModule({ label: 'sheet-fracture', code: FRAGMENT_WGSL });
  const pipeline = (entryPoint) =>
    device.createComputePipeline({ label: 'sheet-' + entryPoint, layout: 'auto', compute: { module, entryPoint } });
  const steps = [pipeline('patches'), pipeline('carry'), pipeline('cut')];
  const slots = [
    [0, 1, 2, 3, 4, 5, 6],
    [0, 1, 3, 5, 7, 8, 9],
    [0, 7, 8, 10, 11],
  ];
  return (graph, table, index, floorIndex) => {
    const storage = (label, size) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const sheet = storage('sheet-graph', 32 * (16 + 4 + 16) + 32),
      history = storage('sheet-release', 96 * table[0]);
    const links = upload('sheet-links', graph.words, GPUBufferUsage.STORAGE);
    const supports = upload('sheet-supports', table, GPUBufferUsage.STORAGE);
    const blocks = [1, Math.ceil(table[0] / 64), Math.ceil(table[2] / 64)];
    let previous = [],
      groups;
    return {
      encode(pass, out, nodes, beams, misc, params, fx) {
        const resources = [sheet, links, nodes, beams, misc, params, fx, supports, history, out, index, floorIndex];
        if (resources.some((x, i) => previous[i] !== x)) {
          groups = steps.map((pipeline, i) =>
            device.createBindGroup({
              layout: pipeline.getBindGroupLayout(0),
              entries: slots[i].map((binding) => ({ binding, resource: rng(resources[binding]) })),
            }),
          );
          previous = resources;
        }
        for (let i = 0; i < 3; i++) {
          pass.setPipeline(steps[i]);
          pass.setBindGroup(0, groups[i]);
          pass.dispatchWorkgroups(blocks[i]);
        }
      },
      dispose() {
        for (const b of [sheet, links, history, supports]) b.destroy();
      },
    };
  };
}
