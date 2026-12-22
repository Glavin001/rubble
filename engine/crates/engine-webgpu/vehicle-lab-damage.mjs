// Recording diagnostics for the kit. Inspect the buffers the last draw actually
// used after __rec.frame. No extra draw, physics step, or readback at play time.
import { sheetGraph } from './fragment-skin.mjs';
const kinds = ['tempered', 'laminated', 'lamp', 'mirror'];

// Same material IDs and f16 packing as showcase-car-render.mjs. Vertices marked
// for discard are still present in the buffer. The fragment pass cuts them.
function shatters(m) {
  return m === 1 || m === 27 || m === 17 || m === 20 || m === 2;
}

export function inspectDamage(visual, state, words, beams) {
  const v = visual;
  if (words.length !== v.vertexCount * 8 || state.length !== v.unitKind.length * 4) {
    throw new Error('Damage readback does not match the selected car');
  }
  const issues = [];
  const units = Array.from(v.unitKind, (kind, j) => {
    const name = v.unitNames[j], broken = state[4 * j] > 0.5;
    const strain = state[4 * j + 1], threshold = v.unitStrain[j];
    const triggers = [];
    for (let k = v.unitStart[j]; k < v.unitStart[j + 1]; k++) {
      const beam = v.unitBeams[k], initial = v.beamRest0[beam];
      const failed = beams[8 * beam + 6] !== 0;
      const change = Math.fround(Math.fround(beams[8 * beam] - initial) / Math.max(Math.abs(initial), 1e-6));
      triggers.push({ beam, failed, change });
    }
    if (!triggers.length) issues.push(name + ' has no trigger beams');
    if (!Number.isFinite(strain) || triggers.some(t => !Number.isFinite(t.change))) {
      issues.push(name + ' has non-finite strain');
    }
    const active = triggers.some(t => t.failed || Math.abs(t.change) > threshold);
    if (active && !broken) issues.push(name + ' has a live trigger but no failure');
    return {
      name, kind: kinds[kind], broken, strain, threshold: Number.isFinite(threshold) ? threshold : null,
      shardsDue: state[4 * j + 2] > 0.5 && kind !== 1, active, triggers,
      materials: {}, mapped: 0, discarded: 0, cracked: 0, dark: 0,
    };
  });
  for (let k = 0; k < v.vertexCount; k++) {
    const j = v.unit[k];
    if (j === 0xffffffff) continue;
    const unit = units[j], m = v.material[k], d = words[8 * k + 3] >>> 16;
    unit.mapped++;
    unit.materials[m] = (unit.materials[m] ?? 0) + 1;
    // -1 as f16 denotes a shattered surface or a disabled lamp. 0x251f
    // is the first f16 greater than the windshield shader's 0.02 cutoff.
    if (m === 25 && d >= 0x251f && d < 0x7c00) unit.cracked++;
    if (d === 0xbc00 && shatters(m)) unit.discarded++;
    if (d === 0xbc00 && (m === 18 || m === 21)) unit.dark++;
  }
  for (const u of units) {
    if (!u.mapped) issues.push(u.name + ' has no vertices');
    const failed = u.broken && u.kind !== 'laminated';
    const count = fn => Object.entries(u.materials).reduce((n, [m, k]) => n + (fn(+m) ? k : 0), 0);
    if (u.discarded !== (failed ? count(shatters) : 0)) issues.push(u.name + ' has inconsistent visible glass or lenses');
    if (u.dark !== (failed ? count(m => m === 18 || m === 21) : 0)) issues.push(u.name + ' has inconsistent lighting');
    if (!u.broken && u.threshold !== null && u.cracked) issues.push(u.name + ' cracked before its frame trigger');
  }
  const result = { vertices: v.vertexCount, units, issues };
  if (v.sheetFracture) result.sheet = sheetDamage(v, beams);
  return result;
}

// ReadPlan packs first-car nodes, every origin, coupling and a contiguous
// fleet beam range. A trace follows car 0. Keep its one origin and bound
// the beam slice by the next car before checking the visual's beam count.
export function firstCarTrace(buffer, { nSize, oSize, cSize, bSize }, spans, readSheet) {
  if (oSize < 16 || nSize % 48) throw Error('Incomplete node trace');
  const n = Array.from(new Float32Array(buffer, 0, nSize / 4 + 4));
  if (!readSheet) return { n };
  const bytes = spans.length >= 4 ? (spans[3] - spans[1]) * 32 : bSize;
  if (bytes < 0 || bytes > bSize || bytes % 32) throw Error('Incomplete first-car beam range');
  return { n, beams: new Float32Array(buffer, nSize + oSize + cSize, bytes / 4) };
}

export function sheetDamage(v, beams) {
  const result = panelDamage(v, beams, v.sheetFracture.part);
  const additional = v.sheetFracture.additional;
  if (additional) result.additional = Object.fromEntries(
    Object.entries(additional).map(([name, {part}]) => [name, panelDamage(v, beams, part)]));
  return result;
}

function panelDamage(v, beams, part) {
  const { links, faces } = sheetGraph(v, part);
  if (beams.length !== v.beamRest0.length * 8) throw Error('Incomplete sheet beam snapshot');
  const names = part.nodes.slice(1).map(([name]) => name);
  const failed = links.filter(([, , j]) => beams[8 * j + 6] !== 0);
  // Project the break flags onto the same triangle sides used by the
  // renderer. The collision solver may consume those flags one step later.
  const unsupported = faces.filter(t => failed.some(([a, b]) => t.includes(a) && t.includes(b)));
  return {
    links: links.length, faces: faces.length,
    broken: failed.map(([a, b, j]) => [names[a], names[b], j]),
    unsupported: unsupported.map(t => t.map(i => names[i])),
  };
}

export async function takeDamageSnapshot(w, index = 0) {
  const carId = w.carIds[index];
  if (carId == null) throw new Error('Damage snapshot requires an active vehicle');
  const e = w.entries[w.typeOf(index)], v = e.visuals[e.paints.indexOf(w.paintOf(index))].visual;
  if (!v.unitKind?.length) return { carId, vertices: v.vertexCount, units: [], issues: ['No damage groups'] };
  if (v.lod?.length) throw new Error('Damage snapshot requires the single-level kit skin');
  const { device, cars } = w;
  const enc = device.createCommandEncoder({ label: 'vehicle-lab-damage' });
  const readUnits = cars.readUnits(enc), skin = cars.outRange(carId);
  const beamBytes = v.beamRest0.length * 32;
  const rb = device.createBuffer({ size: skin.size + beamBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    enc.copyBufferToBuffer(skin.buffer, skin.offset, rb, 0, skin.size);
    enc.copyBufferToBuffer(w.world.explicitBeamsBuffer(), w.spans[2 * index + 1] * 32, rb, skin.size, beamBytes);
    device.queue.submit([enc.finish()]);
    const [units] = await Promise.all([readUnits(), rb.mapAsync(GPUMapMode.READ)]);
    const data = rb.getMappedRange();
    return { carId, ...inspectDamage(v, units.get(carId).state,
      new Uint32Array(data, 0, skin.size / 4), new Float32Array(data, skin.size)) };
  } finally {
    rb.destroy();
  }
}
