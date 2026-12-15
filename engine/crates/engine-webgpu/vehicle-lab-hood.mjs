// Film evidence only. Project the target car's actual GPU skin, including
// hidden geometry, and the independent surface used for contact.
import { locateSheet } from './panel-detail.mjs';
import { sheetGraph } from './fragment-skin.mjs';

function selectHood(v) {
  const { part, meshes } = v.sheetFracture;
  const outer = meshes[part.flexbodies.slice(1).findIndex(row => row[0] === 'hood_outer_c')];
  // The measurement row uses projected node 0 as the struck cowl corner.
  if (!outer || part.nodes[1]?.[0] !== 'hd0l') throw Error('Check target hood and cowl landmark');
  const base = locateSheet(v.positions, outer);
  const ids = sheetGraph(v, part).ids;
  const count = outer.length / 3;
  const centre = [];
  for (let i = 0; i < count; i++) {
    if (Math.abs(outer[3*i]) <= .016) centre.push(i);
  }
  centre.sort((a,b) => outer[3*a+2] - outer[3*b+2]);
  if (centre.length < 2 || outer[3*centre.at(-1)+2] - outer[3*centre[0]+2] < .6)
    throw Error('Hood centreline not resolved');
  return { base, count, ids, centre };
}

export function projection(matrix, square) {
  // Normalised to the displayed half of the movie. C010 crops the
  // middle square out of the 3:2 drawing after projection.
  return (x, y, z) => {
    const row = i => matrix[i]*x + matrix[i+4]*y + matrix[i+8]*z + matrix[i+12];
    const w = row(3);
    if (!(w > 0)) throw Error('Panel behind camera');
    return [.5 + (square ? .75 : .5)*row(0)/w, .5 - .5*row(1)/w].map(a=>Math.round(a*1e5)/1e5);
  };
}

// Sample the outer envelopes of the projected vertices, not a convex
// hull. No closing of cropped outlines against the camera's frame edge.
export function envelope(points, vertical, bins = 64) {
  const axis = vertical ? 1 : 0;
  let lo = Infinity, hi = -Infinity;
  for (const p of points) { lo = Math.min(lo, p[axis]); hi = Math.max(hi, p[axis]); }
  if (!(hi > lo)) throw Error('Collapsed projection');
  const edge = Array.from({length: bins}, () => []);
  for (const p of points) {
    const bin = edge[Math.min(bins-1, Math.floor((p[axis]-lo)*bins/(hi-lo)))];
    if (!bin[0] || p[1-axis] < bin[0][1-axis]) bin[0] = p;
    if (!bin[1] || p[1-axis] > bin[1][1-axis]) bin[1] = p;
  }
  const used = edge.filter(bin=>bin.length);
  return [used.map(bin=>bin[0]), used.reverse().map(bin=>bin[1])];
}

export async function captureHood(w, matrices, step) {
  const v = w.car.visuals[0].visual;
  const { base, count, ids, centre } = w.hoodSurvey ??= selectHood(v);
  const { device, cars } = w;
  const skin = cars.outRange(w.carIds[1]);
  const bytes = count * 32;
  if ((base + count)*32 > skin.size) throw Error('Wrong skin for target');
  const rb = device.createBuffer({size:bytes, usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  try {
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(skin.buffer, skin.offset + base*32, rb, 0, bytes);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(rb.getMappedRange());
    const { after, faces } = step.cars[1];
    const triangles = [];
    for (let i=0;i<faces.length;i+=3) {
      const t = faces.slice(i,i+3).map(id=>ids.indexOf(id));
      if (t.every(j=>j>=0)) triangles.push(t);
    }
    const views = {};
    for (const [id, matrix] of Object.entries(matrices)) {
      const project = projection(matrix, id === '010');
      const points = Array.from({length: count}, (_,i)=>project(data[8*i],data[8*i+1],data[8*i+2]));
      const [front, back] = envelope(points, id !== '004');
      const nodes = ids.map(j=>project(...after.slice(3*j,3*j+3)));
      views[id] = { outline: [...front, ...back], nodes, tape: [points[centre[0]],points[centre.at(-1)]] };
    }
    return { step: step.step, triangles, views };
  } finally {
    rb.destroy();
  }
}
