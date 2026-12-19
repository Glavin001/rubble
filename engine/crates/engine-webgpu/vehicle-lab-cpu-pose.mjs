// Offline reference solver review. Only the renderer sees these buffers.
// Keep the World at launch so that displaying CPU data never advances,
// restores or overwrites any part of the GPU simulation.
import { filmNodes } from './vehicle-lab-film.mjs';

export function poseWords(sample, frame, counts) {
  if (sample?.cars?.length !== 2 || frame?.cars?.length !== 2 || counts.length !== 2)
    throw Error('Expected a paired CPU pose');
  return filmNodes(sample, frame).map((nodes, i) => {
    const {velocity, beams} = frame.cars[i];
    if (!Array.isArray(velocity) || velocity.length * 4 !== nodes.length || !velocity.every(Number.isFinite))
      throw Error('Missing CPU velocities');
    for (let j = 0; j < velocity.length; ++j)
      nodes[12 * Math.floor(j / 3) + 4 + j % 3] = velocity[j];
    if (!Array.isArray(beams) || beams.length !== counts[i] || !beams.every(Number.isFinite))
      throw Error('CPU beam count or value mismatch ' + beams?.length + ' expected ' + counts[i]);
    // The full lab uses two vec4s per beam. Skinning reads rest and
    // failure only. A broken strut is still drawn at its own nodes.
    const words = new Float32Array(8 * beams.length);
    beams.forEach((v, j) => {
      words[8*j] = Math.abs(v);
      words[8*j + 6] = v < 0 ? 1 : 0;
    });
    if (!words.every(Number.isFinite) || !nodes.every(Number.isFinite))
      throw Error('Non-finite CPU pose');
    return {nodes, beams:words};
  });
}

export function bindPose(w, sample, frame) {
  const {world, device, spans, cars} = w;
  if (world.stepCount() !== 0 || w.n !== 2 || !w.blend ||
      !(frame.ms > (w.poseReview?.ms ?? -1))) throw Error('Use fresh, ordered CPU review poses');
  const source = poseWords(sample, frame, [0,1].map(i =>
    w.entries[w.typeOf(i)].visuals[0].visual.beamRest0.length));
  if (!w.poseReview) {
    const buffer = size => device.createBuffer({size, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
    const nodes = buffer(world.explicitNodesBuffer().size);
    const beams = buffer(world.explicitBeamsBuffer().size);
    cars.setSolver(nodes, world.explicitMiscBuffer(), beams);
    w.poseReview = {nodes, beams};
  }
  const target = w.poseReview;
  source.forEach(({nodes, beams}, i) => {
    device.queue.writeBuffer(target.nodes, 48 * spans[2*i], nodes);
    device.queue.writeBuffer(target.beams, 32 * spans[2*i+1], beams);
  });
  target.ms = frame.ms;
  w.skinGen++;
}
