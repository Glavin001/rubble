// Drive the actual raycast vehicles. Placement and speed apply only at reset.
// All subsequent motion comes from the World and ordinary driver inputs.
export const PAIR_END = 5.5;
export const pairNames = new Map([
  ['side', 'Side strike · 90°'],
  ['oblique', 'Side strike · 63°'],
  ['head', 'Head-on'],
  ['offset', 'Offset frontal · 15°'],
]);

export function pairStart(kind, kmh) {
  if (!pairNames.has(kind) || !(kmh > 0 && kmh <= 200)) throw Error('Invalid two-car approach');
  // Nominal 0.35 s run-up. The stationary offset target is angled
  // 15° from opposing, with its nose roughly half a car width to the
  // side. These two-kit stress cases do not model a regulatory barrier.
  const run = .35 * kmh / 3.6;
  if (kind === 'head') {
    return { first: { kmh, z: -run - 2.45 }, second: { kmh, z: run + 2.45, angle: 180 } };
  }
  if (kind === 'offset') {
    return { first: { kmh, z: -run - 4.9 }, second: { kmh: 0, x: .32, angle: 165 } };
  }
  return { first: { kmh, z: -run - 3.35 }, second: { kmh: 0, angle: kind === 'side' ? 90 : 63 } };
}

export function pairDrive(kind, t) {
  const phase = t < .55 ? 'approach' : t < 2.2 ? 'brake' : t < 4.1 ? 'power' : 'stop';
  const brake = Number(phase === 'brake' || phase === 'stop');
  const forward = phase === 'power' ? [-1, kind === 'side' || kind === 'oblique' ? 1 : -1] : [0, 0];
  return { phase, cars: forward.map(forward => ({ forward, brake })) };
}

// The read plan packs car 1's nodes, both origins, coupling, both beam
// spans and car 2's nodes. Face IDs are local to their respective cars.
export function pairSample(buffer, plan, first, retention, second, inputs) {
  const { nSize, oSize, cSize, bSize, fSize } = plan;
  if (oSize !== 32 || !nSize || nSize !== fSize || nSize % 48 ||
      !first.collisionFaces?.length || !second?.collisionFaces?.length ||
      !retention || !second.retention) throw Error('Missing paired vehicle evidence');
  const offset = nSize + oSize + cSize + bSize;
  const n = [...new Float32Array(buffer, offset, fSize / 4), ...new Float32Array(buffer, nSize + 16, 4)];
  const cars = [{ n: first.n, collisionFaces: first.collisionFaces, retention }, { ...second, n }];
  return { t: first.t, phase: inputs.phase, cars: cars.map((car, i) => ({ ...car, ...inputs.cars[i] })) };
}
