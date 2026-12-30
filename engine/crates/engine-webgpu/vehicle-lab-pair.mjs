// Drive the actual raycast vehicles. Placement and speed apply only at reset.
// All subsequent motion comes from the World and ordinary driver inputs.
export const PAIR_END = 5.5;
export const pairNames = new Map([
  ['side', 'Side strike · 90°'],
  ['oblique', 'Side strike · 63°'],
  ['head', 'Head-on'],
  ['offset', 'Offset frontal · 15°'],
]);

// Lateral position in metres at the target's origin. This is neither the
// bumper centre nor an overlap fraction. Measure the resulting contact.
export function offsetPosition(query) {
  const values = query.getAll('pairX');
  if (!values.length) return .32;
  if (values.length !== 1 || !/^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$/.test(values[0])
      || !Number.isFinite(+values[0])) throw Error('Invalid target position');
  return +values[0];
}

export function pairStart(kind, kmh, x = .32) {
  if (!pairNames.has(kind) || !(kmh > 0 && kmh <= 200)) throw Error('Invalid two-car approach');
  // Nominal 0.35 s run-up. The stationary offset target is angled
  // 15° from opposing, with its nose roughly half a car width to the
  // side. These two-kit stress cases do not model a regulatory barrier.
  const run = .35 * kmh / 3.6;
  if (kind === 'head') {
    return { first: { kmh, z: -run - 2.45 }, second: { kmh, z: run + 2.45, angle: 180 } };
  }
  if (kind === 'offset') {
    return { first: { kmh, z: -run - 4.9 }, second: { kmh: 0, x, angle: 165 } };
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

// Optional frame-locked control. Only the driver commands change. Match the
// eight cabin landmarks used independently by pair_drive.py, not the wheels,
// detached panels or either car's original spawn direction.
export function poseWithdrawal(files) {
  const parts = Object.assign({}, ...files.filter(([path]) => path.endsWith('.jbeam')).map(([, text]) => JSON.parse(text)));
  const rows = parts.kit_midsize.slots.slice(1).flatMap(([, name]) => parts[name].nodes.slice(1));
  // Use the same physical roof stations as pair_drive. Node numbers change
  // when the fitted assembly moves the lamps off the main body.
  const profiles = [
    [[.6148, 1.3549, 1.2174], [.5242, 1.3925, 1.3051], [.5300, 1.4262, 1.9672], [.4836, 1.4112, 2.2376]],
    [[.4326, 1.4063, 1.0844], [.5034, 1.4264, 1.4406], [.4979, 1.4262, 1.9494], [.3761, 1.4296, 2.0691]],
  ];
  const matches = profiles.map(profile => profile.flatMap(([x, h, y]) => [1, -1].map(sign => {
    const ids = rows.flatMap(([, a, b, c], i) => Math.hypot(a - sign * x, b - y, c - h) <= .0002 ? [i] : []);
    if (ids.length !== 1) return null;
    const id = ids[0], [name, a, b] = rows[id];
    if (!name.startsWith('b') || !name.endsWith(sign === 1 ? 'l' : 'r')) return null;
    return { offset: 12 * id, x: a, z: -b };
  }))).filter(points => points.every(Boolean));
  if (matches.length !== 1) throw Error('Missing or ambiguous paired cabin landmarks');
  const [roof] = matches;
  const mean = f => roof.reduce((s, p) => s + f(p), 0) / roof.length;
  const x0 = mean(p => p.x), z0 = mean(p => p.z);
  function cabin({ n }) {
    if (n.length !== 12 * rows.length + 4) throw Error('Unexpected paired vehicle node count');
    const x = mean(p => n[p.offset]), z = mean(p => n[p.offset + 2]);
    const dot = mean(p => (n[p.offset] - x) * (p.x - x0) + (n[p.offset+2] - z) * (p.z - z0));
    const turn = mean(p => (n[p.offset] - x) * (p.z - z0) - (n[p.offset+2] - z) * (p.x - x0));
    const speed = Math.hypot(mean(p => n[p.offset+4]), mean(p => n[p.offset+6]));
    if (!(Math.hypot(dot, turn) > 1e-6) || !Number.isFinite(speed)) throw Error('Invalid cabin pose');
    return { x: x + n.at(-4), z: z + n.at(-2), dot, turn, speed };
  }
  let start = null, settled = null, signs;
  return (t, sample) => {
    const frame = Math.round(t * 60);
    if (frame < 33) return { phase: 'approach', cars: [0, 1].map(() => ({ forward: 0, brake: 0 })) };
    if (start === null && frame <= 204) {
      if (!(Math.abs(sample?.t - t) < 1e-6)) throw Error('Missing contemporaneous pair pose');
      const poses = sample.cars.map(cabin);
      // Require 100 ms below the same speed ceiling used by the validator.
      settled = poses.every(p => p.speed <= .5) ? settled ?? frame : null;
      if (frame >= 132 && settled !== null && frame - settled >= 6) {
        start = frame;
        signs = poses.map((p, i) => {
          const other = poses[1-i];
          return p.turn * (p.x - other.x) + p.dot * (p.z - other.z) >= 0 ? 1 : -1;
        });
      }
    }
    // Keep both directions fixed through the full 1.9 s throttle window.
    // If still rolling after 3.4 s, keep braking. This fails the test.
    const phase = start === null ? (frame <= 204 ? 'brake' : 'stop') : frame < start + 114 ? 'power' : 'stop';
    const power = phase === 'power';
    return { phase, cars: [0, 1].map(i => ({ forward: power ? signs[i] : 0, brake: Number(!power) })) };
  };
}
