// NHTSA 7371 camera approximations in the fixed Vehicle Lab offset scene.
// +Z is the striking car's travel. C004 sees it moving right to left.
// The overhead cameras use +X as image up. C010 uses the central square.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { join } from 'node:path';

export const cameras = {
  '009': { eye: [.10, 9.1, -1.94], at: [.10, 0, -1.94], up: [1, 0, 0], fov: .64 },
  '004': { eye: [10.7, 1.64, -1.87], at: [.4, 1.16, -1.87], up: [0, 1, 0], fov: .46 },
  '010': { eye: [.40, 8.0, -2.11], at: [.40, 0, -2.11], up: [1, 0, 0], fov: .335 },
};
const sha = bytes => createHash('sha256').update(bytes).digest('hex');

export function poseHash(sample) {
  if (!Number.isFinite(sample?.t) || sample.cars?.length !== 2) throw Error('Missing paired pose');
  return sha(JSON.stringify([sample.t, ...sample.cars.map(({ n, collisionFaces }) => {
    if (!n?.length || !n.every(Number.isFinite) || !collisionFaces?.length) throw Error('Invalid paired geometry');
    return [n, collisionFaces];
  })]));
}

export async function captureOffsetViews(folder, out, { open, evaluate, rigDigest, grabTo }) {
  const bytes = readFileSync(join(folder, 'offset.nodes.json'));
  const trace = JSON.parse(bytes);
  const drive = JSON.parse(readFileSync(join(folder, 'drive.json')));
  const q = new URLSearchParams(trace.query);
  const first = Math.round(drive.first_close_s * 60);
  if (drive.rigDigest !== trace.rigDigest || q.get('pairTest') !== 'offset' ||
      q.get('review') !== '1' || q.get('nodeTrace') !== '1' || first < 1 || first > 120 ||
      trace.data.length <= first + 12) throw Error('Expected a reviewed offset run with both cars');
  await open(trace.query + '&record=1&clean=1');
  if (rigDigest() !== trace.rigDigest) throw Error('Capture rig differs from recording');
  const frames = [];
  for (let i = 1; i <= first + 12; i++) {
    const st = await evaluate('window.__rec.frame(window.__rec.rate)');
    if (st.failed || st.t !== trace.data[i].t) throw Error(st.failed || 'Stale step ' + i);
    if (![0, 2, 3, 5, 6, 9, 11, 12].includes(i - first)) continue;
    const pose = poseHash(trace.data[i]);
    if (poseHash(await evaluate('window.__pairSample')) !== pose) throw Error('Different paired geometry at step ' + i);
    const views = {};
    for (const [id, view] of Object.entries(cameras)) {
      const draw = await evaluate('window.__rec.redraw(' + JSON.stringify(view) + ')');
      if (draw.t !== st.t || draw.width * 2 !== draw.height * 3) throw Error('Expected locked 3:2 view at step ' + i);
      mkdirSync(join(out, id), { recursive: true });
      const file = join(out, id, i + '.jpg');
      await grabTo(file, 96);
      views[id] = sha(readFileSync(file));
    }
    if (new Set(Object.values(views)).size !== 3) throw Error('Repeated camera at step ' + i);
    frames.push({ sample: i, t: st.t, pose, views });
    console.log('Matched both cars at', i, st.t);
  }
  writeFileSync(join(out, 'views.json'), JSON.stringify({
    rigDigest: trace.rigDigest, query: trace.query, nodesHash: sha(bytes), cameras, frames,
  }, null, 2));
}

// Aim from the fixed floor features and the two windscreens at first contact.
// No per-frame registration or camera motion once deformation begins.
export const filmCameras = {
  '009': { eye: [.04, 9.65, -1.59], at: [.04, 0, -1.59], up: [1, 0, 0], fov: .64 },
  '004': { eye: [10.7, 1.64, -1.87], at: [.4, 1.13, -1.87], up: [0, 1, 0], fov: .46 },
  '010': { eye: [.65, 8, -1.98], at: [.65, 0, -1.98], up: [1, 0, 0], fov: .34 },
};

// Ordinary surface contact can transfer momentum before continuous
// contact. Use the same opposed impulse witness as offset_loads.onset.
export function pairedKick(previous, row, masses) {
  const delta = row.cars.map(({budget}, k) => {
    const before = previous.cars[k].budget.velocity;
    if (before.length !== masses[k].length * 3 || budget.velocity.length !== before.length)
      throw Error('Inconsistent paired velocity sample');
    return masses[k].reduce((dp, m, j) => dp + m * (budget.velocity[j*3+2] - before[j*3+2]), 0);
  });
  return delta[0] < -5 && delta[1] > 5;
}

// Preserve the preceding row across 60 Hz readback boundaries. A camera
// sample covers 33 or 34 physical steps and the onset can span two reads.
export function opposedClock(cars) {
  const masses = cars.map(({n}) => n.slice(0,-4).filter((_,i) => i % 12 === 3));
  if (masses.length !== 2 || masses.some(m => !m.length || m.some(x => !(x>0))))
    throw Error('Invalid paired masses');
  let previous, zero;
  return rows => {
    for (const row of rows) {
      if (row.step !== (previous?.step ?? 0)+1 || row.cars.length !== 2)
        throw Error('Incomplete opposed impulse clock');
      if (previous && !zero && pairedKick(previous,row,masses)) zero = row.step;
      previous = row;
    }
    return zero;
  };
}

export async function captureOffsetFilm(folder, out, { open, evaluate, rigDigest, grabTo }, zero, last, hoodTrack = false, loadTrack = false, opposed = false) {
  if (!Number.isInteger(zero) || zero < 41 || !Number.isInteger(last) || last < 0 || last > 400)
    throw Error('Provide --impactStep from the contact ledger and an integer --lastMs');
  const bytes = readFileSync(join(folder, 'offset.nodes.json'));
  const trace = JSON.parse(bytes);
  const q = new URLSearchParams(trace.query);
  if (q.get('pairTest') !== 'offset' || q.get('ccTrace') !== '1' || q.get('car') !== 'kit_midsize')
    throw Error('Need continuous offset kit footage');
  const query = trace.query + '&record=1&clean=1&survey=1';
  await open(query);
  if (rigDigest() !== trace.rigDigest) throw Error('Film car differs from recording');
  if (loadTrack && hoodTrack) throw Error("Select one recording mode");
  const film = (hoodTrack || loadTrack) && JSON.parse(readFileSync(join(out, 'film.json')));
  const clock = opposed ? 'opposed-5Ns' : 'continuous-1Ns';
  const onset = opposed && opposedClock(trace.data[0].cars);
  if (film && (film.clock ?? 'continuous-1Ns') !== clock) throw Error('Film clock mismatch');
  if (film && (film.nodesHash !== sha(bytes) || film.zero !== zero || film.query !== query ||
      JSON.stringify(film.cameras) !== JSON.stringify(filmCameras))) throw Error('Mismatched film');
  for (const id of Object.keys(filmCameras)) mkdirSync(join(out, id), { recursive: true });
  const frames = [], poses = [], striker = [];
  let first, prev = 0;
  for (let i = 1; prev < zero + 2 * last; i++) {
    const st = await evaluate('window.__rec.frame(window.__rec.rate)');
    const pose = poseHash(trace.data[i]);
    if (st.failed || st.t !== trace.data[i].t || poseHash(await evaluate('window.__pairSample')) !== pose)
      throw Error(st.failed || 'Different paired geometry at step ' + i);
    poses.push(pose);
    const slice = await evaluate('window.__contactSteps.map(s => [s.step, Math.hypot(...s.cars[0].impulseNs)])');
    if (!slice.length) throw Error('Missing continuous trace');
    const recording = loadTrack && slice.at(-1)[0] >= zero - 60;
    const rows = recording || (opposed && !first) ? await readContactSteps(evaluate) : null;
    if (opposed && !first) {
      first = onset(rows);
      if ((first && zero !== first) || (!first && slice.at(-1)[0] >= zero))
        throw Error('Expected opposed impulse at ' + zero + ', got ' + (first ?? 'no onset'));
    }
    if (recording) {
      for (const row of rows) {
        if (row.step < zero - 60 || row.step > zero + last * 2) continue;
        if (row.step !== zero - 60 + frames.length || row.cars.some(c => c.budget?.velocity?.length !== c.after.length))
          throw Error('Missing 2 kHz load data. Check world wasm.');
        frames.push(row);
      }
    }
    for (const [step, impulse] of slice) {
      if (step !== ++prev) throw Error('Missing contact step ' + prev);
      if (!opposed && !first && impulse > 1) first = step;
      const ms = (step - zero) / 2;
      if (loadTrack || ms < -20 || ms > last || !Number.isInteger(ms)) continue;
      const views = {};
      if (film) {
        const frame = film.frames[ms+20];
        if (film.poses[i-1] !== pose || frame?.step !== step || frame.sample !== i)
          throw Error('Stale film frame at ' + ms);
        await evaluate('window.__rec.redraw(' + JSON.stringify({ ...filmCameras['009'], filmStep: step }) + ')');
        const [moving, track] = await evaluate('window.__rec.hood(' + JSON.stringify(filmCameras) + ',' + step + ')');
        if (track.step !== step || moving.step !== step) throw Error('Stale hood');
        frames.push({ ms, ...track });
        striker.push({ ms, ...moving });
        continue;
      }
      for (const [id, view] of Object.entries(filmCameras)) {
        const draw = await evaluate('window.__rec.redraw(' + JSON.stringify({ ...view, filmStep: step }) + ')');
        if (draw.t !== st.t || draw.width * 2 !== draw.height * 3) throw Error('Expected locked 3:2 view');
        const file = join(out, id, (ms + 20) + '.jpg');
        await grabTo(file, 94);
        views[id] = sha(readFileSync(file));
      }
      if (new Set(Object.values(views)).size !== 3) throw Error('Repeated film camera');
      frames.push({ ms, step, sample: i, views });
    }
    console.log('Matched', i, prev, frames.length, first);
  }
  if (first !== zero) throw Error('Expected first impulse over 1 N s at ' + first + ', got ' + zero);
  if (loadTrack) {
    if (frames.length !== 61 + last * 2) throw Error('Incomplete load recording');
    writeFileSync(join(out, 'loads.json.gz'), gzipSync(JSON.stringify({
      nodesHash: film.nodesHash, rigDigest: trace.rigDigest, zero, query, poses, frames,
    }), { level: 1 }));
    return;
  }
  if (film) {
    if (film.frames.length !== frames.length) throw Error('Incomplete hood recording');
    const common = { nodesHash: film.nodesHash, rigDigest: film.rigDigest, zero, cameras: filmCameras };
    writeFileSync(join(out, 'striker.json'), JSON.stringify({ ...common, car: 0, frames: striker }));
    writeFileSync(join(out, 'hood.json'), JSON.stringify({ ...common, car: 1, frames }));
    return;
  }
  writeFileSync(join(out, 'film.json'), JSON.stringify({
    rigDigest: trace.rigDigest, query, nodesHash: sha(bytes), cameras: filmCameras, poses, frames, zero, clock,
  }));
}

// Revisit the final physical state from bumper height, using the recorded
// cabin heading. Isolate one drawing at a time after the final pose check.
export async function captureAftermath(folder, out, { open, evaluate, rigDigest, grabTo }) {
  const bytes = readFileSync(join(folder, 'offset.nodes.json'));
  const trace = JSON.parse(bytes);
  const cameras = JSON.parse(readFileSync(join(folder, 'offset.inspection.json')));
  if (new URLSearchParams(trace.query).get('pairTest') !== 'offset') throw Error('Need offset trace');
  await open(trace.query + '&record=1&clean=1&survey=1');
  if (rigDigest() !== trace.rigDigest) throw Error('Aftermath rig differs from recording');
  const end = trace.data.at(-1);
  for (let i = 1; i < trace.data.length; i++) {
    const st = await evaluate('window.__rec.frame(window.__rec.rate)');
    if (st.failed || st.t !== trace.data[i].t ||
        poseHash(await evaluate('window.__pairSample')) !== poseHash(trace.data[i]))
      throw Error(st.failed || 'Different paired geometry at step ' + i);
    if (!(i % 50)) console.log('Matched', i);
  }
  const views = [];
  mkdirSync(out, { recursive: true });
  for (const index of [0, 1]) {
    const view = cameras.find(c => c.ready && c.index === index && c.t === end.t);
    if (!view) throw Error('Missing inspection heading');
    const [x,,z] = view.centre, [fx,,fz] = view.heading;
    const at = [x + fx * 1.55, .62, z + fz * 1.55];
    for (const [label, yaw] of [['front', 0], ['left', 1.02], ['right', -1.02], ['side', 1.55]]) {
      const a = Math.atan2(fx, fz) + yaw;
      const eye = [at[0] + 2.85*Math.sin(a), 1.24, at[2] + 2.85*Math.cos(a)];
      const result = await evaluate('window.__rec.redraw(' + JSON.stringify({ isolate: index, eye, at, up: [0,1,0], fov: .69 }) + ')');
      if (result.t !== end.t) throw Error('Moved during inspection');
      const image = (index ? 'target-' : 'striker-') + label + '.jpg';
      await grabTo(join(out, image), 95);
      views.push({ index, image, eye, at, hash: sha(readFileSync(join(out, image))) });
    }
  }
  writeFileSync(join(out, 'after.json'), JSON.stringify({ nodesHash: sha(bytes), t: end.t, isolated: true, views }));
}

// A 34-step offset frame exceeded 4 MiB at first crush and stalled the
// recorder socket. Read the frozen frame in chunks without advancing time.
// Keep every sample, including the short tail of a 33- or 34-step frame.
export async function readContactSteps(evaluate) {
  const count = await evaluate('window.__contactSteps.length');
  if (!Number.isSafeInteger(count) || count <= 0) throw Error('Missing contact steps');
  const rows = [];
  for (let i = 0; i < count; i += 8) {
    const end = Math.min(count, i + 8);
    // CC can change position independently of velocity. Save pre-response
    // world Y where it differs, including position-only changes. An empty
    // list means unchanged. Older recordings have no such observation.
    const chunk = await evaluate(`window.__contactSteps.slice(${i},${end}).map(({step,cars}) => ({
      step, cars:cars.map(({before,after,budget,impulseNs,workJ})=>{
        if (!before || before.length !== after.length || !after.length || after.length % 3)
          throw Error('Missing pre-contact heights');
        const ccBeforeY = [];
        for (let p = 1; p < after.length; p += 3) {
          if (!Number.isFinite(before[p]) || !Number.isFinite(after[p]))
            throw Error('Invalid contact heights');
          if (before[p] !== after[p]) ccBeforeY.push([(p-1)/3,before[p]]);
        }
        return {after,budget,impulseNs,workJ,ccBeforeY};
      })
    }))`);
    if (chunk?.length !== end-i) throw Error('Incomplete contact transfer');
    for (const row of chunk) {
      if (!Number.isSafeInteger(row.step) || (rows.length && row.step !== rows.at(-1).step + 1))
        throw Error('Discontinuous contact transfer');
      rows.push(row);
    }
  }
  return rows;
}
