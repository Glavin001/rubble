// NHTSA 7371 camera approximations in the fixed Vehicle Lab offset scene.
// +Z is the striking car's travel. C004 sees it moving right to left.
// The overhead cameras use +X as image up. C010 uses the central square.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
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
