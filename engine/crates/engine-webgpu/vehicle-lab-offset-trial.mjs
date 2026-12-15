// Sparse render pass over a *new* paired trajectory. The reference recording
// supplies the launch conditions only. Never substitute these for film poses.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { join } from 'node:path';
import { filmCameras, poseHash, readContactSteps } from './vehicle-lab-offset-views.mjs';

import { offsetPosition } from './vehicle-lab-pair.mjs';

// Save the altered launch in every hash and manifest. Do not let a lateral
// sensitivity control pass verification as a matched vehicle-only trial.
export function lateralLaunch(launch, x, rolling=false) {
  if (rolling) {
    if (new URLSearchParams(launch).has('rideHeight')) throw Error('Already a height trial');
    launch += '&rideHeight=tyres';
  }
  const params = new URLSearchParams(launch);
  if (x === null) return launch;
  if (params.has('pairX')) throw Error('Already a lateral trial');
  params.set('pairX', x);
  return launch + '&pairX=' + offsetPosition(params);
}

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
export const times = [0, 20, 42, 64, 94, 134, 145, 170, 250, 300];

export function intactLaunch(query) {
  const p = new URLSearchParams(query);
  if (p.has('intactSurvey') || p.has('rimTear') || p.getAll('sheetFracture').join() !== '1')
    throw Error('Need a recorded fracture launch for the fitted control');
  return query.replace(/(^|&)sheetFracture=1(?=&|$)/, '$1sheetFracture=0&intactSurvey=1');
}

export function trialQuery(query) {
  const q = new URLSearchParams(query);
  for (const [key, value] of Object.entries({ pairTest: 'offset', car: 'kit_midsize',
    mode: 'drive', cars: '2', ccTrace: '1', continuous: '1', surface: '1', review: '1', nodeTrace: '1' })) {
    if (q.getAll(key).join() !== value) throw Error('Missing or inconsistent ' + key);
  }
  if (q.has('survey') || q.has('record')) throw Error('Use the launch query');
  return query + '&record=1&clean=1&survey=1';
}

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

// Fixed studio viewpoints for the 115 launch. Isolate only the drawing.
// Use the same 2 kHz pose as the three film cameras and record the actual
// camera with every image so these cannot be mistaken for a reference view.
export function noseViews(ms) {
  const z = new Map([[0,-2.36],[42,-1.76],[94,-1.01],[134,-.4],[170,.17]]).get(ms);
  if (z === undefined) return [];
  return [
    { isolate: 0, eye: [.58,.71,z+1.6], at: [.12,.58,z], up:[0,1,0], fov:.52 },
    { isolate: 1, eye: [1.12,.71,z-1.65], at: [.94,.58,z], up:[0,1,0], fov:.52 },
  ];
}

export async function captureTrial(folder, out, { open, evaluate, rigDigest, grabTo, noses=false, rimTear=false, intact=false, pairX=null, rolling=false }) {
  const { query: input } = JSON.parse(readFileSync(join(folder, 'offset.nodes.json')));
  const launch = lateralLaunch(intact ? intactLaunch(input) : input, pairX, rolling);
  const query = trialQuery(launch);
  const opts = new URLSearchParams(query);
  if (noses && opts.get('startKmh') !== '115') throw Error('Nose cameras require the 115 launch');
  if (opts.has('rimTear') || (rimTear && opts.get('sheetFracture') !== '1'))
    throw Error('Use a recorded launch without rimTear and enable sheet fracture for the experiment');
  await open(query + (rimTear ? '&rimTear=1' : ''));
  const digest = rigDigest();
  const film = join(out, 'film');
  mkdirSync(film, { recursive: true });
  const data = [await evaluate('window.__pairSample')];
  poseHash(data[0]);
  const masses = data[0].cars.map(({n}) => n.slice(0,-4).filter((_,i) => i % 12 === 3));
  const poses = [], frames = [], shots = [];
  let zero, prev = 0;
  for (let i = 1; i <= 90; ++i) {
    const st = await evaluate('window.__rec.frame(window.__rec.rate)');
    const sample = await evaluate('window.__pairSample');
    if (st.failed || sample.t !== st.t || sample.t <= data.at(-1).t) throw Error(st.failed || 'Stale paired pose');
    poses.push(poseHash(sample));
    data.push(sample);
    const rows = await readContactSteps(evaluate);
    if (!rows.length) throw Error('Missing load data');
    for (const row of rows) {
      if (row.step !== ++prev || row.cars.length !== 2 || row.cars.some(c => !c.after.length || c.budget?.velocity?.length !== c.after.length))
        throw Error('Incomplete 2 kHz paired survey at ' + prev);
      if (!zero && frames.length && pairedKick(frames.at(-1), row, masses)) zero = prev;
      frames.push(row);
      if (!zero && frames.length > 60) frames.shift();
      const ms = (prev - zero) / 2;
      if (!times.includes(ms)) continue;
      const views = {};
      for (const [id, view] of Object.entries(filmCameras)) {
        const draw = await evaluate('window.__rec.redraw(' + JSON.stringify({ ...view, filmStep: prev }) + ')');
        if (draw.t !== st.t || draw.width * 2 !== draw.height * 3) throw Error('Expected locked 3:2 view');
        const file = join(film, id + '-' + ms + '.jpg');
        await grabTo(file, 94);
        views[id] = hash(readFileSync(file));
      }
      if (new Set(Object.values(views)).size !== 3) throw Error('Repeated camera');
      const tracks = await evaluate('window.__rec.hood(' + JSON.stringify(filmCameras) + ',' + prev + ')');
      if (tracks.length !== 2 || tracks.some(t => t.step !== prev)) throw Error('Stale hood');
      const isolated = [];
      for (const view of noses ? noseViews(ms) : []) {
        const draw = await evaluate('window.__rec.redraw(' + JSON.stringify({ ...view, filmStep: prev }) + ')');
        if (draw.t !== st.t) throw Error('Moved during isolated view');
        const image = 'nose-' + view.isolate + '-' + ms + '.jpg';
        await grabTo(join(film, image), 95);
        isolated.push({ ...view, image, hash: hash(readFileSync(join(film, image))) });
      }
      shots.push({ ms, step: prev, sample: i, views, tracks, isolated });
      console.log('Trial', prev, ms, digest.slice(0, 12));
      if (ms === 300) break;
    }
    if (zero && prev === zero + 600) break;
  }
  if (frames.length !== 661 || shots.length !== times.length) throw Error('Incomplete trial');
  const bytes = JSON.stringify({ query: launch, rigDigest: digest, data });
  const meta = { nodesHash: hash(bytes), rigDigest: digest, zero, query, poses };
  writeFileSync(join(out, 'offset.nodes.json'), bytes);
  writeFileSync(join(film, 'loads.json.gz'), gzipSync(JSON.stringify({ ...meta, frames }), { level: 1 }));
  writeFileSync(join(film, 'trial.json'), JSON.stringify({ ...meta, clock: "opposed-5Ns", cameras: filmCameras, rimTear, shots }));
}
