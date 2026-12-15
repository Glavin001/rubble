// Sparse render pass over a *new* paired trajectory. The reference recording
// supplies the launch conditions only. Never substitute these for film poses.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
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

import { pairedKick } from './vehicle-lab-offset-views.mjs';
export { pairedKick };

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

export function rimOverride(args) {
  const flags = args.filter(a => /^--(?:noRimTear|rimTear)(?:=|$)/.test(a));
  if (!flags.length) return undefined;
  if (flags.length !== 1 || !['--rimTear','--noRimTear'].includes(flags[0]))
    throw Error('Specify only one of --rimTear or --noRimTear');
  return flags[0] === '--rimTear';
}

// Local crack lips are a drawing control. Keep them out of the launch and
// load hashes so a render-only A/B still proves identical physical states.
export function trialSettings(bytes, base, {rimTear: override, intact=false, pairX=null, rolling=false} = {}) {
  const { query: input } = JSON.parse(bytes);
  const p = new URLSearchParams(input);
  const bit = key => {
    const values = p.getAll(key);
    if (!values.length && key === 'rimTear') return undefined;
    if (!/^[01]$/.test(values.join())) throw Error('Missing or ambiguous ' + key);
    return values[0] === '1';
  };
  const sheets = bit('sheetFracture');
  let inherited = bit('rimTear');
  if (base !== undefined) {
    if (base?.nodesHash !== hash(bytes) || base.query !== trialQuery(input))
      throw Error('Stale base trial');
    if ('rimTear' in base) {
      if (typeof base.rimTear !== 'boolean' || (inherited !== undefined && inherited !== base.rimTear))
        throw Error('Inconsistent base rimTear');
      inherited = base.rimTear;
    }
    if ('renderQuery' in base && (inherited === undefined || base.renderQuery !== base.query + '&rimTear=' + Number(inherited)))
      throw Error('Stale base render query');
  }
  const rimTear = override ?? (intact ? false : inherited);
  if (typeof rimTear !== 'boolean')
    throw Error('Base has no recorded rimTear. Specify --rimTear or --noRimTear');
  if ((!sheets && inherited) || (rimTear && (!sheets || intact)))
    throw Error('rimTear requires sheetFracture=1');
  const source = input.split('&').filter(flag => !new URLSearchParams(flag).has('rimTear')).join('&');
  const launch = lateralLaunch(intact ? intactLaunch(source) : source, pairX, rolling);
  const query = trialQuery(launch);
  return { launch, query, rimTear, renderQuery: query + '&rimTear=' + Number(rimTear) };
}

export async function captureTrial(folder, out, { open, evaluate, rigDigest, grabTo, noses=false, ...controls }) {
  const manifest = join(folder, 'film', 'trial.json');
  const base = existsSync(manifest) ? JSON.parse(readFileSync(manifest)) : undefined;
  const { launch, query, rimTear, renderQuery } = trialSettings(
    readFileSync(join(folder, 'offset.nodes.json')), base, controls);
  const opts = new URLSearchParams(query);
  if (noses && opts.get('startKmh') !== '115') throw Error('Nose cameras require the 115 launch');
  await open(renderQuery);
  const applied = new URLSearchParams(await evaluate('location.search'));
  if (applied.getAll('rimTear').join() !== String(Number(rimTear)) ||
      applied.getAll('sheetFracture').join() !== opts.get('sheetFracture'))
    throw Error('Lab did not preserve trial fracture settings');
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
  writeFileSync(join(film, 'trial.json'), JSON.stringify({ ...meta, clock: "opposed-5Ns", cameras: filmCameras, rimTear, renderQuery, shots }));
}
