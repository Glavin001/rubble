import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { times, trialQuery } from './vehicle-lab-offset-trial.mjs';
import { filmCameras } from './vehicle-lab-offset-views.mjs';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');

export async function renderCpu(file, out, {open, evaluate, rigDigest, grabTo}) {
  const bytes = readFileSync(file);
  const cpu = JSON.parse(bytes);
  const {query, groundGuard, rimGuard, frames} = cpu;
  if (typeof groundGuard !== 'boolean' || typeof rimGuard !== 'boolean' ||
      frames.length !== times.length || frames.some((f,i) => f.ms !== times[i]))
    throw Error('Incomplete CPU trial');
  const params = new URLSearchParams(query);
  if (params.has('rimTear') || params.has('cpuPose') || params.get('sheetFracture') !== '1')
    throw Error('Expected a fracturing survey launch');
  await open(trialQuery(query) + '&rimTear=0&cpuPose=1');
  if (rigDigest() !== cpu.rigDigest) throw Error('The CPU export and drawn vehicle differ');
  const manifest = {backend:'cpu', renderer:'Chrome WebGPU', source:hash(bytes),
    rigDigest:cpu.rigDigest, query, groundGuard, rimGuard, cameras:filmCameras, frames:[]};
  mkdirSync(out, {recursive:true});
  for (const frame of frames) {
    await evaluate('window.__rec.cpuPose(' + JSON.stringify(frame) + ')');
    const views = {};
    for (const [id, camera] of Object.entries(filmCameras)) {
      const draw = await evaluate('window.__rec.redraw(' + JSON.stringify(camera) + ')');
      if (draw.t !== 0 || draw.width !== 1536 || draw.height !== 1024)
        throw Error('Expected fixed CPU draw at launch, 1536x1024');
      const shot = join(out, id + '-' + frame.ms + '.jpg');
      await grabTo(shot, 94);
      views[id] = hash(readFileSync(shot));
    }
    if (new Set(Object.values(views)).size !== 3 ||
        manifest.frames.some(old => Object.keys(views).some(id => old.views[id] === views[id])))
      throw Error('Repeated CPU view or pose');
    manifest.frames.push({ms:frame.ms, views});
    console.log('CPU pose', frame.ms);
  }
  writeFileSync(join(out, 'manifest.json'), JSON.stringify(manifest));
}
