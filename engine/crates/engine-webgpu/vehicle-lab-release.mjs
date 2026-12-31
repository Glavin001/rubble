// Revisit one connected fragment from both sides of its first recorded split.
// The camera follows the same material before and after it comes free.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { poseHash } from './vehicle-lab-offset-views.mjs';

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
function fragments(car) {
  return car.retention?.fragments ?? [];
}
export function followRelease(data, car) {
  if (![0,1].includes(car)) throw Error('Select car 0 or 1');
  const largest = data.flatMap(s => fragments(s.cars[car])).filter(g => g.nodes > 1)
    .sort((a,b)=>b.kg-a.kg)[0];
  if (!largest) throw Error('No multi-node release');
  const {kg, nodeIds, nodes} = largest;
  if (!(kg > 0) || new Set(nodeIds).size !== nodes || nodes !== nodeIds.length)
    throw Error('Invalid release membership');
  const frames = data.map(({t,cars})=>{
    const c = cars[car], n = c.n;
    const at = [0,0,0];
    let mass = 0;
    for (const id of nodeIds) {
      const i = id*12, m = n[i+3];
      if (!Number.isInteger(id) || id<0 || i+12>n.length-4 || !(m>0)) throw Error('Invalid release node');
      mass += m;
      for (let a=0;a<3;a++) at[a] += m*(n[i+a]+n[n.length-4+a]);
    }
    if (Math.abs(mass-kg)>1e-5) throw Error('Changed fragment mass');
    const group = fragments(c).find(g=>g.nodes===nodes && nodeIds.every(id=>g.nodeIds.includes(id)));
    for(let a=0;a<3;a++)at[a]/=mass;
    if (!at.every(Number.isFinite) || (group && at.some((x,i)=>Math.abs(x-group.centre[i])>1e-4)))
      throw Error('Fragment position mismatch');
    return {t,at,independent:!!group};
  });
  return {car,kg,nodeIds,first:frames.findIndex(f=>f.independent),frames};
}

export async function captureRelease(folder,out,car,{open,evaluate,rigDigest,grabTo}) {
  const bytes = readFileSync(join(folder,'offset.nodes.json'));
  const trace = JSON.parse(bytes);
  const q = new URLSearchParams(trace.query);
  if (q.get('pairTest')!=='offset' || q.get('nodeTrace')!=='1'||q.get('review')!=='1')
    throw Error('Expected offset review');
  const {frames,...event} = followRelease(trace.data,car);
  if (event.first<1) throw Error('Missing attached pose');
  await open(trace.query+'&record=1&clean=1&survey=1');
  if (rigDigest() !== trace.rigDigest) throw Error('Different assembly');
  mkdirSync(out,{recursive:true});
  const shots=[];
  for(let i=1;i<=Math.min(frames.length-1,event.first+38);i++) {
    const st=await evaluate('window.__rec.frame(window.__rec.rate)');
    const pose = poseHash(trace.data[i]);
    if (st.failed || st.t!==frames[i].t || poseHash(await evaluate('window.__pairSample'))!==pose)
      throw Error(st.failed || 'Different physical pose at '+i);
    if (i<event.first-32) continue;
    const {at,t,independent}=frames[i], sign=car?-1:1;
    const view={eye:[at[0]+sign*2.5,at[1]+.87,at[2]+sign*1.76],at,up:[0,1,0],fov:.66,isolate:car};
    const shot=await evaluate('window.__rec.redraw('+JSON.stringify(view)+')');
    if (shot.t!==t) throw Error('Moved during inspection');
    const name='part-'+String(shots.length).padStart(3,'0')+'.jpg';
    await grabTo(join(out,name),96);
    shots.push({i,t,pose,independent,view,name,hash:sha(readFileSync(join(out,name)))});
  }
  writeFileSync(join(out,'release.json'),JSON.stringify({...event,shots,rigDigest:trace.rigDigest,nodesHash:sha(bytes)}));
}
