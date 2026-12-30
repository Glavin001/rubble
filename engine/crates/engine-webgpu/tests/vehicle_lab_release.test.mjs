import assert from 'node:assert/strict';
import test from 'node:test';
import { followRelease } from '../vehicle-lab-release.mjs';

test('track the same material through separation even when fragment list order changes',()=>{
  const n=Array(28).fill(0);
  n[3]=1;n[12]=4;n[15]=3;n[24]=10;
  const part={nodes:2,nodeIds:[1,0],kg:4,centre:[13,0,0]};
  const dust={nodes:1,nodeIds:[0],kg:1};
  const rows=[[],[dust,part],[{...part,nodeIds:[0,1]},dust],[]].map((fragments,t)=>({t,cars:[{}, {n,retention:{fragments}}]}));
  const event=followRelease(rows,1);
  assert.equal(event.first,1);
  assert.deepEqual(event.frames.map(f=>f.independent),[false,true,true,false]);
  assert.deepEqual(event.frames[0].at,[13,0,0]);
  assert.throws(()=>followRelease(rows,0),/No multi-node/);
  n[15]=2;
  assert.throws(()=>followRelease(rows,1),/mass/);
  part.nodeIds=[1,1];
  assert.throws(()=>followRelease(rows,1),/membership/);
});
