import assert from 'node:assert/strict';
import test from 'node:test';
import { poseWords, bindPose } from '../vehicle-lab-cpu-pose.mjs';

function example() {
  const sample = {cars:[{n:[0,0,0,7, 0,0,0,0, 0,0,0,0, 1,2,3,0]},
    {n:[0,0,0,11, 0,0,0,0, 0,0,0,0, -4,5,6,0]}]};
  const frame = {ms:42, cars:[{after:[2,4,7],velocity:[3,1,2],beams:[1,-.5]},
    {after:[2,4,7],velocity:[0,1,0],beams:[-.25,2]}]};
  return {sample,frame};
}
test('use each vehicle origin, mass, velocity and its own beam damage', () => {
  const {sample, frame} = example();
  const [a,b] = poseWords(sample,frame,[2,2]);
  assert.deepEqual([...a.nodes.slice(0,7)],[1,2,4,7,3,1,2]);
  assert.deepEqual([...b.nodes.slice(0,7)],[6,-1,1,11,0,1,0]);
  assert.deepEqual([0,6,8,14].map(i=>a.beams[i]),[1,0,.5,1]);
  assert.deepEqual([0,6,8,14].map(i=>b.beams[i]),[.25,1,2,0]);
  assert.equal(sample.cars[0].n[0],0);
});

test('reject wrong counts and nonfinite positions, velocities or rest lengths', () => {
  for (const prop of ['after','velocity','beams']) {
    const {sample,frame}=example();
    frame.cars[1][prop][0]=NaN;
    assert.throws(()=>poseWords(sample,frame,[2,2]));
    frame.cars[1][prop]=[];
    assert.throws(()=>poseWords(sample,frame,[2,2]));
  }
});

test('an offline redraw never writes solver buffers or advances a running world', () => {
  const {sample,frame}=example();
  const writes=[];
  const device={createBuffer:()=>({private:true}),queue:{writeBuffer:(buf,offset)=>writes.push([buf.private,offset])}};
  const world={stepCount:()=>0,explicitNodesBuffer:()=>({size:96}), explicitBeamsBuffer:()=>({size:128}),explicitMiscBuffer:()=>({})};
  const w={device,world,cars:{setSolver(){}},n:2,blend:{},spans:[0,0,1,2],entries:[{visuals:[{visual:{beamRest0:[1,2]}}]}],typeOf:()=>0,skinGen:0};
  globalThis.GPUBufferUsage={STORAGE:1,COPY_DST:2};
  try {
    bindPose(w,sample,frame);
    assert.deepEqual(writes,[[true,0],[true,0],[true,48],[true,64]]);
    assert.equal(w.skinGen,1);
    assert.throws(()=>bindPose(w,sample,frame),/ordered/);
    world.stepCount=()=>1;
    assert.throws(()=>bindPose(w,sample,{...frame,ms:94}),/fresh/);
  } finally {delete globalThis.GPUBufferUsage;}
});
