import test from 'node:test';
import assert from 'node:assert/strict';
import { rimEdges, rimTable } from '../rim-tear.mjs';
import { fractureTables } from '../fragment-skin.mjs';

// a-b is the rim. Both intact sides reach one another around tip c via d-e.
// Global face components alone cannot represent this fracture.
function fixture() {
  const names = ['a','b','c','d','e'];
  const nodeRest = [-1,1,0, 1,1,0, 0,0,0, -1,-.25,0, 1,-.25,0];
  const nodes = names.map((n,i) => [n,nodeRest[i*3],-nodeRest[i*3+2],nodeRest[i*3+1]]);
  const faces = [[0,1,2],[0,2,3],[1,2,4],[2,3,4]];
  const pairs = [[0,1],[0,2],[1,2],[2,3],[2,4],[3,0],[1,4],[3,4]];
  const beams = pairs.map(([a,b],i) => [names[a],names[b],{rubbleBreakAtExpansion:i===0}]);
  const part = { nodes:[[],...nodes], beams:[[],...beams], triangles:[[],...faces.map(f=>f.map(i=>names[i]))] };
  const graph = { ids:[0,1,2,3,4], links:pairs.map(([a,b],i)=>[a,b,i]), faces };
  const incident = graph.ids.map(i=>graph.links.filter(([a,b])=>a===i || b===i).map(r=>r[2]));
  const positions = Float32Array.of(-0.02,1,.05, .02,1,.05, 0,0,.05, 2,3,.05);
  const normals = Float32Array.from(positions, (_,i) => Number(i%3===2));
  const v = {
    nodeRest, nodeCount:5, nodeBeamStart:[0,...incident.map((_,i)=>incident.slice(0,i+1).flat().length)],
    nodeBeamList:Uint32Array.from(incident.flat()), beamRest0:pairs.map(()=>1),
    positions, normals, vertexCount:4, wtStart:[0,1,2,3,4], wtNode:[0,1,2,4],
    wtW:[1,0,0, 1,0,0, 1,0,0, 1,0,0],
    sheetFracture:{part, meshes:[positions]},
  };
  return { part, graph, v };
}

test('only a primary, tensile boundary with a live support triangle on both lips qualifies', () => {
  const {part,graph,v} = fixture();
  const edges = () => rimEdges(part,graph,v.nodeRest);
  assert.equal(edges().length,1);
  const [e] = edges();
  assert.deepEqual(e.left.ids,[2,0,3]);
  assert.deepEqual(e.right.ids,[2,1,4]);
  assert.deepEqual([...e.left.links,...e.right.links].sort(),[1,2,3,4,5,6]);
  part.beams[1][2].breakGroupType = 1;
  assert.equal(edges().length,0);
  delete part.beams[1][2].breakGroupType;
  graph.faces.splice(2,1);
  assert.equal(edges().length,0);
  assert.throws(()=>rimTable([0], part, graph, v),/No supported/);
});

test('opt-in preserves draw lists, signed keys distinguish a single seam from other cuts', () => {
  const {v} = fixture();
  const table = () => fractureTables(v, [0,1,2], [1,0,2])[0].table;
  const control = table();
  assert.equal(control[7],0);
  v.sheetFracture.rimTear = true;
  const t = table();
  control[7] = control.length;
  assert.deepEqual(t.slice(0,control.length),control);
  const [a,b,tip,elsewhere] = t.slice(t[7],t[7]+4);
  assert.ok(a && b);
  assert.equal(t[a]^t[b],1);
  assert.equal((t[a]>>1)-1,0);
  assert.equal(tip,0);
  assert.equal(elsewhere,0);
  assert.ok(t[a] > 1 && t[b] > 1);
});

test('lip samples reconstruct original thickness and move only with their own intact support', () => {
  const {v,part,graph} = fixture();
  v.sheetFracture.rimTear = true;
  const [edge] = rimEdges(part,graph,v.nodeRest);
  const [{table}] = fractureTables(v,[0,1,2],[2,0,1]);
  const f = new Float32Array(table.buffer);
  function reconstruct(i, translation) {
    const base = table[table[7]+i];
    const side = table[base]&1 ? edge.right : edge.left;
    const [tip,end] = side.ids;
    const t = f[base+10];
    assert.equal(t,1);
    assert.ok(f[base+11] > .99 && f[base+11] <= 1);
    return [0,1,2].map(k => {
      const p = v.nodeRest[tip*3+k]*(1-t)+v.nodeRest[end*3+k]*t;
      return p+translation[k]+side.axes.reduce((acc, axis, j)=>acc+axis[k]*f[base+12+j],0);
    });
  }
  for (const i of [0,1]) {
    for (const shift of [[0,0,0],[.25,-.2,.6]]) {
      const point = reconstruct(i,shift);
      for (let j=0;j<3;j++) assert.ok(Math.abs(point[j]-shift[j]-v.positions[3*i+j]) < 1e-6);
    }
  }
});

test('hood hem beyond the free edge stays on its own lip with its rest offset', () => {
  const {v,part,graph} = fixture();
  v.positions[1] = 1.01;
  v.positions[4] = 1.01;
  // The optional bumper path keeps its original projection.
  const table = () => fractureTables(v,[0,1,2],[2,0,1])[0].table;
  v.sheetFracture.rimTear = true;
  const control = table();
  assert.equal(control[control[7]],0);
  delete v.sheetFracture.rimTear;
  v.sheetFracture.hoodRim = true;
  const t = table(), f = new Float32Array(t.buffer);
  const [left,right,tip,far] = t.slice(t[7],t[7]+4);
  assert.equal(t[left]^t[right],1);
  assert.equal(tip,0);
  assert.equal(far,0);
  const [edge] = rimEdges(part,graph,v.nodeRest);
  for (const [i,p,side] of [[0,left,edge.left],[1,right,edge.right]]) {
    assert.equal(f[p+10],1);
    assert.ok(f[p+11] > .99 && f[p+11] <= 1);
    for (let k=0;k<3;k++) {
      const x = v.nodeRest[3*side.ids[1]+k]+side.axes.reduce((sum,axis,j)=>sum+axis[k]*f[p+12+j],0);
      assert.ok(Math.abs(x-v.positions[3*i+k])<1e-6);
    }
  }
});

test('a nearer intact hood face keeps its paint beside a folded rest surface', () => {
  const {v,part,graph} = fixture();
  // Put d over the projected rim, on the other side of the sheet.
  v.nodeRest.splice(9,3, 0,2,.1);
  const table = new Uint32Array(8);
  table[0] = 1;
  const t = rimTable(table,part,graph,v,true);
  assert.equal(t[t[7]],0);
});
