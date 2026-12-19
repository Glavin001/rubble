// Use the vehicle fracture mapper to independently reconstruct the recording's
// connectivity. Never count the spring probe as part of the sheet.
import { sheetGraph } from '../../crates/engine-webgpu/fragment-skin.mjs';

export function checkGraph(c) {
  const nodes=c.frames[0].positions.slice(0,c.frames[0].sheet.owners.length);
  const incident=nodes.map(()=>[]), lengths=[], beams=[[]];
  c.links.forEach(([a,b,role],i)=>{
    if(role!=='Sheet')return;
    incident[a].push(i);incident[b].push(i);beams.push([a,b]);
    lengths[i]=Math.hypot(...nodes[a].map((x,j)=>x-nodes[b][j]));
  });
  const start=[0];
  for(const row of incident)start.push(start.at(-1)+row.length);
  const graph=sheetGraph({
    nodeRest:new Float32Array(nodes.flat()),nodeCount:nodes.length,
    nodeBeamStart:start,nodeBeamList:new Uint32Array(incident.flat()),beamRest0:lengths,
  },{
    nodes:[[],...nodes.map(([x,y,z],i)=>[i,x,-z,y])],beams,triangles:[[],...c.faces]
  });
  for(const [j,f] of c.frames.entries()){
    if(j!==f.step)throw Error('Missing tear step '+j);
    const seen=new Set();
    for(const id of graph.ids){
      if(seen.has(id))continue;
      const piece=new Set([id]);
      for(const n of piece){
        seen.add(n);
        if(f.sheet.owners[n]!==id)throw Error('Wrong fragment at step '+j);
        for(const [a,b,k] of graph.links){
          if(f.broken.includes(k))continue;
          if(n===a)piece.add(b);
          if(n===b)piece.add(a);
        }
      }
    }
  }
}

// Runs in the replay page. Measure indexed triangles, including every child
// of a subdivided face, in the initial material frame. Ignore probe hardware.
export function checkSkins(){
  let checked=0;
  for(const c of [...data.cases,data.previousSeam]){
    if(!c?.frames[0].sheet)continue;
    const original=JSON.stringify(c);
    const seen=new Set();
    for(const f of c.frames){
      const s=f.sheet, key=JSON.stringify(s);
      if(seen.has(key))continue;
      seen.add(key);
      const contact=SpecimenSurface.contactFaces(c,f);
      const allowed=new Set(contact.map(t=>t.join()));
      for(const divisions of [1,8]){
        const {v,pose,sectorNodes,paintIndexCount}=SpecimenSurface.geometry(c,f,divisions);
        const points=pose(f.positions), owner=s.owners.slice();
        sectorNodes.forEach((ids,j)=>{
          const patch=s.sectors[Math.floor(j/6)],k=j%6;
          const group=s.owners[c.faces[patch.face][Math.floor(k/2)]];
          if(patch.supports[k].some(n=>s.owners[n]!==group))throw Error('Wrong lip attachment');
          ids.forEach((id,i)=>{
            owner[id]=group;
            if(Math.hypot(...points[id].map((x,d)=>x-patch.triangles[k][i][d]))>1e-8)throw Error('Lost lip');
          });
          allowed.add(ids.join());
        });
        if(paintIndexCount!==3*divisions**2*(s.paint.length+sectorNodes.length))throw Error('Wrong skin density');
        let area=0;
        for(let i=0;i<paintIndexCount;i+=3){
          const owners=new Set();
          const [a,b,d]=Array.from(v.indices.slice(i,i+3),id=>{
            const bind=v.bindNodes.slice(3*id,3*id+3);
            if(!allowed.has(bind.join()))throw Error('Unsupported paint');
            for(const node of bind)owners.add(owner[node]);
            return Array.from(v.positions.slice(3*id,3*id+3));
          });
          if(owners.size!==1)throw Error('Bridged tear');
          // All original coupon vertices are in the XY plane.
          area+=Math.abs((b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0]))*500000;
        }
        if(Math.abs(area-s.kept_mm2)>.2)throw Error('Sheet area '+area+' vs '+s.kept_mm2);
        checked++;
      }
    }
    if(JSON.stringify(c)!==original)throw Error('Density changed the recording');
  }
  return {checkedSkins:checked};
}
