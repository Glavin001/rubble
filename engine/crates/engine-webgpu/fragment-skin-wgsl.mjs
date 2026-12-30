// The panel-local graph is at most 32 nodes. Static topology and weights
// come from sheetGraph and sheetBinds. No GPU counts control these loops.
export const FRAGMENT_WGSL = /* wgsl */ `
struct Panel {
  p: array<vec4f,32>, labels: array<u32,32>, org: vec3f, split: u32,
  reset: u32, previous: u32, axes:array<vec4u,32>
}
@group(0) @binding(0) var<storage, read_write> sheet: Panel;
@group(0) @binding(1) var<storage, read> structure: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<vec4f>;
@group(0) @binding(3) var<storage, read> beams: array<vec4f>;
@group(0) @binding(4) var<storage, read> misc: array<vec4f>;
@group(0) @binding(5) var<uniform> params: array<vec4u,2>;
@group(0) @binding(6) var<uniform> fx: array<vec4f,2>;

fn broken(id:u32) -> bool {
  if(id == 0xffffffffu){return false;}
  return beams[(params[1].z+id)*2u+1u].z!=0.0;
}

// Rows of a boolean adjacency matrix. Warshall closure unions all rows
// containing a path to k with row k. Never use compact debris IDs here.
var<private> reach:array<u32,32>;
fn closeGraph(n:u32) {
  for(var k=0u;k<n;k++){
    for(var i=0u;i<n;i++){
      if((reach[i]&(1u<<k))!=0u){reach[i]|=reach[k];}
    }
  }
}
@compute @workgroup_size(1)
fn patches(){
  let n=structure[0]; let edges=structure[1];let faces=structure[2];
  let start=4u+2u*n;
  sheet.org=misc[params[0].w].xyz;
  for(var i=0u;i<n;i++){
    let k=(structure[4u+i]+params[0].y)*3u;
    sheet.p[i]=vec4f(nodes[k].xyz+nodes[k+1u].xyz*fx[1].x,0);
    reach[i]=1u<<i;
  }
  var failures=0u;
  for(var e=0u;e<edges;e++){
    let j=start+3u*e;
    if(broken(structure[j+2u])){failures++;continue;}
    let a=structure[j];let b=structure[j+1u];
    reach[a]|=1u<<b; reach[b]|=1u<<a;
  }
  let old=sheet.previous;
  sheet.reset=select(0u,1u,failures<old);
  // Within a run failure flags only accumulate. Rebuild topology on
  // changes alone. Positions above still drive carry on every draw.
  if(failures==old){return;}
  sheet.previous=failures;
  sheet.split=0u;
  if(failures==0u){return;}
  closeGraph(n);
  var prior:array<u32,32>;
  for(var i=0u;i<n;i++){prior[i]=select(0u,sheet.labels[i],old<failures && old>0u);}
  // Face islands use shared live edges (or existing point joints at
  // rest). Remove faces as they are queued, so each enters exactly once.
  let overlap=max(1u,structure[3]); // Old tables set the reserved word to zero.
  var pending:array<u32,256>;
  var queue:array<u32,256>;
  var choice:array<u32,32>;
  var scores:array<u32,32>;
  for(var t=0u;t<faces;t++){
    let j=start+edges*3u+6u*t;
    if(broken(structure[j+3u])||broken(structure[j+4u])||broken(structure[j+5u])){continue;}
    let a=structure[j];let b=structure[j+1u];let c=structure[j+2u];
    if(reach[a]!=reach[b]||reach[b]!=reach[c]){continue;}
    pending[t]=(1u<<a)|(1u<<b)|(1u<<c);
  }
  for(var root=0u;root<faces;root++){
    if(pending[root]==0u){continue;}
    queue[0]=pending[root]; pending[root]=0u;
    var size=1u;
    var votes:array<u32,32>;
    for(var h=0u;h<size;h++){
      let bits=queue[h];
      for(var mask=bits;mask!=0u;mask=mask&(mask-1u)){votes[firstTrailingBit(mask)]++;}
      for(var k=root+1u;k<faces;k++){
        if(countOneBits(bits&pending[k])>=overlap){
          queue[size]=pending[k]; size++; pending[k]=0u;
        }
      }
    }
    // A tip can belong to more than one patch. The largest incident
    // fan wins, then total faces, then earliest source face. Size <= 256.
    for(var i=0u;i<n;i++){
      let score=(votes[i]<<9u)+size;
      if(votes[i]>0u && score>scores[i]){scores[i]=score;choice[i]=root;}
    }
  }
  // Intersect with the preceding labels so that losing a fan never
  // hands its paint to the other side of an already open crack.
  for(var i=0u;i<n;i++){
    let a=structure[4u+n+i];
    let k=select(i,a,reach[i]==reach[a] && prior[i]==prior[a]);
    var first=k;
    if(scores[k]>0u){
      for(var j=0u;j<k;j++){
        if(scores[j]>0u && choice[j]==choice[k] && prior[j]==prior[k]){first=j;break;}
      }
    }
    sheet.labels[i]=first;
    if(first!=sheet.labels[0]){sheet.split=1u;}
  }
  // One frame per patch. Neighbours can have very different support
  // lists, even when their surviving position weights agree.
  if(sheet.split==0u){return;}
  for(var label=0u;label<n;label++){
    if(sheet.labels[label]!=label){continue;}
    var ids=vec3u(label);
    for(var k=0u;k<3u;k++){
      var best=-1.0;
      let axis=point(ids.y)-point(ids.x);
      for(var i=0u;i<n;i++){
        if(sheet.labels[i]!=label){continue;}
        let d=point(i)-point(ids.x);
        let v=select(d,cross(axis,d),k==2u);
        let m=select(dot(v,v),0.0,k==0u);
        if(m>best||(m==best && structure[4u+i]<structure[4u+ids[k]])){
          ids[k]=i;best=m;
        }
      }
    }
    sheet.axes[label]=vec4u(ids,0u);
  }
}

struct Vertex { pos:vec3f, tear:u32, normal:vec3f, wear:u32 }
struct Release {
  mask:u32, owner:u32, norm:f32, rim:u32,
  ids:vec4u, x:vec4f, z:vec4f, offset:vec4f, normal:vec4f
}
@group(0) @binding(7) var<storage, read> bind:array<u32>;
@group(0) @binding(8) var<storage, read_write> history:array<Release>;
@group(0) @binding(9) var<storage, read_write> live:array<Vertex>;
@group(0) @binding(10) var<storage, read_write> triangles:array<u32>;
@group(0) @binding(11) var<storage, read_write> floorList:array<u32>;

fn unit(d:vec3f)->vec3f{return d*inverseSqrt(max(dot(d,d),1e-30));}
fn point(i:u32)->vec3f{return sheet.p[i].xyz;}
fn basis(ids:vec3u)->mat3x3f{
  let x=unit(point(ids.y)-point(ids.x));
  let z=cross(x,unit(point(ids.z)-point(ids.x)));
  if(dot(z,z)<=1e-8){return mat3x3f(x,vec3f(0),vec3f(0));}
  let w=unit(z);
  return mat3x3f(x,cross(w,x),w);
}
fn rotate(r:Release,v:vec3f)->vec3f{
  let now=basis(r.ids.xyz);
  let x=r.x.xyz; let z=r.z.xyz;
  if(dot(z,z)>0.5 && dot(now[2],now[2])>0.5){
    return now*(transpose(mat3x3f(x,cross(z,x),z))*v);
  }
  if(dot(x,x)<0.5||dot(now[0],now[0])<0.5){return v;}
  let c=dot(x,now[0]);let a=cross(x,now[0]);
  if(c < -0.999999){
    let axis=unit(cross(x,select(vec3f(1,0,0),vec3f(0,1,0),abs(x.x)>0.8)));
    return 2.0*dot(axis,v)*axis-v;
  }
  return v+cross(a,v)+cross(a,cross(a,v))/(1.0+c);
}
fn weight(j:u32)->f32{return max(bitcast<f32>(bind[j+1u]),0.0);}
fn center(at:u32,end:u32,r:Release)->vec3f{
  let p=point(r.ids.x);var d=vec3f(0);
  for(var j=at;j<end;j+=2u){
    let k=bind[j];
    if((r.mask&(1u<<k))!=0u){d+=(point(k)-p)*(weight(j)/r.norm);}
  }
  return p+d;
}
fn carryPatch(i:u32){
  let j=4u+4u*i;let vi=bind[j];let at=bind[j+1u];let end=at+2u*bind[j+2u];
  var r=history[i];
  let activeMask=select(r.mask,0xffffffffu,r.mask==0u);
  var first=0xffffffffu;var mixed=false;
  for(var t=at;t<end;t+=2u){
    let k=bind[t];if((activeMask&(1u<<k))==0u){continue;}
    if(first==0xffffffffu){first=sheet.labels[k];}
    mixed=mixed||sheet.labels[k]!=first;
  }
  var p=live[vi].pos-sheet.org;var normal=live[vi].normal;
  if(r.mask!=0u){
    mixed=mixed||sheet.labels[r.ids.x]!=first||sheet.labels[r.ids.y]!=first||sheet.labels[r.ids.z]!=first;
    p=center(at,end,r)+rotate(r,r.offset.xyz);
    normal=rotate(r,r.normal.xyz);
    live[vi].pos=p+sheet.org; live[vi].normal=normal;
  }
  if(!mixed){history[i].owner=first;return;}
  // The order is the source binding's order. Only positive position
  // weights vote. Resolve equal sums by the lowest vehicle node index.
  var votes:array<f32,32>;var best=0.0;
  for(var t=at;t<end;t+=2u){
    let k=bind[t];if((activeMask&(1u<<k))==0u){continue;}
    let label=sheet.labels[k]; votes[label]+=weight(t); best=max(best,votes[label]);
  }
  var winner=0xffffffffu;
  for(var t=at;t<end;t+=2u){
    let k=bind[t];if((activeMask&(1u<<k))==0u||weight(t)==0.0){continue;}
    if(votes[sheet.labels[k]]==best && structure[4u+k]<winner){winner=structure[4u+k];r.owner=sheet.labels[k];}
  }
  r.mask=0u;
  for(var t=at;t<end;t+=2u){
    let k=bind[t];if((activeMask&(1u<<k))==0u||sheet.labels[k]!=r.owner){continue;}
    r.mask|=1u<<k;
  }
  r.norm=best;r.ids=sheet.axes[r.owner];
  let frame=basis(r.ids.xyz);
  r.x=vec4f(frame[0],0);r.z=vec4f(frame[2],0);
  r.offset=vec4f(p-center(at,end,r),0);r.normal=vec4f(normal,0);
  history[i]=r;
}

// See rim-tear.mjs. Only the two intact adjacent triangles can supply
// the local frames. Once a side loses support, leave motion to carryPatch.
// Keep the actual cut until reset even when the lips close again.
fn rimLip(i:u32, h:u32){
  let key=bind[h];
  if(!broken((key>>1u)-1u)){return;}
  for(var j=4u;j<10u;j++){if(broken(bind[h+j])){return;}}
  let axis=vec3u(bind[h+1u],bind[h+2u],bind[h+3u]);
  let label=sheet.labels[axis.x];
  if(sheet.labels[axis.y]!=label||sheet.labels[axis.z]!=label){return;}
  if(sheet.split!=0u && history[i].owner!=label){return;}
  let frame=basis(axis);
  if(dot(frame[2],frame[2])<0.5){return;}
  let t=bitcast<f32>(bind[h+10u]);
  let blend=bitcast<f32>(bind[h+11u]);
  let offset=bitcast<vec3f>(vec3u(bind[h+12u],bind[h+13u],bind[h+14u]));
  let normal=bitcast<vec3f>(vec3u(bind[h+15u],bind[h+16u],bind[h+17u]));
  let p=mix(point(axis.x),point(axis.y),t)+frame*offset;
  let vi=bind[4u+4u*i];
  live[vi].pos=mix(live[vi].pos,p+sheet.org,blend);
  live[vi].normal=unit(mix(live[vi].normal,frame*normal,blend));
  history[i].rim=key;
}

@compute @workgroup_size(64)
fn carry(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if(i>=bind[0]){return;}
  if(sheet.reset!=0u){history[i].mask=0u;history[i].rim=0u;}
  if(sheet.split!=0u){carryPatch(i);}
  if(bind[7]!=0u && sheet.previous!=0u){
    let h=bind[bind[7]+i];
    if(h!=0u){rimLip(i,h);}
  }
}

@compute @workgroup_size(64)
fn cut(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  let rim=bind[7]!=0u && sheet.previous!=0u;
  if(i>=bind[2]||(!rim && sheet.split==0u && sheet.reset==0u)){return;}
  let j=bind[3]+i*4u;
  let dst=bind[j];let ia=bind[j+1u];let ib=bind[j+2u];let ic=bind[j+3u];
  var hide=sheet.split!=0u && (history[ia].owner!=history[ib].owner||history[ia].owner!=history[ic].owner);
  if(rim){
    let x=history[ia].rim;let y=history[ib].rim;let z=history[ic].rim;
    // Two sides of the *same* failed edge differ by exactly the low bit.
    hide=hide||((x^y)==1u)||((y^z)==1u)||((z^x)==1u);
  }
  let a=bind[4u+ia*4u];let b=select(bind[4u+ib*4u],a,hide);let c=select(bind[4u+ic*4u],a,hide);
  if(i<bind[1]){triangles[dst]=a;triangles[dst+1u]=b;triangles[dst+2u]=c;}
  else{floorList[dst]=a;floorList[dst+1u]=b;floorList[dst+2u]=c;}
}
`;
