// Thin typed layer over the shared Rust host logic (engine-fracture): GLB parsing, scene
// building and hull cooking. In the browser these bindings are part of the World module
// (engine-world-wasm links engine-fracture-wasm), so a scene goes to the World that steps
// it (lab-world.mjs) without a copy; Node (the unit tests) loads engine-fracture-wasm
// alone. The native Metal viewer runs the same Rust.
// Build: see fracture/README.md (wasm-pack ... --out-dir ../engine-webgpu/generated/world-wasm).
const node=!!globalThis.process?.versions?.node;
const mod=node?await import('../generated/fracture-wasm/engine_fracture_wasm.js'):await import('../generated/world-wasm/engine_world_wasm.js');
const {Asset,Scene,nearMissSettings,HullArena:RustArena,hullView:rustHullView,hullBase,samples,packSamples,packSampleJson,colliderWorldVertices,colliderWorldBounds,preloadDone,scaleBondSprings,Orbit,IndexedMesh,floorVertices}=mod;
if(node){const {readFileSync}=await import('node:fs');mod.initSync({module:readFileSync(new URL('../generated/fracture-wasm/engine_fracture_wasm_bg.wasm',import.meta.url))})}
// The build Broadside also loads: its Asyncify one where the browser has no JSPI (Safari).
else{const {JSPI}=await import('./gpu-wait.mjs');await mod.default({module_or_path:new URL(`../generated/world-wasm/engine_world_wasm_bg${JSPI?'':'.asyncify'}.wasm`,import.meta.url)})}
// The lab's runs on World (browser only: engine-world-wasm lab.rs, over engine-world's
// `rubble::lab`): a run of the page's choices, each stress model's own fracture switches,
// the default physics rate.
export const LabRun=mod.LabRun;
export const labFractureDefaults=bonds=>mod.labFractureDefaults?.(bonds)??null;
export const labDefaultPhysicsHz=()=>mod.labDefaultPhysicsHz?.()??60;
// Destruction approaches side by side (engine-world-wasm compare.rs, over engine-world's
// `rubble::play::compare`): the catalogue, a scenario's scene pack, its lab def under an approach.
export const compareCatalog=()=>mod.compareCatalog();
export const comparePack=scenario=>mod.comparePack(scenario);
export const compareDef=(scenario,approach)=>mod.compareDef(scenario,approach);

export {nearMissSettings,hullBase,preloadDone,scaleBondSprings,Orbit,IndexedMesh,floorVertices,packSampleJson};
export const SAMPLES=samples();
// Scene packs built in Rust (the Wrecking Yard): {key, group, menu, label}; packSampleJson(key) is the pack.
export const PACK_SAMPLES=packSamples();

// A parsed fracture GLB: the Rust Asset plus the fields the lab shows.
export function parseFractureGlb(buffer){
 const handle=new Asset(new Uint8Array(buffer)),summary=handle.summary();
 return {handle,...summary,bytes:handle.bytes,materialCount:handle.materialCount,levels:Array.from(handle.levels()),
  levelFragments:level=>handle.levelFragments(level),initialLevel:preferred=>handle.initialLevel(preferred),metadataJson:()=>handle.metadataJson()};
}

// A Rust Scene as the object the hosts use: small fields as plain values,
// render streams and the hull arena as typed arrays; per-body records are
// decoded on first use (diagnostics and tests only).
export function sceneObject(handle){
 const scene={handle,...handle.meta(),hullData:handle.hullData(),vertices:handle.vertices(),lines:handle.lines(),
  projectileVertices:handle.projectileVertices(),roadVertices:handle.roadVertices(),propVertices:handle.propVertices()};
 let bodies,colliders,joints;
 Object.defineProperties(scene,{
  bodies:{get:()=>bodies??=handle.bodies(),enumerable:true},
  colliders:{get:()=>colliders??=handle.colliders(),enumerable:true},
  joints:{get:()=>joints??=handle.joints(),enumerable:true},
 });
 return scene;
}

// The Rust scene of a host scene object (plain JS scenes are converted once).
export function sceneHandle(scene){
 if(scene.handle)return scene.handle;
 const {hullData,...rest}=scene;
 return Scene.fromJs(rest,hullData?Uint32Array.from(hullData):undefined);
}

export const buildScene=(asset,level,{maxHullVertices}={})=>sceneObject(Scene.fromAsset(asset.handle,level,maxHullVertices));
export const buildCuboidHouse=({colliders='box',pitchDeg}={})=>sceneObject(Scene.cuboidHouse(colliders==='hull',pitchDeg));
export const buildPackScene=bytes=>sceneObject(Scene.fromPack(new Uint8Array(bytes)));
// The glass tower and its pavilion (engine-fracture glass_tower.rs) as scene-pack bytes.
export const glassTowerPack=()=>Scene.glassTowerPack();
// The district scenes (engine-fracture district.rs): their list, and one as a pack's bytes.
export const districtScenes=()=>JSON.parse(Scene.districtScenes());
export const districtPack=key=>Scene.districtPack(key);
export const buildPairScene=({a='box',b='box',count=4096}={})=>sceneObject(Scene.pairs(a,b,count));
// Copies of one house: {columns, rows} grid/row, {suburb:true}, or null.
export const layoutScene=(one,layout,procedural=false)=>sceneObject(sceneHandle(one).layout(layout??null,procedural));
export const withoutJoints=scene=>sceneObject(sceneHandle(scene).withoutJoints());
// The CCD showcase (engine-fracture towers.rs): `columns × rows` copies of a pack
// scene (one tower), `gap` m streets, a `radius` m `mass` kg ball; and its volley,
// [{step, origin, dir, label}] relative to the step it starts at.
export const buildTowersScene=(one,{columns=2,rows=2,gap=6,radius,mass}={})=>sceneObject(sceneHandle(one).towers(columns,rows,gap,radius,mass));
export const towersVolley=(scene,{raking=8,base=16,every=45}={})=>sceneHandle(scene).volley(raking,base,every);
// Parked cars and pedestrians on the block's streets (engine-fracture props.rs),
// a meteor onto a tower, and base shots that topple one over its street.
export const withCity=scene=>sceneObject(sceneHandle(scene).withCity());
export const meteorShot=scene=>sceneHandle(scene).meteorShot();
export const toppleShots=(scene,{tower=0,shots=12,every=20}={})=>sceneHandle(scene).toppleShots(tower,shots,every);
export const withBondStrength=(scene,scale)=>sceneObject(sceneHandle(scene).withBondStrength(scale));
export const withProjectileRadius=(scene,scale)=>sceneObject(sceneHandle(scene).withProjectileRadius(scale));
export const withCapacity=(scene,partial)=>sceneObject(sceneHandle(scene).withCapacity(partial));
export const withParams=(scene,partial)=>sceneObject(sceneHandle(scene).withParams(partial));
export const wakeAll=scene=>sceneObject(sceneHandle(scene).wakeAll());

// World vertices / AABB of a collider at a body pose (default: the scene pose).
export function colliderVertices(scene,c,body=scene.bodies[c.body]){
 const v=colliderWorldVertices(scene.hullData,c,body.p,body.q??[0,0,0,1]);
 return Array.from({length:v.length/3},(_,i)=>[v[3*i],v[3*i+1],v[3*i+2]]);
}
export function colliderBounds(scene,c,body=scene.bodies[c.body]){
 const b=colliderWorldBounds(scene.hullData,c,body.p,body.q??[0,0,0,1]);
 return {lo:[b[0],b[1],b[2]],hi:[b[3],b[4],b[5]]};
}

// Hull arena (engine-schema HullArena): cook baked faces, recentre, insert.
export class HullArena{
 constructor({maxVertices}={}){this.rust=new RustArena(maxVertices)}
 // topology: {sizes, indices}; returns collider fields {params, localPos} and the hull's vertex count.
 append(vertices,topology,{sourceScale}={}){
  return this.rust.appendHull(Float64Array.from(vertices.flat()),Uint32Array.from(topology.sizes),Uint32Array.from(topology.indices),sourceScale);
 }
 release(base){return this.rust.release(base)}
 refs(base){return this.rust.refs(base)}
 takeDirty(){const d=this.rust.takeDirty();return Array.from({length:d.length/2},(_,i)=>[d[2*i],d[2*i+1]])}
 markAllDirty(){this.rust.markAllDirty()}
 get data(){return this.rust.data}
 get records(){return this.rust.records}
 get freeRecords(){return this.rust.freeRecords}
 get maxVertices(){return this.rust.maxVertices}
}
export const appendHull=(arena,vertices,topology,options)=>arena.append(vertices,topology,options);

// Decoder mirroring the Slang accessors (tests, CPU oracles).
export function hullView(data,base){
 const h=rustHullView(data,base);
 return {...h,vertex:i=>h.vertices[i],plane:k=>h.planes[k],face:k=>h.faces[k],edge:k=>h.edges[k],adjacency:i=>h.adjacency[i]};
}
