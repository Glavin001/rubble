// A range page: one baked Shardwright GLB shot apart with cannonballs. The scene (the
// structure as a threshold destructible, the script, the camera and the slow-motion rate) is
// Rust's (engine-world-wasm `range` with `broadside` or `timber_yard` on top), stepped on the
// wasm module's own WebGPU device; the page builds the structure's render scene from the
// same GLB (fracture/wasm.mjs), uploads each frame's poses and draws them with the fracture
// lab's renderer. `window.__film` renders the take frame by frame at a fixed clock rate for
// recording (record-broadside.mjs). Broadside (broadside.mjs) and the timber yard
// (timber.mjs) are configurations of it:
//   scene     the engine's scene (`broadside_set_scene`: 0 Broadside, 1 the timber yard)
//   asset     the GLB under fracture/assets/
//   loading   what the status line says while it loads
//   lighter   the hint on a lost device ("the lighter ship")
//   prefs     the localStorage key the panel's state is kept under
//   director  the take (0 or 1) to whether the director's camera starts on
//   view      [eye, target] for the page's own camera when the director's is off
import init,{broadside_init,broadside_device,broadside_can_step,broadside_step_one,broadside_poll,broadside_set_readback_poses,broadside_render_buffers,broadside_ball_slots,broadside_splinter_descriptors,broadside_set_scene,broadside_set_asset,broadside_set_level,broadside_set_take,broadside_error,broadside_panic,broadside_lost,broadside_body_base,broadside_extra_vertices,broadside_extras_version,broadside_splinter_count,broadside_splinter_vertices,broadside_splinter_vertex_offset,broadside_poses,broadside_camera,broadside_time_scale,broadside_set_scripted,broadside_shoot_ray,broadside_stats} from '../generated/world-wasm/engine_world_wasm.js';
// Chrome and Edge 137+ suspend the wasm stack natively (JSPI); elsewhere the Asyncify build
// of the same Rust does, driven by gpu-wait.mjs (as the lab's stress mode).
import {JSPI,bindAsyncify,asyncifyPromising} from './gpu-wait.mjs';
import {parseFractureGlb,buildScene} from './wasm.mjs';
// three.js draws the lab (render-three.mjs); ?renderer=slang: the Slang draw shader it
// replaces (render.mjs), kept for A/B measurements.
const useSlang=new URLSearchParams(location.search).get('renderer')==='slang';
const {createRenderer}=await import(useSlang?'./render.mjs':'./render-three.mjs');

export async function rangePage(cfg){
 const $=id=>document.getElementById(id);
 const canvas=$('view'),status=$('status');
 const setStatus=t=>{status.textContent=t;status.classList.remove('error')};
 // A lost device (either the simulation's or the renderer's) says why, and suggests the
 // lighter level: a phone's browser drops WebGPU when its GPU process runs out of memory or
 // time, and then every call fails ("Unable to make command encoder" in Safari).
 let lostPage='';
 function fail(e){
  console.error(e);
  const lost=[broadside_lost()&&`simulation device lost (${broadside_lost()})`,lostPage&&`render device lost (${lostPage})`].filter(Boolean).join('; ');
  const hint=lost||/command encoder|lost/i.test(String(e?.message??e))?level()>1?` Try ${cfg.lighter}: fracture level 1.`:' The browser dropped WebGPU: reload to retry.':'';
  status.textContent=`${e?.message??e}${lost?` [${lost}]`:''}${hint}`;status.classList.add('error');
 }

 // The most bodies the pose buffer holds beyond the render scene's: the captain, MAX_BALLS
 // balls and the crush splinter budget (range.rs).
 const POSE_FLOATS=28,EXTRA_BODIES=1+256+49152;
 // The fracture level: 0 whole members, 1 pieces, 2 cells.
 const levelPick=$('level');
 // Phones (a coarse pointer) start on the lighter level.
 levelPick.value=new URLSearchParams(location.search).get('level')??(matchMedia('(pointer: coarse)').matches?'1':'2');
 const level=()=>Number(levelPick.value);
 // The script: 0 the scene's first take, 1 raze (`?take=raze`).
 const takePick=$('take');
 takePick.value=new URLSearchParams(location.search).get('take')==='raze'?'1':'0';
 const take=()=>Number(takePick.value);
 const scenes=new Map();

 let device,renderer=null,poseBuffer=null,scene=null,glb=null,asset=null,gpuDirect=false;
 let directorTake=-1,lastShots=-1;
 let running=true,last=0,credit=0,extrasVersion=-1,uploaded=0,frame=Promise.resolve();

 const wasm=await init({module_or_path:new URL(`../generated/world-wasm/engine_world_wasm_bg${JSPI?'':'.asyncify'}.wasm`,import.meta.url)});
 if(!JSPI)bindAsyncify(wasm,wasm.broadside_asyncify_buffer());
 const suspendable=JSPI?f=>WebAssembly.promising(f):asyncifyPromising;
 const why=f=>async(...a)=>{try{return await f(...a)}catch(e){const p=broadside_panic();throw p?new Error(`${p} (${e?.message??e})`):e}};
 const load=why(suspendable(wasm.broadside_load));
 const stepFrames=why(suspendable(wasm.broadside_frame));
 const stats=()=>JSON.parse(broadside_stats());

 // Draw the scene: GPU-direct mode reads World's GPU buffers on the shared device with
 // zero CPU pose loops or readbacks; legacy mode (?renderer=slang) streams poses.
 function draw(alpha,wall){
  if(gpuDirect){
   renderer.setAlpha?.(alpha);
   const s=stats();
   if(s.shots!==lastShots){
    renderer.setBallSlots?.(broadside_ball_slots());
    lastShots=s.shots;
   }
   const v=broadside_extras_version();
   if(v!==extrasVersion){
    const n=broadside_splinter_count();
    if(extrasVersion<0||n<uploaded){
     renderer.resetSplinters?.();
     uploaded=0;
    }
    if(n>uploaded){
     renderer.appendSplinters?.(broadside_splinter_descriptors(uploaded));
     uploaded=n;
    }
    extrasVersion=v;
   }
  }else{
   const poses=broadside_poses(alpha);device.queue.writeBuffer(poseBuffer,0,poses);
   const v=broadside_extras_version();
   if(v!==extrasVersion){
    // New debris only (each piece's vertices depend on its index alone); the whole mesh
    // when it is the first upload or outgrows the buffer.
    const n=broadside_splinter_count();
    if(extrasVersion<0||n<uploaded||!renderer.appendDynamic(broadside_splinter_vertices(uploaded),broadside_splinter_vertex_offset(uploaded)))renderer.setDynamic(broadside_extra_vertices());
    extrasVersion=v;uploaded=n;
   }
  }
  if($('director').checked){const c=broadside_camera(wall);if(c.length)renderer.lookAt([c[0],c[1],c[2]],[c[3],c[4],c[5]])}
  renderer.draw(false);
 }

 async function advance(steps,alpha,wall){
  if(steps>0&&!await stepFrames(steps))throw new Error(broadside_error());
  draw(alpha,wall);
 }

 // Real-time non-blocking step loop on the shared device: queues up to `steps` physics
 // steps without blocking on mapAsync, polls finished readbacks in place, and always draws.
 function stepRealtime(steps){
  broadside_poll();
  let stepped=0;
  for(let i=0;i<steps&&broadside_can_step();i++){
   if(!broadside_step_one())break;
   stepped++;
  }
  broadside_poll();
  return stepped;
 }

 async function open(){
  setStatus(cfg.loading);
  broadside_set_scene(cfg.scene);broadside_set_asset(new Uint8Array(glb));broadside_set_level(level());broadside_set_take(take());
  if(!await load())throw new Error(broadside_error());
  asset??=parseFractureGlb(glb);
  if(!scenes.has(level()))scenes.set(level(),buildScene(asset,level()));
  scene=scenes.get(level());
  const rb=!useSlang?broadside_render_buffers():null;
  gpuDirect=Boolean(rb&&rb.bodies&&rb.chunkBody&&rb.frames);
  poseBuffer?.destroy();poseBuffer=null;
  renderer?.dispose();
  if(gpuDirect){
   broadside_set_readback_poses(false);
   renderer=await createRenderer(device,canvas,{thresholdGpu:rb,shots:0},scene,shoot);
  }else{
   broadside_set_readback_poses(true);
   const bodies=broadside_body_base()+EXTRA_BODIES;
   poseBuffer=device.createBuffer({size:bodies*POSE_FLOATS*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
   renderer=await createRenderer(device,canvas,{bodyBuffer:poseBuffer,shots:0},scene,shoot);
  }
  extrasVersion=-1;uploaded=0;lastShots=-1;last=0;credit=0;
  broadside_set_scripted(true);
  // The director's camera starts as the take wants it (kept across restarts of one take).
  if(directorTake!==take()){$('director').checked=cfg.director(take());directorTake=take()}
  if(!$('director').checked)renderer.orbitFrom(...cfg.view);
  const s=stats();
  setStatus(`${s.chunks} chunks · ${s.bonds} bonds`);
  draw(1,0);
 }

 function shoot(ray){
  if($('director').checked)return;
  frame=frame.then(()=>{broadside_set_scripted(false);broadside_shoot_ray(new Float32Array(ray.origin),new Float32Array(ray.direction))});
 }

 function hud(){
  const s=stats();
  $('stats').textContent=`t ${s.simSeconds.toFixed(2)} s   x${broadside_time_scale().toFixed(2)}\nshots ${s.shots}   bonds broken ${s.brokenBonds}\npieces ${s.pieces}   crushed ${s.crushed}   splinters ${s.splinters}${take()?`\nstill standing ${(100*s.intact).toFixed(0)}%`:''}`;
 }

 // Real-time telemetry (exposed for automated tail-latency benchmarks in Phase 4).
 const perfLog=window.__rubbleRangePerf={frames:[],stepMs:[],drawMs:[],stepsPerFrame:[],gpuDirect:false};

 function tick(t){
  frame=frame.then(async()=>{
   try{
    const t0=performance.now();
    const wall=last?Math.min(0.1,(t-last)/1000):0;
    let steps=0;
    if(running&&last){
     credit=Math.min(credit+wall*stats().frameHz*broadside_time_scale(),8);
     steps=Math.floor(credit);
    }
    last=t;
    const tStep0=performance.now();
    let taken=0;
    if(gpuDirect){
     taken=stepRealtime(steps);
     credit=Math.max(0,credit-taken);
     draw(Math.min(1,credit),wall);
    }else{
     credit-=steps;
     await advance(steps,credit,wall);
     taken=steps;
    }
    const tEnd=performance.now();
    perfLog.gpuDirect=gpuDirect;
    if(perfLog.frames.length<1200){
     perfLog.frames.push(tEnd-t0);
     perfLog.stepMs.push(tEnd-tStep0);
     perfLog.drawMs.push(renderer?.gpuFrameMs??0);
     perfLog.stepsPerFrame.push(taken);
    }
    hud();
   }catch(e){fail(e);running=false}
  });
  frame.finally(()=>{if(!film)requestAnimationFrame(tick)});
 }

 // Offline recording: each call renders the next film frame `1/fps` of clock time on (the
 // take's slow motion included), however long the physics takes, and returns it as a PNG
 // data URL. `done` is true once the take is over.
 let film=false;
 window.__film={
  async start(){film=true;document.body.classList.add('film');await frame;await open();credit=0},
  async frame(fps=30){
   const wall=1/fps;
   credit+=wall*stats().frameHz*broadside_time_scale();
   const steps=Math.floor(credit);credit-=steps;
   await advance(steps,credit,wall);
   return {png:canvas.toDataURL('image/png'),done:stats().over,stats:stats()};
  },
 };

 // The panel: hide it (×, H) or show only the controls and stats (–, C); remembered.
 const prefs=(()=>{try{return JSON.parse(localStorage.getItem(cfg.prefs)??'{}')}catch{return {}}})();
 function setHud(k,v){prefs[k]=v;document.body.classList.toggle(`hud-${k}`,v);if(k==='collapsed')$('collapse').textContent=v?'+':'–';try{localStorage.setItem(cfg.prefs,JSON.stringify(prefs))}catch{}}
 setHud('hidden',!!prefs.hidden);setHud('collapsed',!!prefs.collapsed);
 $('hide').onclick=()=>setHud('hidden',true);
 $('show').onclick=()=>setHud('hidden',false);
 $('collapse').onclick=()=>setHud('collapsed',!prefs.collapsed);
 addEventListener('keydown',e=>{if(e.target.closest?.('input,select,textarea')||e.metaKey||e.ctrlKey||e.altKey)return;
  if(e.key==='h'||e.key==='H')setHud('hidden',!prefs.hidden);else if(e.key==='c'||e.key==='C')setHud('collapsed',!prefs.collapsed)});
 $('restart').onclick=()=>{frame=frame.then(open).catch(fail)};
 takePick.onchange=()=>{const u=new URL(location.href);if(take())u.searchParams.set('take','raze');else u.searchParams.delete('take');history.replaceState(null,'',u);frame=frame.then(open).catch(fail)};
 levelPick.onchange=()=>{const u=new URL(location.href);u.searchParams.set('level',levelPick.value);history.replaceState(null,'',u);frame=frame.then(open).catch(fail)};
 $('run').onclick=()=>{running=!running;last=0;$('run').textContent=running?'Pause':'Run'};
 $('director').onchange=()=>{if(!$('director').checked)renderer.viewMode=0};

 try{
  if(!navigator.gpu)throw new Error('WebGPU is unavailable. Open this page in a WebGPU-enabled browser.');
  await broadside_init();
  device=broadside_device();
  if(!device){
   const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw new Error('No WebGPU adapter available');
   device=await adapter.requestDevice({requiredLimits:{maxStorageBuffersPerShaderStage:Math.min(16,adapter.limits.maxStorageBuffersPerShaderStage),maxStorageBufferBindingSize:adapter.limits.maxStorageBufferBindingSize,maxBufferSize:adapter.limits.maxBufferSize}});
  }
  device.addEventListener('uncapturederror',e=>fail(e.error));
  device.lost.then(i=>{lostPage=`${i.reason}: ${i.message}`;if(running)fail(new Error('WebGPU device lost'))});
  const r=await fetch(new URL(`./assets/${cfg.asset}`,import.meta.url));if(!r.ok)throw new Error(`${cfg.asset}: ${r.status}`);
  glb=await r.arrayBuffer();
  if(new URLSearchParams(location.search).get('film')!=='1'){await open();requestAnimationFrame(tick)}
  else window.__filmReady=true;
 }catch(e){fail(e)}
}
