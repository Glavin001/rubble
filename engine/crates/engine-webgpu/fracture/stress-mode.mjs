// The stress-solver bond modes World has no equivalent of (the blast_parity stress solver,
// load path, local impact): the GPU stress solver coupled to rubble, run in Rust on its own
// WebGPU device and canvas (engine/stress-oracle/crates/stress-web). The simple threshold
// runs on World (lab-world.mjs). This file loads the
// module, forwards input (camera-input.mjs, as the page's renderer) and drives one frame per
// animation frame; the physics, camera, shot rule and drawing are the Rust's.
import init,{stress_init,stress_set_glb,stress_set_cuboid,stress_set_pack,stress_error,stress_stats,stress_set_running,stress_running,stress_resize,stress_drag,stress_zoom,stress_shoot,stress_set_view_mode,stress_mouse_look,stress_travel,stress_set_shot_mass_scale,stress_set_shot_speed_scale,stress_set_shot_radius_scale,stress_set_bond_strength_scale,stress_set_profile,stress_set_view,stress_set_physics_hz,stress_panic,stress_set_strike_prediction,stress_strike_prediction,stress_set_contact_fracture,stress_set_ccd,stress_contact_fracture,stress_contact_fracture_available,stress_set_crush,stress_pack_shots,stress_fire_pack_shot,stress_dust,stress_set_orbit,stress_orbit_state,stress_shoot_ray,stress_aim,stress_set_fx,stress_shot_presets,stress_set_shot_preset,stress_fire,stress_charges,stress_detonate,stress_launches,stress_launch} from '../generated/stress-web/stress_web.js';
// Chrome and Edge 137+ suspend the wasm stack natively (JSPI). Elsewhere (Safari) the
// Asyncify build of the same Rust does, driven by gpu-wait.mjs, which picks the build.
import {JSPI,bindAsyncify,asyncifyPromising} from './gpu-wait.mjs';
import {attachCameraInput} from './camera-input.mjs';
let module=null;
// onShot(origin, direction): each click's shot, as a lab-frame ray (the replay log).
export async function createStressMode(canvas,onShot=()=>{}){
 if(!module){
  const wasm=JSPI?'stress_web_bg.wasm':'stress_web_bg.asyncify.wasm';
  module=await init({module_or_path:new URL(`../generated/stress-web/${wasm}`,import.meta.url)});
  if(!JSPI)bindAsyncify(module,module.stress_asyncify_buffer());
 }
 // Exports that may wait on the GPU (they suspend; see gpu-wait.mjs).
 const suspendable=JSPI?f=>WebAssembly.promising(f):asyncifyPromising;
 // A trap (a Rust panic: "unreachable") reports the panic's message, which only the console
 // shows otherwise.
 const why=f=>async(...a)=>{try{return await f(...a)}catch(e){const p=stress_panic();throw p?new Error(`${p} (${e?.message??e})`):e}};
 const load=why(suspendable(module.stress_load)),frame=why(suspendable(module.stress_frame)),frameSteps=why(suspendable(module.stress_frame_steps));
 const fit=()=>{const r=devicePixelRatio||1,w=Math.max(1,Math.round(canvas.clientWidth*r)),h=Math.max(1,Math.round(canvas.clientHeight*r));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;stress_resize(w,h)}};
 fit();await stress_init(canvas);
 // Dust at crushed chunks: the Rust's particles (stress_dust: canvas px, radius, alpha,
 // cause) drawn on a 2D canvas over the view, cleared each frame.
 const dust=document.createElement('canvas');dust.id='stress-dust';dust.setAttribute('aria-hidden','true');
 dust.style.cssText='position:absolute;pointer-events:none';canvas.after(dust);
 if(!document.getElementById('stress-dust-style')){const st=document.createElement('style');st.id='stress-dust-style';st.textContent='#stress-view[hidden]+#stress-dust{display:none}';document.head.append(st)}
 const drawDust=()=>{const r=canvas.getBoundingClientRect(),o=canvas.offsetParent?canvas:null;
  dust.style.left=`${canvas.offsetLeft}px`;dust.style.top=`${canvas.offsetTop}px`;dust.style.width=`${r.width}px`;dust.style.height=`${r.height}px`;
  if(dust.width!==canvas.width||dust.height!==canvas.height){dust.width=canvas.width;dust.height=canvas.height}
  const g=dust.getContext('2d');g.clearRect(0,0,dust.width,dust.height);if(!o)return;
  for(const [x,y,rad,a,cause] of JSON.parse(stress_dust())){const grad=g.createRadialGradient(x,y,0,x,y,rad),c=cause===2?'226,206,176':'206,196,180';
   grad.addColorStop(0,`rgba(${c},${a})`);grad.addColorStop(.55,`rgba(${c},${a*.55})`);grad.addColorStop(1,`rgba(${c},0)`);g.fillStyle=grad;g.fillRect(x-rad,y-rad,2*rad,2*rad)}};
 let viewMode=0;
 const input=attachCameraInput(canvas,{get mode(){return viewMode},drag:stress_drag,mouseLook:stress_mouse_look,zoom:stress_zoom,travel:stress_travel},(u,v)=>{const r=stress_aim(u,v);if(r.length===6&&stress_shoot_ray(r.subarray(0,3),r.subarray(3)))onShot([...r.subarray(0,3)],[...r.subarray(3)])});
 return {
  async load(bytes,level){stress_set_glb(new Uint8Array(bytes));if(!await load(level))throw new Error(stress_error())},
  // The lab's cuboid houses in a sample's layout (null, {columns, rows} or {suburb: true}).
  async loadCuboid(layout,seatedRoof=false){stress_set_cuboid(JSON.stringify(layout??null),seatedRoof);if(!await load(0))throw new Error(stress_error())},
  // A scene pack's JSON bytes (vibe-city / blast-stress-solver).
  async loadPack(bytes){stress_set_pack(new Uint8Array(bytes));if(!await load(0))throw new Error(stress_error())},
  async frame(elapsedMs){fit();input.update();if(!await frame(elapsedMs))throw new Error(stress_error());drawDust()},
  // Frame-locked (recorded takes): exactly `steps` physics frames, running or paused, then draw.
  async frameSteps(steps){fit();if(!await frameSteps(steps>>>0))throw new Error(stress_error());drawDust()},
  // The orbit camera: [yaw, pitch, distance, tx, ty, tz] (lab frame); a target is optional.
  setOrbit(yaw,pitch,distance,target=[]){stress_set_orbit(yaw,pitch,distance,new Float64Array(target))},
  get orbitState(){return [...stress_orbit_state()]},
  // A shot along a lab-frame ray (camera independent: replays and takes).
  // The shot ray through a viewport point (u, v in 0..1): {origin, direction}, or null.
  aim(u,v){const r=stress_aim(u,v);return r.length===6?{origin:[...r.subarray(0,3)],direction:[...r.subarray(3)]}:null},
  shootRay(origin,direction){return stress_shoot_ray(new Float64Array(origin),new Float64Array(direction))},
  get stats(){return JSON.parse(stress_stats())},
  // The loaded pack's authored shots ({label, mass, radius, speed, launchAt, note}), and
  // firing one as authored (stress-web stress_fire_pack_shot).
  get packShots(){return JSON.parse(stress_pack_shots())},
  firePackShot(index){return stress_fire_pack_shot(index)},
  // The camera, as a drag (px) and a scroll would move it.
  drag(dx,dy){stress_drag(dx,dy)},zoom(delta){stress_zoom(delta)},
  setShotMassScale(scale){stress_set_shot_mass_scale(scale)},
  // The shots' speed (from the next shot) and radius (from the next load), as multiples
  // of the lab's.
  setShotSpeedScale(scale){stress_set_shot_speed_scale(scale)},
  setShotRadiusScale(scale){stress_set_shot_radius_scale(scale)},
  setBondStrengthScale(scale){stress_set_bond_strength_scale(scale)},
  // The ball presets ([{key, menu, mass, radius, speed, rolling}]); the next load's ball
  // (an index, or -1 for the scene's); fire it along the pack's line of attack (stats.canFire).
  get shotPresets(){return JSON.parse(stress_shot_presets())},
  setShotPreset(index){stress_set_shot_preset(index)},
  fire(){return stress_fire()},
  // The loaded pack's demolition charges ([{name, delay, bonds}], firing order); set one off
  // by name, or '' for all, each at its delay: cut between frames before the next steps.
  get charges(){return JSON.parse(stress_charges())},
  detonate(name=''){return stress_detonate(name)},
  // The loaded pack's launched bonded bodies ([{name, delay, chunks}], pack order: a car, an
  // aircraft); launch one by name, or '' for all, each at its delay: set moving between frames.
  get launches(){return JSON.parse(stress_launches())},
  launch(name=''){return stress_launch(name)},
  // The capability profile of the next load: blast_parity, load_path or impact_local (the
  // page runs threshold on World).
  setProfile(name){stress_set_profile(name)},
  // Strike prediction (forward only): a shot's breaks made before the engine steps, so it
  // meets the pieces instead of rebounding off the whole structure. Now and for the next
  // loads of this profile; switching profile goes back to its own.
  get strikePrediction(){return stress_strike_prediction()},
  setStrikePrediction(on){stress_set_strike_prediction(on)},
  // In-step contact fracture (the fracture world's modes): within the physics step, its
  // contacts are the strikes, judged by the mode's own stress solver before the step
  // solves; bonds break by its verdict, or the striker is stopped. For the next load (the
  // lab reloads).
  get contactFracture(){return stress_contact_fracture()},
  get contactFractureAvailable(){return stress_contact_fracture_available()},
  setContactFracture(on){stress_set_contact_fracture(on)},
  // Time-of-impact CCD for the fracture world's shots, for the next load (the lab's CCD
  // balls; off: the world's own, on with the in-step contact fracture).
  setCcd(on){stress_set_ccd(on)},
  // The physics frame rate of the next load (Hz; 0 keeps the scene's).
  setPhysicsHz(hz){stress_set_physics_hz(hz)},
  // Chunk crushing of the next threshold load: 0 off, 1 the scene's crush parameters,
  // 2 those and the cited presets (crushed chunks are removed; stats.crushed counts them).
  setCrush(mode){stress_set_crush(mode)},
  // The lab's view: the bond graph, and the colour mode (0 materials, 1 body state,
  // 2 one colour per body, kept as it breaks, 3 materials untinted).
  setView(bonds,colorMode){stress_set_view(bonds,colorMode)},
  // Dust and chips from the fragments (render only).
  setFx(on){stress_set_fx(!!on)},
  // The camera's view mode (0 orbit, 1 first-person walk, 2 fly), kept across loads.
  get viewMode(){return viewMode},
  set viewMode(mode){viewMode=mode|0;stress_set_view_mode(viewMode);input.modeChanged()},
  get running(){return stress_running()},set running(on){stress_set_running(on)},
  dispose(){input.dispose()}};
}
