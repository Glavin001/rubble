"use strict";
const $ = id => document.getElementById(id);
const cases = JSON.parse($("data").textContent);
$("data").remove();
const video = $("clip"), canvas = $("plot"), graph = $("graph"), cursor = $("cursor");
const tabs = [...document.querySelectorAll("[data-layer]")];
const bytes = str => Uint8Array.from(atob(str), c => c.charCodeAt(0));
const clamp = (x,a,b) => Math.max(a,Math.min(x,b));
const signed = t => (t>0?"+":"")+Math.round(t)+" ms";
const fmt = (n,d=0) => n.toLocaleString("en-US",{maximumFractionDigits:d,minimumFractionDigits:d});
function quantity(id,value,unit) {
  const suffix = document.createElement("i");
  suffix.textContent = unit;
  $(id).replaceChildren(value,suffix);
}
let run, nodes, flags, view, layer="film", frame=0, drag;
let yaw, elevation, zoom;
function home(){
  yaw = run.scenario==="S13"?-.68:.14;
  elevation=.38;
  zoom=1;
  drawModel();
}
function setMode(next){
  layer = next;
  tabs.forEach(b=>b.setAttribute("aria-pressed",b.dataset.layer===next));
  const orbit = next==="beams" || next==="skin";
  $("stage").className = "stage" + (orbit?" orbit":next==="overlay"?" overlay":"");
  $("hint").hidden = $("reset").hidden = !orbit;
  $("key").hidden = next==="film";
  $("key").innerHTML = next==="skin"?"<span>Contact triangles</span>":
    "<span>Intact</span> · <span>Bent</span>";
  $("angle").disabled = orbit;
  $("inspect").hidden=!run.members || (next!=="overlay" && next!=="beams");
  drawModel();
}
function setView(key="track",k=0){
  video.pause();
  $("error").hidden=true;
  view = run.views[key];
  const filmLink = $("filmLink");
  if(filmLink.href) URL.revokeObjectURL(filmLink.href);
  filmLink.href = URL.createObjectURL(new Blob([bytes(view.mp4)],{type:"video/mp4"}));
  filmLink.download = run.scenario+"-"+run.speed_kmh+"-"+key+".mp4";
  video.src=filmLink.href;
  video.playbackRate=Number($("speed").value);
  seek(k);
}
function select(i){
  run = cases[i];
  nodes = new Float32Array(bytes(run.positions).buffer);
  flags = bytes(run.flags);
  [...$("cases").children].forEach((b,k)=>b.setAttribute("aria-pressed",k===i));
  const m=run.metrics, side=run.scenario==="S13", a=run.audit;
  const p=run.provenance;
  $("id").textContent= run.scenario+"   /   "+run.speed_kmh+" km/h";
  $("title").textContent=side?"Oblique side impact":"Frontal impact";
  $("subtitle").textContent=side?"75° approach into a 254 mm square post":"Full-width rigid wall";
  $("crushName").textContent=side?"Side crush":"Length loss";
  const crushKey=side?"car.side_crush_left_":"car.crush_";
  quantity("crush",fmt(m[crushKey+"peak"]*1000),"mm");
  quantity("residual",fmt(m[crushKey+"residual"]*1000),"mm");
  $("spec").textContent = [run.design,fmt(m["car.mass"],1)+" kg",
     fmt(run.node_count)+" nodes",fmt(run.beam_is_length.filter(Boolean).length)+" length beams",
     fmt(run.skin.length)+" collision triangles",fmt(a.pieces)+" meshes"].join(" · ")+
     ". CPU reference, "+fmt(1/p.dt_s)+" Hz, "+p.contact+" contact. "+p.self_collision_nodes+
     " nodes enabled for self-collision. "+(p.series_bar?"Series anti-roll bar. ":"")+
     "Offline Cycles rendering, 25 fps.";
  $("ledger").textContent = fmt(m["all.plastic_work_j"]/1000,2)+" kJ of plastic work. "+
     fmt(m["all.contact_removed_j"],2)+" J removed by contact. Maximum energy rise at 4 ms samples "+
     fmt(m["all.energy_gain_j"],2)+" J.";
  const e=run.energy;
  $("energyRow").hidden=!e;
  if(e) {
    const high=e.fraction>.001;
    $("gain").textContent=(high?"⚠  ":"")+fmt(e.gain_j,2)+" J";
    $("gain").style.color=high?"var(--gold)":"";
    $("ledger").textContent+=" With velocities aligned to each position sample, the largest increase from a prior minimum is "+
      fmt(e.gain_j,2)+" J ("+fmt(e.fraction*100,3)+"% of initial kinetic energy). "+
      (high?"This exceeds the 0.1% comparison limit. ":"")+
      "Measured at 2 kHz over the full test, including the time outside this clip.";
  } else {
    $("ledger").textContent+=" Finer checks can reveal larger peaks.";
  }
  const peak = a.peak_visual;
  const limit = peak.visual_mm>70 || a.ms_over_10mm>200 || a.max_from_300ms_mm>30;
  $("overlap").className=limit?"warn":"";
  $("overlap").textContent=(limit?"⚠  ":"")+"Max overlap  "+fmt(peak.visual_mm,1)+" mm  ·  "+signed(peak.ms)+"  ↗";
  $("caveat").textContent=(peak.mesh?"Deepest visual point on "+peak.mesh.split(":").pop().replaceAll("_"," ")+". ":"")+
    (limit?"This recording exceeds the visual overlap limits. ":"")+
    (run.failures.length?"Failed checks: "+run.failures.join(", ")+".":"");
  $("peak").textContent = fmt(Math.max(...run.force))+" kN · "+signed(run.times_ms[run.force.indexOf(Math.max(...run.force))])+" ↗";
  $("tag").textContent="KIT MIDSIZE   /   4 MS";
  const angles=Object.keys(run.views);
  $("angle").replaceChildren(...angles.map(k=>new Option({track:"Trackside",high:"Overhead",detail:"Close-up",inside:"Cutaway"}[k],k)));
  $("angle").hidden=angles.length===1;
  $("tag").hidden=!$("angle").hidden;
  const csv = ["ms,force_estimate_kN,bent_length_beams,broken_length_beams,visual_depth_mm,node_depth_mm",
    ...a.frames.map((f,j)=>[f.ms,run.force[j],f.bent,f.broken,f.visual_mm,f.node_mm].join(","))].join("\n");
  if($("csvLink").href) URL.revokeObjectURL($("csvLink").href);
  $("csvLink").href = URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
  $("csvLink").download = run.scenario+"-"+run.speed_kmh+".csv";
  cursor.max=run.times_ms.length-1;
  frame=0;
  resetMembers();
  home();
  setView();
  setMode(layer);
}

function fit(c){
  const scale = Math.min(2,window.devicePixelRatio||1);
  const w = Math.max(1,Math.round(c.clientWidth*scale));
  const h = Math.max(1,Math.round(c.clientHeight*scale));
  if(c.width!==w || c.height!==h){ c.width=w; c.height=h; }
  const ctx=c.getContext("2d");
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  return [ctx,w/scale,h/scale];
}
function projection(w,h){
  if(layer==="overlay"){
    // Blender's quaternion takes camera space to world space. Project on its
    // orthonormal axes. The camera looks down local -Z with horizontal film fit.
    const c=view.camera,[q,a,b,d]=c.quaternion,[X,Y,Z]=c.centers?c.centers[frame]:c.location;
    const f=w*c.lens/c.sensor_width;
    return (x,y,z)=>{
      x-=X; y-=Y; z-=Z;
      const rx=(1-2*(b*b+d*d))*x+2*(a*b+q*d)*y+2*(a*d-q*b)*z;
      const ry=2*(a*b-q*d)*x+(1-2*(a*a+d*d))*y+2*(b*d+q*a)*z;
      const rz=2*(a*d+q*b)*x+2*(b*d-q*a)*y+(1-2*(a*a+b*b))*z;
      if(c.centers)return [w/2+w*rx/c.scale,h/2-w*ry/c.scale,rz];
      return [w/2-f*rx/rz,h/2+f*ry/rz,rz];
    };
  }
  const co=Math.cos(yaw),si=Math.sin(yaw),u=Math.cos(elevation),v=Math.sin(elevation);
  const scale=w*zoom/(run.scenario==="S13"?6.35:8.1);
  return (x,y,z)=>{
    y-=run.scenario==="S13"?1.15:.4;
    z-=.68;
    const d=co*x+si*y;
    return [w/2+(co*y-si*x)*scale,h/2+(d*v-z*u)*scale,d*u+z*v];
  };
}
function drawModel(){
  if(!run || !view)return;
  const [ctx,w,h]=fit(canvas);
  if(layer==="film")return;
  const project=projection(w,h), overlay=layer==="overlay";
  const width=clamp(w/850,.6,1.6);
  if(!overlay){
    ctx.strokeStyle="#34434d";
    ctx.lineWidth=.55;
    ctx.beginPath();
    for(let i=-9;i<=9;i++){
      ctx.moveTo(...project(-5,i/2,0));ctx.lineTo(...project(5,i/2,0));
      ctx.moveTo(...project(i/2,-6,0));ctx.lineTo(...project(i/2,6,0));
    }
    ctx.stroke();
    for(const {box} of run.obstacles){
      const [x,z,y]=box.centre,[a,c,b]=box.half;
      const corners=[];
      for(let k=0;k<8;k++){
        corners.push(project(x+(k&1?a:-a), -y+(k&2?b:-b), z+(k&4?c:-c)));
      }
      ctx.lineWidth=1;
      ctx.fillStyle="#ffb75e0e";ctx.strokeStyle="#ffb75e83";
      for(const face of [[0,1,3,2],[4,5,7,6],[0,1,5,4],[1,3,7,5],[2,3,7,6],[2,0,4,6]]){
        ctx.beginPath();
        for(const i of face)ctx.lineTo(...corners[i]);
        ctx.closePath();ctx.fill();ctx.stroke();
      }
    }
  }
  const pts=[];
  for(let i=0;i<run.node_count;i++){
    const j=(frame*run.node_count+i)*3;
    pts.push(project(nodes[j],-nodes[j+2],nodes[j+1]));
  }
  if(layer==="skin"){
    const faces=run.skin.map(f=>f.map(i=>pts[i])).sort((a,b)=>
      a[0][2]+a[1][2]+a[2][2]-b[0][2]-b[1][2]-b[2][2]);
    ctx.strokeStyle="#85ebd6bf";
    ctx.lineWidth=.7*width;
    for(const [a,b,c] of faces){
      const area=Math.abs((b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]));
      ctx.fillStyle="rgba(29,117,115,"+Math.min(.75,.3+area/(w*h)*40)+")";
      ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.lineTo(...c);
      ctx.closePath();ctx.fill();ctx.stroke();
    }
  }else{
    readMember();
    const index=frame*run.beams.length;
    for(const state of [0,2]){
      ctx.beginPath();
      for(let j=0;j<run.beams.length;++j){
        if((selected&&!visibleBeams.has(j)) || !run.beam_is_length[j] || flags[index+j]!==state)continue;
        const [a,b]=run.beams[j];
        ctx.moveTo(...pts[a]);ctx.lineTo(...pts[b]);
      }
      ctx.strokeStyle=state?"#ffae54da":overlay?"#81efe6a3":"#7ce2d576";
      ctx.lineWidth=(state?1.32:.68)*width;
      ctx.stroke();
    }
    ctx.fillStyle="#e6ffff";
    for(let i=0;i<pts.length;i++){
      if(selected&&!visibleNodes.has(i))continue;
      const [x,y]=pts[i];
      ctx.beginPath();ctx.arc(x,y,1.45*width,0,Math.PI*2);ctx.fill();
    }
    highlight(ctx,pts,width);
  }
}

function trace(){
  const [c,w,h]=fit(graph), n=run.force.length-1;
  const max=Math.max(...run.force), min=Math.min(0,...run.force);
  const x=i=>i/n*(w-8)+4, y=f=>h-7-(h-14)*(f-min)/(max-min||1);
  const t=run.times_ms.indexOf(0);
  c.beginPath();c.moveTo(0,y(0));c.lineTo(w,y(0));
  if(t>=0){c.moveTo(x(t),0);c.lineTo(x(t),h);}
  c.strokeStyle="#48575d";c.lineWidth=1;c.stroke();
  c.beginPath();
  run.force.forEach((f,i)=>c.lineTo(x(i),y(f)));
  c.lineWidth=1.7;c.strokeStyle="#86e7cf";c.stroke();
  c.lineTo(x(n),y(0));c.lineTo(x(0),y(0));c.closePath();
  c.fillStyle="#86e7cf21";c.fill();
  c.beginPath();c.moveTo(x(frame),0);c.lineTo(x(frame),h);
  c.strokeStyle="#e5efef9e";c.lineWidth=1;c.stroke();
  c.beginPath();c.arc(x(frame),y(run.force[frame]),3.2,0,Math.PI*2);
  c.fillStyle="#fff";c.fill();
}
function update(k){
  frame=clamp(k,0,run.times_ms.length-1);
  const t=run.times_ms[frame], row=run.audit.frames[frame];
  cursor.value=frame;
  cursor.setAttribute("aria-valuetext",signed(t));
  $("clock").textContent=signed(t);
  $("stamp").textContent=run.scenario+"  /  "+signed(t);
  $("force").textContent=fmt(run.force[frame],1)+" kN";
  $("bent").textContent=fmt(row.bent);
  $("broken").textContent=fmt(row.broken);
  $("paint").textContent=fmt(row.visual_mm,1)+" mm";
  $("node").textContent=fmt(row.node_mm,1)+" mm";
  const windows=run.units.filter(u=>["tempered","laminated"].includes(u.kind));
  $("glass").textContent=windows.filter(u=>u.broken_ms!==null && t>=u.broken_ms).length+" / "+windows.length;
  drawModel();trace();
}
function seek(i){
  video.pause();
  update(i);
  video.currentTime=(frame+.1)/25;
}
let poll;
function state(){
  const paused=video.paused;
  $("play").setAttribute("aria-label",paused?"Play":"Pause");
  $("icon").setAttribute("d",paused?"M5 2 18 10 5 18Z":"M4 2h4v16H4zm8 0h4v16h-4z");
  if(video.requestVideoFrameCallback){
    const tick=(now,meta)=>{
      if(video.paused)return;
      update(Math.round(meta.mediaTime*25));
      poll=video.requestVideoFrameCallback(tick);
    };
    if(poll!=null)video.cancelVideoFrameCallback(poll);
    if(!paused)poll=video.requestVideoFrameCallback(tick);
  }else{
    const tick=()=>{
      if(video.paused)return;
      update(Math.floor(video.currentTime*25));
      poll=requestAnimationFrame(tick);
    };
    cancelAnimationFrame(poll);
    if(!paused)tick();
  }
}
function toggle(){
  if(!video.paused){video.pause();return;}
  if(frame===run.times_ms.length-1)seek(0);
  video.play().catch(e=>{
    if(e.name!=="AbortError")message("Cannot play this recording. Open this file in a browser with H.264 playback.");
  });
}
function message(text){$("error").textContent=text;$("error").hidden=false;}
video.onerror=()=>message("The movie failed to load. Try Safari or Chrome with H.264 playback.");
video.onpause=video.onplay=state;
video.onended=()=>update(run.times_ms.length-1);
video.loop=true;
$("play").onclick=toggle;
$("prev").onclick=()=>seek(frame-1);
$("next").onclick=()=>seek(frame+1);
$("loop").onclick=()=>{$("loop").setAttribute("aria-pressed",video.loop=!video.loop);};
$("speed").onchange=()=>video.playbackRate=Number($("speed").value);
$("angle").onchange=()=>setView($("angle").value,frame);
cursor.oninput=()=>seek(Number(cursor.value));
$("reset").onclick=home;
$("overlap").onclick=()=>seek(run.times_ms.indexOf(run.audit.peak_visual.ms));
$("peak").onclick=()=>seek(run.force.indexOf(Math.max(...run.force)));
graph.onpointerdown=e=>{graph.setPointerCapture(e.pointerId);scrub(e);};
graph.onpointermove=e=>{if(graph.hasPointerCapture(e.pointerId))scrub(e);};
function scrub(e){seek(Math.round((e.offsetX-4)/(graph.clientWidth-8)*(run.times_ms.length-1)));}
canvas.onpointerdown=e=>{
  if(layer==="film"||layer==="overlay"){toggle();return;}
  canvas.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,yaw,elevation};
};
canvas.onpointermove=e=>{
  if(!drag || !canvas.hasPointerCapture(e.pointerId))return;
  yaw=drag.yaw-(e.clientX-drag.x)*.008;
  elevation=clamp(drag.elevation+(e.clientY-drag.y)*.008,-1.54,1.54);
  drawModel();
};
canvas.onlostpointercapture=()=>drag=null;
canvas.onwheel=e=>{
  if(layer!=="beams"&&layer!=="skin")return;
  e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.48,4);drawModel();
};
tabs.forEach(b=>b.onclick=()=>setMode(b.dataset.layer));
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches("select,input,summary"))return;
  if(e.code==="Space"&&!e.target.matches("button")){e.preventDefault();toggle();}
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();seek(frame+(e.key==="ArrowLeft"?-1:1));}
});
cases.forEach((d,i)=>{
  const b=document.createElement("button"),speed=document.createElement("span");
  b.textContent=d.scenario==="S13"?"Side post":"Rigid wall";
  speed.textContent=d.speed_kmh+" km/h";b.appendChild(speed);
  b.onclick=()=>select(i);$("cases").appendChild(b);
});
select(0);
new ResizeObserver(()=>{drawModel();trace();}).observe($("stage"));
