"use strict";
// Solver beam indices are shared by the material table, flags and rest lengths.
// Filters change only the drawing. The scenario totals always cover the whole car.
let lengths, selected, visibleNodes, visibleBeams, spotlight;
const groupName = name => (name || "Ungrouped").replace(/^kit_midsize_/,"").replaceAll("_"," ");
function linkName(j){
  return run.beams[j].map(i=>run.members.nodes[i].name||("#"+i)).join(" ↔ ");
}
function resetMembers(){
  selected=null;
  spotlight=-1;
  lengths=null;
  if(!run.members)return;
  lengths=new Float32Array(bytes(run.rest).buffer);
  const groups=[...new Set(run.members.nodes.map(x=>x.group).filter(Boolean))].sort();
  $("group").replaceChildren(new Option("All assemblies",""),...groups.map(g=>new Option(groupName(g),g)));
  $("subset").value="all";
  $("group").onchange=$("subset").onchange=()=>{filterMembers();drawModel();};
  $("member").onchange=drawModel;
  $("jumpSet").onclick=()=>{
    const pinned=Number($("member").value);
    let best=0, at=0;
    const list=pinned<0?selected:[pinned];
    for(let i=0;i<run.times_ms.length;i++){
      for(const j of list){
        const diff=Math.abs(permanentChange(i,j));
        if(diff>best){best=diff; at=i;}
      }
    }
    if(best>0)seek(at);
  };
  filterMembers();
}
function filterMembers(){
  const group=$("group").value, mode=$("subset").value;
  const {nodes,beams}=run.members;
  visibleNodes=new Set();
  selected=[];
  let finite=0;
  const options=[new Option("Largest current set","-1")];
  const fragment=document.createDocumentFragment();
  for(let j=0;j<beams.length;j++){
    if(!run.beam_is_length[j])continue;
    const [a,b]=beams[j].ends;
    const g=nodes[a].group,h=nodes[b].group;
    if(group && g!==group && h!==group)continue;
    const hasLimit=beams[j].strength_n!==null;
    if((mode==="finite"&&!hasLimit)||(mode==="cross"&&g===h)||(mode==="internal"&&g!==h))continue;
    visibleNodes.add(a); visibleNodes.add(b);
    selected.push(j);
    if(hasLimit)finite++;
    fragment.append(new Option(linkName(j),j));
  }
  visibleBeams=new Set(selected);
  $("member").replaceChildren(...options,fragment);
  $("member").disabled=$("jumpSet").disabled=!selected.length;
  $("counts").textContent=fmt(selected.length)+" beams · "+fmt(finite)+" with finite break force";
}
function permanentChange(k,j){
  const start=run.members.beams[j].rest_m;
  return start>0?lengths[k*run.beams.length+j]/start-1:0;
}
function readMember(){
  spotlight=-1;
  if(!selected || $("inspect").hidden)return;
  let j=Number($("member").value);
  if(j<0 && selected.length){
    let best=-1;
    for(const i of selected){
      const diff=Math.abs(permanentChange(frame,i));
      if(diff>best){j=i;best=diff;}
    }
    if(best<1e-6)j=-1;
  }
  const values=["linkName","delta","stiffness","yieldN","strength"];
  if(j<0){
    for(const id of values)$(id).textContent="—";
    $("groupInfo").textContent=selected.length?
      "No permanent change at this frame. Pick a beam to inspect its thresholds or jump to peak set.":
      "No beams match these filters.";
    return;
  }
  spotlight=j;
  const beam=run.members.beams[j], delta=100*permanentChange(frame,j);
  const force=n=>n===null?"—":fmt(n/1000,2)+" kN";
  const texts=[linkName(j),(delta>0?"+":"")+fmt(delta,2)+"%",fmt(beam.spring_n_m/1000,1)+" kN/m",
    force(beam.compression_n),force(beam.strength_n)];
  values.forEach((id,i)=>$(id).textContent=texts[i]);
  const groups=beam.ends.map(i=>groupName(run.members.nodes[i].group));
  $("groupInfo").textContent=[...new Set(groups)].join(" ↔ ")+"  ·  "+
    beam.kind.replace(/^Jbeam/,"")+"  ·  "+fmt(beam.rest_m*1000,1)+" mm at spawn  ·  "+
    fmt(beam.damping_ns_m,1)+" N·s/m  ·  Tension yield "+force(beam.tension_n)+
    (flags[frame*run.beams.length+j]&1?"  ·  Broken":"");
  const load=run.trial?.[j];
  if(load){
    $("groupInfo").textContent+=" · Peak pre-yield load ratio over the full test "+
      fmt(load.trial_ratio*100,1)+"% ("+fmt(Math.abs(load.trial_n)/1000,2)+" kN "+
      (load.trial_n<0?"tension":"compression")+").";
  }
}
function highlight(ctx,pts,width){
  if(spotlight<0 || flags[frame*run.beams.length+spotlight]&1)return;
  const [a,b]=run.beams[spotlight].map(i=>pts[i]);
  ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b);
  ctx.lineWidth=5*width;ctx.strokeStyle="#10181d";ctx.stroke();
  ctx.lineWidth=2.6*width;ctx.strokeStyle="white";ctx.stroke();
  for(const [x,y] of [a,b]){
    ctx.beginPath();ctx.arc(x,y,4*width,0,Math.PI*2);
    ctx.fillStyle="white";ctx.fill();
  }
}
