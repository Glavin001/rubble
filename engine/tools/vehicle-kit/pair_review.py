"""Build a local, portable pair inspection page from kit-pair.sh evidence."""
import json
import os
from pathlib import Path
import sys
from urllib.parse import parse_qs

LABEL = dict(side="90° side", oblique="63° side", offset="15° offset", head="Head-on")


def load(root, case):
    name, speed = case.split(":")
    label = LABEL[name] + f" · {int(speed)}" + (" each" if name == "head" else "")
    folder = root / (name + str(int(speed)))
    result = json.loads((folder / "drive.json").read_text())
    stack = json.loads((folder / "stack.json").read_text())
    cameras = json.loads((folder / (name + ".inspection.json")).read_text())
    if (result["rigDigest"] != stack["rigDigest"] or name != result["scene"]
            or abs(result["cars"][0]["launch_kmh"] - int(speed)) > .1
            or len(cameras) != 6 or [c["index"] for c in cameras] != [0]*3+[1]*3
            or any(not c["paused"] or not c["ready"] or abs(c["t"]-5.5) > 1e-5
                   or not (folder / c["image"]).is_file() for c in cameras)
            or not (folder / f"vehicle-lab-{name}.mp4").is_file()):
        raise ValueError("Missing or mismatched run " + case)
    door_hits = None
    if name == "side":
        doors = json.loads((folder / "doors.json").read_text())
        if doors["rigDigest"] != result["rigDigest"]:
            raise ValueError("Mismatched door evidence")
        door_hits = [f["t"] for f in doors["frames"] if f["intersections"]]
    recorded = parse_qs(json.loads((folder / f"{name}.stats.json").read_text())["query"])
    if recorded.get("withdraw", ["fixed"]) != [result.get("withdrawal", "fixed")]:
        raise ValueError("Mismatched withdrawal driver")
    nose = None
    if name == "offset" and (folder / "noses.json").is_file():
        evidence = json.loads((folder / "noses.json").read_text())
        if evidence["rigDigest"] != result["rigDigest"] or parse_qs(evidence["query"]) != recorded:
            raise ValueError("Mismatched cross-car drawing evidence")
        nose = [[f["t"], len(f["hits"])] for f in evidence["frames"] if f["sample"] in (27, 42, 180, 330)]
    ledger = None
    if recorded.get("ccTrace") == ["1"]:
        contact = json.loads((folder / "contact.json").read_text())
        query = parse_qs(contact["query"])
        if (any(query.get(k) != v for k, v in recorded.items())
                or contact["rigDigest"] != result["rigDigest"]
                or contact["steps"] != result["continuousSchedule"]["scheduledSteps"]):
            raise ValueError("Mismatched substep evidence")
        ledger = {k: contact[k] for k in ("steps", "raw_mechanical_delta_j", "net_impulse_work_removed_j",
                                          "peak_positive_work_j", "remaining", "removed_percent_of_launch")}
        ledger["across"] = sum(h["stage"] == "after" and h["point_car"] != h["face_car"]
                               for h in contact["witnesses"])
    return dict(label=label, folder=folder.name, result=result, stack=stack, door_hits=door_hits, ledger=ledger, nose=nose)


PAGE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rubble · Two-car inspection</title>
<style>
*{box-sizing:border-box}body{background:#0b131c;color:#ebf3fa;font:16px/1.45 system-ui;margin:auto;
max-width:1200px;padding:2vw}h1,h2,h3{letter-spacing:-.03em;margin:12px 0}
nav,.line{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
button,a{font:inherit;color:#a0eee5;cursor:pointer}button{background:#172738;color:inherit;
border:1px solid #415065;padding:8px 11px;border-radius:7px}button[aria-pressed=true]{background:#9de8e0;color:#0b1824}
small,p{color:#b4cadb}small{letter-spacing:.08em}section{margin:20px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}img,svg,video{display:block;width:100%;border-radius:8px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:right}
td,th{padding:7px;border-bottom:1px solid #283746}th:first-child,td:first-child{text-align:left}
.good{color:#8ae8bd}.bad{color:#ffb784}.card{padding:14px;background:#12202e;border-radius:9px}
@media(max-width:800px){.grid{display:block}body{font-size:14px}section{overflow:auto}.card{margin:12px 0}}
</style>
<small>RUBBLE  /  VEHICLE LAB &nbsp; · &nbsp; CHROME WEBGPU &nbsp; · &nbsp; KIT MIDSIZE</small>
<h1>Can both cars pull away?</h1>
<p>Choose a launch speed in km/h. Only the head-on starts with both cars moving.</p>
<nav></nav>
__STUDY__
<section class=grid><div><video controls muted playsinline></video>
<div class=line style="margin-top:10px"><button data-t=".4">Impact</button><button id=start data-t="2.2">Before power</button>
<button id=end data-t="4.1">End of power</button><button id=slow>¼ speed</button></div></div>
<div class=card><h2 id=verdict></h2><div id=travel></div><p id=summary></p>
<a id=play target="_blank">Run in Vehicle Lab ↗</a> &nbsp; <a id=data>Drive data</a></div></section>
<h2>What happened behind the grille?</h2>
<section class=grid><div><svg id=nose viewBox="0 0 1280 720">
<image id=photo width="1280" height="720"/><polygon id=bar fill="#ffb44533" stroke="#ffb445" stroke-width="1.3"/>
</svg><div class=line style="margin-top:8px"><button id=guide>Steel outline</button><button id=zoom>Close-up</button>Car 1 · 5.50 s</div>
<p>The amber outline encloses the steel bar projected from its packed mesh. It includes hidden geometry.</p></div>
<div class=card><h3>Rearward motion in millimetres</h3><div id=motion></div><p id=detail></p>
<a id=raw>Bumper data</a> &nbsp; <a id=doors>Door data</a></div></section>
<h2>Inspect both cars at the same instant</h2>
<div class=line id=angles></div><section class=grid id=views></section>
<p><span id=policy></span>
The test checks each car’s acceleration and travel plus clearance. The face check samples 60 poses per second.
It cannot rule out crossings between samples, unskinned nodes or visual overlap.
</p>
<div id=ledger class=card></div>
<script>
const runs=__RUNS__, el=id=>document.getElementById(id), video=document.querySelector('video');
const fmt=x=>x.toFixed(2), press=(b,v)=>b.setAttribute('aria-pressed',v);
let current, zoom=true, guide=true;
function inspect(angle){
 const {folder,result:r}=current;
 el('views').innerHTML=[1,2].map(i=>{
 const src=folder+'/'+r.scene+'-car'+i+'-'+angle+'.jpg';
 return '<div>Car '+i+'<a href="'+src+'"><img src="'+src+'"></a></div>'}).join('');
 for(const b of el('angles').children)press(b,b.textContent===angle);
}
function crop(){
 const points=current.stack.front_hull;
 const mid=i=>(Math.min(...points.map(p=>p[i]))+Math.max(...points.map(p=>p[i])))/2;
 const clamp=(x,max)=>Math.max(0,Math.min(x,max));
 el('nose').setAttribute('viewBox',zoom&&points.length?[clamp(mid(0)-184,912),clamp(mid(1)-103.5,513),368,207].join(' '):'0 0 1280 720');
 el('bar').style.display=guide?'':'none'; press(el('zoom'),zoom);press(el('guide'),guide)
}
function show(run){
 current=run; const {folder,result:r,stack:s}=run, file=folder+'/'+r.scene;
 for(const b of document.querySelector('nav').children)press(b,b.textContent===run.label);
 video.src=folder+'/vehicle-lab-'+r.scene+'.mp4';video.poster=file+'-car1-front.jpg';video.playbackRate=1;
 el('slow').textContent='¼ speed';
 el('play').href='http://127.0.0.1:__PORT__/vehicle-lab.html?mode=drive&car=kit_midsize&visual=full&cam=orbit&cars=2&pairTest='+r.scene+'&startKmh='+Math.round(r.cars[0].launch_kmh)+'&surface=1&wallContact=1&seriesBar=1&edge=1&selfSplit=0&continuous=1&wide=0&debris=0&panelDetail=folds&sheetFracture=1&play=1';
 const adaptive=r.withdrawal==='pose';
 const powered=r.power_start_s!==null;
 el('start').disabled=el('end').disabled=!powered;
 el('start').dataset.t=r.power_start_s??2.2;
 el('end').dataset.t=r.power_end_s??4.1;
 el('play').textContent=adaptive?'Run fixed control in Vehicle Lab ↗':'Run in Vehicle Lab ↗';
 el('policy').textContent='Both cars brake from 0.55 s. '+(adaptive?
    'After both stay below 0.5 m/s for 0.10 s, each selects the direction away from the other car. ':
    'The control uses fixed directions. ')+(powered?
    'Power runs from '+fmt(r.power_start_s??2.2)+' to '+fmt(r.power_end_s??4.1)+' s, then both cars brake. '+
    (r.throttle_signs?'Car 1 / Car 2 · '+r.throttle_signs.map(v=>v<0?'reverse':'forward').join(' / ')+'.':''):
    'The cars did not settle by 3.40 s, so both stayed on the brakes.');
 el('data').href=folder+'/drive.json';el('raw').href=folder+'/stack.json';
 el('verdict').textContent=r.powered_pass?'Both drove apart':'Powered separation failed';
 el('verdict').className=r.powered_pass?'good':'bad';
 el('travel').innerHTML='<table><tr><th>Vehicle</th><th>Before power</th><th>Travel along command</th></tr>'+r.cars.map((c,i)=>
 '<tr><td>Car '+(i+1)+'</td><td>'+fmt(c.pre_power_mps)+' m/s</td><td>'+fmt(c.aligned_travel_m)+' m</td></tr>').join('')+'</table>';
 el('summary').textContent=(r.final_gap_m>0?'Final clearance ≥ '+fmt(r.final_gap_m)+' m. ':'No positive clearance established. ')+r.samples_with_hits+' of '+r.samples+' poses with intersecting live collision faces.';
 if(r.new_broken_links)el('summary').textContent+=' New broken attachment links A / B · '+r.new_broken_links.join(' / ')+'.';
 if(r.plastic_damage_confirmed_a)el('summary').textContent+=' Car A sustained at least '+r.sustained_yield_excess_a+' more yielded beams than before impact.';
 el('photo').setAttribute('href',file+'-car1-front.jpg'); el('bar').setAttribute('points',s.front_hull.join(' '));crop();
 el('motion').innerHTML='<table><tr><th>Time</th><th>Cover</th><th>Grille</th><th>Steel</th><th>Overlap</th></tr>'+s.frames.filter(f=>[0,21,24,28,42,132,330].includes(f.frame)).map(f=>{
 const hit=f.steel_hits.cover||f.steel_hits.grille;
 return '<tr><td>'+fmt(f.t)+' s</td>'+['cover','grille','steel'].map(k=>'<td>'+Math.round(f.rearward_mm[k])+'</td>').join('')+'<td class="'+(hit?'bad':'')+'">'+(hit?'Yes':'—')+'</td></tr>'}).join('')+'</table>';
 el('detail').textContent='Tracked central patches relative to the cabin. Overlap means steel intersected the packed cover or grille. At most '+s.max_bar_nodes_on_live_faces+' of '+s.bar_nodes+' steel nodes belonged to live collision faces. '+s.candidate_side_changes.length+' possible point crossings in the sampled poses.';
 el('doors').hidden=run.door_hits===null;el('doors').href=folder+'/doors.json';
 if(run.door_hits?.length)el('summary').textContent+=' Packed nose and door meshes intersect in '+run.door_hits.length+' of 13 selected poses, including '+fmt(run.door_hits[0])+' s.';
 if(run.nose?.length)el('summary').textContent+=' Intersecting nose mesh pairs before final GPU effects · '+run.nose.map(([t,n])=>fmt(t)+' s → '+n).join(' · ')+'.';
 const c=run.ledger;
 el('ledger').innerHTML=c?
  '<b>Continuous contact · '+c.steps+' substeps</b><br>Net impulse work removed '+fmt(c.net_impulse_work_removed_j)+
  ' J ('+fmt(c.removed_percent_of_launch)+'% of launch energy) · peak positive work '+fmt(c.peak_positive_work_j)+' J · raw mechanical change '+fmt(c.raw_mechanical_delta_j)+
  ' J. The raw sum includes stored spring energy on held nodes. Covers both cars and self-contact. '+
  'Excludes road, beam damping and discrete force passes.<br>Selected point crossings after response · '+
  c.across+' between cars · '+(c.remaining-c.across)+' within a car. <a href="'+folder+'/contact.json">Substep report</a>':
  'Contact energy removal unavailable for this recording.';
 if(c?.removed_percent_of_launch>=100)el('ledger').innerHTML+='<p class="bad">Energy review required. Accumulated impulse work reaches launch energy. This includes ongoing loading and powered withdrawal, so it cannot be attributed to initial impact alone.</p>';
 inspect('front')
}
for(const k of ['front','left','right']){const b=document.createElement('button');b.textContent=k;b.onclick=()=>inspect(k);el('angles').append(b)}
for(const r of runs){const b=document.createElement('button');b.textContent=r.label;b.onclick=()=>show(r);document.querySelector('nav').append(b)}
el('zoom').onclick=()=>{zoom=!zoom;crop()};el('guide').onclick=()=>{guide=!guide;crop()};
for(const b of document.querySelectorAll('[data-t]'))b.onclick=()=>{video.pause();video.currentTime=+b.dataset.t};
el('slow').onclick=()=>{video.playbackRate=video.playbackRate===1?.25:1;el('slow').textContent=video.playbackRate===1?'¼ speed':'1× speed';video.play()};
show(runs[0]);
</script>"""


if __name__ == "__main__":
    root = Path(sys.argv[1])
    runs = [load(root, case) for case in sys.argv[2:]]
    if len({r["result"]["rigDigest"] for r in runs}) != 1:
        raise ValueError("Expected one matching kit rig")
    for run in runs:
        r = run["result"]
        print(run["label"], "powered", r["powered_pass"], "crossing samples", r["samples_with_hits"])
    port = int(os.environ.get("KIT_LAB_PORT", "8787"))
    if not 0 < port < 65536:
        raise ValueError("Invalid KIT_LAB_PORT")
    study = '<p><a href="offset-study/">Compare the original offset, revised crash and NHTSA footage ↗</a></p>'
    page = PAGE.replace("__PORT__", str(port)).replace("__STUDY__", study if (root/"offset-study/index.html").is_file() else "")
    (root / "index.html").write_text(page.replace("__RUNS__", json.dumps(runs, allow_nan=False).replace("<", r"\u003c")))
