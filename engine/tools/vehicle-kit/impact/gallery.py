"""Create a portable before / after inspection page from studio.py render folders."""
import argparse
import base64
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("views", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--before", type=Path)
parser.add_argument("--impacts", action="store_true",
                    help="include matching post and wall stills from sibling run directories")
args = parser.parse_args()

html="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Rubble · Mid-size studio</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{background:#12171c;color:#ecf1f5;margin:0;font-family:-apple-system,BlinkMacSystemFont,sans-serif}
main{max-width:1480px;padding:2.4vw;margin:auto}header,footer,nav,.tools{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:20px}h1{font-size:clamp(20px,2.2vw,35px);font-weight:550;letter-spacing:-.04em;margin:0}
small{display:block;color:#91b6cd;letter-spacing:.16em;font-size:11px;font-weight:600;margin-bottom:8px}
a,button{background:none;font:inherit;text-decoration:none;cursor:pointer;border:none;border-radius:5px;color:#c2cdd7;padding:8px 11px;font-size:14px}
a{border:1px solid #516675}button:hover,a:hover{background:#293743}button.active{background:#a5d2f1;color:#0e2130;font-weight:550}
nav{gap:3px;margin:8px 0 18px}figure{position:relative;margin:0;overflow:hidden;max-height:72vh}
img{width:100%;max-height:72vh;object-fit:contain;display:block}
#old{position:absolute;top:0;height:100%;clip-path:inset(0 50% 0 0)}
#divider{height:100%;position:absolute;top:0;left:50%;background:white;width:2px;pointer-events:none}
#slider{position:absolute;top:0;left:0;width:100%;height:100%;margin:0;appearance:none;opacity:0;cursor:ew-resize}
#divider:after{content:"◀  ▶";position:absolute;top:50%;background:white;color:#233341;transform:translate(-50%,-50%);border-radius:24px;white-space:pre;padding:8px;font-size:11px}
footer{margin-top:13px;justify-content:space-between;font-size:14px;color:#adbecc}.tools{gap:2px}
#info{margin:8px 0;line-height:1.5}figure:not(.compare) #old,figure:not(.compare) #divider,figure:not(.compare) #slider{display:none}button[hidden]{display:none}
</style>
<main><header><div><small>RUBBLE &nbsp; / &nbsp; VEHICLE KIT</small><h1>Mid-size sedan</h1></div><div class="tools"><a href="3D.html">Open 3D crash poses ↗</a></div></header>
<nav aria-label="Camera"></nav><figure><img id="new" alt="Updated vehicle"><img id="old" alt="Previous vehicle"><div id="divider"></div><input type="range" min="0" max="100" value="50" aria-label="Reveal previous model" id="slider"></figure>
<footer><div id="info"></div><div class="tools" id="tools"><button>Previous</button><button>Compare</button><button>Updated</button></div></footer></main>
<script>const photos = ["""
names=dict(front='Front ¾',side='Left',rear='Rear ¾',windows='Glass',nose='Front',aft='Rear',cabin='Cabin',seats='Seats',cockpit='Cockpit',bench='Rear seats',arch='Wheel',offside='Right',roof='Roof',under='Underside',engine='Engine bay')
names.update(lights='Headlamps', bonnet='Hood', tail='Tail lamps', flank='Detail')
names['front-right']='Front right'
names['rear-left']='Rear left'
def uri(file):
 if not file or not file.is_file():return "''"
 return "'data:image/png;base64,"+base64.b64encode(file.read_bytes()).decode()+"'"
views = [(title, Path(f"{name}.png")) for name, title in names.items()]
if args.impacts:
    views.extend([("Side +96 ms", Path("../post/stills/f0049.png")),
                  ("Wall +92 ms", Path("../wall/stills/f0048.png"))])
for title, file in views:
    after = args.views / file
    if not after.is_file():
        continue
    before = args.before / file if args.before else None
    html += f"['{title}',{uri(after)},{uri(before)}],"
html+="""];
const $=s=>document.querySelector(s), figure=$('figure'), choices=[...document.querySelectorAll('#tools button')];
let index=0, preferred=2;
function select(i){
 index=i;
 const [label,updated,previous]=photos[index];
 const mode=previous?preferred:2;
 [...$('nav').children].forEach((b,j)=>b.classList.toggle('active',i===j));
 choices.forEach((b,j)=>{b.classList.toggle('active',mode===j);b.hidden=!previous;});
 $('#new').src=mode===0?previous:updated;$('#new').alt=label;
 figure.classList.toggle('compare',mode===1);
 if(previous)$('#old').src=previous;
 $('#info').textContent=mode===1?'Drag to compare · Previous on the left, updated on the right':label+' · '+(mode===0?'Previous':'Updated')+' · '+(label.endsWith(' ms')?'Recorded impact':['Cabin','Seats','Engine bay'].includes(label)?'Cutaway':'Complete rig');
}
photos.forEach(([label],i)=>{const b=document.createElement('button');b.textContent=label;b.onclick=()=>select(i);$('nav').append(b)});
choices.forEach((b,i)=>b.onclick=()=>{preferred=i;select(index)});
$('#slider').oninput=e=>{const x=+e.target.value;$('#divider').style.left=x+'%';$('#old').style.clipPath='inset(0 '+(100-x)+'% 0 0)'};
window.onkeydown=e=>{if(e.target.type==='range')return;if(e.key==='ArrowLeft'||e.key==='ArrowRight')select((index+(e.key==='ArrowLeft'?-1:1)+photos.length)%photos.length)};
select(0)
</script></html>"""
if not any((args.views / f'{name}.png').is_file() for name in names):
    parser.error("No studio views in the supplied directory")
if not (args.out.parent / "3D.html").is_file():
    html = html.replace('<a href="3D.html">Open 3D crash poses ↗</a>', '')
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(html, encoding='utf-8')
