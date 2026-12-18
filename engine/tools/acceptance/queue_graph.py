"""Draw the published prerequisites with links to this run's CPU evidence."""
from collections import Counter
from html import escape
import re

from dependencies import graph


def diagram(text, groups):
    incoming, _ = graph(text)
    states = {row: state for entries in groups.values() for _,row,state,_ in entries}
    if states.keys() != incoming.keys():
        return ""  # A partial card selection has no targets for the other links.
    labels = dict(re.findall(r'\w+\["\d+ · (\w+) ([^"]+)"\]', text))
    # Positions only. Read every arrow and label from the same roadmap
    # used for scheduling. Keep vehicle and building branches apart.
    pos = {row: (0,i) for i,row in enumerate("V3 V6 V7 V5 V1 V2 B1 B3 B4 B5 B2".split())}
    pos.update(V4=(1,1), B7=(1,7), V8=(2,2.5), X1=(2,5.2),
               B8=(2,8.2), B6=(2,10), G1=(3,5.2), G2=(3,7.2))
    if pos.keys() != states.keys():
        raise ValueError("update CPU graph layout for changed roadmap rows")
    xy = {k:(10+298*x,52+48*y) for k,(x,y) in pos.items()}
    arrows, nodes = [], []
    for target, parents in incoming.items():
        x,y = xy[target]
        for source in parents:
            a,b = xy[source]
            if (source, target) == ("B3","X1"):
                # Pass between the rows above the B7 card.
                path = f"M{a+242},{b} C{a+277},{b} {a+257},{y} {x-5},{y}"
            elif a == x:
                path = f"M{x+121},{b+19} V{y-24}"
            else:
                mid = (a+242+x)/2
                path = f"M{a+242},{b} C{mid},{b} {mid},{y} {x-5},{y}"
            arrows.append(f'<path data-from="{source}" data-to="{target}" d="{path}" />')
        label = escape(labels[target])
        state = states[target]
        nodes.append(f'''<a href="#{target}" data-key="{target}" class="{state}" transform="translate({x} {y})">
<title>{target} · {label} · CPU {state}. Inputs: {", ".join(parents) or "Independent"}</title>
<rect y="-19" width="242" height="38" rx="8"/>
<text x="10" y="5" font-weight="750">{target}</text>
<text x="42" y="5" fill="#183b40">{label}</text>
<text x="233" y="4" text-anchor="end" font-size="10" font-weight="750">{state}</text></a>''')
    captions = "".join(f'<text x="{10+298*i}" y="18">{title}</text>'
                       for i,title in enumerate(["Independent checks","Assemblies","Integrated scenes","Release checks"]))
    totals = " &nbsp; · &nbsp; ".join(f"{n} {s.lower()}" for s,n in sorted(Counter(states.values()).items()))
    return f'''<style>
.map{{overflow-x:auto;margin-top:1.5em}}
#dependencies{{display:block;min-width:980px;width:100%;font-size:13px}}
#dependencies path[data-from]{{fill:none;stroke:#7e9e9c;stroke-width:1.6;marker-end:url(#tip)}}
#dependencies rect{{fill:white;stroke:currentColor;stroke-opacity:.55}}
#dependencies a{{fill:currentColor;text-decoration:none}}
#dependencies a:focus rect,#dependencies a:hover rect{{stroke-width:3;stroke-opacity:1}}
#dependencies .muted{{opacity:.22}}
#dependencies path.selected{{stroke:#00695f;stroke-width:2.6}}
</style>
<strong>CPU results &nbsp; {totals}</strong>
<div class="map"><svg viewBox="0 0 1150 562" id="dependencies" aria-label="Roadmap dependencies">
<defs><marker id="tip" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#507775"/></marker></defs>
<g font-weight="700" fill="#486668">{captions}</g>
{"".join(arrows)}{"".join(nodes)}
</svg></div><small>Hover or focus to trace dependencies in both directions. Select a check to see its assignment and evidence.</small>
<script>
const mapView=document.querySelector('#dependencies');
const arrows=[...mapView.querySelectorAll('[data-from]')];
const checks=[...mapView.querySelectorAll('[data-key]')];
function trace(key){{
  const show=new Set([key]);
  for(const direction of ['from','to']){{
    const branch=new Set([key]);
    for(const k of branch)for(const edge of arrows){{
      if(edge.dataset[direction]!==k)continue;
      const next=edge.dataset[direction==='from'?'to':'from'];
      branch.add(next);show.add(next);
    }}
  }}
  for(const a of checks)a.classList.toggle('muted',!!key&&!show.has(a.dataset.key));
  for(const e of arrows){{
    const active=!!key&&show.has(e.dataset.from)&&show.has(e.dataset.to);
    e.classList.toggle('selected',active);
    e.classList.toggle('muted',!!key&&!active);
  }}
}}
for(const a of checks){{
  a.onmouseenter=a.onfocus=()=>trace(a.dataset.key);
  a.onmouseleave=a.onblur=()=>trace(null);
}}
</script>'''
