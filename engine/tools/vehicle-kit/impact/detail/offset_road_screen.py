"""Two matched compact_hood CPU histories, 2 kHz, with both guards off vs on.

    python3 -I offset_road_screen.py cpu-finalbase.log cpu-final.log DEST/index.html

Use KIT_PAIR_HISTORY=1. Change KIT_PAIR_ROAD and RUBBLE_RIM_GROUND together.
The header checks launch identity, not the binary or the trial file contents.
"""
import argparse
import json
import math
from pathlib import Path
import runpy
from urllib.parse import parse_qs

guard = runpy.run_path(str(Path(__file__).with_name("offset_rim_guard.py")))
FIELDS = ("body_clearance_mm", "rim_clearance_mm")


def load(path, enabled):
    run = guard["parse"](path,enabled)
    rows = [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith("{") and '"motion_mm"' in line]
    values = [[guard["numbers"]([r[key] for r in rows[i::2]],len(rows)//2)
               for key in FIELDS] for i in (0,1)]
    road = [r["pair_ledger_j"]["road_local_ke_j"] for r in rows[::2]]
    guard["numbers"](road,len(rows)//2)
    if (not enabled and any(road)) or max(road)>0:
        raise ValueError("Unexpected continuous road work")
    run.update(values=values, road=road[-1])
    return run


def match(a,b):
    if (a["header"]!=b["header"] or a["start"]!=b["start"] or
            a["energy"]["trial"]!=b["energy"]["trial"] or
            len(a["values"][0][0])!=len(b["values"][0][0]) or
            any(a["summary"][k]!=b["summary"][k] for k in ("steps","initial_ke_j","velocity_mode","end_phase"))):
        raise ValueError("Different launch, controls or duration")
    flags = parse_qs(a["header"][1])
    if flags.get("pairTest")!=["offset"] or len(flags.get("startKmh",[]))!=1:
        raise ValueError("Expected an offset launch")
    speed = float(flags["startKmh"][0])
    if not math.isfinite(speed) or speed<=0:
        raise ValueError("Invalid launch speed")
    return speed


def fmt(x):
    return (f"{x:+.6f}" if 0<abs(x)<.005 else f"{x:+.2f}" if x else "0.00").replace("-","−")


def chart(title, curves, limits):
    lo,hi = limits
    end = (len(curves[0])-1)/2
    x = lambda ms: 50 + 535*ms/end
    y = lambda mm: 12 + 143*(hi-mm)/(hi-lo)
    items = [f'<svg viewBox="0 0 610 185" aria-label="{title} in millimetres">',
             f'<rect x="50" y="{y(0)}" width="535" height="{y(lo)-y(0)}" fill="#38222b"/>']
    for mm in range(lo,hi+1,50):
        items.append(f'<text x="42" y="{y(mm)+5}" text-anchor="end">{mm}</text>'
                     f'<path stroke="{"#f0f6ff" if mm==0 else "#334454"}" d="M50 {y(mm)}h535"/>')
    for ms in range(0,int(end)+1,50):
        items.append(f'<text x="{x(ms)}" y="175" text-anchor="middle">{ms}</text>')
    minima = []
    for cls,curve in zip(("base","joint"),curves,strict=True):
        gap = min(curve)
        ms = curve.index(gap)/2
        minima.append(f'<b class="{cls}">{fmt(gap)} mm at +{ms:g} ms</b>')
        points = " ".join(f"{x(i/2):.2f},{y(v):.2f}" for i,v in enumerate(curve))
        items.append(f'<polyline class="{cls}" points="{points}" stroke="currentColor" stroke-width="2.6" fill="none"/>'
                     f'<circle class="{cls}" cx="{x(ms)}" cy="{y(gap)}" r="4.5" stroke="#101d29" fill="currentColor"/>')
    return f'<article><h2>{title}</h2>{"".join(items)}</svg>Low point &nbsp; {" &nbsp; → &nbsp; ".join(minima)}</article>'


def build(base, joint):
    runs = [load(base,False),load(joint,True)]
    speed = match(*runs)
    values = [v for r in runs for car in r["values"] for field in car for v in field]
    limits = min(-50,50*math.floor(min(values)/50)), max(50,50*math.ceil(max(values)/50))
    charts = "".join(chart(f"{role} &nbsp; / &nbsp; {part}",[r["values"][i][k] for r in runs],limits)
                     for i,role in enumerate(guard["ROLES"]) for k,part in enumerate(("Body nodes","Metal rims")))
    def line(r):
        w = r["energy"]["work_j"]
        return f'ordinary {(w["pair_normal"]+w["pair_friction"])/1000:+.2f} · continuous {w["continuous"]/1000:+.2f}'
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CPU road clearance</title>
<style>
body{{background:#09111a;color:#bbcbdc;font:16px/1.45 system-ui;max-width:1380px;margin:20px auto;padding:0 28px;font-variant-numeric:tabular-nums}}
header{{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap}}strong{{font-size:14px;letter-spacing:.08em}}
h1,h2{{color:#f2f6fc;letter-spacing:-.03em;margin:4px 0}}h2{{font-size:19px}}p{{margin:4px 0}}
main{{display:grid;grid-template-columns:1fr 1fr;gap:13px;margin:14px 0}}
article{{padding:10px 15px;border-radius:13px;background:#111f2d;font-size:15px}}
svg{{display:block;width:100%}}text{{fill:#adbed0;font:13px system-ui}}
.base{{color:#ffae7f}}.joint{{color:#6ce8d2}}polyline.base{{stroke-dasharray:6 3}}
footer{{font-size:14px}}@media(max-width:900px){{main{{grid-template-columns:1fr}}}}
</style><header><strong>CPU REFERENCE &nbsp; / &nbsp; {speed:g} KM/H OFFSET &nbsp; / &nbsp; 2,000 STEPS PER SECOND</strong>
<div><b class="base">┅ Baseline</b> &nbsp; &nbsp; <b class="joint">━ Joint road guard</b></div></header>
<h1>How close do the body and rims get to the road?</h1>
<p>Vertical clearance in mm · Time in ms since the first opposed impulse. The shaded band is below the road.</p>
<main>{charts}</main>
<footer><p>Each curve follows the lowest active ground-contact body node or the lowest of four metal rims.
Dots mark first minima. Tiny negative readings are shown at higher precision.</p>
<p>Whole-step signed work in kJ, both cars including approach &nbsp; <b class="base">Baseline</b> {line(runs[0])} &nbsp; / &nbsp; <b class="joint">Joint guard</b> {line(runs[1])}</p>
<p>Individual road impulses change kinetic energy by <b class="joint">{runs[1]["road"]/1000:+.2f} kJ</b> in the guarded solve.
This is included in the continuous pass kinetic change. Its timing differs from whole-step work.</p>
<p>Both guards change together. This screen measures sampled CPU positions only. Chrome WebGPU and real-world accuracy remain separate checks.</p>
</footer></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ["baseline","joint","html"]:
        ap.add_argument(arg,type=Path)
    args = ap.parse_args()
    page = build(args.baseline,args.joint)
    args.html.parent.mkdir(parents=True,exist_ok=True)
    args.html.write_text(page)
