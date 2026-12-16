"""Does the target's camera-facing cover peel away under its right lamp?

From engine/ after offset_replay.py --side, use the same export and paired film.
    python3 -I tools/vehicle-kit/impact/detail/offset_peel.py RIG RUN MOVIE/fast --html MOVIE/peel.html >MOVIE/peel.json

For sparse --offsetTrial captures add --trial. Only the reference half of
the movie is used. Each trial supplies its own C004 images and 2 kHz traces.
Colour occupancy is a screen for visual review. A real fastener failure
cannot be identified from colour or from projected displacement alone.
"""
import argparse
import base64
import gzip
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np

HERE = Path(__file__).parent
LAMP = runpy.run_path(str(HERE/'offset_lamp.py'))
SIDE = runpy.run_path(str(HERE/'offset_side.py'))
REPLAY = runpy.run_path(str(HERE/'offset_replay.py'))
TRIALS = runpy.run_path(str(HERE/'offset_trials.py'))
LOADS = runpy.run_path(str(HERE/'offset_loads.py'))
W, H = SIDE['WIDTH'], SIDE['HEIGHT']
# Manual search windows for the visible, bright B lamp in the fixed C004 half.
SEEDS = {0:(545,451),42:(535,451),64:(493,452),94:(400,460),
         134:(263,468),145:(227,468),170:(147,468)}


def project(points, camera):
    eye = np.array(camera['eye'])
    forward = np.asarray(camera['at'],float)-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,camera['up'])
    right /= np.linalg.norm(right)
    offsets = points-eye
    depth = offsets @ forward
    if not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError('Invalid side camera depth')
    basis = np.stack([right,np.cross(forward,right)]).T
    uv = (offsets @ basis)*(H/2/np.tan(camera['fov']/2))/depth[...,None] + [W/2,H/2]
    return uv, depth


def reference_lamp(image, seed):
    x, y = seed
    patch = image[y-24:y+24,x-42:x+42]
    if patch.shape != (48,84,3):
        raise ValueError('Clipped reference lamp')
    rows, cols = np.where(patch.min(2)>205)
    if len(rows)<500 or len(rows)>3000:
        raise ValueError('Missing or ambiguous reference lamp')
    return int(cols.mean())+x-42, int(rows.mean())+y-24


def sample(image, anchor, channel):
    """Red or blue exceeds both other channels. Sweep the window and threshold."""
    x,y = map(int,anchor)
    y += 37
    values = []
    for dx in (0,-6,6):
        for dy in (0,-6,6):
            region = image[y+dy-11:y+dy+11,x+dx-15:x+dx+15].astype(int)
            if region.shape != (22,30,3):
                raise ValueError('Clipped bumper patch')
            diff = region[:,:,channel]-np.delete(region,channel,axis=2).max(2)
            values.extend(round(float((diff>cut).mean()*100),1) for cut in (18,12,24))
    return dict(lamp=[x,y-37],box=[x-15,y-11,30,22],pct=values[0],low=min(values),high=max(values))


def tie_events(parts, breaks):
    """Follow all camera-side cover and lamp ties. Exclude compression supports."""
    cover = {n[0] for n in parts['bumper_F']['nodes'][1:]}
    lamp = {n[0] for n in parts['headlamp_r']['nodes'][1:]}
    lost = {tuple(sorted((a,b))): ms for a,b,ms in breaks}
    events = {}
    for part in parts.values():
        for a,b,beam in part['beams'][1:]:
            if beam['beamType'] != '|NORMAL' or (a in cover) == (b in cover):
                continue
            node, other = (a,b) if a in cover else (b,a)
            if not node.endswith('r') and other not in lamp:
                continue
            name = beam.get('breakGroup')
            if not isinstance(name,str) or not name:
                raise ValueError('Unknown right cover tie')
            event = events.setdefault(name,dict(lamp=other in lamp,links=[]))
            event['links'].append(dict(cover=node, other=other, lostMs=lost.get(tuple(sorted((a,b))))))
    if not any(v['lamp'] for v in events.values()) or not any(not v['lamp'] for v in events.values()):
        raise ValueError('Missing right lamp or cover attachments')
    return events


def check_depth(depth, ids):
    columns = depth[:,[ids['bpf3r'],ids['bpf3l']]]
    if not np.all(columns[:,0] < columns[:,1]):
        raise ValueError('Target right grip no longer nearer the camera')
    return columns


def sparse_keys(trial, budget, reference):
    # Step indices can differ. Compare only times relative to each opposed kick.
    if (trial['cameras'] != reference['cameras'] or reference['count'] != 321
            or trial['clock'] != 'opposed-5Ns' or trial['zero'] != budget['kickStep']
            or budget['launchKmh'] != 115 or budget.get('assembly') == 'subcompact'
            or not TRIALS['height_control'](trial['query'],True,budget['cars'])[1]):
        raise ValueError('Expected a matching 7371 camera and rolling midsize trial')
    keys = {s['ms']:s['views']['004'] for s in trial['shots']
            if s['ms'] in SEEDS and s['step'] == trial['zero']+s['ms']*2}
    if list(keys) != list(SEEDS):
        raise ValueError('Missing or off-clock side views')
    return keys


def sparse_view(path):
    dims = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height','-of','csv=p=0',str(path)],text=True).strip()
    if dims != '1536,1024':
        raise ValueError('Unexpected C004 trial dimensions')
    rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',f'scale={W}:{H}',
                                   '-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    return np.frombuffer(rgb,np.uint8).reshape(H,W,3)


def add_disk(window,side,key,ms,trial):
    # A sparse candidate must never display another run's tracking overlays.
    if ms<=SIDE['LAST_MS'] and (not trial or key=='reference'):
        disk = side[key][ms]['forward']
        window['disk'] = [disk['x'],disk['y']]


def paired_frames(folder,run,sparse):
    vf = 'select=' + '+'.join(f'eq(n\\,{20+m})' for m in SEEDS)
    if sparse:
        vf += f',crop={W}:{H}:0:0'
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(folder/'film-004.mp4'),
        '-vf',vf,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    if sparse:
        reference = np.frombuffer(raw,np.uint8).reshape(len(SEEDS),H,W,3)
        views = np.stack([sparse_view(run/'film'/f'004-{ms}.jpg') for ms in SEEDS])
        return np.concatenate([reference,views],axis=2)
    return np.frombuffer(raw,np.uint8).reshape(len(SEEDS),H,2*W,3)


def analyse(rig,run,folder,*,trial=False):
    read = REPLAY['read']
    if trial:
        film,_ = TRIALS['verify'](run)
    else:
        film = REPLAY['verify'](run,folder)['film']
    side = SIDE['build'](folder)
    budget = LOADS['audit'](rig,run,trial=trial)
    keys = sparse_keys(film,budget,read(folder/'film.json')) if trial else None
    if budget['kickStep'] != film['zero'] or budget['nodesHash'] != film['nodesHash']:
        raise ValueError('Mismatched contact step or recording')
    doc = {k:v for path in read(rig/'files.json') if path.endswith('.jbeam')
           for k,v in read(rig/path).items()}
    parts = {n.removeprefix('kit_midsize_'):doc[n] for _,n,*_ in doc['kit_midsize']['slots'][1:]}
    ids = {n:i for i,n in enumerate(n for p in parts.values() for n,*_ in p['nodes'][1:])}
    events = tie_events(parts,budget['cars'][1]['breaks'])
    with gzip.open(run/'film/loads.json.gz') as f:
        rec = json.load(f)
    xyz = np.array([row['cars'][1]['after'] for row in rec['frames']]).reshape(-1,len(ids),3)
    times = (np.array([row['step'] for row in rec['frames']])-film['zero'])/2
    uv,depth = project(xyz,film['cameras']['004'])
    columns = check_depth(depth[times<=max(SEEDS)],ids)
    # Select a lamp proxy by design location. Stop if a new reduction loses it.
    lamp = min(parts['headlamp_r']['nodes'][1:],
               key=lambda n: np.linalg.norm(np.array(n[1:4])-[-.765,-.612,.712]))
    if np.linalg.norm(np.array(lamp[1:4])-[-.765,-.612,.712])>.06:
        raise ValueError('Review lamp proxy for this rig')
    grip = ids['bpf3r']
    zero = np.searchsorted(times,0)
    fender = min((n[0] for n in parts['fender_R']['nodes'][1:]),
                 key=lambda n: np.linalg.norm(xyz[zero,ids[n]]-xyz[zero,grip]))
    separation = np.linalg.norm(xyz[:,ids[fender]]-xyz[:,grip],axis=1)*1000
    gap = separation-separation[zero]
    images = paired_frames(folder,run,trial)
    housing = [n[0] for n in parts['headlamp_r']['nodes'][1:]]
    motion = LAMP['motion'](xyz, times, ids, housing, events, SEEDS)
    baseline = {}
    rows = []
    for (ms, seed),image in zip(SEEDS.items(),images):
        i = np.searchsorted(times,ms).item()
        ref = sample(image[:,:W],reference_lamp(image[:,:W],seed),0)
        sim = sample(image[:,W:],uv[i,ids[lamp[0]]].round(),2)
        if not ms and min(ref['pct'],sim['pct'])<75:
            raise ValueError('Inspect initial bumper patch')
        for key,window in [('reference',ref),('simulation',sim)]:
            add_disk(window,side,key,ms,trial)
            pixels, channel = (image[:,:W], 0) if key == 'reference' else (image[:,W:], 2)
            edge = LAMP['edge_samples'](pixels, window['lamp'], channel)
            window['edge'] = LAMP['edge_shift'](baseline.setdefault(key, edge), edge)
        active = [name for name,v in events.items()
                  if any(e['lostMs'] is None or e['lostMs']>ms for e in v['links'])]
        rows.append(dict(ms=ms,reference=ref,simulation=sim,
                         review=sim['low']-ref['high']>=50,
                         rightLeftDepthM=columns[i].round(3).tolist(),
                         gripFenderPx=uv[i,[grip,ids[fender]]].round(1).tolist(),
                         separationChangeMm=round(float(gap[i]),1),active=active))
    end = np.searchsorted(times,max(SEEDS),side="right")
    peak = int(np.argmax(gap[zero:end]))+zero
    return dict(camera="004",target="B",side="right",surveyEndMs=300,
                mode='sparse' if trial else 'movie',zero=film['zero'],clock=film['clock'],
                referenceMovie=side['movie'],movie=None if trial else side['movie'],trialViews=keys,
                rigDigest=film['rigDigest'],nodesHash=film['nodesHash'],
                lamp=lamp[0],grip='bpf3r',fender=fender,initialSeparationMm=round(float(separation[zero]),1),
                peakChangeMm=round(float(gap[peak]),1),peakMs=float(times[peak]),
                rightTies=events,lampMotion=motion,rows=rows),images,budget


def build(rig,run,folder,*,trial=False):
    return analyse(rig,run,folder,trial=trial)[:2]


def edge_guide(data):
    """Hold the initial paint tick fixed relative to the lamp in this frame."""
    x,y = data['lamp']
    edge = data['edge']
    shift = edge['shiftPx']
    if shift is None:
        return '', 'No clear edge'
    y += 37
    end = x+edge['fromLampPx']
    start = end-shift
    guide = (f'<path d="M{start} {y-7}v14 M{start} {y}H{end}" stroke="white"/>'
             f'<path d="M{end} {y-10}v20" stroke-width="3"/>')
    return guide, f'Edge {shift:+d} px · range {edge["lowPx"]:+d} to {edge["highPx"]:+d}'


def article(row,image,k,title):
    """One camera crop, with marks anchored in the half-frame pixel system."""
    out = []
    ms = row['ms']
    name,colour = ('simulation','#5bf2d1') if k else ('reference','#ffbf53')
    data = row[name]
    x,y = data['lamp']
    a,b,w,h = data['box']
    left,top = max(0,x-190),350
    crop = image[top:top+260,k*W+left:k*W+left+352]
    frame = subprocess.check_output(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s','352x260','-i','pipe:0','-frames:v','1','-c:v','png','-f','image2pipe','pipe:1'],
        input=crop.tobytes())
    uri = base64.b64encode(frame).decode()
    out.append(f'''<article style="color:{colour}"><header><b>{title}</b>+{ms} ms</header>
<svg viewBox="{left} {top} 352 260" role="img" aria-label="{title} lamp and bumper">
<image x="{left}" y="{top}" width="352" height="260" href="data:image/png;base64,{uri}"/>
<g><circle cx="{x}" cy="{y}" r="3"/><path d="M{x} {y+3} V{b}" stroke-dasharray="2 2"/>
<rect x="{a}" y="{b}" width="{w}" height="{h}"/>''')
    guide, caption = edge_guide(data)
    out.append(guide)
    if 'disk' in data:
        u,v = data['disk']
        out.append(f'<circle cx="{u}" cy="{v}" r="13" stroke="white"/>')
    if k:
        (u,v),(s,t) = row['gripFenderPx']
        out.append(f'''<path d="M{u} {v} L{s} {t}" stroke="#ff93c4"/>
<circle cx="{u}" cy="{v}" r="3" stroke="#ff93c4" fill="#ff93c4"/>
<circle cx="{s}" cy="{t}" r="3" stroke="#ff93c4"/>''')
    out.append(f'''</g></svg><footer><b>{data['pct']:g}% {'blue' if k else 'red'} in box</b>
<span>{caption}</span></footer></article>''')
    return ''.join(out)


def sheet(result,images):
    """Use one exact decoded picture per key, with optional projected landmarks."""
    out = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>7371 · Right bumper cover</title>
<style>
body{margin:auto;padding:2vw;max-width:1240px;background:#09111a;color:#e8f2ff;font:16px/1.45 system-ui}
h1,p{margin:0 0 10px}h1{font-size:clamp(21px,3vw,32px)}
p,small{color:#bdd0df}nav,header,footer{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header,footer{justify-content:space-between}nav{margin:14px 0}
button,label{font:600 16px system-ui;cursor:pointer;color:inherit}
button{background:#162538;border:1px solid #38485b;border-radius:8px;padding:9px 16px}
button[aria-pressed=true]{color:#071e26;background:#87ecdc}
article{border-radius:10px;overflow:hidden;background:#122132}
header,footer{padding:9px 14px}strong{color:#ffbb73}
aside{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
svg{display:block;width:100%}g{stroke:currentColor;stroke-width:1.5;fill:none;filter:drop-shadow(0 1px 1px #000)}
#hide:checked~section g,section[hidden]{display:none}
section p{padding:10px 14px;background:#152538;border-radius:8px}
@media(max-width:700px){aside{grid-template-columns:1fr}}
</style><h1>Does the bumper pull away below the lamp?</h1>
<p>Target B · right front corner · C004. Follow the box as red paint gives way to exposed structure in the film.
White tick = initial paint edge relative to the lamp. Coloured tick = current edge. Pink points = cover and fender.</p>''']
    if result['mode']=='sparse':
        out.append(f'''<p><strong>Sparse trial · {result['rigDigest'][:12]}</strong> · Seven captured frames aligned
to this trial’s first opposed impulse. Only the reference has disk guides.
The attachment history uses the full 2 kHz survey.</p>''')
    data_url = base64.b64encode(json.dumps(result,allow_nan=False).encode()).decode()
    start = next((r['ms'] for r in result['rows'] if r['review']),0)
    out.append('<nav aria-label="Time from contact">'+''.join(
        f'<button data-ms="{m}" aria-pressed="{str(m==start).lower()}">+{m} ms</button>' for m in SEEDS)
        +'</nav><input type="checkbox" id="hide"><label for="hide"> Hide guides</label>')
    for row,image in zip(result['rows'],images,strict=True):
        ms = row['ms']
        out.append(f'<section id="t{ms}"{"" if ms==start else " hidden"}><aside>')
        for k,title in enumerate(('NHTSA 7371','Rubble')):
            out.append(article(row,image,k,title))
        out.append('</aside><p>')
        if row['review']:
            out.append('<strong>Review the cover · </strong>')
        out.append(f'''Rubble has {len(row['active'])} of {len(result['rightTies'])} attachment groups
with a surviving right cover link here. Grip to fender distance changed by {row['separationChangeMm']:+.1f} mm.</p></section>''')
    ties = [t for t in result['lampMotion']['ties'] if t['liveSamples']]
    if ties:
        tie = max(ties,key=lambda t:t['peakVectorChangeMm'])
        from html import escape
        out.append(f'''<p><b>What held the cover?</b> Through +{result['lampMotion']['throughMs']} ms,
the largest sideways or length change at a live lamp tie occurred on
<code>{escape(tie['cover'])}</code> at +{tie['peakMs']:g} ms.
The endpoint vector changed by {tie['peakVectorChangeMm']} mm relative to the lamp.
Peak axial extension was {tie['maxExtensionMm']} mm.
This includes rotation of the link. The lamp fit has up to {result['lampMotion']['maxHousingRmsMm']} mm RMS error.</p>''')
    out.append('''<p>Edge shift follows the first continuous paint strip 37 pixels below the lamp.
The range varies the row by ±5 pixels and the colour threshold from 12 to 24.
A positive value means the edge moved towards the nose. The edge can change with visibility.
These are image pixels, not physical clip travel.</p>''')
    out.append(f'''<p>Camera depth at contact is {result['rows'][0]['rightLeftDepthM'][0]:.2f} m on the right and
{result['rows'][0]['rightLeftDepthM'][1]:.2f} m on the left. We track the right grip (filled)
and the nearest fender node at contact (hollow). Their initial 3D distance is {result['initialSeparationMm']} mm.
The largest increase through +170 ms is {result['peakChangeMm']} mm at +{result['peakMs']} ms.
These fixed points do not measure the actual panel gap. The link count includes the right side of the shared centre mount, body clips and lamp bonds. Compression supports are excluded.</p>
<p>Each 30 × 22 px box sits 37 px below a lamp landmark. The small circle is the bright lens centroid
within a hand-selected search area in the film and a projected lamp node in Rubble.
The range shifts the box by ±6 px on each axis and varies colour dominance from
12 to 24 levels around 18 on the 255 scale. Review flags require at least 50 percentage
points more blue than red across those variations. Lighting, pose, occlusion and shape can change the score.
The white ring follows the forward disk through +94 ms. A gap can open behind the lamp while the box still shows paint. The film alone cannot identify which fastener released.</p>
<a download="peel-{result['rigDigest'][:12]}.json" href="data:application/json;base64,{data_url}" style="color:#87ecdc">Measurements and attachment histories ↓</a>
<script>for (const button of document.querySelectorAll('button')) button.onclick=()=>{{
for (const b of document.querySelectorAll('button')) b.setAttribute('aria-pressed',b===button);
for (const s of document.querySelectorAll('section')) s.hidden=s.id!=='t'+button.dataset.ms;
}}
const key=new URLSearchParams(location.search).get('ms');
if(key)Array.from(document.querySelectorAll('button')).find(b=>b.dataset.ms===key)?.click();
</script></html>''')
    return ''.join(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--trial',action='store_true',help='Compare sparse trial stills with the reference half only')
    parser.add_argument('--html',type=Path)
    args = parser.parse_args()
    result,frames = build(args.rig,args.run,args.folder,trial=args.trial)
    if args.html:
        args.html.write_text(sheet(result,frames))
    print(json.dumps(result,allow_nan=False,indent=2))
