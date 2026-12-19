"""C004 right bumper edge travel relative to target B's fender disk.

Run from engine/, using one or more verified --offsetTrial captures:
  python3 -I tools/vehicle-kit/impact/detail/offset_fender_disk.py MOVIE/fast \
    --trial LABEL RIG RUN [--trial LABEL RIG RUN ...] --html PAGE > results.json

The lamp positions the search window and the row sampled by offset_peel.
Only the disk sets the horizontal origin. A disappearing paint strip can
change which part supplies the visible edge. Neither this nor a visible
gap identifies the failing fastener.
"""
import argparse
import base64
from html import escape
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np

PEEL = runpy.run_path(str(Path(__file__).with_name('offset_peel.py')))
W = PEEL['W']
SEARCH = 48
PAD = 10


def peak(crop, radius):
    """Inside the disk, both light quarters must exceed both dark ones."""
    grid = np.arange(-radius, radius) + .5
    u, v = np.meshgrid(grid, grid)
    circle = u*u + v*v <= radius*radius
    size = 2*(SEARCH-PAD)
    windows = np.lib.stride_tricks.sliding_window_view(crop, (2*radius, 2*radius))
    start = PAD-radius
    windows = windows[start:start+size, start:start+size]

    def score(angle):
        # C004 looks across the car. The painted disk turns with the fender.
        theta = np.deg2rad(angle)
        a = u*np.cos(theta) + v*np.sin(theta)
        b = v*np.cos(theta) - u*np.sin(theta)

        def mean(s, t):
            return windows[:, :, circle & (a*s > .1) & (b*t > .1)].mean(axis=2)

        return np.minimum(mean(1, -1), mean(-1, 1)) - np.maximum(mean(1, 1), mean(-1, -1))

    scores = np.maximum.reduce([score(angle) for angle in range(-30, 31, 15)])
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    y, x = np.indices(scores.shape)
    other = scores[(x-j)**2+(y-i)**2 >= 9**2].max()
    return int(j), int(i), float(scores[i, j]), float(other)


def locate(image, seed):
    """Reject partial search windows, ambiguous peaks and unstable centers."""
    x, y = seed
    if not (SEARCH <= x <= image.shape[1]-SEARCH and SEARCH <= y <= image.shape[0]-SEARCH):
        return dict(status='clipped')
    gray = image[y-SEARCH:y+SEARCH, x-SEARCH:x+SEARCH] @ np.array([.299, .587, .114])
    # About 20 pixels across in the fixed camera. Stay inside the outer rim.
    hits = [peak(gray, r) for r in (7, 8, 9)]
    size = 2*(SEARCH-PAD)
    if any(score < 30 for _, _, score, _ in hits):
        return dict(status='weak')
    if any(not (0 < i < size-1 and 0 < j < size-1) for i, j, _, _ in hits):
        return dict(status='boundary')
    if any(other >= .8*score for _, _, score, other in hits):
        return dict(status='ambiguous')
    px = np.array([h[:2] for h in hits]) + [x-SEARCH+PAD, y-SEARCH+PAD]
    if np.ptp(px, axis=0).max() > 2:
        return dict(status='unstable')
    return dict(status='visible', xy=px[1].tolist(), xByRadius=px[:, 0].tolist(),
                contrast=round(hits[1][2], 1))


def measure(disk, sample, baseline=None):
    """Difference of edge-to-disk spans, reusing matched colour sweeps."""
    edge = sample['edge']
    result = dict(disk=disk, edgeY=sample['lamp'][1]+37, shiftPx=None)
    if disk['status'] != 'visible':
        return result
    x, y = disk['xy']
    if baseline is None:
        baseline = disk
    if baseline['status'] != 'visible':
        return result
    dx, dy = x-baseline['xy'][0], y-baseline['xy'][1]
    result.update(diskDx=dx, diskDy=dy)
    if edge['shiftPx'] is None or edge['fromLampPx'] is None:
        return result
    end = sample['lamp'][0]+edge['fromLampPx']
    result.update(edgeX=end, spanPx=end-x)
    return result


def track(images, samples, key):
    x, y = PEEL['SIDE']['SEEDS'][key][1]
    rows = []
    for image, sample in zip(images, samples, strict=True):
        # Never copy markers from a prior run. Use the lamp displacement
        # only to bound the search in this half of this exact frame.
        lamp_dx = sample['lamp'][0]-samples[0]['lamp'][0]
        disk = locate(image, (x+lamp_dx, y))
        row = measure(disk, sample, rows[0]['disk'] if rows else None)
        base = rows[0] if rows else row
        if 'spanPx' in row and 'spanPx' in base:
            # A radius choice applies to both images of the pair.
            offsets = [lamp_dx+a-b for a, b in zip(base['disk']['xByRadius'],
                                                   disk['xByRadius'], strict=True)]
            row.update(shiftPx=row['spanPx']-base['spanPx'],
                       lowPx=sample['edge']['lowPx']+min(offsets),
                       highPx=sample['edge']['highPx']+max(offsets))
        rows.append(row)
    return rows


def build(folder, trials):
    cases, pictures = [], []
    for label, rig, run in trials:
        report, frames = PEEL['build'](Path(rig), Path(run), folder, trial=True)
        times = [r['ms'] for r in report['rows']]
        if times != list(PEEL['SEEDS']) or times[0] != 0:
            raise ValueError('Expected ordered C004 frames from contact')
        if not cases:
            cases.append(dict(label='NHTSA 7371', movie=report['referenceMovie']))
        elif (cases[0]['movie'] != report['referenceMovie']
              or not np.array_equal(pictures[0], frames[:, :, :W])):
            raise ValueError('Reference changed between trials')
        cases.append(dict(label=label, run=str(run), rigDigest=report['rigDigest'],
                          nodesHash=report['nodesHash'], trialViews=report['trialViews'],
                          clock=report['clock'], zero=report['zero']))
        for k in ([0, 1] if not pictures else [1]):
            key = ('reference', 'simulation')[k]
            images = frames[:, :, k*W:(k+1)*W]
            samples = [r[key] for r in report['rows']]
            rows = track(images, samples, key)
            cases[len(pictures)]['rows'] = [dict(ms=ms, lamp=s['lamp'], **row)
                                            for ms, s, row in zip(times, samples, rows, strict=True)]
            pictures.append(images)
    return cases, pictures


def card(label, row, image, colour):
    x = max(0, min(W-304, row['lamp'][0]-176))
    y = 352
    crop = image[y:y+252, x:x+304]
    png = subprocess.check_output(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', '304x252', '-i', 'pipe:0', '-frames:v', '1', '-c:v', 'png', '-f', 'image2pipe',
        'pipe:1'], input=crop.tobytes())
    disk = row['disk']
    guide = ''
    value = '—'
    note = 'Disk signal · '+disk['status']
    if disk['status'] == 'visible':
        u, v = disk['xy']
        guide = f'<circle cx="{u}" cy="{v}" r="13" stroke="white"/>'
        note = 'No paired paint edge or starting marker'
    if row['shiftPx'] is not None:
        end, line = row['edgeX'], row['edgeY']
        start = end-row['shiftPx']
        value = f"{row['shiftPx']:+d} px"
        note = f"Range {row['lowPx']:+d} to {row['highPx']:+d} px"
        guide += f'''<path stroke="white" stroke-dasharray="3 3"
          d="M{u} {v+13} V{line} H{start} M{start} {line-12} v24"/>
          <path stroke-width="2.5" d="M{start} {line} H{end} M{end} {line-12} v24"/>'''
    return f'''<article style="color:{colour}">
    <h2>{escape(label)}</h2><svg viewBox="{x} {y} 304 252" role="img" aria-label="Right front fender">
    <image x="{x}" y="{y}" width="304" height="252" href="data:image/png;base64,{base64.b64encode(png).decode()}"/>
    <g>{guide}</g></svg><footer><b>{value}</b> {note}</footer></article>'''


def sheet(cases, pictures):
    data = base64.b64encode(json.dumps(cases, allow_nan=False).encode()).decode()
    sections, buttons = [], []
    for i, ms in enumerate(PEEL['SEEDS']):
        buttons.append(f'<button data-ms="{ms}">+{ms} ms</button>')
        cards = ''.join(card(case['label'], case['rows'][i], frames[i],
                             '#ffc267' if k == 0 else '#7df3df')
                        for k, (case, frames) in enumerate(zip(cases, pictures, strict=True)))
        sections.append(f'<section id="m{ms}" hidden>{cards}</section>')
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>7371 · Fender and cover</title>
<style>
body{{margin:auto;background:#0a121c;color:#edf4ff;font:16px/1.45 system-ui;max-width:1480px;padding:2vw}}
h1{{font-size:clamp(21px,3vw,34px);margin:4px 0}}h2,footer{{font-size:18px;padding:12px 16px;margin:0}}
small,a{{color:#7df3df}}small{{font-weight:700;letter-spacing:.1em}}p{{color:#c2d1e0;margin:8px 0 16px}}
nav,footer{{display:flex;align-items:center;gap:10px;flex-wrap:wrap}}label,button{{cursor:pointer}}
button{{background:#17273a;color:inherit;padding:9px 13px;border-radius:8px;border:1px solid #415265;font:600 16px system-ui}}
button[aria-pressed=true]{{background:#87ecdc;color:#0a1820}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:12px;margin:16px 0}}
article{{border-radius:12px;background:#132235;overflow:hidden}}
svg{{display:block;width:100%}}g{{fill:none;stroke:currentColor;stroke-width:1.5;filter:drop-shadow(0 1px 1px #000)}}
section[hidden],body:has(#clean:checked) g{{display:none}}
footer{{font-size:15px;justify-content:space-between}}b{{font-size:25px}}
</style>
<small>CAMERA 004 · TARGET B · RIGHT FRONT</small>
<h1>How far does the cover move ahead of the fender?</h1>
<p>Follow the white ring on the fender. The dashed line shows where the bumper edge started relative to that marker.
The coloured tick shows the visible edge now. Positive movement is toward the nose →</p>
<nav>{''.join(buttons)}<label><input type="checkbox" id="clean"> Hide guides</label></nav>
{''.join(sections)}
<p>Film at 112.7 km/h and Rubble at 115 km/h. Each view uses its own impact frame and disk.
We look for a continuous strip of paint below the lamp. The range varies the row, colour threshold and disk size.
A dash means the marker or edge could not be confirmed. Perspective and occlusion affect these projected distances.
They cannot identify a broken clip.</p>
<a href="data:application/json;base64,{data}" download="fender-disk.json">Save measurements and capture IDs ↓</a>
<script>
const buttons=[...document.querySelectorAll('button')];
for(const b of buttons)b.onclick=()=>{{
 for(const item of buttons)item.setAttribute('aria-pressed',item===b);
 for(const view of document.querySelectorAll('section'))view.hidden=view.id!=='m'+b.dataset.ms;
}};
const time=new URLSearchParams(location.search).get('ms')||'134';
(buttons.find(b=>b.dataset.ms===time)||buttons[0]).click();
</script></html>'''


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--trial', action='append', nargs=3, metavar=('LABEL', 'RIG', 'RUN'), required=True)
    cli.add_argument('--html', type=Path)
    args = cli.parse_args()
    cases, pictures = build(args.folder, args.trial)
    if args.html:
        args.html.write_text(sheet(cases, pictures))
    print(json.dumps(cases, indent=2, allow_nan=False))
