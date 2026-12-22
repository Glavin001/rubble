"""Compare 7371 approach heights and the first opposed hood corner impulses.

From engine/ with NumPy and Pillow:
out/cine/venv/bin/python -I tools/vehicle-kit/impact/detail/offset_attitude.py \
  out/rail/compact/wing3 out/ccfix/release/offset-study/fast/film.json \
  out/p0/compactRoadHalf115 out/p0/compactTape115
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
WORK = runpy.run_path(str(HERE/'offset_work.py'))
PROJECT = runpy.run_path(str(HERE/'offset_geometry.py'))['project']
SITES = ['hd1c', 'hd7l', 'hd3l', 'hd6l', 'hd3r', 'hd2c', 'hd7r']


def common_edge(a, b):
    """Clip both hd7l–hd3l segments to the same X interval. Units mm."""
    if a[0,0] >= a[1,0] or b[0,0] <= b[1,0]:
        return None
    low, high = max(a[0,0],b[1,0]), min(a[1,0],b[0,0])
    if low >= high:
        return None
    x = np.linspace(low, high, 3)
    def sample(segment):
        return np.array([np.interp(x, segment[:,0], segment[:,i]) for i in (1,2)])
    dy, dz = sample(b[::-1]) - sample(a)
    return dict(x=x.round(2).tolist(), heightBminusA=dy.round(2).tolist(),
                trackBminusA=dz.round(2).tolist())


def side(a, b):
    # Coordinates in the image grow downwards. Positive means B appears above A.
    return dict(aPx=a.tolist(), bPx=b.tolist(), bAboveAPx=round(float(a[1]-b[1]),2))


def projection(camera, h):
    # C004 sees A's left and B's right. Glare can make a visible lip
    # ambiguous. Show the full range on each physical leading edge.
    edges = [np.array([PROJECT(camera, [1152,768], pt) for pt in row[[4,6,0,1,2]]]) for row in h]
    near = side(edges[0][-1].round(2),edges[1][0].round(2))
    a, b = [edge[:,1] for edge in edges]
    return dict(nearCorners=near, centreTips=side(edges[0][2].round(2),edges[1][2].round(2)),
                bAboveARangePx=np.round([min(a)-max(b),max(a)-min(b)],2).tolist())


def traces(film):
    rows = [json.loads((HERE/f'7371-{role}.json').read_bytes())['004'] for role in ['striker','target']]
    if any(t['size'] != [1152,768] or t['source'] != film['movies']['004']['source'] for t in rows):
        raise ValueError('Need the matching NHTSA 7371 C004 view')
    return {ms: side(*(np.array(t['origin']) + t['keys'][str(ms)][0] for t in rows))
            for ms in (-20,0,20)}


def pitch(delta):
    return np.degrees(np.arctan2(delta[1], np.hypot(delta[0],delta[2]))).round(3).item()


def impulses(rows, ids, nodes):
    # The ordinary pair impulse is scheduled on the previous row.
    budgets = [row['budget'] for row in rows]
    pair = WORK['sparse']('nextPairNs', budgets[:-1],len(ids))
    cc = WORK['sparse']('ccDv', budgets[1:],len(ids))
    return pair[:,nodes], cc[:,nodes]


def events(kick, pair, cc):
    out = {}
    for name, signal in [('firstOrdinary', pair), ('firstVerticalContinuous', cc)]:
        # Ignore changes below 0.005 Ns or 0.1 m/s on hd3l.
        mask = np.linalg.norm(signal[:,:,2],axis=2)>.005 if name=='firstOrdinary' else abs(signal[:,:,2,1])>.1
        hits = np.flatnonzero(np.any(mask,axis=1))
        if hits.size:
            i = int(hits[0])
            out[name] = dict(ms=(i+1-kick)/2, pairNs=pair[i,:,2].round(4).tolist(),
                             ccVerticalMps=cc[i,:,1:4,1].round(4).tolist())
    return out


def audit(rig, folder, film):
    _, budget, frames, _, ids, report = WORK['load'](rig, folder)
    if budget['assembly']!='subcompact' or budget['launchKmh']!=115:
        raise ValueError('Need the compact 115 km/h offset survey')
    kick = budget['kickStep']-frames[0]['step']
    if kick!=60:
        raise ValueError('Need first opposed kick as time zero')
    frames = frames[:kick+85]  # through +42 ms
    pos = np.array([[c['after'] for c in f['cars']] for f in frames]).reshape(-1,2,len(ids),3)
    nodes = [ids.index(s) for s in SITES]
    pair, cc = [np.stack(x,axis=1) for x in zip(*(impulses([f['cars'][k] for f in frames],ids,nodes)
                                                 for k in (0,1)))]
    changes = events(kick,pair,cc)
    times = {-20,0,12,16,18,19,20,25,30,42}
    for e in changes.values():
        times.update([e['ms']-.5,e['ms']])
    def hubs(row, end):
        return row[[ids.index(f'hub_{end}{s}_a{j}') for s in 'lr' for j in 'io']].mean(0)
    summary = []
    for ms in sorted(times):
        raw = pos[kick+int(ms*2)]
        h = raw[:,nodes]
        summary.append(dict(ms=ms,c004=projection(film['cameras']['004'],h),
            hubAxisDeg=[pitch(hubs(p,'f')-hubs(p,'r')) for p in raw],
            hoodAxisDeg=[pitch(p[0]-p[5]) for p in h],
            lipCentreBminusAMm=((h[1,0]-h[0,0])*1000).round(2).tolist(),
            cornerHeightMm=(h[:,2,1]*1000).round(2).tolist(),
            commonEdgeMm=common_edge(*(h[:,1:3]*1000))))
    return dict(folder=folder.name, rig=report['rig'], nodesHash=report['nodesHash'],
                coverOverlap=budget['coverOverlap'], signedWorkKj=WORK['loads']['signed_work'](budget['cars']),
                events=changes, samples=summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rig',type=Path)
    p.add_argument('film',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    args = p.parse_args()
    movie = json.loads(args.film.read_bytes())
    print(json.dumps(dict(c004Film=traces(movie), notes=[
        'C004 visible near-side tips are manual picks. Their difference includes perspective, shape, glare and occlusion. No metric film heights.',
        'Near-side physical corner projections are proxies. C010 is overhead and cannot establish initial heights.',
        'A then B, coordinates X lateral, Y up, Z track. Hub axis and hood centre chord include local deformation, not chassis pitch.',
        'Common edge samples left, middle and right at equal X. Check Z too. These material points can separate from live faces.',
        'Events are hd3l ordinary vs continuous signals including self in continuous. Vertical changes list hd7l, hd3l, hd6l. No pair IDs.',
        'Signed contact work is for both vehicles through the full survey.'],
        runs=[audit(args.rig, f, movie) for f in args.folders]),indent=2,allow_nan=False))
