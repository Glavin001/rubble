"""Screen a 7371 CPU experiment against the three hand-traced views. Requires NumPy and Pillow.

    out/cine/venv/bin/python -I tools/vehicle-kit/impact/detail/offset_pose_hood.py \
        out/rail/compact/wing3 out/ccfix/release/offset-study out/upper/pose-{base,joint}.json

No draw or GPU pass. The screen compares projections, not a physical crash-depth measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).parent
tracks = runpy.run_path(str(HERE/'offset_tracks.py'))
project = runpy.run_path(str(HERE/'offset_geometry.py'))['project']
review = runpy.run_path(str(HERE/'offset_pose_review.py'))
ROLES = ('striker', 'target')


def model(rig):
    files = json.loads((rig/'files.json').read_bytes())
    digest = runpy.run_path(str(HERE/'prepare.py'))['rig_digest'](rig, files)
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig/path).read_bytes()).items()}
    parts = [doc[key] for _, key, *_ in doc['kit_midsize']['slots'][1:]]
    nodes = [n for part in parts for n in part['nodes'][1:]]
    ids = [n[0] for n in nodes]
    hood = doc['kit_midsize_hood']
    own = [n[0] for n in hood['nodes'][1:]]
    if len(set(ids)) != len(ids) or own[0] != 'hd0l':
        raise ValueError('Ambiguous hood or cowl order')
    sheet = runpy.run_path(str(HERE/'offset_tears.py'))['sheet']
    _, faces, _, links = sheet(hood)
    # For this generator, slot beams precede auxiliary solver records. Refuse
    # duplicate endpoints. Verify the whole internal block against BOTH cars'
    # first-contact signed rest lengths before using any break signs.
    rest = {n[0]: np.array(n[1:4]) for n in nodes}
    index = {}
    for k, (a, b, _) in enumerate(row for p in parts for row in p['beams'][1:]):
        if a in own and b in own:
            edge = tuple(sorted((a, b)))
            if edge in index:
                raise ValueError('Duplicate hood beam')
            index[edge] = k
    if index.keys() != links.keys():
        raise ValueError('Unexpected hood connectivity')
    lengths = {i: np.linalg.norm(rest[a]-rest[b]) for (a,b), i in index.items()}
    tris = []
    for face in faces:
        edges = [tuple(sorted((a,b))) for a,b in zip(face, face[1:]+face[:1])]
        tris.append(([own.index(n) for n in face], [index[e] for e in edges if e in index]))
    return dict(digest=digest, count=len(ids), hood=[ids.index(n) for n in own], lengths=lengths,
                nose=own.index('hd1c'), cowl=own.index('hd2c'), tris=tris,
                lateral=np.array([rest[n][0] for n in own]))


def live(model, car, start):
    rest = np.asarray(car['beams'], dtype=float)
    xyz = np.asarray(car['after'], dtype=float)
    if (xyz.shape != (model['count']*3,) or not np.isfinite(xyz).all() or
            rest.ndim != 1 or len(rest) <= max(model['lengths']) or not np.isfinite(rest).all()):
        raise ValueError('Invalid CPU pose')
    if start and any(abs(rest[i]-length) > .001 for i,length in model['lengths'].items()):
        raise ValueError('Unexpected hood solver order or pre-crush')
    faces = [face for face, edges in model['tris'] if all(rest[i] >= 0 for i in edges)]
    return xyz.reshape(-1,3)[model['hood']], faces


def width(points, faces, y):
    cuts = [tracks['span'](points[f].tolist(), y) for f in faces]
    xs = [x for cut in cuts if cut for x in cut]
    if xs and 0 <= y <= 1 and 0 <= min(xs) < max(xs) <= 1:
        return max(xs)-min(xs)
    return None


def measures(uv, faces, model, refs, car):
    used = sorted({k for face in faces for k in face})
    side = uv['004'][used]
    top = uv['009']
    close = uv['010'][model['nose']]
    film = {k: np.array(v['pts']) if v else None for k,v in refs.items()}

    def profile(p):
        if p is None or not len(p) or np.any((p<0) | (p>1)):
            return None, None
        return np.ptp(p[:,0]) if len(p)>1 else None, -min(p[:,1])*768

    # Compare the recorded visible crest and a potentially occluded *physical* crest.
    sw, high = profile(side)
    # C004 looks from +X. Striker left and target right start camera-facing.
    # Retain that material half, including centreline, as yaw changes.
    near_side = uv['004'][[k for k in used if model['lateral'][k]*(1-2*car) >= 0]]
    half, _ = profile(near_side)
    rw, peak = profile(film['004'])
    # Match the player's struck-side row, substituting hd2c for the cowl tape.
    y = (top[0,1]+top[model['cowl'],1])/2
    section = width(top, faces, y)
    real = film['009']
    ref = width(real, [list(range(len(real)))], (real[6,1]+real[8,1])/2) if real is not None else None
    # C010 only traces a partial seam. Track its initial end, never close the polygon.
    near = film['010']
    tip = close[0]*960 if model['nose'] in used and np.all((close>=0)&(close<=1)) else None
    return dict(sideSpanPct=(rw, sw), sideNearSpanPct=(rw, half), sideCrestRisePx=(peak, high), topSpanPct=(ref, section),
                closeLipTravelPx=(near[0,0]*960 if near is not None else None, tip))


def compare(rows):
    channels = dict(sideSpanPct='004', sideNearSpanPct='004', sideCrestRisePx='004', topSpanPct='009', closeLipTravelPx='010')
    summary = {}
    for name, cam in channels.items():
        start = rows[0][name]
        pct = name.endswith('Pct')
        if any(v is None or (pct and v<=0) for v in start):
            raise ValueError('Missing first-contact '+name)
        keys = []
        half = {}
        for row in rows:
            values = [float(100*x/base if pct else x-base) if x is not None else None
                      for x, base in zip(row[name], start, strict=True)]
            film, cpu = [round(x, 1) if x is not None else None for x in values]
            gap = round(cpu-film,1) if None not in (film,cpu) else None
            row[name] = dict(film=film, cpu=cpu, delta=gap)
            if row['ms'] and gap is not None and row['film'][cam]=='key':
                keys.append(row)
                if pct:
                    for k, v in zip(['film', 'cpu'], values, strict=True):
                        if v<=50:
                            half.setdefault(k, row['ms'])
        # Never pool cameras, mix units, or treat interpolation as a hand pick.
        worst = max(keys,key=lambda r: abs(r[name]['delta']), default=None)
        summary[name] = dict(keys=[r['ms'] for r in keys],
            meanAbsoluteGap=round(sum(abs(r[name]['delta']) for r in keys)/len(keys),1) if keys else None,
            worstMs=worst['ms'] if worst else None, worstDelta=worst[name]['delta'] if worst else None)
        if pct:
            for source in ['film','cpu']:
                summary[name][source+'HalfByMs'] = half.get(source)
    return summary


def screen(data, model, film, car):
    traces = json.loads((HERE/f'7371-{ROLES[car]}.json').read_bytes())
    if any(film['movies'][cam][k]!=traces[cam][k] for cam in tracks['CAMS'] for k in ['zero','source']):
        raise ValueError('Wrong film or camera clock')
    rows = []
    for frame in data['frames']:
        ms = frame['ms']
        xyz, faces = live(model, frame['cars'][car], ms==0)
        refs = {cam: tracks['reference'](traces[cam], ms) for cam in tracks['CAMS']}
        uv = {}
        for cam in refs:
            size = traces[cam]['size']
            uv[cam] = np.array([project(film['cameras'][cam], size, x)/size for x in xyz])
        labels = {cam: 'missing' if not r else 'key' if r['key'] else 'interpolated' for cam,r in refs.items()}
        rows.append(dict(ms=ms, film=labels, liveFaces=len(faces), **measures(uv, faces, model, refs, car)))
    return dict(summary=compare(rows), rows=rows)


def audit(rig, study, poses):
    m = model(rig)
    film = json.loads((study/'fast/film.json').read_bytes())
    runs = []
    for path in poses:
        raw = path.read_bytes()
        data = json.loads(raw)
        frames = data['frames']
        flags = parse_qs(data['query'], keep_blank_values=True)
        launch = dict(pairTest='offset', car='kit_midsize', cars='2', startKmh='115', continuous='1', surface='1')
        if (data['rigDigest'] != m['digest'] or any(flags.get(k)!=[v] for k,v in launch.items())
                or (runs and data['query']!=runs[0]['query'])
                or any(type(data[k]) is not bool for k in ('groundGuard','rimGuard'))
                or [f['ms'] for f in frames] != review['TIMES'] or any(len(f['cars'])!=2 for f in frames)):
            raise ValueError('Mismatched rig, launch or pose times')
        runs.append(dict(pose=path.name, source=hashlib.sha256(raw).hexdigest(), query=data['query'],
                         groundGuard=data['groundGuard'], rimGuard=data['rimGuard'],
                         cars={r:screen(data,m,film,i) for i,r in enumerate(ROLES)}))
    return dict(rigDigest=m['digest'], test='NHTSA 7371 · 112.7 km/h film vs 115 km/h launch',
        notes=['CPU time starts at first opposed impulse. Camera times use burned-in zero. Viewpoints and cars differ.',
               'Surviving hood faces inferred from signed solver rest lengths and generated edge links. No skin or occlusion.',
               'C004 spans are remaining horizontal extents relative to zero. Crest rise is upward on a 1152×768 image, including body pitch.',
               'NearSpan keeps only the initially camera-facing half plus centre. Yaw, face loss and hidden parts can change either span without physical shortening.',
               'C009 uses the struck-side horizontal section. Edge-to-edge width includes holes and uses physical cowl hd2c instead of tape.',
               'C010 compares rightward travel of the first traced seam point and hd1c in the 960 px centre crop. Includes whole-car motion.',
               'Delta is CPU minus film in percentage points or pixels. Only paired post-impact hand keys count. HalfByMs is the first such sample at or below 50%, not exact timing.'],
        runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('study', type=Path)
    parser.add_argument('poses', nargs='+', type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), allow_nan=False, indent=2))
