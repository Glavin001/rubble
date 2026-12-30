"""How much of A's and B's live hood faces share a footprint, and which is above?

From engine/ with NumPy and Pillow, use CPU pose files and/or dense WebGPU run directories.
out/cine/venv/bin/python -I tools/vehicle-kit/impact/detail/offset_stack.py \
    out/rail/compact/wing3 out/ccfix/release/offset-study/fast/film.json \
    out/upper/pose-{base,joint}.json out/p0/compact{RoadHalf,Tape}115 \
    --attitude out/upper/attitude.json >out/upper/stack.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).parent
hood = runpy.run_path(str(HERE/'offset_pose_hood.py'))
attitude = runpy.run_path(str(HERE/'offset_attitude.py'))
loads = attitude['WORK']['loads']


def clip(poly, distance):
    """Half-plane distance >= 0. Interpolate every attached coordinate."""
    out = []
    for i, end in enumerate(poly):
        a, b = distance[i-1], distance[i]
        if (a < 0) != (b < 0):
            start = poly[i-1]
            out.append(start + (end-start)*(a/(a-b)))
        if b >= 0:
            out.append(end)
    return np.asarray(out)


def planes(points, faces):
    """Triangle boundaries in XZ with counterclockwise winding and affine Y."""
    for f in faces:
        xyz = points[f]
        poly = xyz[:,[0,2]]
        basis = np.column_stack((poly,np.ones(3)))
        det = np.linalg.det(basis)
        if abs(det) < 1e-8:  # mm², vertical faces have no projected area
            continue
        yield poly if det>0 else poly[::-1], np.linalg.solve(basis,xyz[:,1])


def patches(a, b):
    """Clip A to the three sides of B, then evaluate signed height B−A."""
    for pa, ha in a:
        for pb, hb in b:
            if np.any(pa.max(0)<=pb.min(0)) or np.any(pb.max(0)<=pa.min(0)):
                continue
            p = pa
            for i, end in enumerate(pb):
                start = pb[i-1]
                x,z = end-start
                p = clip(p, (p-start)@[-z,x])
                if len(p)<3:
                    break
            if len(p)>=3:
                yield np.column_stack((p, (p@(hb[:2]-ha[:2])) + (hb[2]-ha[2])))


def integrate(p):
    """Area and exact integral of the signed height of a convex patch."""
    if len(p)<3:
        return 0.,0.
    v = p[1:]-p[0]
    area = .5*(v[:-1,0]*v[1:,1]-v[:-1,1]*v[1:,0])
    return area.sum(), area@(p[0,2]+p[1:-1,2]+p[2:,2])/3


def stack(xyz, faces):
    """Local millimetres. A sign change inside ONE patch is the crossing screen."""
    surfaces = [list(planes(p,fs)) for p,fs in zip(xyz,faces,strict=True)]
    area = height = above = below = 0.
    crossing = 0
    overlaps = []
    for p in patches(*surfaces):
        size, integral = integrate(p)
        if size <= 1e-8:
            continue
        area += size
        height += integral
        diff = p[:,2]
        if diff.max()>0:
            above += integrate(clip(p,diff))[0]
        if diff.min()<0:
            below += integrate(clip(p,-diff))[0]
        crossing += int(diff.min() < -1e-6 and diff.max() > 1e-6)
        overlaps.append(p)
    if not overlaps:
        return dict(pairs=0, areaCm2=0, crossingPairs=0)
    all_points = np.vstack(overlaps)
    dy = all_points[:,2]
    return dict(pairs=len(overlaps), areaCm2=round(float(area/100),4),
                bAbovePct=round(float(100*above/area),2), aAbovePct=round(float(100*below/area),2),
                meanBminusAMm=round(float(height/area),3),
                rangeBminusAMm=np.round([dy.min(),dy.max()],3).tolist(),
                localXZmm=np.array([all_points[:,:2].min(0),all_points[:,:2].max(0)]).round(2).tolist(),
                depthMm=round(float(np.ptp(all_points[:,1])),2), crossingPairs=crossing)


def model(rig):
    m = hood['model'](rig)
    doc = {k:v for f in json.loads((rig/'files.json').read_bytes()) if f.endswith('.jbeam')
           for k,v in json.loads((rig/f).read_bytes()).items()}
    parts = {k.removeprefix('kit_midsize_'):doc[k] for _,k,*_ in doc['kit_midsize']['slots'][1:]}
    nodes = [n for part in parts.values() for n in part['nodes'][1:]]
    ids = [n[0] for n in nodes]
    groups = loads['compact_groups'](parts, [], None)
    hub = [[ids.index(f'hub_{end}{s}_a{j}') for s in 'lr' for j in 'io'] for end in 'fr']
    m.update(ids=ids, cabin=[ids.index(k) for k in groups['cabin']], hubs=hub,
             sites=[ids.index(s) for s in attitude['SITES']],
             rest=np.asarray([(x,z,-y) for _,x,y,z,*_ in nodes]),
             named=doc['kit_midsize_hood']['triangles'][1:])
    return m


def sample(points, faces, m, ms, camera):
    if points.shape!=(2,m['count'],3) or not np.isfinite(points).all():
        raise ValueError('Bad vehicle state')
    centre, rotation, base = loads['cabin_fit'](m['rest'],points,m['cabin'])
    hood_pts = points[:,m['hood']]
    h = points[:,m['sites']]
    front, rear = (points[:,idx].mean(1) for idx in m['hubs'])
    return dict(ms=ms, liveFaces=list(map(len,faces)),
                c004=attitude['projection'](camera,h),
                hoodAxisDeg=[attitude['pitch'](p[0]-p[5]) for p in h],
                hubAxisDeg=[attitude['pitch'](p) for p in front-rear],
                commonEdgeMm=attitude['common_edge'](*(h[:,1:3]*1000)),
                cabin=[stack(1000*((hood_pts-c)@r+base),faces) for c,r in zip(centre,rotation)])


def cpu(m, path, camera):
    raw = path.read_bytes()
    run = json.loads(raw)
    times = [r['ms'] for r in run['frames']]
    if (run['rigDigest']!=m['digest'] or times!=sorted(set(times)) or
            not {0,20,42}.issubset(times) or times[0]!=0):
        raise ValueError('Wrong rig or sparse CPU clock')
    rows = []
    for f in run['frames']:
        ms = f['ms']
        if not 12<=ms<=42 and ms!=0:
            continue
        faces = [hood['live'](m,car,ms==0)[1] for car in f['cars']]
        xyz = np.array([c['after'] for c in f['cars']]).reshape(2,m['count'],3)
        rows.append(sample(xyz,faces,m,ms,camera))
    return dict(backend='cpu', source=hashlib.sha256(raw).hexdigest(), query=run['query'],
                groundGuard=run['groundGuard'], rimGuard=run['rimGuard'], samples=rows)


def gpu(rig, m, folder, camera, report):
    tr,b,frames,_,ids,_ = attitude['WORK']['load'](rig,folder)
    if ids!=m['ids'] or b['indices']['cabin']!=m['cabin'] or b['kickStep']!=b['zero']:
        raise ValueError('Wrong recording or roof frame')
    trial = json.loads((folder/'film/trial.json').read_bytes())
    if (trial['cameras']['004']!=camera or trial['clock']!='opposed-5Ns' or
            any(trial[k]!=b[k] for k in ('rigDigest','nodesHash','zero'))):
        raise ValueError('Wrong contact clock, camera or recording')
    shots = {s['ms']:s for s in trial['shots']}
    ref = {}
    if report:
        matched, = [r for r in report['runs'] if r['folder']==folder.name and
                    r['nodesHash']==b['nodesHash'] and r['rig']==m['digest']]
        ref = {r['ms']:r for r in matched['samples'] if 12<=r['ms']<=42 or r['ms']==0}
    rows = []
    checked = []
    dead = [set(),set()]
    for frame in frames:
        ms = (frame['step']-b['zero'])/2
        if ms>42:
            break
        for car,broken in zip(frame['cars'],dead,strict=True):
            broken.update(frozenset((ids[a],ids[b])) for a,b in car['budget']['broken'])
        if ms<12 and ms!=0:
            continue
        faces = [[tri for (tri,_),names in zip(m['tris'],m['named'],strict=True)
                  if not any(e<=set(names) for e in broken)] for broken in dead]
        if ms in (0,20,42):
            shot = shots[ms]
            if shot['step']!=frame['step'] or [t['triangles'] for t in shot['tracks']]!=faces:
                raise ValueError(f'Live hood faces disagree with draw at {ms} ms')
        xyz = np.array([c['after'] for c in frame['cars']]).reshape(2,m['count'],3)
        row = sample(xyz,faces,m,ms,camera)
        if ms in ref:
            if any(row[k]!=ref[ms][k] for k in ('c004','commonEdgeMm','hoodAxisDeg','hubAxisDeg')):
                raise ValueError(f'Different attitude at {ms} ms')
            checked.append(ms)
        rows.append(row)
    if report and (not {0,20,42}.issubset(checked) or set(checked)!=set(ref)):
        raise ValueError('Missing attitude checks')
    return dict(backend='webgpu', source=b['nodesHash'], query=tr['query'], attitudeCheckedMs=checked,
                signedPairWorkKj=loads['signed_work'](b['cars']),samples=rows)


def audit(rig, film, inputs, attitude_path=None):
    movie = json.loads(film.read_bytes())
    camera = movie['cameras']['004']
    m = model(rig)
    report = json.loads(attitude_path.read_bytes()) if attitude_path else None
    runs = {}
    for path in inputs:
        r = gpu(rig,m,path,camera,report) if path.is_dir() else cpu(m,path,camera)
        flags = parse_qs(r['query'])
        if flags.get('pairTest')!=['offset'] or len(flags.get('startKmh',[]))!=1 or path.name in runs:
            raise ValueError('Need distinct named offset launches')
        for index in range(2):
            exposed = [s for s in r['samples'] if s['cabin'][index]['pairs']]
            r.setdefault('summary',[]).append(dict(
                firstSharedSampleMs=exposed[0]['ms'] if exposed else None,
                sharedSamples=len(exposed),
                bEntirelyAbove=sum(s['cabin'][index]['rangeBminusAMm'][0]>0 for s in exposed),
                crossingSamples=[s['ms'] for s in exposed if s['cabin'][index]['crossingPairs']]))
        runs[path.name] = r
    return dict(rig=m['digest'], c004Film=attitude['traces'](movie), runs=runs, notes=[
        'A striker then B target. Each cabin frame registers both hoods to one car using its eight roof stations. X left, Y up, Z forward.',
        'Positive B minus A means B above A at identical local XZ. Area and mean height count each overlapping live face pair, including repeated layers.',
        'Depth is the full Z extent of shared footprints, including any holes. It is not intrusion. Edge heights at equal world X alone do not prove overlap.',
        'Crossing pairs change height order inside one footprint. Static zero-thickness faces omit contact offsets, vertical faces, edge-only contact and hidden skin.',
        'CPU snapshots are sparse. No interpolation or onset inference. WebGPU rows use recorded half-millisecond states, which may differ from CPU trials.',
        'C004 film and physical corners have different visibility. Image order cannot establish true vertical order. Check launch queries before comparing runs.'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('rig',type=Path)
    ap.add_argument('film',type=Path)
    ap.add_argument('inputs',type=Path,nargs='+')
    ap.add_argument('--attitude',dest='attitude_path',type=Path)
    print(json.dumps(audit(**vars(ap.parse_args())),allow_nan=False,indent=2))
