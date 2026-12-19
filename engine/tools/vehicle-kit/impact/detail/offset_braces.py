"""Project the physical front cover of each car onto its own Chrome frames.

From engine/ with two offsetTrial exports and their recordings:
    python3 -I tools/vehicle-kit/impact/detail/offset_braces.py OLD_RIG OLD_RUN NEW_RIG NEW_RUN OUT

A brace joining disconnected surface patches can still transmit load. Count
only virtual ties with both anchors on surviving faces. Real strips, including
those along a torn perimeter, have their own strain limit. Never count them
as virtual braces. A count is a connectivity test, not a force measurement.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
peel = runpy.run_path(str(HERE/'offset_peel.py'))


def components(faces):
    pieces = []
    for face in faces:
        piece = set(face)
        for other in pieces.copy():
            if piece & other:
                pieces.remove(other)
                piece.update(other)
        pieces.append(piece)
    return sorted(pieces, key=lambda p: (-len(p), min(p)))


def partition(faces, anchors, braces, dead):
    live = [f for f in faces if not any(frozenset((a,b)) in dead for a,b in zip(f,f[1:]+f[:1]))]
    groups = components(live)
    owner = {n:i for i,group in enumerate(groups) for n in group}
    crossing = []
    for a,b in braces:
        x,y = owner.get(anchors[a]),owner.get(anchors[b])
        if x is not None and y is not None and x != y and frozenset((a,b)) not in dead:
            crossing.append([a,b])
    return [dict(group=owner[f[0]], face=f) for f in live], crossing


def timeline(car, faces, anchors, braces):
    # Topology changes only on breaks. Check every recorded step, including
    # transient bridges that vanish between two photographs.
    edges = {frozenset((a,b)) for f in faces for a,b in zip(f,f[1:]+f[:1])}
    edges.update(frozenset(pair) for pair in braces)
    events = {}
    for a,b,t in car['breaks']:
        if frozenset((a,b)) in edges:
            events.setdefault(t, set()).add(frozenset((a,b)))
    dead, result = set(), []
    for ms in sorted({0, *events}):
        dead.update(events.get(ms, ()))
        live, crossing = partition(faces, anchors, braces, dead)
        result.append(dict(ms=ms, live=live, crossing=crossing))
    return result


def at(events, ms):
    return next(row for row in reversed(events) if row['ms'] <= ms)


def verify_faces(trace, frames, names, skin, history, zero):
    # Match the actual 2 kHz state by position. One 60 Hz tick spans
    # 33 or 34 steps and the frame clock can fall between two steps.
    checks = 0
    for tick in trace['data']:
        near = tick['t']*2000
        if math.floor(near) < zero or math.floor(near) > max(frames):
            continue
        for k,car in enumerate(tick['cars']):
            xyz,_ = peel['LOADS']['snapshot'](car)
            steps = [step for step in range(round(near)-1, round(near)+2) if step in frames
                     and np.array_equal(xyz.ravel(), frames[step]['cars'][k]['after'])]
            if len(steps)!=1:
                raise ValueError('No unique matching survey step')
            cf = car['collisionFaces']
            actual = [sorted(names[i] for i in cf[j:j+3]) for j in range(0,len(cf),3)
                      if names[cf[j]] in skin]
            live = at(history[k], (steps[0]-zero)/2)['live']
            if sorted(actual) != sorted(sorted(f['face']) for f in live):
                raise ValueError(f'Cover faces disagree at step {steps[0]} on car {k}')
            checks += 1
    if not checks:
        raise ValueError('No live collision snapshots in interval')
    return checks


def inspect(rig, folder, dest, label):
    budget = peel['LOADS']['audit'](rig, folder, trial=True)
    film = json.loads((folder/'film/trial.json').read_bytes())
    if budget['kickStep'] != film['zero']:
        raise ValueError('Clock mismatch')
    doc = {k:v for f in json.loads((rig/'files.json').read_bytes()) if f.endswith('.jbeam')
           for k,v in json.loads((rig/f).read_bytes()).items()}
    names = [n[0] for _,part,*_ in doc['kit_midsize']['slots'][1:] for n in doc[part]['nodes'][1:]]
    cover = doc['kit_midsize_bumper_F']
    rest = {n:p[:3] for n,*p in cover['nodes'][1:]}
    faces = [f[:3] for f in cover['triangles'][1:]]
    skin = sorted(set().union(*faces),key=names.index)
    anchors = {n:min(skin,key=lambda a:math.dist(rest[n],rest[a])) for n in rest}
    braces = [(a,b) for a,b,s in cover['beams'][1:] if a in rest and b in rest
              and s.get('breakGroupType')==1 and s.get('rubbleBreakAtExpansion')]
    if not braces or len(components(faces)) != 1:
        raise ValueError('Need a connected, fracture-enabled cover with virtual braces')
    with gzip.open(folder/'film/loads.json.gz') as stream:
        frames = {f['step']:f for f in json.load(stream)['frames']}
    history = [timeline(car, faces, anchors, braces) for car in budget['cars']]
    checks = verify_faces(json.loads((folder/'offset.nodes.json').read_bytes()),
                          frames, names, set(skin), history, film['zero'])
    rows = []
    for shot in film['shots']:
        step, ms = shot['step'],shot['ms']
        if step != film['zero']+2*ms:
            raise ValueError('Stale trial key')
        row = dict(ms=ms, cars=[], images={})
        for view,digest in shot['views'].items():
            raw = (folder/f'film/{view}-{ms}.jpg').read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError('Mismatched image')
            filename = f'{label}-{view}-{ms}.jpg'
            (dest/filename).write_bytes(raw)
            row['images'][view] = filename
        for k,events in enumerate(history):
            xyz = np.array(frames[step]['cars'][k]['after']).reshape(len(names),3)
            points = {}
            for view,camera in film['cameras'].items():
                uv,_ = peel['project'](xyz,camera)
                points[view] = {n:uv[names.index(n)].round(2).tolist() for n in rest}
            row['cars'].append(dict(**at(events, ms), points=points))
        rows.append(row)
    return dict(rig=film['rigDigest'], launch=film['query'], cameras=film['cameras'], zero=film['zero'],
                nodesHash=film['nodesHash'], history=history, faceChecks=checks,
                work=peel['LOADS']['signed_work'](budget['cars']), rows=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('old','before','new','after','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--require-clear',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    runs = [inspect(args.old,args.before,args.out,'before'),inspect(args.new,args.after,args.out,'after')]
    if (any(runs[0][key]!=runs[1][key] for key in ('launch','cameras','zero'))
            or [r['ms'] for r in runs[0]['rows']] != [r['ms'] for r in runs[1]['rows']]):
        raise ValueError('Different launch, clocks or cameras')
    (args.out/'braces.json').write_text(json.dumps(runs, allow_nan=False))
    (args.out/'index.html').write_bytes((HERE/'offset_braces.html').read_bytes())
    for run in runs:
        counts = [[len(c['crossing']) for c in r['cars']] for r in run['rows']]
        print(run['rig'][:12], counts)
    if args.require_clear and any(row['crossing'] for car in runs[1]['history'] for row in car):
        raise SystemExit('Virtual tie across disconnected front cover patches')
