"""Separate camera sampling, endpoint motion and local hood bending on a compact trial.

Run offset_hood.py RIG TRIAL_DIRECTORY. Prints JSON for both cars, independent of paint.
The moving horizontal scan in the overhead film can change edges as the cars turn.
Follow its initial edge fractions separately, in image X and in cabin-relative +Z.
Screen interpolation is approximate under perspective. These are simulation diagnostics.
The real film does not identify corresponding material points.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent


def cuts(frame, car):
    """Use the player's scan line and retain the extreme intersected edges."""
    view = frame['views']['009']
    points = np.asarray(view['nodes'])
    row = (view['tape'][0][1] + points[0, 1])/2
    if not np.isfinite(points).all() or not np.isfinite(row):
        raise ValueError('Invalid overhead coordinates')
    edges = {tuple(sorted((i, j))) for a, b, c in frame['triangles']
             for i, j in [(a, b), (b, c), (c, a)]}
    hits = []
    for i, j in sorted(edges):
        (x, y), (u, v) = points[[i, j]]
        if min(y, v) <= row < max(y, v):
            t = (row - y)/(v - y)
            hits.append((x + t*(u - x), (i, j, t)))
    if len(hits) < 2:
        return None, edges
    ends = (min(hits)[1], max(hits)[1])
    return (ends if car == 1 else ends[::-1]), edges


def sample(points, ends):
    return np.asarray([points[i]*(1-t) + points[j]*t for i, j, t in ends])


def live(ends, edges):
    return all((i, j) in edges for i, j, _ in ends)


def image_trace(shots, car):
    """Project the initial edge pair until it loses a supporting triangle."""
    ends = None
    for shot in shots:
        frame = shot['tracks'][car]
        moving, edges = cuts(frame, car)
        if shot['ms'] == 0:
            ends = moving
        if ends is None or not live(ends, edges):
            ends = None
            yield None
            continue
        pts = sample(np.asarray(frame['views']['009']['nodes']), ends)
        dx = float(pts[0, 0]-pts[1, 0])
        if shot['ms'] == 0:
            if not abs(dx) > 1e-8:
                raise ValueError('Missing initial projected length')
            start = dx
        yield dict(line=pts.round(6).tolist(), pct=round(100*abs(dx/start),1))


def bend(points):
    """Rise normal to the chord measured along cabin Y, plus both limb lengths."""
    a, b, c = points
    axis = c-a
    if axis @ axis < 1e-12:
        raise ValueError('Collapsed hood chord')
    rise = b-a-axis*((b-a) @ axis)/(axis @ axis)
    return dict(riseMm=round(float(rise[1])*1000, 1),
                lengthsMm=np.round(1000*np.linalg.norm(np.diff(points, axis=0), axis=1), 1).tolist())


def survey(shots, car, names, xyz):
    fixed = None
    rows = []
    for shot, points in zip(shots, xyz, strict=True):
        frame = shot['tracks'][car]
        screen = np.asarray(frame['views']['009']['nodes'])
        if len(screen) != len(names):
            raise ValueError('Hood node count changed')
        moving, edges = cuts(frame, car)
        if not rows:
            if not moving or shot['ms'] != 0:
                raise ValueError('Missing initial scan')
            fixed = moving
            front, back = sample(points, fixed)
            width = abs(np.diff(sample(screen, fixed)[:, 0])[0])
            span = front[2]-back[2]
            if width <= 0 or span <= 0:
                raise ValueError('Invalid first span or vehicle order')
        def image_pct(ends):
            if not ends or not live(ends, edges):
                return None
            projected = sample(screen, ends)
            if np.any((projected < 0.) | (projected > 1.)):
                return None
            return round(float(100*abs(np.diff(projected[:, 0])[0])/width), 1)
        row = dict(ms=shot['ms'], scanPct=image_pct(moving), fixedImagePct=image_pct(fixed),
                   cuts=[[names[i], names[j], round(float(t), 4)] for i, j, t in moving or []],
                   fixedForeAftPct=None, frontSetbackMm=None, rearSetbackMm=None)
        if live(fixed, edges):
            a, b = sample(points, fixed)
            row.update(fixedForeAftPct=round(float((a[2]-b[2])/span)*100, 1),
                       frontSetbackMm=round(float(front[2]-a[2])*1000, 1),
                       rearSetbackMm=round(float(back[2]-b[2])*1000, 1))
        for key, labels in [('inner', ('hd7l', 'hd4l', 'hd5l')), ('outer', ('hd3l', 'hd6l', 'hd0l'))]:
            ids = [names.index(k) for k in labels]
            intact = all(tuple(sorted(pair)) in edges for pair in zip(ids, ids[1:]))
            row[key] = bend(points[ids]) if intact else None
        rows.append(row)
    return rows


def audit(rig, folder):
    loads = runpy.run_path(str(HERE/'offset_loads.py'))
    budget = loads['audit'](rig, folder, trial=True, compact=True)
    trial = json.loads((folder/'film/trial.json').read_bytes())
    if trial['zero'] != budget['kickStep'] or trial['clock'] != 'opposed-5Ns':
        raise ValueError('Unaligned hood trial')
    shots = trial['shots']
    if [s['ms'] for s in shots] != [0, 20, 42, 64, 94, 134, 145, 170, 250, 300]:
        raise ValueError('Unexpected trial checkpoints')
    files = json.loads((rig/'files.json').read_bytes())
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig/path).read_bytes()).items()}
    parts = [doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]]
    nodes = [n for part in parts for n in part['nodes'][1:]]
    rest = np.array([[x,z,-y] for _,x,y,z,*_ in nodes])
    ids = [n[0] for n in nodes]
    hood = doc['kit_midsize_hood']
    names = [n[0] for n in hood['nodes'][1:]]
    indices = [ids.index(n) for n in names]
    triangles = {tuple(sorted(names.index(n) for n in tr[:3])) for tr in hood['triangles'][1:]}
    if names[0] != 'hd0l':
        raise ValueError('Changed rear corner sample')
    with gzip.open(folder/'film/loads.json.gz') as f:
        poses = {frame['step']: frame['cars'] for frame in json.load(f)['frames']}
    for shot in shots:
        if shot['step'] != trial['zero'] + 2*shot['ms'] or len(shot['tracks']) != 2:
            raise ValueError('Missing or stale shot')
        for frame in shot['tracks']:
            faces = {tuple(sorted(t)) for t in frame['triangles']}
            if frame['step'] != shot['step'] or not faces <= triangles:
                raise ValueError('Changed hood topology or time')
    result = dict(nodesHash=budget['nodesHash'], rigDigest=budget['rigDigest'],
                  signedWorkKj=budget['signedWorkKj'])
    for i, role in enumerate(['striker','target']):
        poses_i = np.array([poses[s['step']][i]['after'] for s in shots]).reshape(len(shots),len(rest),3)
        registered = loads['register'](rest, poses_i, budget['indices']['cabin'], indices)
        result[role] = survey(shots, i, names, registered)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.rig, args.folder), allow_nan=False, indent=2))
