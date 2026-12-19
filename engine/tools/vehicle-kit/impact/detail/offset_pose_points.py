"""Projected CPU landmarks for the flat road. These projections ignore occlusion."""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
rims = runpy.run_path(str(HERE/'offset_rims.py'))
project = runpy.run_path(str(HERE/'offset_geometry.py'))['project']


def bottom(axle, radius, width):
    """Lowest world point on the metal cylinder, allowing camber and tilt."""
    axis = axle[1] - axle[0]
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError('Collapsed axle')
    axis /= length
    down = np.array([0., -1., 0.])
    radial = down - axis * (down @ axis)
    # A vertical axle has a horizontal cap. Its centre attains the same low.
    norm = np.linalg.norm(radial)
    centre = axle.mean(axis=0) - .5 * width * np.sign(axis[1]) * axis
    return centre + radius * radial / norm if norm > 1e-12 else centre


def landmarks(path, run, node_count, cover, wheel):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != run['source']:
        raise ValueError('Wrong CPU source for draw manifest')
    data = json.loads(raw)
    if (any(data[k] != run[k] for k in ('rigDigest', 'query', 'groundGuard', 'rimGuard'))
            or [f['ms'] for f in data['frames']] != [f['ms'] for f in run['frames']]
            or any(len(f['cars']) != 2 for f in data['frames'])):
        raise ValueError('Wrong CPU launch, guard settings or time samples')
    points = np.array([[c['after'] for c in f['cars']] for f in data['frames']], dtype=float)
    if points.shape != (len(data['frames']), 2, 3*node_count) or not np.isfinite(points).all():
        raise ValueError('Wrong CPU node positions')
    points = points.reshape(-1, node_count, 3)
    name, pair, radius, width, _ = wheel
    marks = []
    for xyz in points:
        low = bottom(xyz[pair], radius, width)
        gap = rims['survey'](xyz[None], [0], [wheel])[name]['minimumMm']
        if abs(1000*low[1] - gap) > .005001:
            raise ValueError('Projected rim and measured clearance disagree')
        marks.append([xyz[cover], low])
    return np.array(marks).reshape(-1, 2, 2, 3)


def overlay(point, cam, camera):
    # Centre square of the full image in C010. Units are pixels in the
    # published CPU photo before the user zooms or pans.
    size = [1024 if cam == '010' else 1536, 1024]
    road = point * [1., 0., 1.]
    return dict(mm=float(point[1]*1000), uv=project(camera, size, point).tolist(),
                floor=project(camera, size, road).tolist())


def measurements(rig, paths, runs):
    files = json.loads((rig/'files.json').read_bytes())
    digest = runpy.run_path(str(HERE/'prepare.py'))['rig_digest'](rig, files)
    if any(run['rigDigest'] != digest for run in runs):
        raise ValueError('Wrong rig for CPU landmarks')
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig/path).read_bytes()).items()}
    ids = [n[0] for _, k, *_ in doc['kit_midsize']['slots'][1:] for n in doc[k]['nodes'][1:]]
    cover = ids.index('bpf3l')
    eligible, _, wheels = runpy.run_path(str(HERE/'offset_road.py'))['vehicle'](doc, ids)
    wheel, = (w for w in rims['rims'](doc, ids) if w[0] == 'FL')
    if not eligible[cover] or wheel[1] != wheels['FL']:
        raise ValueError('Missing front ground-contact landmarks')
    marks = [landmarks(path, run, len(ids), cover, wheel) for path, run in zip(paths, runs, strict=True)]
    # Camera, time, CPU run, car, then cover and front left rim.
    return {cam: [[[[overlay(point, cam, camera) for point in car] for car in pair]
                   for pair in sample] for sample in zip(*marks, strict=True)]
            for cam, camera in runs[0]['cameras'].items()}
