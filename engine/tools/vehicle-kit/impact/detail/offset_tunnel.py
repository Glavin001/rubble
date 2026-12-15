"""Compare recorded weldFront separation to the unrolled tunnel stamping.

    python3 -I offset_tunnel.py RIG RECORDING OUTPUT.json [--trial]

Requires an audited midsize export with both front weld gauges. This checks
the available path through one source sheet, not weld failure or material strain.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
FLOOR = runpy.run_path(str(HERE/'offset_floor.py'))
CUT = runpy.run_path(str(HERE.parents[1]/'floor_sections.py'))
SHEET = 'tunnel_c_s3'


def chain(segments):
    """Order one continuous open section from vehicle left (+X) to right."""
    if (segments.ndim != 3 or segments.shape[1:] != (2, 3) or not len(segments)
            or not np.isfinite(segments).all()):
        raise ValueError('Invalid tunnel section')
    adj = defaultdict(set)
    # Group common triangle edges at floor_sections.runs precision.
    for a, b in segments.round(7):
        a, b = tuple(a), tuple(b)
        if a == b or b in adj[a]:
            raise ValueError('Degenerate or duplicate cut segment')
        adj[a].add(b)
        adj[b].add(a)
    ends = sorted((k for k, v in adj.items() if len(v) == 1), reverse=True)
    if (len(ends) != 2 or not ends[0][0] > 0 > ends[1][0]
            or any(len(v) > 2 for v in adj.values())):
        raise ValueError('Expected one open tunnel chain crossing the centreline')
    path = [ends[0]]
    while path[-1] != ends[1]:
        nxt, = adj[path[-1]]
        adj[nxt].remove(path[-1])
        path.append(nxt)
    if len(path) != len(segments) + 1:
        raise ValueError('Disconnected cut in tunnel section')
    return np.asarray(path)


def section(part, triangles, rest):
    """Take a constant longitudinal cut through the two node stations in metres."""
    if (rest.shape != (2, 3) or not np.isfinite(rest).all() or rest[0, 0] <= 0
            or not np.array_equal(rest[1], rest[0]*[-1, 1, 1])):
        raise ValueError('Require mirrored left and right front weld stations')
    if (part['name'] != SHEET or part['kind'] != 'shell' or triangles.ndim != 3
            or triangles.shape[1:] != (3, 3) or not len(triangles) or not np.isfinite(triangles).all()):
        raise ValueError('Expected the generated tunnel shell')
    d = triangles[:, 1:] - triangles[:, :1]
    area = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1).sum()/2
    if (not area > 0 or not np.isclose(area, part['area_m2'], rtol=1e-4, atol=0)
            or not np.allclose(triangles.min((0, 1)), part['box_lo_m'], atol=1e-5, rtol=0)
            or not np.allclose(triangles.max((0, 1)), part['box_hi_m'], atol=1e-5, rtol=0)):
        raise ValueError('Tunnel sheet area or bounds differ from model')
    z = rest[0, 2]
    cut = CUT['section'](triangles[:, :, [2, 0, 1]], z)[:, :, [1, 2, 0]]
    path = chain(cut)
    # Keep original intersections for length. Endpoint rounding is <0.1 µm.
    length = np.linalg.norm(cut[:, 1] - cut[:, 0], axis=1).sum()
    offsets = np.linalg.norm(rest - path[[0, -1]], axis=1)
    reach = float(1000*(length + offsets.sum()))
    if reach + .001 < 1000*np.linalg.norm(rest[0] - rest[1]):
        raise ValueError('Section shorter than its chord')
    return dict(sheet=SHEET, stationMm=round(float(1000*z), 3),
                developedMm=round(float(1000*length), 4),
                endpointOffsetsMm=(1000*offsets).round(4).tolist(),
                chainMm=(1000*path).round(4).tolist(), reachMm=round(reach, 4))


def measure(points, times, limit, ms, check, *, series=False):
    """Roof-frame left-minus-right vectors. Only the norm enters the length check."""
    if (points.shape != (len(times), 2, 3) or not np.isfinite(points).all()
            or not np.isfinite(limit) or limit <= 0 or times != (np.arange(601)/2).tolist()
            or not ms or len(set(ms)) != len(ms) or not set(ms) <= set(times)):
        raise ValueError('Expected a finite 2 kHz survey from 0 through 300 ms')
    vector = (points[:, 0] - points[:, 1])*1000
    span = np.linalg.norm(vector, axis=1)
    if np.any(span <= 0) or vector[0, 0] <= 0:
        raise ValueError('Collapsed or reversed weld pair')
    samples = [times.index(t) for t in ms]
    peak = int(np.argmax(span))
    if (abs(span[0]-check['startMm']) > .006 or
            not np.allclose(span[samples]-span[0], check['changeMm'], atol=.006, rtol=0)
            or not np.allclose(vector[samples, 0]-vector[0, 0], check['lateralChangeMm'], atol=.006, rtol=0)):
        raise ValueError('Separation disagrees with verified floor survey')
    over = np.flatnonzero(span > limit)
    fields = dict(spanMm=span, lateralMm=vector[:, 0], verticalMm=vector[:, 1],
                  longitudinalMm=vector[:, 2], excessMm=span-limit)
    result = dict(samples={k: v[samples].round(3).tolist() for k, v in fields.items()},
                  peak=dict(ms=times[peak], **{k: round(float(v[peak]), 3) for k, v in fields.items()}),
                  firstAboveMs=times[int(over[0])] if len(over) else None, samplesAbove=len(over))
    if series:
        result['series'] = {k: v.round(3).tolist() for k, v in fields.items()}
    return result


def audit(rig, folder, trial=False, *, series=False):
    floor = FLOOR['audit'](rig, folder, trial)
    gauge = floor['gauges'].get('weldFront')
    if not gauge:
        raise ValueError('This rig has no front tunnel weld pair')
    model = (rig/'audit/model.json').read_bytes()
    if floor['modelHash'] != hashlib.sha256(model).hexdigest():
        raise ValueError('Source model changed after floor audit')
    part, = [p for p in json.loads(model)['parts'] if p['name'] == SHEET]
    path = rig/'kit_midsize/kit_midsize.glb'
    sheet = CUT['sheets'](path, {SHEET})[SHEET]
    geometry = section(part, sheet, np.array(gauge['restMm'])/1000)

    files = json.loads((rig/'files.json').read_bytes())
    doc = {k: v for p in files if p.endswith('.jbeam')
           for k, v in json.loads((rig/p).read_bytes()).items()}
    parts = [doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]]
    rows = [r for p in parts for r in p['nodes'][1:]]
    ids = [r[0] for r in rows]
    rest = np.array([(x, z, -y) for _, x, y, z, *_ in rows])
    pair = [ids.index(n) for n in gauge['nodes']]
    roof = [ids.index(n) for n in FLOOR['LOADS']['roof']['from_rows'](doc['kit_midsize_body']['nodes'][1:])]
    with gzip.open(folder/'film/loads.json.gz') as f:
        rec = json.load(f)
    if (any(rec[k] != floor[k] for k in ('rigDigest', 'nodesHash'))
            or not np.allclose(rest[pair]*1000, gauge['restMm'], rtol=0, atol=.001)):
        raise ValueError('Mismatched tunnel or floor recording')
    frames = [r for r in rec['frames'] if r['step'] >= floor['kickStep']]
    times = [(r['step']-floor['kickStep'])/2 for r in frames]
    cars = {}
    for j, role in enumerate('AB'):
        xyz = np.array([r['cars'][j]['after'] for r in frames]).reshape(len(times), len(ids), 3)
        points = FLOOR['LOADS']['register'](rest, xyz, roof, pair)
        check = floor['cars'][role]['widths']['weldFront']
        cars[role] = measure(points, times, geometry['reachMm'], floor['sinceKickMs'], check, series=series)
    keys = ('rigDigest', 'nodesHash', 'modelHash', 'kickStep', 'sinceKickMs',
            'approachKmh', 'coverOverlap', 'signedPairWorkKj')
    return dict(**{k: floor[k] for k in keys}, section=geometry, gauge=gauge, cars=cars,
                scope='Absolute left minus right in the roof frame (+left, +up, +forward). '
                      'Peak is maximum 3D separation at 2 kHz. Positive excess exceeds unfolding '
                      'of this unstretched sheet plus unchanged endpoint offset lengths. '
                      'Proxy nodes are not measured welds. Stretch, attachment motion and release '
                      'are not distinguished by this geometric comparison.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'folder', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--trial', action='store_true')
    args = parser.parse_args()
    report = audit(args.rig, args.folder, args.trial)
    args.output.write_text(json.dumps(report, allow_nan=False))
    print(args.output, report['section']['reachMm'], report['signedPairWorkKj'])
    for role, row in report['cars'].items():
        print(role, row['peak'])
