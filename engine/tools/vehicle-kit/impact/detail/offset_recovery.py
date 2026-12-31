"""Decompose bar-end motion in a paired midsize 7371 trial, relative to each roof.

    python3 -I offset_recovery.py RIG SHORT OUTPUT.json [--from-ms 64 --to-ms 300]

Both sides use one interval on the opposed impulse clock. Follow the same
strut tower, rail and steel end even if the deepest point changes. Geometry
alone cannot identify the force that turns the diagonal, whether the support
is loaded, or how much crush is permanent.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
TRIALS = runpy.run_path(str(HERE / 'offset_trials.py'))
CABIN = runpy.run_path(str(HERE / 'offset_cabin.py'))
LOADS = CABIN['LOADS']

# Pre-reduction hard points are mirrored in X for the right side.
BODY = {
    'tower': ('b19', 'declared_strut_tower_l_0', (.5293, .7934, .0440)),
    'rail': ('b20', 'declared_front_rail_l_1', (.4951, .3144, .4360)),
}
END = (.5226, .4727, .7599)


def paths(body, bar, hard_points):
    def coords(part):
        return {n: (x, z, -y) for n, x, y, z, *_ in part['nodes'][1:]}

    gauges = CABIN['gauges'](coords(body), hard_points, BODY)
    ends = LOADS['position_pair'](coords(bar), END, 'steel end')
    result = {}
    for i, side in enumerate(('left', 'right')):
        nodes = [gauges[k]['nodes'][i] for k in ('tower', 'rail')] + [ends[i]]
        for a, b, part, kind in zip(nodes, nodes[1:], [body, bar], ['|NORMAL', '|SUPPORT']):
            links = [s for u, v, s in part['beams'][1:] if {u, v} == {a, b}]
            if len(links) != 1 or links[0]['beamType'] != kind:
                raise ValueError(f'Expected one {kind} link between {a} and {b}')
        result[side] = nodes
    return result, gauges


def segment(v, start):
    """Exact symmetric split of change in projected length L cos(theta).

    Use endpoint averages, not a small-angle approximation or accumulated
    step deltas. In particular the change in length of a rotating member
    is not its change in forward projection.
    """
    length = np.linalg.norm(v, axis=1)
    if not np.isfinite(length).all() or np.any(length <= 1.e-6):
        raise ValueError('Cannot resolve a collapsed or non-finite segment')
    cos = v[:, 2] / length
    angle = np.degrees(np.arctan2(np.linalg.norm(v[:, :2], axis=1), v[:, 2]))
    stretch = (length - length[start]) * (cos + cos[start]) / 2
    turn = (cos - cos[start]) * (length + length[start]) / 2
    return dict(lengthMm=length, angleDeg=angle, stretchMm=stretch,
                turnMm=turn, returnMm=v[:, 2] - v[start, 2])


def measure(nodes, world, local, rest, start, end):
    """One side. Coordinates in m in the world and mm in the fitted car."""
    setback = rest[:, 2] - local[:, :, 2]
    tower, _, bar = (setback[start] - setback).T
    seg = [segment(local[:, j + 1] - local[:, j], start) for j in range(2)]
    pieces = dict(towerMm=tower, diagonalStretchMm=seg[0]['stretchMm'],
                  diagonalTurnMm=seg[0]['turnMm'], supportStretchMm=seg[1]['stretchMm'],
                  supportTurnMm=seg[1]['turnMm'])
    if not np.allclose(sum(pieces.values()), bar, rtol=0, atol=1.e-6):
        raise ValueError('Bar recovery does not close')
    summary = {k: round(float(x[end]), 2) for k, x in dict(**pieces, returnMm=bar).items()}
    return dict(nodes=nodes, restMm=rest.round(2).tolist(), worldM=world.round(6).tolist(),
                localMm=local.round(2).tolist(), setbackMm=setback.round(2).tolist(),
                segments=[{k: v.round(3).tolist() for k, v in s.items()} for s in seg],
                towerMm=tower.round(2).tolist(), returnMm=bar.round(2).tolist(), summary=summary)


def interval(time, start_ms, end_ms):
    if not (0 <= start_ms < end_ms and start_ms in time and end_ms in time):
        raise ValueError('Use two ordered post-impact times on the recorded 0.5 ms grid')
    return time.index(start_ms), time.index(end_ms)


def car_path(ids, rest, xyz, roof, path, breaks, start, end):
    local = LOADS['register'](rest, xyz, roof, list(range(len(ids)))) * 1000
    rms = np.sqrt(np.mean(((local[:, roof] - rest[roof] * 1000)**2).sum(2), axis=1))
    data = dict(roofRmsMm=rms.round(2).tolist())
    for side, nodes in path.items():
        idx = [ids.index(n) for n in nodes]
        if any({a, b} in ({nodes[0], nodes[1]}, {nodes[1], nodes[2]}) for a, b, _ in breaks):
            raise ValueError('Broken recovery path. Inspect the released piece separately')
        data[side] = measure(nodes, xyz[:, idx], local[:, idx], rest[idx]*1000, start, end)
    left, right = (ids.index(path[s][-1]) for s in ('left', 'right'))
    d = local[:, left] - local[:, right]
    if np.any(np.hypot(d[:, 0], d[:, 2]) <= 1.e-6):
        raise ValueError('Cannot measure yaw of a vertical or collapsed bar')
    data['barYawDeg'] = np.degrees(np.arctan2(-d[:, 2], d[:, 0])).round(3).tolist()
    return data


def audit(rig, folder, start_ms=64, end_ms=300):
    trial, _ = TRIALS['verify'](folder)
    budget = LOADS['audit'](rig, folder, trial=True)
    files = TRIALS['read'](rig / 'files.json')
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in TRIALS['read'](rig / path).items()}
    rows = [row for _, part, *_ in doc['kit_midsize']['slots'][1:] for row in doc[part]['nodes'][1:]]
    ids = [r[0] for r in rows]
    rest = np.array([(x, z, -y) for _, x, y, z, *_ in rows])
    prep = runpy.run_path(str(HERE / 'prepare.py'))
    for car in TRIALS['read'](folder / 'offset.nodes.json')['data'][0]['cars']:
        prep['skin']['check_rest'](rest, LOADS['snapshot'](car)[0])
    path, gauges = paths(doc['kit_midsize_body'], doc['kit_midsize_bumper_beam_F'],
                         TRIALS['read'](rig / 'audit/model.json')['hard_points'])
    roof = budget['indices']['cabin']
    with gzip.open(folder / 'film/loads.json.gz') as f:
        rec = json.load(f)
    if (any(rec[k] != trial[k] for k in ('rigDigest', 'nodesHash', 'zero', 'poses', 'query'))
            or budget['kickStep'] != rec['zero']):
        raise ValueError('Unmatched survey or impulse clock')
    time = [(row['step'] - rec['zero']) / 2 for row in rec['frames']]
    start, end = interval(time, start_ms, end_ms)
    cars = {}
    for j, key in enumerate('AB'):
        car = budget['cars'][j]
        if time != car['series']['sinceKickMs']:
            raise ValueError('Mismatched survey clock')
        xyz = np.array([row['cars'][j]['after'] for row in rec['frames']]).reshape(len(time), len(ids), 3)
        cars[key] = car_path(ids, rest, xyz, roof, path, car['breaks'], start, end)
    return dict(nodesHash=rec['nodesHash'], rigDigest=rec['rigDigest'], kickStep=rec['zero'],
                startMs=start_ms, endMs=end_ms, sinceKickMs=time, gauges=gauges, cars=cars,
                roof=budget['groups']['cabin'], approachKmh=budget['approachKmh'],
                coverOverlap=budget['coverOverlap'], signedPairWorkKj=LOADS['signed_work'](budget['cars']),
                scope='Each path follows the tower, lower rail and steel end. Local XYZ is left, up, '
                      'forward in the fitted roof frame. Setback is positive rearward from rest. '
                      'Return is positive forward from startMs. Angles are measured from forward in '
                      '3D. Bar yaw is positive with the left end farther aft. Stretch and turn split '
                      'the change in projected length. The second segment is a push-only support. '
                      'Its length need not imply force. The cars may still be moving at endMs. '
                      'Signed contact work covers the full survey.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'folder', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--from-ms', type=float, default=64.)
    parser.add_argument('--to-ms', type=float, default=300.)
    args = parser.parse_args()
    report = audit(args.rig, args.folder, args.from_ms, args.to_ms)
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':')))
    print(args.output, report['signedPairWorkKj'])
