"""Trace the midsize floor in both cars from the original 7371 survey.

    python3 -I offset_floor.py RIG RECORDING OUTPUT.json [--trial]

Requires an audited export, offset.nodes.json and film/loads.json.gz.
All lengths are directly measured. No extra simulation or estimated forces.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

CABIN = runpy.run_path(str(Path(__file__).with_name('offset_cabin.py')))
LOADS = CABIN['LOADS']
MS = [0, 20, 42, 64, 94, 134, 300]
# Resolve by position and source hard point. The historical IDs are just
# landmarks for reading old exports, never indices into a new node list.
GAUGES = {
    **CABIN['MIDSIZE'],
    'bPillarFoot': ('b34', 'declared_b_pillar_l_3', (.7327, .2193, -1.5184)),
    'floorMemberRear': ('b38', 'declared_floor_cross_member_l_3_0', (.4751, .1682, -1.581)),
    'floorMemberMid': ('b39', 'declared_floor_cross_member_l_3_1', (.4081, .1834, -1.3634)),
    'floorMemberFront': ('b40', 'declared_floor_cross_member_l_3_2', (.4763, .1552, -1.2191)),
    'panRear': ('b41', 'declared_floor_pan_c_0', (.4065, .1814, -1.7536)),
    'panOuter': ('b42', 'declared_floor_pan_c_1', (.3757, .2053, -1.0093)),
    'panInner': ('b43', 'declared_floor_pan_c_2', (.0983, .3172, -.9111)),
    'torqueBox': ('b52', 'declared_rail_root_torque_box_l_1', (.4875, .1709, -.8272)),
}


# Snap locations on the validated floor weld export. The placement routine
# chooses the left member and mirrors its node, not the right-side welds.
WELDS = {
    'floor_cross_member_l': ('panRear', 'weldRear', (.1365, .2310, -1.5520)),
    'floor_cross_member_l_2': ('panInner', 'weldFront', (.1298, .2811, -1.0954)),
}


def floor_gauges(body, hard_points, members, node_use):
    """Change a measurement station only on explicit two-node replacement."""
    row, = [r for r in node_use if r['group'] == 'body']
    tags = dict(row['by'])
    if len(tags) != len(row['by']):
        raise ValueError('Duplicate body node-use tag')
    spec, sources = dict(GAUGES), list(hard_points)
    for member, (old, new, rest) in WELDS.items():
        tag = 'tunnel welds of ' + member
        if tag not in tags:
            continue
        if tags[tag] != 2 or 'hard point ' + spec[old][1] in tags:
            raise ValueError(f'Expected a mirrored replacement of {old} by {tag}')
        spec.pop(old)
        centre = np.asarray(members[member]['tunnelCentroid']['pointMm'])/1000
        sources.append(dict(name=tag, pos_m=centre))
        spec[new] = ('', tag, rest)
    return CABIN['gauges'](body, sources, spec)


def source_members(model, body):
    """Locate actual spot welds, independently of the beam discretization."""
    parts = {p['id']: p['name'] for p in model['parts']}
    if len(parts) != len(model['parts']) or len(set(parts.values())) != len(parts):
        raise ValueError('Ambiguous source part identity')
    def proximity(point):
        gap, nearest = min((np.linalg.norm(point - p), node) for node, p in body.items())
        return dict(pointMm=(point*1000).round(2).tolist(), nearest=nearest,
                    gapMm=round(float(gap*1000), 2))

    members = {}
    for side in 'lr':
        for suffix in ('', '_2'):
            name = 'floor_cross_member_' + side + suffix
            counts, tunnel = {}, set()
            for join in model['joins']:
                ends = [parts[join[key]] for key in ('a', 'b')]
                if name not in ends or join['kind'] != 'spotweld':
                    continue
                ends.remove(name)
                other, = ends
                points = np.asarray(join['points_m'])
                if (not len(points) or points.shape != (join['count'], 3)
                        or not np.isfinite(points).all()):
                    raise ValueError(f'Invalid weld coordinates on {name}')
                counts[other] = counts.get(other, 0) + len(points)
                if other.startswith('tunnel_'):
                    # A shared spot may appear on two overlapping stampings.
                    tunnel.update(map(tuple, points))
            if not tunnel or 'floor_pan_c' not in counts or not any(k.startswith('sill_') for k in counts):
                raise ValueError(f'Check pan, sill and tunnel welds on {name}')
            unique = np.array(sorted(tunnel))
            members[name] = dict(spotWelds=counts, tunnelWelds=[proximity(p) for p in unique],
                                 tunnelCentroid=proximity(unique.mean(0)))
    return members


def transverse(body, beams):
    """All body links within the two floor crossmember rows and adjoining pan."""
    region = {n for n, (_, y, z) in body.items() if .1 <= y <= .42 and -1.83 <= z <= -.68}
    result = {}
    for u, v, spec in beams:
        if not {u, v} <= region:
            continue
        delta = np.subtract(body[u], body[v])
        length = np.linalg.norm(delta)
        if not np.isfinite(length) or length <= 0:
            raise ValueError('Collapsed floor link')
        cosine = abs(delta[0])/length
        if cosine < .4:
            continue
        key = '-'.join(sorted([u, v]))
        if key in result or spec['beamType'] != '|NORMAL':
            raise ValueError(f'Unexpected or duplicate transverse beam {key}')
        result[key] = dict(nodes=sorted([u, v]), restMm=round(float(length*1000), 2),
                           transverseFraction=round(float(cosine), 4),
                           springNPerM=spec['beamSpring'], deformN=spec['beamDeform'])
    if not result:
        raise ValueError('No transverse floor links')
    return result


def measure(xyz, registered, ids, widths, beams, breaks, times):
    if (len(times) != len(xyz) or times[0] != 0 or np.any(np.diff(times) != .5)
            or not set(MS) <= set(times) or xyz.shape != (len(times), len(ids), 3)
            or registered.shape != xyz.shape or not np.isfinite(xyz).all()
            or not np.isfinite(registered).all() or len(set(ids)) != len(ids)):
        raise ValueError('Invalid floor geometry or missing 2 kHz samples')
    indices = {n: i for i, n in enumerate(ids)}
    samples = [times.index(t) for t in MS]
    broken = {tuple(sorted([a, b])): t for a, b, t in breaks}

    def history(row, link):
        u, v = row['nodes']
        a, b = indices[u], indices[v]
        distance = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1)*1000
        if distance[0] <= 0:
            raise ValueError('Collapsed floor station')
        delta = distance - distance[0]
        lost = broken.get(tuple(sorted([u, v]))) if link else None
        live = np.ones(len(times), dtype=bool) if lost is None else np.asarray(times) < lost
        if not live[0]:
            raise ValueError('Floor beam released before onset')
        peak = int(np.argmax(np.abs(delta[live])))
        item = dict(startMm=round(float(distance[0]), 2), peakMs=times[peak],
                    peakChangeMm=round(float(delta[peak]), 2),
                    changeMm=[round(float(delta[i]), 2) if live[i] else None for i in samples])
        if link:
            item.update(releaseMs=lost)
        else:
            x = registered[:, a, 0] - registered[:, b, 0]
            if x[0] <= 0:
                raise ValueError('Reversed width gauge')
            item.update(lateralChangeMm=((x[samples]-x[0])*1000).round(2).tolist())
        return item

    return dict(widths={k: history(row, False) for k, row in widths.items()},
                links={k: history(row, True) for k, row in beams.items()})


def audit(rig, folder, trial=False):
    budget = LOADS['audit'](rig, folder, trial)
    files = json.loads((rig/'files.json').read_bytes())
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig/path).read_bytes()).items()}
    parts = [doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]]
    coords = {n: (x, z, -y) for part in parts for n, x, y, z, *_ in part['nodes'][1:]}
    ids = list(coords)
    body_part = doc['kit_midsize_body']
    body = {r[0]: coords[r[0]] for r in body_part['nodes'][1:]}
    raw = (rig/'audit/model.json').read_bytes()
    model = json.loads(raw)
    members = source_members(model, body)
    report = json.loads((rig/'audit/reduce_report.json').read_bytes())
    widths = floor_gauges(body, model['hard_points'], members, report['node_use'])
    if widths['sillForward']['nodes'] != budget['groups']['sill']:
        raise ValueError('Different forward sill in survey')
    beams = transverse(body, body_part['beams'][1:])
    with gzip.open(folder/'film/loads.json.gz') as stream:
        rec = json.load(stream)
    if any(rec[k] != budget[k] for k in ('rigDigest', 'nodesHash', 'zero')):
        raise ValueError('Unmatched floor survey')
    time = [(row['step'] - budget['kickStep']) / 2 for row in rec['frames']]
    start = time.index(0)
    cars = {}
    for j, role in enumerate('AB'):
        car = budget['cars'][j]
        if time != car['series']['sinceKickMs']:
            raise ValueError('Different floor and contact clocks')
        rows = rec['frames'][start:]
        xyz = np.asarray([row['cars'][j]['after'] for row in rows]).reshape(len(rows), len(ids), 3)
        registered = LOADS['register'](np.array(list(coords.values())), xyz,
                                       budget['indices']['cabin'], list(range(len(ids))))
        cars[role] = measure(xyz, registered, ids, widths, beams, car['breaks'], time[start:])
    return dict(rigDigest=rec['rigDigest'], nodesHash=rec['nodesHash'], kickStep=budget['kickStep'],
                sinceKickMs=MS, modelHash=hashlib.sha256(raw).hexdigest(),
                approachKmh=budget['approachKmh'], coverOverlap=budget['coverOverlap'],
                signedPairWorkKj=LOADS['signed_work'](budget['cars']), cars=cars,
                sourceMembers=members, gauges=widths, beams=beams,
                scope='Positive change is 3D extension since first opposed kick. Lateral change is '
                      'signed width in the moving roof frame. Peaks use greatest absolute change at 2 kHz. '
                      'Links are body beams at y 0.10–0.42 m, z −1.83 to −0.68 m with >=40% transverse '
                      'direction. Exclude their motion from release onward. DeformN is the authored '
                      'threshold, never measured force. Weld distances locate nearby body nodes only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'folder', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--trial', action='store_true')
    args = parser.parse_args()
    result = audit(args.rig, args.folder, args.trial)
    args.output.write_text(json.dumps(result, allow_nan=False))
    print(args.output, result['signedPairWorkKj'])
