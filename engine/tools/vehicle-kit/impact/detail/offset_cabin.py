"""Test whether the lower cabin follows the roof in a 7371 offset survey.

    python3 -I offset_cabin.py RIG SHORT OUTPUT.json [--trial] [--compact]

Reuse offset_loads' verified pairing, node order and first opposing kick.
Compare travel at each observed lower station with travel predicted at the
same point by the fitted roof. These are world track displacements. Chords
to the front and rear roof give independent rotation-invariant distances.
Requires the generation audit (audit/model.json) for hard-point identities.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
LOADS = runpy.run_path(str(HERE / 'offset_loads.py'))
# The kit seeds one side and mirrors the other. Verify both, including the
# nearest owner and an independent position fingerprint in the axle frame.
MIDSIZE = {
    'hingeFoot': ('b48', 'declared_hinge_pillar_l_2_0', (.797, .365, -.603)),
    'sillForward': ('b66', 'declared_sill_l_1', (.814, .254, -1.123)),
    'sillInboard': ('b65', 'declared_sill_l_0', (.703, .215, -1.276)),
}
COMPACT = {
    'sillForward': ('b46', 'declared_sill_l_1', (.674, .325, -.774)),
    'sillInboard': ('b45', 'declared_sill_l_0', (.663, .319, -1.154)),
}


def gauges(body, hard_points, spec):
    if not hard_points:
        raise ValueError('No declared hard points')
    result = {}
    for key, (prefix, expected, rest) in spec.items():
        nodes, distances, positions = [], [], []
        for side, sign in [('l', 1.), ('r', -1.)]:
            name = prefix + side
            if name not in body:
                raise ValueError(f'Missing body node {name}')
            point = np.asarray(body[name]) * [sign, 1., 1.]
            if not np.all(np.isfinite(point)) or np.linalg.norm(point - rest) > .002:
                raise ValueError(f'Reassigned body node {name}')
            nearest = sorted((np.linalg.norm(point - h['pos_m']), h['name']) for h in hard_points)
            gap, owner = nearest[0]
            if (owner != expected or gap > .020 or not np.isfinite(gap)
                    or (len(nearest) > 1 and nearest[1][0] <= gap + 1.e-6)):
                raise ValueError(f'Check {name} against {expected}')
            nodes.append(name)
            positions.append((np.asarray(body[name]) * 1000).round(1).tolist())
            distances.append(round(float(gap * 1000), 1))
        result[key] = dict(nodes=nodes, mirroredSource=expected, gapMm=distances, restMm=positions)
    return result


def measure(rest, xyz, roof, pairs, zero):
    """Fit from rest independently on every sample, then zero both series at kick."""
    if (len(set(roof)) != len(roof) or len(roof) < 4 or len(roof) % 2
            or np.linalg.matrix_rank(rest[roof] - rest[roof].mean(0)) < 2):
        raise ValueError('Need distinct non-collinear paired roof anchors')
    if not np.isfinite(xyz).all() or not 0 <= zero < len(xyz):
        raise ValueError('Invalid poses or onset')
    # Roof anchors run in bilateral pairs from front to rear.
    front, rear = roof[:2], roof[-2:]
    if (any(rest[k, 2] >= rest[j, 2] for k in rear for j in roof[:-2])
            or any(rest[k, 2] <= rest[j, 2] for k in front for j in roof[2:])
            or any(rest[l, 0] <= rest[r, 0] for l, r in zip(roof[::2], roof[1::2]))):
        raise ValueError('Expected bilateral roof pairs ordered front to rear')

    def transform(anchors):
        centre, inv, base = LOADS['cabin_fit'](rest, xyz, anchors)
        return lambda indices: (rest[indices] - base) @ inv.transpose(0, 2, 1) + centre

    def travel(p):
        return (p[:, :, 2] - p[zero, :, 2]) * 1000

    def mm(v):
        return np.round(v, 2).tolist()

    def chord_change(a, b):
        length = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=2)
        return (length - length[zero]) * 1000

    fixed = transform(roof)
    jackknife = [transform([n for n in roof if n != omit]) for omit in roof]
    residual = fixed(roof) - xyz[:, roof]
    result = {}
    for name, pair in pairs.items():
        if len(set(pair)) != 2 or set(pair) & set(roof):
            raise ValueError('Need two independent lower stations')
        observed = travel(xyz[:, pair])
        predicted = travel(fixed(pair))
        diff = observed - predicted
        omit = np.max([np.abs(travel(fit(pair)) - predicted) for fit in jackknife], axis=(0, 2))
        fields = dict(travelMm=observed, rigidMm=predicted, residualMm=diff,
                      frontChordChangeMm=chord_change(front, pair), rearChordChangeMm=chord_change(rear, pair))
        result[name] = dict(left={k: mm(v[:, 0]) for k, v in fields.items()},
                            right={k: mm(v[:, 1]) for k, v in fields.items()},
                            mean={k: mm(v.mean(1)) for k, v in fields.items()},
                            maxOmitShiftMm=mm(omit))
    return dict(roofRmsMm=mm(np.sqrt(np.mean((residual**2).sum(2), axis=1)) * 1000), gauges=result)


def audit(rig, folder, *, trial=False, compact=False):
    budget = LOADS['audit'](rig, folder, trial, compact=compact)
    files = json.loads((rig / 'files.json').read_bytes())
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig / path).read_bytes()).items()}
    parts = {n: doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]}
    coords = {name: (x, z, -y) for part in parts.values() for name, x, y, z, *_ in part['nodes'][1:]}
    ids = list(coords)
    rest = np.array(list(coords.values()))
    body = {r[0]: coords[r[0]] for r in parts['kit_midsize_body']['nodes'][1:]}
    points = json.loads((rig / 'audit/model.json').read_bytes())['hard_points']
    landmarks = gauges(body, points, COMPACT if compact else MIDSIZE)
    pairs = {k: [ids.index(n) for n in row['nodes']] for k, row in landmarks.items()}
    roof = budget['indices']['cabin']
    with gzip.open(folder / 'film/loads.json.gz') as f:
        rec = json.load(f)
    if any(rec[k] != budget[k] for k in ('rigDigest', 'nodesHash', 'zero')):
        raise ValueError('Unmatched cabin survey')
    time = [(row['step'] - budget['kickStep']) / 2 for row in rec['frames']]
    if time != budget['cars'][0]['series']['sinceKickMs']:
        raise ValueError('Mismatched survey clock')
    cars = {}
    for j, key in enumerate('AB'):
        xyz = np.array([row['cars'][j]['after'] for row in rec['frames']]).reshape(len(time), len(ids), 3)
        series = budget['cars'][j]['series']
        result = measure(rest, xyz, roof, pairs, time.index(0))
        legacy = 'sillForward' if compact else 'hingeFoot'
        if not np.allclose(result['gauges'][legacy]['mean']['travelMm'],
                           np.array(series['sillM']) * 1000, atol=.011, rtol=0):
            raise ValueError('Lower gauge disagrees with historical sillM')
        cars[key] = result
    return dict(rigDigest=rec['rigDigest'], nodesHash=rec['nodesHash'], kickStep=budget['kickStep'],
                assembly='subcompact' if compact else 'midsize', sinceKickMs=time,
                roof=budget['groups']['cabin'], gauges=landmarks, cars=cars,
                signedPairWorkKj=LOADS['signed_work'](budget['cars']),
                scope='World +Z travel since first kick. Residual is measured minus roof-fit rigid travel '
                      'at the same point. Chords run to the first and last same-side roof anchors, '
                      'positive in extension. These distances are independent of the fit. '
                      'maxOmitShiftMm is the largest predicted travel shift on either side when omitting '
                      'one roof anchor. Neither fit locates deformation in the roof or floor by itself. '
                      'The lower stations are proxies. Exact NHTSA sill sensor locations are unknown.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'folder', 'output'):
        parser.add_argument(field, type=Path)
    for switch in ('compact', 'trial'):
        parser.add_argument('--' + switch, action='store_true')
    args = parser.parse_args()
    report = audit(args.rig, args.folder, trial=args.trial, compact=args.compact)
    args.output.write_text(json.dumps(report, allow_nan=False))
    print(args.output, report['signedPairWorkKj'])
