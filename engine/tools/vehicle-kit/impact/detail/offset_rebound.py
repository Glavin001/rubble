"""Which members unload as the two 7371 cars move apart?

python3 -I offset_rebound.py RIG SHORT OUTPUT.json

Read only a matched kit_midsize offset movie with the 2 kHz loads survey.
Estimate each beam's PRE-material elastic energy from the recorded geometry
and the plain/support rest evolution (explicit_beams_jbeams.slang). Take
broken pairs from the recording. The survey starts at −30 ms, not spawn,
and lacks individual rest lengths, so reject a bad aggregate reconstruction.
A fall in stored energy includes material loss and work on other members.
It is not a measurement of energy converted to rebound velocity.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).parent
LOADS = runpy.run_path(str(HERE / 'offset_loads.py'))
# A short list for comparison. The fit and the work accounting use every sample.
TIMES = (0, 42, 64, 94, 115, 145, 170, 250, 300)
# Separately report the frame, its load path to the cabin and the front wheel.
WATCH = 'bpbeam_f0l bpbeam_f3l b20l b22l b50l hub_fl_ai lsubframe4 b53l b48l'.split()


def partition(part, settings, mid):
    """Body bands are beam-midpoint bins in metres from the front axle, not FE ownership."""
    if part == 'body':
        if mid[2] > .22:
            return 'body.nose'
        if mid[2] < -.65:
            return 'body.aft'
        return 'body.lower' if mid[1] < .65 else 'body.upper'
    if part in ('bumper_beam_F', 'lump_subframe'):
        if settings['beamType'] == '|SUPPORT':
            return part + '.stops'
        return part + ('.joints' if settings['breakGroup'] else '.internal')
    return part


def evolution(length, rate, rest, tc, tt, spring, damp, support, live, cap):
    """Current elastic terms and next rest/yields. Released edges never re-enter."""
    extension = np.where(live & (~support | (length < rest)), length - rest, 0.)
    stored = .5 * spring * extension**2
    force = -spring * extension - damp * rate
    compress = (force > tc) & (extension < -tc / spring)
    stretch = (force < -tt) & (extension > tt / spring)
    # MIN_REST is a lower bound on shortening, never a command to lengthen.
    new = np.where(compress, np.minimum(rest, np.maximum(length + tc / spring, .1)),
                   np.where(stretch, length - tt / spring, rest))
    return (stored, new, np.minimum(tc * np.maximum(rest / new, 1.), np.maximum(cap, tc)),
            np.minimum(tt * np.maximum(new / rest, 1.), np.maximum(cap, tt)))


def reconstruct(samples, points, velocity, rest_nodes, beams):
    x, y = np.array([(a, b) for a, b, *_ in beams]).T
    spec = [s for _, _, _, s in beams]
    if any(s['beamType'] not in ('|NORMAL', '|SUPPORT')
           or ('deformLimitExpansion' in s and not s.get('rubbleBreakAtExpansion'))
           or set(s).intersection(('deformLimit', 'dampCutoffHz', 'beamPrecompressionTime',
                                   'beamDampRebound', 'rubbleCrush')) for s in spec):
        raise ValueError('Unsupported beam rule for elastic reconstruction')
    count = len(rest_nodes)
    keys = np.minimum(x, y) * count + np.maximum(x, y)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate node pairs cannot be identified by broken endpoints')
    support = np.array([s['beamType'] == '|SUPPORT' for s in spec])
    spring = np.array([s['beamSpring'] for s in spec])
    damp = np.array([s['beamDamp'] for s in spec])
    cap = np.array([s.get('deformLimitStress', np.inf) for s in spec])
    tc = tt = np.array([np.inf if s['beamDeform'] == 'FLT_MAX' else s['beamDeform'] for s in spec])
    if np.min(spring) <= 0 or np.min(tc) < 0:
        raise ValueError('Expected positive spring and nonnegative yield')
    rest = np.linalg.norm(rest_nodes[x] - rest_nodes[y], axis=1)
    rest *= np.array([s.get('beamPrecompression', 1.) for s in spec])
    energy = []
    for c, p, v in zip(samples, points, velocity, strict=True):
        broken = np.array(c['budget']['broken'], dtype=int).reshape(-1, 2)
        dead = broken.min(1) * count + broken.max(1)
        live = ~np.isin(keys, dead)
        delta = p[x] - p[y]
        length = np.linalg.norm(delta, axis=1)
        rate = np.sum(delta * (v[x] - v[y]), axis=1) / np.maximum(length, 1e-12)
        stored, rest, tc, tt = evolution(
            length, rate, rest, tc, tt, spring, damp, support, live, cap)
        energy.append(stored)
    values = np.array(energy)
    actual = np.array([c['budget']['elasticJ'] for c in samples])
    error = np.abs(values.sum(1) - actual)
    # We report changes of hundreds of joules. Require total agreement within
    # ten joules at every 0.5 ms step, including during the crash. This check
    # cannot rule out cancelling errors between individual spring estimates.
    if not np.all(np.isfinite(error)) or error.max() > 10:
        raise ValueError(f'Elastic reconstruction differs from GPU ledger by {error.max():.2f} J')
    return values, error


def describe(samples, points, velocity, rest, beams, ids, clock):
    energy, error = reconstruct(samples, points, velocity, rest, beams)
    select = np.isin(clock, TIMES)
    if not np.array_equal(clock[select], TIMES):
        raise ValueError('Missing comparison frames')
    start = np.flatnonzero(clock == 94)[0]
    labels = np.array([label for _, _, label, _ in beams])
    groups = {name: energy[select][:, labels == name].sum(1).round(1).tolist()
              for name in sorted(set(labels))}
    drops = energy[start] - energy[-1]
    top = [dict(pair=[ids[beams[i][0]], ids[beams[i][1]]], group=labels[i],
                dropJ=round(float(drops[i]), 1)) for i in np.argsort(-drops)[:12] if drops[i] > 0]
    cabin = [ids.index(n + side) for n in ('bs10', 'b63', 'bs19', 'bs20') for side in 'lr']
    anchors = [ids.index(n) for n in WATCH]
    _, inv, _ = LOADS['cabin_fit'](rest, points, cabin)
    yaw = np.unwrap(np.arctan2(inv[:, 0, 2], inv[:, 2, 2]))
    travel = LOADS['setback'](rest, points, cabin, anchors)
    sensitivity = np.array([LOADS['setback'](rest, points[select], cabin[:i]+cabin[i+1:], anchors)
                            for i in range(len(cabin))])
    return dict(maxLedgerErrorJ=round(float(error.max()), 3),
                elasticJ=[round(c['budget']['elasticJ'], 1)
                          for c, keep in zip(samples, select) if keep],
                estimatedElasticJ=groups, largestDrops94To300=top,
                yawChangeDeg=np.degrees(yaw[select] - yaw[clock == 0][0]).round(2).tolist(),
                setbackMm=dict(zip(WATCH, travel[select].T.round(1).tolist())),
                maxAnchorOmissionMm=round(float(abs(sensitivity-travel[select]).max()), 1))


def audit(rig, folder):
    raw = (folder / 'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    files = json.loads((rig / 'files.json').read_bytes())
    digest = runpy.run_path(str(HERE / 'prepare.py'))['rig_digest'](rig, files)
    with gzip.open(folder / 'film/loads.json.gz') as f:
        rec = json.load(f)
    if (digest != rec['rigDigest'] or digest != trace['rigDigest']
            or hashlib.sha256(raw).hexdigest() != rec['nodesHash']
            or parse_qs(trace['query']).get('pairTest') != ['offset']
            or rec['query'] != trace['query'] + '&record=1&clean=1&survey=1'):
        raise ValueError('Unmatched rig or survey')
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig / path).read_bytes()).items()}
    parts = {n.removeprefix('kit_midsize_'): doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]}
    nodes = [r for part in parts.values() for r in part['nodes'][1:]]
    ids = [r[0] for r in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate names')
    rest = np.array([[x, z, -y] for _, x, y, z, *_ in nodes], dtype=float)
    if abs(rest[ids.index('hub_fl_ai'), 2]) > .001:
        raise ValueError('Expected front axle at the origin')
    beams = []
    for part, data in parts.items():
        for a, b, spec in data['beams'][1:]:
            i, j = ids.index(a), ids.index(b)
            label = partition(part, spec, .5 * (rest[i] + rest[j]))
            beams.append((i, j, label, spec))
    clock = np.array([row['step'] - rec['zero'] for row in rec['frames']]) / 2
    rows = [row['cars'] for row in rec['frames']]
    if not np.array_equal(clock, np.arange(-30., 300.5, .5)) or any(len(r) != 2 for r in rows):
        raise ValueError('Incomplete 2 kHz survey')
    shape = len(rows), 2, len(ids), 3
    xyz = np.array([[c['after'] for c in row] for row in rows]).reshape(shape)
    velocity = np.array([[c['budget']['velocity'] for c in row] for row in rows]).reshape(shape)
    ordinary, impulses = LOADS['pair_work'](rows, velocity)
    work = np.array([[c['workJ'] for c in row] for row in rows])
    impulse = np.array([[c['impulseNs'] for c in row] for row in rows])
    first = np.flatnonzero(clock == 94)[0] + 1
    window = slice(first, None)
    report = dict(nodesHash=rec['nodesHash'], rigDigest=digest, clockMs=TIMES,
                  note='Elastic energy before material update. Drops include material loss. '
                       'Body midpoint bins relative to front axle, aft below -0.65 m, '
                       'nose above +0.22 m, middle split at 0.65 m height. '
                       'Positive setback is aft in cabin coordinates.',
                  pair94To300=dict(continuousWorkJ=round(float(work[window].sum()), 1),
                                   ordinaryWorkJ=round(float(ordinary[window].sum()), 1),
                                   worldZImpulseNs=(impulses + impulse)[window, :, 2].sum(0).round(1).tolist()),
                  cars={})
    for j, role in enumerate(('striker', 'target')):
        report['cars'][role] = describe([r[j] for r in rows], xyz[:, j], velocity[:, j],
                                        rest, beams, ids, clock)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rig', 'folder', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.rig, args.folder)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
    print(result['pair94To300'])
    for role, car in result['cars'].items():
        print(role, 'max ledger error J', car['maxLedgerErrorJ'], 'mm', car['setbackMm']['bpbeam_f0l'])
