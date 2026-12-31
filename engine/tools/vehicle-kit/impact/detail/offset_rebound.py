"""Which members unload as the two 7371 cars move apart?

python3 -I offset_rebound.py RIG SHORT OUTPUT.json [--compact]

With --compact check a 2539 mm fitted kit, otherwise use the midsize landmarks.
Read only a matched kit_midsize offset movie with the 2 kHz loads survey.
Estimate each beam's PRE-material elastic energy from the recorded geometry
and the plain/support/tension-only rest evolution (explicit_beams_jbeams.slang). Take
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
# Bar end, tip, lower rail, main rail, torque box, A-pillar foot. Verify
# both sides since the reducer can reuse a node name at a different station.
MIDSIZE_PATH = {
    'bpbeam_f0': (.523, .473, .760), 'b50': (.532, .376, .644),
    'b20': (.495, .314, .436), 'b45': (.497, .467, .218),
    'b51': (.406, .357, -.265), 'b48': (.797, .365, -.603),
}


def partition(part, settings, mid, *, compact=False):
    """Body bands are beam-midpoint bins in metres from the front axle, not FE ownership."""
    if part == 'body':
        if mid[2] > .22:
            return 'body.nose'
        if mid[2] < -.65:
            return 'body.aft'
        return 'body.lower' if mid[1] < .65 else 'body.upper'
    if part in ('bumper_beam_F', 'lump_subframe') or (compact and part in ('engine', 'door_FL', 'lump_steering')):
        if settings['beamType'] == '|SUPPORT':
            return part + '.stops'
        return part + ('.joints' if settings['breakGroup'] else '.internal')
    return part


def evolution(length, rate, rest, tc, tt, spring, damp, support, live, cap, rope=None):
    """Current elastic terms and next rest/yields. Released edges never re-enter."""
    extension = np.where(live & (~support | (length < rest)), length - rest, 0.)
    # explicit_contact::elastic_terms and KIND_JROPE reference the current
    # plastic rest length. A loose rope cannot buckle or recover permanent set.
    if rope is not None:
        extension = np.where(rope & (length < rest), 0., extension)
    stored = .5 * spring * extension**2
    force = -spring * extension - damp * rate
    compress = (force > tc) & (extension < -tc / spring)
    stretch = (force < -tt) & (extension > tt / spring)
    # MIN_REST is a lower bound on shortening, never a command to lengthen.
    new = np.where(compress, np.minimum(rest, np.maximum(length + tc / spring, .1)),
                   np.where(stretch, length - tt / spring, rest))
    return (stored, new, np.minimum(tc * np.maximum(rest / new, 1.), np.maximum(cap, tc)),
            np.minimum(tt * np.maximum(new / rest, 1.), np.maximum(cap, tt)))


def validate_rope(s):
    """Match the generated JBeam subset in jbeam.rs and jbeam_rupture.rs."""
    allowed = {'beamType', 'beamSpring', 'beamDeform', 'beamDamp', 'beamStrength',
               'rubbleTensionOnly', 'beamPrecompression', 'precompressionRange',
               'deformLimitStress', 'deformLimitExpansion', 'rubbleBreakAtExpansion',
               'breakGroup', 'breakGroupType'}

    def finite(v):
        return type(v) in (float, int) and np.isfinite(v)

    # The general rope law retains 10% damping in compression. Generated
    # ties forbid it and cannot have a separate tensile yield or crush law.
    tear = 'deformLimitExpansion' in s
    limit = s.get('deformLimitExpansion', 1.)
    proof = s.get('beamDeform')
    if (s.keys() - allowed or s['beamType'] != '|NORMAL'
            or not finite(s.get('beamDamp')) or s['beamDamp'] != 0
            or not finite(s.get('beamSpring')) or s['beamSpring'] <= 0
            or (not (finite(proof) and proof > 0) and (tear or proof != 'FLT_MAX'))
            or s.get('rubbleBreakAtExpansion', False) is not tear
            or not finite(limit) or limit <= 0):
        raise ValueError('Unsupported tension-only beam rule')


def initial_lengths(chord, spec):
    """Generated JBeam rows only. Range in metres overrides scale per jbeam.rs."""
    flags = [s.get('rubbleTensionOnly', False) for s in spec]
    if any(type(f) is not bool for f in flags):
        raise ValueError('Expected boolean rubbleTensionOnly')
    scale = [s.get('beamPrecompression', 1.) for s in spec]
    if any(type(f) not in (float, int) or not np.isfinite(f) for f in scale):
        raise ValueError('Invalid beamPrecompression')
    rest = chord * np.array(scale)
    for i, s in enumerate(spec):
        if 'precompressionRange' in s:
            distance = s['precompressionRange']
            if type(distance) not in (float, int) or not np.isfinite(distance) or chord[i] <= 1e-6:
                raise ValueError('Invalid precompressionRange or chord')
            rest[i] = chord[i] + distance
        if flags[i]:
            validate_rope(s)
            if rest[i] < chord[i]:
                raise ValueError('Tension-only rest below chord')
    if not np.isfinite(rest).all() or np.any(chord <= 0) or np.any(rest < .01 * chord):
        raise ValueError('Invalid beam rest length')
    return rest, np.array(flags) if any(flags) else None


def reconstruct(samples, points, velocity, rest_nodes, beams, *, watch_rest=None):
    """Optionally retain post-update rest for selected beam indices, ending at break."""
    x, y = np.array([(a, b) for a, b, *_ in beams]).T
    spec = [s for _, _, _, s in beams]
    if any(s['beamType'] not in ('|NORMAL', '|SUPPORT')
           or ('deformLimitExpansion' in s and not s.get('rubbleBreakAtExpansion'))
           or set(s).intersection(('deformLimit', 'dampCutoffHz', 'beamPrecompressionTime',
                                   'beamDampRebound', 'rubbleCrush', 'rubbleCrushPlateau')) for s in spec):
        raise ValueError('Unsupported beam rule for elastic reconstruction')
    count = len(rest_nodes)
    keys = np.minimum(x, y) * count + np.maximum(x, y)
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate node pairs cannot be identified by broken endpoints')
    rest, rope = initial_lengths(np.linalg.norm(rest_nodes[x] - rest_nodes[y], axis=1), spec)
    support = np.array([s['beamType'] == '|SUPPORT' for s in spec])
    spring = np.array([s['beamSpring'] for s in spec])
    damp = np.array([s['beamDamp'] for s in spec])
    cap = np.array([s.get('deformLimitStress', np.inf) for s in spec])
    tc = np.array([np.inf if s['beamDeform'] == 'FLT_MAX' else s['beamDeform'] for s in spec])
    tt = tc.astype(float)
    # A separate tensile proof load on a two-way sheet is not a slack tie.
    for i, s in enumerate(spec):
        if 'rubbleTensionYield' in s:
            value = s['rubbleTensionYield']
            if (s['beamType'] != '|NORMAL' or type(value) not in (float, int)
                    or not 0 < value < np.inf):
                raise ValueError('Invalid tensile proof load')
            tt[i] = value
    if np.min(spring) <= 0 or np.min(tc) < 0:
        raise ValueError('Expected positive spring and nonnegative yield')
    energy = []
    for c, p, v in zip(samples, points, velocity, strict=True):
        broken = np.array(c['budget']['broken'], dtype=int).reshape(-1, 2)
        dead = broken.min(1) * count + broken.max(1)
        live = ~np.isin(keys, dead)
        delta = p[x] - p[y]
        length = np.linalg.norm(delta, axis=1)
        rate = np.sum(delta * (v[x] - v[y]), axis=1) / np.maximum(length, 1e-12)
        stored, rest, tc, tt = evolution(
            length, rate, rest, tc, tt, spring, damp, support, live, cap, rope)
        if watch_rest:
            for i, history in watch_rest.items():
                if live[i]:
                    history.append(float(rest[i]))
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


def span(local, rest):
    """Resolve projected shortening into change of length and orientation.

    This is a geometric identity even for two separate or detached points.
    Do not interpret a span as metal strain without an intact direct beam.
    """
    chord = rest[0] - rest[1]
    length = np.linalg.norm(chord)
    if not np.isfinite(length) or length < 1.e-6:
        raise ValueError("Collapsed reference span")
    v = local[:, 0] - local[:, 1]
    measured = np.linalg.norm(v, axis=1)
    axial = (length - measured) * chord[2] / length
    shortening = chord[2] - v[:, 2]
    return dict(lengthMm=measured * 1000, projectedMm=shortening * 1000,
                axialMm=axial * 1000, orientationMm=(shortening - axial) * 1000)


def midsize_profile(rest, points, cabin, ids, clock, select):
    """Resolve the fixed left-minus-right bar setback along matching spans.

    Return from a common instant, the peak difference between bar ends.
    Subtracting independently timed maxima would create phantom recovery.
    """
    local = LOADS['register'](rest, points, cabin, list(range(len(ids))))
    ends, spans = [], []
    for side, sign in [('l', 1), ('r', -1)]:
        path = []
        for prefix, (x, y, z) in MIDSIZE_PATH.items():
            name = prefix + side
            gap = np.linalg.norm(rest[ids.index(name)] - [sign*x, y, z]) if name in ids else np.inf
            if not np.isfinite(gap) or gap > .02:
                raise ValueError(f'Mismatched midsize landmark {name}')
            path.append(ids.index(name))
        travel = 1000 * (rest[path, 2] - local[:, path, 2])
        ends.append(travel[:, 0])
        spans.append([span(local[:, [a, b]], rest[[a, b]]) for a, b in zip(path, path[1:])]
                     + [dict(projectedMm=travel[:, -1])])
    diff = ends[0] - ends[1]
    peak = int(np.argmax(np.where(clock >= 0, diff, -np.inf)))

    def series(x):
        return x[select].round(1).tolist()

    rows = {}
    total = np.zeros_like(diff)
    for a, b, left, right in zip(MIDSIZE_PATH, [*MIDSIZE_PATH, 'cabin'][1:], *spans):
        delta = {k: left[k] - right[k] for k in left if k != 'lengthMm'}
        d = delta['projectedMm']
        total += d
        row = {k: series(x) for k, x in delta.items()}
        row['returnPeakTo300Mm'] = round(float(d[peak] - d[-1]), 1)
        if 'orientationMm' in delta:
            # Keep the lengths separate. The same projected difference can
            # arise from shortening one side or stretching the other.
            row['leftLengthMm'] = series(left['lengthMm'])
            row['rightLengthMm'] = series(right['lengthMm'])
            rot = delta['orientationMm']
            row['orientationReturnMm'] = round(float(rot[peak] - rot[-1]), 1)
        rows[a + '–' + b] = row
    if not np.allclose(total, diff, atol=1e-6, rtol=0.):
        raise ValueError('Differential bar travel does not close')
    return dict(leftMm=series(ends[0]), rightMm=series(ends[1]), differenceMm=series(diff),
                peakMs=float(clock[peak]), peakMm=round(float(diff[peak]), 1),
                returnPeakTo300Mm=round(float(diff[peak] - diff[-1]), 1), intervals=rows)


def knee_history(xyz, clock, select):
    """Included 3D angle and lengths. The diagonal is a distance even without a beam."""
    forward, knee, aft = xyz.transpose(1, 0, 2)
    u, v = forward - knee, aft - knee

    def norm(q):
        return np.linalg.norm(q, axis=1)

    if not np.isfinite(xyz).all() or min(norm(u).min(), norm(v).min()) < 1e-8:
        raise ValueError('Invalid or collapsed rail leg')
    angle = np.degrees(np.arctan2(norm(np.cross(u, v)), (u * v).sum(1)))
    peak = int(np.argmin(np.where(clock >= 0, angle, np.inf)))

    def mm(q):
        return (1000 * norm(q)[select]).round(1).tolist()

    return dict(angleDeg=angle[select].round(1).tolist(),
                minDeg=round(float(angle[peak]), 1), minMs=float(clock[peak]),
                reopenDeg=round(float(angle[-1] - angle[peak]), 1),
                frontLegMm=mm(u), aftLegMm=mm(v), diagonalMm=mm(u - v))


def compact_knees(rest, points, ids, clock, select, diagonals=None):
    # Node numbers can be reused by another fit. Only identify the knee
    # from the compact whose fore/aft torque box samples we measured.
    anchors = {'b17': (.419, .466, .007), 'b40': (.402, .219, -.347),
               'b41': (.444, .185, -.769)}
    knees = {}
    for side, sign in [('l', 1), ('r', -1)]:
        path = []
        for prefix, (x, y, z) in anchors.items():
            name = prefix + side
            gap = np.linalg.norm(rest[ids.index(name)] - [sign*x, y, z]) if name in ids else np.inf
            if not np.isfinite(gap) or gap > .02:
                return dict(unavailable=f'Mismatched rail landmark {name}')
            path.append(ids.index(name))
        knees[side] = knee_history(points[:, path], clock, select)
        if diagonals and side in diagonals:
            length = 1000 * np.array(diagonals[side])
            if len(length) == len(clock):
                knees[side]['estimatedRestMm'] = length[select].round(1).tolist()
                knees[side]['minEstimatedRestMm'] = round(float(length.min()), 1)
            else:
                knees[side]['restUnavailable'] = 'Diagonal broke'
    return knees


def station_report(rest, points, cabin, ids, clock, select):
    """Follow the same left corner even when another point takes the maximum."""
    local = LOADS['register'](rest, points, cabin, list(range(len(ids))))
    corners = [ids.index('bpbeam_f0' + side) for side in 'lr']
    d = local[:, corners[0]] - local[:, corners[1]]
    angle = np.degrees(np.arctan2(-d[:, 2], d[:, 0]))
    path = ['bpbeam_f0l', 'b11l', 'b17l', 'b46l']
    setback = 1000 * (rest[corners[0], 2] - local[:, corners[0], 2])
    peak, start, end = int(np.argmax(setback)), int(np.flatnonzero(clock == 94)[0]), len(clock)-1
    sections = {}
    for a, b in zip(path, path[1:]):
        ab = [ids.index(a), ids.index(b)]
        metrics = span(local[:, ab], rest[ab])
        sections[a + '–' + b] = metrics
    sill = ids.index(path[-1])
    sections['sillToCabin'] = dict(projectedMm=1000 * (rest[sill, 2] - local[:, sill, 2]))
    if not np.allclose(sum(m['projectedMm'] for m in sections.values()), setback, atol=1e-6):
        raise ValueError('Projected setback does not close')
    rows = {}
    for name, metrics in sections.items():
        disp = metrics['projectedMm']
        rows[name] = dict(**{k: v[select].round(1).tolist() for k, v in metrics.items()},
                          return94To300Mm=round(float(disp[start]-disp[end]), 1),
                          returnPeakTo300Mm=round(float(disp[peak]-disp[end]), 1))
    return dict(corner=path[0], peakMs=float(clock[peak]), peakMm=round(float(setback[peak]), 1),
                return94To300Mm=round(float(setback[start]-setback[end]), 1),
                returnPeakTo300Mm=round(float(setback[peak]-setback[end]), 1),
                barAngleDeg=angle[select].round(2).tolist(),
                barWidthMm=(1000*np.linalg.norm(d[select], axis=1)).round(1).tolist(),
                intervals=rows)


def compact_watch(parts, cars, check_rest):
    """Reuse the compact membership, landmark and yaw-corrected rest checks."""
    count = sum(len(p['nodes'])-1 for p in parts.values())
    if len(cars) != 2 or any(len(c['n']) != 12 * count + 4 for c in cars):
        raise ValueError('Expected both compact rest arrays in full slot order')
    groups = LOADS['compact_groups'](parts, cars, check_rest)
    corners = {n[0]: n[1:4] for n in parts['bumper_beam_F']['nodes'][1:]}
    for side, x in [('l', .497), ('r', -.497)]:
        name = 'bpbeam_f0' + side
        if name not in corners or np.linalg.norm(np.subtract(corners[name], (x, -.6645, .4735))) > .02:
            raise ValueError('Compact reference needs the two front bar corner landmarks')
    return groups['cabin'], groups['bar'] + groups['web'] + groups['sill'] + ['hub_fl_ai', 'hub_fr_ai']


def joint_limits(rest, site):
    """Longitudinal stiffness and a bound on initial yield under pure translation.

    Sum the force limits projected onto the vehicle axis, ignoring changes
    in orientation, yielding, rate, group release and break order. This is
    a diagnostic of how ratings are distributed, not a force prediction.
    """
    spring = limit = 0.
    for a, b, _, spec in site:
        v = rest[a] - rest[b]
        length = float(np.linalg.norm(v))
        if length <= 0 or spec['beamType'] != '|NORMAL' or spec.get('rubbleTensionOnly'):
            raise ValueError('Joint limits need normal links with nonzero length')
        cosine = abs(float(v[2])) / length
        spring += spec['beamSpring'] * cosine**2
        if spec['beamDeform'] == 'FLT_MAX':
            limit = np.inf
        else:
            limit += spec['beamDeform'] * cosine
    return dict(kZkNPerM=round(spring/1000, 2),
                yieldBoundZkN=round(limit/1000, 2) if np.isfinite(limit) else None)


def joint_report(samples, ids, beams, clock, energy, select, rest):
    """Report by site, including mirrored links that share the same break group."""
    by_name = {}
    for index, (a, b, label, s) in enumerate(beams):
        if label not in ('bumper_beam_F.joints', 'engine.joints'):
            continue
        by_name.setdefault(s['breakGroup'], []).append(index)
    first_break = {}
    for t, row in zip(clock, samples):
        pairs = np.asarray(row['budget']['broken'], dtype=int).reshape(-1, 2)
        for a, b in pairs:
            first_break.setdefault(tuple(sorted((a, b))), float(t))
    result = {}
    for name, indices in sorted(by_name.items()):
        lost = [first_break[pair] for i in indices if (pair := tuple(sorted(beams[i][:2]))) in first_break]
        ends = sorted({ids[beams[i][1]] for i in indices})
        result[name] = dict(**joint_limits(rest, [beams[i] for i in indices]),
                            links=len(indices), lost=len(lost), to=ends,
                            firstMs=min(lost, default=None),
                            releasedMs=max(lost) if len(lost) == len(indices) else None,
                            elasticJ=energy[select][:, indices].sum(1).round(1).tolist())
    return result


def describe(samples, points, velocity, rest, beams, ids, clock, compact=None):
    diagonals, watch_rest = {}, {}
    if compact:
        pairs = {frozenset(['b17' + s, 'b41' + s]): s for s in 'lr'}
        for i, (a, b, *_) in enumerate(beams):
            if side := pairs.get(frozenset([ids[a], ids[b]])):
                diagonals[side] = watch_rest[i] = []
    energy, error = reconstruct(samples, points, velocity, rest, beams, watch_rest=watch_rest)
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
    names, watch = compact or (LOADS['roof']['resolve'](ids,rest), WATCH)
    cabin = [ids.index(n) for n in names]
    anchors = [ids.index(n) for n in watch]
    detail = dict(sites=joint_report(samples, ids, beams, clock, energy, select, rest))
    for i, (a, b, _, s) in enumerate(beams):
        if not s.get('rubbleTensionOnly'):
            continue
        loaded = np.flatnonzero(energy[:, i] > 0)
        peak = int(energy[:, i].argmax())
        detail.setdefault('tensionOnly', []).append(dict(
            pair=[ids[a], ids[b]], firstStoredMs=float(clock[loaded[0]]) if loaded.size else None,
            peakMs=float(clock[peak]) if loaded.size else None,
            peakElasticJ=round(float(energy[peak, i]), 3), elasticJ=energy[select, i].round(3).tolist()))
    if compact:
        detail['stations'] = station_report(rest, points, cabin, ids, clock, select)
        detail['railKnees'] = compact_knees(rest, points, ids, clock, select, diagonals)
    else:
        detail['barProfile'] = midsize_profile(rest, points, cabin, ids, clock, select)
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
                **detail, setbackMm=dict(zip(watch, travel[select].T.round(1).tolist())),
                maxAnchorOmissionMm=round(float(abs(sensitivity-travel[select]).max()), 1))


def audit(rig, folder, *, compact=False):
    raw = (folder / 'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    files = json.loads((rig / 'files.json').read_bytes())
    prep = runpy.run_path(str(HERE / 'prepare.py'))
    digest = prep['rig_digest'](rig, files)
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
    watch = compact_watch(parts, trace['data'][0]['cars'], prep['skin']['check_rest']) if compact else None
    if not compact and 'lump_subframe' not in parts:
        raise ValueError('Expected midsize subframe. Use --compact for a fitted 2539 mm car')
    beams = []
    for part, data in parts.items():
        for a, b, spec in data['beams'][1:]:
            i, j = ids.index(a), ids.index(b)
            label = partition(part, spec, .5 * (rest[i] + rest[j]), compact=compact)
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
    report.update(pairWindowJ=dict(continuous=round(float(work.sum()), 1),
                                   ordinary=round(float(ordinary.sum()), 1),
                                   total=round(float((work + ordinary).sum()), 1)),
                  siteNote='Initial longitudinal stiffness and sum of projected yield ratings at rest. '
                           'These omit changing angles, rate and failure sequence. No dynamic load inferred.')
    if compact:
        report.update(assembly='subcompact', cabin=watch[0],
                      spanNote='Left corner minus web, web minus axle section, axle section minus sill, '
                               'and sill relative to cabin. Each span includes motion of both ends. '
                               'After release these are gaps, not metal strains. Bar angle about cabin up. '
                               'Peak follows the same left corner throughout, not a moving maximum.')
    else:
        report.update(assembly='midsize',
                      spanNote='Bar profile is left minus right at fixed points in cabin coordinates. '
                               'Each interval contributes to the difference through shortening and rotation. '
                               'After a mount releases, the span can include separation. '
                               'Check sites before interpreting bar travel as crush.')
    for j, role in enumerate(('striker', 'target')):
        report['cars'][role] = describe([r[j] for r in rows], xyz[:, j], velocity[:, j],
                                        rest, beams, ids, clock, watch)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rig', 'folder', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--compact', action='store_true', help='Use fitted 2539 mm station landmarks')
    args = parser.parse_args()
    result = audit(args.rig, args.folder, compact=args.compact)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
    print(result['pair94To300'])
    for role, car in result['cars'].items():
        print(role, 'max ledger error J', car['maxLedgerErrorJ'], 'mm', car['setbackMm']['bpbeam_f0l'])
