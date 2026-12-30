"""Trace work on the turning tower-to-rail diagonal in a paired midsize trial.

    python3 -I offset_turn.py RIG SHORT OUTPUT.json [--from-ms 64 --to-ms 134]

Use the opposed impulse clock. Each 0.5 ms interval n → n+1 uses the force
evaluated at n and displacement in the frame fitted separately to each roof.
Positive work assists the observed turn. It can transfer load from another
member and is distinct from a drop in stored energy or a change of rest length.
This diagnostic does not measure the work done by the entire suspension.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).parent
RECOVERY = runpy.run_path(str(HERE / 'offset_recovery.py'))
REBOUND = runpy.run_path(str(HERE / 'offset_rebound.py'))
LOADS = RECOVERY['LOADS']
DT = .0005
GROUPS = {'hub_fl': 'hub', 'hub_fr': 'hub', 'body': 'body', 'lump_subframe': 'subframe',
          'bumper_beam_F': 'steel', 'engine': 'engine'}


def force_step(length, rate, rest, tc, tt, spring, damp, support, live):
    """Plain and push-only links, explicit_beams_jbeams.slang.

    The unconstrained yielding force is half way between trial and yield,
    except at the minimum rest length. Failed links follow the recorded
    break list. This does not predict future breaks.
    """
    active = live & (~support | (length <= rest))
    force = np.where(active, -spring * (length - rest) - damp * rate, 0.)
    stored, new, ct, tt_new = REBOUND['evolution'](
        length, rate, rest, tc, tt, spring, damp, support, live, np.inf)
    bottom = (length < rest) & (force > tc) & (length + tc / spring < .1)
    force = np.where(bottom, -spring * (length - new) - damp * rate,
                     np.where(new < rest, (force + tc) / 2,
                              np.where(new > rest, (force - tt) / 2, force)))
    release = stored - .5 * spring * np.where(active, length - new, 0.)**2
    return force, stored, release, new, ct, tt_new


def replay(samples, points, velocity, rest_nodes, beams, expected, start, end):
    """Advance selected histories from the first pre-impact sample to end."""
    x, y = np.array([(a, b) for a, b, *_ in beams]).T
    settings = [s for _, _, _, s in beams]
    known = {'beamType', 'beamSpring', 'beamDamp', 'beamStrength', 'beamDeform',
             'breakGroup', 'beamPrecompression', 'beamLongBound'}
    if any(s.keys() - known or s['beamType'] not in ('|NORMAL', '|SUPPORT') for s in settings):
        raise ValueError('Unsupported force rule on tower or rail')
    spring = np.array([s['beamSpring'] for s in settings])
    damp = np.array([s['beamDamp'] for s in settings])
    tc = tt = np.array([np.inf if s['beamDeform'] == 'FLT_MAX' else s['beamDeform'] for s in settings])
    support = np.array([s['beamType'] == '|SUPPORT' for s in settings])
    rest = np.linalg.norm(rest_nodes[x] - rest_nodes[y], axis=1)
    rest *= [s.get('beamPrecompression', 1.) for s in settings]
    count = len(rest_nodes)
    keys = np.minimum(x, y) * count + np.maximum(x, y)
    forces, release = [], []
    for i in range(end):
        dead = np.asarray(samples[i]['budget']['broken'], dtype=int).reshape(-1, 2)
        live = ~np.isin(keys, dead.min(1)*count + dead.max(1))
        delta = points[i, x] - points[i, y]
        length = np.linalg.norm(delta, axis=1)
        if np.any(length < 1.e-9):
            raise ValueError('Cannot recover force on a collapsed link')
        direction = delta / length[:, None]
        rate = (direction * (velocity[i, x] - velocity[i, y])).sum(1)
        f, stored, loss, rest, tc, tt = force_step(length, rate, rest, tc, tt, spring, damp, support, live)
        if not np.allclose(stored, expected[i], atol=.001, rtol=0):
            raise ValueError('Selected member energy differs from reconstruction')
        if i >= start:
            forces.append(f[:, None] * direction)
            release.append(loss)
    return x, y, np.array(forces), np.array(release)


def generalized(tower_force, rail_force, tower_mass, rail_mass):
    """Force conjugate to rail minus tower at fixed two-point centre of mass."""
    if min(tower_mass, rail_mass) <= 0:
        raise ValueError('Expected two positive endpoint masses')
    return (tower_mass * rail_force - rail_mass * tower_force) / (tower_mass + rail_mass)


def tangent(d, midpoint=False):
    """Both angular degrees of freedom. Remove extension in the roof frame."""
    axis = .5*(d[:-1] + d[1:]) if midpoint else d[:-1]
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1.e-8):
        raise ValueError('Collapsed or invalid tower-to-rail diagonal')
    axis = axis / length
    step = np.diff(d, axis=0)
    return step - axis * (axis * step).sum(1, keepdims=True)


def series(increments):
    return np.r_[0., increments.cumsum()].round(3).tolist()


def measure(samples, points, velocity, rest, mass, beams, energy, ids, nodes, rotation, start, end):
    tower, rail = [ids.index(name) for name in nodes[:2]]
    select = [h for h, (a, b, *_) in enumerate(beams) if tower in (a, b) or rail in (a, b)]
    links = [beams[h] for h in select]
    stored = energy[:, select]
    x, y, force, loss = replay(samples, points, velocity, rest, links, stored, start, end)
    window = slice(start, end+1)
    transform = rotation[window]
    local = points[window][:, [tower, rail]] @ transform
    d = local[:, 1] - local[:, 0]
    # A displacement in the fitted frame maps back to world axes with R^T.
    # Use the same force evaluation instant for every member.
    def world(delta):
        return np.einsum('tij,tj->ti', transform[:-1], delta)

    def endpoint(n):
        return force * ((x == n)*1. - (y == n))[None, :, None]

    def inertial(n):
        return mass[n] * np.diff(velocity[window, n], axis=0) / DT

    masses = mass[tower], mass[rail]
    relative = generalized(endpoint(tower), endpoint(rail), *masses)
    measured = generalized(inertial(tower), inertial(rail), *masses)
    step = world(tangent(d))
    work = (relative * step[:, None]).sum(2)
    mid = (relative * world(tangent(d, midpoint=True))[:, None]).sum(2)
    actual = (measured * step).sum(1)
    residual = actual - work.sum(1)
    drop = stored[start] - stored[end]
    labels = np.array([GROUPS.get(k, 'other') for _, _, k, _ in links])

    def stats(mask):
        # Equal and opposite link contributions can hide a heavily loaded
        # pickup. Split by each link's net work, not every sign change.
        per_link = work[:, mask].sum(0)
        return dict(count=int(mask.sum()), turnJ=round(float(per_link.sum()), 3),
                    assistingLinksJ=round(float(per_link.clip(min=0).sum()), 3),
                    resistingLinksJ=round(float(per_link.clip(max=0).sum()), 3),
                    midpointTurnJ=round(float(mid[:, mask].sum()), 3),
                    storedDropJ=round(float(drop[mask].sum()), 3),
                    plasticJ=round(float(loss[:, mask].sum()), 3))

    rows = []
    for h, (i, j, part, spec) in enumerate(links):
        peak = np.linalg.norm(force[:, h], axis=1).max()
        rows.append(dict(nodes=[ids[i], ids[j]], part=part, kind=spec['beamType'],
                         peakForceN=round(float(peak), 1), **stats(np.arange(len(links)) == h)))
    groups = {label: stats(labels == label) for label in sorted(set(GROUPS.values()) | {'other'})}
    tracks = {label+'TurnJ': series(work[:, labels == label].sum(1)) for label in groups}
    return dict(nodes=nodes[:2], groups=groups, links=rows,
                measuredTurnJ=round(float(actual.sum()), 3), beamTurnJ=round(float(work.sum()), 3),
                residualTurnJ=round(float(residual.sum()), 3), absoluteResidualJ=round(float(abs(residual).sum()), 3),
                series=dict(**tracks, measuredTurnJ=series(actual), beamTurnJ=series(work.sum(1)),
                            residualTurnJ=series(residual)))


def audit(rig, folder, start_ms=64, end_ms=134):
    # Verify images, opposed kick, release history, hard points and gauge
    # identity for both cars before reusing the same trace for the work split.
    report = RECOVERY['audit'](rig, folder, start_ms, end_ms)
    read = RECOVERY['TRIALS']['read']
    trace = read(folder / 'offset.nodes.json')
    if parse_qs(trace['query']).get('centred', ['0']) != ['0']:
        raise ValueError('Centred damping needs its own force reconstruction')
    with gzip.open(folder / 'film/loads.json.gz') as f:
        rec = json.load(f)
    if (rec['zero'] != report['kickStep'] or any(rec[k] != report[k] for k in ('rigDigest', 'nodesHash'))
            or [(r['step'] - rec['zero']) / 2 for r in rec['frames']] != report['sinceKickMs']):
        raise ValueError('Different motion and work traces')
    doc = {k: v for path in read(rig / 'files.json') if path.endswith('.jbeam')
           for k, v in read(rig / path).items()}
    parts = {part.removeprefix('kit_midsize_'): doc[part] for _, part, *_ in doc['kit_midsize']['slots'][1:]}
    rows = [r for part in parts.values() for r in part['nodes'][1:]]
    ids = [r[0] for r in rows]
    rest = np.array([[x, z, -y] for _, x, y, z, *_ in rows])
    beams = [(ids.index(a), ids.index(b), name, s) for name, part in parts.items()
             for a, b, s in part['beams'][1:]]
    roof = [ids.index(n) for n in report['roof']]
    start, end = RECOVERY['interval'](report['sinceKickMs'], start_ms, end_ms)
    cars = {}
    for j, role in enumerate('AB'):
        samples = [row['cars'][j] for row in rec['frames']]
        shape = (len(samples), len(ids), 3)
        points = np.array([c['after'] for c in samples]).reshape(shape)
        velocity = np.array([c['budget']['velocity'] for c in samples]).reshape(shape)
        mass = LOADS['snapshot'](trace['data'][0]['cars'][j])[1]
        _, rotation, _ = LOADS['cabin_fit'](rest, points, roof)
        energy, error = REBOUND['reconstruct'](samples, points, velocity, rest, beams)
        result = dict(maxElasticErrorJ=round(float(error.max()), 3))
        for side in ('left', 'right'):
            nodes = report['cars'][role][side]['nodes']
            result[side] = measure(samples, points, velocity, rest, mass, beams, energy,
                                   ids, nodes, rotation, start, end)
        cars[role] = result
    summary = {k: report[k] for k in ('rigDigest', 'nodesHash', 'kickStep', 'startMs', 'endMs',
                                      'approachKmh', 'coverOverlap', 'signedPairWorkKj')}
    return dict(**summary, sinceKickMs=report['sinceKickMs'][start:end+1], cars=cars,
                scope='Work in joules on the relative turn of the strut tower to lower rail, both '
                      'angular degrees of freedom in the fitted roof frame. Only incident links '
                      'contribute. Cumulative series start at zero at startMs. Step n forces act '
                      'over n to n+1. The midpoint check changes only the projection axis. '
                      'Positive work assists motion and may transfer load from elsewhere. '
                      'Assisting and resisting sums classify each link by its net turn work. '
                      'storedDropJ uses pre-update elastic energy at the two endpoints. '
                      'plasticJ estimates release from rest-length changes only. '
                      'Residual is mass times observed acceleration minus modeled beam forces '
                      'projected on that turn. It can include contact and reconstruction error. '
                      'absoluteResidualJ sums magnitudes per step. Full-survey signed contact work '
                      'is separate, in kJ.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'folder', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--from-ms', type=float, default=64.)
    parser.add_argument('--to-ms', type=float, default=134.)
    args = parser.parse_args()
    result = audit(args.rig, args.folder, args.from_ms, args.to_ms)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
    print(args.output, result['signedPairWorkKj'], result['cars']['B']['left']['groups']['hub'])
