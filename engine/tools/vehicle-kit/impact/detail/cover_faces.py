"""Distinguish unsupported cover faces from retirement on a torn tensile side.

Use a 2 kHz midsize trial. Only the independent three-edge cover authoring
contract is supported. A face with two sides still linked after a break is
a review candidate. Its edges do not establish continuous material across
the tear. The path check uses rest geometry and conservative surface votes,
before optional rim cuts, motion or occlusion. It cannot prove visible pixels.
"""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

here = Path(__file__).resolve().parent
nose = runpy.run_path(str(here / 'nose_clearance.py'))
grille = runpy.run_path(str(here / 'grille_release.py'))


def sides(face):
    return set(combinations(sorted(face), 2))


def authoring(part):
    """The shipped sheet trial requires all three independent normal beams."""
    if any(not isinstance(row, list) or len(row) != 3 for row in part['triangles'][1:]):
        raise ValueError('Face defaults and group retirement need a separate check')
    faces = [tuple(sorted(t)) for t in nose['pair']['panel']['panel_faces'](
        {'kit_midsize_bumper_F':part}, 'bumper_F')]
    if not faces or len(set(faces)) != len(faces):
        raise ValueError('Missing or duplicate cover faces')
    required = set().union(*(sides(t) for t in faces))
    groups, limits = set(), {}
    for a, b, spec in part['beams'][1:]:
        edge = tuple(sorted((a, b)))
        if edge not in required:
            continue
        if edge in limits:
            raise ValueError(f'Parallel links on cover edge {edge}')
        group = spec.get('breakGroup')
        if (spec.get('beamType') != '|NORMAL' or spec.get('disableTriangleBreaking')
                or spec.get('beamStrength') != 'FLT_MAX' or not spec.get('rubbleBreakAtExpansion')
                or not isinstance(group, str) or not group or group in groups or spec.get('breakGroupType')
                or not 0 < spec.get('deformLimitExpansion', 0) < 1):
            raise ValueError(f'Expected independently tearing primary edge {edge}')
        groups.add(group)
        limits[edge] = spec['deformLimitExpansion']
    missing = required - limits.keys()
    if missing:
        raise ValueError(f'Unsupported at rest, missing cover sides {sorted(missing)}')
    if len(islands(faces)) != 1:
        raise ValueError('Expected one sheet connected by shared edges at rest')
    return set(faces), limits


def validate(faces, timeline, breaks, first, last):
    """Compare actual face masks to measured side failures, never to motion."""
    steps = [step for step in timeline if first <= step <= last]
    if not steps or timeline[0][1] != faces:
        raise ValueError('Need intact cover and in-survey mask samples')
    for step in steps:
        live = timeline[step][1]
        dead = {f for f in faces if any(breaks.get(e, np.inf) <= step for e in sides(f))}
        missing = faces - live - dead
        if missing:
            raise ValueError(f'Premature face retirement at step {step} before a side broke: {sorted(missing)}')
        # Face invalidation can follow the break by one step. Do not
        # reject a mask still containing the face on the breaking step.
        stale = [f for f in live & dead if any(breaks.get(e, np.inf) < step for e in sides(f))]
        if stale:
            raise ValueError(f'Broken cover face still live at step {step}: {sorted(stale)}')
    return steps


def islands(faces):
    """Edge-connected live face fans. A shared corner cannot carry a strip."""
    remaining = set(faces)
    result = []
    while remaining:
        start = min(remaining)
        surface = set(sides(start))
        remaining.remove(start)
        while True:
            adjacent = {f for f in remaining if not sides(f).isdisjoint(surface)}
            if not adjacent:
                break
            for face in adjacent:
                surface.update(sides(face))
            remaining -= adjacent
        result.append(set().union(*surface))
    return result


def witnesses(fans, edge, opposite, nodes, meshes, rest):
    """Strict majority on unambiguous surface nodes of one surviving patch."""
    out = []
    triangle = np.array([rest[n] for n in (*edge, opposite)])
    for i, fan in enumerate(fans):
        exclusive = fan.difference(*(f for j, f in enumerate(fans) if i != j))
        columns = [n in exclusive for n in nodes]
        for mesh, material, points, triangles, votes in meshes:
            score = votes[:, columns].sum(axis=1)
            if not (score > .5).any():
                continue
            path = grille['bridge'](points, triangles, score > .5, triangle)
            if path:
                out.append(dict(mesh=mesh, material=material, fan=sorted(fan),
                                minVote=float(score[path].min()), vertices=path))
    return out


def prior_survivors(faces, breaks, step):
    """triangleDead allows a pending break in this phase, never an older one."""
    return {face for face in faces if all(breaks.get(e, np.inf) >= step for e in sides(face))}


def pierces(timeline, poses, spawn, names, first, kick, breaks):
    """Narrow only the uncertain band. Never erase observed crossings."""
    index = {name:i for i, name in enumerate(names)}

    def hits(xyz, sets):
        triangles = [np.array([[index[n] for n in face] for face in group], int).reshape(-1, 3)
                     for group in sets]
        return nose['paint']['overlap']((xyz, xyz), triangles, (spawn, spawn))

    result = dict(confirmedMs=[], possibleMs=[], onlyAfterPriorSideFailureMs=[])
    for step, xyz in enumerate(poses, first):
        certain, possible = nose['bounds'](timeline, step)
        ms = (step-kick)/2
        if hits(xyz, certain):
            result['confirmedMs'].append(ms)
        elif possible != certain and hits(xyz, possible):
            cover = prior_survivors(possible[1], breaks, step)
            if hits(xyz, (possible[0], cover)):
                result['possibleMs'].append(ms)
            else:
                result['onlyAfterPriorSideFailureMs'].append(ms)
    return result


def review(faces, limits, timeline, frames, car, rest, kick, nodes, meshes):
    names = list(rest)
    first, last = frames[0]['step'], frames[-1]['step']
    breaks = {}
    for frame in frames:
        for a, b in frame['cars'][car]['budget']['broken']:
            if not all(type(i) is int and 0 <= i < len(names) for i in (a, b)):
                raise ValueError('Invalid beam endpoints')
            edge = tuple(sorted([names[a], names[b]]))
            if edge in limits:
                breaks.setdefault(edge, frame['step'])
    steps = validate(faces, timeline, breaks, first, last)
    events = []
    live = set(faces)
    for step in sorted(set(breaks.values())):
        broken = {e for e, t in breaks.items() if t <= step}
        lost = {f for f in live if sides(f) & broken}
        live -= lost
        fans = islands(live)
        for edge in sorted(e for e in broken if breaks[e] == step):
            incident = []
            for face in sorted(f for f in lost if edge in sides(f)):
                other, = set(face) - set(edge)
                incident.append(dict(face=face, remainingSides=len(sides(face)-broken),
                    paths=witnesses(fans, edge, other, nodes, meshes, rest)))
            a, b = edge
            length = np.linalg.norm(np.subtract(rest[a], rest[b]))
            def stretch(k):
                xyz = np.array(frames[k-first]['cars'][car]['after']).reshape(-1, 3)
                return float(np.linalg.norm(xyz[names.index(a)]-xyz[names.index(b)])/length)
            observed = next((s for s in steps if s >= step and
                             all(t['face'] not in timeline[s][1] for t in incident)), None)
            events.append(dict(edge=edge, brokenMs=(step-kick)/2,
                maskConfirmedMs=None if not incident or observed is None else (observed-kick)/2,
                restMm=float(1000*length), expansionLimit=limits[edge],
                previousRatio=stretch(step-1) if step > first else None, afterRatio=stretch(step),
                sameLivePatch=any(set(edge) <= fan for fan in fans), retired=incident))
    return dict(maskSamples=len(steps), events=events,
                remainingAtLastMask=len(timeline[steps[-1]][1])), breaks


def rim_tear(meta):
    # captureTrial keeps the source launch query, appending rimTear=1
    # only when opening the drawing page. Old manifests lack this flag.
    setting = meta.get('rimTear')
    if setting is not None and type(setting) is not bool:
        raise ValueError('Invalid trial rimTear setting')
    return setting


def inspect(rig, folder):
    loads = nose['loads']
    budget = loads['audit'](rig, folder, trial=True)
    trace = json.loads((folder/'offset.nodes.json').read_bytes())
    qs = parse_qs(trace['query'])
    meta = json.loads((folder/'film/trial.json').read_bytes())
    if qs.get('sheetFracture') != ['1']:
        raise ValueError('Need sheet fracture enabled')
    with gzip.open(folder/'film/loads.json.gz') as f:
        frames = json.load(f)['frames']
    rest, owners = nose['pair']['load_rig'](rig)
    base = rig/'kit_midsize/kit_midsize'
    part = json.loads(base.with_name('kit_midsize_bumper_F.jbeam').read_bytes())[grille['cover']]
    faces, limits = authoring(part)
    nodes, meshes = grille['meshes'](base, part, {n:i for i, n in enumerate(rest)})
    cars = []
    for car in range(2):
        poses = np.array([f['cars'][car]['after'] for f in frames]).reshape(-1, len(rest), 3)
        timeline = nose['surfaces'](trace, car, rest, owners, poses, frames[0]['step'])
        kick = budget['kickStep']
        report, breaks = review(faces, limits, timeline, frames, car, rest, kick, nodes, meshes)
        spawn = loads['snapshot'](trace['data'][0]['cars'][car])[0]
        report['barVsCover'] = pierces(timeline, poses, spawn, list(rest), frames[0]['step'], kick, breaks)
        cars.append(report)
    return dict(rigDigest=budget['rigDigest'], nodesHash=budget['nodesHash'],
                rideHeight=qs.get('rideHeight', [None])[0], rimTear=rim_tear(meta),
                signedWorkKj=loads['signed_work'](budget['cars']), faces=len(faces),
                supportedEdges=len(limits), cars=cars, note=__doc__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.rig, args.folder), allow_nan=False))
