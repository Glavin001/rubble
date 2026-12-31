"""Distinguish broken bracing, local collision openings and actual sheet splits.

Events are cumulative. surfacePatches connect through a shared node.
edgePatches require a shared edge, as used by fragment-skin.mjs on sheets
that also satisfy this rule at rest. This excludes paint binding history.
Structural components include isolated nodes and exclude external mounts.
These topology checks make no claim about visible gap width or fragment motion.

From engine/ after offsetTrial, run with the fitted compact export and one
or more survey folders.
    python3 -I tools/vehicle-kit/impact/detail/offset_tears.py RIG RUN50 RUN115
"""
import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path
import runpy

import numpy as np

braces = runpy.run_path(str(Path(__file__).with_name('offset_braces.py')))
loads = braces['peel']['LOADS']


def pair(a, b):
    return tuple(sorted((a, b)))


def sheet(part):
    nodes = {n[0] for n in part['nodes'][1:]}
    faces = part['triangles'][1:]
    if any(len(f) != 3 or len(set(f)) != 3 or not set(f) <= nodes for f in faces):
        raise ValueError('Expected local sheet triangles')
    skin = {pair(a, b) for f in faces for a, b in zip(f, f[1:] + f[:1])}
    links = {}
    for a, b, spec in part['beams'][1:]:
        if not {a, b} <= nodes:
            continue  # fasteners and stops are separate
        e = pair(a, b)
        if (e in links or a == b or spec['beamType'] != '|NORMAL'
                or spec.get('rubbleBreakAtExpansion') is not True
                or not 0 < spec.get('deformLimitExpansion', 0) < np.inf
                or spec.get('disableTriangleBreaking')
                or (e in skin and spec.get('breakGroupType') == 1)):
            raise ValueError(f'Expected unique fracture-enabled sheet link {e}')
        links[e] = spec
    if len(braces['components'](faces)) != 1 or any(
            sum(pair(a, b) in links for a, b in zip(f, f[1:] + f[:1])) < 2 for f in faces):
        raise ValueError('Need one connected sheet with rupture edges')
    return nodes, faces, skin, links


def history(part, car):
    nodes, faces, skin, links = sheet(part)
    broken = {}
    for a, b, ms in car['breaks']:
        if {a, b} <= nodes:
            e = pair(a, b)
            if e not in links or e in broken or not 0 < ms <= 300 or ms % .5:
                raise ValueError(f'Unexpected failure {e}')
            broken[e] = ms

    # Include internal nodes left without any surviving faces or links.
    # Components here exclude indirect load paths through other parts.
    rows = []
    for ms in sorted({0, *broken.values()}):
        dead = {e for e, t in broken.items() if t <= ms}
        live, _ = braces['partition'](faces, {}, [], {frozenset(e) for e in dead})
        sides = [combinations(sorted(row['face']), 2) for row in live]
        pieces = braces['components']([[n] for n in nodes] + list(links.keys() - dead))
        rows.append(dict(ms=ms, live=live, liveFaces=len(live),
                         surfacePatches=len({x['group'] for x in live}),
                         edgePatches=len(braces['components'](sides)),
                         structuralNodes=list(map(len, pieces)),
                         failedEdges=sorted(dead & skin), failedBraces=len(dead - skin)))
    if len(rows[0]['structuralNodes']) != 1:
        raise ValueError('Need intact sheet at first contact')
    return rows


def peak(part, car, names, xyz, ms):
    """Peak intact chord stretch is a kinematic observation, including elasticity.
    Exclude the first broken sample and everything after it. A separated
    edge's opening must never count as further material strain.
    """
    nodes, _, skin, links = sheet(part)
    rest = {n: np.asarray(pos[:3]) for n, *pos in part['nodes'][1:]}
    broken = {pair(a, b): t for a, b, t in car['breaks'] if {a, b} <= nodes}
    peaks = []
    for a, b in sorted(skin & links.keys()):
        limit = broken.get((a, b), np.inf)
        keep = (ms >= 0) & (ms < limit)
        lengths = np.linalg.norm(xyz[keep, names.index(a)] - xyz[keep, names.index(b)], axis=1)
        initial = np.linalg.norm(rest[a] - rest[b])
        if not initial > 0 or not np.all(np.isfinite(lengths)):
            raise ValueError('Invalid sheet spans')
        i = lengths.argmax()
        peaks.append(dict(edge=[a, b], ms=float(ms[keep][i]),
                          totalExtensionPct=round(100 * (float(lengths[i] / initial) - 1), 2),
                          plasticLimitPct=round(100 * links[a, b]['deformLimitExpansion'], 2)))
    return max(peaks, key=lambda e:e['totalExtensionPct'])


def inspect(rig, folder):
    budget = loads['audit'](rig, folder, trial=True, compact=True)
    trace = json.loads((folder/'offset.nodes.json').read_bytes())
    files = json.loads((rig/'files.json').read_bytes())
    doc = {k: v for path in files if path.endswith('.jbeam')
           for k, v in json.loads((rig/path).read_bytes()).items()}
    names = [n[0] for _, part, *_ in doc['kit_midsize']['slots'][1:] for n in doc[part]['nodes'][1:]]
    with gzip.open(folder/'film/loads.json.gz') as stream:
        survey = json.load(stream)
    zero = survey['zero']
    if budget['kickStep'] != zero:
        raise ValueError('Expected survey at opposed impulse onset')
    frames = {f['step']: f for f in survey['frames']}
    times = (np.array(list(frames)) - zero) / 2
    xyz = np.array([[c['after'] for c in f['cars']] for f in frames.values()]).reshape(len(times), 2, len(names), 3)
    result = {}
    for panel in ('hood', 'bumper_F'):
        part = doc['kit_midsize_'+panel]
        rows = [history(part, car) for car in budget['cars']]
        checks = braces['verify_faces'](trace, frames, names, sheet(part)[0], rows, zero)
        record = dict(faceChecks=checks)
        for k, (role, car) in enumerate(zip(('striker', 'target'), budget['cars'], strict=True)):
            record[role] = dict(peakIntact=peak(part, car, names, xyz[:, k], times),
                                events=[{n: v for n, v in r.items() if n != 'live'} for r in rows[k]])
        result[panel] = record
    return dict(rigDigest=trace['rigDigest'], launch=trace['query'], nodesHash=survey['nodesHash'],
                workKj=loads['signed_work'](budget['cars']), sheets=result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rig', type=Path)
    cli.add_argument('runs', type=Path, nargs='+')
    args = cli.parse_args()
    print(json.dumps({str(p): inspect(args.rig, p) for p in args.runs}, indent=2, allow_nan=False))
