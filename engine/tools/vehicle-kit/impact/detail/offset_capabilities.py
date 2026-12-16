"""Preflight the 7371 front-assembly experiments on the exported kit_midsize.

Run before capture, then supply --trial RUN to verify the recorded rig too.
A pass establishes static prerequisites for investigating release and tearing.
It does not establish matched vehicle dimensions, tuning or crash outcomes.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
audit = runpy.run_path(str(HERE.parents[1] / 'audit.py'))
CAR = 'kit_midsize'
PANELS = dict(hood='hood_outer_c', bumper_F='bumper_cover_front_c',
              fender_L='fender_l', fender_R='fender_r',
              headlamp_l='headlamp_l', headlamp_r='headlamp_r')
SHEETS = {'hood', 'bumper_F'}


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def has_area(a, b, c):
    u = [x - y for x, y in zip(b, a)]
    v = [x - y for x, y in zip(c, a)]
    return positive(sum((u[i] * v[i-1] - v[i] * u[i-1]) ** 2 for i in range(3)))


def connected(nodes, edges):
    if not nodes:
        return False
    neighbors = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    seen, todo = set(), [next(iter(nodes))]
    while todo:
        node = todo.pop()
        seen.add(node)
        todo.extend(neighbors[node] - seen)
    return seen == nodes


def sheet_count(faces):
    """Count pieces joined along triangle edges, ignoring lone shared points."""
    pending = [set(t) for t in faces]
    pieces = 0
    while pending:
        pieces += 1
        fringe = [pending.pop()]
        while fringe:
            t = fringe.pop()
            for i in reversed(range(len(pending))):
                if len(t & pending[i]) >= 2:
                    fringe.append(pending.pop(i))
    return pieces


def inspect(rig, fitted_cover=False):
    # Do not trust an old audit.json, part names, inactive slots or render flags.
    active, hosts, collidable, meshes = {}, {}, set(), defaultdict(list)
    positions = {}
    prefix = CAR + '_'
    for slot, key, *_ in rig[CAR]['slots'][1:]:
        if not key:
            continue
        name = key.removeprefix(prefix)
        if key != slot or name in active:
            raise ValueError(f'Expected unique explicit kit slot for {key}')
        active[name] = part = rig[key]
        for node, x, y, z, props in part.get('nodes', [])[1:]:
            if node in hosts or props['group'] != key:
                raise ValueError(f'Invalid node ownership for {node}')
            hosts[node] = name
            positions[node] = (x, y, z)
            if props['collision'] is True:
                collidable.add(node)
        for mesh, groups, *_ in part.get('flexbodies', [])[1:]:
            meshes[mesh].extend(g.removeprefix(prefix) for g in groups)

    carriers = defaultdict(set)
    fender_grips = defaultdict(set)
    faces, inside, ties = defaultdict(list), defaultdict(list), defaultdict(list)
    for part in active.values():
        for row in part.get('triangles', [])[1:]:
            if isinstance(row, dict) and not row.keys() - {'breakGroup', 'dragCoef', 'liftCoef'}:
                continue
            if not isinstance(row, list) or len(row) != 3 or len(set(row)) != 3:
                raise ValueError(f'Unexpected kit triangle {row}')
            owners = {hosts[n] for n in row}
            if len(owners) == 1 and set(row) <= collidable and has_area(*map(positions.get, row)):
                faces[owners.pop()].append(row)
        for a, b, spec in part.get('beams', [])[1:]:
            ha, hb = hosts[a], hosts[b]
            if ha == hb:
                inside[ha].append((a, b, spec))
            elif spec['beamType'] != '|SUPPORT':  # stops cannot hold a panel in tension
                carriers[ha].add(hb)
                carriers[hb].add(ha)
                ties[ha].append(spec)
                ties[hb].append(spec)
                # Either part can author the tab, in either order. Count the
                # cover endpoint once even when a clip has several links.
                for owner, carrier, node in ((ha, hb, a), (hb, ha, b)):
                    if owner == 'bumper_F' and carrier in {'fender_L', 'fender_R'}:
                        fender_grips[carrier].add(node)

    results = {}
    for name, mesh in PANELS.items():
        issues = []
        nodes = {n for n, h in hosts.items() if h == name}
        internal = inside[name]
        normal = [(a, b, s) for a, b, s in internal
                  if s['beamType'] == '|NORMAL' and positive(s['beamSpring'])]
        if meshes[mesh] != [name]:
            issues.append(f'{mesh} must be bound to {name} alone')
        if not nodes:
            issues.append('empty slot' if name in active else 'no active slot')
        elif not connected(nodes, [(a, b) for a, b, _ in normal]):
            issues.append('disconnected structure')
        if not faces[name]:
            issues.append('no local collision face')
        release = sum(s['beamType'] == '|NORMAL' and positive(s['beamSpring'])
                      and positive(s['beamStrength']) for s in ties[name])
        if not release or release < len(ties[name]):
            issues.append('missing or permanent mount links')
        row = dict(mesh=mesh, owners=meshes[mesh], nodes=len(nodes), faces=len(faces[name]),
                   release=release, ties=len(ties[name]), internal=len(internal), issues=issues)
        row['carriers'] = sorted(carriers[name])
        if fitted_cover and name == 'bumper_F':
            # Only the audited compact recipe has this exact mounting layout.
            expected = {'bumper_beam_F', 'fender_L', 'fender_R'}
            if carriers[name] != expected:
                issues.append('expected reinforcement and both fenders only, found '
                              + ', '.join(row['carriers']))
            # The wrap at each lamp is exposed. A colliding point and a fan
            # of breakable clips do not give that grip a tearable surface.
            row['cover_sheets'] = sheet_count(faces[name])
            if row['cover_sheets'] != 1:
                issues.append('expected a continuous cover across both grips, found '
                              f"{row['cover_sheets']} edge-connected sheets")
            row['fender_grip_faces'] = {}
            surface = {n for face in faces[name] for n in face}
            for side, grips in sorted(fender_grips.items()):
                counts = {n: sum(n in t for t in faces[name]) for n in sorted(grips)}
                row['fender_grip_faces'][side] = counts
                for n, count in counts.items():
                    if not count:
                        issue = f'{side} grip {n} has no local cover collision face'
                        if surface:
                            # sheetGraph in fragment-skin.mjs uses a nearest
                            # surface node for the initial fracture label.
                            # This distance measures neither a tear nor slip.
                            gap = min(math.dist(positions[n], positions[m]) for m in surface)
                            issue += f' (nearest surface node {gap*1000:.1f} mm away)'
                        issues.append(issue)
        if name in SHEETS:
            # Match kit_car/fracture.rs. Include braces and followers. A finite
            # latch strength cannot substitute for a plastic sheet failure law.
            rupture = [(a, b, s) for a, b, s in normal if positive(s.get('beamDeform'))
                       and s.get('rubbleBreakAtExpansion') is True
                       and positive(s.get('deformLimitExpansion'))]
            edges = {tuple(sorted((a, b))) for a, b, s in rupture
                     if not s.get('disableTriangleBreaking')}
            bridges = sum(len(edges.intersection(combinations(sorted(t), 2))) < 2
                          for t in faces[name])
            row.update(rupture=len(rupture), bridge_risk=bridges)
            if not rupture or len(rupture) != len(internal):
                issues.append('incomplete tensile rupture on sheet or bracing')
            if bridges:
                issues.append(f'{bridges} faces lack two distinct tearing edges')
        results[name] = row
    return results


def check(root, trial=None, fitted_cover=False):
    rig_digest = runpy.run_path(str(HERE / 'prepare.py'))['rig_digest']
    digest = rig_digest(root, audit['read'](root / 'files.json'))
    if trial and audit['read'](trial / 'film/trial.json')['rigDigest'] != digest:
        raise ValueError('Recording and exported rig digests differ')
    panels = inspect(audit['rig_files'](root), fitted_cover)
    return dict(rigDigest=digest, trial=str(trial) if trial else None, panels=panels,
                passed=all(not row['issues'] for row in panels.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('--trial', type=Path)
    parser.add_argument('--fitted-cover', action='store_true',
                        help='require the fitted compact front cover on its reinforcement and both fenders')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--report-only', action='store_true', help='allow capability gaps for diagnostic trials')
    args = parser.parse_args(argv)
    try:
        report = check(args.rig, args.trial, args.fitted_cover)
    except (ValueError, TypeError, KeyError, OSError) as err:
        parser.error(str(err))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print('7371 static front assembly', report['rigDigest'][:12],
              'PASS' if report['passed'] else 'FAIL · diagnostic only')
        for name, r in report['panels'].items():
            print(f"{name:11} owner {','.join(r['owners']) or 'missing':11} "
                  f"nodes {r['nodes']:2} faces {r['faces']:2} release {r['release']}/{r['ties']}",
                  f"sheet {r['rupture']}/{r['internal']}" if name in SHEETS else '',
                  ' · '.join(r['issues']))
    return int(not report['passed'] and not args.report_only)


if __name__ == '__main__':
    raise SystemExit(main())
