"""Check where the midsize cover's outer clips attach to the permanent upper rails.

The FE join location can be on the plastic end of a bracket. A nearby body
node is not proof of steel support. Compare both ends to their own source
meshes. Measure separation of the nearest grip/receiver only while the
whole site is intact. A missing direct link leaves a geometric witness,
not a measured tab stroke or a prediction of its failure. Each spoke's
signed extension is relative to its original authored length, not its
yielded rest length. It cannot identify a force or failure initiator.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

here = Path(__file__).resolve().parent
pair = runpy.run_path(str(here.parents[1] / 'pair_crossings.py'))
loads = runpy.run_path(str(here / 'offset_loads.py'))
COVER = 'bumper_cover_front_c'
NEAR = .020  # material support, N6
MIN_BEAM = .120  # minimum coarse beam length, B10
REACH = .150  # maximum grip-to-site distance


def source(summary, audit):
    model = json.loads((summary / 'model.json').read_bytes())
    original = json.loads((audit / 'audit/model.json').read_bytes())
    if any(model[k] != original[k] for k in ('parts', 'joins')):
        raise ValueError('Source parts or joins differ from the audited assembly')
    parts = {p['id']: p for p in model['parts']}
    xyz = np.fromfile(summary / 'nodes.f32', '<f4').reshape(-1, 4)[:, :3].astype(float)
    def points(part):
        p = parts[part]
        start = p['node_start']
        data = xyz[start:start+p['node_count']]
        if (not len(data) or len(data) != p['node_count']
                or not np.allclose(data.min(0), p['box_lo_m'], atol=1e-6, rtol=0)
                or not np.allclose(data.max(0), p['box_hi_m'], atol=1e-6, rtol=0)):
            raise ValueError(f"Stale source vertices for {p['name']}")
        return data
    rails = {}
    for j in model['joins']:
        for a, b in [(j['a'], j['b']), (j['b'], j['a'])]:
            name = parts[b]['name']
            if parts[a]['name'] != COVER or name not in ('upper_rail_l', 'upper_rail_r'):
                continue
            if name in rails or j['kind'] != 'rigid_body' or len(j['points_m']) != 1:
                raise ValueError(f'Expected one physical outer join on {name}')
            rails[name] = np.array(j['points_m'][0]), points(a), points(b)
    if len(rails) != 2:
        raise ValueError('Need both upper rail joins')
    return rails


def sites(part, body):
    nodes = {r[0] for r in part['nodes'][1:]}
    links = {}
    for a, b, spec in part['beams'][1:]:
        group = spec.get('breakGroup')
        if not isinstance(group, str) or not group.startswith('bumper_F_bolt_'):
            continue
        if b in nodes:
            a, b = b, a
        if a not in nodes or b not in body or spec.get('beamType') != '|NORMAL':
            raise ValueError(f'Ambiguous outer cover attachment in {group}')
        links.setdefault(group, []).append((a, b))
    return links


def receiver(rest, links, join, cover, rail):
    def distance(n):
        return np.linalg.norm(np.subtract(rest[n], join))
    def gap(n, points):
        return np.linalg.norm(points-rest[n], axis=1).min()
    near = [(name, edges) for name, edges in links.items()
            if any(distance(a) <= REACH for a, _ in edges)]
    if len(near) != 1:
        raise ValueError(f'Expected a unique outer clip near {join}')
    name, edges = near[0]
    grip, seat = [min(set(ids), key=lambda n: (distance(n), n)) for ids in zip(*edges)]
    span = np.linalg.norm(np.subtract(rest[grip], rest[seat]))
    plastic, steel = gap(grip, cover), gap(seat, rail)
    direct = (grip, seat) in edges
    return dict(site=name, links=len(edges), grip=grip, receiver=seat,
                gripToCoverMm=round(float(1000*plastic), 2),
                receiverToRailMm=round(float(1000*steel), 2), direct=direct,
                spanMm=round(float(1000*span), 2), belowMinimum=bool(span < MIN_BEAM),
                supported=bool(direct and span >= MIN_BEAM and plastic <= NEAR and steel <= NEAR))


def intact_times(times, first):
    intact = times >= 0
    if first is not None:
        intact &= times < first
    if not intact.any():
        raise ValueError('Clip already released at impact')
    return intact


def movement(times, grip, receiver, first):
    intact = intact_times(times, first)
    mm = np.linalg.norm(grip[intact]-receiver[intact], axis=1)*1000
    peak = np.argmax(mm)
    return dict(firstBreakMs=first, atKickMm=round(float(mm[0]), 2),
                intactMaxMm=round(float(mm[peak]), 2), growthMm=round(float(mm[peak]-mm[0]), 2),
                peakMs=float(times[intact][peak]))


def spokes(times, first, points, rest, index, links):
    # One side of a bracket can be in compression as another extends.
    # An event retires the whole site, so never count the released step.
    intact = intact_times(times, first)
    rows = []
    for a, b in links:
        delta = points[intact, index[a]] - points[intact, index[b]]
        span = np.linalg.norm(np.subtract(rest[a], rest[b]))
        change = 1000 * (np.linalg.norm(delta, axis=1) - span)
        peak = np.argmax(change)
        rows.append(dict(edge=[a, b], restMm=round(float(span * 1000), 2),
                         maxExtensionMm=round(float(change[peak]), 2),
                         peakMs=float(times[intact][peak]),
                         lastExtensionMm=round(float(change[-1]), 2),
                         lastMs=float(times[intact][-1])))
    return rows


def check_rebind(rig, audit):
    if rig == audit:
        return
    files = json.loads((rig/'files.json').read_bytes())
    if (files != json.loads((audit/'files.json').read_bytes())
            or any((rig/path).read_bytes() != (audit/path).read_bytes()
                   for path in files if path.endswith('.jbeam'))):
        raise ValueError('Drawing rebind differs from audited physics')


def inspect(rig, summary, audit, folder):
    check_rebind(rig, audit)
    rest, _ = pair['load_rig'](rig)
    def part(name):
        key = 'kit_midsize_' + name
        return json.loads((rig / 'kit_midsize' / (key+'.jbeam')).read_bytes())[key]
    links = sites(part('bumper_F'), {row[0] for row in part('body')['nodes'][1:]})
    rails = {key: receiver(rest, links, *values)
             for key, values in source(summary, audit).items()}
    if len({r['site'] for r in rails.values()}) != 2:
        raise ValueError('Shared outer clip group across the body')
    report = dict(rails=rails, note=__doc__)
    if folder is None:
        return report
    budget = loads['audit'](rig, folder, trial=True)
    with gzip.open(folder / 'film/loads.json.gz') as f:
        recording = json.load(f)
    frames = recording['frames']
    times = (np.array([r['step'] for r in frames])-budget['kickStep'])/2
    index = {name:i for i, name in enumerate(rest)}
    cars = []
    for k, car in enumerate(budget['cars']):
        points = np.array([r['cars'][k]['after'] for r in frames]).reshape(len(frames), -1, 3)
        rows = {}
        for rail, info in rails.items():
            site = car['sites'][info['site']]
            if site['links'] != info['links']:
                raise ValueError('Site count changed between rig and recording')
            grip, seat = [points[:, index[info[n]]] for n in ('grip', 'receiver')]
            rows[rail] = movement(times, grip, seat, site['first'])
            rows[rail]['spokes'] = spokes(times, site['first'], points, rest, index, links[info['site']])
        cars.append(rows)
    report.update(rideHeight=parse_qs(recording['query']).get('rideHeight', [None])[0],
                  rigDigest=budget['rigDigest'], nodesHash=budget['nodesHash'], cars=cars,
                  signedWorkKj=loads['signed_work'](budget['cars']))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('summary', type=Path, help='Source summary containing model.json and nodes.f32')
    parser.add_argument('folder', type=Path, nargs='?', help='Matching paired 2 kHz trial')
    parser.add_argument('--audit-rig', type=Path, help='Original audit export for a drawing-only rebind')
    parser.add_argument('--require-support', action='store_true')
    args = parser.parse_args()
    report = inspect(args.rig, args.summary, args.audit_rig or args.rig, args.folder)
    print(json.dumps(report, allow_nan=False))
    if args.require_support and not all(r['supported'] for r in report['rails'].values()):
        raise SystemExit('Outer clip has no direct grip on its measured carrier')
