"""Follow a fitted pair's reinforcement through impact, braking and withdrawal.

python3 -I offset_residual.py RIG SHORT LONG [--api API] [--publish DEST] > residual.json

SHORT is a compact offset trial with its 2 kHz loads survey and budget.
LONG is a matching 5.5 s offset drive. Use --api with the NHTSA 7371
vehicle-detail-info-{1,2}.json directory only for the high-speed case.
Positive setback is rearward in each cabin along the authored vehicle axis.
Each node keeps its own peak.
The six surveyed distances and the retained steel samples have different
stations. Compare ranges, never point by point. A final pose under braking
does not measure unloaded plastic strain.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).resolve().parent
DRIVE = runpy.run_path(str(HERE.parents[1] / 'pair_drive.py'))
STATIONS = runpy.run_path(str(HERE / 'offset_stations.py'))
LOADS = STATIONS['LOADS']


def exclusions(ids, roof, mass, frames, car):
    """Restrict the entire history to the same material still on the vehicle."""
    previous = set()
    for frame in frames:
        state = frame['cars'][car]
        loose = DRIVE['pair']['fragments'](state, frame['t'], ids)
        if loose is None or not previous.issubset(loose):
            raise ValueError('Missing fragment data or reattached nodes')
        previous = set(loose)
        if previous.intersection(roof):
            raise ValueError('Lost cabin datum')
        for part in state['retention'].get('fragments', []):
            if not np.isclose(mass[part['nodeIds']].sum(), part['kg'], rtol=0, atol=.001):
                raise ValueError('Fragment mass disagrees with node membership')
    return previous


def profile(names, x, released, ms, impact, before, final):
    """Keep the station that peaked, even if the deepest dent moves inboard."""
    if (len(names) != len(set(names)) or len(names) != len(x) or
            impact.shape != (len(ms), len(names)) or before.shape != final.shape or
            before.shape != (len(names),) or not np.isfinite(impact).all() or
            not np.isfinite([before, final]).all() or ms[-1] != 300):
        raise ValueError('Mismatched reinforcement samples')
    rows = []
    for i, (name, lateral) in enumerate(zip(names, x)):
        if name in released:
            continue
        j = int(impact[:, i].argmax())
        peak = impact[j, i]
        side = 'left' if lateral > .001 else 'right' if lateral < -.001 else 'centre'
        rows.append(dict(node=name, side=side, x_mm=round(1000*lateral, 1),
                         peak_ms=float(ms[j]), peak_mm=round(peak, 2),
                         at300_mm=round(impact[-1, i], 2), pre_power_mm=round(before[i], 2),
                         final_mm=round(final[i], 2), return_mm=round(peak-final[i], 2)))

    def extrema(points):
        if not points:
            return None
        result = {}
        for field in ('peak_mm', 'at300_mm', 'pre_power_mm', 'final_mm'):
            point = max(points, key=lambda p: p[field])
            result[field] = dict(node=point['node'], value=point[field])
        result['min_final_mm'] = min(p['final_mm'] for p in points)
        return result
    return dict(retained=rows, excluded=sorted(released.intersection(names)),
                all=extrema(rows), **{s: extrema([r for r in rows if r['side'] == s])
                                     for s in ('left', 'right', 'centre')})


def launch_yaw(rest, spawn, roof):
    """The lab's reset orientation can be slightly off the world forward axis."""
    _, rotation, _ = LOADS['cabin_fit'](rest, spawn[None], roof)
    return float(np.degrees(np.arctan2(rotation[0, 0, 2], rotation[0, 2, 2])))


def audit(rig, short, long, api=None):
    raw = (long / 'offset.nodes.json').read_bytes()
    trace = json.loads(raw)
    data = trace['data']
    drive = DRIVE['inspect'](rig, trace, json.loads((long / 'offset.stats.json').read_bytes()),
                             json.loads((long / 'offset.trace.json').read_bytes()), compact=True)
    if (drive['scene'] != 'offset' or abs(data[-1]['t'] - 5.5) > .001 or
            not drive['powered_pass'] or not drive['crossings_pass']):
        raise ValueError('Need a 5.5 s offset drive with successful sampled withdrawal')
    power = next(j for j, row in enumerate(data) if row['phase'] == 'power') - 1
    if api and parse_qs(trace['query']).get('startKmh') != ['115']:
        raise ValueError('Keep the low-speed control separate from NHTSA 7371')
    _, b = runpy.run_path(str(HERE / 'offset_trials.py'))['verify'](short)
    rest, _ = DRIVE['pair']['load_rig'](rig)
    ids = list(rest)
    names = [name for name in ids if name.startswith('bpbeam_f') and 'rg' not in name]
    roof = drive['roofStations']
    spawn, mass = LOADS['snapshot'](data[0]['cars'][0])
    ref = np.array(list(rest.values()))
    if (not names or b['assembly'] != 'subcompact' or len(b['cars']) != 2 or b['kickMs'] != 0 or
            b['groups']['bar'] != names or b['groups']['cabin'] != roof or
            b['rigDigest'] != trace['rigDigest'] or not np.isclose(b['kg'], mass.sum(), rtol=0, atol=1e-5)):
        raise ValueError('Mismatched fitted trial')
    # This requires every short-run state, mask and driver input to agree
    # with its counterpart in the withdrawal through the end of the survey.
    ms, survey, digest = runpy.run_path(str(HERE / 'offset_wheels.py'))['contact_survey'](
        short, trace, len(ids))
    last_trial = len(json.loads((short / 'offset.nodes.json').read_bytes())['data']) - 1
    if (digest != b['nodesHash'] or not np.isfinite(survey).all() or
            last_trial * 2000 < (b['zero'] + 600) * 60):
        raise ValueError('Need a matching survey through +300 ms')
    roof_ids = [ids.index(n) for n in roof]
    bar = [ids.index(n) for n in names]
    report = dict(striker_spawn_yaw_deg=launch_yaw(ref, spawn, roof_ids),
                  rig=trace['rigDigest'], nodesHash=hashlib.sha256(raw).hexdigest(),
                  surveyNodesHash=digest, approach_kmh=b['approachKmh'], overlap=b['coverOverlap'],
                  mass_kg=b['kg'], cabin=roof, power_start_s=data[power]['t'], final_s=data[-1]['t'],
                  signed_work_to_300ms_kj={key: round(sum(c['series'][key][-1] for c in b['cars']), 5)
                                           for key in ('pairWorkKj', 'workKj')}, cars={})
    for k, role in enumerate(('A', 'B')):
        loose = exclusions(ids, roof, mass, data, k)
        snaps = [LOADS['snapshot'](r['cars'][k]) for r in data]
        if any(not np.array_equal(mass, m) for _, m in snaps):
            raise ValueError('Mass changed')
        poses = np.stack([p for p, _ in snaps])
        # Verify the earlier budget in its original striker spawn coordinates.
        # Then measure along the vehicle's true forward axis as in offset_rebound.
        check = LOADS['setback'](spawn, survey[:, k], roof_ids, bar)
        end = LOADS['setback'](spawn, poses[[last_trial]], roof_ids, bar)[0]
        series = b['cars'][k]['series']
        if (not np.allclose(end, b['cars'][k]['finalBarMm'], atol=.00001, rtol=0) or
                not np.array_equal(series['sinceKickMs'], ms) or
                not np.allclose(check.max(axis=1), series['barMm'], atol=.00001, rtol=0)):
            raise ValueError('Stale impact or invalid drive data')
        impact = LOADS['setback'](ref, survey[:, k], roof_ids, bar)
        drive_mm = LOADS['setback'](ref, poses, roof_ids, bar)
        car = profile(names, [rest[n][0] for n in names], loose, ms, impact, drive_mm[power], drive_mm[-1])
        # Check how much the final maximum depends on any single cabin anchor.
        retained = [ids.index(p['node']) for p in car['retained']]
        if retained:
            checks = [LOADS['setback'](ref, poses[-1:], roof_ids[:i]+roof_ids[i+1:], retained).max()
                      for i in range(len(roof_ids))]
            car['leave_one_out_max_mm'] = [round(min(checks), 2), round(max(checks), 2)]
        report['cars'][role] = car
        if api:
            ref_info = runpy.run_path(str(HERE / 'offset_profile.py'))['reference'](api, k+1)
            row, = json.loads((api / f'vehicle-detail-info-{k+1}.json').read_bytes())['results']
            measured = STATIONS['reinforcement'](ids, ref, poses[-1], roof, [dict(nodes=loose)], row)
            car['survey'] = dict(source=ref_info['source'], sha256=ref_info['sha256'],
                                 mass_kg=ref_info['test_mass_kg'], cmm_mm=measured['survey_mm'])
    return report


def publish(report, short, long, dest):
    """Keep old image URLs valid for open tabs through a rebuild."""
    viewer = runpy.run_path(str(HERE / 'offset_trials.py'))
    trial, _ = viewer['verify'](short)
    if (trial['nodesHash'] != report['surveyNodesHash'] or
            hashlib.sha256((long / 'offset.nodes.json').read_bytes()).hexdigest() != report['nodesHash']):
        raise ValueError('Recording changed since inspection')
    dest.mkdir(parents=True, exist_ok=True)
    photos = {}
    for shot in trial['shots']:
        ms = shot['ms']
        if ms in (64, 170, 300):
            photos[str(ms)] = viewer['publish_photo'](
                dest, short / 'film' / f'009-{ms}.jpg', shot['views']['009'])
    inspection = json.loads((long / 'offset.inspection.json').read_bytes())
    for i, role in enumerate(('A', 'B')):
        name = f'offset-car{i+1}-front.jpg'
        camera, = [v for v in inspection if v['image'] == name]
        if (camera['index'] != i or camera['t'] != report['final_s'] or
                not camera['paused'] or not camera['ready']):
            raise ValueError('Wrong vehicle or pose in inspection')
        source = long / name
        photos[role] = viewer['publish_photo'](dest, source, hashlib.sha256(source.read_bytes()).hexdigest())
    record = json.dumps(dict(photos=photos, **report), allow_nan=False).replace('<', r'\u003c')
    page = (HERE / 'offset_residual.html').read_text().replace('__RECORD__', record)
    viewer['atomic_write'](dest / 'index.html', page.encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('rig', 'short', 'long', '--api', '--publish'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report = audit(args.rig, args.short, args.long, args.api)
    if args.publish:
        publish(report, args.short, args.long, args.publish)
    print(json.dumps(report, allow_nan=False, indent=2))
