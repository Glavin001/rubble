"""Preflight the exported kit against the two 7371 loads before a simulation.

    python3 -I tools/vehicle-kit/impact/detail/offset_load_fit.py RIG API [--require-fit]

Use an audited kit export and offset_profile.py's vehicle-detail-info-{1,2}.json.
Run offset_loading.py separately to verify the actual launch. No changes to the rig.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
LOADING = runpy.run_path(str(HERE / 'offset_loading.py'))
P = LOADING['PROFILE']
rims = runpy.run_path(str(HERE / 'offset_rims.py'))['rims']


def envelope(state, target, low, high):
    """Nonnegative additions between two stations. Moments in kg mm about the front axle."""
    m, x, base = (state[k] for k in ('mass_kg', 'cg_aft_mm', 'wheelbase_mm'))
    total, goal = target['test_mass_kg'], target['cg_aft_mm']
    if (not all(map(math.isfinite, (m, x, base, total, goal, low, high)))
            or not (m > 0 and total > 0 and 0 < x < base and 0 < goal < base and low <= high)):
        raise ValueError('Invalid mass, CG, wheelbase or station interval')

    # At any total mass, an exact CG requires added moment about the desired
    # CG to cancel the existing one. Positive leverage points towards the goal.
    error = m * (goal - x)
    near, far = (low-goal, high-goal) if error >= 0 else (goal-high, goal-low)
    minimum = maximum = None
    if error == 0:
        minimum = m
        if not low <= goal <= high:
            maximum = m
    elif far > 0:
        minimum = m + abs(error) / far
        if near > 0:
            maximum = m + abs(error) / near
    result = dict(stations_aft_mm=[round(low, 2), round(high, 2)],
                  total_kg_at_goal_cg=None if minimum is None else
                  [round(minimum, 3), round(maximum, 3) if maximum is not None else None],
                  attainable=False, at_test_mass=None)
    added = total - m
    if added < 0:
        return result
    moments = [m*x + added*a for a in (low, high)]
    gap = max(0., moments[0] - total*goal, total*goal - moments[1])
    result['attainable'] = gap < 1e-8
    # A CG outside the supports would require a tensile road reaction.
    moments = [max(0., moments[0]), min(total*base, moments[1])]
    if moments[0] > moments[1]:
        return result
    result['at_test_mass'] = dict(
        cg_aft_mm=[round(v/total, 2) for v in moments],
        rear_kg=[round(v/base, 2) for v in moments],
        front_kg=[round(total-v/base, 2) for v in reversed(moments)],
        residual_moment_kg_m=round(gap/1000, 3))
    return result


def wheel_geometry(model, points, wheels):
    """JBeam writes four decimal places in metres. Check both ends of each axle."""
    errors = {}
    for name, pair, *_ in wheels:
        axle = model['axles'][int(name[0] == 'R')]
        side = int(name[1] == 'R')
        expected = np.array(axle['wheel_centres_m'][side])
        measured = points[pair].mean(0)
        error = np.abs(measured - expected) * 1000
        if (not np.isfinite(error).all() or max(error) > .05001
                or abs(measured[2] - axle['z_m']) > .00005001
                or abs(measured[0]*(1-2*side)*2 - axle['track_m']) > .00010001):
            raise ValueError(f'Exported {name} hub does not match model wheel station')
        errors[name] = round(float(max(error)), 5)
    return errors


def read_kit(rig):
    def read(name):
        return json.loads((rig/name).read_bytes())

    model = read('audit/model.json')
    kit = P['assembly'](model)
    report = read('audit/reduce_report.json')
    P['running_gear'](report)
    if (report['failed'] or report['waived']
            or not math.isclose(report['mass']['summary_kg'], kit['mass_kg'], abs_tol=.0001)):
        raise ValueError('Expected matching kit and clean unwaived audit')
    files = sorted(p for p in read('files.json') if p.endswith('.jbeam'))
    doc = {k: v for path in files for k, v in read(path).items()}
    parts = {n: doc[n] for _, n, *_ in doc['kit_midsize']['slots'][1:]}
    rows = [row for part in parts.values() for row in part['nodes'][1:]]
    ids = [row[0] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate node IDs')
    xyz = np.array([[x, z, -y] for _, x, y, z, *_ in rows])
    mass = np.array([P['numeric'](row[-1]['nodeWeight']) for row in rows])
    wheels = list(rims(parts, ids))
    # Same split as engine-softbody/src/explicit_beams.rs.
    # Generated FE kits write individual wheel masses on the rows. Represent
    # each at the axle midpoint for static longitudinal moments only.
    tyres = {row[0]: P['numeric'](row[-1]['raycastWheelMass']) for part in parts.values()
             for row in part.get('pressureWheels', [])[1:] if isinstance(row, list)}
    for name, pair, *_ in wheels:
        mass[pair] += tyres[name] / 2
    state = LOADING['launch'](xyz, mass, wheels)
    state['hub_station_max_error_mm'] = wheel_geometry(model, xyz, wheels)
    state['source_sha256'] = {p: hashlib.sha256((rig/p).read_bytes()).hexdigest()
                              for p in files + ['audit/model.json', 'audit/reduce_report.json']}
    # Use the existing rear payload locations for a second sensitivity, never
    # as proof of capacity. Ignore sub-gram FE rounding residue.
    rail = [1000*(model['axles'][0]['z_m'] - p['centroid_m'][2]) for p in model['parts']
            if p['name'].startswith('rear_rail_') and p.get('added_mass_kg', 0) > .001]
    return kit, state, rail


def compare(kit, state, rail, ref):
    limits = (-kit['nose_mm'], kit['wheelbase_mm'] + kit['tail_mm'])
    body = envelope(state, ref, *limits)
    total, goal = ref['test_mass_kg'], ref['cg_aft_mm']
    nominal = P['NOMINAL']['wheelbase_mm']
    base = state['wheelbase_mm']
    stations = {}
    for station, group in [('engine', 'lump_powertrain'), ('firewall', 'firewall_c')]:
        test = (ref['landmarks'][station] or {}).get('tip_to_pre_mm')
        proxy = kit['regions'][group]['tip_to_front_mm']
        stations[station] = dict(test_mm=test, kit_mm=proxy, proxy=group,
                                 difference_mm=None if test is None else round(proxy-test, 2))
    rear_span = envelope(state, ref, min(rail), max(rail)) if rail else None
    if total < state['mass_kg']:
        action = 'Overweight. Verify the base vehicle and existing occupant and payload inventory.'
    elif not body['attainable']:
        action = 'Verify CG datum and reconstruct role-specific loading before changing structural properties.'
    elif rear_span and rear_span['attainable']:
        action = 'Rear station span admits this centroid. Verify actual payload locations and capacity.'
    else:
        action = 'Check measured cargo and seat stations. Body bounds alone do not establish feasibility.'
    return dict(source=ref['source'], sha256=ref['sha256'], target_kg=total, target_cg_aft_mm=goal,
                test_axles_nominal=P['axle_loads'](total, goal, nominal),
                at_test_cg_on_kit=P['axle_loads'](total, goal, base),
                kit_cg_for_nominal_split_mm=round(goal*base/nominal, 2),
                nose_stations=stations, payload=P['payload'](kit | state, ref),
                body=body, between_axles=envelope(state, ref, 0, base),
                rear_payload_span=rear_span,
                next_check=action)


def check(rig, api):
    kit, state, rail = read_kit(rig)
    cars = {role: compare(kit, state, rail, P['reference'](api, i))
            for i, role in enumerate('AB', 1)}
    return dict(export=state, cars=cars, nominal_source=P['NOMINAL']['brochure'],
                wheelbase_minus_nominal_mm=round(state['wheelbase_mm']-P['NOMINAL']['wheelbase_mm'], 3),
                both_within_body_bounds=all(c['body']['attainable'] for c in cars.values()),
                scope='Independent static additions per role. Axle reactions in kg equivalent. '
                      'Wheelbase reference is nominal. Kit nose stations are source box proxies. '
                      'A null mass interval means unreachable, a null upper end means unbounded. '
                      'Rear stations are existing part centroids. No capacity, inertia or launch certification.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('api', type=Path)
    parser.add_argument('--require-fit', action='store_true', help='Require both mass/CG pairs inside body limits')
    args = parser.parse_args()
    result = check(args.rig, args.api)
    print(json.dumps(result, allow_nan=False, indent=2))
    if args.require_fit and not result['both_within_body_bounds']:
        raise SystemExit('Cannot match both 7371 mass/CG pairs by adding load inside the vehicle.')
