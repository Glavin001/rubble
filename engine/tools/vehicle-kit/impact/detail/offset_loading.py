"""Check both loaded cars against the two 7371 records. Read only.

From engine/, using the API files described in offset_profile.py, e.g.

    python3 -I tools/vehicle-kit/impact/detail/offset_loading.py "$rig" "$run" "$api" --trial

Use --compact for the fitted export. Omit --trial for full movies. The
optional --require-load-match fails when the masses or longitudinal CG
stations differ at the precision of the test records. No change to the
physics, trace, film budget or other authoring gates.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

PROFILE = runpy.run_path(str(Path(__file__).with_name('offset_profile.py')))


def launch(points, mass, wheels):
    """Use the actual loaded nodes and two-node hub centres, including tyres.

    Project onto the horizontal rear-to-front axis. World Z alone does
    not give the target's wheelbase or load split at an oblique launch.
    """
    if (mass.ndim != 1 or points.shape != (mass.size, 3)
            or not np.isfinite(points).all() or not np.isfinite(mass).all()
            or not (mass > 0).all()):
        raise ValueError('Need finite positions and positive loaded masses')
    pairs = {key: pair for key, pair, *_ in wheels}
    if (len(wheels) != 4 or set(pairs) != {'FL', 'FR', 'RL', 'RR'}
            or any(len(pair) != 2 for pair in pairs.values())
            or len({index for pair in pairs.values() for index in pair if 0 <= index < len(points)}) != 8):
        raise ValueError('Need four distinct two-node wheel hubs')
    hubs = {name: points[pair].mean(0) for name, pair in pairs.items()}
    front = (hubs['FL'] + hubs['FR']) * .5
    rear = (hubs['RL'] + hubs['RR']) * .5
    forward = front - rear
    forward[1] = 0.
    span = np.linalg.norm(forward)
    if not span > 0:
        raise ValueError('Collapsed wheelbase')
    centre = np.average(points, weights=mass, axis=0)
    aft = float((front - centre) @ (forward / span) * 1000)
    kg = float(mass.sum())
    return dict(mass_kg=round(kg, 4), cg_aft_mm=round(aft, 3),
                cg_height_mm=round(float(centre[1]) * 1000, 3),
                **PROFILE['axle_loads'](kg, aft, round(float(span) * 1000, 3)))


def compare(car, ref):
    state = car['launchLoads']
    expected = dict(mass_kg=ref['test_mass_kg'], cg_aft_mm=ref['cg_aft_mm'],
                    **PROFILE['axle_loads'](ref['test_mass_kg'], ref['cg_aft_mm'],
                                           PROFILE['NOMINAL']['wheelbase_mm']))
    diff = {k: round(state[k] - expected[k], 4) for k in expected}
    series = car['series']
    samples = {}
    for ms in (0, 20, 42, 64, 94, 134, 145, 170):
        j = series['sinceKickMs'].index(ms)
        # Mounted at the reference's longitudinal coordinate, retaining
        # the simulated CG height and lateral position. No body rescaling.
        delta = -diff['cg_aft_mm'] * series['aftLever'][j]
        mounted = 1000 * series['mountedM'][j]
        samples[ms] = dict(atSimCgMm=round(mounted, 2), atTestStationMm=round(mounted + delta, 2),
                           longitudinalShiftMm=round(delta, 2),
                           upOneMetreShiftMm=round(1000 * series['upLever'][j], 2))
    return dict(source=ref['source'], sha256=ref['sha256'], measured=state, test=expected,
                simulationMinusTest=diff, mountedTravel=samples,
                loadMismatch=[k for k in ('mass_kg', 'cg_aft_mm') if abs(diff[k]) >= .5])


def check(data, folder):
    if len(data['cars']) != 2:
        raise ValueError('Need both cars')
    cars = {role: compare(car, PROFILE['reference'](folder, i))
            for i, (role, car) in enumerate(zip('AB', data['cars']), 1)}
    return dict(rigDigest=data['rigDigest'], nodesHash=data['nodesHash'], cars=cars,
                loadMatch=all(not car['loadMismatch'] for car in cars.values()),
                scope='Load match checks published kg and longitudinal CG mm only. '
                      'Reference wheelbase is nominal and axle reactions are static estimates. '
                      'Mounted travel is a sensitivity to changing measurement location only. '
                      'It does not simulate redistributing payload or matching sensor height.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('rig', 'run', 'api'):
        parser.add_argument(field, type=Path)
    for field in ('trial', 'compact', 'require-load-match'):
        parser.add_argument('--' + field, action='store_true')
    args = parser.parse_args()
    loads = runpy.run_path(str(Path(__file__).with_name('offset_loads.py')))
    result = check(loads['audit'](args.rig, args.run, args.trial, compact=args.compact), args.api)
    print(json.dumps(result, allow_nan=False, indent=2))
    if args.require_load_match and not result['loadMatch']:
        raise SystemExit('7371 mass or CG mismatch. Inspect loadMismatch on both cars.')
