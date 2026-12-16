"""Screen matched, guarded compact_hood CPU histories against the same launch.

    python3 -I offset_compact_work.py BASE.log [TRIAL.log ...] --json report.json

Values are changes since the first opposed kick, inclusive of motion after
the kick. The whole-run ledger and rim reactions include approach. A broken
internal link can be a follower. Do not count it as a second physical tear.
"""
import argparse
import json
import math
from pathlib import Path
import runpy

guard = runpy.run_path(str(Path(__file__).with_name('offset_rim_guard.py')))
KEYS = ['continuous', 'ordinary', 'self', 'beam_loss', 'mechanical_change']


def check_end(end, energy):
    work = energy['work_j']
    targets = [work['continuous'], work['pair_normal'] + work['pair_friction'],
               work['self'], energy['beam_dissipation_j'], energy['net_mechanical_change_j']]
    if not abs(work['unassigned']) < .1:
        raise ValueError('Unassigned kinetic work')
    for k, v in zip(KEYS, targets):
        if not abs(end[k] - v) < .01:
            raise ValueError('Disagreement between final and cumulative ' + k)


def history(path):
    run = guard['parse'](path, True)
    rows = [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith('{') and '"motion_mm"' in line]
    if len(rows) < 1202:
        raise ValueError('Need a full 300 ms of paired samples')
    check_end(rows[-2]['pair_ledger_j'], run['energy'])
    start = rows[0]['pair_ledger_j']
    trace = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        vals = [a['pair_ledger_j'][key] - start[key] for key in KEYS]
        if 'pair_ledger_j' in b or not all(map(math.isfinite, vals)):
            raise ValueError('Expected one finite ledger per step')
        cars = []
        for j, row in enumerate((a,b)):
            delta = guard['motion'](row['motion_mm'], rows[j]['motion_mm'])
            bar = row['motion_mm']['bpbeam_f0l'][0] - rows[j]['motion_mm']['bpbeam_f0l'][0]
            counts = {k:len(row['broken_internal'][k]) for k in ['cover','hood']}
            cars.append(dict(track_mm=row['total_mass_travel_mm'],
                delta_p_ns=row['track_momentum_ns']-rows[j]['track_momentum_ns'],
                centre_mm=delta[0], outer_mm=delta[1], rise_mm=delta[2], bar_mm=bar,
                broken_links=counts, clips=row['released_clips'], hardware=row['released_hood_hardware']))
        trace.append(dict(ms=a['ms'], cars=cars, work_j=dict(zip(KEYS, vals))))
    return dict(header=run['header'], log=run['log'], sha256=run['sha256'],
                energy=run['energy'], rims=run['rims'], trace=trace)


def compare(runs):
    if not runs[0]['energy']['recorded_baseline_only']:
        raise ValueError('Start with the baseline recording')
    for run in runs:
        if run['header'] != runs[0]['header'] or len(run['trace']) != len(runs[0]['trace']):
            raise ValueError('Different launch or duration')
    return runs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+')
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    runs = compare([history(f) for f in args.logs])
    args.json.write_text(json.dumps(runs, allow_nan=False))
    for run in runs:
        print(run['log'], '· CPU · A/B')
        for row in run['trace']:
            if row['ms'] not in [20,42,64,94,134,300]:
                continue
            pair = lambda key: '/'.join(str(round(c[key])) for c in row['cars'])
            w = row['work_j']
            print(f"{row['ms']:5.1f} ms   Δp {pair('delta_p_ns')} N·s   hood {pair('centre_mm')} mm"
                  f"   bar {pair('bar_mm')} mm   ordinary / continuous {w['ordinary']/1000:.2f}"
                  f" / {w['continuous']/1000:.2f} kJ")
