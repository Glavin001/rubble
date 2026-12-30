"""Compare CPU compact_hood contact settings, preserving failed controls.

Run compact_hood alone with KIT_PAIR_HISTORY=1 and optional DAT_ZONE_WHY=1
(process-wide counters). Keep the same executable, launch, rig and road
settings. The log header identifies the recorded rig, not the binary.

python3 -I tools/vehicle-kit/impact/detail/offset_convergence.py \
  out/upper/cpu-cc{8,32,Rows}.log [--json] [--strict]
"""
import argparse
import json
import math
from pathlib import Path
import re

NOTES = [
    'Counts include the first opposed kick through the indicated step, both cars and self contact. Visits repeat.',
    'Signed ordinary (pair normal + friction) and continuous work accumulate from launch. Delta is their sum minus the first run at equal time.',
    'Zone losses are positive local KE drops, truncated to mJ per application, possibly including road. Never add them to signed work.',
    'A and B use all node masses including fragments, world +Z travel since kick and signed track momentum.',
]
COUNTS = ('rigid_zones', 'relisted_zones', 'zone_node_visits', 'unresolved', 'rounds', 'hits', 'relists')
WHY = ('first_round_zones', 'one_pair', 'with_self', 'opposed', 'loss_le4_mj', 'loss_gt4_mj')


def checkpoint(rows, i):
    a, b = rows[2*i:2*i+2]
    contacts = [r['pair_contact'] for r in rows[:2*i+1:2]]
    counts = {k: sum(c[k] for c in contacts) for k in COUNTS}
    counts.update(steps=i+1, rigid_steps=sum(c['rigid_zones'] > 0 for c in contacts))
    bins = [c.get('zone_why') for c in contacts]
    why = {k: sum(w[k] for w in bins) for k in WHY} if all(bins) else None
    # This ledger is cumulative and shared, even at t=0.
    work = dict(a['pair_ledger_j'])
    work['ordinary_plus_continuous'] = work['ordinary'] + work['continuous']
    cars = {role: dict(travel_mm=r['total_mass_travel_mm'], momentum_ns=r['track_momentum_ns'])
            for role, r in zip('AB', (a, b))}
    return dict(ms=a['ms'], counts=counts, zone_why=why, work_j=work, **cars)


def read(path):
    rows = []
    rims = []
    launch = summary = energy = result = None
    for line in path.read_text().splitlines():
        if m := re.fullmatch(r'"([a-f0-9]{64})"  "([^"]+)"', line):
            if launch:
                raise ValueError('multiple launches')
            launch = m.groups()
        elif m := re.fullmatch(r'test setback::compact::compact_hood \.\.\. (ok|FAILED)', line):
            result = m[1]
        elif line.startswith('rim '):
            rims.append('ground Some(' in line)
        elif line.startswith('{'):
            row = json.loads(line)
            if 'car' in row:
                step, car = divmod(len(rows), 2)
                if (row['half_steps'], row['car'], row['ms']) != (step, car, step/2):
                    raise ValueError('missing or reordered half-step, enable KIT_PAIR_HISTORY=1')
                rows.append(row)
            elif 'initial_ke_j' in row and summary is None:
                summary = row
            elif 'contact_since_kick' in row and energy is None:
                energy = row
            else:
                raise ValueError('unexpected JSON, use compact_hood alone')
    if not (launch and summary and energy and result and len(rows) >= 602 and len(rows)%2 == 0):
        raise ValueError(f'incomplete history or verdict ({result})')
    config = energy['contact_config']
    if any(r['pair_contact']['config'] != config for r in rows[::2]):
        raise ValueError('contact settings changed within run')
    points = [checkpoint(rows, i) for i in (84, 188, len(rows)//2-1)]
    end = points[-1]
    if any(end['counts'][k] != v for k, v in energy['contact_since_kick'].items() if k in end['counts']):
        raise ValueError('contact counts disagree with summary')
    work = energy['work_j']
    if not (math.isclose(end['work_j']['continuous'], work['continuous'], abs_tol=.01)
            and math.isclose(end['work_j']['ordinary'], work['pair_normal'] + work['pair_friction'], abs_tol=.01)):
        raise ValueError('signed work disagrees with summary')
    failures = [r['ms'] for r in rows[::2] if r['pair_contact']['unresolved']]
    unresolved, crossings = summary['unresolved'], summary['peak_sampled_crossings']
    passed = result == 'ok' and not (unresolved or crossings or failures)
    fixture = dict(launch=launch, initial_ke_j=summary['initial_ke_j'], trial=energy['trial'],
                   rim_ground=rims, recorded_baseline_only=energy['recorded_baseline_only'],
                   ground_guard=config['ground_guard'], self_contact=config['self_contact'],
                   steps=summary['steps'], end_phase=summary['end_phase'])
    return dict(path=str(path), passed=passed, verdict=result, fixture=fixture, config=config,
                unresolved=unresolved, unresolved_ms=failures, peak_crossings=crossings, points=points)


def compare(paths):
    runs = [read(path) for path in paths]
    base = runs[0]
    for run in runs:
        if run['fixture'] != base['fixture']:
            raise ValueError(f"{run['path']} does not match the control fixture")
        for point, ref in zip(run['points'], base['points']):
            if point['ms'] == ref['ms']:
                key = 'ordinary_plus_continuous'
                point['delta_work_j'] = point['work_j'][key] - ref['work_j'][key]
            else:
                point['delta_work_j'] = None
    return dict(notes=NOTES, runs=runs)


def table(report):
    for r in report['runs']:
        c = r['config']
        print(r['path'], c['response'], c['ccd_rounds'], c['requested'], 'PASS' if r['passed'] else 'FAIL',
              'peak crossings', r['peak_crossings'], 'unresolved', r['unresolved'], r['unresolved_ms'])
        print('   ms   rigid/steps   zones   visits   loss≤4/>4 kJ   ordinary continuous   sum    Δ kJ   Δmech kJ    A mm / N·s    B mm / N·s')
        for p in r['points']:
            n, w, z = p['counts'], p['work_j'], p['zone_why']
            loss = f"{z['loss_le4_mj']/1e6:.2f}/{z['loss_gt4_mj']/1e6:.2f}" if z else '—'
            delta = '—' if p['delta_work_j'] is None else f"{p['delta_work_j']/1000:+.2f}"
            cars = ' '.join(f"{p[k]['travel_mm']:6.0f}/{p[k]['momentum_ns']:6.0f}" for k in 'AB')
            print(f"{p['ms']:5g} {n['rigid_steps']:7}/{n['steps']:<5} {n['rigid_zones']:6} "
                  f"{n['zone_node_visits']:8} {loss:>13} {w['ordinary']/1000:+10.2f} "
                  f"{w['continuous']/1000:+9.2f} {w['ordinary_plus_continuous']/1000:+7.2f} "
                  f"{delta:>7} {w['mechanical_change']/1000:+10.2f} {cars}")
    print(*report['notes'], sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path, help='control first')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--strict', action='store_true', help='exit 1 after reporting failed controls')
    args = parser.parse_args()
    report = compare(args.logs)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        table(report)
    if args.strict and any(not run['passed'] for run in report['runs']):
        raise SystemExit(1)
