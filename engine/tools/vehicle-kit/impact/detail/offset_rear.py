"""Check FE_LOCAL_REAR_FLANGES against its exact fitted compact control.

python3 offset_rear.py out/rail/compact/wing3 out/rail/compact/rear2

Only the nose bypass ties may disappear. Compare actual emitted axial
ratings, not nominal design values. No allowance for changed stops.
"""
import argparse
import json
import math
from pathlib import Path
import runpy

rig_files = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'audit.py'))['rig_files']
SITES = {'bumper_beam_F_bolt_1': 'r', 'bumper_beam_F_bolt_2': 'l'}
RATINGS = ('beamDeform', 'beamStrength')


def active(doc):
    nodes, links = {}, {}
    for _, key, *_ in doc['kit_midsize']['slots'][1:]:
        for name, x, y, z, _ in doc[key]['nodes'][1:]:
            if name in nodes:
                raise ValueError(f'Duplicate node {name}')
            nodes[name] = (x, y, z)
        for a, b, spec in doc[key]['beams'][1:]:
            if (a, b) in links or (b, a) in links:
                raise ValueError(f'Duplicate link {a} {b}')
            links[a, b] = spec
    return nodes, links


def axial(nodes, links, group, field):
    load = uncertainty = 0.
    for (a, b), spec in links.items():
        if spec['breakGroup'] != group:
            continue
        value = spec[field]
        if spec['beamType'] != '|NORMAL' or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Expected a rated normal link at {group}')
        # JBeam Y is longitudinal. Export writes four significant digits.
        c = abs(nodes[b][1] - nodes[a][1]) / math.dist(nodes[a], nodes[b])
        load += c * value
        uncertainty += c * .5 * 10 ** (math.floor(math.log10(value)) - 3)
    return load, uncertainty


def check(base, trial):
    nodes, old = active(base)
    positions, new = active(trial)
    if nodes != positions:
        raise ValueError('Node layout changed')

    def fixed(doc):
        return {key: {k: v for k, v in p.items() if k != 'beams'} for key, p in doc.items()}

    issues, ratings = [], {}
    if fixed(base) != fixed(trial):
        issues.append('Non-beam JBeam properties changed')
    stops = {k for k, s in old.items() if s['beamType'] == '|SUPPORT'}
    trial_stops = {k for k, s in new.items() if s['beamType'] == '|SUPPORT'}
    changed_stops = [k for k in sorted(stops | trial_stops) if old.get(k) != new.get(k)]
    if not stops or changed_stops:
        issues.append('Missing or changed stops')
    removed = old.keys() - new.keys()
    for group, side in SITES.items():
        expected = {k for k, s in old.items()
                    if s['breakGroup'] == group and k[0] == 'bpbeam_f0' + side}
        if not expected or not expected <= removed:
            issues.append(f'{group} missing baseline or retained nose links')
        removed -= expected
        ratings[group] = {}
        for field in RATINGS:
            a, ea = axial(nodes, old, group, field)
            b, eb = axial(nodes, new, group, field)
            if abs(a-b) > ea+eb:
                issues.append(f'{group} axial {field} differs beyond export precision')
            ratings[group][field] = dict(before_N=round(a, 2), after_N=round(b, 2),
                                          rounding_N=round(ea+eb, 2))
    if removed or new.keys() - old.keys():
        issues.append('Unrelated removals or new links')
    changed = []
    for k, spec in new.items():
        if k not in old or old[k] == spec:
            continue
        keys = {x for x in old[k].keys() | spec.keys() if old[k].get(x) != spec.get(x)}
        side = SITES.get(spec['breakGroup'])
        if side and k[0] == 'bpbeam_f1' + side:
            keys.difference_update(RATINGS)
        if keys:
            changed.append([*k, sorted(keys)])
    if changed:
        issues.append('Other link properties changed')
    return dict(passed=not issues, issues=issues, ratings=ratings, stops=len(stops),
                changed_stops=changed_stops, removed=sorted(old.keys()-new.keys()),
                other_changes=changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    result = check(rig_files(args.baseline), rig_files(args.trial))
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result['passed']))
