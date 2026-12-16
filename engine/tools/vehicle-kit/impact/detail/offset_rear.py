"""Check FE_LOCAL_REAR_FLANGES against an audited fitted compact control.

python3 tools/vehicle-kit/impact/detail/offset_rear.py out/rail/compact/wing3 out/rail/compact/rear3

Read the physical sites from --audit. Numbering and the order in which a
tie claims an anchor can differ across sides. Check emitted axial capacity
and every fitted spring and stop. This does not measure dynamic release.
"""
import argparse
import json
import math
from pathlib import Path
import runpy

rig_files = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'audit.py'))['rig_files']
RATINGS = ('beamDeform', 'beamStrength')
BAR = 'kit_midsize_bumper_beam_F'
BODY = 'kit_midsize_body'


def active(doc):
    nodes, hosts, links = {}, {}, {}
    for _, key, *_ in doc['kit_midsize']['slots'][1:]:
        for name, x, y, z, _ in doc[key]['nodes'][1:]:
            if name in nodes:
                raise ValueError(f'Duplicate node {name}')
            nodes[name], hosts[name] = (x, y, z), key
        for a, b, spec in doc[key]['beams'][1:]:
            if (a, b) in links or (b, a) in links:
                raise ValueError(f'Duplicate link {a} {b}')
            links[a, b] = spec
    return nodes, hosts, links


def owners(nodes, sites):
    out = {}
    for side in 'lr':
        for end in (0, 1):
            node = f'bpbeam_f{end}{side}'
            x, y, z = nodes[node]
            # JBeam Y is negative forward, FE Z is positive forward.
            names = [s['name'] for s in sites
                     if s['name'].startswith('bumper_beam_F_bolt_')
                     and math.dist((x, z, -y), s['at']) < .06]
            if len(names) != 1 or names[0] in out.values():
                raise ValueError(f'{node} needs one distinct fixing within half a 120 mm chord')
            out[node] = names[0]
    return out


def axial(nodes, links, group, field):
    load = uncertainty = 0.
    for (a, b), spec in links.items():
        if spec['breakGroup'] != group:
            continue
        value = spec[field]
        if (spec['beamType'] != '|NORMAL' or type(value) not in (float, int)
                or not math.isfinite(value) or value <= 0 or spec['beamDeform'] >= spec['beamStrength']):
            raise ValueError(f'Expected a rated normal link at {group}')
        c = abs(nodes[b][1] - nodes[a][1]) / math.dist(nodes[a], nodes[b])
        load += c * value
        # Export writes four significant digits.
        uncertainty += c * .5 * 10 ** (math.floor(math.log10(value)) - 3)
    return load, uncertainty


def inspect(doc, sites):
    nodes, hosts, links = active(doc)
    expected = owners(nodes, sites)
    crossed, permanent, mounts = [], [], {}
    for (a, b), spec in links.items():
        if spec['beamType'] == '|SUPPORT' or (hosts[a] == BAR) == (hosts[b] == BAR):
            continue
        # Every path leaving the reinforcement must cross a breakable
        # boundary. A compression-only stop cannot hold a part in tension.
        force = spec['beamStrength']
        if (type(force) not in (float, int) or not math.isfinite(force)
                or force <= 0 or not spec['breakGroup']):
            permanent.append([a, b])
        n, t = (a, b) if hosts[a] == BAR else (b, a)
        if n in expected and hosts[t] == BODY:
            mounts[a, b] = expected[n]
            if expected[n] != spec['breakGroup']:
                crossed.append([a, b, spec['breakGroup'], expected[n]])
    if set(mounts.values()) != set(expected.values()):
        raise ValueError('Incomplete lower fixing coverage')
    return nodes, links, mounts, dict(owners=expected, crossed=crossed, permanent=permanent)


def check(base, trial, sites):
    nodes, old, mounts, before = inspect(base, sites)
    positions, new, _, after = inspect(trial, sites)
    if nodes != positions or old.keys() != new.keys():
        raise ValueError('Node layout or beam endpoints changed')

    def fixed(doc):
        return {key: {k: v for k, v in p.items() if k != 'beams'} for key, p in doc.items()}

    issues, ratings = [], {}
    if fixed(base) != fixed(trial):
        issues.append('Non-beam JBeam properties changed')
    if not before['crossed'] or after['crossed'] or after['permanent']:
        issues.append('Expected crossed control and a local trial with no permanent path')
    # The emitter sorts rows by break group. The four fixing groups may
    # reorder internally. A secondary effect on other groups fails the gate.
    groups = set(before['owners'].values())
    reordered = [(a, b) for a, b in zip(old, new) if a != b]
    if any(old[a]['breakGroup'] not in groups or new[b]['breakGroup'] not in groups
           for a, b in reordered):
        issues.append('Unexpected reorder outside the four lower fixing groups')
    stops = [k for k, s in old.items() if s['beamType'] == '|SUPPORT']
    if not stops or any(old[k] != new[k] for k in stops):
        issues.append('Missing or changed stops')
    for group in before['owners'].values():
        ratings[group] = {}
        for field in RATINGS:
            a, ea = axial(nodes, old, group, field)
            b, eb = axial(nodes, new, group, field)
            if abs(a-b) > ea+eb:
                issues.append(f'{group} axial {field} differs beyond export precision')
            ratings[group][field] = dict(before_N=round(a, 2), after_N=round(b, 2),
                                          rounding_N=round(ea+eb, 2))
    changed = []
    for k, spec in new.items():
        if old[k] == spec:
            continue
        keys = {x for x in old[k].keys() | spec.keys() if old[k].get(x) != spec.get(x)}
        if k in mounts:
            keys.difference_update((*RATINGS, 'breakGroup'))
        if keys:
            changed.append([*k, sorted(keys)])
    if changed:
        issues.append('Other link properties changed')
    return dict(passed=not issues, issues=issues, ratings=ratings, stops=len(stops),
                links=len(old), reordered_rows=len(reordered), before=before, after=after, other_changes=changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('trial', type=Path, nargs='?', help='omit to inspect control ownership')
    args = parser.parse_args()
    base = rig_files(args.baseline)
    sites = json.loads((args.baseline / 'audit/reduce_report.json').read_text())['sites']
    result = check(base, rig_files(args.trial), sites) if args.trial else inspect(base, sites)[-1]
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result.get('passed', True)))
