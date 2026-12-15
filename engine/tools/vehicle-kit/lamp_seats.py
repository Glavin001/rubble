"""Trace each front lamp bond from the fitted interface to both physical anchors.

Run on an audited midsize with independent lamp tabs. Distances are to
exported spring ends, not an estimate of gap after impact. The coarse
two-radius allowance for a support can still put the grip a full patch
away. Use --local for a one-radius screen on each end. For paired
grips use --paired to require distinct anchors, pitch and finite travel.
"""
import argparse
import json
import math
from pathlib import Path

REACH = 0.15  # lint::HARDWARE_REACH


def trace(points, sites, links, lamp, cover, *, paired=False):
    if len(points) != 4 or len(sites) != len(points) or len(links) != len(points):
        raise ValueError("Need four independent source and physical sites per fitted lamp")
    report = []
    used = set()
    for point in points:
        if len(point) != 3 or not all(map(math.isfinite, point)):
            raise ValueError("Invalid lamp seat")
        matches = [s['name'] for s in sites if math.dist(s['at'], point) < 1.e-6
                   and math.dist(s['to_at'], point) < 1.e-6]
        if len(matches) != 1 or matches[0] in used:
            raise ValueError(f"Missing or ambiguous reduction site at {point}")
        key = matches[0]
        used.add(key)
        pairs = [(a, b, s) for a, b, s in links if s['breakGroup'] == key]
        if len(pairs) != 1:
            raise ValueError(f"Expected a single independent tab at {key}")
        a, b, spec = pairs[0]
        if (a not in lamp or b not in cover or spec['beamType'] != '|NORMAL'
                or spec.get('breakGroupType', 0) or not spec.get('rubbleBreakAtExpansion')
                or not 0 < float(spec['beamDeform']) <= float(spec['beamStrength']) < math.inf):
            raise ValueError(f"{key} needs an active, breakable lamp-to-cover tie")
        for prior in report:
            if (a, b) == tuple(prior['anchors']):
                raise ValueError(f"{key} duplicates an occupied pair")
            if paired and (a in prior['anchors'] or b in prior['anchors']):
                raise ValueError(f"{key} shares an anchor with {prior['site']}")
            if paired and math.dist(prior['seatM'], point) <= .120:
                raise ValueError(f"{key} inside the 120 mm site clustering radius")
        da, db = math.dist(lamp[a], point), math.dist(cover[b], point)
        length = math.dist(lamp[a], cover[b])
        if not (da <= 2 * REACH and db <= 2 * REACH and .120 <= length <= 2 * REACH):
            raise ValueError(f"{key} outside the physical attachment envelope")
        travel = length * float(spec.get('deformLimitExpansion', 0))
        if paired and not (max(da, db) <= REACH and 0 < travel < math.inf):
            raise ValueError(f"{key} requires local grips and finite plastic travel")
        # Rest distance from the joint to the segment actually carrying its load.
        along = min(length, max(0., (da*da + length*length - db*db) / (2*length)))
        closest = [x + (y-x)*along/length for x, y in zip(lamp[a], cover[b])]
        report.append(dict(site=key, anchors=[a,b], seatM=point,
                           lampMm=round(1000*da, 2), coverMm=round(1000*db, 2),
                           armMm=round(1000*length, 2), travelMm=round(1000*travel, 3),
                           axisMissMm=round(1000*math.dist(point, closest), 2),
                           local=max(da, db) <= REACH))
    return report


def audit(rig, *, paired=False):
    read = lambda p: json.loads((rig / p).read_bytes())
    source = read('audit/model.json')
    parts = {p['id']:p['name'] for p in source['parts']}
    model = read('audit/reduce_report.json')
    groups = [g['name'] for g in model['groups']]
    doc = {k: v for f in read('files.json') if f.endswith('.jbeam') for k, v in read(f).items()}

    def nodes(part):
        return {n:[x,z,-y] for n,x,y,z,*_ in doc['kit_midsize_'+part]['nodes'][1:]}
    cover = nodes('bumper_F')
    rows = []
    for owner in ('headlamp_l','headlamp_r'):
        joins = [x for x in source['joins'] if x['kind']=='tied_contact'
                 and {parts[x['a']],parts[x['b']]}=={owner,'bumper_cover_front_c'}]
        if len(joins) != 1 or joins[0]['count'] != 4:
            raise ValueError(f"Expected a four-point source interface for {owner}")
        sites = [s for s in model['sites'] if s['kind']=='bond' and groups[s['g']]==owner
                 and groups[s['to']]=='bumper_F']
        links = [row for row in doc['kit_midsize_'+owner]['beams'][1:]
                 if row[1] in cover and row[2]['beamType']=='|NORMAL']
        rows.extend(trace(joins[0]['points_m'], sites, links, nodes(owner), cover, paired=paired))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--paired', action='store_true')
    args = parser.parse_args()
    rows = audit(args.rig, paired=args.paired)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    for row in rows:
        print(row['site'], *row['anchors'], row['lampMm'], row['coverMm'], 'mm',
              'local' if row['local'] else 'outside one patch')
    if args.local and not all(row['local'] for row in rows):
        raise SystemExit('Lamp or cover anchor exceeds one 150 mm patch radius')
