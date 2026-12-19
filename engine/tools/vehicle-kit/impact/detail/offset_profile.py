"""Compare NHTSA 7371 with the midsize assembly and an optional fitted small sedan.

From engine/, with local FE summaries, tools/vehicle-kit/recipes/subcompact.json
and a fresh OUT directory. The fitted design REPLACES the factory assembly
through the same generic entry point. Never apply midsize-only edits to it.

    base=https://nrd.api.nhtsa.dot.gov/nhtsa/vehicle/api/v1/vehicle-database-test-results
    curl -fsSL "$base/get-vehicle-detail-info/{1,2}/7371" -o "$OUT/vehicle-detail-info-#1.json"
    python3 -I tools/vehicle-kit/twin_recipe.py tools/vehicle-kit/recipes/subcompact.json "$REF" "$OUT/fit"
    target/fast/examples/gen_summary kit_midsize --out "$OUT/stock"
    target/fast/examples/gen_summary kit_midsize --params "$OUT/fit/design.json" --out "$OUT/small"
    python3 -I tools/vehicle-kit/impact/detail/offset_profile.py "$OUT" "$OUT/stock/model.json" \
        "$OUT/small/model.json" --design "$OUT/fit/design.json" --output "$OUT/profile.json"

This checks source proportions and payload feasibility. It never adjusts
materials, mounts or inertia, and cannot certify a driveable rig. For the
opt-in measured rack, seat, battery bay and rear ridge fits, separately run

    FE_FITTED_CONTACT=1 KIT_FIT_SUMMARY="$(cd "$OUT/small" && pwd)" cargo test --profile fast \
        -p engine-softbody-authoring --lib kit_car::contact_skin::fit -- --include-ignored
    FE_FITTED_CONTACT=1 target/fast/examples/vehicle_gen_rig kit_midsize \
        --params "$OUT/fit/design.json" --audit --out "$OUT/rig"
    python3 -I tools/vehicle-kit/audit.py "$OUT/rig"

The first check covers the source moments before node mass floors and grid
rounding. Require the complete export and final audit before physics trials.

To include the loaded rig, fetch "$base/get-occupant-info/7371" and repeat
offset_profile.py with --rig "$OUT/rig" --occupants "$OUT/occupants.json".
Optionally pass --right-front-kg 75 ONLY after confirming that fitted source
contains this much dummy ballast. For the detailed v2j wall configuration,
combine.key sets DUM_1 and DUM_2. In set-yaris-detailed-v2j.key the dummy
contribution per front seat is 35 kg + four 10 kg contributions. Rear payload
is on the rear rails. Check the fitted source independently before applying
this sensitivity calculation to another design. Source archive
https://media.ccsa.gmu.edu/model/2010-toyota-yaris-detailed-v2j.zip
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

API = 'https://nrd.api.nhtsa.dot.gov/nhtsa/vehicle/api/v1/vehicle-database-test-results'
RECIPE = Path(__file__).resolve().parents[2] / 'recipes/subcompact.json'
# These are nominal *sedan* values. The brochure and overhang table are
# different markets. Never overwrite a measured test dimension with either.
NOMINAL = {
    'brochure': 'https://media.toyota.ca/content/dam/media-toyota/general/specifications/10_Yaris_Spec_e.pdf',
    'overhang_table': 'https://toyota.dreamhosters.com/pages/yaris_sedan/spec.php/1000',
    'length_mm': 4300, 'width_mm': 1690, 'height_mm': 1460, 'wheelbase_mm': 2550,
    'track_front_mm': 1470, 'track_rear_mm': 1460, 'nose_mm': 810, 'tail_mm': 940,
}
# The database has one "pretest" casing and a distinct "postTest" casing.
# These are different stations even where the measurements are similar.
FIELDS = {
    'centerline': 'TotalLengthofVehicleatcenterline',
    'engine': 'RearSurfaceofVehicletoFrontofEngine',
    'firewall': 'RearSurfaceofVehicletoFirewall',
    'steering_column': 'RearSurfaceofVehicletoSteeringColumn',
}
for side in ('Left', 'Right'):
    for key, field in {
        'bumper': f'{side}SideofFrontBumper',
        'apost': f'BottomofApostof{side}Side',
        'firewall': f'Firewall{side}Side',
        'door_upper': f'UpperLeadingEdgeof{side}Door',
        'door_lower': f'LowerLeadingEdgeof{side}Door',
        'door_upper_trailing': f'UpperTrailingEdgeof{side}Door',
        'door_lower_trailing': f'LowerTrailingEdgeof{side}Door',
    }.items():
        FIELDS[f'{key}_{side.lower()}'] = 'RearSurfaceofVehicleto' + field


def mm(m):
    return round(m * 1000, 2)


def numeric(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'expected a positive measurement, got {value}')
    return value


def landmarks(row):
    """Signed rear-datum station changes. Missing and all-zero fields are not measurements."""
    def read(name):
        value = row.get(name)
        return None if value in (None, '') or float(value) == 0 else numeric(value)

    tip = read('pretest' + FIELDS['centerline'])
    result = {}
    for key, field in FIELDS.items():
        before, after = read('pretest' + field), read('postTest' + field)
        if before is None and after is None:
            result[key] = None
            continue
        flags = []
        if before is None or after is None:
            flags.append('missing pre or post station')
        # A detached bumper can project beyond the new nose. A firewall
        # beyond the reported centreline length demands source review.
        if key.startswith('firewall') and after and after > (read('postTest' + FIELDS['centerline']) or math.inf):
            flags.append('post firewall ahead of post centreline tip')
        result[key] = {
            'pre_mm': before, 'post_mm': after,
            'tip_to_pre_mm': tip - before if tip and before else None,
            'setback_mm': before - after if before and after else None,
            'flags': flags,
        }
    return result


def reference(folder, number):
    path = folder / f'vehicle-detail-info-{number}.json'
    row, = json.loads(path.read_bytes())['results']
    if (int(row['vehicleNo']) != number or str(row['modelYear']) != '2010'
            or row['bodyType'] != 'FOUR DOOR SEDAN'
            or float(row['crabbedAngle']) != (0 if number == 1 else 15)
            or float(row['vehicleSpeed']) != (113 if number == 1 else 0)):
        raise ValueError(f'{path} does not match the expected vehicle role in 7371')
    return {
        'source': f'{API}/get-vehicle-detail-info/{number}/7371',
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'length_mm': numeric(row['vehicleLength']),
        'width_mm': numeric(row['vehicleWidth']),
        'test_mass_kg': numeric(row['vehicleTestWeight']),
        'cg_aft_mm': numeric(row['vehiclecenterofGravityDistanceBehindFrontAxle']),
        'max_crush_mm': numeric(row['maximumCrushDistance']),
        'landmarks': landmarks(row),
    }


def region(parts, family, axle, tip):
    matches = [p for p in parts if p['name'] == family or (
        family != 'lump_powertrain' and p['name'].startswith(family + '_'))]
    if not matches:
        raise ValueError(f'no {family} in source assembly')
    lo = min(p['box_lo_m'][2] for p in matches)
    hi = max(p['box_hi_m'][2] for p in matches)
    return {
        'parts': [p['name'] for p in matches],
        'mass_kg': round(sum(p['mass_kg'] for p in matches), 3),
        'front_mm': mm(hi - axle), 'rear_mm': mm(lo - axle),
        'span_mm': mm(numeric(hi - lo)), 'tip_to_front_mm': mm(tip - hi),
    }


def assembly(model):
    front, rear = model['axles']
    axle, back = front['z_m'], rear['z_m']
    parts = model['parts']
    tip = max(p['box_hi_m'][2] for p in parts)
    tail = min(p['box_lo_m'][2] for p in parts)
    if (not tail < back < axle < tip
            or not math.isclose(axle - back, model['wheelbase_m'], abs_tol=1e-5)
            or not math.isclose(tip - tail, model['length_m'], abs_tol=1e-5)):
        raise ValueError('expected two axles in a +Z forward generated summary with consistent extremities')
    return {
        **{k + '_mm': mm(numeric(model[k + '_m'])) for k in ('length', 'width', 'height', 'wheelbase')},
        'nose_mm': mm(tip - axle), 'tail_mm': mm(back - tail),
        'track_front_mm': mm(numeric(front['track_m'])), 'track_rear_mm': mm(numeric(rear['track_m'])),
        'mass_kg': round(numeric(model['mass']['total_kg']), 4),
        'cg_aft_mm': mm(numeric(axle - model['mass']['cg_m'][2])),
        'regions': {key: region(parts, key, axle, tip) for key in (
            'hood_outer', 'hood_inner', 'front_rail', 'bumper_beam_front',
            'bumper_cover_front', 'firewall_c', 'lump_powertrain')},
    }


def payload(kit, ref):
    """Necessary condition only. A weighted mean of added masses cannot lie outside the car."""
    added = ref['test_mass_kg'] - kit['mass_kg']
    moment = ref['test_mass_kg'] * ref['cg_aft_mm'] - kit['mass_kg'] * kit['cg_aft_mm']
    center = moment / added if added > 0 else None
    if added < 0:
        status = 'already overweight'
    elif added == 0:
        status = 'same mass and CG' if moment == 0 else 'redistribution required'
    elif -kit['nose_mm'] <= center <= kit['wheelbase_mm'] + kit['tail_mm']:
        status = 'inside body bounds only'
    else:
        status = 'impossible with added mass inside the vehicle'
    return {'missing_kg': round(added, 3), 'required_cg_aft_mm': round(center, 1) if center is not None else None,
            'status': status}


def axle_loads(kg, aft_mm, wheelbase_mm):
    """Level, static axle reactions in kg-equivalent. Unsprung masses included."""
    if not 0 < aft_mm < wheelbase_mm or not kg > 0:
        raise ValueError('expected a positive vehicle mass and CG between the axles')
    rear = kg * aft_mm / wheelbase_mm
    return dict(front_kg=round(kg - rear, 2), rear_kg=round(rear, 2), wheelbase_mm=wheelbase_mm)


def running_gear(row):
    """Estimated reduction allocation, before small mass floors and quantization.
    The hub group kg excludes the portion subsequently transferred to axle nodes."""
    mass = row['mass']
    hubs = [g for g in row['groups'] if isinstance(g['kind'], dict) and 'hub' in g['kind']]
    count = len(mass['wheel_kg'])
    if (count != 4 or sorted(g['kind']['hub'] for g in hubs) != list(range(count))
            or not math.isclose(sum(mass['wheel_kg']), mass['wheels_kg'], abs_tol=.0001)):
        raise ValueError('expected four indexed hubs and consistent wheel masses')
    assigned = sum(g['kg'] for g in hubs) + mass['hub_from_wheel_kg'] + mass['wheels_kg']
    if not 0 < assigned < mass['coarse_kg']:
        raise ValueError('invalid hub and tyre mass')
    return {'hub_and_tyre_kg': round(assigned, 3),
            'remaining_kg': round(mass['coarse_kg'] - assigned, 3),
            'scope': 'Model group allocation before mass floors. No measured sprung split for either test car.'}


def seat_sensitivity(kit, target, rail_moment, passenger_mm, seat_kg):
    """Best-case centroid bound. Remove rear loads, remove a front passenger,
    then let every gram of replacement ballast sit as far back as the tail."""
    tail = kit['wheelbase_mm'] + kit['tail_mm']
    unload_kg = sum(kg for kg, _ in rail_moment)
    available = target['test_mass_kg'] - kit['mass_kg'] + unload_kg
    moment = (target['test_mass_kg'] * target['cg_aft_mm'] - kit['mass_kg'] * kit['cg_aft_mm']
              + sum(kg * aft for kg, aft in rail_moment))
    if not 0 < passenger_mm < tail or not available + seat_kg > 0:
        raise ValueError('invalid passenger location or no replaceable mass')
    required = (moment + seat_kg * passenger_mm) / (available + seat_kg)
    return {
        'rear_rail_release_kg': round(unload_kg, 3),
        'right_front_release_kg': seat_kg,
        'right_front_most_favorable_centroid_mm': round(passenger_mm, 1),
        'replacement_kg': round(available + seat_kg, 3),
        'minimum_replacement_cg_aft_mm': round(required, 1),
        'tail_aft_mm': round(tail, 1),
        'outside_body': required > tail,
        'minimum_right_front_release_even_at_tail_kg': round(max(0, (moment - available * tail)
                                                                  / (tail - passenger_mm)), 2),
    }


def occupants(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = data['results']
    target = {1: {'LEFT FRONT SEAT', 'RIGHT FRONT SEAT', 'LEFT REAR SEAT'}, 2: {'LEFT FRONT SEAT'}}
    if (len(rows) != 4 or data['meta']['pagination']['total'] != len(rows)
            or any(r['testNo'] != 7371 or r['vehicleNo'] not in target for r in rows)
            or any({r['occupantLocation'] for r in rows if r['vehicleNo'] == n} != seats
                   for n, seats in target.items())):
        raise ValueError('expected complete 7371 occupant locations by vehicle')
    keys = ('occupantLocation', 'occupantType', 'dummySizePercentile', 'occupantSex')
    return {'source': API + '/get-occupant-info/7371', 'sha256': hashlib.sha256(raw).hexdigest(),
            **{key: [{k: r[k] for k in keys} for r in rows if r['vehicleNo'] == n]
               for n, key in enumerate('AB', 1)}}


def rig_loads(rig, compact, refs, occupants_file, right_front_kg):
    folder = rig / 'audit'
    source = (folder / 'model.json').read_bytes()
    report = (folder / 'reduce_report.json').read_bytes()
    row = json.loads(report)
    if hashlib.sha256(source).hexdigest() != compact['sha256'] or row['failed'] or row['waived']:
        raise ValueError('supply the corresponding rig with all reduction gates passed')
    mass = row['mass']
    if (not math.isclose(mass['summary_kg'], compact['mass_kg'], abs_tol=.0001)
            or not math.isclose(mass['nodes_kg'] + mass['wheels_kg'], mass['coarse_kg'], abs_tol=.0001)):
        raise ValueError('inconsistent source, node and wheel mass accounting')
    model = json.loads(source)
    axle = model['axles'][0]['z_m']
    kit = dict(compact, mass_kg=mass['coarse_kg'], cg_aft_mm=(axle - mass['cg_coarse'][2]) * 1000)
    result = {
        'scope': 'Static total loads inferred from CG and wheelbase. Reference wheelbase is nominal. '
                 'No scale readings, sprung split or payload map. No rig changes.',
        'report_sha256': hashlib.sha256(report).hexdigest(),
        'occupants': occupants(occupants_file),
        'running_gear': running_gear(row),
        'rig': dict(mass_kg=round(kit['mass_kg'], 3), cg_aft_mm=round(kit['cg_aft_mm'], 2),
                    **axle_loads(kit['mass_kg'], kit['cg_aft_mm'], kit['wheelbase_mm'])),
        'reference': {k: dict(**axle_loads(r['test_mass_kg'], r['cg_aft_mm'], NOMINAL['wheelbase_mm']),
                              add_only=payload(kit, r)) for k, r in refs.items()},
    }
    if right_front_kg is not None:
        # Sensitivity only. The reduction can redistribute added mass, so the
        # source centroids describe an assumption, not exact rig point loads.
        seats = [p for p in model['parts'] if p['name'].startswith('lump_seat_seatfront')
                 and '_mount' not in p['name'] and p['centroid_m'][0] < 0]
        rails = [(p['added_mass_kg'], 1000 * (axle - p['centroid_m'][2])) for p in model['parts']
                 if p['name'].startswith('rear_rail_') and p.get('added_mass_kg', 0.) > 0]
        if len(seats) != 3 or not rails or numeric(right_front_kg) > sum(p['mass_kg'] for p in seats):
            raise ValueError('check seat and rail locations against the compact source')
        result['B_sensitivity'] = dict(
            interpretation='Assume full right-front release at the most forward seat-group centroid, '
                           'all added rail mass removed at source centroids and driver proxy unchanged.',
            **seat_sensitivity(kit, refs['B'], rails, min(1000 * (axle - p['centroid_m'][2]) for p in seats),
                               right_front_kg))
    return result


def check_design(design, compact):
    data = json.loads(design.read_bytes())
    fields = {k: v for k, v in data.items() if k not in ('fit', 'lumps')}
    if fields != json.loads(RECIPE.read_bytes())['params'] or not data.get('lumps'):
        raise ValueError('expected an inline design from recipes/subcompact.json')
    layout = data['fit']['layout']
    fit_base = mm(layout['axle_front_z']['value'] - layout['axle_rear_z']['value'])
    if fit_base != compact['wheelbase_mm'] or mm(layout['track']['value']) != compact['track_front_mm']:
        raise ValueError('supplied design and compact summary have different front track or axle spacing')
    return {'design_sha256': hashlib.sha256(design.read_bytes()).hexdigest(),
            'recipe_sha256': hashlib.sha256(RECIPE.read_bytes()).hexdigest(),
            'fit_rear_track_mm': mm(layout['track_rear']['value']),
            'generated_minus_fit_rear_track_mm': round(compact['track_rear_mm'] - mm(layout['track_rear']['value']), 2)}


def profile(api, stock, compact=None, design=None):
    refs = {role: reference(api, number) for number, role in enumerate('AB', 1)}
    result = {
        'scope': 'Source assemblies only. No certification of solver geometry, driveability or crash response.',
        'datum': 'Positive setback = pre minus post from rear. Region spans are +Z bounding boxes, not gauge marks.',
        'nominal_cross_market': NOMINAL, 'reference': refs, 'assemblies': {},
    }
    for name, path in (('midsize', stock), ('compact', compact)):
        if path is None:
            continue
        raw = path.read_bytes()
        kit = assembly(json.loads(raw))
        kit['sha256'] = hashlib.sha256(raw).hexdigest()
        if name == 'compact':
            if kit['sha256'] == result['assemblies']['midsize']['sha256']:
                raise ValueError('duplicate assembly, compact control is identical to midsize')
            if design:
                kit['design'] = check_design(design, kit)
        kit['minus_nominal_mm'] = {k[:-3]: round(kit[k] - v, 2) for k, v in NOMINAL.items() if k.endswith('_mm')}
        kit['payload'] = {key: payload(kit, ref) for key, ref in refs.items()}
        result['assemblies'][name] = kit
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('api', type=Path)
    parser.add_argument('stock', type=Path)
    parser.add_argument('compact', type=Path, nargs='?')
    parser.add_argument('--design', type=Path)
    parser.add_argument('--rig', type=Path)
    parser.add_argument('--occupants', type=Path)
    parser.add_argument('--right-front-kg', type=float)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if bool(args.design) != bool(args.compact):
        parser.error('supply both a compact summary and --design, or neither')
    body = profile(args.api, args.stock, args.compact, args.design)
    if args.rig or args.occupants or args.right_front_kg is not None:
        if not (args.compact and args.rig and args.occupants):
            parser.error('load checks require the fitted compact summary, --rig and --occupants')
        body['loads'] = rig_loads(args.rig, body['assemblies']['compact'], body['reference'],
                                  args.occupants, args.right_front_kg)
    args.output.write_text(json.dumps(body, indent=2, allow_nan=False) + '\n')
