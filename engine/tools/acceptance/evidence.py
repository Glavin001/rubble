"""Companion measurements for v1. Inputs come from a reviewed fixture driver.

Each check tests a way the primary comparison can succeed for the wrong reason.
Fixture identity, resolution and sampling windows must be fixed before running.
"""
from decimal import Decimal

from contracts import identifier, require, steps, validate, validate_fields


def ids(items):
    require(isinstance(items, list) and all(identifier(x) for x in items)
            and len(set(items)) == len(items), "invalid or duplicate identity")
    return set(items)


def connected(edges, source, end):
    reached = {source}
    for _ in edges:
        for a,b in edges:
            require(identifier(a) and identifier(b) and a != b, "invalid link")
            if a in reached or b in reached:
                reached.update((a,b))
    return end in reached


def withdrawal(obs, fork_words, start_gaps, resolution_m):
    """Same complete starting state. Each outward difference must exceed uncertainty."""
    a,b = fork_words
    require(a and a == b and all(type(w) is int and 0 <= w < 2**32 for w in a+b),
            "different forks")
    require(len(start_gaps) == 2 and resolution_m > 0
            and max(map(abs,start_gaps)) <= resolution_m, "not touching at fork")
    for powered, coast in zip(obs["powered"], obs["coast"]):
        require(powered - max(0,coast) > resolution_m, "withdrawal unresolved")


def recovery(obs, light_peak, light_set, resolution_m):
    """Light wall stroke resolves and recovers. Heavy set resolves above the same floor."""
    require(0 < resolution_m < light_peak < obs["wall"][0]
            and abs(light_set) <= resolution_m < min(x[1] for x in [obs["wall"], *obs["pair"]]),
            "unresolved motion or light hit left permanent crush")


def fasteners(obs, extension_mm, release_n):
    """100 kN/m per surviving spring converts 0.01 mm to 1 N."""
    a,b = release_n
    require(597.2 <= a <= 602.8 and 1197.2 <= b <= 1202.8, "wrong release loads")
    x,y,z = extension_mm
    require(1.995 <= x <= 2.005 and 7.99 <= y <= 8.01 and abs(z) <= .01,
            "wrong hold or recovery displacement")


def surfaces(obs, required, faces, binding):
    """For each required collider, map face ID to physical and painted fragment IDs."""
    expected = ids(required)
    require(expected and expected == set(faces) == set(binding), "missing exposed member")
    for key in expected:
        physical = dict(faces[key])
        require(physical and len(physical) == len(faces[key]) == len(binding[key])
                and physical == dict(binding[key])
                and all(identifier(k) and identifier(v) for k,v in physical.items()),
                "uncovered member or fragment mismatch")


def drivetrain(obs, before, after):
    for hub in (0,1):
        require(connected(before, "drive", hub) and
                connected(after, "drive", hub) == (hub not in obs["severed"]),
                "torque disagrees with connectivity")


def glazing(obs, incoming_z, backed_turning_z):
    """Matched incoming positions, then a resolved reversal before final return."""
    a,b = incoming_z
    require(a == b and len(a) == len(obs["bare_z"]) and min(a) > 0
            and backed_turning_z < min(a[0],obs["backed_z"][0]), "backed probe did not return")


def tear(obs, rest_areas, painted, live):
    """Match retained IDs as well as totals in the common original material partition."""
    require(rest_areas and min(rest_areas) > 0 and ids(painted) == ids(live)
            and all(type(i) is int and i < len(rest_areas) for i in live), "different surviving lips")
    # Decimal rest areas use a common fixed-point unit. Summing binary
    # projections of bent faces would confuse foreshortening with loss.
    areas = [Decimal(str(a)) for a in rest_areas]
    retained = set(live)
    lost = sum(a for i,a in enumerate(areas) if i not in retained)
    require(sum(areas) == Decimal(str(obs["rest_area"])) and
            lost == Decimal(str(obs["lost_area"])), "material ledger disagrees with topology")


def pileup(obs, prefix_steps, participants, crossings):
    third = min(t for t,a,b,_ in obs["hits"] if {a,b} != {0,1})
    require(len(prefix_steps) == third == len(obs["opening"]) and
            all(type(t) is int and t == i for i,t in enumerate(prefix_steps)),
            "truncated isolated comparison")
    require(ids(participants) == set(range(8)) and crossings == [], "missing car or intact crossing")


def support_paths(obs, supported, failed, adjacent):
    require(connected(supported, "floor", "base") and connected(adjacent, "floor", "base")
            and not connected(failed, "floor", "base"), "support path disagrees with cut")


def collapse(obs, collapsed_mass, adjacent_clearance):
    """Separate over-capacity control. The reference bay loses all supported wall mass."""
    require(collapsed_mass == 0 and adjacent_clearance > 0, "collapse control still supported or blocked")


def impulse(obs, weak_delta_p, strong_delta_p, error_ns):
    """Normal momentum changes after subtracting external impulse. Both sides, N s."""
    require(error_ns > 0, "missing resolution")
    for name, pair in (("weak",weak_delta_p), ("strong",strong_delta_p)):
        source, target = pair
        j = obs[name][2]
        require(j > error_ns and abs(source+j) <= error_ns and abs(target-j) <= error_ns
                and abs(source+target) <= error_ns, "unbalanced landing impulse")


def inventory(obs, authored, imported):
    """Stable records [part ID, mass in integer mg, anchor IDs, bond IDs, face IDs]."""
    def index(rows):
        result = {}
        for key,mass,anchors,bonds,faces in rows:
            require(identifier(key) and key not in result and type(mass) is int and mass > 0
                    and faces, "invalid import")
            result[key] = (mass, ids(anchors), ids(bonds), ids(faces))
        return result
    require(authored and index(authored) == index(imported), "assembly changed on import")


def service(obs, clearance, load_n, reaction_n, error_n):
    require(min(clearance) > 0 and len(clearance) == 2 and load_n > error_n > 0
            and abs(load_n-reaction_n) <= error_n, "route blocked or no supporting reaction")


def effects(obs, off_contacts, off_chips):
    require(obs["contacts"] == off_contacts and off_chips == [], "effects alter contact or persist")


def cascade(obs, cut_storeys, impacted):
    floors = [s for s,*_ in obs["chain"]]
    require(ids(cut_storeys) == {floors[0]} and
            impacted == [[s,t] for s,_,_,t in obs["chain"]], "scripted cascade or missing landing")


def source(obs, fragments, hit, member_ids):
    member, step, impulse_ns = obs["hit_b"]
    part, other, t, j = hit
    require(part in ids(fragments) and other == member and member in ids(member_ids)
            and t == step and j == impulse_ns, "no matching source fragment and structural receiver")


def coupling(obs, first, second, error_ns):
    for event, pair in ((obs["contact"],first), (obs["landing"],second)):
        step, member, car, building = pair
        require([step,member] == event[:2] and abs(car+building) <= error_ns
                and min(abs(car),abs(building)) > error_ns > 0, "coupling ledgers disagree")
    require(abs(abs(second[2])-obs["landing"][2]) <= error_ns, "double-counted slab impulse")


def histories(obs, last, width, cpu_steps, gpu_steps):
    steps(last,width,*cpu_steps,*gpu_steps)
    require(len(cpu_steps) == last+1 == len(obs["cpu"]) and cpu_steps == gpu_steps
            and all(i == t for i,t in enumerate(cpu_steps)) and len(obs["cpu"][0]) == width,
            "strict histories omit steps or fields")


def timing(obs, windows):
    """Join each measured second to the independently captured qualifying workload."""
    by_id = {key:(start,end,impact,steps_run) for key,start,end,impact,steps_run in windows}
    require(len(windows) == len(by_id) == len(obs["runs"]), "missing or duplicate workload")
    for key,_,samples in obs["runs"]:
        start,end,impact,steps_run = by_id[key]
        steps(start,end,impact,*steps_run)
        require(start <= impact < end == start+60 and
                steps_run == [start+i for i,_,_ in samples], "timed a different workload")


COMPANIONS = dict(V1=withdrawal, V2=recovery, V3=fasteners, V4=surfaces, V5=drivetrain,
                  V6=glazing, V7=tear, V8=pileup, B1=support_paths, B2=collapse, B3=impulse,
                  B4=inventory, B5=service, B6=effects, B7=cascade, B8=source, X1=coupling,
                  G1=histories, G2=timing)


def grade(row, primary, companion):
    validate(row, primary)
    validate_fields(row, companion, COMPANIONS[row], primary)
