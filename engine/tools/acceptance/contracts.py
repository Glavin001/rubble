"""Necessary v1 observations, shared across backends. See docs/v1-acceptance.md.

These functions grade one controlled comparison at a time. The trusted test
driver owns the inputs, sample windows, identities and observation extraction.
A local trace can diagnose a failure. It cannot certify its own provenance.
"""
import argparse
import json
from decimal import Decimal
from itertools import groupby
from math import dist, isfinite
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def steps(*values):
    require(all(type(v) is int and v >= 0 for v in values), "expected nonnegative integer steps")


def identifier(value):
    return (type(value) is int and value >= 0) or (isinstance(value, str) and bool(value.strip()))


def withdrawal(touch_impulse, powered, coast, crossings):
    """Both trials fork at rest under contact. Signed travel is positive outwards."""
    require(touch_impulse > 0 and crossings == [], "must start touching and never cross")
    gap, a, b, work_a, work_b = powered
    gap0, a0, b0 = coast
    require(gap > max(0, gap0) and a > max(0, a0) and b > max(0, b0)
            and min(work_a, work_b) > 0, "show powered separation of both cars")


def crush(wall, pair, offsets):
    """Same incident speed per car. Values are positive magnitudes."""
    peak, residual, rebound = wall
    require(peak > residual > 0 and rebound > 0 and len(pair) == 2, "need resolved wall rebound and set")
    for car in pair:
        require(len(car) == 3 and car[0] > car[1] > 0 and car[2] >= 0, "missing vehicle crush")
        for actual, want in zip(car, wall):
            # Interpret an inclusive decimal limit as recorded. Binary subtraction
            # rejects a measurement of 0.525 against a reference of 0.5.
            a, w = Decimal(str(actual)), Decimal(str(want))
            require(95 * w <= 100 * a <= 105 * w, "outside symmetric wall envelope")
    (left, right), (mirror_left, mirror_right) = offsets
    steps(left, right, mirror_left, mirror_right)
    require(0 <= left < right and 0 <= mirror_right < mirror_left, "wrong first loaded rail")


def mounts(reactions, links, area):
    """Equal-stiffness two-mount coupon, loaded to 400 N then 800 N, finally released."""
    tap, peel, overload = reactions
    require(len(tap) == len(peel) == 2 and 0 < sum(tap) < sum(peel) and min(tap) > 0,
            "no initial load sharing")
    require(peel[0] == 0 and peel[1] > tap[1] and overload == [0, 0], "wrong load path")
    # Parallel springs at equal extension split 400 N equally. The surviving
    # spring carries 800 N alone. Use the 1 N hold tolerance from joints.rs.
    require(all(abs(f - 200) <= 1 for f in tap) and abs(sum(tap) - 400) <= 1
            and abs(peel[1] - 800) <= 1, "wrong reaction at equilibrium")
    # Reachability through all surviving mount edges catches hidden restraints.
    require(len(links) == 3 and area[0] > 0 and len(area) == 4 and min(area) == max(area),
            "fastener release removed sheet material")
    for stage, edges in enumerate(links):
        paths = {frozenset(edge) for edge in edges}
        # This coupon has exactly one direct mount and one two-edge path.
        # A second parallel path that also vanishes at release is still wrong.
        require(len(edges) == len(paths) and all(len(e) == 2 and
                e <= {"body", "backup", "cover"} for e in paths), "unexpected mount topology")
        require((frozenset(("cover", "body")) in paths) == (stage == 0), "wrong clip state")
        if stage < 2:
            require(all(frozenset((node, "backup")) in paths for node in ("cover", "body")),
                    "missing backup")
        reached = {"cover"}
        for _ in edges:
            for a, b in edges:
                if a in reached or b in reached:
                    reached.update([a, b])
        require(("body" in reached) == (stage < 2), "cover connectivity disagrees with release")


def paint(depth_mm, live_crossings, unbound_faces):
    """Maximum paint intrusion per 0.5 ms interval, from first impact through 0.5 s."""
    require(live_crossings == [] and unbound_faces == [], "crossing or unbound surface")
    require(len(depth_mm) == 1000 and min(depth_mm) >= 0, "incomplete paint sweep")
    require(max(depth_mm) <= 70 and max(depth_mm[600:]) <= 30, "peak or persistent intrusion")
    require(sum(d > 10 for d in depth_mm) <= 400, "too long over 10 mm")


def wheels(tap, strike, severed, braking):
    """Driven torque at each of two hubs on a split drivetrain. Coast subtracted."""
    require(len(tap) == len(strike) == len(braking) == 2 and min(tap) > 0, "tap disabled drive")
    steps(*severed)
    require(severed == [0] and strike[0] == 0 < strike[1] and braking[1] < 0,
            "disabled corner still driven or survivor cannot drive and brake")


def work(joules):
    # Frozen 0.5 kg, 5 m/s probe. Existing signed work meter allows 0.1 mJ rounding.
    require(-.05 * (.5 * .5 * 5**2) <= joules <= .0001, "contact work outside probe budget")


def glazing(bare_z, backed_z, bare_work, backed_work):
    """Signed distances of the entire follow-up probe from the original pane."""
    require(len(bare_z) == len(backed_z) == 5 and max(bare_z) < 0 < min(backed_z),
            "wrong probe outcome for retained or bare glazing")
    work(bare_work)
    work(backed_work)


def tear(rest_area, lost_area, bridges, probe_z, later_work):
    require(rest_area > 0 and 0 <= lost_area <= .01 * rest_area and bridges == [],
            "lost sheet or fragment bridge")
    left, centre, right = probe_z
    require(min(left, right) > 0 > centre, "both lips must block and gap must pass")
    work(later_work)


def connected_impacts(hits):
    """Return each car's history only for one causally connected pileup."""
    group = {0, 1}
    last = -1
    struck = {}
    for step, events in groupby(hits, key=lambda e: e[0]):
        steps(step)
        require(step > last, "unordered impacts")
        batch = list(events)
        for _, a, b, impulse in batch:
            require(type(a) is type(b) is int and a != b and impulse > 0, "invalid impact")
            require(last >= 0 or {a, b} == group, "wrong opening pair")
            struck.setdefault(a, []).append((step, b))
            struck.setdefault(b, []).append((step, a))
        # Close over simultaneous contacts, never use a future collision to
        # connect an earlier independent crash to the opening pair.
        for _ in range(7):
            for _, a, b, _ in batch:
                if a in group or b in group:
                    group.update((a, b))
        require(group == set(struck), "independent collision before pileup reached it")
        last = step
    require(group == set(struck) == set(range(8)), "eight vehicles must form one component")
    return struck


def pileup(hits, isolated, opening, damage):
    """Impulse events [step, car, car, normal impulse]. Damage is permanent set."""
    matching_words(isolated, opening, minimum=2)
    struck = connected_impacts(hits)
    car, step, before, after = damage
    steps(car, step)
    require(car in struck and 0 < before < after and any(
        t < step == u and p != q for t, p in struck[car] for u, q in struck[car]),
        "no later hit adding permanent damage to a wreck")


def supports(intact, infill, critical, neighbor):
    """Downward floor movement and supported mass by step from a static start."""
    for run in (intact, infill, neighbor):
        require(len(run) == len(critical) >= 3 and run[0][1] > 0 and
                all(m == run[0][1] for _,m in run), "lost a supported bay")
    require(all(run[0][0] == 0 for run in (critical, intact, infill, neighbor)),
            "displacements must reference the starting state")
    floor = max(abs(z) for run in (intact, infill, neighbor) for z,_ in run)
    initial = critical[0][1]
    first = next((i for i,(_,m) in enumerate(critical) if m < initial), None)
    require(initial == intact[0][1] == infill[0][1] and all(0 <= m <= initial for _,m in critical)
            and first is not None and first > 1 and
            any(z > floor for z,_ in critical[1:first]) and critical[-1][1] < initial,
            "expected sag before support loss")


def breach(weak, left, right):
    """Trailing edge past rear plane, route clearance L/R, supported wall mass."""
    require(len(weak) == 4, "expected one weak-hit measurement")
    require(weak[0] < 0 and max(weak[1:3]) < 0 and weak[3] > 0, "weak hit breached wall")
    for i, run in enumerate((left, right)):
        rear, a, b, mass = run
        require(rear > 0 and (a,b)[i] > 0 > (a,b)[1-i] and 0 < mass < weak[3],
                "passage, usable opening, localization or remaining wall failed")


def landing(fall, weak, strong, simultaneous):
    """Fall start, [impact, break, impulse, incoming mass] and two struck seats."""
    t, failure, impulse, mass = weak
    ts, strong_break, js, ms = strong
    steps(fall, t, failure, ts)
    require(0 <= fall < t <= failure and ts > fall and strong_break is None and
            min(impulse,js) > 0 and ms == mass > 0, "wrong landing or capacity control")
    (a,ta,ja), (b,tb,jb) = simultaneous
    steps(ta, tb)
    require(identifier(a) and identifier(b) and a != b and ta == tb > 0 and min(ja,jb) > 0,
            "missing simultaneous impact")


def materials(glass, infill, frame, near, shifted, far):
    """First failure step of each material under one common rising load."""
    steps(glass, infill, *near, *shifted)
    require(0 < glass < infill and frame is None, "incorrect failure order")
    require(near == [0] and shifted == [1] and far == [], "blast damage ignores distance")


def rest(xyz, wake_steps, breaks, strike, impulse, velocity):
    """One supported fragment sampled for five seconds at 60 Hz, then struck."""
    steps(strike, *wake_steps)
    require(len(xyz) == strike >= 301 and all(len(p) == 3 for p in xyz), "incomplete rest interval")
    require(max(dist(xyz[0], p) for p in xyz) <= .001 and breaks == [],
            "rest drift above 1 mm or unforced break")
    require(wake_steps == [strike] and
            impulse > 0 and velocity > 0, "spontaneous waking or inert fragment")


def effects(on, off, contacts, chips):
    """State words before, during and after. Impact and effect IDs are stable."""
    strict(on, off)
    require(isinstance(contacts, dict), "missing contact timeline")
    steps(*contacts.values(), *(t for _,t in chips))
    require(all(identifier(k) and t < len(on) for k,t in contacts.items()),
            "contact outside recorded history")
    require(chips and all(k in contacts and contacts[k] <= t < len(on) for k,t in chips),
            "missing or uncaused effect")


def floors(chain, transfers, survivors, lean):
    """Three designated floors ordered in the direction of propagation."""
    require(len(chain) >= 3, "insufficient storeys")
    steps(*survivors)
    require(len(lean) == 2, "missing mirrored pair")
    for a,b,t,j in transfers:
        steps(a,b,t)
        require(a != b and j > 0, "invalid transfer")
    for i,(storey, lost, moving, impact) in enumerate(chain):
        steps(storey, lost, moving, impact)
        require(0 <= lost <= moving < impact, "wrong event order")
        if i:
            above, _, _, contact = chain[i-1]
            require(above == storey + 1 and any(a == above and b == storey and
                    contact == t <= lost and j > 0 for a,b,t,j in transfers),
                    "no physical load transfer between consecutive storeys")
    full, partial, collapsed = survivors
    require(full > partial > collapsed == 0 and lean[0] < 0 < lean[1], "wrong control or lean")


def spread(storeys, strike_a, hit_b, failed_b, distant_hits, distant_failures, routes, active, end):
    """Active is a list of [step, awake IDs from A, awake IDs from B] during propagation."""
    body, hit, j = hit_b
    receiver, failure = failed_b
    steps(strike_a, hit, failure, end)
    require(all(type(x) is int for x in storeys) and len(storeys) >= 2 and min(storeys) >= 5
            and identifier(body) and 0 <= strike_a < hit <= failure
            and failure <= end and identifier(receiver) and body == receiver and j > 0, "no transferred structural hit")
    require(distant_hits == distant_failures == [] and routes[0] * routes[1] < 0,
            "remote damage or unchanged route")
    require(len(routes) == 2 and len(active) == end - strike_a + 1,
            "need the entire propagation interval")
    for expected, (step, a, b) in enumerate(active, strike_a):
        steps(step)
        require(step == expected and all(identifier(i) for i in a+b)
                and len(set(a+b)) == len(a+b), "missing step or invalid active body identity")
    require(any(a and b and len(a)+len(b) >= 10000 for _,a,b in active), "insufficient simultaneous bodies")


def crossover(crush, contact, failure, landing, dent, stronger_failures):
    car_hit, pillar = contact
    loss, support, slab = failure
    second, fragment, impulse = landing
    steps(car_hit, loss, second)
    require(all(identifier(i) for i in (pillar,support,slab,fragment)) and pillar != slab, "missing support or slab")
    before, after = dent
    require(crush > 0 and 0 <= car_hit <= loss < second and pillar == support and slab == fragment
            and impulse > 0 and after > before >= 0 and stronger_failures == [],
            "missing car → support → falling slab → additional dent or strong control")


def strict(cpu, gpu):
    matching_words(cpu, gpu, minimum=3)


def matching_words(cpu, gpu, *, minimum):
    require(len(cpu) >= minimum and cpu == gpu and any(row != cpu[0] for row in cpu),
            "strict state mismatch or no motion")
    for row in (*cpu, *gpu):
        require(len(row) == len(cpu[0]) > 0 and all(type(x) is int and 0 <= x < 2**32 for x in row),
                "invalid state words")


def realtime(runs):
    """One fixed second around impact, [run id, wall ms, ordered samples]."""
    require(len(runs) >= 2 and len({r[0] for r in runs}) == len(runs), "need separate runs")
    for run_id, wall, samples in runs:
        require(identifier(run_id), "missing run ID")
        steps(*(i for i, _, _ in samples))
        require(0 < wall <= 1000 and [i for i,_,_ in samples] == list(range(60)),
                "slow or incomplete second")
        # Serial physics passes on one queue, wall interval fenced at both ends.
        require(sum(Decimal(str(p)) for _,p,_ in samples) <= Decimal(str(wall)),
                "reported wall time shorter than physics alone")
        for i, physics, draw in samples:
            require(0 < physics <= 8 and draw > 0, f"invalid timing or over budget at {i}")


CHECKS = dict(V1=withdrawal, V2=crush, V3=mounts, V4=paint, V5=wheels, V6=glazing,
              V7=tear, V8=pileup, B1=supports, B2=breach, B3=landing, B4=materials,
              B5=rest, B6=effects, B7=floors, B8=spread, X1=crossover, G1=strict, G2=realtime)


def validate_fields(row, values, check, *context):
    def finite(v):
        if isinstance(v, dict):
            return all(finite(x) for x in v.values())
        if isinstance(v, list):
            return all(finite(x) for x in v)
        return v is None or isinstance(v, str) or (type(v) in (float, int) and isfinite(v))
    try:
        require(isinstance(values, dict) and finite(values), "nonfinite or boolean evidence")
        check(*context, **values)
    except (TypeError, IndexError, KeyError, ArithmeticError) as e:
        raise ValueError(f"{row} malformed observation · {e}") from e


def validate(row, values):
    validate_fields(row, values, CHECKS[row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", choices=CHECKS)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        validate(args.row, json.loads(args.trace.read_text()))
    except (ValueError, OSError, TypeError, IndexError, KeyError) as e:
        parser.exit(1, f"{args.row} invalid or failing observation · {e}\n")
    print(args.row, "observation satisfied · full scene remains unverified")
