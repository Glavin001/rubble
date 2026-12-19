"""Reconstruct the sedan control from the generated CPU recording."""
from math import isfinite, isclose, fsum

from contracts import require, validate

TEST = "powered_withdrawal_beats_coast"


def measure(data, *, surface_gap=None):
    power, coast = data["powered"], data["coast"]
    require(power[0] == coast[0] and power[0]["load"] > 0, "different or unloaded starts")
    require(0 < (power[0]["gap"] if surface_gap is None else surface_gap) <= .001, "not in contact at fork")
    require(len(data["samples"]) == 2, "need both runs")
    powered_steps, coast_steps = data["samples"]
    require(powered_steps and coast_steps and powered_steps[0] == coast_steps[0],
            "different wheel or contact state at fork")
    a, b = [observe(frames, samples, data["mass"]) for frames, samples in
            zip((power, coast), data["samples"])]
    # Forward drive may decay after release. Reverse motor torque is
    # forbidden even at zero wheel speed or while a wheel is unloaded.
    require(all(torque >= 0 for _, _, cars, _ in coast_steps[1:]
                for car in cars for _, torque, _ in car), "reverse command during coast")
    require(b[3:] == [0, 0], "powered coast")
    validate("V1", dict(touch_impulse=power[0]["load"], powered=a,
                        coast=b[:3], crossings=[]))
    require(all(x > max(0, y) + .001 for x, y in zip(a, b[:3])), "unresolved withdrawal")


def observe(frames, samples, masses):
    """All-step axis certificate and wheel work, plus sampled geometry checks."""
    require(len(samples) == 1001 and len(frames) == 26 and len(masses) == 2,
            "wrong duration or missing observations")
    require(all(m and all(x > 0 and isfinite(x) for x in m) for m in masses), "invalid masses")
    reverse = [0., 0.]
    for j, (step, gap, cars, contact) in enumerate(samples):
        require(step == j and gap > 0 and isfinite(gap) and isfinite(contact),
                "missing sample or lost separating axis")
        require(len(cars) == 2 and all(len(c) == 4 for c in cars), "missing wheels")
        for i, car in enumerate(cars):
            for k, (omega, torque, load) in enumerate(car):
                require(all(map(isfinite, (omega, torque, load))), "nonfinite wheel sample")
                if j and torque < 0 and load > 0:
                    previous = samples[j-1][2][i][k][0]
                    reverse[i] += torque * (omega + previous) / 4000
        if j % 40:
            continue
        frame = frames[j//40]
        require(frame["step"] == j and frame["contact"] == contact and frame["gap"] == gap,
                "inconsistent replay")
        left, right = frame["cars"]
        require(abs(min(p[2] for p in right)-max(p[2] for p in left)-gap) < 1e-6,
                "gap disagrees with node extrema")
        travel = []
        for i, nodes in enumerate((left, right)):
            m = masses[i]
            require(len(nodes) == len(m), "missing material")
            moment = fsum(x * (p[2]-q[2]) for x,p,q in zip(m,nodes,frames[0]["cars"][i]))
            travel.append((2*i-1)*moment/fsum(m))
            require(abs(travel[i]-frame["travel"][i]) < 1e-6 and
                    isclose(reverse[i], frame["reverse"][i], rel_tol=1e-6, abs_tol=1e-6),
                    "wrong centre travel or reverse work")
    return [gap, *travel, *reverse]


def gains(data):
    """The withdrawal interval starts at the fork. Preload losses cannot mask a gain."""
    issues = []
    for name in ("powered", "coast"):
        work = data[name][-1]["contact"] - data[name][0]["contact"]
        require(isfinite(work), "missing work")
        if work > .0001:
            issues.append(f"{name} contact added {work:.6f} J after fork (limit 0.0001 J)")
    return issues


def crossings(vertices, topology, outer):
    """Strict crossings of the two offset contact surfaces at one sample."""
    from replay import pierces

    def bounds(points):
        return [(min(d), max(d)) for d in zip(*points)]

    def overlaps(a,b):
        return all(x <= v and u <= y for (x,y),(u,v) in zip(a,b))

    def candidates(k):
        other = bounds(vertices[1-k])
        for i in outer[k]:
            tri = [vertices[k][j] for j in topology[k][i]]
            box = bounds(tri)
            if overlaps(box, other):
                yield i,tri,box

    def cuts(a,b):
        return any(pierces(a[i-1],a[i],*b) for i in range(3))

    second = list(candidates(1))
    return [[i,j] for i,a,ba in candidates(0) for j,b,bb in second
            if overlaps(ba,bb) and (cuts(a,b) or cuts(b,a))]


def surfaces(data):
    """Annotate raw recordings without trusting precomputed clash counts."""
    issues = []
    faces, outer = data["faces"], data["outer"]
    require(len(faces) == len(outer) == 2, "missing car topology")
    for ids,tris in zip(outer,faces):
        require(ids and sorted(set(ids)) == ids and 0 <= ids[0] <= ids[-1] < len(tris),
                "invalid exterior face list")
        require(all(len(t) == len(set(t)) == 3 and min(t) >= 0 for t in tris),
                "invalid contact triangle")
    for name in ("powered","coast"):
        peak = 0
        for frame in data[name]:
            points = frame["surface"]
            require(len(points) == 2, "missing offset surface")
            for car,t,raw in zip(points,faces,frame["cars"]):
                require(len(car) == len(raw) and max(map(max,t)) < len(car) and
                        all(len(p)==3 and all(map(isfinite,p)) for p in car),
                        "missing offset vertex")
            frame["cuts"] = crossings(points, faces, outer)
            if len(frame["cuts"]) > peak:
                peak = len(frame["cuts"])
                step = frame["step"]
        if peak:
            issues.append(f"{name} offset surfaces cross at step {step} ({peak} face pairs)")
    return issues



if __name__ == "__main__":
    # Hold all inputs and assertions constant. This diagnostic must
    # never substitute for the default comparison in roadmap.py.
    import argparse
    import json
    import cpu
    parser = argparse.ArgumentParser(description="Record offset-surface withdrawal as a diagnostic.")
    parser.add_argument("--paint", action="store_true")
    parser.add_argument("--pressure", action="store_true")
    args = parser.parse_args()
    if not (args.paint or args.pressure):
        parser.error("choose --paint, --pressure or both")
    options = {}
    if args.paint:
        options["DAT_SURFACE"] = "paint"
    if args.pressure:
        options["DAT_PRESSURE"] = "1"
    name = "paint" if args.paint else "projected"
    if args.pressure:
        name += "-pressure"
    folder = cpu.output(["V1"], "withdrawal-surface-")
    passed = cpu.run(folder, "continuous_backs_apart", TEST, name, options)
    file = folder / name / "withdrawal.json"
    if file.exists():
        data = json.loads(file.read_text())
        issues = surfaces(data) + gains(data)
        for issue in issues:
            print("FAIL", issue)
        print("Offset surface and work observations", "FAIL" if issues else "PASS")
        passed = passed and not issues
    raise SystemExit(0 if passed else 1)
