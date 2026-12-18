"""Reconstruct the sedan control from the generated CPU recording."""
from math import isfinite, isclose, fsum

from contracts import require, validate

TEST = "powered_withdrawal_beats_coast"


def measure(data):
    power, coast = data["powered"], data["coast"]
    require(power[0] == coast[0] and power[0]["load"] > 0, "different or unloaded starts")
    require(0 < power[0]["gap"] <= .001, "not in contact at fork")
    require(len(data["samples"]) == 2, "need both runs")
    a, b = [observe(frames, samples, data["mass"]) for frames, samples in
            zip((power, coast), data["samples"])]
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
