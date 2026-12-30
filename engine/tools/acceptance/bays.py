"""B1. Closed-form floor motion and independent support graph reconstruction."""
import json
from math import acos, cos

from contracts import require
from evidence import connected, grade

DT = .00002
CUT = 500
STEPS = sorted(set(range(0, 10001, 50)) | set(range(495, 551)))
EDGES = {(0,1),(1,2),(2,9),(3,4),(4,5),(5,9),(5,10),(6,7),(7,8),(8,10)}
FIXED = {0,2,3,5,6,8,9,10}


def prediction(depth):
    area = .4 * depth
    mass = area * .1 * 2000
    stiffness = 1e9 * area / .1
    weight = mass * 9.81
    # Exact solution of the kick-drift recurrence with half-weight
    # prestress. Tension for step n uses displacement at n-1.
    theta = acos(1 - DT**2 * stiffness / (2*mass))

    def z(n):
        return weight / stiffness * (1 - .5*cos((n+.5)*theta)/cos(theta/2))

    last = next(n for n in range(50) if stiffness*z(n) > 1.25*weight)
    speed = (z(last)-z(last-1))/DT

    def state(n):
        if n <= 0:
            return z(0), 0., weight/2
        if n <= last:
            return z(n), -(z(n)-z(n-1))/DT, stiffness*z(n-1)
        j = n-last
        return (z(last) + speed*j*DT + .5*9.81*DT**2*j*(j+1), -speed-9.81*j*DT, None)

    return mass, state


def path(frame, floor):
    return [*frame["edges"], ["floor", floor], *[[i, "base"] for i in frame["fixed"]]]


def read_trial(trial, cut, depth):
    mass, state = prediction(depth)
    frames = trial["frames"]
    require(trial["depth"] == depth and trial["cut"] == cut and abs(trial["mass"]-mass)<1e-10,
            "wrong bay dimensions, cut or mass")
    require([f["step"] for f in frames] == STEPS, "missing bay frames")
    tracks = [[], []]
    for f in frames:
        j = f["step"]
        removed = [cut] if cut is not None and j > CUT else []
        require(f["removed"] == removed and sorted(f["fixed"]) == sorted(FIXED-set(removed)),
                f"unexpected removal or restraint at {j}")
        expected = {e for e in EDGES if not set(e).intersection(removed)}
        require(len(f["floor"]) == len(f["force"]) == 2, "missing bay")
        for i, floor in enumerate((1,7)):
            drop, velocity, anchored = f["floor"][i]
            z, v, force = state(j-CUT if cut == floor-1 else 0)
            label = f"floor {floor} at step {j}"
            if force is None:
                expected.remove((floor, floor+1))
            actual = f["force"][i]
            require((actual is None) if force is None else
                    (actual is not None and abs(actual-force)<1e-6), f"hanger load on {label}")
            held = connected(path(f, floor), "floor", "base")
            require(anchored is held and held == (force is not None), f"support on {label}")
            require(abs(drop-z)<1e-12 and abs(velocity-v)<1e-10, f"trajectory of {label}")
            tracks[i].append([drop-frames[0]["floor"][i][0], mass if held else 0])
        require(sorted(tuple(sorted(e)) for e in f["edges"]) == sorted(expected),
                f"unexpected bond graph at {j}")
    return tracks


def measure(runs):
    require(len(runs) == 2, "expected nominal and deeper bays")
    records = []
    for depth, trials in zip((.4,.6),runs):
        require(len(trials) == 4, "missing bay control")
        intact, infill, left, right = [read_trial(t, c, depth)
                                       for t,c in zip(trials, (None,4,0,6))]
        for i, critical in enumerate((left,right)):
            frames = trials[2+i]["frames"]
            floor = (1,7)[i]
            record = dict(primary=dict(intact=intact[i], infill=infill[i],
                                       critical=critical[i], neighbor=critical[1-i]),
                          companion=dict(supported=path(frames[0],floor),
                                         failed=path(frames[-1],floor),
                                         adjacent=path(frames[-1],8-floor)))
            grade("B1", **record)
            records.append(record)
    return records


def challenge(runs):
    # Corrupt a single observation and keep all final positions intact.
    for case, step, key, value in [
        (0, 500, "fixed", []), (1, 501, "removed", []),
        (2, 515, "floor", runs[0][2]["frames"][0]["floor"]),
        (2, 516, "edges", runs[0][2]["frames"][STEPS.index(515)]["edges"]),
        (3, 510, "force", [156.96, 0]),
        (3, 550, "floor", runs[0][2]["frames"][STEPS.index(550)]["floor"]),
    ]:
        f = runs[0][case]["frames"][STEPS.index(step)]
        original, f[key] = f[key], value
        try:
            measure(runs)
        except ValueError:
            continue
        finally:
            f[key] = original
        raise RuntimeError(f"accepted corrupted bay {case} at {step}: {key}")


def scene(folder):
    directory = folder / "B1-3"
    records = measure(json.loads((directory / "bays.json").read_text()))
    return records[0]
