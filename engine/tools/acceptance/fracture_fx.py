"""B6. Independently join contact, physical separation and visual emission."""
import json
import math
import struct

from copy import deepcopy

from contracts import require
from evidence import grade

DT = 5e-6
COUNT = 2001
MASS = .2**3 * 7850  # free steel striker in kg
SHOTS = [(-1, 12), (1, 12), (-1, .1), (0, 12)]


def check_words(words, frames):
    """Decode the first shot independently of the solver's contact bins."""
    require(len(words) == COUNT, "incomplete state trace")
    last = (0., 12., 0.)
    for i, (row, frame) in enumerate(zip(words, frames)):
        # Five records of one u64 cluster and nine f64 coordinates.
        # Two records of f64 damage and dissipated energy.
        require(len(row) == 108, "truncated state")
        raw = struct.pack("<108I", *row)
        ids = [struct.unpack_from("<Q", raw, 80*j)[0] for j in range(5)]
        require(ids == frame["clusters"], "contact timeline does not match recorded pieces")
        xyz = struct.unpack_from("<3d", raw, 328)
        vel = struct.unpack_from("<3d", raw, 352)
        if not i:
            require(math.dist(xyz, (-.4, -.206, .3)) < 1e-12 and vel == last,
                    "incorrect striker launch")
        impulse = next((c["impulse"] for c in frame["contacts"] if c["body"] == 1), (0.,)*3)
        # There is no gravity or other external load. 1e-9 N s is
        # generous compared to f64 rounding at 754 kg m/s.
        require(math.dist([MASS*(u-v) for u, v in zip(vel,last)], impulse) < 1e-9,
                "striker momentum inconsistent with contact")
        damage, spent, neighbour, _ = struct.unpack_from("<4d", raw, 400)
        require((damage == 1) == (ids[0] != ids[1]) and neighbour == 0.,
                "recorded damage disagrees with connectivity")
        for event in frame["events"]:
            if event["type"] == "broken":
                require(event["dissipated"] == spent, "fracture work mismatch")
        last = vel


def measure(shot):
    lane, speed = shot["lane"], shot["speed"]
    a, b = shot["on"], shot["off"]
    require(len(a) == len(b) == COUNT and shot["dt"] == DT, "wrong sampling interval")
    target = int(lane == 1)
    top = 2*target + 1
    first = failed = None
    contacts, chips = {}, []
    for i, (f, muted) in enumerate(zip(a, b)):
        require(f["step"] == i and abs(f["time"] - i*DT) < 1e-12, "missing physics step")
        require(not muted["born"] and {**f, "born": []} == muted,
                "muted trial changes physics or still emits")
        ids = f["clusters"]
        require(len(ids) == 5 and ids[3-top] == ids[4-top], "opposite pedestal broke")
        impulse = {}
        for c in f["contacts"]:
            key = c["body"], c["chunk"]
            j = c["impulse"]
            require(key in {(0,top-1), (0,top), (1,0)} and key not in impulse and
                    len(j)==3 and 0 < math.hypot(*j) < math.inf, "invalid contact")
            impulse[key] = j
            contacts[f"{i}/{key[0]}/{key[1]}"] = i
        if impulse:
            require(lane and (1,0) in impulse and math.hypot(*map(sum, zip(*impulse.values()))) < 1e-9,
                    "ghost contact or unbalanced impulses")
            if first is None:
                first = i
                # All shots start speed × 0.5 ms from the face.
                require((0,top) in impulse and abs(i*DT-.0005) <= 2*DT + 1e-12,
                        "contact outside arrival window")
        broken = [e for e in f["events"] if e["type"] == "broken"]
        if broken:
            e, = broken
            require(first is not None and first < i and failed is None and (0,top) in impulse and
                    (e["structure"],e["bond"],e["mode"],e["time"]) == (0,target,"shear",f["time"]) and
                    e["position"] == [.4*lane,0.,.2] and 0 < e["dissipated"] < MASS*speed**2/2,
                    "break lacks a matching loaded joint")
            failed = i
            require(len(f["born"]) == 2 and {p["chip"] for p in f["born"]} == {True,False},
                    "expected a chip and dust at failure")
            for p in f["born"]:
                require((p["structure"],p["bond"],p["chunk"],p["born"]) == (0,target,top,i)
                        and p["position"] == e["position"] and len(p["velocity"]) == 3 and
                        0 < math.hypot(*p["velocity"]) < math.inf and 0 < p["life_s"] < math.inf,
                        "unrelated emitter")
            chips.append([f"{i}/0/{top}", i])
        else:
            require(not f["born"], "emission without fracture")
        require((ids[top] != ids[top-1]) == (failed is not None), "wrong separation step")
    require((first is not None) == bool(lane) and
            (failed is not None) == bool(lane and speed == 12), "wrong hit, tap or miss")
    return contacts, chips


def verify(runs, obs):
    require([(r["lane"],r["speed"]) for r in runs] == SHOTS, "missing lane or control")
    grade("B6", **obs)
    contacts, chips = measure(runs[0])
    for shot in runs[1:]:
        measure(shot)
    require(obs["primary"]["contacts"] == contacts and obs["primary"]["chips"] == chips,
            "reported effects disagree with event trace")
    check_words(obs["primary"]["on"], runs[0]["on"])
    return obs


def challenge(shot, words):
    # Change one event at a time on a real trajectory. Keep the rest
    # unchanged, including the declared chip and contact IDs.
    i = next(t for t, f in enumerate(shot["on"]) if f["born"])
    for fault in ("early", "owner", "muted", "duplicate", "work", "no impulse", "state"):
        candidate = words
        bad = {**shot, "on": list(shot["on"]), "off": list(shot["off"])}
        for side in ("on", "off"):
            bad[side][i] = deepcopy(bad[side][i])
        f = bad["on"][i]
        if fault == "early":
            bad["on"][i-1] = {**bad["on"][i-1], "born": f["born"]}
            f["born"] = []
        elif fault == "owner":
            f["born"][0]["chunk"] = 3
        elif fault == "muted":
            bad["off"][i]["born"] = f["born"]
        elif fault == "duplicate":
            f["born"].append(f["born"][0])
        elif fault == "state":
            candidate = list(words)
            candidate[i] = list(words[i])
            candidate[i][91] ^= 1 << 31  # reverse striker velocity on the impulse axis
        else:
            for side in ("on", "off"):
                event = bad[side][i]
                if fault == "no impulse":
                    event["contacts"] = []
                else:
                    next(e for e in event["events"] if e["type"] == "broken")["dissipated"] *= .5
        try:
            measure(bad)
            check_words(candidate, bad["on"])
        except ValueError:
            continue
        raise AssertionError(f"accepted altered fracture recording ({fault})")


def scene(folder):
    output = folder / "B6-0"
    runs = json.loads((output/"raw.json").read_text())
    result = verify(runs, json.loads((output/"observations.json").read_text()))
    challenge(runs[0], result["primary"]["on"])
    return result
