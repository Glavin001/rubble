"""Check the V5 split axle by angular impulse, independent of the motor reading."""
import json
from copy import deepcopy
from math import hypot, dist
from pathlib import Path

from contracts import require
from evidence import grade


def torque(a, b):
    # No damping or rolling resistance. J * dw/dt + R * F_t = net hub torque.
    # Project m*dv/dt less the incoming beam forces along the road tangent.
    # This reconstruction also catches fictitious commanded motor outputs.
    x, y, z = b["axle"]
    u, v, w = b["up"]
    tx, tz = y*w - z*v, x*v - y*u
    fx, _, fz = [100000*(right-left)-f for left, right, f in
                 zip(a["velocity"], b["velocity"], a["force"])]
    return 2000*(b["omega"]-a["omega"]) + .3*(tx*fx+tz*fz)/hypot(tx, tz)


def edges(frame):
    return [["drive" if a == 4 else a, b] for a,b,_,broken in frame["shafts"] if not broken]


def measure(runs):
    require([(r["hit"], r["impulse"]) for r in runs] == [(0,10),(0,200),(1,200)], "matrix")
    for r in runs:
        coast, power, brake = r["forks"]
        require(coast[0] == power[0] == brake[0], "different starting states")
        require(edges(r["initial"]) == [["drive",0],["drive",1]], "initial paths")
        i = r["hit"]
        # Change in lateral momentum must match the measured pulse to
        # within one step of tyre friction at 750 N normal load.
        impulse = (2*i-1)*50*coast[0]["hubs"][i]["velocity"][0]
        require(abs(impulse - r["impulse"]) < .4, "missing impact")
        expected = [[4,k,k == i and r["impulse"] == 200] for k in (0,1)]
        for mode, frames in enumerate((coast, power, brake)):
            require(len(frames) == 301, "incomplete history")
            for f in frames:
                require([[a,b,broken] for a,b,_,broken in f["shafts"]] == expected, "wrong break")
                for k,h in enumerate(f["hubs"]):
                    require(h["contact"] and h["load"] > 0 and h["omega"] > 0, "rolling contact")
                    require(f["p"][k][1] > 0 and dist(r["initial"]["p"][k][:2],
                            f["p"][k][:2]) < .3, "hub escaped")
            for a, b in zip(frames, frames[1:]):
                for k in (0,1):
                    motor = 100 if mode == 1 and not expected[k][2] else 0
                    require(b["hubs"][k]["motor"] == motor, "wrong drive path")
                    want = -80 if mode == 2 else motor
                    # Float velocity resolution ~0.5 um/s. At 50 kg and
                    # 2 kHz the reconstructed torque resolves ~0.02 N m.
                    require(abs(torque(a["hubs"][k], b["hubs"][k])-want) < .1, "hub torque")
        require(power[-1]["speed"] > coast[-1]["speed"] > brake[-1]["speed"], "no traction")
    def difference(r, mode):
        coast, other = r["forks"][0], r["forks"][mode]
        def reading(fs, i):
            if mode == 1:
                return fs[-1]["hubs"][i]["motor"]
            return torque(fs[-2]["hubs"][i], fs[-1]["hubs"][i])
        return [reading(other,i)-reading(coast,i) for i in (0,1)]
    tap, strike, _ = runs
    before, after = edges(strike["initial"]), edges(strike["forks"][1][-1])
    primary = dict(tap=difference(tap,1), strike=difference(strike,1), braking=difference(strike,2),
                   severed=[k for source,k in before if [source,k] not in after])
    companion = dict(before=before, after=after)
    grade("V5", primary, companion)
    return dict(primary=primary, companion=companion)


def review(output):
    raw = (output / "hub.json").read_text()
    runs = json.loads(raw)
    result = measure(runs)
    for field, value in [("omega", 99), ("motor", 1), ("load", 0)]:
        bad = deepcopy(runs)
        bad[1]["forks"][1][90]["hubs"][0][field] = value
        try:
            measure(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted corrupt {field}")
    (output / "observations.json").write_text(json.dumps(result, indent=2))
    template = Path(__file__).parents[1] / "physics-lab/hub_drive.html"
    (output / "index.html").write_text(template.read_text().replace("__RUNS__", raw))
