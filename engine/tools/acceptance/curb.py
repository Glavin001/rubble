"""V5 geometric curb. Grade the recorded contact, shaft break and wheel response."""
from copy import deepcopy
import json
from math import dist, hypot, isfinite
from pathlib import Path

from contracts import require
from evidence import grade
from hub_drive import edges, torque


def springs(a, b):
    # Reconstruct the JBeam trial force independently from the 3D points
    # and the step's positions (symplectic Euler, no position shifts).
    for i in (0, 1):
        _, _, force, cut = b["shafts"][i]
        if a["shafts"][i][3]:
            require(cut, "severed path reappeared")
            continue
        d = [x-y for x,y in zip(b["p"][4],b["p"][i])]
        length = hypot(*d)
        rate = sum(u*(u-x+y) for u,x,y in zip(d,a["p"][4],a["p"][i])) * 2000 / length
        trial = 200000 * (hypot(.75,.36) - length) - 300 * rate
        # Differencing metre-scale f32 positions multiplies the error by
        # 300 N s/m / 0.5 ms. 0.2 N covers 0.25 um of position error.
        require(abs(trial-force) < .2, "shaft force disagrees with deformation")
        require(cut == (abs(trial) > 1000), "wrong failure load")


def measure(runs):
    summaries = []
    trials = [(.4, 0, .851), (4, 0, .851), (4, 1, -.851), (4, 0, 2)]
    require(len(runs) == len(trials), "incomplete curb matrix")
    for r, (slip, i, wall) in zip(runs, trials):
        miss = wall == 2
        hard = slip == 4 and not miss
        impact, forks = r["impact"], r["forks"]
        coast, power, brake = forks
        require(abs(r["slip"]-slip) < 1e-6 and r["hit"] == i and abs(r["wall"]-wall) < 1e-6,
                "wrong corner, speed or wall")
        require(len(impact) == 265 and all(len(f)==49 and f[0]==impact[-1] for f in forks),
                "missing steps or mismatched forks")
        sign = 1-2*i
        initial = impact[0]
        require(edges(initial) == [["drive",0],["drive",1]], "drive disconnected at launch")
        require(abs(initial["hubs"][i]["velocity"][0]-sign*slip) < 1e-6 and
                abs(initial["speed"]-5) < .001, "launch velocity")
        require(abs(initial["p"][6+i][0] - sign*.85) < 1e-6, "tyre position")
        onset = next((j for j,f in enumerate(impact) if f["contact"]>0), None)
        cut = next((j for j,f in enumerate(impact) if f["shafts"][i][3]), None)
        # 1 mm initial gap less a 0.5 mm guard. 4 m/s and 0.4 m/s
        # cover 2 mm and 0.2 mm respectively per 0.5 ms.
        require(onset == (None if miss else 1 if hard else 3), "contact arrival")
        require((cut is not None and cut >= onset) if hard else cut is None, "break sequence")
        require(not any(f["shafts"][1-i][3] for f in impact), "opposite side severed")
        require(all(f["work"]==0 for f in impact) if miss else impact[-1]["work"]<0,
                "wrong contact work")
        travel = max(abs(dist(f["p"][i], f["p"][4])-hypot(.75,.36)) for f in impact)
        for f in impact + [b for branch in forks for b in branch[1:]]:
            p = f["p"]
            require(len(p)==12 and len(f["hubs"])==2 and
                    [e[:2] for e in f["shafts"]] == [[4,0],[4,1]], "axle topology")
            require(min(q[1] for q in p)>0 and max(q[2] for q in p[2:4]) < -.4,
                    "ground strike or rear wheel entered test area")
            require(all(q[2] < -.1 or sign*q[0] <= abs(wall) for q in p) and
                    all((1-2*k)*(p[6+k][0]-p[k][0]) > 0 for k in (0,1)),
                    "curb crossing or inverted pad")
            require(isfinite(f["work"]) and f["work"] <= .0001, "invalid curb work or gain")
        if not hard:
            require(all(h["contact"] and h["load"]>0 for f in impact[1:] for h in f["hubs"]),
                    "lost road support in control")
        for a,b in zip(impact, impact[1:]):
            springs(a,b)
        for mode, branch in enumerate(forks):
            for a,b in zip(branch,branch[1:]):
                springs(a,b)
                require(not b["contact"] and b["work"]==impact[-1]["work"], "still on curb")
                for k,h in enumerate(b["hubs"]):
                    require(h["contact"] and h["load"]>0 and h["omega"]>0, "rolling contact")
                    require(b["shafts"][k][3] == (hard and k==i), "shaft changed")
                    motor = 100 if mode==1 and not (hard and k==i) else 0
                    expected = -80 if mode==2 else motor
                    require(h["motor"] == motor and abs(torque(a["hubs"][k], h)-expected)<.1,
                            "motor, tyre reaction or brake")
            require(all(h["contact"] and h["load"]>0 for h in branch[0]["hubs"]), "fork before touchdown")
        require(power[-1]["speed"] > coast[-1]["speed"] > brake[-1]["speed"], "no traction")
        summaries.append(dict(onset=onset, cut=cut, travel=travel, contact_J=impact[-1]["work"],
                              clearance_m=min(q[1] for f in impact for q in f["p"]),
                              unloaded_ms=[sum(not f["hubs"][k]["contact"] for f in impact[1:])/2
                                           for k in (0,1)],
                              transverse_J=173*slip**2, beam_J=impact[-1]["structure"]))
    require(summaries[3]["travel"]<summaries[0]["travel"]<summaries[1]["travel"],
            "hub response does not localize the strike")
    def delta(run, mode):
        coast = runs[run]["forks"][0]
        branch = runs[run]["forks"][mode]
        def read(f, k):
            if mode==1:
                return f[-1]["hubs"][k]["motor"]
            return torque(f[-2]["hubs"][k], f[-1]["hubs"][k])
        return [read(branch,k)-read(coast,k) for k in (0,1)]
    before, after = [edges(runs[1]["impact"][j]) for j in (0,-1)]
    values = dict(primary=dict(tap=delta(0,1), strike=delta(1,1), braking=delta(1,2),
                               severed=[k for source,k in before if [source,k] not in after]),
                  companion=dict(before=before,after=after))
    grade("V5", **values)
    return values, summaries


def scene(folder):
    trace, = folder.glob("V5-*/curb.json")
    return measure(json.loads(trace.read_text()))[0]


def review(output):
    raw = (output / "curb.json").read_text()
    runs = json.loads(raw)
    values, summaries = measure(runs)
    for fault in ["inversion", "force", "ghost", "lift"]:
        bad = deepcopy(runs)
        hit = bad[1]
        if fault == "inversion":
            hit["impact"][12]["p"][6][0] = .5
        elif fault == "force":
            hit["impact"][8]["shafts"][0][2] += 50
        else:
            hub = hit["forks"][1][6]["hubs"][int(fault == "lift")]
            hub["motor" if fault=="ghost" else "load"] = 100 if fault=="ghost" else 0
        try:
            measure(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {fault}")
    (output / "observations.json").write_text(json.dumps(values, indent=2))
    (output / "measurements.json").write_text(json.dumps(summaries, indent=2))
    template = Path(__file__).parents[1] / "physics-lab/curb.html"
    (output / "index.html").write_text(template.read_text().replace("__RUNS__", raw)
                                       .replace("__SUMMARY__", json.dumps(summaries)))
