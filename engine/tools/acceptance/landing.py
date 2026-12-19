"""B3. A connected slab lands across two seats. Downward impulse is positive."""
import json
from math import ceil, dist, sqrt

from contracts import require
from evidence import grade

DT, G = 1e-5, 9.81
EPS = 1e-7  # N s, also bounds accumulated reaction quadrature roundoff
M, S = 2000 * .2 * .16 * .2, 2000 * .2**3
# Each seat is suspended by two 200 mm square patches. G_s = 400 MPa.
K = 4e8 * .2**2 / .2
SAG = S * G / (2*K)
JOINTS = [[b, c, c+1] for b in (1, 2) for c in (0, 1)]


def fall(n):
    # Kick then drift.
    return .5 * G * DT**2 * n * (n+1)


def read_trial(run, h, weak):
    masses, frames = run["masses"], run["frames"]
    require(run["height"] == h and run["weak"] is weak and
            len(masses) == 3 and all(len(row)==3 for row in masses) and
            dist(sum(masses, []), [M]*3 + [S]*6) < 1e-10, "wrong landing fixture")
    end = ceil((sqrt(2*h/G)+.04)/(100*DT))*100
    expected = [n for n in range(end+1) if n%100 == 0 or abs(h-fall(n)) < .005]
    require([f["step"] for f in frames] == expected, "missing landing frames")
    # Contact forces are evaluated at the start of a step.
    impact = next(n for n in expected if fall(n-1) > h+SAG)
    failed = None
    prior = frames[0]
    for f in frames:
        n, p, v, j = f["step"], f["xyz"], f["vel"], f["span"]
        require(len(p)==len(v)==9 and len(f["support"])==len(f["seats"])==2 and
                len(f["shear"])==4, "missing slab or receiver")
        if n < impact:
            for i in range(3):
                require(dist(p[i], [.2*(i-1),0,h+.2-fall(n)]) < 1e-10 and
                        dist(v[i], [0,0,-G*DT*n]) < 1e-10, "non-ballistic approach")
        source = -M * sum(v[i][2]+G*DT*n for i in range(3))
        require(abs(source+j)<EPS and abs(sum(f["seats"])-j)<EPS and
                j >= prior["span"] and (j == 0 if n < impact else j > 0),
                "wrong contact timing or slab impulse")
        target = 0.
        for i, c in enumerate((4,7)):
            x = -.2 if i==0 else .2
            for k in (-1,1):
                require(dist(p[c+k], [x,.2*k,0])<1e-12 and dist(v[c+k],[0]*3)<1e-12,
                        "moving anchor")
            if n < impact:
                require(dist(p[c], [x,0,-SAG]) < 1e-12, "wrong seat dead load")
            delta = f["support"][i] - S * sum(v[a][2]+G*DT*n for a in range(c-1,c+2))
            target += delta
            require(abs(f["seats"][i]-delta)<EPS and abs(delta-j/2)<EPS and
                    (f["seats"][i] == 0 if n < impact else f["seats"][i] > 0),
                    "missing or unbalanced strike")
            require(p[2*i][2]-p[c][2] > .199, "slab passed through a seat")
        require(abs(source+target)<EPS, "unbalanced landing")
        if failed is None and max(f["shear"]) >= (2e5 if weak else 1e8):
            require(weak and impact < n and prior["step"] == n-1 and
                    min(f["shear"]) >= 2e5, "unexpected shear overload")
            failed = n
        require(sorted(f["broken"]) == (JOINTS if failed else []),
                "broken span, missed shear failure or early release")
        prior = f
    require((failed is not None) == weak, "wrong release")
    # After 40 ms an unsupported seat falls at least the gravity-only distance.
    for c in (4,7):
        require(p[c][2] < -.5*G*.04**2 if weak else abs(p[c][2]) < .001,
                "receiver did not follow its support state")
    require((sum(u[2] for u in v[:3]) < 0 if weak else sum(u[2] for u in v[:3]) > 0)
            and f["energy"] < frames[0]["energy"] and abs(f["work"]) < .001*3*M*G*h,
            "incorrect rebound or excess contact work")
    return [impact, failed, j, 3*M], [source, target]


def measure(runs):
    require(len(runs)==2, "need two drop heights")
    records = []
    for h, pair in zip((.2,.125), runs):
        a, b = pair
        weak, dw = read_trial(a,h,True)
        strong, ds = read_trial(b,h,False)
        # Independent prediction from intact control motion. The seat shear
        # limit is reached at 200 kPa x 0.04 m² / K = 0.1 mm deflection.
        # Small rotations give a minor correction to pure translation.
        for f, g in zip(a["frames"],b["frames"]):
            if f["step"] >= weak[1]:
                break
            require(dist(f["seats"], g["seats"])<EPS, "changed strike before failure")
            for c in (4,7):
                deflection = -g["xyz"][c][2]
                require((K*deflection >= 2e5*.04) == (f["step"]+1 == weak[1]),
                        "break inconsistent with intact receiver deflection")
        seats = [[i,weak[0],j] for i,j in enumerate(a["frames"][-1]["seats"])]
        record = dict(primary=dict(fall=0, weak=weak, strong=strong, simultaneous=seats),
                      companion=dict(weak_delta_p=dw, strong_delta_p=ds, error_ns=EPS))
        grade("B3", **record)
        records.append(record)
    return records


def challenge(runs):
    a, b = runs[0]
    impact = next(f for f in a["frames"] if f["span"])
    failure = next(f for f in a["frames"] if f["broken"])
    for frame,key,value in [
        (impact,"seats",[impact["span"],0]), (impact,"broken",JOINTS),
        (failure,"broken",JOINTS[:-1]), (failure,"shear",[0]*4),
        (failure,"support",[0,0]), (b["frames"][-1],"broken",JOINTS),
        (a["frames"][-1],"work",1), (b["frames"][-1],"vel",[[0]*3]*9),
    ]:
        original, frame[key] = frame[key], value
        try:
            measure(runs)
        except ValueError:
            continue
        finally:
            frame[key] = original
        raise RuntimeError(f"accepted corrupted {key} at {frame['step']}")


def scene(folder):
    return measure(json.loads((folder / "B3-2/landing.json").read_text()))[0]
