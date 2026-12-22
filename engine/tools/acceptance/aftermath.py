"""B5. Mechanical rest and first motion sampled at 60 Hz. No sleep bit inferred."""
import json
from math import dist, hypot
from contracts import require
from evidence import grade
from route import check_box, sweep_margin

REST, LAUNCH, MASS = 60, 372, 128
# 0.6 x 0.6 x 1.8 m box travelling one metre along the supported deck.
# Bottom 20 mm over nominal deck elevation. Signed separating-axis margin.
ROUTE = [.9, 0, 1.32], [.3, .8, .9]
WALK = [[2,0,1],[2,1,2]]


def read(run,lane):
    frames = run["frames"]
    require(run["offset"]==lane and [f["n"] for f in frames]==list(range(421)),
            "incomplete aftermath recording")
    wakes, breaks, clearance = [], [], []
    moving = False
    for f in frames:
        n,b = f["n"],f["boxes"]
        expected = [[0,0]] + ([[0,1]] if n<=1 else []) + [[1,0],[2,0],[2,1],[2,2]]
        require([p["id"] for p in b]==expected, "missing fragment")
        if n<=REST:
            require(f["edges"]==([[0,0,1]] if n<=1 else [])+WALK, "wrong release")
        elif f["edges"]!=WALK:
            breaks.append(n-REST)
        for p in b:
            i,k = p["id"]
            check_box(p,[.45 if k==1 else .1,.85,.1] if i==2 else [.2,.2,.2])
            require(p["anchored"]==(i==2 or (i==0 and n<=1)), "wrong support state")
        if n in (0,REST,LAUNCH,420):
            clearance.append(min(sweep_margin(p,*ROUTE) for p in b))
        if n>=REST:
            speed = hypot(*f["v"][0])
            if speed>1e-6 and not moving:
                wakes.append(n-REST)
            moving = speed>1e-6
            require(abs(b[-4]["center"][1]-lane)<1e-6, "wrong ram lane")
            require(abs(f["impulse"]-MASS*(f["v"][0][0]-frames[n-1]["v"][0][0]))<1e-7,
                    "wrong horizontal impulse")
    require(min(clearance)>0, "path blocked")
    require(abs(frames[2]["v"][0][2]+9.81/60)<1e-9 and
            any(f["v"][0][2]>0 for f in frames[2:REST]), "no fall and rebound")
    require(dist(frames[REST]["boxes"][0]["center"],[-.6,0,.2])<1e-5,
            "fragment did not settle on the ground")
    require(dist(frames[REST]["boxes"][1]["center"],[-1.1,lane,.2])<1e-5,
            "wrong initial ram clearance")
    # A dead load of 884 kg on the two fixed piers includes their own weight.
    baseline = frames[REST]["reaction"]
    require(abs(baseline-884*9.81)<1e-6, "dead load")
    # Two shear joints in parallel, G = 400 MPa, patch 1.7 x .2 m,
    # 550 mm centre spacing. Average reactions alone could hide oscillations.
    stiffness = 2 * 4e8 * 1.7 * .2 / .55
    z = frames[REST]["boxes"][-2]["center"][2]
    for f in frames[180:]:
        require(abs(f["reaction"]-baseline-900)<.01 and
                abs(stiffness*(z-f["boxes"][-2]["center"][2])-900)<.01,
                "wrong live load or slab deflection")
    require(abs(frames[-1]["v"][0][0])<1e-6, "second rest missing")
    companion = dict(clearance=clearance[:2],load_n=900,
                     reaction_n=frames[-1]["reaction"]-baseline,error_n=.01)
    return wakes,breaks,companion


def first_kick(hit,miss):
    # Match the empty-lane friction impulse until the first strike.
    require(len(hit["kicks"])==len(miss["kicks"])==12, "incomplete substep record")
    first = None
    for n,(a,b) in enumerate(zip(hit["kicks"],miss["kicks"]),LAUNCH+1):
        require(len(a)==len(b)>0, "wrong substep count")
        for case,data in ((hit,a),(miss,b)):
            require(abs(sum(p for p,_ in data)-case["frames"][n]["impulse"])<1e-8,
                    "lost substep impulse")
        for k,((p,q),(u,v)) in enumerate(zip(a,b)):
            require(abs(u)<1e-8,"empty lane delivered a kick")
            if first is not None:
                continue
            require(abs(p+q-v)<1e-8, "unmatched strike")
            if p>1e-8:
                first = n
                prev = hit["frames"][n-1]
                x = prev["boxes"][1]["center"][0]
                speed = prev["v"][1][0]
                # During this approach the ram slides at the Coulomb limit.
                h = 1/(60*len(a))
                def front(j):
                    return x+.2+speed*j*h-.5*.35*9.81*h*h*j*(j+1)
                require(k>0 and front(k-1)<-.8<=front(k), "kick without contact")
    require(first is not None,"ram missed")
    return first


def measure(runs):
    hit,miss = runs
    wakes,breaks,companion = read(hit,0)
    quiet,unexpected,_ = read(miss,1)
    require(not quiet and not unexpected, "miss affected target or supports")
    require(max(dist(f["boxes"][0]["center"],miss["frames"][REST]["boxes"][0]["center"])
                for f in miss["frames"][REST:])<=.001, "miss control drift")
    n = first_kick(hit,miss)
    frames = hit["frames"]
    for f,g in zip(frames[:n],miss["frames"]):
        require(dist(f["v"][1],g["v"][1])<1e-8, "different ram launches")
    xyz = [f["boxes"][0]["center"] for f in frames[REST:n]]
    require(frames[-1]["boxes"][0]["center"][0]-xyz[0][0]>.001,
            "no lasting movement")
    record = dict(primary=dict(xyz=xyz,wake_steps=wakes,breaks=breaks,
                               strike=n-REST,impulse=frames[n]["impulse"],
                               velocity=frames[n]["v"][0][0]),companion=companion)
    grade("B5",**record)
    return [record]


def challenge(runs):
    frames = runs[0]["frames"]
    for obj,key,value in [
        (frames[REST]["boxes"][-1],"center",[.9,0,1.3]),
        (frames[200]["boxes"][0],"center",[-.59,0,.2]),
        (frames[210],"edges",[]),(frames[260],"reaction",8672.04),
        (frames[295]["v"][0],2,.01),(runs[0]["kicks"][4][0],1,1),
        (runs[1]["frames"][395]["v"][0],1,.01),
    ]:
        old,obj[key] = obj[key],value
        try:
            measure(runs)
        except ValueError:
            continue
        finally:
            obj[key] = old
        raise RuntimeError(f"accepted invalid aftermath {key}")


def scene(folder):
    return measure(json.loads((folder/"B5-4/aftermath.json").read_text()))[0]
