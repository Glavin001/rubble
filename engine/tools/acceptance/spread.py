"""B8 component only. Cross-building damage does not certify active scale."""
from math import dist, pi, sin
from contracts import require
from evidence import source
from route import check_box, sweep_margin

CASES = [(3,0,12),(3,.8,12),(4,0,12),(4,.8,12),(3,0,.1)]
DT = 1e-5


def stock(i,k,offset):
    floor, part = divmod(k,5)
    half = .15 if i==0 else .2
    y = i*offset + (0 if not part else (half+.06)*(-1 if part<=2 else 1))
    leg = part in (1,3)
    return ([i*.6,y,.32*(floor+1)-(.16 if leg else 0)],
            [.1,.06 if part else half,.10 if leg else .06])


def read(r,case):
    level,offset,speed = case
    require((r["level"],r["offset"],r["speed"])==case and r["strike"]==102, "wrong loading")
    near = offset==0 and speed==12
    frames = r["frames"]
    times = [f["n"] for f in frames]
    require(times==sorted(set(times)) and times[-1]==10000 and
            set(range(0,10001,100)) | {102} <= set(times), "missing transfer samples")
    k = 5*(level-1)
    ids = [[0,k],[1,k]]
    loss = [None,None]
    route = []
    hit = r["hit"]
    require((hit is not None)==near, "wrong contact control")
    launch = next(f for f in frames if f["n"]==2000)
    for f in frames:
        n = f["n"]
        entire = n in (0,10000)
        boxes = f["boxes"]
        wanted = [[i,j] for i in (0,1) for j in range(25)] if entire else ids
        require([b["id"] for b in boxes]==wanted, "missing slab or frame")
        for b in boxes:
            i,j = b["id"]
            pos,half = stock(i,j,offset)
            check_box(b,half)
            if n==0 or j!=k:
                require(b["anchored"] and dist(pos,b["center"])<.001, "wrong stock or remote motion")
        a,b = [boxes[i*25+k if entire else i] for i in (0,1)]
        for i,panel in enumerate((a,b)):
            if not panel["anchored"] and loss[i] is None:
                loss[i] = n
            require(panel["anchored"]==(loss[i] is None), "support restored")
        require(sorted(f["broken"])==[[i,k,k+d] for i,t in enumerate(loss)
                                     if t is not None for d in (2,4)], "wrong failed joints")
        # Integrate the prescribed half-sine using the force at step start.
        expected = sum(sin(pi*u/200) for u in range(1,min(200,n-100))) * pi*14.4*speed/400
        require(abs(expected-f["external"])<1e-8, "incorrect applied impulse")
        if entire:
            route.append(min(sweep_margin(p,(.6,offset,.32*level),(.05,.05,.12)) for p in boxes))
        if not near or n<hit["step"]:
            require(abs(f["impulse"])<1e-9 and abs(f["v"][1][0])<1e-9, "B directly loaded")
        if n>=2000 and speed==12:
            # A is clear of its piers here. Its only subsequent horizontal
            # impulse must be the reaction to the measured transfer.
            vx,_,vz = launch["v"][0]
            require(abs(14.4*(vx-f["v"][0][0])-f["impulse"])<1e-7, "unbalanced transfer")
            if not near or n<hit["step"]:
                t = n-2000
                x,_,z = launch["boxes"][0]["center"]
                require(abs(a["center"][0]-x-t*DT*vx)<1e-9 and
                        abs(a["center"][2]-z-t*DT*vz+.5*9.81*DT**2*t*(t+1))<1e-9,
                        "fragment did not follow ballistic flight")
    require(route[0]<0 and (route[1]>.01 if near else route[1]<0), "wrong passage state")
    require(abs(f["work"])<.001*.5*14.4*speed**2, "excess contact work")
    require((loss[0] is not None)==(speed==12) and (loss[1] is not None)==near,
            "wrong fracture control")
    if not near:
        return None
    step = hit["step"]
    require(r["strike"]<loss[0]<2000<step<loss[1], "wrong transfer order")
    strike = next((f for f in frames if f["n"]==step),None)
    require(strike is not None and hit["touch"]==ids, "wrong contact pair")
    j = strike["impulse"]
    require(j>0 and dist(hit["j"],[-j,j])<1e-8 and
            dist(hit["v0"],[launch["v"][0][0],0])<1e-8, "incorrect impulse")
    for i,mass in enumerate((14.4,19.2)):
        require(abs(mass*(strike["v"][i][0]-hit["v0"][i])-hit["j"][i])<1e-8,
                "first kick disagrees with momentum")
    # Name the two observed parties independently of the structural inventory.
    key = lambda i,j: f"{i}/{j}"
    a,b = [key(*pair) for pair in hit["touch"]]
    primary = dict(storeys=[5,5],strike_a=r["strike"],hit_b=[key(1,k),step,j],
                   failed_b=[key(1,k),loss[1]],routes=route)
    companion = dict(fragments=[key(0,k)],hit=[a,b,step,j],member_ids=[key(1,k)])
    source(primary,**companion)
    return dict(primary=primary,companion=companion)


def measure(runs):
    require(len(runs)==len(CASES), "need both levels, misses and light pulse")
    records = [read(r,case) for r,case in zip(runs,CASES)]
    for near,far in ((runs[0],runs[1]),(runs[2],runs[3])):
        for f,g in zip(near["frames"],far["frames"]):
            if f["n"]>=near["hit"]["step"]:
                break
            require(f["n"]==g["n"] and dist(f["v"][0],g["v"][0])<1e-9, "changed launch")
    return [r for r in records if r]


def challenge(runs):
    a,b = runs[:2]
    for target,key,value in [
        (a["hit"],"touch",[[0,5],[1,10]]),(a["hit"],"j",[-1,1]),
        (a["frames"][-1],"broken",[]),(b["frames"][-1],"impulse",1),
        (a["frames"][-1]["boxes"][35],"center",[.6,0,.96]),
        (a["frames"][-1],"external",1),(a["frames"][-1],"impulse",1),
    ]:
        original,target[key] = target[key],value
        try:
            measure(runs)
        except ValueError:
            continue
        finally:
            target[key] = original
        raise RuntimeError(f"accepted corrupted transfer {key}")
