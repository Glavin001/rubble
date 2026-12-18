"""Stock kit mirror. Trace every mounting edge and both hinge groups."""
import json
from math import atan2, cos, dist, hypot, isfinite, radians, sin
from pathlib import Path

from contracts import require

PINS = [{(j,k) for k in range(6,10)} for j in (0,1)]
DETENT = (3,8)
ALL = PINS[0] | PINS[1] | {DETENT,(5,7),(3,6)}


def fold(p):
    # Relative yaw of the physical housing and door, independent of vehicle yaw.
    def yaw(i,j):
        return atan2(p[i][2]-p[j][2], p[i][0]-p[j][0])
    return yaw(3,1) - yaw(7,8)


def measure(t, side, mode):
    require((t["side"],t["mode"])==(side,mode), "wrong trial")
    links = [tuple(edge) for edge in t["links"]]
    require(len(links)==11 and set(links)==ALL, "missing mirror link or extra tether")
    require(len(t["faces"])==8 and len({tuple(sorted(f)) for f in t["faces"]})==8,
            "wrong housing topology")
    frames = t["frames"]
    post = t["post"]
    sign = 1 if side=="l" else -1
    if mode=="peel":
        require(post is None, "unexpected post")
    else:
        x = 1.12 if mode=="clip" else 1.30
        require(abs(post[0]-sign*x)<1e-6 and t["range"]>0, "wrong post offset")
    require(len(frames)==(401 if mode=="peel" else 801),"missing steps")
    previous = set()
    contact = partial = False
    for j,f in enumerate(frames):
        p = f["p"]
        require(j==f["j"] and len(p)==10 and all(len(v)==3 and all(map(isfinite,v)) for v in p),
                "malformed motion")
        require(all(0<=i<11 for i in f["broken"]), "unknown link")
        failed = {links[i] for i in f["broken"]}
        require(previous<=failed and (j or not failed),"reattachment or broken at rest")
        if post:
            contact |= any(hypot(x-post[0],z-post[2])-.127 <= t["range"] for x,y,z in p[:6])
            require(not failed or (mode=="clip" and contact and failed=={DETENT}),
                    "failure without contact or wrong hardware")
        else:
            # A single broken link alone cannot prove the loaded hinge
            # has separated. All four pin links must have released.
            partial |= any(pin<=failed and not (other & failed)
                           for pin,other in (PINS,PINS[::-1]))
        previous = failed
    if post:
        # Use the existing kit_mirror unloaded allowance as the angular floor.
        # The mirror must turn rearward beyond that range on actual contact.
        rest = fold(frames[0]["p"])
        angles = [sign*(rest-fold(f["p"])) for f in frames]
        turns = [atan2(sin(a),cos(a)) for a in angles]
        require((max(turns)>radians(2) if mode=="clip" else max(map(abs,turns))<radians(2)),
                "detent alone cannot demonstrate rearward folding")
        require(contact==(mode=="clip") and previous==({DETENT} if contact else set()),
                "wrong post engagement")
    else:
        require(partial and previous==ALL and dist(p[3],p[7])>.40,
                "missing sequential release or hidden tether")


def render(folder):
    raw = (folder/"kit_mounts.json").read_text()
    runs = json.loads(raw)
    require(len(runs)==6,"missing mirror trial")
    for i,run in enumerate(runs):
        measure(run,"lr"[i//3],("miss","clip","peel")[i%3])
    for i,j,bad in [(0,300,[0]),(1,1,[runs[1]["links"].index([3,8])]),(2,400,[])]:
        f = runs[i]["frames"][j]
        old,f["broken"] = f["broken"],bad
        try:
            measure(runs[i],"l",runs[i]["mode"])
        except ValueError:
            continue
        finally:
            f["broken"] = old
        raise RuntimeError(f"accepted corrupt mirror trial {i} at {j}")
    # A successful detent event over the untouched trajectory is insufficient.
    frozen = dict(runs[1],frames=[dict(f,p=g["p"]) for f,g in
                                 zip(runs[1]["frames"],runs[0]["frames"])])
    try:
        measure(frozen,"l","clip")
    except ValueError:
        pass
    else:
        raise RuntimeError("accepted a detent event without folding")
    template = Path(__file__).resolve().parents[1]/"physics-lab/kit_mounts.html"
    (folder/"index.html").write_text(template.read_text().replace("__RUNS__",raw))
