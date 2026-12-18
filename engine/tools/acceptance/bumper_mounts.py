"""V3 progressive cover release. Reconstruct load paths from exported edges."""
import json
from math import dist, isfinite, sqrt
from pathlib import Path

from contracts import require

CASES = [("l",0),("l",.1),("r",.1),("l",2),("r",2),("all",2)]


def area(rest, face):
    a,b,c = (rest[i] for i in face)
    u,v = ([x-y for x,y in zip(p,a)] for p in (b,c))
    return .5*sqrt(sum((u[i]*v[i-1]-v[i]*u[i-1])**2 for i in range(3)))


def reaches_seat(grip, links, n, failed, loads):
    # Only direct body clips serve as known anchors. Lamp connections
    # are checked at separation, never assumed to connect to the body.
    connected = set(grip)
    prev = 0
    while prev < len(connected):
        prev = len(connected)
        for i,link in enumerate(links):
            a,b = link["ends"]
            if b<n and i not in failed and not link["support"] and connected.intersection((a,b)):
                connected.update((a,b))
    # Above the 1 N reaction resolution used in the V3 mount control.
    return any(link["body"] and not link["support"] and link["ends"][0] in connected
               and i not in failed and abs(loads[i])>1 for i,link in enumerate(links))


def measure(t, side, stroke):
    require(t["side"]==side and abs(t["stroke"]-stroke)<1e-6,"wrong fixture")
    frames,n,links = t["frames"],t["cover"],t["links"]
    rest = frames[0]["p"]
    grips = t["grip"]
    require(len(frames)==401 and len(rest)>n>1 and t["faces"], "incomplete recording")
    axis = {"l":[1,0,0],"r":[-1,0,0],"all":[0,0,1]}[side]
    require(t["axis"]==axis,"wrong pull direction")
    require(grips==list(range(n)) if side=="all" else
            [t["names"][i] for i in grips]==["bpf3"+side,"bpf1"+side], "wrong grips")
    mounts = {i for i,b in enumerate(links) if b["ends"][1]>=n and not b["support"]}
    clips = {i for i in mounts if links[i]["body"] and
             (links[i]["site"] or "").startswith("bumper_F_bolt_")}
    require(len({links[i]["site"] for i in clips})>=4,"missing independent clips")
    remote = {i for i in mounts if rest[links[i]["ends"][0]][0]*axis[0]<-.1}
    areas = [area(rest,face) for face in t["faces"]]
    require(min(areas)>0,"missing material area")
    first, failed, lost = {}, set(), set()
    supported,active,unexplained = False,False,False
    for j,f in enumerate(frames):
        require(f["j"]==j and len(f["loads"])==len(links) and
                len(f["p"])==len(rest) and len(f["forces"])==len(grips) and
                all(isfinite(x) for x in f["loads"]) and
                all(len(p)==3 and all(map(isfinite,p)) for p in f["p"]+f["forces"]),
                f"invalid frame {j}")
        current = set(f["broken"])
        require(failed<=current<=set(range(len(links))) and
                lost<=set(f["lost"])<=set(range(len(areas))) and
                all(f["loads"][i]==0 for i in current), f"bad link or sheet state at {j}")
        if not j:
            require(not current and not f["lost"],"damage at rest")
        for i in clips & (current-failed):
            first.setdefault(links[i]["site"],j)
        # A fastener failure alone must never consume a collision face.
        # Triangle retirement can trail the edge failure by a step.
        for face in set(f["lost"])-lost:
            vertices = set(t["faces"][face])
            if not any(set(links[i]["ends"])<=vertices and
                       (links[i]["site"] or "").startswith("sheet_bumper_F_")
                       for i in current):
                unexplained = True
        failed,lost = current,set(f["lost"])
        if stroke and 0<j<=200:
            active |= any(any(force) for force in f["forces"])
        else:
            require(not any(any(force) for force in f["forces"]), "tool still forcing release")
        if first and j>min(first.values()) and len(first)==1 and not supported:
            supported = reaches_seat(grips,links,n,failed,f["loads"])
    require(active==bool(stroke),"missing tool force")
    retained = 100*(1-sum(areas[i] for i in lost)/sum(areas))
    issues = []
    if unexplained:
        issues.append("collision face lost without a broken sheet edge")
    if stroke<1:
        if failed or lost:
            issues.append("failure on the unloaded or short-stroke control")
    elif side!="all":
        if len(set(first.values()))<2:
            issues.append("direct clips did not fail progressively")
        if not supported:
            issues.append("no surviving loaded clip path after first release")
        if not remote or remote & failed:
            issues.append("missing or released opposite corner")
    else:
        if mounts-failed:
            issues.append(f"{len(mounts-failed)} tensile restraints survived")
        if len(set(first.values()))<2:
            issues.append("no progressive release on broad pull")
        if any(dist(frames[-1]["p"][a],frames[-1]["p"][b])<=dist(rest[a],rest[b])
               for a,b in (links[i]["ends"] for i in mounts)):
            issues.append("cover did not separate from each mounting seat")
        if lost or failed-mounts:
            issues.append(f"distributed pull damaged sheet or stops and lost {100-retained:.2f}% of original sheet")
    return dict(issues=issues,sites=first,remaining=len(mounts-failed),
                retained=retained,areas=areas,supported=supported)


def render(folder):
    runs = json.loads((folder/"bumper_mounts.json").read_text())
    require(len(runs)==len(CASES),"missing trial")
    records = [measure(t,*case) for t,case in zip(runs,CASES)]
    # Preserve the final pose while removing evidence for each claim.
    for i in (1,3,5):
        original = runs[i]
        if records[i]["issues"]:
            continue
        altered = dict(original,frames=[dict(f) for f in original["frames"]])
        if i==1:
            for f in altered["frames"][1:]:
                f["lost"] = [0]
        elif i==3:
            for f in altered["frames"]:
                f["loads"] = [0]*len(f["loads"])
        else:
            # Leave one hidden tether to a body anchor.
            tether = next(k for k,b in enumerate(original["links"])
                          if b["body"] and not b["support"])
            for f in altered["frames"]:
                f["broken"] = [k for k in f["broken"] if k!=tether]
        if not measure(altered,*CASES[i])["issues"]:
            raise RuntimeError(f"accepted corrupt bumper trial {i}")
    (folder/"observations.json").write_text(json.dumps(records))
    template = Path(__file__).resolve().parents[1]/"physics-lab/bumper_mounts.html"
    for t,r in zip(runs,records):
        t.update(r)
        for f in t["frames"]:
            del f["loads"]
    (folder/"index.html").write_text(template.read_text().replace("__RUNS__",json.dumps(runs)))
    issues = [f"{s}/{x} m · {msg}" for (s,x),r in zip(CASES,records) for msg in r["issues"]]
    require(not issues, " | ".join(issues))
