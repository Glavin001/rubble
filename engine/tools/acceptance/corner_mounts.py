"""A complete kit assembly exercises real mounts. The rated coupon supplies the
closed-form comparison separately. No fitted failure time or crash force."""
import json
from math import atan2, cos, dist, hypot, isfinite, radians, sin
from pathlib import Path

import attachments
import bumper_mounts as cover
from contracts import require

COVER = "bumper_F"
STEEL = "bumper_beam_F"


def sites(data, a, b):
    return {i for i,k in enumerate(data["links"])
            if {data["owners"][n] for n in k["ends"]} == {a,b}}


def inspect(data, frames, count):
    faces, sheet = data["faces"],data["sheet"]
    require(len(frames)==count, "missing steps")
    broken,lost,torn = set(),set(),set()
    for j,f in enumerate(frames):
        require(f["j"]==j and len(f["p"])==len(data["names"]) and
                all(len(p)==3 and all(map(isfinite,p)) for p in f["p"]), f"invalid motion at {j}")
        for last,key,inventory in [(broken,"broken",data["links"]),(lost,"lost",faces),
                                   (torn,"torn",sheet)]:
            require(last<=set(f[key]) and all(0<=k<len(inventory) for k in f[key]) and
                    (j or not f[key]),f"wrong {key} at {j}")
        for i in set(f["lost"])-lost:
            require(any(set(sheet[k])<=set(faces[i]) for k in f["torn"]),
                    f"face {i} retired at step {j} without physical sheet rupture")
        broken,lost,torn = map(set,(f["broken"],f["lost"],f["torn"]))
    return broken


def peel(t, result):
    # Identify the primary and backup sites by the actual two tool grips.
    # Tension is negative in ExplicitBeams. Demand a measured increase,
    # resolved to 1 N, before the backup fails, not just connectivity.
    sites_at_grip = []
    for grip in t["grip"]:
        at = {i for i,k in enumerate(t["links"]) if k["ends"][0]==grip
              and k["body"] and not k["support"]}
        require(at,"missing direct mount")
        sites_at_grip.append(at)
    primary,backup = sites_at_grip
    f = t["frames"]
    def release(indices):
        return next((j for j,x in enumerate(f) if indices<=set(x["broken"])),None)
    j,k = release(primary),release(backup)
    require(j and k and j==min(result["sites"].values()) and k>j+1,
            "primary must release before backup")
    require(any(-f[z]["loads"][i]>max(0,-f[j-1]["loads"][i])+1
                for z in range(j+1,k) for i in backup), "backup never took up tension")
    return f"Loaded clip released at {j/2:g} ms. Backup tension rose before release at {k/2:g} ms."


def scrape(data, r, side, hit, failed):
    sign = r["sign"]
    near = "mirror_"+side
    far = "mirror_"+("r" if side=="l" else "l")
    post,frames = r["post"],r["frames"]
    require(abs(post[0]-sign*(.82 if hit else 1.30))<1e-6 and r["stroke"]==0 and
            0<data["range"]<.1, "wrong post")
    owners,names = data["owners"],data["names"]
    contacts = {}
    for j,f in enumerate(frames):
        for owner,(x,y,z) in zip(owners,f["p"]):
            if 0<=y<=3 and hypot(x-post[0],z-post[2])-.127<=data["range"]:
                contacts.setdefault(owner,j)
        require(not f["broken"] or contacts, "release before impact")
    hood_id=names.index("hd1c")
    dz = frames[1]["p"][hood_id][2]-frames[0]["p"][hood_id][2]
    # One 0.5 ms drift starts with the commanded 50 km/h.
    require(abs(dz-50/3.6*.0005)<.00001, "wrong launch speed")
    if not hit:
        require(not contacts and not failed and not frames[-1]["torn"], "damage on miss")
        return "Post cleared the corner. All mounts held."
    mount = sites(data,near,"other")
    opposite = sites(data,far,"other")
    clips = sites(data,COVER,"body")
    require({near,"headlamp_"+side,COVER}<=contacts.keys() and far not in contacts,
            "post did not scrape the loaded corner and mirror")
    require(not opposite & failed and mount & failed and clips & failed,
            "missing local release or remote mirror damage")
    require(sites(data,"headlamp_"+side,"body") & failed and
            not sites(data,"headlamp_"+far[-1],"body") & failed, "wrong lamp response")
    for i in clips & failed:
        require(any(owners[a]==COVER and frames[0]["p"][a][0]*sign>0
                    for a in data["links"][i]["ends"]), "opposite clips released")
    def yaw(f):
        def angle(a,b):
            p,q = (f["p"][names.index(n)] for n in [a,b])
            return atan2(p[2]-q[2],p[0]-q[0])
        return angle("m"+side+"3","m"+side+"1")-angle("df"+side+"10","df"+side+"s2")
    rest = yaw(frames[0])
    if mount<=failed:
        a,b = (names.index(n) for n in ("m"+side+"3","df"+side+"10"))
        require(dist(frames[-1]["p"][a],frames[-1]["p"][b])>.4,"mirror still tethered")
        return "Mirror separated. Far mirror held."
    angles = [sign*(rest-yaw(f)) for f in frames]
    require(max(atan2(sin(x),cos(x)) for x in angles)>radians(2),
            "link release without rearward fold")
    return "Mirror folded and remained attached. Far mirror held."


def measure(d):
    require(len(d["runs"])==8 and len(d["panels"])==len(d["pulls"])==6,
            "missing attachment trial")
    links,names = d["links"],d["names"]
    require(len(names)==len(set(names))==len(d["owners"]),"ambiguous node ownership")
    hood = sites(d,"hood","body")
    latch = {i for i in hood if links[i]["site"]=="hood_latch"}
    require(len(latch)==4 and len(hood)==10 and
            all("hd1c" in [names[a] for a in links[i]["ends"]] for i in latch),
            "missing hood striker or hinges")
    require(len(sites(d,STEEL,"body"))>=2 and len(sites(d,COVER,"body"))>=4,
            "missing reinforcement or cover mount")
    for part in set(d["owners"])-{"other","body"}:
        require(any(all(d["owners"][i]==part for i in face) for face in d["faces"]),
                "missing collision surface for "+part)
    for side in "lr":
        lamp = "headlamp_"+side
        require(sites(d,lamp,COVER) and sites(d,lamp,"body") and
                len(sites(d,"mirror_"+side,"other"))==10 and
                sum(links[i]["site"]=="hood_hinge_"+side for i in hood)==3,
                "missing lamp, hinge or tensile mirror anchors")
    all_cover = {i for i,k in enumerate(links) if COVER in [d["owners"][a] for a in k["ends"]]}
    require({tuple(sorted(d["names"][i] for i in face)) for face in d["faces"]
             if all(d["owners"][i]==COVER for i in face)}
            =={tuple(sorted(d["pulls"][0]["names"][i] for i in face))
               for face in d["pulls"][0]["faces"]}, "inconsistent cover inventory")
    notes = []
    for frames,t,case in zip(d["panels"],d["pulls"],cover.CASES):
        result = cover.measure(t,*case)
        require(not result["issues"]," / ".join(result["issues"]))
        failed = inspect(d,frames,401)
        require(failed<=all_cover,"independent body mount failed on cover pull")
        common = [(i,names.index(n)) for i,n in enumerate(t["names"][:t["cover"]])]
        require(all(all(f["p"][i]==g["p"][k] for i,k in common)
                    for f,g in zip(t["frames"],frames)), "cover and assembly motion disagree")
        # Both captures must describe the same releases at the same steps.
        match = {(k["site"],frozenset(t["names"][a] for a in k["ends"])):i
                 for i,k in enumerate(t["links"]) if not k["support"] and k["ends"][1]>=t["cover"]}
        pairs = {k:match[(links[k]["site"],frozenset(names[a] for a in links[k]["ends"]))]
                 for k in all_cover}
        require(len(pairs)==len(match) and all(
            {pairs[k] for k in g["broken"]}==set(f["broken"]) & set(match.values())
            for f,g in zip(t["frames"],frames)),"cover attachment mismatch")
        side,stroke = case
        if side=="all":
            require(failed==all_cover and not frames[-1]["lost"],"hidden tether or lost sheet")
            notes.append("Cover separated intact. Both lamps and steel supports held.")
        elif stroke<1:
            require(not failed and not frames[-1]["torn"],"failure under light pull")
            notes.append("All mounts held. The cover stayed intact.")
        else:
            notes.append(peel(t,result))
    for i,r in enumerate(d["runs"]):
        mode = i%4
        fs = r["frames"]
        failed = inspect(d,fs,801 if mode>=2 else 601)
        require(r["sign"]==(1 if i<4 else -1) and len(r["work"])==3 and
                all(map(isfinite,r["work"])),"wrong direction or incomplete contact ledger")
        if mode>=2:
            notes.append(scrape(d,r,"lr"[i//4],mode==3,failed))
            continue
        require(r["post"] is None and abs(r["stroke"]-(.75 if mode else .15))<1e-6 and
                failed==(latch if mode else set()) and not fs[-1]["lost"],
                "latch or hinge response incorrect")
        a,b = map(names.index,["hd1c","b7c"])
        # Compare lateral travel relative to the receiver. A driven car
        # translating as a unit must not pass as a released striker.
        x = [r["sign"]*(f["p"][a][0]-f["p"][b][0]) for f in fs]
        travel = max(x)-x[0]
        require(travel>.001,"no resolved striker motion")
        if mode:
            require(travel>short_travel+.001,"release did not increase travel")
        else:
            short_travel = travel
        notes.append("Latch released. Both hinges held." if mode else "Latch and hinges held.")
    return notes


def scene(folder):
    # The kit has different spring ratings. Use the calibrated control for
    # the exact force/extension comparison, after verifying the full kit.
    corner, = folder.glob("V3-*/corner_mounts.json")
    coupon, = folder.glob("V3-*/attachments.json")
    measure(json.loads(corner.read_text()))
    a,b = json.loads(coupon.read_text())
    attachments.measure(b,-1)
    return attachments.measure(a,1)


def challenge(d):
    """Keep the visible final pose. Remove the evidence for each claim."""
    def reject(call):
        try:
            call()
        except ValueError:
            return
        raise RuntimeError("accepted corrupt corner trajectory")
    r = d["runs"][3]
    reject(lambda: scrape(d,r,"l",True,set(r["frames"][-1]["broken"])-sites(d,"mirror_l","other")))
    frames = d["panels"][5]
    reject(lambda: inspect(d,frames[:-1]+[dict(frames[-1],lost=[0])],401))
    run = d["pulls"][3]
    altered = dict(run, frames=[dict(f,loads=[0]*len(f["loads"])) for f in run["frames"]])
    reject(lambda: peel(altered,cover.measure(run,*cover.CASES[3])))
    latch = d["runs"][1]
    # Simulate the filmed pose while the latch never let go.
    old = latch["frames"]
    latch["frames"] = [dict(f,broken=[]) for f in old]
    try:
        reject(lambda: measure(d))
    finally:
        latch["frames"] = old


def render(folder):
    d = json.loads((folder/"corner_mounts.json").read_text())
    notes = measure(d)
    challenge(d)
    # Only the drawing is sampled and rounded. Keep all state transitions,
    # full recording, stroke and work accessible for inspection.
    runs = []
    for t,frames in zip(d.pop("pulls"),d.pop("panels")):
        runs.append(dict(frames=frames,stroke=t["stroke"],post=None,
                         grip=[d["names"].index(t["names"][i]) for i in t["grip"]]))
    runs.extend(d["runs"])
    for i,(r,note) in enumerate(zip(runs,notes)):
        r["note"]=note
        if i>=6:
            r["grip"]=[] if r["post"] else [d["names"].index("hd1c")]
        last = None
        frames = []
        for f in r["frames"]:
            state = (f["broken"],f["lost"],f["torn"])
            event = last != state
            if event or f["j"]%8==0:
                frames.append(dict(f,event=event,p=[[round(x,4) for x in v] for v in f["p"]]))
            last = state
        r["frames"]=frames
    d["runs"]=runs
    template = Path(__file__).resolve().parents[1]/"physics-lab/corner_mounts.html"
    (folder/"index.html").write_text(template.read_text().replace("__RUNS__",json.dumps(d,separators=(",",":"))))
