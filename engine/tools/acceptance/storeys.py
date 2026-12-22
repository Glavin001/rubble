"""B7. Small CPU bay with a single removal, measured contact and three levels."""
import json
from contracts import require
from evidence import grade

DT, CUT = 1/90000, 1500
CASES = dict(critical=[[3,0],[3,2]], partial=[[2,0],[2,2]], infill=[[3,3]],
             left=[[3,0]], right=[[3,2]])
EDGES = {(b,k,k+1) for b in (1,2,3) for k in (0,1,2)}


def mass(i):
    return (.16-.04*i)*2*.3*.16*2000


def fall(n):
    return .5*9.81*DT**2*n*(n+1)


def read(run, name):
    require(run["name"]==name, "wrong storey control")
    frames = run["frames"]
    times = [f["n"] for f in frames]
    require(times==sorted(set(times)) and times[-1]==48000 and
            set(range(0,48001,150)) | set(range(CUT+1,CUT+300)) <= set(times),
            "missing 60 Hz frames or initial response")
    lost, moving, hit, kick = [[None]*3 for _ in range(4)]
    lean = 0.
    old = EDGES
    last = frames[0]
    for f in frames:
        n = f["n"]
        removed = CASES[name] if n>CUT else []
        require(f["removed"]==removed, "unexpected direct cut")
        edges = set(map(tuple, f["edges"]))
        require(edges<=old and all([b,a] not in removed and [b,c] not in removed
                                   for b,a,c in edges), "invalid support graph")
        old = edges
        for i in range(3):
            b = i+1
            held = (b,0,1) in edges or (b,1,2) in edges
            require(held==f["held"][i], "support flag disagrees with surviving bonds")
            if not held and lost[i] is None:
                lost[i] = n
            z = f["drop"][i]
            if z>.001 and moving[i] is None:
                require(not held and f["vel"][i]<0, "motion without release")
                moving[i] = n
            gap = .08 - z + (f["drop"][i-1] if i else 0.)
            j = f["impulse"][i]
            require(gap>-.001 and j>=last["impulse"][i]-1e-9, "overlap or tensile contact")
            if hit[i] is None and j>1e-9:
                require(abs(gap)<.0001 and abs(j-f["incoming"][i])<1e-8,
                        "unmatched first strike")
                if i:
                    # Receiver was static at the previous step. Its impulse
                    # must also agree with its mass and measured velocity.
                    require(abs(mass(i-1)*f["vel"][i-1]+j)<1e-8, "receiver did not take the load")
                hit[i], kick[i] = n, j
            if kick[i] is not None:
                require(abs(f["incoming"][i]-kick[i])<1e-8, "first strike changed")
        if abs(f["tilt"][2])>abs(lean):
            lean = f["tilt"][2]
        last = f
    count = {"critical":3, "partial":2}.get(name,0)
    require(abs(last["work"])<.001*sum(mass(i)*9.81*.08*(i+1)
                                     for i in range(count))+1e-10, "excess contact work")
    for track in (lost,moving,hit):
        require([t is not None for t in track]==[i<count for i in range(3)],
                "incorrect propagation extent")
    if count:
        require(lost[count-1]==CUT+1, "wrong initiating release")
        # The first fall is ballistic down to the prestressed next panel.
        gap = .08 - frames[0]["drop"][count-1] + frames[0]["drop"][count-2]
        t = hit[count-1] - CUT - 1
        require(fall(t-1)<=gap<fall(t), "incorrect first contact step")
        for f in frames:
            if CUT < f["n"] < hit[count-1]:
                t = f["n"]-CUT
                dz = f["drop"][count-1]-frames[0]["drop"][count-1]
                require(abs(dz-fall(t))<1e-10, "wrong free fall")
        for i in range(count):
            require(lost[i]<moving[i]<hit[i], "bad support loss, fall or strike order")
            if i:
                require(hit[i]<lost[i-1] and set(range(hit[i],hit[i]+60))<=set(times),
                        "failure before load transfer or missing strike interval")
    # Lean is signed toward the missing support. Positive slope drops the left end.
    return dict(chain=[[i+1,lost[i],moving[i],hit[i]] for i in reversed(range(count))],
                transfers=[[i+1,i,hit[i],kick[i]] for i in reversed(range(1,count))],
                survivors=sum(last["held"]),lean=-lean,
                cuts=sorted({b for b,_ in last["removed"]}),
                impacts=[[i+1,hit[i]] for i in reversed(range(count))])


def measure(runs):
    require(len(runs)==5, "missing storey control")
    c,p,f,l,r = [read(run,name) for run,name in zip(runs,CASES)]
    require(abs(l["lean"]+r["lean"])<1e-10, "asymmetric cantilever response")
    # First step after removing one pier. Its missing half-weight reaction
    # gives torque W*w/2 about the centre. I_y = m*(w²+h²)/3.
    angle = 9.81*.08/2 * DT**2 * 3/(.08**2+.08**2)
    for sign, run in zip((1,-1),runs[3:]):
        first = next(f for f in run["frames"] if f["n"]==CUT+1)
        require(abs(first["tilt"][2]-sign*angle)<1e-13, "incorrect release torque")
    record = dict(primary=dict(chain=c["chain"],transfers=c["transfers"],
                               survivors=[t["survivors"] for t in (f,p,c)],
                               lean=[l["lean"],r["lean"]]),
                  companion=dict(cut_storeys=c["cuts"],impacted=c["impacts"]))
    grade("B7", **record)
    return [record]


def challenge(runs):
    landing = next(f for f in runs[0]["frames"] if f["incoming"][2]>0)
    for f,key,value in [(landing,"incoming",[0]*3),(landing,"vel",[0]*3),(landing,"removed",[[1,0],[2,0],[3,0]]),
                        (landing,"held",[False]*3),(landing,"drop",[0]*3),
                        (runs[1]["frames"][-1],"edges",[]),
                        (runs[3]["frames"][11],"tilt",[0]*3)]:
        original, f[key] = f[key], value
        try:
            measure(runs)
        except ValueError:
            continue
        finally:
            f[key] = original
        raise RuntimeError(f"accepted corrupt storey {key}")


def scene(folder):
    return measure(json.loads((folder / "B7-2/storeys.json").read_text()))[0]
