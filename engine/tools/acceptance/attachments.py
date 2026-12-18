"""V3. Verify every 0.5 ms sample before drawing the two-path cover test."""
import json
from math import isfinite
from pathlib import Path

from contracts import require
from evidence import grade

END = 4472
ROLES = ("body", "backup", "cover")
MOUNTS = [[j+a,j+b] for j in range(0,12,3) for a,b in [(0,2),(1,2),(0,1)]]
PLATES = [[j+3*a,j+3*b] for j in (2,1) for a,b in [(0,1),(1,2),(2,3),(3,0),(0,2)]]
FACES = [[j,j+3,j+6] for j in (2,1)] + [[j,j+6,j+9] for j in (2,1)]


def command(j):
    if not 1 <= j <= END:
        return 0
    targets = (0,400,800,0,1400)
    i,k = divmod(j-1,1200)
    return targets[i] + (targets[i+1]-targets[i])*min(1,(k+1)/1000)


def balance(prev, f, side):
    # Per corner, solve the 2-DOF axial impulse balance. In centred damping
    # each active spring reacts to half the change in relative velocity.
    # h/m = 0.0005/0.25, damping factors h*c/(2m) = .075 and .15.
    c,b,m = prev["reaction"][:3]
    db = .002*(b-m)
    dc = .002*(side*f["load"]/4-c-b)
    damp = prev["step"] > 0
    clip = .075*dc if damp and 0 not in prev["broken"] else 0
    bolt = .15*(dc-db) if damp and 1 not in prev["broken"] else 0
    for i, dv in [(1,.85*db+bolt),(2,dc-clip-bolt)]:
        # A few f32 rounding steps at up to 10 m/s and 1.2 m.
        require(abs(f["vz"][i]-prev["vz"][i]-side*dv) < 4e-6 and
                abs(f["z"][i]-prev["z"][i]-.0005*f["vz"][i]) < 3e-7,
                f"wrong impulse or displacement at {f['step']}")


def measure(run, side):
    frames, edges, rest = run["frames"], run["edges"], run["rest"]
    require(run["side"] == side and len(frames) == END+241, "missing cover trial")
    require(edges == MOUNTS + PLATES and sorted(run["faces"]) == sorted(FACES),
            "unexpected mount, sheet beam or face")
    corners = [(-.1,-.05),(.1,-.05),(.1,.05),(-.1,.05)]
    require(len(rest) == 12 and all(len(p)==3 and
            max(abs(a-b) for a,b in zip(p,(*corners[i//3],side*(i%3-2)*.125)))<1e-8
            for i,p in enumerate(rest)), "wrong corner geometry")
    release = []
    for j,f in enumerate(frames):
        z,v,r = f["z"],f["vz"],f["reaction"]
        require(f["step"]==j and abs(side*f["load"]-command(j))<.0002 and
                f["live"] == [0,1,2,3], f"missing sample, load or sheet at {j}")
        for a in [z,v,r]:
            require(len(a)==12 and all(map(isfinite,a)) and a==a[:3]*4,
                    f"asymmetric or invalid corner at {j}")
        require(z[0]==-.25*side and v[0]==0, "anchor moved")
        if not j:
            require(z==[p[2] for p in rest] and not any(v+r), "bad initial conditions")
        else:
            balance(frames[j-1],f,side)
        # Independent Hooke + dashpot force from measured extension.
        # 0.002 N covers f32 subtraction at 0.25 m with k <= 50 kN/m.
        for k,(a,b) in enumerate(MOUNTS[:3]):
            tension = (25000 if k==0 else 50000)*(
                side*(z[b]-z[a]+.003*(v[b]-v[a]))-.125*(b-a))
            limit = (75,300,10000)[k]
            if k in f["broken"] and k>=len(release):
                require(k==len(release)<2 and tension>=limit-.002, "premature release")
                release.append(j)
            require((r[k]==0 if k<len(release) else
                     abs(tension-r[k])<.002 and abs(tension)<=limit+.002),
                    f"wrong mount reaction at {j}")
        require(f["broken"]==[i for i in range(12) if i%3<len(release)],
                f"unexplained failure or reattachment at {j}")
    require(len(release)==2 and frames[END]["vz"][2]*side>0 and
            all(f["vz"][2]==frames[END]["vz"][2] for f in frames[END:]),
            "incomplete release or hidden restraint")
    # All four sites were independently accounted for before collapsing
    # repeated parallel edges to the shared part-level V3 contract.
    reactions, links = [], []
    for j in (1200,2400,END):
        f = frames[j]
        reactions.append([sum(f["reaction"][i::3]) for i in (0,1)])
        paths = {(ROLES[a%3],ROLES[b%3]) for i,(a,b) in enumerate(edges)
                 if i not in f["broken"] and a%3!=b%3}
        links.append([list(pair) for pair in sorted(paths)])

    def area(face):
        (x,y,_),(u,v,_),(p,q,_) = [rest[i] for i in face]
        return abs((u-x)*(q-y)-(p-x)*(v-y))/2

    areas = [sum(area(run["faces"][i]) for i in frames[j]["live"])
             for j in (0,1200,2400,END)]
    values = dict(primary=dict(reactions=reactions, links=links, area=areas),
                  companion=dict(extension_mm=[1000*side*frames[j]["z"][2] for j in (1200,2400,3600)],
                                 release_n=[side*frames[j]["load"] for j in release]))
    grade("V3",**values)
    return values


def challenge(run):
    """Counterexamples with the correct final pose and plausible forces."""
    for i,key,bad in [(700,"live",[0,1,2]), (1900,"broken",[]),
                      (2400,"reaction",[0,0,200]*4), (4660,"vz",[0,0,0]*4),
                      (None,"edges",run["edges"]+[[0,2]])]:
        obj = run if i is None else run["frames"][i]
        old, obj[key] = obj[key], bad
        try:
            measure(run,run["side"])
        except ValueError:
            continue
        finally:
            obj[key] = old
        raise RuntimeError(f"accepted corrupted cover {key} at {i}")


def render(folder):
    data = (folder / "attachments.json").read_text()
    trials = json.loads(data)
    require(len(trials)==2,"missing mirrored pull")
    for run,side in zip(trials,(1,-1)):
        measure(run,side)
    challenge(trials[0])
    template = Path(__file__).resolve().parents[1] / "physics-lab/attachments.html"
    (folder / "index.html").write_text(template.read_text().replace("__RUNS__", data))
