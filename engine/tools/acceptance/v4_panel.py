"""V4 flat-facet oracle. Exported panel pair only, without camera or GPU claims."""
import json
from copy import deepcopy
from math import dist, hypot
from pathlib import Path

from contracts import require
from evidence import grade


FACES = [[0,1,2], [0,2,3], [4,5,6], [4,6,7]]
CASES = [(.5, 0, .05), (3, 0, .05), (3, .75, .05), (.5, 0, .12)]
CORNERS = [(-.16, -.10), (.16, -.10), (.16, .10), (-.16, .10)]


def ownership(run):
    """The fixture fixes material coordinates, including corner and midpoint IDs."""
    require(run["faces"] == FACES and run["mounts"] == [[i,i+4] for i in range(4)],
            "missing physical face or mounting point")
    require(run["binding"] == [t for t in FACES for _ in range(6)], "wrong support")
    require(len(run["part"]) == 24, "paint vertices missing")
    # Compare oriented tessellation as a multiset. A cross-panel child or a
    # duplicate replacing a missing triangle can have perfectly valid vertices.
    idx = run["indices"]
    actual = sorted(idx[i:i+3] for i in range(0,len(idx),3))
    expected = sorted([base+i for i in tri] for base in range(0,24,6)
                      for tri in [(0,3,5), (3,1,4), (5,4,2), (3,4,5)])
    require(actual == expected, "bridged or incomplete tessellation")
    physical, painted = {}, {}
    for part, key in enumerate(["backing", "cover"]):
        physical[key], painted[key] = [], []
        for face in range(part*2, part*2+2):
            owners = set(run["part"][6*face:6*face+6])
            require(len(owners) == 1, "mixed fragment")
            physical[key].append([face, run["faces"][face][0]//4])
            painted[key].append([face, owners.pop()])
    return dict(required=list(physical), faces=physical, binding=painted)


def surface(frame):
    p, paint, normals = frame["nodes"], frame["paint"], frame["normals"]
    require(len(p) == 8 and len(paint) == len(normals) == 24 and not frame["lost"],
            "missing surface during run")
    for i, t in enumerate(FACES):
        a,b,c = [p[k] for k in t]
        x,y,z = [v-u for u,v in zip(a,b)]
        l,m,n = [v-u for u,v in zip(a,c)]
        cross = (y*n-z*m, z*l-x*n, x*m-y*l)
        area2 = hypot(*cross)
        require(area2 > .001, "degenerate support")
        normal = [v/area2 for v in cross]
        def mid(u,v):
            return [(x+y)/2 for x,y in zip(u,v)]
        # Independently reconstruct dense positions in material coordinates.
        # At <2 m, 3 micrometres budgets ~25 f32 ulps for the frame transform.
        for k, origin in enumerate([a,b,c,mid(a,b),mid(b,c),mid(c,a)], start=i*6):
            expected = [u+.00051*v for u,v in zip(origin,normal)]
            require(dist(paint[k],expected) < .000003 and dist(normals[k],normal) < .000005,
                    "floating, missing or inverted paint")
    # Convex half-spaces bound all triangles and their piecewise linear motion.
    # A separating Z plane per time proves the panels never intersect either.
    for pts,h in [(p,4), (paint,12)]:
        require(all(y >= -2 and y+4*abs(x)/3 <= 2 for x,y,_ in pts), "left wall footprint")
        require(max(q[2] for q in pts[:h]) < min(q[2] for q in pts[h:]), "panel crossing")
    require(max(q[2] for q in p) <= 0, "physical wall crossing")
    return 1000*max(0,max(q[2] for q in paint))


def trial(run, case):
    pull, twist, tip = case
    require(dist([run["pull"],run["twist"],run["tip"]], case) < 1e-7, "input changed")
    require(run["wall"] == [[-3,-2,0],[3,-2,0],[0,2,0]], "wall changed")
    companion = ownership(run)
    frames = run["frames"]
    require([f["step"] for f in frames] == list(range(1001)), "incomplete sweep")
    first = frames[0]
    gap = .0005+.8*tip*.0005
    for i, (x,y) in enumerate(CORNERS*2):
        require(dist(first["nodes"][i],[x,y,-gap-(.2 if i<4 else 0)])<1e-7, "geometry")
        if i < 4:
            vz = (frames[1]["nodes"][i][2]-first["nodes"][i][2])*2000
            require(abs(vz+pull-(twist if i==1 else 0))<.0001, "wrong pull")
    # The four incoming 1 kg tips have 2v² J in the normal direction.
    # The first tick permits 0.8v of closing. Check their own energy,
    # independently of the much larger energy moving the backing.
    incoming = 2*tip**2
    total = incoming + (3*pull**2+(pull-twist)**2)/2
    require(abs(run["kinetic"]-total) < 1e-6 and first["work"] == 0, "launch energy")
    require(frames[1]["load"] > 0 and abs(-frames[1]["work"]-.36*incoming)<1e-6,
            "first contact missing or incorrect work")
    cut = [False]*4
    depths = []
    bend = 0
    for j,frame in enumerate(frames):
        depths.append(surface(frame))
        bend = max(bend, dist(frame["normals"][0],frame["normals"][6]))
        require(-incoming-1e-7 <= frame["work"] <= 1e-7, "work exceeds tip energy")
        if j:
            require(frame["work"] <= frames[j-1]["work"]+1e-7, "contact supplied energy")
        # 200 N at 10 kN/m. Stud extension crosses 20 mm in the break tick.
        for i in range(4):
            if dist(frame["nodes"][i],frame["nodes"][i+4]) > .22:
                cut[i] = True
        require(frame["broken"] == cut, "incorrect or healed stud release")
    require(cut == [pull==3, pull==3 and not twist, pull==3, pull==3], "wrong release")
    require(not twist or bend > .1, "no out-of-plane distortion")
    # Linear paint interpolation has its extrema at triangle corners and
    # interval endpoints. Check the predicted 10 μm excursion at first contact.
    require(depths[0]==0 and abs(depths[1]-.01)<.0001, "contact witness")
    values = dict(primary=dict(depth_mm=[max(a,b) for a,b in zip(depths,depths[1:])],
                               live_crossings=[], unbound_faces=[]), companion=companion)
    grade("V4", **values)
    return values, dict(peak_mm=max(depths), contact_J=frames[-1]["work"], tip_J=incoming,
                        total_J=total, broken=sum(cut), bend_chord=bend)


def measure(runs):
    require(len(runs)==len(CASES), "missing panel controls")
    trials = [trial(run,case) for run,case in zip(runs,CASES)]
    return trials[2][0], [stats for _,stats in trials]


def scene(folder):
    trace, = folder.glob("V4-*/panel.json")
    return measure(json.loads(trace.read_text()))[0]


def review(output):
    runs = json.loads((output/"panel.json").read_text())
    values, summaries = measure(runs)
    # Corrupt the successful asymmetric trial one condition at a time.
    # Even one missing frame or a wrong diagonal after release must fail.
    for fault in ("bridge", "duplicate", "owner", "orphan", "freeze", "cut", "invert", "work"):
        bad = deepcopy(runs[2])
        frame = bad["frames"][300]
        if fault == "bridge":
            bad["indices"][0] = 12
        elif fault == "duplicate":
            bad["indices"][:3] = bad["indices"][3:6]
        elif fault == "owner":
            bad["part"][12:18] = [0]*6
        elif fault == "orphan":
            frame["lost"] = [2]
        elif fault == "freeze":
            frame["paint"][12] = bad["frames"][0]["paint"][12]
        elif fault == "cut":
            frame["broken"][1] = True
        elif fault == "invert":
            frame["normals"][0] = [-v for v in frame["normals"][0]]
        else:
            frame["work"] = -.01
        try:
            trial(bad, CASES[2])
        except ValueError:
            continue
        raise AssertionError(f"accepted {fault}")
    (output/"observations.json").write_text(json.dumps(values, indent=2))
    (output/"measurements.json").write_text(json.dumps(summaries, indent=2))
    for run in runs:
        for f in run["frames"]:
            del f["normals"]
    template = Path(__file__).parents[1]/"physics-lab/v4_panel.html"
    (output/"index.html").write_text(template.read_text().replace("__RUNS__", json.dumps(runs))
                                     .replace("__SUMMARY__", json.dumps(summaries)))
