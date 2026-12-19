"""Independent observations from the CPU lab recorder. Ignore every reported verdict."""
import json
import math
from pathlib import Path
import sys


from contracts import require, validate, work
import evidence


def measurement(c, label, unit):
    value, = [q["value"] for q in c["checks"] if q["label"] == label and q["unit"] == unit]
    require(type(value) in (float, int) and math.isfinite(value), f"invalid {label}")
    return value


def measured_work(c):
    require(0 <= measurement(c, "Work meter disagreement", "J") <= .0001,
            "ledger and contact meter disagree")
    return measurement(c, "Total contact work", "J")


def pressure(cases):
    """Opposed edge loads. Predict every point directly from external impulses."""
    frames = cases["Edges · squeeze and release"]["frames"]
    require(len(frames) == 301, "incomplete pressure cycle")
    dt = .0005
    momentum = travel = 0.
    start = [(-.06, 0), (.06, 0), (0, 0), (0, -.06), (0, .06), (0, 0)]
    for j, f in enumerate(frames):
        require(f["step"] == j and len(f["positions"]) == 6 and
                not (f["broken"] or f["yielded"] or f["grips"]), f"pressure fixture at {j}")
        push = max(0, min(2, j/20, (140-j)/20))
        pull = max(0, min(60, 3*(j-160), 3*(220-j)))
        q = f["input"]
        require(q["kind"] == "Force" and abs(q["amount"] - push - pull) < 1e-6 and
                (not q["amount"] or q["axis"] == [0, 0, 1 if pull else -1]),
                f"pressure command at {j}")
        require(abs(q["reaction_n"] - push) <= .005 and
                f["contact"]["zones"] == 0 and abs(f["contact"]["work_j"]) <= .0001,
                f"pressure reaction or work at {j}")
        # Equal forces on the two edge endpoints balance the normal
        # reaction. The outward pulse is uniform on the three 1 kg nodes.
        # Gravity is seeded at the end of step one, the pull before drift.
        momentum += pull * dt
        travel += momentum * dt / 3
        fall = 9.807 * dt**2 * j * (j-1) / 2
        for i, (x, y, z) in enumerate(f["positions"]):
            x0, y0 = start[i]
            depth = .00025 + travel + (.1 if i % 3 == 2 else 0)
            require(abs(x-x0) <= 1e-5 and abs(y-y0+fall) <= 1e-5 and
                    abs(z - (depth if i < 3 else -depth)) <= (1e-6 if j <= 160 else 1e-5),
                    f"pressure trajectory at {j}, node {i}")
        gap = sum(f["positions"][i][2]-f["positions"][i+3][2] for i in (0, 1)) / 2
        require(abs(gap*1000-f["value"]) <= .00001 and
                abs(gap-.0005-2*travel) <= (1e-6 if j <= 160 else 1e-5), f"edge gap at {j}")
    for base, sign in [(0, 1), (3, -1)]:
        drift = sum(frames[300]["positions"][i][2]-frames[220]["positions"][i][2]
                    for i in range(base, base+3))
        require(abs(drift / (80*dt) - sign*1.2) <= .0001, "wrong outgoing wing momentum")


def edges(cases):
    pressure(cases)

    def momentum(a, b, offset):
        # Z has no external load. Each wing's internal forces cancel, so
        # differences of mass-weighted position give its free-flight momentum.
        dt = (b["step"] - a["step"]) * .0005
        return sum(m * (b["positions"][i][2] - a["positions"][i][2])
                   for i, m in enumerate((.005, .005, .49), offset)) / dt

    for variant in ("two bodies", "self contact", "near miss"):
        frames = cases["Edges · " + variant]["frames"]
        require(frames[1]["step"] == 1 and frames[-1]["step"] == 140, "incomplete edge sweep")
        launch = [momentum(frames[0], frames[1], i) for i in (0, 3)]
        final = [momentum(frames[-2], frames[-1], i) for i in (0, 3)]
        require(abs(launch[0] + 2.5) <= .0001 and abs(launch[1] - 2.5) <= .0001,
                "wrong 0.5 kg wing launch")
        require(abs(sum(final)) <= .0001, "unbalanced outgoing momentum")
        require(abs(final[0] - launch[0] - frames[-1]["value"]) <= .0001,
                "reported impulse disagrees with trajectory")
        start, end = (f["positions"] for f in (frames[0], frames[-1]))
        require(len(start) == 6 and start[0][2] > 0 > start[3][2], "edge layout")
        # Each triangle travels 5 m/s for 70 ms. Gravity is transverse.
        if variant == "near miss":
            require(min(v[0] for v in start[3:]) > max(v[0] for v in start[:3]), "no clearance")
            for i, (a, b) in enumerate(zip(start, end)):
                require(abs(b[2] - a[2] - (-0.35 if i < 3 else 0.35)) < 1e-5,
                        "false impact on a clear path")
        else:
            require(final[0] > 0 > final[1], "wings did not rebound")
            require(start[0][0] < start[3][0] < start[1][0], "edges miss")
            require(min(p[2] for p in end[:3]) > max(p[2] for p in end[3:]),
                    f"{variant} ended on exchanged sides")


def wall(cases):
    for variant, travel in [("elastic", .002), ("dent", .050)]:
        frames = cases["Steel wall · " + variant]["frames"]
        # Find the surface centre in the undeformed panel.
        origin = frames[0]["positions"]
        centre, = [i for i, p in enumerate(origin) if math.hypot(*p) < 1e-6]
        depths = [-f["positions"][centre][2] for f in frames]
        end = frames[-1]
        require(abs(max(depths) - travel) < 1e-5, "missing prescribed travel")
        require(end["input"]["phase"] == "Released" and centre not in end["grips"]
                and not end["broken"], "wall must be unloaded and unbroken")
        if variant == "elastic":
            require(not end["yielded"] and abs(depths[-1]) < .01 * travel, "elastic set")
        else:
            require(end["yielded"] and .01 * travel < depths[-1] < travel,
                    "need both a permanent dent and springback")


def chain(cases):
    """Local impulse balance and discrete energy, independent of Rust modal predictions."""
    h, k = .0005, 2000
    eps = 2**-23  # one f32 epsilon
    for variant, speed in (("held", .5), ("released", 3.)):
        c = cases["Chain · " + variant]
        require(c["links"] == [[0, 1, "Clip"], [1, 2, "Spring"]], "changed chain")
        frames = c["frames"]
        require(len(frames) == 161, "incomplete chain")
        energy = speed**2 / 2
        previous = None
        released = False
        for n, f in enumerate(frames):
            detail = f"{variant} chain step {n}"
            command = (dict(kind="Speed", phase="Free", amount=0) if n else
                       dict(kind="Speed", phase="Launch", amount=speed, axis=[-1, 0, 0]))
            require(f["step"] == n and f["input"] == command and not f["grips"]
                    and not f["yielded"], f"changed drive at {detail}")
            for group in ("positions", "velocities"):
                values = f[group]
                require(len(values) == 3 and all(len(row) == 3 and
                        all(type(a) in (float, int) and math.isfinite(a) for a in row)
                        and abs(row[2]) < eps and abs(row[1]-values[0][1]) < eps
                        for row in values), f"invalid or transverse motion at {detail}")
            x = [p[0] for p in f["positions"]]
            v = [w[0] for w in f["velocities"]]
            if previous is None:
                require(x == [-.25, 0, .25] and v == [-speed, 0, 0], "wrong chain launch")
            else:
                old_x, old_v, old_stretch = previous
                # Integrate endpoint tensions over this single tick. A broken
                # clip cannot continue pulling. k*h/m = 1 for each unit mass.
                left = 0 if released else old_stretch[0] * k
                right = old_stretch[1] * k
                for i, force in enumerate((left, right-left, -right)):
                    require(abs(v[i]-old_v[i]-h*force) <= 8*eps, f"wrong impulse at {detail}")
                    require(abs(x[i]-old_x[i]-h*v[i]) <= eps, f"wrong travel at {detail}")
            stretch = [x[i+1]-x[i]-.25 for i in range(2)]
            if not released and k * stretch[0] > 60:
                released = True
                energy -= k * old_stretch[0] * stretch[0] / 2
            require(f["broken"] == ([0] if released else []), f"wrong clip state at {detail}")
            require(abs(f["value"]-stretch[0]*1000) <= eps*1000, f"wrong gap at {detail}")
            if previous is not None:
                # The symplectic step conserves this quadratic form exactly
                # between breaks. Ordinary sampled spring energy oscillates.
                stored = sum(k*old_stretch[i]*stretch[i]/2 for i in range(int(released), 2))
                measured = sum(w*w/2 for w in v) + stored
                require(abs(measured-energy) <= 161*eps*max(1, speed**2),
                        f"energy drift at {detail}")
            previous = x, v, stretch
        require(released == (variant == "released"), "wrong chain outcome")


def mounts(cases):
    chain(cases)
    c = cases["Clip and bolt"]
    roles = [link[2] for link in c["links"]]
    require(sorted(roles) == ["Bolt", "Clip"], "missing parallel mounts")
    clip, bolt = roles.index("Clip"), roles.index("Bolt")
    require(c["links"][clip][:2] == [0, 2] and c["links"][bolt][:2] == [1, 2],
            "wrong anchor or free node")
    frames = {f["step"]: f for f in c["frames"]}
    broken = set()
    release = []
    targets = (0, 400, 800, 0, 1400)
    for f in c["frames"]:
        # Check every recorded point of the prescribed force history, including
        # release events. A changed loading rate can move the break threshold.
        step = f["step"]
        phase, offset = divmod(max(0, step-1), 1200)
        require(phase < 4, "unexpected ramp")
        u = min(1, (offset+1)/1000) if step else 0
        want = (1-u)*targets[phase] + u*targets[phase+1]
        load = f["input"]
        # Two binary32 ulps at the 1400 N maximum for the ramp arithmetic.
        require(load["kind"] == "Force" and load["axis"] == [1,0,0] and
                abs(load["amount"]-want) <= 2 * 2**-13, "wrong applied force history")
        require(f["positions"][:2] == [[0,0,0],[.25,0,0]], "moving anchor")
        current = set(f["broken"])
        require(broken <= current, "mount reattached")
        if broken != current:
            first = not broken
            require(current == ({clip} if first else {clip, bolt}), "wrong release order")
            release.append(load["amount"])
        broken = current
    for step, load, survivors in [(1200, 400, 2), (2400, 800, 1), (3600, 0, 1)]:
        f = frames[step]
        require(f["input"]["amount"] == load, "changed loading schedule")
        require(abs(f["value"] - load) <= 1, "unbalanced reaction at hold")
        require(f["broken"] == ([] if survivors == 2 else [roles.index("Clip")]),
                "wrong surviving mount")
        # Each unbroken link supplies 100 kN/m. Allow 1 N of residual force.
        want = .5 + load / (100000 * survivors)
        require(math.dist(f["positions"][2], (want, 0, 0)) <= 1 / (100000 * survivors),
                f"incorrect load sharing at {load} N")
    require(len(release) == 2, "missing release")
    extension = [(frames[t]["positions"][2][0]-.5)*1000 for t in (1200,2400,3600)]
    evidence.fasteners(None, extension, release)
    last = c["frames"][-1]
    require(set(last["broken"]) == {0, 1} and abs(last["value"]) <= .01
            and last["positions"][2][0] > .5 + 1200 / 100000,
            "failed mounts still restrain the load")


def glazing(cases, tip_g=5):
    from probe_work import verify
    observation = {}
    incoming = []
    for variant in ("bare", "retained"):
        c = cases["Glazing · " + variant]
        kinds = [link[2] for link in c["links"]]
        tip = measurement(c, "Tip mass", "g")
        require(abs(tip - tip_g) < 1e-5, "wrong tip mass")
        start, end = c["frames"][0], c["frames"][-1]
        require(kinds.count("Glass") == 6 and ("Film" in kinds) == (variant == "retained"),
                "wrong glazing layup")
        require(len(end["broken"]) == 6 and set(end["broken"]) ==
                {i for i, k in enumerate(kinds) if k == "Glass"}, "wrong ruptured links")
        require(start["positions"][-5][2] > 0 and start["input"]["amount"] == 5
                and end["step"] == 180, "wrong probe launch or duration")
        key = "bare" if variant == "bare" else "backed"
        incoming.append([p[2] for p in start["positions"][-5:]])
        observation[key + "_z"] = [v[2] for v in end["positions"][-5:]]
        observation[key + "_work"] = measured_work(c)
        verify(c["frames"], tip_g, observation[key + "_work"], variant, c["links"])
    turn = min(f["positions"][-5][2] for f in cases["Glazing · retained"]["frames"])
    evidence.grade("V6", observation, dict(incoming_z=incoming, backed_turning_z=turn))


def rim(cases):
    from punch_gap import measure
    measurements = []
    axial = []
    control = cases["Wall punch · punch alone"]["frames"]
    for side in ["punch alone", "left rim", "right rim"]:
        c = cases["Wall punch · " + side]
        frames = c["frames"]
        require([f["step"] for f in frames] == list(range(181)), "missing work sample")
        require(all(f["value"] == 0 for f in frames[:81]), "wrong work window")
        start = frames[0]["positions"]
        if side == "punch alone":
            require(len(start) == 17, "extra probe in control")
            require(-.625 <= measured_work(c) <= .0001, "punch alone outside its 12.5 J launch budget")
        else:
            x = -.11 if side == "left rim" else .11
            require(len(start) == 22 and abs(start[17][0] - x) < 1e-6, "wrong probe lane")
            speed = (start[17][2] - frames[1]["positions"][17][2]) / .0005
            require(abs(speed - 5) < .001, "wrong probe speed")
            # Before the second strike the original 17 nodes must receive the
            # same punch. Use the edge replay's 10 µm position allowance.
            require(all(math.dist(p, q) <= 1e-5 for a, b in zip(control[:81], frames)
                        for p, q in zip(a["positions"], b["positions"])), "changed punch control")
            later = measurement(c, "Later contact work", "J")
            require(frames[-1]["value"] == later, "replay and later work disagree")
            measurements.append((later, measured_work(c)))
        gap = measure(c)
        require(abs(gap["axial_mm"] - measurement(c,"Full punch clearance","mm")) <= .0001,
                "recorded axial clearance disagrees with the final positions")
        axial.append(gap["axial_mm"])
        print(side, "· later continuous work", frames[-1]["value"], "J",
              "· final punch clearance", gap)
    require(all(10 <= gap <= 450 for gap in axial), "full punch axial clearance outside 10–450 mm")
    for joules, total in measurements:
        work(joules)
        require(-.9375 <= total <= .0001, "punch and witness outside combined budget")


def uniform_launches(cases):
    """One undeformed stock, four launches. Measure the original equal-area cells."""
    grid = [[(i % 7 - 3) / 10, (i // 7 - 3) / 10, 0] for i in range(49)]
    boundary = {i for i in range(49) if i % 7 in (0, 6) or i // 7 in (0, 6)}
    faces = set()
    for i in range(42):
        if i % 7 < 6:
            a, b, c, d = i, i+1, i+8, i+7
            if (i % 7 + i // 7) % 2:
                a, b, c, d = b, c, d, a
            faces.update((frozenset((a,b,c)), frozenset((a,c,d))))
    edges = {t - {v} for t in faces for v in t}
    for load, speed in (("light", .6), ("hard", 15)):
        for side, x in (("left", -.135), ("right", .135)):
            name = f"Uniform sheet · {load} {side}"
            c = cases[name]
            frames = c["frames"]
            require([f["step"] for f in frames] == list(range(181)), "missing uniform sheet step")
            start = frames[0]["positions"]
            require(len(start) == 54 and all(math.dist(a,b) < 1e-6 for a,b in zip(grid,start)),
                    "wrong sheet geometry")
            require(len(c["faces"]) == 72 and set(map(frozenset,c["faces"])) == faces,
                    "uniform sheet has a hole or changed triangulation")
            links = [frozenset((a,b)) for a,b,role in c["links"] if role == "Sheet"]
            require(len(links) == 120 and set(links) == edges, "nonuniform sheet links")
            require(not frames[0]["broken"] and all(set(f["grips"]) == boundary for f in frames),
                    "changed constraints or initial breaks")
            require(math.dist(start[49], [x,.026,speed*.01]) < 1e-6 and
                    abs((start[49][2]-frames[1]["positions"][49][2])/.0005-speed) < .001,
                    "wrong launch")
            probes = [frozenset((a,b)) for a,b,role in c["links"] if role == "Probe"]
            require(len(probes) == 10 and set(probes) == {
                frozenset((i,j)) for i in range(49,54) for j in range(i+1,54)
            }, "changed tool or missing strut")
            yield name, c, grid, load, x, speed


def pierces(start, end, a, b, c):
    """Strict segment / triangle interior intersection. Touching is allowed."""
    def sub(u, v):
        return [x-y for x,y in zip(u,v)]

    def cross(u, v):
        return [u[i-2]*v[i-1] - u[i-1]*v[i-2] for i in range(3)]

    def dot(u, v):
        return sum(x*y for x,y in zip(u,v))

    e, r, d = sub(b,a), sub(c,a), sub(end,start)
    h = cross(d,r)
    det = dot(e,h)
    if abs(det) < 1e-13:
        return False
    t = sub(start,a)
    q = cross(t,e)
    u, v, w = dot(t,h)/det, dot(d,q)/det, dot(r,q)/det
    return min(u,v,1-u-v,w,1-w) > 0


def first_crossing(c, frames, *, intact=True):
    struts = [(a,b) for a,b,k in c["links"] if k == "Probe"]
    for f in frames:
        live = f["sheet"]["contact"]
        if intact:
            require(sorted(live) == list(range(72)), "lost collision faces before fracture")
        p = f["positions"]
        for face in live:
            triangle = [p[k] for k in c["faces"][face]]
            bounds = [(min(axis), max(axis)) for axis in zip(*triangle)]
            for i,j in struts:
                if any(max(x,y) < lo or min(x,y) > hi
                       for x,y,(lo,hi) in zip(p[i],p[j],bounds)):
                    continue
                if pierces(p[i],p[j],*triangle):
                    return f"step {f['step']} · strut {i}–{j} through live face {face}"


def intact_crossings(cases):
    """V1 witness independent of tear thresholds and post-failure topology."""
    hits = []
    for name, c, _, _, _, speed in uniform_launches(cases):
        frames = c["frames"]
        stop = next((f["step"] for f in frames if f["broken"]), len(frames))
        require(stop > 20, "no intact contact interval")
        require(abs(frames[10]["positions"][49][2] - speed*.005) < 1e-6,
                "tool did not coast toward the sheet")
        require(any(p[2] < -1e-6 for f in frames[:stop] for p in f["positions"][:49]),
                "no measured sheet response before fracture")
        hit = first_crossing(c, frames[:stop])
        if hit:
            hits.append(f"{name} · {hit}")
    return hits


def uniform_sectors(c, f):
    """Count each released parent once only after checking all six pieces."""
    sheet, p = f["sheet"], f["positions"]
    broken = {frozenset(c["links"][i][:2]) for i in f["broken"]}
    owner = list(range(49))
    for a,b,role in c["links"]:
        if role == "Sheet" and frozenset((a,b)) not in broken:
            low, high = sorted((owner[a], owner[b]))
            owner = [low if j == high else j for j in owner]
    require(owner == sheet["owners"], "incorrect material islands")
    original = {i for i,face in enumerate(c["faces"])
                if not any(frozenset(face)-{j} in broken for j in face)}
    require(set(sheet["paint"]) == original, "paint spans a failed link")
    # Parent collision retirement can lag one tick only.
    previous = c["frames"][max(0, f["step"]-1)]["sheet"]["paint"]
    require(original <= set(sheet["contact"]) <= set(previous), "wrong live collision faces")
    ids = set()
    for release in sheet.get("sectors", []):
        i, tris, links = (release[k] for k in ("face", "triangles", "supports"))
        require(i in range(72) and i not in ids and i not in sheet["paint"], "duplicate sector")
        ids.add(i)
        face = c["faces"][i]
        require(len(tris) == len(links) == 6 and
                any(frozenset(face)-{j} in broken for j in face), "invalid sector release")
        for k, (tri, members) in enumerate(zip(tris, links)):
            root = face[k//2]
            require(root in members and all(j in range(49) and owner[j] == owner[root]
                    for j in members), "torn sector bridges fragments")
            require(len(tri) == 3 and all(len(q) == 3 and all(map(math.isfinite, q))
                    for q in tri) and math.dist(tri[0], p[root]) < 1e-7, "incorrect lip position")
            # Check the actual tool against the carried material, including
            # every axial strut between its vertices.
            for a,b,role in c["links"]:
                if role == "Probe":
                    require(not pierces(p[a],p[b],*tri), "tool penetrates retained material")
            a,b,d = tri
            u,v = [x-y for x,y in zip(b,a)], [x-y for x,y in zip(d,a)]
            require(math.hypot(*(u[j-2]*v[j-1]-u[j-1]*v[j-2] for j in range(3))) > 1e-12,
                    "collapsed sector")
            if k%2 == 0:
                edge = frozenset((root, face[(k//2+1)%3]))
                if edge not in broken:
                    require(math.dist(tri[1], tris[(k+3)%6][2]) < 1e-7, "uncut edge opened")
    return ids


def uniform(cases):
    failures = []
    for name, c, grid, load, x, speed in uniform_launches(cases):
        frames = c["frames"]
        first = next((f for f in frames if f["broken"]), None)
        require(bool(first) == (load == "hard"), "missing light / overload contrast")
        sectors = [uniform_sectors(c,f) for f in frames]
        for layer in ("paint", "contact"):
            counts = []
            for f, recovered in zip(frames, sectors):
                ids = f["sheet"][layer]
                require(len(set(ids)) == len(ids) and set(ids) <= set(range(72)), "invalid coverage")
                counts.append(len(set(ids) | recovered))
            require(counts[0] == 72, "missing initial surface")
            if min(counts) / 72 < .99:
                failures.append(f"{name} {layer} {min(counts)}/72")
        # Continue through release. A missing cell must not conceal a
        # crossing of another live face. Ignore the displayed counters.
        hit = first_crossing(c, frames, intact=False)
        if hit:
            failures.append(f"{name} {hit}")
        if first:
            for j in first["broken"]:
                a,b,role = c["links"][j]
                require(role == "Sheet", "probe failure counted as tearing")
                if abs((grid[a][0]+grid[b][0])/2-x) > .1:
                    failures.append(f"{name} first break outside lane")
        if not -.05 * .5 * speed**2 <= measured_work(c) <= .0001:
            failures.append(f"{name} contact work")
    require(not failures, ", ".join(failures))


def seam(cases):
    # Only this planar coupon. Reconstruct area from rest coordinates in metres.
    tips, bridges = {}, []
    lost = 0
    for variant, x in [("intact control", 0), ("open seam", 0), ("left lip", -.045),
                       ("right lip", .045)]:
        c = cases["Tear · " + variant]
        faces, frames = c["faces"], c["frames"]
        p = frames[0]["positions"]
        require([f["step"] for f in frames] == list(range(181)), "missing seam step")
        require(len(p) == 13 and abs(p[8][0] - x) < 1e-6 and p[8][2] > 0, "wrong probe lane")
        areas = []
        for a, b, d in faces:
            u, v, w = p[a], p[b], p[d]
            areas.append(abs((v[0]-u[0])*(w[1]-u[1]) - (w[0]-u[0])*(v[1]-u[1])) / 2)
        require(abs(sum(areas) - .6 * .2) < 1e-7 and min(areas) > 0 and
                len({tuple(sorted(t)) for t in faces}) == len(faces), "rest area or duplicates")
        previous = set(range(len(faces)))
        for f in frames:
            sheet = f["sheet"]
            paint, live = (set(sheet[k]) for k in ("paint", "contact"))
            require(len(paint) == len(sheet["paint"]) and len(live) == len(sheet["contact"])
                    and paint <= live <= previous, "coverage lost or stale contact past one step")
            require(f["step"] or paint == previous, "initial hole")
            require(all(type(i) is int and i >= 0 for i in live), "invalid face index")
            lost = max(lost, sum(areas) - sum(areas[i] for i in paint))
            previous = paint
            # Derive connected components from the live sheet links. An intact
            # diagonal can still connect the halves after two edges have failed.
            owners = list(range(8))
            for i, (a, b, kind) in enumerate(c["links"]):
                if kind == "Sheet" and i not in f["broken"]:
                    owners = [owners[a] if o == owners[b] else o for o in owners]
            for a in range(8):
                for b in range(a):
                    require((owners[a] == owners[b]) == (sheet["owners"][a] == sheet["owners"][b]),
                            "fragment ownership disagrees with links")
            for i in live:
                if len({owners[j] for j in faces[i]}) != 1:
                    bridges.append([variant, f["step"], i])
        require(len(set(owners)) == (1 if variant == "intact control" else 2), "wrong split")
        end = frames[-1]["positions"]
        tips[variant] = end[8][2]
        require(max(v[2] for v in end[8:]) < 0 if variant == "open seam" else end[8][2] > 0,
                f"wrong probe outcome for {variant}")
        if x:
            # Each free lip starts with zero normal velocity. Only the struck
            # half should move appreciably out of plane on this launch.
            for side in (-1, 1):
                excursion = max(abs(f["positions"][i][2]) for i in range(8)
                                if side * p[i][0] > 0 for f in frames)
                require(excursion > .001 if side * x > 0 else excursion < 1e-5,
                        "wrong lip received the strike")
    probes = ["left lip", "open seam", "right lip"]
    for name in probes:
        validate("V7", dict(rest_area=.12, lost_area=lost, bridges=bridges,
                            probe_z=[tips[k] for k in probes],
                            later_work=measured_work(cases["Tear · " + name])))


COMPONENTS = {"V1": edges, "V2": wall, "V3": mounts, "V6": glazing, "V7": seam}


def challenge(cases):
    """Keep nominal verdicts intact while corrupting one observation at a time."""
    def expect_rejection(key, name, step, edit):
        frames = cases[name]["frames"]
        original = frames[step]
        frames[step] = {**original, **edit}
        try:
            COMPONENTS[key](cases)
        except ValueError:
            return
        finally:
            frames[step] = original
        raise RuntimeError(f"{key} accepted corrupt {name} at sample {step}")

    def start(name):
        return cases[name]["frames"][0]["positions"]

    expect_rejection("V1", "Edges · near miss", -1, {"positions": start("Edges · near miss")})
    expect_rejection("V1", "Edges · two bodies", 1, {"positions": start("Edges · two bodies")})
    expect_rejection("V1", "Edges · self contact", -1, {"value": 0})
    name = "Edges · squeeze and release"
    for j, change in [(80, {"reaction_n": 0}), (150, {"reaction_n": .1}), (190, {"axis": [0,0,-1]})]:
        expect_rejection("V1", name, j, {"input": {**cases[name]["frames"][j]["input"], **change}})
    shifted = [p[:] for p in cases[name]["frames"][110]["positions"]]
    shifted[0][2] -= .00001
    expect_rejection("V1", name, 110, {"positions": shifted})
    expect_rejection("V1", name, 210, {"positions": cases[name]["frames"][209]["positions"]})
    expect_rejection("V2", "Steel wall · dent", -1, {"positions": start("Steel wall · dent")})
    hold = next(i for i, f in enumerate(cases["Clip and bolt"]["frames"]) if f["step"] == 2400)
    expect_rejection("V3", "Clip and bolt", hold, {"positions": start("Clip and bolt")})
    expect_rejection("V3", "Clip and bolt", hold, {"value": 3})
    command = cases["Clip and bolt"]["frames"][1]["input"]
    expect_rejection("V3", "Clip and bolt", 1, {"input": {**command,"axis":[0,1,0]}})
    expect_rejection("V3", "Clip and bolt", -2, {"broken": []})
    name = "Chain · released"
    expect_rejection("V3", name, 21, {"broken": [0]})
    expect_rejection("V3", name, 22, {"broken": []})
    expect_rejection("V3", name, 23, {"broken": [0, 1]})
    expect_rejection("V3", name, 80, {"positions": cases[name]["frames"][79]["positions"]})
    # Keep total momentum and kinetic energy unchanged, swap the pair's speeds.
    a, b, c = cases[name]["frames"][70]["velocities"]
    expect_rejection("V3", name, 70, {"velocities": [a, c, b]})
    expect_rejection("V3", "Chain · held", 60, {"broken": [0]})
    expect_rejection("V6", "Glazing · bare", -1, {"positions": start("Glazing · bare")})
    altered = start("Glazing · retained")[:]
    altered[-5] = [0,0,.3]
    expect_rejection("V6", "Glazing · retained", 0, {"positions":altered})
    name = "Tear · left lip"
    sheet = cases[name]["frames"][-1]["sheet"]
    expect_rejection("V7", name, -1, {"sheet": {**sheet, "paint": sheet["paint"][1:]}})
    expect_rejection("V7", name, -1, {"sheet": {**sheet, "contact": []}})
    expect_rejection("V7", name, -1, {"sheet": {**sheet, "owners": [0] * 8}})


def read(path):
    rows = json.loads(Path(path).read_text())["cases"]
    cases = {c["scene"]["name"]: c for c in rows}
    require(len(cases) == len(rows), "duplicate case")
    for name, c in cases.items():
        frames = c["frames"]
        require(frames and frames[0]["positions"], f"{name} missing recording")
        prev = -1
        for f in frames:
            require(type(f["step"]) is int and f["step"] > prev and
                    (prev >= 0 or f["step"] == 0), f"{name} step order")
            prev = f["step"]
            require(len(f["positions"]) == len(frames[0]["positions"]) and
                    all(len(v) == 3 and all(type(x) in (float, int) and math.isfinite(x) for x in v)
                        for v in f["positions"]),
                    f"{name} missing or nonfinite coordinates")
    return cases


if __name__ == "__main__":
    data = read(sys.argv[1])
    for key, grade in COMPONENTS.items():
        grade(data)
        print(f"{key} CPU replay · {grade.__name__} passed")
    challenge(data)
    print("Rejected altered recordings with original pass flags")
