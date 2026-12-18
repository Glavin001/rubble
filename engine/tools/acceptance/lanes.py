"""Full-size B2 wall. Geometry and support are reconstructed independently."""
from math import dist, isclose

from contracts import require
from evidence import grade
from route import AXES, check_box, projected_radius, sweep_margin

# Box 0.6 x 0.6 x 1.8 m, 20 mm foot clearance, centre path from
# 0.4 m in front to 0.4 m behind. Include the ram and all loose pieces.
PLAYER = (.3, .7, .9)


def stock(braced):
    centers = [(.4*(i%6)-1, 0, .4*(i//6)-.2) for i in range(42)]
    if braced:
        centers.extend((x, 0, .2+.4*i) for x in (-1.4, 1.4) for i in range(6))
    edges = {(i,j) for i,p in enumerate(centers) for j,q in enumerate(centers)
             if i < j and isclose(dist(p,q),.4)}
    return centers, edges


def supports(edges, broken, count):
    reached = set(range(6)) | set(range(42, count))
    while True:
        size = len(reached)
        for a,b in edges - broken:
            if a in reached or b in reached:
                reached.update((a,b))
        if len(reached) == size:
            return reached


def measure(shot):
    lane = shot["lane"]
    centers, edges = stock(shot["braced"])
    n = len(centers)
    ram = [1.16,.2,1.] if lane == 0 else [.48,1000/(8*.48*7850),1.]
    frames = shot["frames"]
    require([f["step"] for f in frames] == list(range(0,401,5)), "missing wall frames")
    prior = set()
    for j,f in enumerate(frames):
        boxes = sorted(f["boxes"], key=lambda b:b["id"])
        require([b["id"] for b in boxes] == [[0,i] for i in range(n)]+[[1,0]], "lost piece")
        broken = {tuple(sorted(pair)) for pair in f["breaks"]}
        require(len(broken) == len(f["breaks"]) and prior <= broken <= edges, "invalid fracture")
        if j == 0 or shot["speed"] == .1:
            require(not broken, "pre-cut wall or weak break")
        prior = broken
        reached = supports(edges, broken, n)
        for i,b in enumerate(boxes):
            check_box(b, [.2,.1,.2] if i < n else ram)
            require(b["anchored"] == (i in reached), "unsupported or falsely supported piece")
            if j == 0:
                expected = centers[i] if i < n else (.6*lane,-.101-ram[1],1.2)
                # Gravity prestresses the wall before frame zero. Bound
                # displacement to 1% of the 1 mm launch gap. The ram is free.
                tol = 1e-5 if i < n else 1e-9
                require(dist(expected,b["center"]) < tol and
                        all(dist(u,v)<tol for u,v in zip(b["rotation"],AXES)), "wrong stock or launch")
        mass = len(reached & set(range(6,42))) * 76.8
        source = boxes[-1]
        rear = source["center"][1] - projected_radius(source, AXES[1]) - .1
        margins, blocked = [], []
        for x in (-.6,.6):
            gaps = [sweep_margin(b,(x,0,.92),PLAYER) for b in boxes]
            margins.append(min(gaps))
            blocked.append([b["id"] for b,g in zip(boxes,gaps) if g<=0])
        require([sorted(ids) for ids in f["hits"]] == blocked,
                f"box sweep disagrees with volume at {f['step']} ms, lane {lane}")
        f["blocked"] = blocked
        f["observed"] = [rear, *margins, mass]
    return frames[-1]["observed"]


def results(shots):
    scenarios = [(True,l,v) for l,v in ((-1,.1),(1,.1),(-1,12),(1,12),(0,12))]
    scenarios.append((False,-1,12))
    scenarios.extend([(True,-1,24),(True,1,24)])
    require([(s["braced"],s["lane"],s["speed"]) for s in shots] == scenarios,
            "missing or altered lane control")
    def wall(s):
        return sorted((b for b in s["frames"][0]["boxes"] if b["id"][0] == 0), key=lambda b:b["id"])
    require(all(wall(s)==wall(shots[0]) for s in shots[1:5]+shots[6:]), "different preloaded walls")
    weak, mirror, medium_l, medium_r, collapse, free, left, right = map(measure,shots)
    issues = []
    for i, medium in enumerate((medium_l, medium_r)):
        if not (0 < medium[3] < weak[3] and medium[2-i] < 0):
            issues.append(f"12 m/s strike {i} failed to localize damage: {medium}")
    if collapse[0] <= 0:
        issues.append("Overload ram failed to clear the wall")
    # Require the wide overload to free every above-ground wall block
    # and clear both interior lanes. No counting the fixed base as wall.
    companion = dict(collapsed_mass=collapse[3], adjacent_clearance=min(collapse[1:3]))
    for light in (weak, mirror):
        try:
            grade("B2",dict(weak=light, left=left, right=right),companion)
        except ValueError as exc:
            issues.append(f"{exc} · rear, left, right (m), supported kg · {light}, {left}, {right}, {collapse}")
            break
    # Free cantilever is diagnostic only. Its response is not an
    # analytical requirement on the braced wall.
    return issues
