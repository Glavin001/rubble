"""Full-size B2 wall. Geometry and support are reconstructed independently."""
from math import dist, hypot, isclose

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


def margin(b, center, half, bound=0):
    # A world axis may already certify separation. Only skip the other
    # axes if the circumsphere also clears the rotation bound. Otherwise
    # the true box may still clear by much more than this lower bound.
    lower = max(abs(p-c)-h for p,c,h in zip(b["center"], center, half))-hypot(*b["half"])
    return lower if lower > bound else sweep_margin(b, center, half)


def crossing(a, b, center):
    # Independent sufficient test. Hold the obstacle's first pose and
    # enclose the relative translation in a box. Inflate for the greatest
    # point displacement during the principal rotation between samples.
    travel = [v+p-q for v,p,q in zip((0,.002,0),a["center"],b["center"])]
    mid = [x+d/2 for x,d in zip(center, travel)]
    half = [h+abs(d)/2 for h,d in zip((.3,.3,.9),travel)]
    turn = hypot(*(dist(u,v) for u,v in zip(a["rotation"],b["rotation"]))) / 2**.5
    bound = turn*hypot(*a["half"])
    return margin(a, mid, half, bound) > bound


def measure(shot, walking=False):
    lane = shot["lane"]
    centers, edges = stock(shot["braced"])
    h = shot["height"] if walking else .4
    require(shot.get("height", .4) == h, "changed course")
    centers = [(x,y,z*h/.4) for x,y,z in centers]
    n = len(centers)
    ram = [1.16,.2,1.] if lane == 0 else [.48,1000/(8*.48*7850),1.]
    frames = shot["frames"]
    steps = list(range(0,401,5))
    if walking:
        steps += [*range(401,801), *range(850,2600,50), *range(2600,3001)]
    require([f["step"] for f in frames] == steps, "missing wall frames")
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
            check_box(b, [.2,.1,h/2] if i < n else ram)
            require(b["anchored"] == (i in reached), "unsupported or falsely supported piece")
            if j == 0:
                expected = centers[i] if i < n else (.6*lane,-.101-ram[1],1.2)
                # Gravity prestresses the wall before frame zero. Bound
                # displacement to 1% of the 1 mm launch gap. The ram is free.
                tol = 1e-5 if i < n else 1e-9
                require(dist(expected,b["center"]) < tol and
                        all(dist(u,v)<tol for u,v in zip(b["rotation"],AXES)), "wrong stock or launch")
        mass = len(reached & set(range(6,42))) * 76.8 * (h/.4)
        source = boxes[-1]
        rear = source["center"][1] - projected_radius(source, AXES[1]) - .1
        margins, blocked = [], []
        for x in (-.6,.6):
            gaps = [margin(b,(x,0,.92),PLAYER) for b in boxes]
            margins.append(min(gaps))
            blocked.append([b["id"] for b,g in zip(boxes,gaps) if g<=0])
        require([sorted(ids) for ids in f["hits"]] == blocked,
                f"box sweep disagrees with volume at {f['step']} ms, lane {lane}")
        if walking:
            t = f["step"]
            start = 400 if t <= 800 else 2600
            if t > start:
                center = (.6*lane, -.4+.002*(t-start-1), .92)
                end = (center[0], center[1]+.002, center[2])
                f["occupied"] = [b["id"] for b in boxes if margin(b,end,(.3,.3,.9)) <= 0]
                uncertain = f["transit"]
                require(isinstance(uncertain,list) and
                        all(bid in uncertain for bid in f["occupied"]) and
                        all(bid in [b["id"] for b in boxes] for bid in uncertain),
                        "invalid moving blockers or a missed contact")
                f["certified"] = not uncertain and all(
                    crossing(a,b,center) for a,b in zip(previous,boxes))
            else:
                require(f["transit"] is None, "unexpected transit sample")
            previous = boxes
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


# Six top blocks run from the left jamb (47) to the right jamb (53).
TOP = set(range(36,42))
TIES = {(36,47), (41,53)} | {(i,i+1) for i in range(36,41)}


def passage(shot, start):
    """Grade each route unchanged, including the blocked reference."""
    i = int(shot["lane"] > 0)
    window = [f for f in shot["frames"] if start <= f["step"] <= start+400]
    require([f["step"] for f in window] == list(range(start,start+401)), "incomplete walk")
    mass0 = shot["frames"][0]["observed"][3]
    result = dict(start=start, state="clear", localized=True, open=True)
    for f in window:
        rear, *gaps, mass = f["observed"]
        if not (rear > 0 and gaps[1-i] < 0 and 0 < mass < mass0):
            result["localized"] = False
        if not gaps[i] > 0:
            result["open"] = False
        if f["step"] == start:
            continue
        if f["occupied"] and result["state"] != "blocked":
            loose = [k for body,k in f["occupied"] if body == 0 and k in TOP
                     and any(b["id"] == [0,k] and not b["anchored"] for b in f["boxes"])]
            result.update(state="blocked", step=f["step"], blockers=f["occupied"], looseTop=loose)
        elif not f["certified"] and result["state"] == "clear":
            result.update(state="uncertain", step=f["step"])
    return result


def verdict(result, blocked_control):
    if not result["localized"]:
        return "ram, adjacent lane or remaining wall failed"
    if blocked_control:
        # A broad-phase overlap or a solver's uncertain sweep is insufficient.
        # The first measured intersection must include a loose top block.
        if result["state"] != "blocked" or not result["looseTop"] or result["open"]:
            return "missing physical blockage by the fallen top course"
    elif result["state"] == "blocked":
        return f"player intersects {result['blockers']} at {result['step']} ms"
    elif result["state"] == "uncertain":
        return f"uncertified interval ending at {result['step']} ms"
    elif not result["open"]:
        return "struck lane lost clearance"


def walk(shots):
    cases = [(.4,False),(.44,False),(.44,True),(.46,True)]
    require([(s["height"],s["lane"],s["speed"],s["braced"]) for s in shots] ==
            [(h,l,24,True) for h,_ in cases for l in (-1,1)], "changed walk controls")
    return [problem for i, shot in enumerate(shots)
            for problem in walk_case(shot, *cases[i//2])]


def walk_case(shot, h, reinforced):
    """Same gate for one diagnostic and the full, ordered walk matrix."""
    require(shot["height"] == h and shot["lane"] in (-1, 1) and
            shot["speed"] == 24 and shot["braced"] is True, "changed walk controls")
    issues = []
    ties = {tuple(sorted(e)) for e in shot["ties"]}
    require(ties == (TIES if reinforced else set()) and len(ties)==len(shot["ties"]),
            "wrong reinforcement or missing jamb tie")
    measure(shot, True)
    label = f"{6*h:.2f} m wall, lane {shot['lane']}, {'reinforced' if reinforced else 'plain'}"
    if reinforced and any(not b["anchored"] for f in shot["frames"]
                          for b in f["boxes"] if b["id"][0] == 0 and b["id"][1] in TOP):
        issues.append(f"{label}: lintel lost support")
    shot["passages"] = [passage(shot,start) for start in (400,2600)]
    for result in shot["passages"]:
        problem = verdict(result, h == .44 and not reinforced)
        if problem:
            issues.append(f"{label}, {result['start']} ms: {problem}")
        elif result["state"] == "blocked":
            print(f"BLOCKED control · {label} · first contact at {result['step']} ms "
                  f"with loose top block(s) {result['looseTop']}")
    return issues
