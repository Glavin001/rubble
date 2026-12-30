"""B8 player route and transfer control. Two panels can move independently.
The complete roster is useful evidence, but cannot qualify 10,000 bodies.
"""
from math import dist, pi, sin

from contracts import require
from evidence import source
from route import check_box, sweep_margin

CASES = [(3, 0, 28), (3, 5, 28), (4, 0, 28), (4, 5, 28), (3, 0, .1)]
DT = .00002
LAST = 20_000


def stock(i, k, offset):
    level, part = divmod(k, 4)
    x, y = 4.5*i, offset*i
    hx, hy, hz = ((.25, .5, .7), (.2, .8, 1.2))[i]
    z = 3*level
    if part == 0:
        return [x, y, z+.12], [1.1, hy+.3, .12]
    if part == 3:
        return [x, y, z+1.62], [hx, hy, hz]
    return [x, y+(hy+.15)*(-1 if part == 1 else 1), z+1.62], [hx, .15, 1.38]


def margin(frame, level, offset):
    # Entire player box swept across B, from -600 mm to +600 mm.
    # The 20 mm foot clearance is measured from the authored landing.
    p = [4.5, offset, 3*(level-1)+.24+.02+.9]
    return min(sweep_margin(b, p, (.9, .3, .9)) for b in frame["boxes"])


def read(run, case):
    level, offset, speed = case
    k = 4*level-1
    strong, near = speed == 28, speed == 28 and offset == 0
    # Force at each step start. After the zero at 2 ms, the next
    # positive sine sample is applied on the following kick.
    require((run["level"], run["offset"], run["speed"]) == case and
            run["dt"] == DT and run["strike"] == round(.002/DT)+2, "changed pulse or scene")
    hit = run["hit"]
    require((hit is not None) == near, "wrong hit control")
    frames = run["frames"]
    by_step = {f["n"]: f for f in frames}
    require([f["n"] for f in frames] == sorted(by_step) and
            set(range(0, LAST+1, 200)) | {run["strike"]} <= by_step.keys() and
            frames[-1]["n"] == LAST, "missing frame")
    launch = by_step[2000]  # 40 ms, clear of A's posts
    initial = frames[0]["boxes"]
    loss = [None, None]
    released = [None, None]
    for f in frames:
        n = f["n"]
        # J·v_end minus J·(v_start + v_end)/2 = J·Δv/2. Include
        # angular impulse as well as released and still-stored energy.
        shift = f["linear"] + f["spin"]
        require(abs(f["post"] - f["work"] - shift) < 1e-7 and
                abs(f["solver_contact_dissipation"] + f["post"] +
                    f["stored"] - f["received"]) < 1e-7, "inconsistent contact ledger")
        boxes = f["boxes"]
        require(len(boxes) == 40, "every obstacle required")
        for index, box in enumerate(boxes):
            i, j = divmod(index, 20)
            center, half = stock(i, j, offset)
            check_box(box, half)
            require(box["id"] == [i, j], "wrong member")
            require(type(box["cluster"]) is int and box["cluster"] >= 0,
                    "invalid cluster identity")
            if n == 0:
                # The equilibrium solve settles the 15 m frame before launch.
                require(dist(center, box["center"]) < .02 and box["anchored"], "wrong stock")
            if j != k:
                require(box["anchored"] and box["cluster"] == boxes[20*i]["cluster"] and
                        dist(box["center"], initial[index]["center"]) < .02,
                        "lost support or shifted landing")
                continue
            if not box["anchored"] and loss[i] is None:
                loss[i], released[i] = n, box["cluster"]
            owner = released[i] if loss[i] else boxes[20*i]["cluster"]
            require(box["anchored"] == (loss[i] is None) and owner == box["cluster"],
                    "changed panel ownership")
        anchored = {boxes[i]["cluster"] for i in (0, 20)}
        require(len(anchored) == 2 and anchored.isdisjoint(released), "shared supports")
        require(sorted(f["broken"]) == [[i, k-d, k] for i in range(2)
                                        if loss[i] for d in (2, 1)], "wrong broken joints")
        # Independently integrate the applied half-sine at kick starts.
        j = sum(sin(pi*t/400) for t in range(1, min(n-100, 400))) * 1400*speed*pi/800
        require(abs(j-f["external"]) < 1e-6, "wrong drive impulse")
        if not near or n < hit["n"]:
            require(abs(f["impulse"]) < 1e-7 and abs(f["v"][1][0]) < 1e-7, "direct B load")
        if strong and n >= 2000:
            vx, vy, vz = launch["v"][0]
            require(abs(1400*(vx-f["v"][0][0])-f["impulse"]) < 1e-6, "unbalanced transfer")
            if not near or n < hit["n"]:
                t = n - 2000
                x, y, z = launch["boxes"][k]["center"]
                predicted = [x+vx*t*DT, y+vy*t*DT, z+vz*t*DT-4.905*DT**2*t*(t+1)]
                require(dist(predicted, boxes[k]["center"]) < 1e-8, "non-ballistic flight")

    # Same 0.1% signed contact-work allowance as the model-sized transfer.
    budget = .001 * .5 * 1400*speed**2
    end_frame = frames[-1]
    loss_j = end_frame["received"] - end_frame["stored"] - end_frame["work"]
    residual = end_frame["change"] + end_frame["other_loss"] + loss_j - end_frame["drive"]
    require(abs(end_frame["work"]) < budget and abs(loss_j) < budget, "contact work budget")
    require(abs(residual) < budget, "world energy balance")
    require([v is not None for v in loss] == [strong, near], "incorrect release")
    require(len(run["active"]) == LAST, "incomplete active record")
    active = []
    for n, (step, ids, contacts) in enumerate(run["active"], 1):
        # Splits occur at the end of a step. Only next step's motion counts.
        expected = [[released[i]] if loss[i] and n > loss[i] else [] for i in range(2)]
        require(step == n and expected == ids and len(set(ids[0]+ids[1])) == sum(map(len, ids))
                and type(contacts) is int and 0 <= contacts <= 40, "missing step or inflated activity")
        if n >= run["strike"]:
            active.append([n, *ids])
    routes = [margin(f, level, offset) for f in (frames[0], frames[-1])]
    require(routes[0] < 0 and (routes[1] > .01 if near else routes[1] < 0) and
            margin(frames[-1], level+1, offset) < 0, "wrong route or adjacent bay")
    if not near:
        return None
    a, b = loss
    n = hit["n"]
    require(run["strike"] < a < 2000 < n < b and n in by_step and
            hit["touch"] == [[0, k], [1, k]] and run["active"][n-1][2] == 2,
            "wrong transfer source or order")
    contact = by_step[n]
    j = contact["impulse"]
    require(j > 0 and dist(hit["j"], [-j, j]) < 1e-7 and
            dist(hit["vx"], [launch["v"][0][0], 0]) < 1e-8, "wrong first impulse")
    for i, mass in enumerate((1400, 3072)):
        require(abs(mass*(contact["v"][i][0]-hit["vx"][i])-hit["j"][i]) < 1e-6,
                "first kick violates momentum")
    # The raw record includes the entire quiet tail. Derive the end of
    # propagation from the last contact on either building, checking both
    # fragments continue in free flight after the observed contact train.
    end = max(step for step, _, count in run["active"] if count)
    require(b < end < LAST, "incomplete propagation")
    after = [f for f in frames if f["n"] > end]
    require(len(after) >= 2, "no quiet tail")
    for f in after[1:]:
        t = DT*(f["n"] - after[0]["n"])
        for i in range(2):
            x, y, z = after[0]["v"][i]
            require(dist(f["v"][i], [x, y, z-9.81*t]) < 1e-7, "unrecorded late impulse")
    member = f"1/{k}"
    obs = dict(storeys=[5, 5], strike_a=run["strike"], hit_b=[member, n, j],
               failed_b=[member, b], routes=routes, active=active[:end-run["strike"]+1], end=end)
    witness = dict(fragments=[f"0/{k}"], hit=[f"0/{k}", member, n, j], member_ids=[member])
    source(obs, **witness)
    return dict(primary=obs, companion=witness)


def measure(runs):
    require(len(runs) == len(CASES), "need displaced and light-strike controls")
    records = [read(r, case) for r, case in zip(runs, CASES)]
    for i in (0, 2):
        near, far = runs[i:i+2]
        for f, g in zip(near["frames"], far["frames"]):
            if f["n"] >= near["hit"]["n"]:
                break
            require(f["n"] == g["n"] and dist(f["v"][0], g["v"][0]) < 1e-8, "changed launch")
        records[i]["primary"].update(
            distant_hits=[] if far["hit"] is None else [far["hit"]],
            distant_failures=[edge for edge in far["frames"][-1]["broken"] if edge[0] == 1])
    return [records[0], records[2]]


def challenge(runs):
    a = runs[0]
    for target, key, value in (
        (a["frames"][5]["boxes"][20], "cluster", a["frames"][5]["boxes"][0]["cluster"]),
        (a["hit"], "touch", [[0, 9], [1, 11]]),
        (a["hit"], "j", [-1, 1]),
        (a["active"][512], 1, [[3], [4]]),
        (a["active"][8000], 0, 8000),
        (a["frames"][-1]["boxes"][28], "anchored", False),
        (a["frames"][-1]["boxes"][31], "center", [4.5, 0, 7.62]),
        (a["frames"][25], "impulse", 1),
        (a["frames"][-1], "work", 1e9),
        (a["frames"][-1], "spin", 0),
        (a["frames"][-1], "received", 0),
        (a["frames"][-1], "change", 0),
    ):
        previous, target[key] = target[key], value
        try:
            read(a, CASES[0])
        except ValueError:
            continue
        finally:
            target[key] = previous
        raise RuntimeError(f"accepted corrupt building transfer {key}")
