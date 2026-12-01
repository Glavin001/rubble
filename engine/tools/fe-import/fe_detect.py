"""What a deck does not state outright: which way is up and forward, where the ground, the
car's centre plane and the axles are. Used by fe_model.py; standard library only.

Every function returns its answer and a sentence saying what decided it.
"""
import math

AX = "xyz"


def parse_axis(s):
    s = s.strip().lower()
    sign = -1 if s.startswith("-") else 1
    a = AX.index(s.lstrip("+-"))
    return a, sign


def axis_name(a, sign):
    return ("-" if sign < 0 else "+") + AX[a]


def car_box(P, keep):
    X = P.deck.xyz
    lo, hi = [1e300] * 3, [-1e300] * 3
    for o in keep:
        for i in P.nodes[o]:
            for k in range(3):
                v = X[3 * i + k]
                if v < lo[k]: lo[k] = v
                if v > hi[k]: hi[k] = v
    return lo, hi


def detect_up(deck, hints, box):
    if hints.get("up_axis"):
        a, s = parse_axis(hints["up_axis"])
        return a, s, "hint up_axis %s" % hints["up_axis"]
    lb = [(ax, lc, sf) for (ax, lc, sf) in deck.load_body if isinstance(sf, float) and sf != 0]
    if lb:
        ax, lc, sf = lb[0]
        curve = deck.curves.get(int(lc)) if isinstance(lc, float) else None
        cv = next((o for _, o in curve if o != 0), 1.0) if curve else 1.0
        s = 1 if sf * cv > 0 else -1
        return AX.index(ax), s, ("*LOAD_BODY_%s (SF %g, curve %s): gravity along %s%s, so up is %s"
                                 % (ax.upper(), sf, int(lc) if isinstance(lc, float) else "-", "-" if s > 0 else "+", ax,
                                    axis_name(AX.index(ax), s)))
    ext = [box[1][k] - box[0][k] for k in range(3)]
    a = min(range(3), key=lambda k: ext[k])
    return a, None, "no *LOAD_BODY_*: up is the car's smallest extent, %s (sign from the wheels, which sit low)" % AX[a]


def detect_forward(deck, hints, up, excluded_files, on_car, notes):
    """on_car(target) -> True / False / None (unknown): whether a velocity's target is the car."""
    if hints.get("forward_axis"):
        a, s = parse_axis(hints["forward_axis"])
        return a, s, "hint forward_axis %s" % hints["forward_axis"]
    best = None
    for kw, v, f, tgt in deck.init_vel:
        if f in excluded_files:
            continue
        car = on_car(tgt)
        if car is False:
            notes.append("%s in %s (velocity %s) is applied to a %s %s that is not the car (a barrier or another "
                         "excluded part): not used for forward" % (kw, f, v, tgt[0], tgt[1] if len(tgt) > 1 else ""))
            continue
        if car is None:
            notes.append("%s in %s: its target (%s) is not resolved here; taken to be the car" % (kw, f, tgt))
        h = [abs(v[k]) if k != up else 0.0 for k in range(3)]
        mag = max(h)
        if mag > 0 and (best is None or mag > best[0]):
            best = (mag, kw, v, f)
    if best is None:
        raise SystemExit("forward: the vehicle's files have no *INITIAL_VELOCITY* with a horizontal velocity, and the "
                         "hints give no forward_axis; add one to the model's hints file (e.g. \"forward_axis\": \"+x\")")
    mag, kw, v, f = best
    a = max((k for k in range(3) if k != up), key=lambda k: abs(v[k]))
    s = 1 if v[a] > 0 else -1
    return a, s, "%s in %s: velocity (%g, %g, %g), so forward is %s" % (kw, f, v[0], v[1], v[2], axis_name(a, s))


def frame(up, us, fw, fs):
    """Rows of the rotation deck -> Rubble: X = left = up x forward, Y = up, Z = forward."""
    e = lambda a, s: [s if k == a else 0 for k in range(3)]
    U, Fv = e(up, us), e(fw, fs)
    Lv = [U[1] * Fv[2] - U[2] * Fv[1], U[2] * Fv[0] - U[0] * Fv[2], U[0] * Fv[1] - U[1] * Fv[0]]
    return [Lv, U, Fv]


def frame_text(R):
    names = []
    for row in R:
        k = next(k for k in range(3) if row[k])
        names.append(("-" if row[k] < 0 else "") + AX[k])
    return "deck (x, y, z) -> rubble (%s)" % ", ".join(names)


def rot(R, p):
    return (R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2],
            R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2],
            R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2])


def wheel_fit(P, o, R):
    """Rotational fit of one part about a lateral axis: centre (lateral, up, forward), outer
    radius (mean of the largest radius in 16 sectors), the sectors' spread, bottom."""
    X = P.deck.xyz
    pts = [rot(R, (X[3 * i], X[3 * i + 1], X[3 * i + 2])) for i in P.nodes[o]]
    lo = [min(p[k] for p in pts) for k in range(3)]
    hi = [max(p[k] for p in pts) for k in range(3)]
    c = [(lo[k] + hi[k]) / 2 for k in range(3)]
    sec = [0.0] * 16
    seen = [False] * 16
    for p in pts:
        du, df = p[1] - c[1], p[2] - c[2]
        r = math.hypot(du, df)
        k = int((math.atan2(du, df) + math.pi) / (2 * math.pi) * 16) % 16
        seen[k] = True
        if r > sec[k]:
            sec[k] = r
    Rm = sum(sec) / 16
    spread = (min(sec) / max(sec)) if all(seen) and max(sec) > 0 else 0.0
    return dict(o=o, c=c, R=Rm, spread=spread, bottom=lo[1], ext=[hi[k] - lo[k] for k in range(3)])


RUBBERY = ("ELASTIC", "BLATZ-KO_RUBBER", "MOONEY-RIVLIN_RUBBER", "OGDEN_RUBBER", "HYPERELASTIC_RUBBER", "VISCOELASTIC")


def detect_wheels(P, keep, R, Lm, hints):
    """Axles from the tyres: rotationally symmetric parts about a lateral axis, near the
    ground, in four clusters (two per axle). Returns ([axle dicts front first], how)."""
    deck = P.deck
    if hints.get("axles"):
        axles = []
        for a in hints["axles"]:
            if "part_ids" in a:
                ws = [wheel_fit(P, P.ord[p], R) for p in a["part_ids"]]
            else:
                ws = [dict(c=rot(R, c), R=a["tyre_radius"], bottom=rot(R, c)[1] - a["tyre_radius"])
                      for c in a["wheel_centres"]]
            axles.append(ws)
        axles.sort(key=lambda ws: -sum(w["c"][2] for w in ws))
        return axles, "hint axles"
    cands = []
    for o in keep:
        if len(P.nodes[o]) < 12:
            continue
        X = deck.xyz
        lo, hi = [1e300] * 3, [-1e300] * 3
        for i in P.nodes[o]:
            p = rot(R, (X[3 * i], X[3 * i + 1], X[3 * i + 2]))
            for k in range(3):
                if p[k] < lo[k]: lo[k] = p[k]
                if p[k] > hi[k]: hi[k] = p[k]
        du, df, dl = hi[1] - lo[1], hi[2] - lo[2], hi[0] - lo[0]
        D = (du + df) / 2
        if not (0.25 <= D * Lm <= 1.3) or abs(du - df) > 0.06 * D or dl > 0.7 * D:
            continue
        w = wheel_fit(P, o, R)
        if w["spread"] >= 0.9:
            cands.append(w)
    cands.sort(key=lambda w: (-w["R"], P.pids[w["o"]]))
    clusters = []
    for w in cands:
        for cl in clusters:
            r = cl[0]
            if abs(w["c"][1] - r["c"][1]) * Lm < 0.1 and abs(w["c"][2] - r["c"][2]) * Lm < 0.1 \
                    and abs(w["c"][0] - r["c"][0]) * Lm < 0.35:
                cl.append(w)
                break
        else:
            clusters.append([w])
    if not clusters:
        raise SystemExit("axles: no rotationally symmetric part 0.25-1.3 m across was found; give the tyres in the "
                         "hints (\"axles\": [{\"part_ids\": [front left, front right]}, {...rear...}])")
    for cl in clusters:   # a tyre made of several parts (tread, sidewalls): its centre across them all
        r = cl[0]
        tyre = [w for w in cl if w["R"] >= 0.95 * r["R"]]
        lo = min(w["c"][0] - w["ext"][0] / 2 for w in tyre)
        hi = max(w["c"][0] + w["ext"][0] / 2 for w in tyre)
        cl[0] = dict(r, c=[(lo + hi) / 2, sum(w["c"][1] for w in tyre) / len(tyre), sum(w["c"][2] for w in tyre) / len(tyre)],
                     bottom=min(w["bottom"] for w in tyre), members=[w["o"] for w in tyre])
    low = min(cl[0]["bottom"] for cl in clusters)
    near = [cl for cl in clusters if (cl[0]["bottom"] - low) <= 0.25 * cl[0]["R"]]
    mid = (min(cl[0]["c"][0] for cl in near) + max(cl[0]["c"][0] for cl in near)) / 2
    near.sort(key=lambda cl: -cl[0]["c"][2])
    groups = []
    for cl in near:
        if groups and abs(groups[-1][0][0]["c"][2] - cl[0]["c"][2]) * Lm < 0.15:
            groups[-1].append(cl)
        else:
            groups.append([cl])
    axles = []
    for g in groups:
        left = [cl for cl in g if cl[0]["c"][0] > mid]
        right = [cl for cl in g if cl[0]["c"][0] < mid]
        if left and right:
            axles.append([max(left, key=lambda cl: cl[0]["c"][0])[0], min(right, key=lambda cl: cl[0]["c"][0])[0]])
    if len(axles) < 2:
        raise SystemExit("axles: found %d tyre-like clusters near the ground (%s) but not two axles with a tyre each "
                         "side; give them in the hints" % (len(near), ", ".join(
                             "part %d" % P.pids[cl[0]["o"]] for cl in near)))
    used = [axles[0], axles[-1]]
    names = []
    for ws in used:
        for w in ws:
            one = []
            for o in w["members"]:
                p = P.pids[o]
                t = (deck.parts.get(p) or {}).get("title", "")
                m = (deck.mats.get((deck.parts.get(p) or {}).get("mid")) or {}).get("type")
                one.append("%d %s (%s%s)" % (p, t.strip()[:30], m, ", name says tyre/wheel" if any(
                    s in t.lower() for s in ("tire", "tyre", "wheel")) else ""))
            names.append(" + ".join(one))
    how = ("detected: %d tyre-like clusters near the ground in %d axle groups%s; tyres %s; each rotationally "
           "symmetric about a lateral axis (largest radius in 16 sectors within 10 %%)"
           % (len(near), len(groups), " (the front and rear groups used)" if len(axles) > 2 else "", "; ".join(names)))
    return used, how


def centre_plane(P, keep, R, mass_of):
    """The lateral coordinate of the mass-symmetric plane: the median of the midpoints of the
    lateral mass quantiles q and 1-q (q = 0.02 ... 0.45), walked from each side."""
    X = P.deck.xyz
    ls, ms = [], []
    for o in keep:
        mo = mass_of(o)
        for k, i in enumerate(P.nodes[o]):
            if mo[k] > 0:
                ls.append(R[0][0] * X[3 * i] + R[0][1] * X[3 * i + 1] + R[0][2] * X[3 * i + 2]); ms.append(mo[k])
    order = sorted(range(len(ls)), key=ls.__getitem__)
    M = sum(ms)
    qs = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)

    def walk(seq):
        out, acc, j = [], 0.0, 0
        for q in qs:
            while acc < q * M and j < len(seq):
                acc += ms[seq[j]]; j += 1
            out.append(ls[seq[max(j - 1, 0)]])
        return out
    lo, hi = walk(order), walk(order[::-1])
    mids = sorted((a + b) / 2 for a, b in zip(lo, hi))
    c = (mids[4] + mids[5]) / 2
    return c, "mass-symmetric plane: median of the midpoints of the lateral mass quantiles q and 1-q, q = 0.02-0.45"
