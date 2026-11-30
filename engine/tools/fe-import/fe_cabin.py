#!/usr/bin/env python3
"""The passenger cabin in a frontal crash, measured as a crash lab does, from `fe_cabin`'s files.

    python3 -I tools/fe-import/fe_cabin.py RUN_DIR [--json OUT]        (from engine/)

RUN_DIR holds `meta.json`, `nodes.f32` and `beams.f32` (the lab example `fe_cabin`). Gauges
are picked from the car's own nodes at rest (template frame: forward +Z, up +Y, left +X):

- each front door's opening: the body nodes joined by a beam to the door (hinges, latch, seals)
  within 0.25 m of the door's side; the A-pillar is the opening's front edge, the B-pillar its
  rear edge, at the belt line (55 % of the door's height) and at the sill (the lowest quarter);
- the rear door's opening the same way (its rear edge: the C-pillar, its top the roof rail);
- toe pan, firewall and dash: the driver's side (+X) body nodes ahead of the A-pillar's base;
  the toe pan the most forward low one (sill height to +0.3 m, at most 0.4 m ahead), the firewall
  the most forward one from +0.3 m to the belt line (at most 0.35 m ahead), the dash the body node nearest the belt line 0.15 m behind
  the A-pillar's belt node, inboard (the steering column carries no nodes of its own);
- the datum: the cabin's rear (both B-pillar bases and both C-pillar bases), as a lab's
  post-test measurements are referred to the undeformed rear of the cell.

Per gauge: the change at its peak during the crash and its residual (mean of the last 50 ms),
elastic = peak - residual. Then the cabin's plastic work by member (beams classed by where
they lie against the gauges) and by 10 ms window, the first cabin beams to yield and the load
across the firewall's and the B-pillar's planes by role and part, the node budget's use
(Σk/m against 8.5e6 s^-2) and a static estimate of the cabin's elastic shortening under the
crash's peak force. Measuring only; the numbers describe our converted car, not the FE model.
"""
import json
import math
import os
import sys
from array import array

CAP = 8.5e6


def load(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    nn, nb = len(meta["nodes"]), len(meta["beams"])
    a = array("f")
    with open(os.path.join(d, "nodes.f32"), "rb") as f:
        a.frombytes(f.read())
    st = 2 + 3 * nn
    frames = []
    for i in range(len(a) // st):
        o = i * st
        frames.append((a[o], a[o + 1], a[o + 2:o + st]))
    b = array("f")
    with open(os.path.join(d, "beams.f32"), "rb") as f:
        b.frombytes(f.read())
    sb = 1 + 3 * nb
    bframes = [(b[i * sb], b[i * sb + 1:(i + 1) * sb]) for i in range(len(b) // sb)]
    return meta, frames, bframes


def sub(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


def dot(p, q):
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]


def norm(p):
    return math.sqrt(dot(p, p))


def unit(p):
    n = norm(p) or 1.0
    return (p[0] / n, p[1] / n, p[2] / n)


def cross(p, q):
    return (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])


def p50(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def pick_gauges(meta):
    N = meta["nodes"]
    rest = [n["rest"] for n in N]
    part = [n["part"] for n in N]
    nbr = [set() for _ in N]
    for b in meta["beams"]:
        if b["a"] < len(N) and b["b"] < len(N):
            nbr[b["a"]].add(b["b"])
            nbr[b["b"]].add(b["a"])
    doorish = lambda i: part[i].startswith("door") or part[i] == "zone:door"
    bodyish = lambda i: part[i] in ("body", "zone:cabin") or part[i].startswith("zone:cabin")
    alld = [i for i in range(len(N)) if doorish(i) and rest[i]]

    def doors(side):
        ds = [i for i in alld if (rest[i][0] > 0) == (side > 0)]
        if not ds:
            return None, None
        named = {}
        for i in ds:
            named.setdefault(part[i], []).append(i)
        if len(named) >= 2 and all(not k.startswith("zone:") for k in named):
            ks = sorted(named, key=lambda k: -sum(rest[i][2] for i in named[k]) / len(named[k]))
            return named[ks[0]], named[ks[1]]
        if len(named) == 1 and not next(iter(named)).startswith("zone:"):
            return ds, None  # one door on this side (a pickup's cab)
        zs = sorted(rest[i][2] for i in ds)
        # split at the largest gap in z near the middle (front door ahead of rear door)
        mid = zs[len(zs) // 2]
        return [i for i in ds if rest[i][2] >= mid], [i for i in ds if rest[i][2] < mid]

    g = {}
    for side, tag in ((1, "L"), (-1, "R")):
        fd, rd = doors(side)
        if not fd:
            continue
        for dn, d in (("F", fd), ("Rr", rd)):
            if not d:
                continue
            ys = sorted(rest[i][1] for i in d)
            ylo, yhi = ys[0], ys[-1]
            xm = sum(rest[i][0] for i in d) / len(d)
            zl, zh = min(rest[i][2] for i in d), max(rest[i][2] for i in d)
            # the opening's edges: the body node nearest each corner of the door's box (across
            # the car weighted 0.5: pillars sit inboard of the door skin)
            cand = [j for j in range(len(N)) if rest[j] and not doorish(j) and bodyish(j) and (rest[j][0] > 0) == (side > 0) and abs(rest[j][0] - xm) < 0.35]
            if len(cand) < 3:
                continue
            near = lambda tgt: min(cand, key=lambda j: math.sqrt(0.25 * (rest[j][0] - tgt[0]) ** 2 + (rest[j][1] - tgt[1]) ** 2 + (rest[j][2] - tgt[2]) ** 2))
            yb = ylo + 0.55 * (yhi - ylo)
            if dn == "F":
                g["A_belt_" + tag] = near((xm, yb, zh))
                g["A_sill_" + tag] = near((xm, ylo, zh))
                g["B_belt_" + tag] = near((xm, yb, zl))
                g["B_sill_" + tag] = near((xm, ylo, zl))
                g["roof_front_" + tag] = near((xm, yhi, 0.5 * (zl + zh)))
                g["_belt_y_" + tag] = yb
                if not rd:
                    # no rear door: the cab's rear corner behind the opening, low and high
                    g["C_sill_" + tag] = near((xm, ylo, zl - 0.45))
                    g["roof_rear_" + tag] = near((xm, yhi, zl - 0.3))
            else:
                g["C_sill_" + tag] = near((xm, ylo, zl))
                g["roof_rear_" + tag] = near((xm, yhi, 0.5 * (zl + zh)))
    if "A_sill_L" not in g:
        return g, None
    asl, abl = rest[g["A_sill_L"]], rest[g["A_belt_L"]]
    sy, yb = min(asl[1], rest[g["B_sill_L"]][1]), g["_belt_y_L"]
    body = [i for i in range(len(N)) if bodyish(i) and rest[i] and i not in g.values()]
    drv = [i for i in body if 0.1 < rest[i][0] < abs(asl[0]) - 0.15]
    toe = [i for i in drv if sy - 0.1 <= rest[i][1] < sy + 0.3 and asl[2] - 0.1 < rest[i][2] < asl[2] + 0.4]
    fw = [i for i in drv if sy + 0.3 <= rest[i][1] < yb and asl[2] - 0.1 < rest[i][2] < asl[2] + 0.35]
    if toe:
        g["toe_pan"] = max(toe, key=lambda i: rest[i][2])
    if fw:
        g["firewall"] = max(fw, key=lambda i: rest[i][2])
    dsh = [i for i in body if abs(rest[i][0]) < abs(abl[0]) - 0.15]
    if dsh:
        tgt = (0.35, yb, abl[2] - 0.15)
        g["dash"] = min(dsh, key=lambda i: norm(sub(rest[i], tgt)))
    return g, {"sill_y": sy, "belt_y": yb}


def classify(meta, g, lv):
    """Each cabin beam's member, from where its midpoint lies against the gauges."""
    N = meta["nodes"]
    rest = [n["rest"] for n in N]
    R = lambda k: rest[g[k]]
    xs = abs(R("A_sill_L")[0])
    sy, yb = lv["sill_y"], lv["belt_y"]
    roofy = min(R("roof_front_L")[1], R("roof_rear_L")[1] if "roof_rear_L" in g else 9)
    za, zab = R("A_sill_L")[2], R("A_belt_L")[2]
    zb = R("B_belt_L")[2]
    zc = R("C_sill_L")[2] if "C_sill_L" in g else zb - 0.9
    out = []
    for b in meta["beams"]:
        if b["zone"] != "cabin":
            out.append(None)
            continue
        pa, pb = rest[b["a"]], rest[b["b"]]
        x, y, z = (abs(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2)
        outer = x > xs - 0.22
        if b["role"] in ("hinge", "latch", "stop", "mount"):
            m = "hardware:" + b["role"]
        elif z > za - 0.1 and y < yb - 0.05 and not outer:
            m = "toe pan / firewall"
        elif z > zab - 0.45 and y >= yb - 0.05 and y < roofy - 0.12 and not outer:
            m = "dash / cowl"
        elif y > roofy - 0.12:
            m = "roof rail" if outer else "roof"
        elif outer and y < sy + 0.2:
            m = "sill"
        elif outer and z > zb + 0.25:
            m = "A-pillar"
        elif outer and abs(z - zb) <= 0.25:
            m = "B-pillar"
        elif z < zc + 0.15:
            m = "rear cell (C-pillar, rear floor, parcel)"
        elif x < 0.2 and y < sy + 0.4:
            m = "tunnel"
        elif y < sy + 0.25:
            m = "floor"
        else:
            m = "other cabin"
        out.append(m)
    return out


def analyse(d):
    meta, frames, bframes = load(d)
    N, B = meta["nodes"], meta["beams"]
    nn = len(N)
    mass = [n["mass"] for n in N]
    M = sum(mass)
    h = meta["heading"]
    g, lv = pick_gauges(meta)
    res = {"dir": d, "notes": meta["notes"], "mass_kg": M, "gauges": {k: N[v]["name"] for k, v in g.items() if not k.startswith("_")}}
    P = lambda fr, i: (fr[2][3 * i], fr[2][3 * i + 1], fr[2][3 * i + 2])
    # COM along the heading; contact = first frame of wall force over 20 kN
    com = [sum(mass[i] * dot(P(fr, i), h) for i in range(nn)) / M for fr in frames]
    t = [fr[0] for fr in frames]
    c0 = next((k for k, fr in enumerate(frames) if fr[1] > 2e4), 0)
    v = [(com[k + 1] - com[k - 1]) / ((t[k + 1] - t[k - 1]) * 1e-3) for k in range(1, len(frames) - 1)]
    v0 = v[max(c0 - 3, 0)]
    km = next((k for k in range(c0, len(v)) if v[k] <= 0), len(v) - 1)
    vend = sum(v[-40:]) / 40
    res.update(v0=v0, crush_com_m=com[km + 1] - com[c0], t_max_ms=t[km + 1] - t[c0], restitution=-vend / v0 if v0 else float("nan"), ke0_kj=0.5 * M * v0 * v0 * 1e-3, peak_force_kn=max(fr[1] for fr in frames) * 1e-3)
    if lv is None:
        res["error"] = "no door openings found"
        return res
    # the datum frame: the cabin's rear
    sides = [s for s in "LR" if "B_sill_" + s in g and "C_sill_" + s in g]

    def datum(get):
        bm = [sum(get(g["B_sill_" + s])[c] for s in sides) / len(sides) for c in range(3)]
        cm = [sum(get(g["C_sill_" + s])[c] for s in sides) / len(sides) for c in range(3)]
        ex = unit(sub(get(g["B_sill_L"]), get(g["B_sill_R"]))) if len(sides) == 2 else (1, 0, 0)
        ez = sub(bm, cm)
        ez = unit(sub(ez, tuple(dot(ez, ex) * c for c in ex)))
        ey = cross(ez, ex)
        return bm, ex, ey, ez

    rest = lambda i: tuple(N[i]["rest"])
    # gauges: distances (shortening positive) and longitudinal intrusion (rearward positive)
    dist = [("door opening at belt (A-B)", "A_belt", "B_belt"), ("door opening at sill (A-B)", "A_sill", "B_sill"), ("sill length (A-C)", "A_sill", "C_sill"), ("roof rail length", "roof_front", "roof_rear"), ("A-pillar to B-pillar base diagonal", "A_belt", "B_sill")]
    intr = [("toe pan", "toe_pan"), ("firewall", "firewall"), ("dash (steering column proxy)", "dash"), ("A-pillar base", "A_sill_L"), ("A-pillar at belt", "A_belt_L")]
    series = {}
    for name, a_, b_ in dist:
        for s in "LR":
            ka, kb = a_ + "_" + s, b_ + "_" + s
            if ka in g and kb in g:
                r0 = norm(sub(rest(g[ka]), rest(g[kb])))
                series[f"{name} {s}"] = (r0, [r0 - norm(sub(P(fr, g[ka]), P(fr, g[kb]))) for fr in frames])
    bm0, ex0, ey0, ez0 = datum(rest)
    for name, k in intr:
        if k not in g:
            continue
        i = g[k]
        q0 = sub(rest(i), bm0)
        z0, y0 = dot(q0, ez0), dot(q0, ey0)
        zz, yy = [], []
        for fr in frames:
            bm, ex, ey, ez = datum(lambda j: P(fr, j))
            q = sub(P(fr, i), bm)
            zz.append(z0 - dot(q, ez))
            yy.append(dot(q, ey) - y0)
        series[f"{name}: rearward"] = (z0, zz)
        series[f"{name}: upward"] = (y0, yy)

    # angles (in mrad, stored ×1e-3 so the table's "mm" column reads mrad): the sill's kink at
    # the B-pillar (A-B against B-C), the A- and B-pillars against the sill (the opening's shear)
    def ang(u, w):
        return math.acos(max(-1.0, min(1.0, dot(unit(u), unit(w)))))

    for s in "LR":
        ks = [k + "_" + s for k in ("A_sill", "B_sill", "C_sill", "A_belt", "B_belt")]
        if not all(k in g for k in ks):
            continue
        A, B_, C, Ab, Bb = (g[k] for k in ks)
        for name, f in (("sill kink at B-pillar (mrad)", lambda get: ang(sub(get(A), get(B_)), sub(get(B_), get(C)))),
                        ("A-pillar to sill angle (mrad)", lambda get: ang(sub(get(Ab), get(A)), sub(get(B_), get(A)))),
                        ("B-pillar to sill angle (mrad)", lambda get: ang(sub(get(Bb), get(B_)), sub(get(B_), get(A))))):
            a0 = f(rest)
            series[f"{name} {s}"] = (a0, [1e-3 * 1e3 * (f(lambda j: P(fr, j)) - a0) for fr in frames])
    tail =[k for k in range(len(frames)) if t[k] >= t[-1] - 50]
    gauges = {}
    for k, (r0, s) in series.items():
        span = s[c0:]
        pk = max(span, key=abs)
        resid = sum(s[j] for j in tail) / len(tail)
        tp = t[c0 + span.index(pk)] - t[c0]
        gauges[k] = {"rest_m": r0, "peak_mm": 1e3 * pk, "t_peak_ms": tp, "residual_mm": 1e3 * resid, "elastic_mm": 1e3 * (pk - resid)}
    res["gauge_change"] = gauges
    # plastic work by zone and by cabin member, and by time
    mem = classify(meta, g, lv)
    bt = [bf[0] for bf in bframes]
    nb = len(B)
    W = lambda bf, j: bf[1][3 * j + 2]
    last = bframes[-1]
    pz = {}
    for j, b in enumerate(B):
        pz[b["zone"]] = pz.get(b["zone"], 0) + W(last, j)
    res["plastic_by_zone_kj"] = {k: v * 1e-3 for k, v in sorted(pz.items(), key=lambda x: -x[1])}
    pm = {}
    for j, m in enumerate(mem):
        if m:
            pm[m] = pm.get(m, 0) + W(last, j)
    res["cabin_plastic_by_member_kj"] = {k: v * 1e-3 for k, v in sorted(pm.items(), key=lambda x: -x[1])}
    # by 10 ms window from contact
    tc = t[c0]
    win = {}
    prev = [0.0] * nb
    for bf in bframes:
        w = int((bf[0] - tc) // 10)
        if w < 0:
            prev = [W(bf, j) for j in range(nb)]
            continue
        for j, m in enumerate(mem):
            if m:
                dw = W(bf, j) - prev[j]
                if dw:
                    win.setdefault(w, {}).setdefault(m, 0.0)
                    win[w][m] += dw
        prev = [W(bf, j) for j in range(nb)]
    res["cabin_plastic_by_10ms_kj"] = {f"{10 * w}-{10 * w + 10}": {m: round(x * 1e-3, 2) for m, x in sorted(v.items(), key=lambda y: -y[1]) if x > 50} for w, v in sorted(win.items()) if w < 12}
    # bent fraction: cabin beams with a set over 0.1 % at the end / cabin yieldable
    cy = [j for j, b in enumerate(B) if b["zone"] == "cabin" and b["yieldable"]]
    bent = [j for j in cy if last[1][3 * j] == last[1][3 * j] and abs(last[1][3 * j] / B[j]["rest0"] - 1) > 1e-3]
    res["cabin_bent_frac"] = len(bent) / max(1, len(cy))
    bm_ = {}
    for j in bent:
        bm_[mem[j]] = bm_.get(mem[j], 0) + 1
    res["cabin_bent_by_member"] = bm_
    sets = [abs(last[1][3 * j] / B[j]["rest0"] - 1) for j in bent]
    res["cabin_bent_set_p50_pct"] = 100 * p50(sets) if sets else 0
    # first cabin yields
    first = {}
    for bf in bframes:
        for j in cy:
            if j in first:
                continue
            r = bf[1][3 * j]
            if r == r and abs(r / B[j]["rest0"] - 1) > 1e-3:
                first[j] = bf
    order = sorted(first, key=lambda j: first[j][0])
    rows = []
    for j in order[:12]:
        bf = first[j]
        b = B[j]
        pa, pb = N[b["a"]]["rest"], N[b["b"]]["rest"]
        dz = abs(pa[2] - pb[2]) / max(1e-6, norm(sub(pa, pb)))
        rows.append({"t_ms": round(bf[0] - tc, 1), "member": mem[j], "nodes": N[b["a"]]["name"] + "-" + N[b["b"]]["name"], "role": b["role"], "force_kn": round(bf[1][3 * j + 1] * 1e-3, 1), "yield_kn": round((b["tc"] or 0) * 1e-3, 1), "cos_along": round(dz, 2)})
    res["first_cabin_yields"] = rows
    res["cabin_yield_onset_ms"] = rows[0]["t_ms"] if rows else None
    # load across planes: the firewall (A-pillar base + 0.1 m) and the B-pillar
    planes = {"firewall plane": rest(g["A_sill_L"])[2] + 0.10, "B-pillar plane": rest(g["B_belt_L"])[2]}
    loads = {}
    for pn, zp in planes.items():
        cross_ = [j for j, b in enumerate(B) if (N[b["a"]]["rest"][2] - zp) * (N[b["b"]]["rest"][2] - zp) < 0]
        out = {}
        for ms in (10, 20, 30, 40, 50):
            k = min(range(len(bt)), key=lambda q: abs(bt[q] - tc - ms))
            bf = bframes[k]
            byp = {}
            for j in cross_:
                f = bf[1][3 * j + 1]
                if f != f:
                    continue
                b = B[j]
                pa, pb = N[b["a"]]["rest"], N[b["b"]]["rest"]
                cz = abs(pa[2] - pb[2]) / max(1e-6, norm(sub(pa, pb)))
                key = b["role"] + "|" + (b["part"] if b["part"] != "?" else b["zone"])
                byp[key] = byp.get(key, 0) + f * cz
            tot = sum(byp.values())
            out[f"{ms} ms"] = {"total_kn": round(tot * 1e-3), **{k: round(x * 1e-3) for k, x in sorted(byp.items(), key=lambda y: -abs(y[1]))[:6]}}
        loads[pn] = out
    res["plane_loads_kn"] = loads
    # the node budget: Σk/m of cabin nodes and front nodes, node masses
    zone_n = {}
    for b in B:
        for i in (b["a"], b["b"]):
            if i < nn:
                zone_n.setdefault(i, {}).setdefault(b["zone"], 0)
                zone_n[i][b["zone"]] += 1
    nz = {i: max(z, key=z.get) for i, z in zone_n.items()}
    bud = {}
    for z in ("cabin", "front_lower", "front_upper", "door", "rear"):
        ids = [i for i in nz if nz[i] == z]
        if not ids:
            continue
        km = [N[i]["km"] for i in ids]
        bud[z] = {"nodes": len(ids), "mass_p50_kg": round(p50([mass[i] for i in ids]), 2), "mass_sum_kg": round(sum(mass[i] for i in ids)), "km_p50": p50(km), "at_cap_95": sum(1 for x in km if x >= 0.95 * CAP), "under_half_cap": sum(1 for x in km if x < 0.5 * CAP)}
    res["budget"] = bud
    # beams of the cabin whose both nodes are within 5 % of the cap
    capb = [j for j in cy if N[B[j]["a"]]["km"] >= 0.95 * CAP and N[B[j]["b"]]["km"] >= 0.95 * CAP]
    res["cabin_beams_at_cap_both_nodes"] = f"{len(capb)} / {len(cy)}"
    # kL by zone (N)
    kl = {}
    for b in B:
        if b["k"] and b["role"] in ("structure", "panel", "brace", "all", "?"):
            kl.setdefault(b["zone"], []).append(b["k"] * b["rest0"])
    res["kL_p50_n"] = {z: round(p50(v)) for z, v in kl.items()}
    # static estimate: axial shortening of the cell A-pillar base -> B-pillar under the peak
    # force, F(z) = F_peak × (mass behind z) / M, EA(z) = Σ k L cos² of the beams crossing z
    zA, zB = rest(g["A_sill_L"])[2], rest(g["B_sill_L"])[2]
    Fp = res["peak_force_kn"] * 1e3
    steps = 20
    delta = 0.0
    ea_min = None
    for s in range(steps):
        z = zA - (s + 0.5) * (zA - zB) / steps
        mb = sum(mass[i] for i in range(nn) if N[i]["rest"] and N[i]["rest"][2] < z)
        ea = 0.0
        for b in B:
            pa, pb = N[b["a"]]["rest"], N[b["b"]]["rest"]
            if b["k"] and (pa[2] - z) * (pb[2] - z) < 0 and b["kind"] not in ("Support", "JbeamSupport") and b["zone"] in ("cabin", "door"):
                L = norm(sub(pa, pb))
                c = (pa[2] - pb[2]) / L
                ea += b["k"] * L * c * c
        ea_min = ea if ea_min is None else min(ea_min, ea)
        delta += Fp * mb / M / ea * (zA - zB) / steps if ea else 0
    res["static_estimate"] = {"F_peak_kn": round(Fp * 1e-3), "A_to_B_m": round(zA - zB, 3), "EA_eff_min_mn": round(ea_min * 1e-6, 1), "axial_shortening_mm": round(1e3 * delta, 1)}
    # bending in the side view: at the frame of the toe pan's largest rise, each station from
    # the C-pillar base to the A-pillar base carries the moment M = Σ f·c·(y − y_c) of its
    # beams' measured forces about the section's stiffness centroid, against the lattice's
    # EI = Σ k·L·c²·(y − y_c)² (body, doors, all beams crossing; supports left out). Elastic
    # rotation of the A end against the C end θ = ∫ M/EI dz and the rise of the A end
    # w = ∫ θ(z) dz: the lattice's own bending flex under the forces it carried, to compare
    # with the measured A-base rise; steel's EI is the rulebook's 24-76 × the lattice's.
    if "toe pan: upward" in series and "C_sill_L" in g:
        s_up = series["toe pan: upward"][1]
        kpk = max(range(c0, len(frames)), key=lambda q: s_up[q])
        tpk = t[kpk]
        kb = min(range(len(bframes)), key=lambda q: abs(bframes[q][0] - tpk))
        bfpk = bframes[kb]
        zC = rest(g["C_sill_L"])[2]
        nst = 16
        dz = (zA - zC) / nst
        rows, theta, w = [], 0.0, 0.0
        for s_ in range(nst):
            z = zC + (s_ + 0.5) * dz
            parts = []
            for j, b in enumerate(B):
                pa, pb = N[b["a"]]["rest"], N[b["b"]]["rest"]
                if not b["k"] or (pa[2] - z) * (pb[2] - z) >= 0 or b["kind"] in ("Support", "JbeamSupport") or b["zone"] not in ("cabin", "door"):
                    continue
                f = bfpk[1][3 * j + 1]
                if f != f:
                    continue
                L = norm(sub(pa, pb))
                c = (pa[2] - pb[2]) / L
                u = (z - pa[2]) / (pb[2] - pa[2])
                y = pa[1] + u * (pb[1] - pa[1])
                parts.append((b["k"] * L * c * c, f * abs(c), y))
            ea = sum(p[0] for p in parts)
            if not ea:
                continue
            yc = sum(p[0] * p[2] for p in parts) / ea
            ei = sum(p[0] * (p[2] - yc) ** 2 for p in parts)
            m = sum(p[1] * (p[2] - yc) for p in parts)
            nax = sum(p[1] for p in parts)
            theta += m / ei * dz
            w += theta * dz
            rows.append({"z": round(z, 2), "N_kn": round(nax * 1e-3), "M_knm": round(m * 1e-3, 1), "EI_mnm2": round(ei * 1e-6, 2), "y_c": round(yc, 2)})
        res["bending_estimate"] = {"t_ms": round(tpk - t[c0], 1), "theta_mrad": round(1e3 * theta, 1), "rise_mm": round(1e3 * w, 1), "measured_A_base_rise_mm": round(1e3 * series.get("A-pillar base: upward", (0, [0] * len(frames)))[1][kpk], 1), "stations": rows}
    return res


def show(r):
    print(f"{r['dir']}: {r['mass_kg']:.0f} kg, KE0 {r['ke0_kj']:.0f} kJ, crush (COM) {r['crush_com_m']:.3f} m at {r['t_max_ms']:.1f} ms, e {r['restitution']:.3f}, peak {r['peak_force_kn']:.0f} kN; {'; '.join(r['notes'])}")
    if "error" in r:
        print(r["error"])
        return
    print("gauges:", " ".join(f"{k}={v}" for k, v in r["gauges"].items()))
    print("| gauge | rest (m) | peak (mm) | at (ms) | residual (mm) | elastic (mm) |")
    for k, v in r["gauge_change"].items():
        print(f"| {k} | {v['rest_m']:.3f} | {v['peak_mm']:.1f} | {v['t_peak_ms']:.0f} | {v['residual_mm']:.1f} | {v['elastic_mm']:.1f} |")
    print("plastic by zone (kJ):", {k: round(v, 1) for k, v in r["plastic_by_zone_kj"].items()})
    print("cabin plastic by member (kJ):", {k: round(v, 2) for k, v in r["cabin_plastic_by_member_kj"].items()})
    print(f"cabin bent fraction {r['cabin_bent_frac']:.3f}, set p50 {r['cabin_bent_set_p50_pct']:.2f} %, by member {r['cabin_bent_by_member']}")
    for w, v in r["cabin_plastic_by_10ms_kj"].items():
        print(f"  {w} ms: {v}")
    print("first cabin yields:")
    for x in r["first_cabin_yields"]:
        print("  ", x)
    for pn, v in r["plane_loads_kn"].items():
        print(pn)
        for ms, x in v.items():
            print("  ", ms, x)
    print("budget:", r["budget"], "cabin beams with both nodes at the cap:", r["cabin_beams_at_cap_both_nodes"])
    print("kL p50 (N):", r["kL_p50_n"])
    print("static estimate:", r["static_estimate"])


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    r = analyse(a[0])
    show(r)
    if "--json" in a:
        json.dump(r, open(a[a.index("--json") + 1], "w"), indent=1)
    else:
        json.dump(r, open(os.path.join(a[0], "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
