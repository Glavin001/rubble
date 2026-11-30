"""Per-part node copies, lumped element masses, surface triangles and added masses of a
read LS-DYNA deck (lsdyna_deck.Deck). Used by fe_model.py. Standard library only.

Every part gets its own copy of each deck node its elements use; an element's mass is
lumped equally onto its distinct nodes (shells: A t rho + NSM A; solids: the trilinear
volume times rho; beams: rho A L, or rho V for discrete beams, + NSM L), as an explicit
code lumps it. Masses stay in deck units here.
"""
import math
from array import array

from fe_common import FACES, beam_mass_rule, shell_area, solid_volume


class Parts:
    """pids: every part id, sorted; per ordinal o: nodes[o] (deck node indices), mass[o]
    (element mass on each copy), added[o] (added mass on each copy), tris[o] (local
    indices, 3 per triangle) and stat[o]. first[i]/first_loc[i] give the first part owning
    deck node i and its local index there; more[i] lists further (ordinal, local) pairs."""

    def __init__(self, deck):
        self.deck = deck
        pids = set(deck.parts) | set(deck.shell_pid) | set(deck.solid_pid) | set(deck.beam_pid)
        self.pids = sorted(pids)
        self.ord = {p: k for k, p in enumerate(self.pids)}
        n = len(self.pids)
        self.nodes = [array("l") for _ in range(n)]
        self.mass = [array("d") for _ in range(n)]
        self.tris = [array("l") for _ in range(n)]
        self.stat = [dict(n_shell=0, n_solid=0, n_beam=0, area=0.0, volume=0.0, mass=0.0, ms=0.0) for _ in range(n)]
        N = len(deck.xyz) // 3
        self.first = array("l", [-1]) * N
        self.first_loc = array("l", [0]) * N
        self.more = {}
        self.skipped = {}          # reason -> count of elements not read
        self.undefined = sorted(p for p in pids if p not in deck.parts)
        self.mass_only = {}        # deck node -> ordinals whose copy of it carries only added mass

    def loc(self, o, i):
        """Local index of deck node i in part o, adding the copy when new."""
        f = self.first[i]
        if f == o:
            return self.first_loc[i]
        if f < 0:
            k = len(self.nodes[o]); self.nodes[o].append(i); self.mass[o].append(0.0)
            self.first[i] = o; self.first_loc[i] = k
            return k
        lst = self.more.get(i)
        if lst:
            for (oo, kk) in lst:
                if oo == o:
                    return kk
        k = len(self.nodes[o]); self.nodes[o].append(i); self.mass[o].append(0.0)
        self.more.setdefault(i, []).append((o, k))
        return k

    def owners(self, i):
        """[(ordinal, local)] of deck node i, the first owner first."""
        f = self.first[i]
        if f < 0:
            return []
        return [(f, self.first_loc[i])] + self.more.get(i, [])


def in_ranges(x, ranges):
    return any(a <= x <= b for a, b in ranges)


def build(deck, scaling=None, ranges=()):
    """Lumped element masses and triangles. scaling: None, or dict(dt=target step, tssfac)
    for the *CONTROL_TIMESTEP DT2MS < 0 estimate (mass added to elements whose step is below
    the target, LS-DYNA keyword manual), kept apart in stat["ms"] and P.ms_node."""
    P = Parts(deck)
    nid, X = deck.node_id, deck.xyz
    parts, secs, mats = deck.parts, deck.sections, deck.mats
    P.ms_node = {} if scaling else None
    P.ranged_mass = 0.0          # elements whose id is in an excluded range (hint)
    se, de, be = deck.shell_eid, deck.solid_eid, deck.beam_eid

    def mat(pid):
        p = parts.get(pid) or {}
        return mats.get(p.get("mid")) or {}

    def wave(pid, kind):
        m = mat(pid)
        if m.get("type") in ("RIGID", "NULL") or not m.get("ro") or not m.get("e"):
            return None
        E, nu, r = m["e"], m.get("pr") or 0.0, m["ro"]
        if kind == "shell":
            return math.sqrt(E / (r * (1 - nu * nu)))
        return None if nu >= 0.5 else math.sqrt(E * (1 - nu) / (r * (1 + nu) * (1 - 2 * nu)))

    def scale(o, ids, m, dt):
        if scaling and dt and dt < scaling["dt"]:
            add = m * ((scaling["dt"] / dt) ** 2 - 1)
            P.stat[o]["ms"] += add
            for i in ids:
                P.ms_node[(o, i)] = P.ms_node.get((o, i), 0.0) + add / len(ids)

    def skip(why):
        P.skipped[why] = P.skipped.get(why, 0) + 1

    def P3(i):
        return (X[3 * i], X[3 * i + 1], X[3 * i + 2])

    # ---- shells: 1 triangle (n3 == n4) or 2
    cache, sp, sn = {}, deck.shell_pid, deck.shell_n
    for e in range(len(sp)):
        pid = sp[e]
        c = cache.get(pid)
        if c is None:
            sec = secs.get((parts.get(pid) or {}).get("secid")) or {}
            m_ = mat(pid)
            c = cache[pid] = (P.ord[pid], sec.get("t", 0.0) or 0.0, m_.get("ro") or 0.0, sec.get("marea", 0.0) or 0.0,
                              wave(pid, "shell") if scaling else None)
        o, t, rho, marea, cw = c
        try:
            ids = [nid[sn[4 * e + k]] for k in range(4)]
        except KeyError:
            skip("shell with a node not in the deck"); continue
        a, b, cc, q = P3(ids[0]), P3(ids[1]), P3(ids[2]), P3(ids[3])
        area = shell_area(a, b, cc, q)
        m = area * (t * rho + marea)
        if ranges and in_ranges(se[e], ranges):
            P.ranged_mass += m; continue
        uniq = list(dict.fromkeys(ids))
        s = P.stat[o]; s["n_shell"] += 1; s["area"] += area; s["mass"] += m
        loc = [P.loc(o, i) for i in uniq]
        share = m / len(uniq)
        pm = P.mass[o]
        for k in loc:
            pm[k] += share
        if len(uniq) == 3:
            P.tris[o].extend((loc[0], loc[1], loc[2]))
        elif len(uniq) == 4:   # uniq is ids, in order
            P.tris[o].extend((loc[0], loc[1], loc[2], loc[0], loc[2], loc[3]))
        if cw and area > 0:
            if len(uniq) == 3:
                ls = 2 * area / max(math.dist(P3(uniq[j]), P3(uniq[(j + 1) % 3])) for j in range(3))
            else:
                ls = area / max(math.dist(P3(ids[j]), P3(ids[(j + 1) % 4])) for j in range(4))
            scale(o, uniq, m, scaling["tssfac"] * ls / cw)

    # ---- solids: boundary faces of each part (a face used by one element of the part)
    cache, so, s8 = {}, deck.solid_pid, deck.solid_n
    faces = {}
    for e in range(len(so)):
        pid = so[e]
        c = cache.get(pid)
        if c is None:
            c = cache[pid] = (P.ord[pid], mat(pid).get("ro") or 0.0, wave(pid, "solid") if scaling else None)
        o, rho, cw = c
        try:
            ids = [nid[s8[8 * e + k]] for k in range(8)]
        except KeyError:
            skip("solid with a node not in the deck"); continue
        pts = [P3(i) for i in ids]
        vol = solid_volume(pts)
        m = vol * rho
        if ranges and in_ranges(de[e], ranges):
            P.ranged_mass += m; continue
        uniq = list(dict.fromkeys(ids))
        s = P.stat[o]; s["n_solid"] += 1; s["volume"] += vol; s["mass"] += m
        share = m / len(uniq)
        pm = P.mass[o]
        for i in uniq:
            pm[P.loc(o, i)] += share
        fp = faces.setdefault(o, {})
        for f in FACES:
            u = list(dict.fromkeys(ids[k] for k in f))
            if len(u) < 3:
                continue
            key = tuple(sorted(u))
            if key in fp:
                del fp[key]
            else:
                fp[key] = u
        if cw and vol > 0:
            amax = max(shell_area(*[pts[k] for k in f]) for f in FACES)
            if amax > 0:
                scale(o, uniq, m, scaling["tssfac"] * vol / amax / cw)
    for o, fp in faces.items():
        tr = P.tris[o]
        for u in fp.values():
            l = [P.loc(o, i) for i in u]
            tr.extend((l[0], l[1], l[2]))
            if len(l) == 4:
                tr.extend((l[0], l[2], l[3]))

    # ---- beams: no triangles
    cache, bp, bn = {}, deck.beam_pid, deck.beam_n
    for e in range(len(bp)):
        pid = bp[e]
        c = cache.get(pid)
        if c is None:
            sec = secs.get((parts.get(pid) or {}).get("secid")) or {}
            area, vol = beam_mass_rule(sec) if sec else (0.0, None)
            c = cache[pid] = (P.ord[pid], mat(pid).get("ro") or 0.0, area, vol, sec.get("nsm") or 0.0)
        o, rho, area, vol, nsm = c
        try:
            i1, i2 = nid[bn[2 * e]], nid[bn[2 * e + 1]]
        except KeyError:
            skip("beam with a node not in the deck"); continue
        L = math.dist(P3(i1), P3(i2))
        m = rho * (vol if vol is not None else area * L) + nsm * L
        if ranges and in_ranges(be[e], ranges):
            P.ranged_mass += m; continue
        s = P.stat[o]; s["n_beam"] += 1; s["mass"] += m
        pm = P.mass[o]
        uniq = [i1] if i1 == i2 else [i1, i2]
        for i in uniq:
            pm[P.loc(o, i)] += m / len(uniq)
    P.added = [array("d", bytes(8 * len(P.nodes[o]))) for o in range(len(P.pids))]
    return P


def add_node(P, o, i):
    """A copy of deck node i in part o that carries only added mass (no element uses it there)."""
    if all(oo != o for oo, _ in P.owners(i)):
        P.mass_only.setdefault(i, set()).add(o)
    k = P.loc(o, i)
    while len(P.added[o]) < len(P.nodes[o]):
        P.added[o].append(0.0)
    return k


def spread(P, o, mass):
    """Added mass over part o's copies in proportion to their element mass (evenly if none)."""
    pm, ad = P.mass[o], P.added[o]
    tot = sum(pm)
    n = len(pm)
    for k in range(n):
        ad[k] += mass * (pm[k] / tot if tot > 0 else 1.0 / n)


def expand_general_sets(deck, P):
    """*SET_NODE_GENERAL / *SET_PART_GENERAL with the ALL, NODE, PART, DNODE and DPART options
    into plain sets. Returns the (keyword, id) of sets with other options (they stay empty)."""
    left, inv = [], None
    for kw, sid, cards, off in deck.general_sets:   # ids inside a transformed include carry its offsets
        node = kw.startswith("*SET_NODE")
        if not kw.removesuffix("_TITLE").endswith("_GENERAL") or not (node or kw.startswith("*SET_PART")):
            left.append((kw, sid)); continue
        ids, ok = set(), True
        for line in cards:
            opt = line[:10].strip().upper()
            vals = [int(v) + off["n" if opt in ("NODE", "DNODE") else "p"]
                    for v in deck.fields(line[10:], [10] * 7, False) if isinstance(v, float)]
            if opt == "ALL":
                ids |= set(deck.node_id) if node else set(P.pids)
            elif opt in ("PART", "DPART"):
                if node:
                    if inv is None:
                        inv = array("l", bytes(8 * (len(deck.xyz) // 3)))
                        for n, i in deck.node_id.items():
                            inv[i] = n
                    sel = {inv[i] for p in vals if p in P.ord for i in P.nodes[P.ord[p]]}
                else:
                    sel = set(vals)
                ids = ids | sel if opt == "PART" else ids - sel
            elif opt in ("NODE", "DNODE") and node:
                ids = ids | set(vals) if opt == "NODE" else ids - set(vals)
            else:
                ok = False
        if ok:
            (deck.node_sets if node else deck.part_sets)[sid] = sorted(ids)
        else:
            left.append((kw, sid))
    return left


def apply_part_inertia(deck, P):
    """*PART_INERTIA on a rigid part: its translational mass TM at the given centre (the node
    NODEID, else XC YC ZC) replaces its elements' lumped mass. Returns [(pid, element mass, TM, I6)]."""
    out = []
    for o, pid in enumerate(P.pids):
        it = (deck.parts.get(pid) or {}).get("inertia")
        if not it or it["tm"] <= 0:
            continue
        if ((deck.mats.get(deck.parts[pid]["mid"]) or {}).get("type")) != "RIGID":
            out.append((pid, P.stat[o]["mass"], None, None))
            continue
        if it["nodeid"] in deck.node_id:
            i = deck.node_id[it["nodeid"]]
        else:
            deck.xyz.extend(it["c"])
            i = len(deck.xyz) // 3 - 1
            P.first.append(-1); P.first_loc.append(0)
        old = P.stat[o]["mass"]
        for k in range(len(P.mass[o])):
            P.mass[o][k] = 0.0
        k = add_node(P, o, i)
        P.mass[o][k] = it["tm"]
        P.stat[o]["mass"] = it["tm"]
        out.append((pid, old, it["tm"], it["I6"]))
    return out
