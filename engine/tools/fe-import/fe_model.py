#!/usr/bin/env python3
"""Turn an LS-DYNA vehicle deck into a neutral, format-independent summary (format 2) that a
later stage reduces to a coarse node-beam car.

    python3 -I engine/tools/fe-import/fe_model.py RUN_DECK OUT_DIR [--hints FILE] [--name NAME]

Writes OUT_DIR/model.json (mass, axles, parts, joins, notes), OUT_DIR/nodes.f32 (x, y, z, mass
per node, float32, per part and contiguous) and OUT_DIR/tris.u32 (3 global node indices per
triangle), OUT_DIR/welds.f32 and welds.u32 (per weld: x, y, z, the gap it spans in m; the two
parts' indices in model.json's part order and its kind, WELD_KINDS). SI units and Rubble's axes: +X left, +Y up, +Z forward; ground at y = 0, the car's
centre plane at x = 0, the front axle at z = 0. The contract is in engine/docs/fe-import.md
("The neutral summary"). Anything the deck does not state and the reader cannot detect comes
from the hints file (engine/tools/fe-import/models/<name>.json, every key optional).

Standard library only. The deck is untrusted data: it is read, never executed.
"""
import argparse
import json
import os
import re
import sys
import time
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fe_detect as D  # noqa: E402
from fe_common import UNDERSTOOD, detect_units, mass_props, material_summary  # noqa: E402
from fe_joins import find_joins, nearest, node_links  # noqa: E402
from fe_parts import add_node, apply_part_inertia, build, expand_general_sets, spread  # noqa: E402
from lsdyna_deck import PART_OPTION_CARDS, Deck  # noqa: E402

HINT_KEYS = {"exclude_part_ids", "exclude_element_id_ranges", "exclude_part_name_patterns", "forward_axis", "up_axis",
             "axles", "dt2ms", "fuel_part_ids", "exclude_mass_parameters", "note"}
BARRIER_FILE = re.compile(r"(barrier|rigid_?wall|^wall|[/_-]wall|rmdb|\bmdb|pole|impactor)", re.I)
DUMMY_FILE = re.compile(r"(dummy|hybrid_?iii|hiii|\bh3_|thor|occupant|\batd)", re.I)
SET_FILE = re.compile(r"(^|[/_-])set[-_.]", re.I)
# the weld record's kind (welds.u32's third word)
WELD_KINDS = {"spotweld": 0, "rigid_body": 1, "weld_beam": 2, "tied_contact": 3}
INSTRUMENT_PART = re.compile(r"accelerometer", re.I)
READ = ("*KEYWORD", "*END", "*TITLE", "*COMMENT", "*NODE", "*ELEMENT_SHELL", "*ELEMENT_SOLID", "*ELEMENT_BEAM",
        "*ELEMENT_DISCRETE", "*ELEMENT_MASS", "*ELEMENT_INERTIA", "*PARAMETER", "*INCLUDE", "*DEFINE_TRANSFORMATION",
        "*SECTION_", "*MAT_", "*DEFINE_CURVE", "*CONSTRAINED_SPOTWELD", "*CONSTRAINED_GENERALIZED_WELD_SPOT",
        "*CONSTRAINED_NODAL_RIGID_BODY", "*CONSTRAINED_EXTRA_NODES_SET", "*CONSTRAINED_EXTRA_NODES_NODE",
        "*CONSTRAINED_RIGID_BODIES", "*CONSTRAINED_JOINT_", "*SET_NODE_LIST", "*SET_NODE_ADD", "*SET_PART_LIST", "*SET_PART_ADD",
        "*SET_SEGMENT", "*SET_SHELL", "*LOAD_BODY_", "*INITIAL_VELOCITY_GENERATION", "*INITIAL_VELOCITY_RIGID_BODY",
        "*CONTROL_TIMESTEP", "*CONTACT_TIED", "*CONTACT_SPOTWELD", "*CONTACT_TIEBREAK")
EXACT = ("*PART", "*SET_PART", "*SET_PART_TITLE", "*INITIAL_VELOCITY")
IGNORED_WHY = [("*CONTROL_", "solver controls"), ("*DATABASE_", "output requests"),
               ("*CONTACT_", "contact between surfaces (not a join)"), ("*RIGIDWALL_", "rigid walls (no mass)"),
               ("*CONNECTION_", "pre-processor connection metadata"), ("*HOURGLASS", "hourglass controls"),
               ("*AIRBAG_", "airbag and tyre gas models"), ("*BOUNDARY_", "boundary conditions"),
               ("*DEFINE_", "definitions used only by what is ignored"), ("*", "not interpreted")]


def r9(v):
    return float("%.9g" % v) if isinstance(v, float) else v


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return r9(o)


def in_ranges(x, ranges):
    return any(a <= x <= b for a, b in ranges)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("deck"); ap.add_argument("out")
    ap.add_argument("--hints"); ap.add_argument("--name")
    a = ap.parse_args()
    t0 = time.time()
    hints = json.load(open(a.hints)) if a.hints else {}
    bad = set(hints) - HINT_KEYS
    if bad:
        sys.exit("hints: unknown keys %s (known: %s)" % (sorted(bad), sorted(HINT_KEYS)))
    notes = []
    deck = Deck()
    deck.read(a.deck)
    u = detect_units(deck)
    L, M = u["L"], u["M"]
    name = a.name or os.path.basename(os.path.dirname(os.path.abspath(a.deck)))

    # ---- what is not the car
    run_file = os.path.relpath(os.path.abspath(a.deck), deck.root)
    file_reason = {}
    for path, src in deck.files:
        rel = os.path.relpath(path, deck.root)
        if src == "barrier":
            file_reason[rel] = "barrier"
        elif rel != run_file and BARRIER_FILE.search(rel):
            file_reason[rel] = "barrier"
        elif rel != run_file and DUMMY_FILE.search(rel):
            file_reason[rel] = "dummy"
        elif rel != run_file and SET_FILE.search(os.path.basename(rel)):
            file_reason[rel] = "instrumentation"
    for rel, why in sorted(file_reason.items()):
        notes.append("parts defined in %s are excluded as %s (%s)" % (
            rel, why, "a transformed include" if why == "barrier" and dict((os.path.relpath(p, deck.root), s)
                                                                          for p, s in deck.files).get(rel) == "barrier"
            else "its file name"))
    ranges = [tuple(r) for r in hints.get("exclude_element_id_ranges", [])]
    scaling = None
    tssfac = (deck.timestep or {}).get("tssfac") or 0.9
    if hints.get("dt2ms"):
        scaling = dict(dt=tssfac * abs(hints["dt2ms"]), tssfac=tssfac)
    elif deck.timestep and isinstance(deck.timestep.get("dt2ms"), float) and deck.timestep["dt2ms"] < 0:
        notes.append("the deck sets DT2MS = %g (mass scaling); its added mass is not estimated (no dt2ms hint)"
                     % deck.timestep["dt2ms"])
    P = build(deck, scaling, ranges)
    if P.skipped:
        notes.append("elements not read: %s" % P.skipped)
    if P.undefined:
        notes.append("elements of parts no *PART defines (no material, section: no mass): %s" % P.undefined[:20])
    left = expand_general_sets(deck, P)
    deck.resolve_set_adds()
    if left:
        notes.append("sets with options not expanded here (they are empty for everything that refers to them): %s"
                     % ", ".join("%s %d" % k for k in left[:12]))
    point_inertia = []
    for pid, old, tm, I6 in apply_part_inertia(deck, P):
        if tm is None:
            notes.append("*PART_INERTIA on part %d, which is not rigid: not applied" % pid)
        else:
            notes.append("*PART_INERTIA on rigid part %d: its mass %.3f kg at the given centre replaces its elements' "
                         "%.3f kg; its inertia tensor is added to the total" % (pid, tm * M, old * M))
            point_inertia.append(I6)
    if getattr(deck, "part_options_unread", None):
        notes.append("*PART options not read (those parts are missing): %s" % sorted(set(deck.part_options_unread)))
    ex_ids = hints.get("exclude_part_ids", [])
    ex_ids = {int(k): v for k, v in ex_ids.items()} if isinstance(ex_ids, dict) else {int(p): "hint" for p in ex_ids}
    pats = [re.compile(p, re.I) for p in hints.get("exclude_part_name_patterns", [])]
    excluded = {}
    for o, pid in enumerate(P.pids):
        pt = deck.parts.get(pid) or {}
        title = pt.get("title") or ""
        if pid in ex_ids:
            excluded[o] = ex_ids[pid]
        elif pt.get("file") in file_reason:
            excluded[o] = file_reason[pt["file"]]
            if excluded[o] == "instrumentation" and re.search("dummy", title, re.I):
                excluded[o] = "dummy"
        elif any(p.search(title) for p in pats):
            excluded[o] = "hint: name pattern"
        elif INSTRUMENT_PART.search(title):
            excluded[o] = "instrumentation"
    by_why = {}
    for o in sorted(excluded):
        if P.stat[o]["mass"] > 0 or len(P.nodes[o]):
            by_why.setdefault(excluded[o], []).append(o)
    for why, os_ in sorted(by_why.items()):
        top = sorted(os_, key=lambda o: -P.stat[o]["mass"])[:6]
        notes.append("excluded as %s: %d parts, %.3f kg of elements (%s%s)" % (
            why, len(os_), sum(P.stat[o]["mass"] for o in os_) * M, ", ".join("%d %s %.1f kg" % (
                P.pids[o], (deck.parts.get(P.pids[o]) or {}).get("title", "").strip()[:30], P.stat[o]["mass"] * M)
                for o in top), ", ..." if len(os_) > len(top) else ""))
    keep = [o for o in range(len(P.pids)) if o not in excluded and len(P.nodes[o])]
    keep_set = set(keep)
    ex_mass = {}

    def exclude(why, m):
        ex_mass[why] = ex_mass.get(why, 0.0) + m
    for o in excluded:
        exclude(excluded[o], P.stat[o]["mass"] + P.stat[o]["ms"])
    exclude("hint: element id range", P.ranged_mass)

    # ---- axes, ground, axles
    X, nid = deck.xyz, deck.node_id
    box = D.car_box(P, keep)
    up, us, uhow = D.detect_up(deck, hints, box)
    if us is None:
        mo = [(sum(P.mass[o][k] + P.added[o][k] for k in range(len(P.nodes[o]))), o) for o in keep]
        cg_u = sum(m * sum(X[3 * i + up] for i in P.nodes[o]) / len(P.nodes[o]) for m, o in mo) / sum(m for m, _ in mo)
        us = 1 if cg_u < (box[0][up] + box[1][up]) / 2 else -1
        uhow += "; sign: the mass centre is in the %s half" % ("lower" if us > 0 else "upper")
    def on_car(tgt):
        kind = tgt[0]
        if kind == "all":
            return True
        if kind == "part":
            return None if tgt[1] not in P.ord else P.ord[tgt[1]] not in excluded
        if kind == "node_set" and tgt[1] in deck.node_sets:
            ns = [nid[n] for n in deck.node_sets[tgt[1]] if n in nid]
            car = sum(1 for i in ns if any(o in keep_set for o, _ in P.owners(i)))
            return car > len(ns) / 2 if ns else None
        ps = deck.part_sets.get(tgt[1]) if kind == "part_set" else None
        if not ps:
            return None
        return sum(1 for p in ps if P.ord.get(p) in keep_set) > len(ps) / 2
    fw, fs, fhow = D.detect_forward(deck, hints, up, {f for f, w in file_reason.items() if w != "instrumentation"},
                                    on_car, notes)
    if fw == up:
        sys.exit("axes: forward and up are the same deck axis (%s)" % D.AX[up])
    R = D.frame(up, us, fw, fs)
    axles, ahow = D.detect_wheels(P, keep, R, L, hints)
    tyres = [w for ws in axles for w in ws]
    u0 = min(w["bottom"] for w in tyres)
    # parts wholly at or below the lowest tyre point (a ground plate) are not the car
    gnd = [o for o in keep if max(R[1][0] * X[3 * i] + R[1][1] * X[3 * i + 1] + R[1][2] * X[3 * i + 2]
                                  for i in P.nodes[o]) <= u0 + 0.005 / L]
    for o in gnd:
        excluded[o] = "ground (no node 5 mm above the lowest tyre point)"
        exclude(excluded[o], P.stat[o]["mass"] + P.stat[o]["ms"])
        notes.append("excluded as ground: part %d %s, %.1f kg (no node 5 mm above the lowest tyre point)" % (
            P.pids[o], (deck.parts.get(P.pids[o]) or {}).get("title", "").strip()[:30], P.stat[o]["mass"] * M))
    keep = [o for o in keep if o not in gnd]
    keep_set = set(keep)

    # ---- added masses
    added = dict(part_added=0.0, point=0.0)
    orphans = []

    def on_node(i, m, inertia=None):
        own = [(o, k) for (o, k) in P.owners(i) if o in keep_set]
        if own:
            o, k = max(own, key=lambda ok: (P.mass[ok[0]][ok[1]], -P.pids[ok[0]]))
            P.added[o][k] += m; added["point"] += m
        elif P.owners(i):
            exclude(excluded[P.owners(i)[0][0]], m)
        else:
            orphans.append((i, m))
    pmass = {k.upper(): v for k, v in hints.get("exclude_mass_parameters", {}).items()}
    for (eid, n, m, pid, src, f, prm) in deck.elmass:
        if n not in nid:
            exclude("node not in the deck", m)
        elif in_ranges(eid, ranges):
            exclude("hint: element id range", m)
        elif prm in pmass:
            exclude(pmass[prm], m)
        elif src == "barrier" or file_reason.get(f) in ("barrier", "dummy"):   # a set file's masses stay
            exclude(file_reason.get(f, "barrier"), m)
        else:
            on_node(nid[n], m)
    for (eid, n, m, I6, f) in deck.elinertia:
        if n in nid and not in_ranges(eid, ranges) and file_reason.get(f) not in ("barrier", "dummy"):
            on_node(nid[n], m); point_inertia.append(I6)
        else:
            exclude("hint: element id range" if n in nid else "node not in the deck", m)
    unresolved_ms = []
    for (eid, ns, m, pid, src, f, prm) in getattr(deck, "elmass_set", []):
        nodes = [nid[n] for n in deck.node_sets.get(ns, []) if n in nid]
        if in_ranges(eid, ranges) or prm in pmass or src == "barrier" or file_reason.get(f) in ("barrier", "dummy"):
            exclude("hint: element id range" if in_ranges(eid, ranges) else pmass.get(prm) or file_reason.get(f, "barrier"), m)
        elif not nodes:
            exclude("*ELEMENT_MASS_NODE_SET on an empty or unresolved node set", m)
            unresolved_ms.append((eid, ns, m * M, f))
        else:
            for i in nodes:
                on_node(i, m / len(nodes))
    if unresolved_ms:
        notes.append("*ELEMENT_MASS_NODE_SET on node sets not resolved here (mass left out): %s" % ", ".join(
            "element %d set %d %.2f kg (%s)" % u for u in unresolved_ms[:8]))
    if getattr(deck, "elmass_set", None):
        notes.append("*ELEMENT_MASS_NODE_SET (%d): each mass is shared equally by its set's nodes (the total, not per "
                     "node: our reading of the manual, unverified)" % len(deck.elmass_set))
    if deck.elinertia:
        notes.append("*ELEMENT_INERTIA: %d point masses placed; their own inertia is added to the total "
                     "(taken as given in the deck's global axes)" % len(deck.elinertia))
    fuel = set(hints.get("fuel_part_ids", []))
    deck_added = [0.0]
    for (pid, add, fin, src, f, prm) in deck.mass_part:
        o = P.ord.get(pid)
        tgt = (fin - P.stat[o]["mass"]) if (o is not None and fin > 0) else add
        deck_added[0] += tgt
        if o is None or not len(P.nodes[o]):
            exclude("added mass on a part with no elements", tgt)
        elif o in excluded:
            exclude(excluded[o], tgt)
        elif pid in fuel:
            exclude("fuel", tgt)
        elif file_reason.get(f) in ("barrier", "dummy"):
            exclude(file_reason[f], tgt)
        elif prm in pmass:
            exclude(pmass[prm], tgt)
        else:
            spread(P, o, tgt); added["part_added"] += tgt
    for (sid, add, fin, src, f, prm) in deck.mass_part_set:
        if prm in pmass:
            exclude(pmass[prm], add); deck_added[0] += add
            continue
        os_ = [P.ord[p] for p in deck.part_sets.get(sid, []) if p in P.ord and P.ord[p] in keep_set]
        tot = sum(P.stat[o]["mass"] for o in os_)
        tgt = fin - tot if fin > 0 else add
        deck_added[0] += tgt
        if not os_ or tot <= 0:
            exclude("added mass on a part set with no kept elements", tgt)
            continue
        for o in os_:
            spread(P, o, tgt * P.stat[o]["mass"] / tot)
        added["part_added"] += tgt
    links = node_links(deck, P)
    if orphans:   # point masses on nodes no element uses: the rigid part the node is an extra node of,
        # else the part with most nodes in its nodal rigid body, else the part with the nearest node
        how = {}
        rest = []
        for i, m in orphans:
            xo = sorted(o for o in links["xn"].get(i, ()) if o in keep_set)
            peers = {}
            for k in links["nrb_of"].get(i, ()):
                for j in links["nrb_nodes"][k]:
                    for (o, _) in P.owners(j):
                        if o in keep_set and o not in P.mass_only.get(j, ()):
                            peers[o] = peers.get(o, 0) + 1
            o = xo[0] if xo else (min(peers, key=lambda q: (-peers[q], P.pids[q])) if peers else None)
            if o is None:
                rest.append((i, m)); continue
            how["extra node" if xo else "nodal rigid body"] = how.get("extra node" if xo else "nodal rigid body", 0) + 1
            P.added[o][add_node(P, o, i)] += m; added["point"] += m
        for r_m in (0.05, 1.0):
            if not rest:
                break
            q = [(X[3 * i], X[3 * i + 1], X[3 * i + 2], r_m / L, None, frozenset()) for i, _ in rest]
            left = []
            for (i, m), b in zip(rest, nearest(P, q, keep, r_m / L)):
                if b[1] < 0:
                    left.append((i, m)); continue
                how["nearest node within %g m" % r_m] = how.get("nearest node within %g m" % r_m, 0) + 1
                P.added[b[1]][add_node(P, b[1], i)] += m; added["point"] += m
            rest = left
        for i, m in rest:
            exclude("point mass with no part within 1 m", m)
        notes.append("%d point masses sit on nodes no element uses; each is put on a mass-only node of the part "
                     "found by: %s%s" % (len(orphans), how, ", %d left out (no part within 1 m)" % len(rest) if rest else ""))
    if scaling:
        for (o, i), m in P.ms_node.items():
            if o in keep_set:
                P.added[o][P.loc(o, i)] += m
        notes.append("mass scaling estimated for DT2MS = %g (hint), TSSFAC %g: %.3f kg added to %d parts' nodes"
                     % (hints["dt2ms"], tssfac, sum(P.stat[o]["ms"] for o in keep) * M,
                        len([o for o in keep if P.stat[o]["ms"] > 0])))
    for o in keep:   # mass-only copies added late
        while len(P.added[o]) < len(P.nodes[o]):
            P.added[o].append(0.0)

    cl, chow = D.centre_plane(P, keep, R, lambda o: [P.mass[o][k] + P.added[o][k] for k in range(len(P.nodes[o]))])
    f0 = sum(w["c"][2] for w in axles[0]) / len(axles[0])
    o3 = (cl, u0, f0)

    def T(p):
        r = D.rot(R, p)
        return ((r[0] - o3[0]) * L, (r[1] - o3[1]) * L, (r[2] - o3[2]) * L)

    # ---- nodes, triangles, parts
    xyz_out, m_out, tri_out = array("f"), array("f"), array("I")
    allx, allm = [], []
    parts_out = []
    layers = dict(elements=0.0, part_added=added["part_added"] * M, point=added["point"] * M,
                  excluded=sum(ex_mass.values()) * M)
    if scaling:
        layers["mass_scaling"] = sum(P.stat[o]["ms"] for o in keep) * M
    for o, pid in enumerate(P.pids):
        pt = deck.parts.get(pid) or {}
        s = P.stat[o]
        mat = deck.mats.get(pt.get("mid"))
        sec = deck.sections.get(pt.get("secid")) or {}
        kinds = [k for k, n in (("shell", s["n_shell"]), ("solid", s["n_solid"]), ("beam", s["n_beam"])) if n]
        rec = dict(id=pid, name=(pt.get("title") or "").strip(), kind=kinds[0] if len(kinds) == 1 else ("mixed" if kinds else "empty"),
                   material=material_summary(mat, deck.curves, u),
                   thickness_m=(sec.get("t") or 0.0) * L if s["n_shell"] else None,
                   mass_kg=s["mass"] * M, added_mass_kg=0.0, centroid_m=None, box_lo_m=None, box_hi_m=None,
                   n_elements=s["n_shell"] + s["n_solid"] + s["n_beam"], area_m2=s["area"] * L * L if s["n_shell"] else None,
                   volume_m3=s["volume"] * L ** 3 if s["n_solid"] else None, node_start=len(m_out), node_count=0,
                   tri_start=len(tri_out) // 3, tri_count=0, excluded=excluded.get(o), file=pt.get("file"))
        if o in keep_set:
            base = len(m_out)
            lo, hi, cm, mt = [1e300] * 3, [-1e300] * 3, [0.0] * 3, 0.0
            for k, i in enumerate(P.nodes[o]):
                p = T((X[3 * i], X[3 * i + 1], X[3 * i + 2]))
                m = (P.mass[o][k] + P.added[o][k]) * M
                xyz_out.extend(p); m_out.append(m); allx.append(p); allm.append(m)
                for j in range(3):
                    lo[j] = min(lo[j], p[j]); hi[j] = max(hi[j], p[j]); cm[j] += m * p[j]
                mt += m
            tri_out.extend(base + k for k in P.tris[o])
            layers["elements"] += s["mass"] * M
            rec.update(added_mass_kg=mt - s["mass"] * M - s["ms"] * M if scaling else mt - s["mass"] * M,
                       centroid_m=[c / mt for c in cm] if mt > 0 else [(a + b) / 2 for a, b in zip(lo, hi)],
                       box_lo_m=lo, box_hi_m=hi, node_count=len(P.nodes[o]), tri_count=len(P.tris[o]) // 3)
        parts_out.append(rec)
    Mt, cg, I = mass_props(allx, allm)
    if point_inertia:
        RT = lambda I6: [[I6[0], I6[1], I6[2]], [I6[1], I6[3], I6[4]], [I6[2], I6[4], I6[5]]]
        for I6 in point_inertia:
            A = RT(I6)
            B = [[sum(R[i][a_] * A[a_][b_] * R[j][b_] for a_ in range(3) for b_ in range(3)) for j in range(3)] for i in range(3)]
            s_ = M * L * L
            I["xx"] += B[0][0] * s_; I["yy"] += B[1][1] * s_; I["zz"] += B[2][2] * s_
            I["xy"] += B[0][1] * s_; I["xz"] += B[0][2] * s_; I["yz"] += B[1][2] * s_
    # the deck's total, counted from the cards (not from what was placed): it must equal
    # everything placed plus everything excluded
    deck_total = (sum(s["mass"] + s["ms"] for s in P.stat) + P.ranged_mass + sum(e[2] for e in deck.elmass)
                  + sum(e[2] for e in deck.elinertia) + sum(e[2] for e in getattr(deck, "elmass_set", []))
                  + deck_added[0]) * M
    total_check = sum(allm) + layers["excluded"]
    if abs(total_check - deck_total) > 1e-6 * deck_total:
        sys.exit("mass bookkeeping: placed + excluded = %.6f kg but the deck holds %.6f kg" % (total_check, deck_total))

    # ---- axles out
    ax_out = []
    for ws in axles:
        cs = [T_from_rot(w["c"], o3, L) for w in ws]
        ax_out.append(dict(z_m=sum(c[2] for c in cs) / len(cs), track_m=abs(cs[0][0] - cs[1][0]),
                           wheel_centres_m=cs, tyre_radius_m=sum(w["R"] for w in ws) / len(ws) * L, how=ahow))
    lo = [min(p[k] for p in allx) for k in range(3)]
    hi = [max(p[k] for p in allx) for k in range(3)]

    # ---- joins
    weld = set()
    for o in keep:
        pt = deck.parts.get(P.pids[o]) or {}
        mt_ = (deck.mats.get(pt.get("mid")) or {}).get("type") or ""
        sec = deck.sections.get(pt.get("secid")) or {}
        if mt_.startswith("SPOTWELD") or (sec.get("kind") == "BEAM" and int(sec.get("elform") or 0) == 9):
            weld.add(o)
    J = find_joins(deck, P, keep_set, weld, L, notes, links)
    joins = []
    weld_f, weld_u = array("f"), array("I")
    for (pa, pb, kind, jt), r in sorted(J.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or "")):
        pts = r["pts"]
        if len(pts) > 16:
            pts = [pts[round(k * (len(pts) - 1) / 15)] for k in range(16)]
        joint = None
        if kind == "joint":
            joint = dict(type=jt, axis=list(D.rot(R, r["axis"])) if r["axis"] else None)
        rec = dict(a=pa, b=pb, kind=kind, count=r["count"], points_m=[T(p) for p in pts], joint=joint)
        if r["gaps"]:
            g = sorted(x[1] * L for x in r["gaps"])
            q = lambda f: g[min(len(g) - 1, int(f * len(g)))]
            rec["gap_m"] = dict(p10=q(0.1), p50=q(0.5), p90=q(0.9), max=g[-1])
            for p, gp in r["gaps"]:
                weld_f.extend(T(p)); weld_f.append(gp * L)
                weld_u.extend((r["ords"][0], r["ords"][1], WELD_KINDS[kind]))
        joins.append(rec)

    # ---- notes on what was not read
    seen = {}
    for (src, kw), n in deck.keyword_counts.items():
        if kw in EXACT or (kw.startswith(READ) and not kw.startswith("*CONSTRAINED_JOINT_STIFFNESS")) or (
                kw.startswith("*PART_") and set(kw[6:].split("_")) <= set(PART_OPTION_CARDS)):
            continue
        if kw.startswith("*SET_") and "GENERAL" in kw:
            continue
        why = next(w for p, w in IGNORED_WHY if kw.startswith(p))
        seen.setdefault(why, []).append("%s x%d" % (kw, n))
    for why, kws in seen.items():
        notes.append("ignored, %s: %s" % (why, ", ".join(sorted(kws))))
    for kw, n in sorted(getattr(deck, "other_elements", {}).items()):
        notes.append("element cards not read: %s x%d lines (no mass or geometry taken from them)" % (kw, n))
    if getattr(deck, "transform_not_applied", None):
        notes.append("include transformations not applied (barrier geometry only): %s" % deck.transform_not_applied)
    if getattr(deck, "nrb_inertia", 0):
        notes.append("*CONSTRAINED_NODAL_RIGID_BODY_INERTIA x%d: its given mass and inertia are not applied" % deck.nrb_inertia)
    if deck.mat_adds:
        notes.append("*MAT_ADD_* / *MAT_THERMAL_* cards (%d) are not materials and are not read" % len(deck.mat_adds))
    mm = {}
    for o in keep:
        t = (deck.mats.get((deck.parts.get(P.pids[o]) or {}).get("mid")) or {}).get("type", "(no material)")
        if t not in UNDERSTOOD:
            mm[t] = mm.get(t, 0) + 1
    for t, n in sorted(mm.items()):
        notes.append("material model %s (%d parts): density and modulus from card 1 only; yield and flow stress null" % (t, n))
    notes += ["inertia is about the CG in Rubble axes; products of inertia are I_xy = -sum m x y (tensor convention)",
              "height_m is the highest node above the ground (y = 0); length_m and width_m are the car's extents",
              "the ground is the lowest tyre point; tyre_radius_m is the tyre's outer radius (mean of 16 sectors)",
              "a part's added_mass_kg is everything on its nodes beyond its elements' mass (point masses, "
              "*ELEMENT_MASS_PART), not mass scaling"]

    model = dict(format=2, name=name,
                 source=dict(deck=os.path.basename(a.deck), files=[os.path.relpath(p, deck.root) for p, _ in deck.files],
                             units=u["name"], axes="%s; up: %s; forward: %s; centre plane: %s; units: %s" % (
                                 D.frame_text(R), uhow, fhow, chow, u["how"])),
                 mass=dict(total_kg=Mt, cg_m=cg, inertia_kgm2=I, layers_kg=layers,
                           excluded_by_reason_kg={k: v * M for k, v in sorted(ex_mass.items()) if v},
                           deck_total_kg=deck_total),
                 axles=ax_out, wheelbase_m=ax_out[0]["z_m"] - ax_out[-1]["z_m"],
                 length_m=hi[2] - lo[2], width_m=hi[0] - lo[0], height_m=hi[1],
                 parts=parts_out, joins=joins, notes=notes)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "model.json"), "w") as f:
        json.dump(clean(model), f, indent=1)
        f.write("\n")
    nodes = array("f")
    for k in range(len(m_out)):
        nodes.extend((xyz_out[3 * k], xyz_out[3 * k + 1], xyz_out[3 * k + 2], m_out[k]))
    if sys.byteorder != "little":
        nodes.byteswap(); tri_out.byteswap(); weld_f.byteswap(); weld_u.byteswap()
    with open(os.path.join(a.out, "nodes.f32"), "wb") as f:
        nodes.tofile(f)
    with open(os.path.join(a.out, "tris.u32"), "wb") as f:
        tri_out.tofile(f)
    with open(os.path.join(a.out, "welds.f32"), "wb") as f:
        weld_f.tofile(f)
    with open(os.path.join(a.out, "welds.u32"), "wb") as f:
        weld_u.tofile(f)
    kinds = {}
    for j in joins:
        kinds[j["kind"]] = kinds.get(j["kind"], 0) + 1
    print("%s: %.1f kg, CG (%.3f, %.3f, %.3f) m, wheelbase %.3f m, %d parts (%d excluded), %d nodes, %d triangles, "
          "joins %s, %.1f s" % (name, Mt, cg[0], cg[1], cg[2], model["wheelbase_m"], len(parts_out), len(excluded),
                                len(m_out), len(tri_out) // 3, kinds, time.time() - t0))


def T_from_rot(c, o3, L):
    return [(c[k] - o3[k]) * L for k in range(3)]


if __name__ == "__main__":
    main()
