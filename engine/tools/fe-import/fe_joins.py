"""How the parts of a read deck join, for the whole car. Used by fe_model.py; standard
library only. Kinds:

- shared_nodes: deck nodes used by elements of both parts (merged meshes);
- spotweld: *CONSTRAINED_SPOTWELD node pairs, *CONSTRAINED_GENERALIZED_WELD_SPOT node sets;
- rigid_body: one *CONSTRAINED_NODAL_RIGID_BODY spanning both parts, *CONSTRAINED_RIGID_BODIES;
- extra_nodes: nodes of one part's elements made extra nodes of a rigid part;
- joint: *CONSTRAINED_JOINT_* node pairs n1/n2, each node mapped to its part through element
  membership, else the rigid part it is an extra node of, else the parts of the nodal rigid
  body it belongs to; the axis is n1 -> n3 where the joint has one;
- weld_beam: spot-weld elements (beams or hexes of a SPOTWELD material, or ELFORM 9 beams)
  tied by contact: each end goes to the nearest node of a master part within TIE_M;
- tied_contact: slave nodes of other *CONTACT_TIED_* / *CONTACT_SPOTWELD / *CONTACT_TIEBREAK_*
  to the nearest master-part node within TIE_M;
- discrete: *ELEMENT_DISCRETE springs and dampers, nodes mapped as for joints.
The nearest-node searches are one pass over a grid (no pair search).
"""
import math

TIE_M = 0.008      # the search radius (a shell node of the tied sheet: up to about one element edge away)
NEAR_M = 0.004     # reported apart: ties found within this
SLAVE_TYPES = {0: "segment set", 1: "shell set", 2: "part set", 3: "part", 4: "node set", 5: "all", 6: "all but part set"}


def contact_sets(deck, P, kw, block):
    """(slave parts, slave nodes, master parts) of a tied contact: ordinals / deck node indices."""
    cards = list(block)
    if "_ID" in kw or "_TITLE" in kw:
        cards = cards[1:]
    if "_MPP" in kw:
        cards = cards[1:]
        if cards and cards[0].lstrip().startswith("&"):
            cards = cards[1:]
    f = deck.fields(cards[0], [10] * 8, False) if cards else [None] * 8
    ids = lambda x: int(x) if isinstance(x, float) else 0

    def resolve(sid, typ, master):
        allp = set(range(len(P.pids)))
        if typ == 2:
            return {P.ord[p] for p in deck.part_sets.get(sid, []) if p in P.ord}, None
        if typ == 3:
            return ({P.ord[sid]} if sid in P.ord else set()), None
        if typ == 5:
            return allp, None
        if typ == 6:
            return allp - {P.ord[p] for p in deck.part_sets.get(sid, []) if p in P.ord}, None
        if typ == 4 and not master:
            return None, [deck.node_id[n] for n in deck.node_sets.get(sid, []) if n in deck.node_id]
        if typ == 0:
            nodes = [deck.node_id[n] for n in deck.segment_sets.get(sid, []) if n in deck.node_id]
        elif typ == 1:
            want = set(deck.shell_sets.get(sid, []))
            nodes = []
            for e, eid in enumerate(deck.shell_eid):
                if eid in want:
                    nodes.extend(deck.node_id[n] for n in deck.shell_n[4 * e:4 * e + 4] if n in deck.node_id)
        else:
            return set(), None
        if master:
            return {o for i in nodes for (o, _) in P.owners(i)}, None
        return None, nodes
    sp, sn = resolve(ids(f[0]), ids(f[2]), False)
    mp, _ = resolve(ids(f[1]), ids(f[3]), True)
    return sp, sn, mp, (ids(f[0]), SLAVE_TYPES.get(ids(f[2]), "?"), ids(f[1]), SLAVE_TYPES.get(ids(f[3]), "?"))


def nearest(P, queries, cand, cell):
    """queries: [(x, y, z, r, allowed set or None, excluded set)]; cand: ordinals scanned.
    Returns per query [d1, o1, d2, o2]: the nearest node of two different parts (o = -1: none)."""
    X = P.deck.xyz
    grid = {}
    for qi, q in enumerate(queries):
        c = (int(q[0] // cell), int(q[1] // cell), int(q[2] // cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    grid.setdefault((c[0] + dx, c[1] + dy, c[2] + dz), []).append(qi)
    best = [[q[3] * q[3], -1, q[3] * q[3], -1] for q in queries]
    for o in cand:
        for i in P.nodes[o]:
            x, y, z = X[3 * i], X[3 * i + 1], X[3 * i + 2]
            lst = grid.get((int(x // cell), int(y // cell), int(z // cell)))
            if not lst:
                continue
            for qi in lst:
                q = queries[qi]
                if o in q[5] or (q[4] is not None and o not in q[4]):
                    continue
                d = (x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2
                b = best[qi]
                if o == b[1]:
                    if d < b[0]: b[0] = d
                elif d < b[0]:
                    if b[1] >= 0:
                        b[2], b[3] = b[0], b[1]
                    b[0], b[1] = d, o
                elif o == b[3]:
                    if d < b[2]: b[2] = d
                elif d < b[2]:
                    b[2], b[3] = d, o
    return best


def node_links(deck, P):
    """xn: deck node -> ordinals of the rigid parts it is an extra node of; nrb_nodes[k]: deck
    nodes of nodal rigid body k; nrb_of: deck node -> its nodal rigid bodies."""
    nid = deck.node_id
    xn = {}
    for (pid, ns) in deck.extra_nodes:
        for n in deck.node_sets.get(ns, []):
            if n in nid and pid in P.ord:
                xn.setdefault(nid[n], set()).add(P.ord[pid])
    for (pid, n) in deck.extra_node_single:
        if n in nid and pid in P.ord:
            xn.setdefault(nid[n], set()).add(P.ord[pid])
    nrb_nodes, nrb_of = [], {}
    for k, (pid, ns) in enumerate(deck.nrb):
        idx = [nid[n] for n in deck.node_sets.get(ns, []) if n in nid]
        nrb_nodes.append(idx)
        for i in idx:
            nrb_of.setdefault(i, []).append(k)
    return dict(xn=xn, nrb_nodes=nrb_nodes, nrb_of=nrb_of)


def find_joins(deck, P, keep, weld, L, notes, links):
    """All joins between kept parts (ordinals in keep). weld: ordinals of spot-weld parts.
    L: metres per deck length unit. Returns {(a pid, b pid, kind, joint type): dict(count, pts, axis,
    gaps, ords)}: `gaps` per weld (spot weld, weld set, nodal rigid body, weld beam or hex, tied
    contact) its point and the gap it spans in deck units (the two parts' nearest nodes in it, a
    weld element's end to end, a tied node to its master node); `ords` the pair's ordinals."""
    X, nid = deck.xyz, deck.node_id
    J, dropped = {}, {}
    pos = lambda i: (X[3 * i], X[3 * i + 1], X[3 * i + 2])

    def add(oa, ob, kind, pt, jt=None, axis=None, gap=None):
        if oa == ob:
            return
        if oa not in keep or ob not in keep:
            dropped[kind] = dropped.get(kind, 0) + 1
            return
        a, b = sorted((P.pids[oa], P.pids[ob]))
        r = J.setdefault((a, b, kind, jt), dict(count=0, pts=[], axis=axis, gaps=[], ords=tuple(sorted((oa, ob)))))
        r["count"] += 1; r["pts"].append(pt)
        if gap is not None:
            r["gaps"].append((pt, gap))

    def dd(p, q):
        return math.sqrt(sum((p[k] - q[k]) ** 2 for k in range(3)))

    def set_gap(idx, ou, ov):
        """The gap a weld set spans between parts ou and ov: the nearest pair of their nodes in it."""
        A = [i for i in idx if ou in elem_parts(i)]
        B = [i for i in idx if ov in elem_parts(i)]
        return min((dd(pos(i), pos(j)) for i in A for j in B), default=None)

    mo = P.mass_only   # copies that carry only a point mass are not element membership
    elem_parts = lambda i: sorted({o for (o, _) in P.owners(i) if o in keep and o not in mo.get(i, ())})
    xn, nrb_nodes, nrb_of = links["xn"], links["nrb_nodes"], links["nrb_of"]

    def parts_of(i):
        e = elem_parts(i)
        if e:
            return e
        x = sorted(o for o in xn.get(i, ()) if o in keep)
        if x:
            return x
        return sorted({o for k in nrb_of.get(i, ()) for j in nrb_nodes[k] for o in elem_parts(j)})

    # shared nodes
    for i in sorted(P.more):
        ps = elem_parts(i)
        for u in range(len(ps)):
            for v in range(u + 1, len(ps)):
                add(ps[u], ps[v], "shared_nodes", pos(i))
    # spot welds
    for (a, b) in deck.spotwelds:
        if a in nid and b in nid:
            ia, ib = nid[a], nid[b]
            mid = tuple((pa + pb) / 2 for pa, pb in zip(pos(ia), pos(ib)))
            for oa in parts_of(ia):
                for ob in parts_of(ib):
                    add(oa, ob, "spotweld", mid, gap=dd(pos(ia), pos(ib)))
    for ns in deck.weld_spot_sets:
        idx = [nid[n] for n in deck.node_sets.get(ns, []) if n in nid]
        ps = sorted({o for i in idx for o in parts_of(i)})
        if idx:
            c = tuple(sum(pos(i)[k] for i in idx) / len(idx) for k in range(3))
            for u in range(len(ps)):
                for v in range(u + 1, len(ps)):
                    add(ps[u], ps[v], "spotweld", c, gap=set_gap(idx, ps[u], ps[v]))
    # nodal rigid bodies, merged rigid bodies
    for idx in nrb_nodes:
        ps = sorted({o for i in idx for o in elem_parts(i)})
        if len(ps) > 1:
            c = tuple(sum(pos(i)[k] for i in idx) / len(idx) for k in range(3))
            for u in range(len(ps)):
                for v in range(u + 1, len(ps)):
                    add(ps[u], ps[v], "rigid_body", c, gap=set_gap(idx, ps[u], ps[v]))
    for (pm, ps_) in deck.rigid_bodies:
        if pm in P.ord and ps_ in P.ord:
            nodes = P.nodes[P.ord[ps_]]
            c = tuple(sum(X[3 * i + k] for i in nodes) / len(nodes) for k in range(3)) if len(nodes) else (0.0,) * 3
            add(P.ord[pm], P.ord[ps_], "rigid_body", c)
    # extra nodes that are other parts' element nodes
    for i in sorted(xn):
        for o in sorted(xn[i]):
            for q in elem_parts(i):
                add(o, q, "extra_nodes", pos(i))
    # joints and discrete elements
    no_part, examples = {}, []
    barrier = getattr(deck, "barrier_nodes", set())
    for j in deck.joint_list:
        n = j["nodes"]
        if n[0] in barrier or n[1] in barrier:
            dropped["joint"] = dropped.get("joint", 0) + 1
            continue
        if n[0] not in nid or n[1] not in nid:
            no_part[j["type"]] = no_part.get(j["type"], 0) + 1
            continue
        A, B = parts_of(nid[n[0]]), parts_of(nid[n[1]])
        pair = next(((a, b) for a in A for b in B if a != b), None)
        if pair is None:
            no_part[j["type"]] = no_part.get(j["type"], 0) + 1
            if len(examples) < 4:
                examples.append("nodes %d, %d -> parts %s / %s" % (n[0], n[1], [P.pids[o] for o in A], [P.pids[o] for o in B]))
            continue
        axis = None
        if n[2] in nid:
            d = [pos(nid[n[2]])[k] - pos(nid[n[0]])[k] for k in range(3)]
            ln = math.sqrt(sum(v * v for v in d))
            axis = [v / ln for v in d] if ln > 0 else None
        add(pair[0], pair[1], "joint", pos(nid[n[0]]), j["type"], axis)
    if no_part:
        notes.append("joints whose nodes map to no two different kept parts (left out): %s; e.g. %s" % (no_part, "; ".join(examples)))
    for (eid, pid, a, b) in deck.discrete:
        if a in nid and b in nid:
            A, B = parts_of(nid[a]), parts_of(nid[b])
            pair = next(((x, y) for x in A for y in B if x != y), None)
            if pair:
                add(pair[0], pair[1], "discrete", tuple((p + q) / 2 for p, q in zip(pos(nid[a]), pos(nid[b]))))

    # tied contacts and weld elements: one grid pass
    tied = [(kw, b) for kw, b in deck.contacts if any(s in kw for s in ("TIED", "SPOTWELD", "TIEBREAK"))]
    sets = []
    for kw, b in tied:
        sp, sn, mp, desc = contact_sets(deck, P, kw, b)
        if sp is None and sn:   # a node-set slave made of spot-weld nodes: a weld contact
            spw = {o for i in sn for (o, _) in P.owners(i) if o in weld}
            if spw:
                sp, sn = spw, None
        sets.append((kw, sp, sn, mp, desc))
        notes.append("%s: slave %d (%s), master %d (%s): %s" % (kw, desc[0], desc[1], desc[2], desc[3],
                     "tied by nearest master node within %g mm" % (TIE_M * 1e3)))
    r = TIE_M / L
    non_weld = sorted(o for o in keep if o not in weld)
    queries, meta = [], []
    for w in sorted(weld):
        masters = set()
        for kw, sp, sn, mp, desc in sets:
            if sp and w in sp:
                masters |= mp
        masters = {o for o in masters if o in keep and o not in weld} or None
        if masters is None and w in keep:
            notes.append("spot-weld part %d is named by no tied contact: its elements tie to any part"
                         % P.pids[w])
        meta.append((w, masters))
    weld_masters = dict(meta)
    welds = []   # (end A, end B): each a resolved ordinal or a query index
    for e in range(len(deck.beam_pid)):
        o = P.ord[deck.beam_pid[e]]
        if o in weld and o in keep:
            ends = [nid.get(deck.beam_n[2 * e]), nid.get(deck.beam_n[2 * e + 1])]
            if None not in ends:
                welds.append((o, [[i] for i in ends]))
    for e in range(len(deck.solid_pid)):
        o = P.ord[deck.solid_pid[e]]
        if o in weld and o in keep:
            ids = [nid.get(n) for n in deck.solid_n[8 * e:8 * e + 8]]
            if None not in ids:
                welds.append((o, [ids[:4], ids[4:]]))
    wend = []
    for o, ends in welds:
        row = []
        for grp in ends:
            direct = sorted({q for i in grp for q in elem_parts(i) if q not in weld})
            if direct:
                row.append(("part", direct[0]))
            else:
                p = tuple(sum(X[3 * i + k] for i in grp) / len(grp) for k in range(3))
                row.append(("q", len(queries)))
                queries.append((p[0], p[1], p[2], r, weld_masters[o], frozenset()))
        wend.append((o, row, ends))
    tq = []
    for kw, sp, sn, mp, desc in sets:
        if sp and sp & weld:
            continue
        nodes = sn if sn is not None else sorted({i for o in (sp or ()) if o in keep for i in P.nodes[o]})
        allowed = {o for o in (mp or ()) if o in keep}
        for i in nodes:
            own = elem_parts(i)
            if own:
                tq.append((own[0], i, len(queries)))
                queries.append((X[3 * i], X[3 * i + 1], X[3 * i + 2], r, allowed, frozenset(own)))
    best = nearest(P, queries, non_weld, r) if queries else []
    unresolved, far = 0, 0
    for o, row, ends in wend:
        opts = []
        for kind, v in row:
            if kind == "part":
                opts.append([(0.0, v)])
            else:
                b = best[v]
                opts.append([(b[k], b[k + 1]) for k in (0, 2) if b[k + 1] >= 0])
        pairs = sorted((da + db, pa, pb) for da, pa in opts[0] for db, pb in opts[1] if pa != pb)
        if pairs:
            pa, pb = pairs[0][1], pairs[0][2]
            far += max(x[0] for x in opts[0] if x[1] == pa) > (NEAR_M / L) ** 2 or \
                max(x[0] for x in opts[1] if x[1] == pb) > (NEAR_M / L) ** 2
            mid = tuple(sum(X[3 * i + k] for g in ends for i in g) / sum(len(g) for g in ends) for k in range(3))
            # the gap the weld spans: from one end's centre to the other's (a beam's length, a
            # hex's height)
            ca, cb = [tuple(sum(X[3 * i + k] for i in g) / len(g) for k in range(3)) for g in ends]
            add(pa, pb, "weld_beam", mid, gap=dd(ca, cb))
        else:
            unresolved += 1
    if welds:
        notes.append("spot-weld elements: %d, %d tied to two parts (%d with an end %g-%g mm from its part's nearest "
                     "node), %d not (no two parts within %g mm)" % (len(welds), len(welds) - unresolved, far, NEAR_M * 1e3,
                                                                     TIE_M * 1e3, unresolved, TIE_M * 1e3))
    tied_n = tied_far = 0
    for own, i, qi in tq:
        b = best[qi]
        if b[1] >= 0:
            tied_n += 1
            tied_far += b[0] > (NEAR_M / L) ** 2
            add(own, b[1], "tied_contact", (X[3 * i], X[3 * i + 1], X[3 * i + 2]), gap=math.sqrt(b[0]))
    if tq:
        notes.append("tied-contact slave nodes: %d, %d within %g mm of a master part's node (%d of them beyond %g mm)"
                     % (len(tq), tied_n, TIE_M * 1e3, tied_far, NEAR_M * 1e3))
    if dropped:
        notes.append("connections to excluded parts (left out): %s" % dict(sorted(dropped.items())))
    return J
