#!/usr/bin/env python3
"""Write our own synthetic LS-DYNA car deck for the FE-import tests, and what it must read as.

    python3 -I engine/tools/fe-import/make_box_car.py [OUT_DIR]

OUT_DIR defaults to engine/crates/engine-softbody-authoring/tests/data/fe_import. Writes
box_car.key (the vehicle and its run cards), box_car_wall.key (a rigid wall, read through
*INCLUDE_TRANSFORM) and box_car.expected.json: total mass, CG, inertia, per-part masses and
thicknesses, the front rail's section, the axles and every join, all computed here from the
geometry (closed forms for plates, tubes, blocks and polygon rings; nothing from the reader).

The car, in the deck's axes (t, mm, s, N): x points backward (the front bumper at x = 0; the
initial velocity is along -x), y across (the centre plane at y = 20), z up (the ground at
z = 50, under the tyres). About 4.6 x 1.8 x 1.4 m and 5,700 shells: box-section front and rear
rails (the front ones 70 x 110 mm, 1.8 mm, a 340 MPa steel with a hardening curve), floor,
sills, A/B/C pillars, roof rails and cross members, roof, firewall, hood, a tunnel, a seat
cross member sill to sill, rear shock towers on the rear rails and a rear cross member at the
axle (the rear suspension's mounts, as a real car has them), front strut towers, upper rails,
radiator support posts and a strut brace (the engine bay's upper load path), two doors hung on
two revolute joints each (between small rigid hinge leaves) with a rigid latch, an elastic
hexahedral engine block on nodal rigid bodies, four elastic solid tyres, spot welds, weld
beams, a tied contact, *ELEMENT_MASS_PART, *ELEMENT_MASS, *PARAMETER, *LOAD_BODY_Z and
*INITIAL_VELOCITY_GENERATION. Deterministic; standard library only.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "..", "..", "crates", "engine-softbody-authoring", "tests", "data", "fe_import")
YC, ZG = 20.0, 50.0          # centre plane and ground in the deck
RHO_STEEL, RHO_RUBBER, RHO_AL = 7.85e-9, 1.2e-9, 2.7e-9
CURVE = [(0.0, 340.0), (0.02, 400.0), (0.05, 450.0), (0.1, 500.0), (0.2, 550.0), (0.5, 600.0)]
AXIS = {"x": 0, "y": 1, "z": 2}


class Car:
    def __init__(self):
        self.nodes = []            # (nid, x, y, z)
        self.pnodes = {}           # pid -> {coordinate key: nid}
        self.shells, self.solids, self.beams = [], [], []
        self.parts = {}            # pid -> dict(name, sec, mid, t)
        self.mass = {}             # pid -> [m, mx, my, mz, S (3x3 about the origin)]
        self.joins = []
        self.cards = []            # extra keyword text for the run deck

    def node(self, pid, p):
        key = tuple(round(v * 1000) for v in p)
        d = self.pnodes.setdefault(pid, {})
        if key not in d:
            nid = 100000 + len(self.nodes) + 1
            self.nodes.append((nid, p[0], p[1], p[2]))
            d[key] = nid
        return d[key]

    def free_node(self, p):
        nid = 100000 + len(self.nodes) + 1
        self.nodes.append((nid, p[0], p[1], p[2]))
        return nid

    def share(self, src, dst, pts):
        for p in pts:
            key = tuple(round(v * 1000) for v in p)
            self.pnodes.setdefault(dst, {})[key] = self.pnodes[src][key]

    def nid_at(self, pid, p):
        return self.pnodes[pid][tuple(round(v * 1000) for v in p)]

    def part(self, pid, name, sec, mid, t=None):
        self.parts[pid] = dict(name=name, sec=sec, mid=mid, t=t)

    def body(self, pid, m, c, Sc):
        """Add mass m with centroid c and second moment Sc (about c) to part pid."""
        r = self.mass.setdefault(pid, [0.0, 0.0, 0.0, 0.0, [[0.0] * 3 for _ in range(3)]])
        r[0] += m
        for k in range(3):
            r[1 + k] += m * c[k]
        for i in range(3):
            for j in range(3):
                r[4][i][j] += Sc[i][j] + m * c[i] * c[j]

    # ---------------- primitives ----------------
    def plate(self, pid, o, du, dv, nu, nv, t, rho):
        for i in range(nu):
            for j in range(nv):
                q = [[o[k] + du[k] * (i + a) / nu + dv[k] * (j + b) / nv for k in range(3)]
                     for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                self.shells.append((pid, [self.node(pid, p) for p in q]))
        a2 = sum(v * v for v in du); b2 = sum(v * v for v in dv)
        m = math.sqrt(a2 * b2) * t * rho
        c = [o[k] + du[k] / 2 + dv[k] / 2 for k in range(3)]
        Sc = [[m / 12 * (du[i] * du[j] + dv[i] * dv[j]) for j in range(3)] for i in range(3)]
        self.body(pid, m, c, Sc)

    def tube(self, pid, axis, c0, length, w, h, n, t, rho):
        """A closed rectangular tube, mid-surface w x h, along +axis from section centre c0;
        two shells across each side. Returns the four walls' (origin, du, dv)."""
        a = AXIS[axis]
        p1, p2 = [k for k in range(3) if k != a]   # w along p1, h along p2
        ring = [(-w / 2, -h / 2), (0, -h / 2), (w / 2, -h / 2), (w / 2, 0), (w / 2, h / 2), (0, h / 2),
                (-w / 2, h / 2), (-w / 2, 0)]

        def pt(s, uv):
            p = list(c0)
            p[a] += length * s / n
            p[p1] += uv[0]; p[p2] += uv[1]
            return p
        for s in range(n):
            for k in range(8):
                q = [pt(s, ring[k]), pt(s, ring[(k + 1) % 8]), pt(s + 1, ring[(k + 1) % 8]), pt(s + 1, ring[k])]
                self.shells.append((pid, [self.node(pid, p) for p in q]))
        L = [0.0] * 3; L[a] = length
        for (s0, t0), (s1, t1) in ((ring[0], ring[2]), (ring[2], ring[4]), (ring[4], ring[6]), (ring[6], ring[0])):
            o = pt(0, (s0, t0))
            dv = [0.0] * 3; dv[p1] = s1 - s0; dv[p2] = t1 - t0
            m = length * math.hypot(s1 - s0, t1 - t0) * t * rho
            c = [o[k] + L[k] / 2 + dv[k] / 2 for k in range(3)]
            self.body(pid, m, c, [[m / 12 * (L[i] * L[j] + dv[i] * dv[j]) for j in range(3)] for i in range(3)])

    def tube_ring(self, axis, c0, length, w, h, s_frac):
        """The 8 section points at a fraction of a tube's length."""
        a = AXIS[axis]
        p1, p2 = [k for k in range(3) if k != a]
        out = []
        for uv in ((-w / 2, -h / 2), (0, -h / 2), (w / 2, -h / 2), (w / 2, 0), (w / 2, h / 2), (0, h / 2),
                   (-w / 2, h / 2), (-w / 2, 0)):
            p = list(c0); p[a] += length * s_frac; p[p1] += uv[0]; p[p2] += uv[1]
            out.append(p)
        return out

    def block(self, pid, lo, hi, n, rho):
        st = [[lo[k] + (hi[k] - lo[k]) * i / n[k] for i in range(n[k] + 1)] for k in range(3)]
        for i in range(n[0]):
            for j in range(n[1]):
                for k in range(n[2]):
                    c = [(st[0][i + a], st[1][j + b], st[2][k + cc]) for cc in (0, 1) for (a, b) in
                         ((0, 0), (1, 0), (1, 1), (0, 1))]
                    self.solids.append((pid, [self.node(pid, p) for p in c]))
        d = [hi[k] - lo[k] for k in range(3)]
        m = d[0] * d[1] * d[2] * rho
        self.body(pid, m, [(lo[k] + hi[k]) / 2 for k in range(3)],
                  [[m * d[i] ** 2 / 12 if i == j else 0.0 for j in range(3)] for i in range(3)])

    def ring(self, pid, c, r1, r2, width, n, rho):
        """A tyre: n hexahedral sectors of a polygon annulus about the y axis, 4 layers across."""
        def p(r, k, j):
            th = 2 * math.pi * k / n
            return (c[0] + r * math.cos(th), c[1] - width / 2 + width * j / 4, c[2] + r * math.sin(th))
        for j in range(4):
            for k in range(n):
                q = [p(r1, k, j), p(r2, k, j), p(r2, k + 1, j), p(r1, k + 1, j),
                     p(r1, k, j + 1), p(r2, k, j + 1), p(r2, k + 1, j + 1), p(r1, k + 1, j + 1)]
                self.solids.append((pid, [self.node(pid, x) for x in q]))
        al = 2 * math.pi / n
        A = n / 2 * (r2 * r2 - r1 * r1) * math.sin(al)
        m = A * width * rho
        sxx = (n / 2 * math.sin(al)) * (r2 ** 4 - r1 ** 4) * (2 + math.cos(al)) / 12 * width * rho
        self.body(pid, m, c, [[sxx, 0, 0], [0, m * width ** 2 / 12, 0], [0, 0, sxx]])
        return m

    def nrb(self, pid, nids):
        sid = 500000 + len(self.cards)
        self.cards.append(set_node(sid, nids))
        self.cards.append("*CONSTRAINED_NODAL_RIGID_BODY\n%10d%10d%10d\n" % (pid, 0, sid))


def set_node(sid, nids):
    s = "*SET_NODE_LIST\n%10d\n" % sid
    for i in range(0, len(nids), 8):
        s += "".join("%10d" % n for n in nids[i:i + 8]) + "\n"
    return s


def build():
    c = Car()
    Y = lambda yr: YC + yr
    # parts: id, name, section id, material id, thickness
    T = dict(rail=1.8, rrail=1.6, floor=1.0, sill=1.5, fire=1.0, pillar=1.4, roofrail=1.2, cross=1.2, roof=0.8,
             door=0.9, hood=0.8, leaf=3.0, tower=1.6, rcross=1.6, tunnel=1.0, urail=1.6, post=1.4)
    sec = {k: i + 1 for i, k in enumerate(T)}
    for s, side in ((-1, "l"), (1, "r")):   # deck -y is the car's left (+X in Rubble)
        k = 0 if s < 0 else 1
        c.part(101 + k, "front rail " + side, sec["rail"], 1, T["rail"])
        c.part(103 + k, "rear rail " + side, sec["rrail"], 2, T["rrail"])
        c.part(105 + k, "rear shock tower " + side, sec["tower"], 2, T["tower"])
        c.part(107 + k, "front strut tower " + side, sec["tower"], 2, T["tower"])
        c.part(115 + k, "radiator support post " + side, sec["post"], 2, T["post"])
        c.part(145 + k, "upper rail " + side, sec["urail"], 2, T["urail"])
        c.part(111 + k, "sill " + side, sec["sill"], 2, T["sill"])
        c.part(131 + k, "a pillar " + side, sec["pillar"], 2, T["pillar"])
        c.part(133 + k, "b pillar " + side, sec["pillar"], 2, T["pillar"])
        c.part(135 + k, "c pillar " + side, sec["pillar"], 2, T["pillar"])
        c.part(141 + k, "roof rail " + side, sec["roofrail"], 2, T["roofrail"])
        c.part(171 + k, "front door " + side, sec["door"], 2, T["door"])
        c.part(181 + k, "door latch " + side, sec["leaf"], 5, T["leaf"])
        for h, hz in enumerate(("upper", "lower")):
            c.part(191 + 2 * k + 4 * h, "hinge body leaf %s %s" % (hz, side), sec["leaf"], 5, T["leaf"])
            c.part(192 + 2 * k + h * 4, "hinge door leaf %s %s" % (hz, side), sec["leaf"], 5, T["leaf"])
    c.part(110, "floor", sec["floor"], 2, T["floor"])
    c.part(120, "firewall", sec["fire"], 2, T["fire"])
    c.part(151, "roof header", sec["cross"], 2, T["cross"])
    c.part(152, "rear roof bow", sec["cross"], 2, T["cross"])
    c.part(153, "floor cross member", sec["cross"], 2, T["cross"])
    c.part(154, "rear cross member", sec["rcross"], 2, T["rcross"])
    c.part(155, "tunnel", sec["tunnel"], 2, T["tunnel"])
    c.part(156, "strut brace", sec["urail"], 2, T["urail"])
    c.part(160, "roof", sec["roof"], 2, T["roof"])
    c.part(165, "hood", sec["hood"], 2, T["hood"])
    c.part(200, "engine block", 20, 4)
    for k, nm in enumerate(("tyre front l", "tyre front r", "tyre rear l", "tyre rear r")):
        c.part(301 + k, nm, 20, 3)
    c.part(400, "spot weld beams", 30, 6)
    J = lambda a, b, kind, **kw: c.joins.append(dict(a=min(a, b), b=max(a, b), kind=kind, **kw))

    # floor z = 300, x 1500..4400, y -750..750 (rel); firewall x = 1500 sharing the floor's front edge
    c.plate(110, (1500, Y(-750), 300), (2900, 0, 0), (0, 1500, 0), 29, 30, T["floor"], RHO_STEEL)
    c.share(110, 120, [(1500, Y(-750 + 100 * j), 300) for j in range(16)])
    c.plate(120, (1500, Y(-750), 300), (0, 1500, 0), (0, 0, 600), 15, 6, T["fire"], RHO_STEEL)
    J(110, 120, "shared_nodes")
    for s in (-1, 1):
        k = 0 if s < 0 else 1
        # front rails x 0..1900, section centre y +-450, z 360 (bottom wall at 305, 5 mm above the floor)
        c.tube(101 + k, "x", (0, Y(450 * s), 360), 1900, 70, 110, 38, T["rail"], RHO_STEEL)
        # rear rails x 2900..4500: forward under the rear seat past the sills' ends (x 3200), as a
        # real car's run into the rocker and kick-up, so the floor is not the only steel between
        c.tube(103 + k, "x", (2900, Y(550 * s), 360), 1600, 70, 110, 32, T["rrail"], RHO_STEEL)
        welds = []
        for x in range(1600, 2000, 100):
            welds.append((c.nid_at(101 + k, (x, Y(450 * s), 305)), c.nid_at(110, (x, Y(450 * s), 300))))
        J(101 + k, 110, "spotweld", gap_m=0.005)
        for x in range(2900, 4500, 100):
            welds.append((c.nid_at(103 + k, (x, Y(550 * s), 305)), c.nid_at(110, (x, Y(550 * s), 300))))
        J(103 + k, 110, "spotweld", gap_m=0.005)
        c.cards.append("*CONSTRAINED_SPOTWELD\n" + "".join("%10d%10d\n" % w for w in welds))
        # sills x 1500..3200: section 100 x 150, bottom wall z = 302 over the floor edge (y 700..800)
        c.tube(111 + k, "x", (1500, Y(750 * s), 377), 1700, 100, 150, 34, T["sill"], RHO_STEEL)
        for x in range(1500, 3300, 100):   # weld beams floor edge -> sill bottom, ends on both meshes
            a, b = c.free_node((x, Y(750 * s), 300)), c.free_node((x, Y(750 * s), 302))
            c.beams.append((400, [a, b]))
            c.body(400, RHO_STEEL * math.pi / 4 * 36 * 2.0, (x, Y(750 * s), 301), [[0.0] * 3 for _ in range(3)])
        J(110, 111 + k, "weld_beam", gap_m=0.002)
        # pillars z 460..1360, section 80 (x) x 60 (y) at y +-760; roof rails on top, x 1550..3300
        for j, x in enumerate((1550, 2600, 3300)):
            c.tube(131 + 2 * j + k, "z", (x, Y(760 * s), 460), 900, 80, 60, 18, T["pillar"], RHO_STEEL)
        c.tube(141 + k, "x", (1550, Y(700 * s), 1390), 1750, 60, 60, 35, T["roofrail"], RHO_STEEL)
        for j, x in enumerate((1550, 2600, 3300)):
            pid = 131 + 2 * j + k
            top = [c.nid_at(pid, p) for p in c.tube_ring("z", (x, Y(760 * s), 460), 900, 80, 60, 1.0)]
            rail = [c.nid_at(141 + k, (x, Y((700 + d) * s), 1360)) for d in (-30, 0, 30)]
            c.nrb(pid, top + rail); J(pid, 141 + k, "rigid_body")
            bot = [c.nid_at(pid, p) for p in c.tube_ring("z", (x, Y(760 * s), 460), 900, 80, 60, 0.0)]
            if x < 3000:
                sill = [c.nid_at(111 + k, (x, Y((750 + d) * s), 452)) for d in (-50, 0, 50)]
                c.nrb(pid, bot + sill); J(pid, 111 + k, "rigid_body")
            else:
                c.nrb(pid, bot + [c.nid_at(110, (x, Y(750 * s), 300))]); J(pid, 110, "rigid_body")
        # door: plane y +-850, x 1600..2550, z 460..1310
        door = 171 + k
        c.plate(door, (1600, Y(850 * s), 460), (950, 0, 0), (0, 0, 850), 19, 17, T["door"], RHO_STEEL)
        for h, z0 in enumerate((1160, 610)):
            hb, hd = 191 + 2 * k + 4 * h, 192 + 2 * k + 4 * h
            c.share(131 + k, hb, [(1590, Y(790 * s), z0), (1590, Y(790 * s), z0 + 50)])
            c.plate(hb, (1590, Y(790 * s), z0), (0, 40 * s, 0), (0, 0, 50), 1, 1, T["leaf"], RHO_STEEL)
            c.share(door, hd, [(1600, Y(850 * s), z0), (1600, Y(850 * s), z0 + 50)])
            c.plate(hd, (1600, Y(830 * s), z0), (0, 20 * s, 0), (0, 0, 50), 1, 1, T["leaf"], RHO_STEEL)
            n = [c.free_node((1595, Y(830 * s), z)) for z in (z0, z0, z0 + 50, z0 + 50)]
            c.cards.append(set_node(600000 + hb, [n[0], n[2]]) + set_node(600000 + hd, [n[1], n[3]]))
            c.cards.append("*CONSTRAINED_EXTRA_NODES_SET\n%10d%10d\n%10d%10d\n" % (hb, 600000 + hb, hd, 600000 + hd))
            c.cards.append("*CONSTRAINED_JOINT_REVOLUTE_ID\n%10d\n%10d%10d%10d%10d\n" % (700 + hb, n[0], n[1], n[2], n[3]))
            J(131 + k, hb, "shared_nodes"); J(door, hd, "shared_nodes")
            J(hb, hd, "joint", joint="revolute", axis=[0.0, 1.0, 0.0])
        latch = 181 + k
        c.share(133 + k, latch, [(2560, Y(790 * s), 860), (2560, Y(790 * s), 910)])
        c.plate(latch, (2560, Y(790 * s), 860), (0, 40 * s, 0), (0, 0, 50), 1, 1, T["leaf"], RHO_STEEL)
        xs = [c.nid_at(door, (2550, Y(850 * s), z)) for z in (860, 910)]
        c.cards.append(set_node(610000 + latch, xs) + "*CONSTRAINED_EXTRA_NODES_SET\n%10d%10d\n" % (latch, 610000 + latch))
        J(133 + k, latch, "shared_nodes"); J(latch, door, "extra_nodes")
    # roof cross members, the floor cross member (spot-welded), roof (tied to the roof rails), hood
    c.tube(151, "y", (1550, Y(-650), 1390), 1300, 60, 60, 26, T["cross"], RHO_STEEL)
    c.tube(152, "y", (3300, Y(-650), 1390), 1300, 60, 60, 26, T["cross"], RHO_STEEL)
    for pid, x in ((151, 1550), (152, 3300)):
        for s in (-1, 1):
            k = 0 if s < 0 else 1
            end = [c.nid_at(pid, p) for p in c.tube_ring("y", (x, Y(-650), 1390), 1300, 60, 60, 0.0 if s < 0 else 1.0)]
            rail = [c.nid_at(141 + k, (x, Y(670 * s), z)) for z in (1360, 1390, 1420)]
            c.nrb(pid, end + rail); J(pid, 141 + k, "rigid_body")
    # the floor cross member runs sill to sill (ends welded to the sills' inner walls, as a
    # real seat cross member is), so the floor's middle hangs on the sills, not on the 1 mm pan
    c.tube(153, "y", (2600, Y(-700), 342), 1400, 80, 80, 28, T["cross"], RHO_STEEL)
    for s in (-1, 1):
        k = 0 if s < 0 else 1
        end = [c.nid_at(153, p) for p in c.tube_ring("y", (2600, Y(-700), 342), 1400, 80, 80, 0.0 if s < 0 else 1.0)]
        sill = [c.nid_at(111 + k, (x, Y(700 * s), z)) for x in (2550, 2600, 2650) for z in (302, 377)]
        c.nrb(153, end + sill); J(153, 111 + k, "rigid_body")
    c.cards.append("*CONSTRAINED_SPOTWELD\n" + "".join("%10d%10d\n" % (c.nid_at(153, (2600, Y(y), 302)), c.nid_at(110, (2600, Y(y), 300)))
                                                  for y in range(-650, 651, 100)))
    J(110, 153, "spotweld", gap_m=0.002)
    # the floor's tunnel (a closed box on the floor's centre line, firewall to the seat cross
    # member): as in a real floor pan, what holds the 1 mm pan's middle up, not the pan alone
    c.tube(155, "x", (1500, Y(0), 377), 1050, 200, 150, 21, T["tunnel"], RHO_STEEL)
    c.cards.append("*CONSTRAINED_SPOTWELD\n" + "".join("%10d%10d\n" % (c.nid_at(155, (x, Y(0), 302)), c.nid_at(110, (x, Y(0), 300)))
                                                  for x in range(1600, 2501, 100)))
    J(110, 155, "spotweld", gap_m=0.002)
    front = [c.nid_at(155, p) for p in c.tube_ring("x", (1500, Y(0), 377), 1050, 200, 150, 0.0)]
    c.nrb(155, front + [c.nid_at(120, (1500, Y(y), 400)) for y in (-50, 50)]); J(120, 155, "rigid_body")
    back = [c.nid_at(155, p) for p in c.tube_ring("x", (1500, Y(0), 377), 1050, 200, 150, 1.0)]
    c.nrb(155, back + [c.nid_at(153, (2560, Y(y), z)) for y in (-50, 0, 50) for z in (302, 342, 382)]); J(153, 155, "rigid_body")
    c.plate(160, (1550, Y(-700), 1422), (1750, 0, 0), (0, 1400, 0), 35, 28, T["roof"], RHO_STEEL)
    edge = [c.nid_at(160, (1550 + 50 * i, Y(y), 1422)) for y in (-700, 700) for i in range(36)]
    c.cards.append(set_node(800000, edge) + "*SET_PART_LIST\n%10d\n%10d%10d\n" % (800001, 141, 142))
    c.cards.append("*CONTACT_TIED_NODES_TO_SURFACE_ID\n%10d roof to roof rails\n%10d%10d%10d%10d\n\n\n"
                   % (1, 800000, 800001, 4, 2))
    J(160, 141, "tied_contact"); J(160, 142, "tied_contact")
    c.cards.append("*SET_PART_LIST\n%10d\n%10d%10d%10d\n" % (800002, 110, 111, 112))
    c.cards.append("*CONTACT_SPOTWELD_ID\n%10d weld beams\n%10d%10d%10d%10d\n\n\n" % (2, 400, 800002, 3, 2))
    # rear suspension mounts, as a real car has them: a shock tower on each rear rail over the
    # axle (a closed box, base on the rail's top wall) and a rear cross member between the
    # rails' inner walls at the axle (the trailing arms' and springs' seats). The rear hubs'
    # links land on these, not on the 1 mm floor.
    for s in (-1, 1):
        k = 0 if s < 0 else 1
        tw = 105 + k
        # z 417..817: the bottom wall 2 mm over the rail's top wall, each ring point over a rail
        # node, spot-welded (a real tower is welded to its rail and apron)
        c.tube(tw, "z", (3600, Y(550 * s), 417), 400, 100, 70, 8, T["tower"], RHO_STEEL)
        welds = [(c.nid_at(tw, p), c.nid_at(103 + k, (p[0], p[1], 415))) for p in c.tube_ring("z", (3600, Y(550 * s), 417), 400, 100, 70, 0.0)]
        c.cards.append("*CONSTRAINED_SPOTWELD\n" + "".join("%10d%10d\n" % w for w in welds))
        J(tw, 103 + k, "spotweld", gap_m=0.002)
    # the engine bay's upper load path, as a real car has it: a strut tower on each front rail
    # over the axle, an upper rail (the apron's top) from the firewall forward over the tower
    # to a radiator support post on the rail's nose. The front rail is then the lower chord of a
    # truss about 0.4 m deep, not a bare 110 mm cantilever.
    for s in (-1, 1):
        k = 0 if s < 0 else 1
        tw, post, ur = 107 + k, 115 + k, 145 + k
        welds = []
        # upper rail x 150..1500, 70 x 80, bottom wall at z 719 (2 mm over the tower and post tops)
        c.tube(ur, "x", (150, Y(450 * s), 759), 1350, 70, 80, 27, T["urail"], RHO_STEEL)
        for pid, x0 in ((tw, 900), (post, 200)):
            # 100 x 70 boxes z 417..717 (bottom wall 2 mm over the rail's top wall), each ring
            # point over a rail node and under an upper rail node: spot-welded at both ends
            c.tube(pid, "z", (x0, Y(450 * s), 417), 300, 100, 70, 6, T["tower" if pid == tw else "post"], RHO_STEEL)
            for p in c.tube_ring("z", (x0, Y(450 * s), 417), 300, 100, 70, 0.0):
                welds.append((c.nid_at(pid, p), c.nid_at(101 + k, (p[0], p[1], 415))))
            for p in c.tube_ring("z", (x0, Y(450 * s), 417), 300, 100, 70, 1.0):
                if p[0] >= 150:
                    welds.append((c.nid_at(pid, p), c.nid_at(ur, (p[0], p[1], 719))))
            J(pid, 101 + k, "spotweld", gap_m=0.002); J(pid, ur, "spotweld", gap_m=0.002)
        # the upper rail's rear end on the firewall
        for z0, z1 in ((719, 700), (799, 800)):
            welds.append((c.nid_at(ur, (1500, Y(450 * s), z0)), c.nid_at(120, (1500, Y(450 * s), z1))))
        J(120, ur, "spotweld")
        c.cards.append("*CONSTRAINED_SPOTWELD\n" + "".join("%10d%10d\n" % w for w in welds))
    # the strut tower tops tied across the car over the engine (a cowl top or strut brace, as
    # real cars hold their towers laterally): 100 x 60, bottom wall 2 mm over the upper rails'
    # tops, its end rings spot-welded to them
    c.tube(156, "y", (900, Y(-450), 831), 900, 100, 60, 18, T["urail"], RHO_STEEL)
    welds = []
    for s in (-1, 1):
        k = 0 if s < 0 else 1
        for p in c.tube_ring("y", (900, Y(-450), 831), 900, 100, 60, 0.0 if s < 0 else 1.0):
            if p[2] < 831:
                welds.append((c.nid_at(156, p), c.nid_at(145 + k, (p[0], p[1], 799))))
        J(156, 145 + k, "spotweld", gap_m=0.002)
    c.cards.append("*CONSTRAINED_SPOTWELD\n" + "".join("%10d%10d\n" % w for w in welds))
    c.tube(154, "y", (3600, Y(-515), 360), 1030, 80, 80, 20, T["rcross"], RHO_STEEL)
    for s in (-1, 1):
        k = 0 if s < 0 else 1
        # welded to the rails' inner walls (a rear floor cross member is): each end ring point
        # to the rail's nearest node (within 16 mm)
        end = c.tube_ring("y", (3600, Y(-515), 360), 1030, 80, 80, 0.0 if s < 0 else 1.0)
        near = lambda v, grid: min(grid, key=lambda g: abs(g - v))
        welds = [(c.nid_at(154, p), c.nid_at(103 + k, (near(p[0], (3550, 3600, 3650)), Y(515 * s), near(p[2], (305, 360, 415))))) for p in end]
        c.cards.append("*CONSTRAINED_SPOTWELD\n" + "".join("%10d%10d\n" % w for w in welds))
        J(154, 103 + k, "spotweld")
    c.plate(165, (0, Y(-700), 950), (1450, 0, 0), (0, 1400, 0), 29, 28, T["hood"], RHO_STEEL)
    # engine block between the front rails, on four mounts (nodal rigid bodies): a front and a
    # rear one on each rail, 0.35 m apart along the car, as a block is held at three points or
    # more (on two it pivots about the line between them; rulebook P16)
    c.block(200, (300, Y(-300), 360), (900, Y(300), 760), (12, 12, 8), RHO_AL)
    for s in (-1, 1):
        k = 0 if s < 0 else 1
        for xs in ((400, 450), (750, 800)):
            e = [c.nid_at(200, (x, Y(300 * s), 360)) for x in xs]
            r = [c.nid_at(101 + k, (x, Y(415 * s), 360)) for x in xs]
            c.nrb(200, e + r)
        J(200, 101 + k, "rigid_body")
    # tyres: front axle x = 900, rear x = 3600, track 1560, outer radius 320 (bottoms at z = 50)
    tyre_m = []
    for k, (x, s) in enumerate(((900, -1), (900, 1), (3600, -1), (3600, 1))):
        tyre_m.append(c.ring(301 + k, (x, Y(780 * s), ZG + 320), 200, 320, 200, 24, RHO_RUBBER))
    return c, T, sec


def deck_text(c, T, sec, added):
    w = ["*KEYWORD", "*TITLE", "Rubble box car (synthetic test deck)",
         "*PARAMETER", "R TRAIL        1.8", "R VEL      15646.4",
         "*DEFINE_TRANSFORMATION", "%10d" % 1000, "    TRANSL    -100.0       0.0       0.0",
         "*INCLUDE_TRANSFORM", "box_car_wall.key",
         "%10d%10d%10d%10d%10d%10d%10d" % ((1000000,) * 7), "%10d" % 1000000, "", "%10d" % 1000,
         "*CONTROL_TERMINATION", "      0.12",
         "*LOAD_BODY_Z", "%10d%10.1f" % (100, 9806.0),
         "*DEFINE_CURVE", "%10d" % 100, "%20.1f%20.1f" % (0.0, 1.0), "%20.1f%20.1f" % (1.0, 1.0),
         "*INITIAL_VELOCITY_GENERATION", "%10d%10d%10.1f%10s%10.1f%10.1f" % (800003, 1, 0.0, "-&VEL", 0.0, 0.0), "",
         "*SET_PART_LIST", "%10d" % 800003] + ["".join("%10d" % p for p in sorted(c.parts)[i:i + 8])
                                                for i in range(0, len(c.parts), 8)] + [
         "*MAT_PIECEWISE_LINEAR_PLASTICITY_TITLE", "rail steel 340", "%10d%10.3e%10.1f%10.2f%10.1f%10.1f" % (1, RHO_STEEL, 210000.0, 0.3, 340.0, 0.0),
         "%10.1f%10.1f%10d" % (40.0, 5.0, 10),
         "*DEFINE_CURVE", "%10d" % 10] + ["%20.4f%20.1f" % p for p in CURVE] + [
         "*MAT_PIECEWISE_LINEAR_PLASTICITY", "%10d%10.3e%10.1f%10.2f%10.1f%10.1f" % (2, RHO_STEEL, 210000.0, 0.3, 210.0, 1000.0),
         "*MAT_ELASTIC", "%10d%10.3e%10.1f%10.2f" % (3, RHO_RUBBER, 100.0, 0.45),
         "*MAT_ELASTIC", "%10d%10.3e%10.1f%10.2f" % (4, RHO_AL, 70000.0, 0.33),
         "*MAT_RIGID", "%10d%10.3e%10.1f%10.2f" % (5, RHO_STEEL, 210000.0, 0.3),
         "*MAT_SPOTWELD", "%10d%10.3e%10.1f%10.2f%10.1f" % (6, RHO_STEEL, 210000.0, 0.3, 500.0)]
    for k, t in T.items():
        w += ["*SECTION_SHELL", "%10d%10d%10.3f%10d" % (sec[k], 2, 0.833, 5),
              ("%10s" % "&TRAIL") * 4 if k == "rail" else ("%10.2f" % t) * 4]
    w += ["*SECTION_SOLID", "%10d%10d" % (20, 1), "*SECTION_BEAM", "%10d%10d%10.3f%10d%10d" % (30, 9, 1.0, 2, 1),
          "%10.1f%10.1f%10.1f%10.1f" % (6.0, 6.0, 0.0, 0.0)]
    for pid in sorted(c.parts):
        p = c.parts[pid]
        w += ["*PART", p["name"], "%10d%10d%10d" % (pid, p["sec"], p["mid"])]
    w.append("*NODE")
    w += ["%8d%16.4f%16.4f%16.4f" % n for n in c.nodes]
    w.append("*ELEMENT_SHELL")
    w += ["%8d%8d" % (1 + e, pid) + "".join("%8d" % n for n in ns) for e, (pid, ns) in enumerate(c.shells)]
    w.append("*ELEMENT_SOLID")
    w += ["%8d%8d" % (100001 + e, pid) + "".join("%8d" % n for n in ns) for e, (pid, ns) in enumerate(c.solids)]
    w.append("*ELEMENT_BEAM")
    w += ["%8d%8d%8d%8d" % (200001 + e, pid, ns[0], ns[1]) for e, (pid, ns) in enumerate(c.beams)]
    w += ["*ELEMENT_MASS_PART", "%8d%16.6e%16.1f" % (110, added["floor"], 0.0)]
    w += ["*ELEMENT_MASS"] + ["%8d%8d%16.6e" % (300001 + i, nid, m) for i, (nid, m) in enumerate(added["points"])]
    return "\n".join(w) + "\n" + "".join(c.cards) + "*END\n"


def wall_text():
    w = ["*KEYWORD", "*PART", "rigid wall", "%10d%10d%10d" % (1, 1, 1), "*SECTION_SHELL", "%10d%10d" % (1, 2),
         ("%10.1f" % 10.0) * 4, "*MAT_RIGID", "%10d%10.3e%10.1f%10.2f" % (1, RHO_STEEL, 210000.0, 0.3), "*NODE"]
    ids = {}
    for j in range(7):
        for k in range(4):
            ids[(j, k)] = len(ids) + 1
            w.append("%8d%16.4f%16.4f%16.4f" % (ids[(j, k)], 0.0, -1500.0 + 500 * j, 500.0 * k))
    w.append("*ELEMENT_SHELL")
    e = 0
    for j in range(6):
        for k in range(3):
            e += 1
            w.append("%8d%8d%8d%8d%8d%8d" % (e, 1, ids[(j, k)], ids[(j + 1, k)], ids[(j + 1, k + 1)], ids[(j, k + 1)]))
    return "\n".join(w) + "\n*END\n", 3000 * 1500 * 10.0 * RHO_STEEL


def main():
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT)
    os.makedirs(out, exist_ok=True)
    c, T, sec = build()
    floor_add = 0.05                       # t: 50 kg spread over the floor
    pts = [(c.nid_at(111 + k, (2000, YC + 750 * s, 452)), 0.005) for k, s in ((0, -1), (1, 1))]
    for nid, m in pts:
        n = next(n for n in c.nodes if n[0] == nid)
        c.body(111 if n[2] < YC else 112, m, n[1:], [[0.0] * 3 for _ in range(3)])
    fm = c.mass[110]
    c.body(110, floor_add, [fm[1] / fm[0], fm[2] / fm[0], fm[3] / fm[0]],
           [[floor_add / 12 * (2900.0 ** 2 if i == j == 0 else 1500.0 ** 2 if i == j == 1 else 0.0) for j in range(3)]
            for i in range(3)])
    text = deck_text(c, T, sec, dict(floor=floor_add, points=pts))
    wall, wall_mass = wall_text()
    with open(os.path.join(out, "box_car.key"), "w") as f:
        f.write(text)
    with open(os.path.join(out, "box_car_wall.key"), "w") as f:
        f.write(wall)
    # ---- what it must read as (Rubble axes: X = -(y - 20), Y = z - 50, Z = -(x - 900); SI)
    R = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
    o = (900.0, YC, ZG)
    tf = lambda p: [sum(R[i][k] * (p[k] - o[k]) for k in range(3)) / 1000 for i in range(3)]
    Mt = sum(r[0] for r in c.mass.values())
    cg = [sum(r[1 + k] for r in c.mass.values()) / Mt for k in range(3)]
    S = [[sum(r[4][i][j] for r in c.mass.values()) - Mt * cg[i] * cg[j] for j in range(3)] for i in range(3)]
    Sr = [[sum(R[i][a] * S[a][b] * R[j][b] for a in range(3) for b in range(3)) for j in range(3)] for i in range(3)]
    tr = Sr[0][0] + Sr[1][1] + Sr[2][2]
    k2 = 1e3 * 1e-6   # t mm^2 -> kg m^2
    inertia = dict(xx=(tr - Sr[0][0]) * k2, yy=(tr - Sr[1][1]) * k2, zz=(tr - Sr[2][2]) * k2,
                   xy=-Sr[0][1] * k2, xz=-Sr[0][2] * k2, yz=-Sr[1][2] * k2)
    added_by = {110: floor_add * 1e3, 111: 5.0, 112: 5.0}
    parts = {}
    for pid, p in sorted(c.parts.items()):
        m = c.mass.get(pid, [0.0])[0] * 1e3 - added_by.get(pid, 0.0)
        parts[str(pid)] = dict(name=p["name"], mass_kg=m, added_mass_kg=added_by.get(pid, 0.0),
                               thickness_m=p["t"] / 1000 if p["t"] else None)
    elements = sum(v["mass_kg"] for v in parts.values())
    flow = (sum((a1 - a0) * (s0 + s1) / 2 for (a0, s0), (a1, s1) in zip(CURVE, CURVE[1:]) if a1 <= 0.2)) / 0.2
    exp = dict(
        format=2, deck="box_car.key", units="t, mm, s, N", axes="deck (x, y, z) -> rubble (-y, z, -x)",
        origin_deck_mm=dict(front_axle_x=900.0, centre_plane_y=YC, ground_z=ZG),
        mass=dict(total_kg=Mt * 1e3, cg_m=tf(cg), inertia_kgm2=inertia,
                  layers_kg=dict(elements=elements, part_added=50.0, point=10.0, excluded=wall_mass * 1e3)),
        parts=parts,
        front_rail_section=dict(part_ids=[101, 102], outer_mm=[70.0, 110.0], thickness_m=0.0018,
                                wall_length_m=2 * (0.070 + 0.110), area_m2=2 * (0.070 + 0.110) * 0.0018,
                                yield_pa=340e6, flow_pa_mean_0_0p2=flow * 1e6),
        axles=[dict(z_m=0.0, track_m=1.56, tyre_radius_m=0.32, wheel_centres_m=[tf((900, YC - 780, 370)), tf((900, YC + 780, 370))]),
               dict(z_m=-2.7, track_m=1.56, tyre_radius_m=0.32, wheel_centres_m=[tf((3600, YC - 780, 370)), tf((3600, YC + 780, 370))])],
        wheelbase_m=2.7, joins=sorted(c.joins, key=lambda j: (j["a"], j["b"], j["kind"])),
        counts=dict(nodes=len(c.nodes) + 28, shells=len(c.shells) + 18, solids=len(c.solids), beams=len(c.beams)))
    with open(os.path.join(out, "box_car.expected.json"), "w") as f:
        json.dump(exp, f, indent=1)
        f.write("\n")
    print("wrote %s: %d nodes, %d shells, %d solids, %d beams, %.3f kg (+ wall %.3f kg), %d bytes"
          % (out, len(c.nodes), len(c.shells), len(c.solids), len(c.beams), Mt * 1e3, wall_mass * 1e3, len(text)))


if __name__ == "__main__":
    main()
