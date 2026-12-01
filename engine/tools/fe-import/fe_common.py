"""Shared helpers of the FE-import tools: element geometry and mass, material summaries,
units. Standard library only; imported by fe_mass.py, fe_sections.py, fe_load_path.py,
fe_mesh.py and fe_model.py.
"""
import math

# Hexahedron faces, ordered so that their normals point out of a right-handed element.
FACES = ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0))

# Material models whose yield and hardening this reader understands (metal plasticity).
METAL_PLASTICITY = ("PIECEWISE_LINEAR_PLASTICITY", "MODIFIED_PIECEWISE_LINEAR_PLASTICITY", "PLASTIC_KINEMATIC")
# Models read in full for what the summary needs (density, modulus, yield where it has one).
UNDERSTOOD = METAL_PLASTICITY + ("ELASTIC", "RIGID", "NULL", "SPOTWELD", "LOW_DENSITY_FOAM", "BLATZ-KO_RUBBER",
                                 "SIMPLIFIED_JOHNSON_COOK")

UNIT_SYSTEMS = (  # name, steel density in it, (metres, kilograms, seconds) per unit
    ("t, mm, s, N", 7.85e-9, (1e-3, 1e3, 1.0)),
    ("kg, mm, ms, kN", 7.85e-6, (1e-3, 1.0, 1e-3)),
    ("kg, m, s, N", 7850.0, (1.0, 1.0, 1.0)),
    ("g, mm, ms, N", 7.85e-3, (1e-3, 1e-3, 1e-3)),
)


def flow_stress(curve, lo=0.0, hi=0.2, n=41):
    """Mean of the stress-plastic strain curve over [lo, hi] (linear interpolation).
    Left of the first point: linear extrapolation of the first segment (it meets SIGY at
    zero plastic strain for these curves); right of the last point: flat."""
    if not curve or len(curve) < 2:
        return None

    def at(e):
        (a0, s0), (a1, s1) = curve[0], curve[1]
        if e < a0:
            return s0 + (s1 - s0) * (e - a0) / (a1 - a0) if a1 > a0 else s0
        for (a0, s0), (a1, s1) in zip(curve, curve[1:]):
            if a0 <= e <= a1:
                return s0 + (s1 - s0) * (e - a0) / (a1 - a0) if a1 > a0 else s0
        return curve[-1][1]
    return sum(at(lo + (hi - lo) * i / (n - 1)) for i in range(n)) / n


def shell_area(a, b, c, q):
    """|d13 x d24| / 2: exact for a planar quad, the triangle's area when n3 == n4."""
    ux, uy, uz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    vx, vy, vz = q[0] - b[0], q[1] - b[1], q[2] - b[2]
    cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def solid_volume(pts):
    """Volume of the trilinear hexahedron (24 tetrahedra through the face centres and the
    element centre; degenerate tets/pentas by repeated nodes). Exact for planar faces."""
    cx = sum(p[0] for p in pts) / 8; cy = sum(p[1] for p in pts) / 8; cz = sum(p[2] for p in pts) / 8
    vol = 0.0
    for f in FACES:
        q = [pts[k] for k in f]
        gx = sum(p[0] for p in q) / 4 - cx; gy = sum(p[1] for p in q) / 4 - cy; gz = sum(p[2] for p in q) / 4 - cz
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            ax, ay, az = a[0] - cx, a[1] - cy, a[2] - cz
            bx, by, bz = b[0] - cx, b[1] - cy, b[2] - cz
            vol += (ax * (by * gz - bz * gy) - ay * (bx * gz - bz * gx) + az * (bx * gy - by * gx)) / 6.0
    return abs(vol)


def beam_mass_rule(sec):
    """(area, volume) of one beam element of this section: area times length gives its
    volume, or a fixed volume (discrete beams). Hughes-Liu and spot-weld beams (ELFORM 1, 9,
    11): CST 0 rectangle TS1 x TT1, CST 1 tube with outer diameter TS1 and inner TT1;
    resultant and truss beams (2, 3, 12, 13): card 2's A; discrete beams (6): card 2's VOL."""
    c2 = sec.get("card2") or []
    g = lambda i: c2[i] if len(c2) > i and isinstance(c2[i], float) else 0.0
    ef = int(sec.get("elform") or 1)
    if ef in (2, 3, 12, 13):
        return g(0), None
    if ef == 6:
        return None, g(0)
    if int(sec.get("cst") or 0) == 0 and ef not in (9,):
        return g(0) * g(2), None
    return math.pi / 4 * (g(0) ** 2 - g(2) ** 2), None


def detect_units(deck):
    """The unit system from the density of the commonest metal-plasticity steel (by parts)."""
    dens = {}
    for p in deck.parts.values():
        m = deck.mats.get(p.get("mid"))
        if p.get("source") == "vehicle" and m and m["type"] in METAL_PLASTICITY and isinstance(m.get("ro"), float):
            if isinstance(m.get("e"), float):
                dens[m["ro"]] = dens.get(m["ro"], 0) + 1
    steels = {r: n for r, n in dens.items() if any(0.9 * v < r < 1.12 * v for _, v, _ in UNIT_SYSTEMS)}
    if not steels:
        raise SystemExit("units: no metal-plasticity material with a steel density in any known unit system "
                         "(densities seen: %s)" % sorted(dens)[:8])
    steel = max(steels, key=lambda r: (steels[r], r))
    for name, v, (L, M, T) in UNIT_SYSTEMS:
        if 0.9 * v < steel < 1.12 * v:
            return dict(name=name, L=L, M=M, T=T, steel_density=steel, steel_parts=steels[steel],
                        how="the commonest steel density %g (%d parts) is %s" % (steel, steels[steel], name))


def material_summary(m, curves, u):
    """The output contract's material record, in SI (u: detect_units)."""
    if not m:
        return dict(model=None, density=None, e_pa=None, yield_pa=None, flow_pa=None, cs_c=None, cs_p=None)
    stress = u["M"] / (u["L"] * u["T"] ** 2)   # Pa per deck stress unit
    rho = m.get("ro") if isinstance(m.get("ro"), float) else None
    e = m.get("e") if isinstance(m.get("e"), float) else None
    sy = m.get("sigy") if isinstance(m.get("sigy"), float) else None
    flow = None
    if m["type"] in METAL_PLASTICITY:
        curve = curves.get(m.get("lcss")) if m.get("lcss") else None
        if curve:
            flow = flow_stress(curve)
        elif sy is not None:   # linear hardening: plastic modulus E*ETAN/(E-ETAN), mean over 0-0.2
            et = m.get("etan") if isinstance(m.get("etan"), float) else 0.0
            ep = e * et / (e - et) if e and et and e > et else 0.0
            flow = sy + 0.1 * ep
    elif m["type"] not in ("SPOTWELD", "SIMPLIFIED_JOHNSON_COOK", "SIMPLIFIED_JOHNSON_COOK_ORTHOTROPIC_DAMAGE"):
        sy = None
    f = lambda v, s: None if v is None else v * s
    cc = m.get("c") if isinstance(m.get("c"), float) and m.get("c") > 0 else None
    cp = m.get("p") if isinstance(m.get("p"), float) and m.get("p") > 0 else None
    return dict(model=m["type"], density=f(rho, u["M"] / u["L"] ** 3), e_pa=f(e, stress), yield_pa=f(sy, stress),
                flow_pa=f(flow, stress), cs_c=f(cc, 1 / u["T"]) if cc else None, cs_p=cp)


def mass_props(xyz, masses):
    """Total, centre and inertia tensor about the centre (I_xy = -sum m x y) of point masses."""
    M = sx = sy = sz = 0.0
    for m, p in zip(masses, xyz):
        M += m; sx += m * p[0]; sy += m * p[1]; sz += m * p[2]
    c = [sx / M, sy / M, sz / M]
    xx = yy = zz = xy = xz = yz = 0.0
    for m, p in zip(masses, xyz):
        x, y, z = p[0] - c[0], p[1] - c[1], p[2] - c[2]
        xx += m * x * x; yy += m * y * y; zz += m * z * z
        xy += m * x * y; xz += m * x * z; yz += m * y * z
    I = dict(xx=yy + zz, yy=xx + zz, zz=xx + yy, xy=-xy, xz=-xz, yz=-yz)
    return M, c, I
