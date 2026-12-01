// Surface contact (jbeam-semantics-spec.md §38; CPU reference
// engine_softbody::explicit_surface): a vehicle's collision triangles, beams and nodes
// against its static box slots (axis-aligned boxes, oriented boxes, cylinders,
// capsules, spheres) and, with the World's coupling, its proxy shapes (boxes, spheres,
// capsules, hulls of static and dynamic bodies) by their surface, beside node contact.
// Included by explicit_beams.slang. The geometry is the shared strict closest-feature
// module (slang/physics/feature_query.slang, its Rust twin engine_schema::feature_query);
// the response (the §37 law, mass splitting, the fixed-point sums) is here.
//
// Off (no vehicle of the upload has FLAG_SURFACE: gP.surfSplit 0, a uniform) nothing
// here runs. On, per step after self-collision and before the slide nodes, three
// phases with a barrier before each (every lane reaches them; a vehicle without the
// flag does no work between them). No workgroup memory (Metal's threadgroup slots
// are spent by the contact modules):
//   snap   per node its force at the pass's start (beam sum + accumulator) into gBeams
//          at surfSnap, its hit count at surfSplit cleared; per proxy body its hit
//          count cleared
//   find   per collision triangle, segment and node the narrow phase against every
//          slot, then every proxy shape, near it; each hit counts its nodes (weight
//          > 0) at surfSplit and its proxy body
//   apply  the same hits recomputed (positions do not change), the two-body
//          dissipative response from the snapshot and the counts, into the
//          accumulators (fixed point, order free), the position steps and a proxy
//          body's step sums (integrated with the node pass's at the next step's start)
// Slots are numbered boxes and shapes first, then the proxy shapes (the CPU's
// surface_shapes order). Every operation strict, in the CPU reference's order.

#include "../physics/feature_query.slang"

static const uint FLAG_SURFACE = 131072u;
// ExplicitBeams::weighted_split (explicit_shift.rs): a node's mass split over its
// surface hits by their weights on it, not equally.
static const uint FLAG_WEIGHTED_SPLIT = 4194304u;

// Retired debris (nodeRetired): a triangle or segment with a retired node is no element.
bool surfTriRetired(uint gt)
{
    uint4 tn = gStatic[gP.triBase + gt];
    return nodeRetired(tn.x) || nodeRetired(tn.y) || nodeRetired(tn.z);
}
bool surfSegRetired(uint gj)
{
    uint4 bn = gStatic[gP.beamBase + gj * 3u];
    return nodeRetired(bn.x) || nodeRetired(bn.y);
}

// The shared queries' hull records here: a proxy hull's (explicit_beams_rigid.slang
// coupling region) planes, then its vertices, then its edges four to a record
// (vehicle_coupling.slang cpl_plan, engine_exec explicit_plan::coupling). s.hull is the
// gMisc record of its first plane (with SURF_POOL_FLAG: of gsSurfPool, the same words;
// explicit_beams_surface_pool.slang).
#ifdef EB_SURF_POOL
static const uint SURF_POOL_FLAG = 0x80000000u;
static const uint SURF_POOL_RECS = 512u;
groupshared uint4 gsSurfPool[SURF_POOL_RECS];
static uint gSurfPoolK = 0xFFFFFFFFu;
static uint gSurfPoolAt = 0u;
uint4 surfHullRec(FqShape s, uint i)
{
    if ((s.hull & SURF_POOL_FLAG) != 0u) return gsSurfPool[(s.hull & ~SURF_POOL_FLAG) + i];
    return gMisc[s.hull + i];
}
#else
uint4 surfHullRec(FqShape s, uint i) { return gMisc[s.hull + i]; }
#endif
float4 fqHullPlane(FqShape s, uint f) { return asfloat(surfHullRec(s, f)); }
float3 fqHullVertex(FqShape s, uint i) { return asfloat(surfHullRec(s, s.nf + i).xyz); }
uint2 fqHullEdge(FqShape s, uint e)
{
    uint4 r = surfHullRec(s, s.nf + s.nv + e / 4u);
    uint m = e % 4u;
    uint x = m == 0u ? r.x : (m == 1u ? r.y : (m == 2u ? r.z : r.w));
    return uint2(x & 255u, (x >> 8) & 255u);
}

// The shared queries' edge culls (lossless): off with the coupling header's bit 32
// (tests and measurement).
bool fqCullsOn() { return (gMisc[coupleRec()].x & 32u) == 0u; }

// Box slot b of a vehicle (boxBase records: (lo, kind), (hi, at)) as a shape, and its
// cull box.
FqShape surfSlot(uint boxOff, uint b, out float3 lo, out float3 hi)
{
    uint4 L = gStatic[gP.boxBase + (boxOff + b) * 2u];
    uint4 H = gStatic[gP.boxBase + (boxOff + b) * 2u + 1u];
    lo = asfloat(L.xyz);
    hi = asfloat(H.xyz);
    FqShape s;
    s.kind = FQ_BOX;
    s.c = sscale(sadd3(lo, hi), 0.5);
    s.b = float3(0.0, 0.0, 0.0);
    s.ax0 = float3(1.0, 0.0, 0.0);
    s.ax1 = float3(0.0, 1.0, 0.0);
    s.ax2 = float3(0.0, 0.0, 1.0);
    s.half = sscale(ssub3(hi, lo), 0.5);
    s.hull = 0u;
    s.nv = 0u;
    s.nf = 0u;
    s.ne = 0u;
    s.moved = 0u;
    s.off = float3(0.0, 0.0, 0.0);
    if (L.w == 0u) return s;
    uint at = gP.boxBase + H.w;
    float4 p0 = asfloat(gStatic[at]);
    float4 p1 = asfloat(gStatic[at + 1u]);
    if (L.w == SHAPE_OBOX)
    {
        float4 p2 = asfloat(gStatic[at + 2u]);
        float4 p3 = asfloat(gStatic[at + 3u]);
        s.c = p0.xyz;
        s.ax0 = p1.xyz;
        s.ax1 = p2.xyz;
        s.ax2 = p3.xyz;
        s.half = float3(p0.w, p1.w, p2.w);
    }
    else if (L.w == SHAPE_CYLINDER)
    {
        s.kind = FQ_CYL;
        s.c = p0.xyz;
        s.half = float3(p0.w, p1.x, 0.0);
    }
    else if (L.w == SHAPE_CAPSULE)
    {
        s.kind = FQ_CAP;
        s.c = p0.xyz;
        s.b = p1.xyz;
        s.half = float3(p0.w, 0.0, 0.0);
    }
    else
    {
        s.kind = FQ_SPH;
        s.c = p0.xyz;
        s.half = float3(p0.w, 0.0, 0.0);
    }
    return s;
}

// --- Proxy shapes (the World's coupling; CPU explicit_rigid::surface_shape) ---

// gAcc of vehicle v's per-proxy-body surface hit counts (0: no surface proxies).
uint surfBodyBase() { return gMisc[coupleRec() + 1u].z; }

// Vehicle v's proxy shapes the surface pass meets this window (0 without the coupling's
// surface room, the coupling off or no proxies).
//
// A module built with EB_NO_COUPLING (the host picks it for an upload without the
// World's coupling: no proxy can exist, this would return 0 for every vehicle) has
// none of the proxy paths: the per-element proxy loops, the casts' gathering and the
// pair path are compiled out, and the browser compiles the kernel without them (most
// of the surface pass's size). What runs is the same code either way.
#ifdef EB_NO_COUPLING
uint surfProxies(uint v) { return 0u; }
#else
uint surfProxies(uint v)
{
    if (surfBodyBase() == 0u || !cplHas(v)) return 0u;
    return cplVeh(v).y;
}
#endif

// Proxy shape k of vehicle v at its body's pose now, its body slot j: the strict pose
// (fqPose), a box's axes, a capsule's ends along its local y, a hull's records.
FqShape surfProxyShape(uint v, uint k, out uint j)
{
    uint at = cplShape(v, k);
    uint4 h = gMisc[at];
    j = h.y;
    uint b = cplBody(v, j);
    float3 c = asfloat(gMisc[b].xyz);
    float4 q = asfloat(gMisc[b + 1u]);
    float4 lp = asfloat(gMisc[at + 1u]);
    float4 lq = asfloat(gMisc[at + 2u]);
    uint4 pw = gMisc[at + 3u];
    float4 pr = asfloat(pw);
    float4 r;
    float3 p = fqPose(c, q, lp.xyz, lq, r);
    FqShape s;
    s.kind = FQ_BOX;
    s.c = p;
    s.b = float3(0.0, 0.0, 0.0);
    s.ax0 = fqRot(r, float3(1.0, 0.0, 0.0));
    s.ax1 = fqRot(r, float3(0.0, 1.0, 0.0));
    s.ax2 = fqRot(r, float3(0.0, 0.0, 1.0));
    s.half = float3(lp.w, pr.x, pr.y);
    s.hull = 0u;
    s.nv = 0u;
    s.nf = 0u;
    s.ne = 0u;
    s.moved = 0u;
    s.off = float3(0.0, 0.0, 0.0);
    if (h.x == CPL_SPHERE)
    {
        s.kind = FQ_SPH;
        s.half = float3(lp.w, 0.0, 0.0);
    }
    else if (h.x == CPL_CAPSULE)
    {
        s.kind = FQ_CAP;
        float3 e = sscale(s.ax1, pr.x);
        s.c = ssub3(p, e);
        s.b = sadd3(p, e);
        s.half = float3(lp.w, 0.0, 0.0);
    }
    else if (h.x == CPL_HULL)
    {
        s.kind = FQ_HULL;
        s.hull = cplPlane(v, h.w & 0xFFFFu);
        s.nf = h.w >> 16;
        s.nv = pw.w & 255u;
        s.ne = (pw.w >> 8) & 255u;
#ifdef EB_SURF_POOL
        if (k == gSurfPoolK) s.hull = SURF_POOL_FLAG | gSurfPoolAt;
#endif
    }
    return s;
}

// Fast proxy bodies (§38.4; CPU ProxySet::cast_velocities): whether shape k's body moves
// more than half the shape's least extent in a step, (|v| + |ω| R) h > e / 2 (R its
// bound radius, e a box's least half extent, a sphere's or capsule's radius, a hull's
// least plane offset, at least 1 cm); its velocity then in vb.
bool surfProxyFast(uint v, uint k, out float3 vb)
{
    vb = float3(0.0, 0.0, 0.0);
    // The coupling header's bit 8: casts off (measurement only).
    if ((gMisc[coupleRec()].x & 8u) != 0u) return false;
    uint at = cplShape(v, k);
    uint4 h = gMisc[at];
    uint b = cplBody(v, h.y);
    float4 lp = asfloat(gMisc[at + 1u]);
    float4 pr = asfloat(gMisc[at + 3u]);
    vb = asfloat(gMisc[b + 2u].xyz);
    float3 w = asfloat(gMisc[b + 3u].xyz);
    float e = lp.w;
    if (h.x == CPL_BOX) e = min(min(lp.w, pr.x), pr.y);
    else if (h.x == CPL_HULL)
    {
        uint base = cplPlane(v, h.w & 0xFFFFu);
        uint count = h.w >> 16;
        float m = 3.0e38;
        for (uint f = 0u; f < FQ_HULL_FACES; f++)
        {
            if (f >= count) break;
            m = min(m, asfloat(gMisc[base + f].w));
        }
        e = max(m, 0.01);
    }
    float travel = nf(smul(fqLen(vb), STEP) + smul(smul(fqLen(w), pr.z), STEP));
    return travel > smul(0.5, e);
}

// A fast shape's cast (CPU explicit_surface::cast_toi) against element x0.. (kind 0 a
// triangle, 1 a segment, 2 a point) over the relative motion d: in the swept cull box,
// the earliest fraction t > 0 at which it comes within the band; −1 when not met (or
// met at the start: the discrete contact's).
float surfCastToi(FqShape s, float3 x0, float3 x1, float3 x2, uint kind, float3 d, float r)
{
    float3 lo;
    float3 hi;
    fqBounds(s, lo, hi);
    float3 slo = sadd3(lo, min(d, float3(0.0, 0.0, 0.0)));
    float3 shi = sadd3(hi, max(d, float3(0.0, 0.0, 0.0)));
    float3 elo = kind == 0u ? min(min(x0, x1), x2) : (kind == 1u ? min(x0, x1) : x0);
    float3 ehi = kind == 0u ? max(max(x0, x1), x2) : (kind == 1u ? max(x0, x1) : x0);
    elo = ssub3(elo, float3(r, r, r));
    ehi = sadd3(ehi, float3(r, r, r));
    if (!(all(elo <= shi) && all(ehi >= slo))) return -1.0;
    float t = fqToi(s, x0, x1, x2, kind, d, r);
    return t > 0.0 ? t : -1.0;
}

// A fast body's earliest time of impact this step (CPU Casts::tmin), by step parity: gAcc
// after the hit counts, 0x7FFFFFFF − t's bits (atomic max: the earliest; 0 none). This
// step's is gathered in the snapshot phase (surfGather*), the other cleared there for the
// next step.
uint surfTminAt(uint v, uint j, uint parity)
{
    return surfBodyBase() + cplB() * (gP.vehicles * (1u + (parity & 1u)) + v) + j;
}

void surfGatherAt(uint v, uint j, uint parity, float t)
{
    if (t > 0.0) gAcc[surfTminAt(v, j, parity)].max(int(0x7FFFFFFFu - asuint(t)));
}

// The cast's contact (CPU Casts::hit, its second pass): only an element met at the
// body's earliest time of impact (within FQ_TIE along its motion), at its own, the shape
// moved there in sm.
bool surfCastUse(uint v, uint j, uint parity, FqShape s, float3 x0, float3 x1, float3 x2, uint kind, float3 d, float r,
                 out FqShape sm, out float3 shift)
{
    sm = s;
    shift = float3(0.0, 0.0, 0.0);
    float t = surfCastToi(s, x0, x1, x2, kind, d, r);
    if (!(t > 0.0)) return false;
    uint e = uint(gAcc[surfTminAt(v, j, parity)].load());
    float tmin = asfloat(0x7FFFFFFFu - e);
    if (!(t <= nf(tmin + sdiv(FQ_TIE, fqLen(d))))) return false;
    shift = sscale(d, t);
    sm = fqTranslate(s, shift);
    return true;
}

// Whether element box (tlo, thi) may meet proxy shape k: its grown sphere (cplSpheres,
// written each step from the same pose) holds the shape, so outside it the shape is
// farther than the band and its narrow phase would find nothing (a cull, lossless).
bool surfProxyMay(uint v, uint k, float3 tlo, float3 thi)
{
    if (!cplCullOn()) return true;
    uint sp = cplSphere(v, k);
    float3 c = asfloat(uint3(gNext[sp], gNext[sp + 1u], gNext[sp + 2u]));
    float3 d = c - clamp(c, tlo, thi);
    return dot(d, d) < asfloat(gNext[sp + 3u]);
}

// A hit's count at a node of vehicle v it weighs w on (explicit_shift.rs split_units): one,
// or with the weighted split w in units of 2^-16 (floor(x + 1/2), at least one).
int surfUnits(uint v, float w)
{
    if ((gStatic[v * 4u + 3u].x & FLAG_WEIGHTED_SPLIT) == 0u) return 1;
    return max(int(floor(nf(smul(w, 65536.0) + 0.5))), 1);
}

// A triangle's hit counted at its nodes (those it weighs on), and a segment's (its second
// contact's weights w2 when `two`).
void surfCountTri(uint v, uint4 tn, float3 w)
{
    if (w.x > 0.0) gAcc[gP.surfSplit + tn.x].add(surfUnits(v, w.x));
    if (w.y > 0.0) gAcc[gP.surfSplit + tn.y].add(surfUnits(v, w.y));
    if (w.z > 0.0) gAcc[gP.surfSplit + tn.z].add(surfUnits(v, w.z));
}
void surfCountSeg(uint v, uint a, uint b, float3 w, bool two, float3 w2)
{
    gAcc[gP.surfSplit + a].add(surfUnits(v, w.x) + (two ? surfUnits(v, w2.x) : 0));
    gAcc[gP.surfSplit + b].add(surfUnits(v, w.y) + (two ? surfUnits(v, w2.y) : 0));
}

// Node x's sub-body's inverse mass in a hit that weighs w on it (explicit_shift.rs
// split_parts): its hits over its mass, or with the weighted split its weights' sum over
// this hit's units.
float surfInvMass(uint v, uint x, float w)
{
    if ((gStatic[gP.nodeInfoBase + x].x & NODE_IMMOVABLE) != 0u) return 0.0;
    float parts = float(uint(gAcc[gP.surfSplit + x].load()));
    if ((gStatic[v * 4u + 3u].x & FLAG_WEIGHTED_SPLIT) != 0u) parts = w > 0.0 ? sdiv(parts, float(surfUnits(v, w))) : 0.0;
    return sdiv(parts, gNodes[x * 3u].w);
}

// A hit's position step with the whole budget rule (FLAG_BUDGETED_SHIFT; explicit_shift.rs
// shift_delta as the surface pass calls it): its impulse shared by the nodes' own inverse
// masses (returned in `own`), capped by κ over its nodes: each node's beam stiffness
// (gStatic, after the vehicles' segment records) by its parts by its share squared.
float surfBudgeted(uint v, uint4 tn, float3 w, float m, float p, float budget, float fn, out float3 own)
{
    uint3 x = uint3(tn.x, tn.y, tn.z);
    float kappa = 0.0;
    for (uint j = 0u, jStop = EB_END(1032, j, 3u, 1u); j < jStop; j++)
    {
        bool fixed = (gStatic[gP.nodeInfoBase + x[j]].x & NODE_IMMOVABLE) != 0u;
        own[j] = fixed ? 0.0 : sdiv(1.0, gNodes[x[j] * 3u].w);
        if (!(w[j] > 0.0)) continue;
        float parts = float(uint(gAcc[gP.surfSplit + x[j]].load()));
        if ((gStatic[v * 4u + 3u].x & FLAG_WEIGHTED_SPLIT) != 0u) parts = sdiv(parts, float(surfUnits(v, w[j])));
        float share = smul(w[j], smul(m, own[j]));
        if (share != 0.0)
            kappa = nf(kappa + smul(smul(asfloat(gStatic[gP.surfSeg + gP.vehicles + x[j]].x), parts), smul(share, share)));
    }
    return budgetedDepth(p, budget, fn, kappa);
}

float3 surfAcc(uint x)
{
    if ((gStatic[gP.nodeInfoBase + x].x & NODE_IMMOVABLE) != 0u) return float3(0.0, 0.0, 0.0);
    return sdiv3(gBeams[gP.surfSnap + x].xyz, gNodes[x * 3u].w);
}

float surfTerm(float w, float im) { return w > 0.0 ? smul(smul(w, w), im) : 0.0; }

// Surface contact's response (explicit_beams.rs surface_response, spec §38.8): §37's
// dissipative normal force r and friction with a true stick: the tangential force that
// stops the slip this step while within μs·r, else RoR's kinetic curve against the slip.
// Then noPositiveWork. Strict, in the CPU's order.
float3 surfResponse(float3 f, float3 v, float m, float3 n, Surface s, float p, float friction, out float budget)
{
    budget = 0.0;
    if (p < 0.0) return float3(0.0, 0.0, 0.0);
    float vn = sdot(v, n);
    float fn = sdot(f, n);
    float r = nf(-fn - sdiv(smul(nf(vn + max(vn, 0.0)), m), STEP));
    float bud = 0.0;
    if (vn < 0.0) bud = max(nf(smul(smul(0.5, m), smul(vn, vn)) + smul(smul(0.5, STEP), smul(fn, vn))), 0.0);
    if (r <= 0.0) return float3(0.0, 0.0, 0.0);
    float3 ft = ssub3(f, sscale(n, fn));
    float3 vt = ssub3(v, sscale(n, vn));
    float3 stick = -sadd3(ft, sscale(vt, sdiv(m, STEP)));
    float gr = smul(smul(r, s.strength), friction);
    float ms = smul(s.ms, gr);
    float3 c;
    if (sdot(stick, stick) <= smul(ms, ms)) c = sadd3(sscale(n, r), stick);
    else
    {
        float sl = ssqrt(sdot(vt, vt));
        float3 dir = sl > 0.0 ? -sdiv3(vt, sl) : sdiv3(stick, ssqrt(sdot(stick, stick)));
        // Sliding: RoR's kinetic curve (contactResponse's sliding branch).
        float g = nf(s.mc + smul(nf(s.ms - s.mc), frictionExp(s, -frictionPow(s, sdiv(sl, s.vs), s.alpha))));
        c = sadd3(sscale(n, r), sscale(dir, smul(nf(g + min(smul(s.t2, sl), 5.0)), gr)));
    }
    budget = bud;
    return noPositiveWork(c, r, n, f, v, m);
}

// A dynamic proxy body's response to impulse x at the contact (CPU
// explicit_surface apply_surface_hits' k): the element's imt plus the body's split share
// of 1/M and (I⁻¹(arm × x)) × arm.
float3 surfBodyK(float3 x, float imt, float split, float im, float3 arm, float4 bq, float3 ii)
{
    float3 l = fqRot(float4(-bq.xyz, bq.w), scross(arm, x));
    float3 w = fqRot(bq, float3(smul(ii.x, l.x), smul(ii.y, l.y), smul(ii.z, l.z)));
    return sadd3(sscale(x, imt), sscale(sadd3(sscale(x, im), scross(w, arm)), split));
}

// no_positive_work_body (explicit_beams.rs, spec §38.4): the friction of a contact with
// a turning dynamic body capped with the body's full response. Strict, in the CPU's order.
float3 surfBodyCap(float3 c, float3 f, float3 v, float m, float3 n, float imt, float split, float im, float3 arm,
                   float4 bq, float3 ii)
{
    if (m <= 0.0) return c;
    float vn = sdot(v, n);
    float fn = sdot(f, n);
    float r = nf(-fn - sdiv(smul(nf(vn + max(vn, 0.0)), m), STEP));
    if (r <= 0.0) return c;
    float hm = sdiv(STEP, m);
    float3 rn = sscale(n, r);
    float3 t = ssub3(c, rn);
    float3 u = sadd3(sadd3(v, v), sscale(f, hm));
    float3 krn = surfBodyK(rn, imt, split, im, arm, bq, ii);
    float a0 = nf(sdot(rn, u) + smul(STEP, sdot(rn, krn)));
    float a1 = nf(sdot(t, u) + smul(smul(2.0, STEP), sdot(t, krn)));
    float b = smul(STEP, sdot(t, surfBodyK(t, imt, split, im, arm, bq, ii)));
    if (nf(nf(a0 + a1) + b) <= 0.0 || b <= 0.0) return c;
    float disc = nf(smul(a1, a1) - smul(smul(4.0, b), a0));
    float k = 0.0;
    if (!(disc < 0.0)) k = clamp(sdiv(nf(ssqrt(disc) - a1), smul(2.0, b)), 0.0, 1.0);
    return sadd3(rn, sscale(t, k));
}

// apply_surface_hits for one hit on element tn (global nodes) of vehicle v, against a
// static slot (k NONE) or proxy shape k of body slot j (q: the contact point).
void surfApplyTo(uint v, uint4 tn, float3 w, float3 nn, float gap, float r, uint k, uint j, float3 q)
{
    float im0 = surfInvMass(v, tn.x, w.x);
    float im1 = surfInvMass(v, tn.y, w.y);
    float im2 = surfInvMass(v, tn.z, w.z);
    float imt = nf(nf(surfTerm(w.x, im0) + surfTerm(w.y, im1)) + surfTerm(w.z, im2));
    float3 vt = sadd3(sadd3(sscale(gNodes[tn.x * 3u + 1u].xyz, w.x), sscale(gNodes[tn.y * 3u + 1u].xyz, w.y)),
                      sscale(gNodes[tn.z * 3u + 1u].xyz, w.z));
    float3 at = sadd3(sadd3(sscale(surfAcc(tn.x), w.x), sscale(surfAcc(tn.y), w.y)), sscale(surfAcc(tn.z), w.z));
    // The shape: static (infinite mass, at rest), or a proxy body (its velocity at the
    // point; finite mass split over its surface hits this step and its vehicles).
    float ims = 0.0;
    float3 vs = float3(0.0, 0.0, 0.0);
    // A dynamic body's response for the friction cap (split 0: none).
    float split = 0.0;
    float bim = 0.0;
    float3 arm = float3(0.0, 0.0, 0.0);
    float4 bq = float4(0.0, 0.0, 0.0, 1.0);
    float3 ii = float3(0.0, 0.0, 0.0);
    if (k != 0xFFFFFFFFu)
    {
        uint b = cplBody(v, j);
        float4 c0 = asfloat(gMisc[b]);
        bq = asfloat(gMisc[b + 1u]);
        float4 c2 = asfloat(gMisc[b + 2u]);
        float4 c3 = asfloat(gMisc[b + 3u]);
        arm = ssub3(q, c0.xyz);
        vs = sadd3(c2.xyz, scross(c3.xyz, arm));
        if (c0.w != 0.0)
        {
            ii = asfloat(gMisc[b + 4u].xyz);
            float3 rn = scross(arm, nn);
            float3 l = fqRot(float4(-bq.xyz, bq.w), rn);
            float3 irn = fqRot(bq, float3(smul(ii.x, l.x), smul(ii.y, l.y), smul(ii.z, l.z)));
            float hits = float(max(uint(gAcc[surfBodyBase() + v * cplB() + j].load()), 1u));
            split = smul(hits, max(c2.w, 1.0));
            bim = c0.w;
            ims = smul(split, nf(c0.w + sdot(rn, irn)));
        }
    }
    float inv = nf(ims + imt);
    float m = inv > 0.0 ? sdiv(1.0, inv) : 0.0;
    float3 fh = sscale(ssub3(float3(0.0, 0.0, 0.0), at), m);
    float fr = nf(nf(smul(gNodes[tn.x * 3u + 1u].w, w.x) + smul(gNodes[tn.y * 3u + 1u].w, w.y))
                  + smul(gNodes[tn.z * 3u + 1u].w, w.z));
    float p = min(nf(r - gap), r);
    Surface surf = surfaceV(boxSurface(), v);
    surf.dissipative = 1u;
    float budget;
    float3 fc = surfResponse(fh, ssub3(vs, vt), m, nn, surf, p, fr, budget);
    if (all(fc == float3(0.0, 0.0, 0.0))) return;
    // A dynamic body turns: the friction capped with its full response (§38.4).
    if (split != 0.0) fc = surfBodyCap(fc, fh, ssub3(vs, vt), m, nn, imt, split, bim, arm, bq, ii);
    // The position step's shares: the sub-bodies' inverse masses, or (budgeted) the nodes' own.
    float3 so = float3(im0, im1, im2);
    float delta;
    if ((gStatic[v * 4u + 3u].x & FLAG_BUDGETED_SHIFT) != 0u) delta = surfBudgeted(v, tn, w, m, p, budget, sdot(fh, nn), so);
    else delta = shiftDepth(p, budget, sdot(fh, nn));
    if (delta > 0.0)
    {
        float qd = smul(delta, m);
        if (w.x > 0.0) shiftAdd(tn.x, sscale(nn, -smul(w.x, smul(qd, so.x))));
        if (w.y > 0.0) shiftAdd(tn.y, sscale(nn, -smul(w.y, smul(qd, so.y))));
        if (w.z > 0.0) shiftAdd(tn.z, sscale(nn, -smul(w.z, smul(qd, so.z))));
    }
    accAdd(tn.x, -sscale(fc, w.x));
    accAdd(tn.y, -sscale(fc, w.y));
    accAdd(tn.z, -sscale(fc, w.z));
    cfAdd(tn.x, sscale(fc, w.x));
    cfAdd(tn.y, sscale(fc, w.y));
    cfAdd(tn.z, sscale(fc, w.z));
    if (k != 0xFFFFFFFFu)
    {
        // The shape's reaction +fc at q, into this step's sums (cplIntegrate's).
        float3 mo = scross(ssub3(q, asfloat(gMisc[cplShape(v, k) + 6u].xyz)), fc);
        uint s = cplAcc(v) + cplB() + 6u * k;
        gAcc[s].add(toFixed(fc.x));
        gAcc[s + 1u].add(toFixed(fc.y));
        gAcc[s + 2u].add(toFixed(fc.z));
        gAcc[s + 3u].add(toFixed(mo.x));
        gAcc[s + 4u].add(toFixed(mo.y));
        gAcc[s + 5u].add(toFixed(mo.z));
    }
}

void surfApply(uint v, uint4 tn, float3 w, float3 nn, float gap, float r)
{
    surfApplyTo(v, tn, w, nn, gap, r, 0xFFFFFFFFu, 0u, float3(0.0, 0.0, 0.0));
}

// The find's slot masks (lossless: the apply recomputes only the slots its element
// hit, the same hits in the same order): bit b for slot b < 31, bit 31 any slot
// from 31 on.
uint surfMarkBit(uint b) { return b < 31u ? (1u << b) : 0x80000000u; }

// An element's mask at gAcc index mk: the find stores it (0 when it skips the
// element), the apply reads it.
uint surfMaskIn(uint mk, bool apply) { return apply ? uint(gAcc[mk].load()) : 0u; }
void surfMaskOut(uint mk, bool apply, uint mask)
{
    if (!apply) gAcc[mk].store(int(mask));
}

// A find's hit on proxy body slot j: its count (mass splitting).
void surfBodyHit(uint v, uint j) { gAcc[surfBodyBase() + v * cplB() + j].add(1); }

// Triangle gt (of vehicle v) against every box slot (the static path, as before the
// proxies), then, when the vehicle has them, every proxy shape (surfTriangleProxies):
// apply 0 counts its hits, 1 applies them.
uint surfTriangleProxies(uint v, uint4 tn, float3 x0, float3 x1, float3 x2, float r, uint boxCount, uint proxies,
                         uint parity, bool apply, uint mask, uint found)
{
    float3 tlo = ssub3(min(min(x0, x1), x2), float3(r, r, r));
    float3 thi = sadd3(max(max(x0, x1), x2), float3(r, r, r));
    // The top bit of `proxies`: the fast proxies only (the pair path meets the rest).
    bool fastOnly = (proxies >> 31) != 0u;
    uint count = proxies & 0x7FFFFFFFu;
    for (uint k = 0u, kStop = EB_END(521, k, count, 1u); k < kStop; k++)
    {
        uint b = boxCount + k;
        if (apply && (mask & surfMarkBit(b)) == 0u) continue;
        float3 vb;
        bool fast = surfProxyFast(v, k, vb);
        if (!fast && (fastOnly || !surfProxyMay(v, k, tlo, thi))) continue;
#ifdef EB_ABLATE
        if ((gP.ablate & 536870912u) != 0u) continue;
#endif
        uint j;
        FqShape s = surfProxyShape(v, k, j);
        float3 lo;
        float3 hi;
        fqBounds(s, lo, hi);
#ifdef EB_ABLATE
        if ((gP.ablate & 268435456u) != 0u) continue;
#endif
        float3 w;
        float3 nn;
        float g;
        float3 q;
        bool hit = fqNear(x0, x1, x2, r, lo, hi) && !fqSeparated(s, x0, x1, x2, r) && fqContact(s, x0, x1, x2, r, w, nn, g, q);
        float3 shift = float3(0.0, 0.0, 0.0);
        if (!hit && fast)
        {
            float3 ve = sdiv3(sadd3(sadd3(gNodes[tn.x * 3u + 1u].xyz, gNodes[tn.y * 3u + 1u].xyz), gNodes[tn.z * 3u + 1u].xyz), 3.0);
            FqShape sm;
            hit = surfCastUse(v, j, parity, s, x0, x1, x2, 0u, sscale(ssub3(vb, ve), STEP), r, sm, shift)
                  && fqContact(sm, x0, x1, x2, r, w, nn, g, q);
            if (!hit) shift = float3(0.0, 0.0, 0.0);
        }
        if (!hit) continue;
        if (!apply)
        {
            found |= surfMarkBit(b);
            surfCountTri(v, tn, w);
            surfBodyHit(v, j);
        }
        else
            surfApplyTo(v, tn, w, nn, g, r, k, j, ssub3(q, shift));
    }
    return found;
}

void surfTriangle(uint v, uint gt, float3 origin, float r, uint boxOff, uint boxCount, uint proxies, uint parity,
                  bool apply)
{
    uint mk = gP.surfMark + gt;
    uint mask = surfMaskIn(mk, apply);
    if (gP.retireBase != 0u && surfTriRetired(gt))
    {
        surfMaskOut(mk, apply, 0u);
        return;
    }
    if ((gP.triBreak != 0u && triangleDead(gt)) || (gMisc[gP.vehicles + gt].z & TRI_ANTI_ONLY) != 0u
        || (apply && mask == 0u))
    {
        surfMaskOut(mk, apply, 0u);
        return;
    }
    uint4 tn = gStatic[gP.triBase + gt];
    float3 x0 = nf3(origin + gNodes[tn.x * 3u].xyz);
    float3 x1 = nf3(origin + gNodes[tn.y * 3u].xyz);
    float3 x2 = nf3(origin + gNodes[tn.z * 3u].xyz);
    uint found = 0u;
    for (uint b = 0u, bStop = EB_END(522, b, boxCount, 1u); b < bStop; b++)
    {
        if (apply && (mask & surfMarkBit(b)) == 0u) continue;
        float3 lo;
        float3 hi;
        FqShape s = surfSlot(boxOff, b, lo, hi);
        if (!fqNear(x0, x1, x2, r, lo, hi)) continue;
        if (fqSeparated(s, x0, x1, x2, r)) continue;
        float3 w;
        float3 nn;
        float g;
        float3 q;
        if (!fqContact(s, x0, x1, x2, r, w, nn, g, q)) continue;
        if (!apply)
        {
            found |= surfMarkBit(b);
            surfCountTri(v, tn, w);
        }
        else
            surfApply(v, tn, w, nn, g, r);
    }
    // Proxy records are vehicle-local (relative to the origin): so are the positions
    // tested against them.
#ifndef EB_NO_COUPLING
    if (proxies != 0u)
        found = surfTriangleProxies(v, tn, nf3(gNodes[tn.x * 3u].xyz), nf3(gNodes[tn.y * 3u].xyz),
                                    nf3(gNodes[tn.z * 3u].xyz), r, boxCount, proxies, parity, apply, mask, found);
#endif
    surfMaskOut(mk, apply, found);
}

// Beam j is broken as the CPU sees it after this step's beam pass: its flag, or a
// detacher-group break this step (the next node phase marks those). (The slide
// nodes' brokenNow, which only the EB_AERO modules have.)
bool surfBroken(uint j, uint groupOff, uint parity)
{
    if (gBeams[j * 2u + 1u].z != 0.0) return true;
    int g = asint(gStatic[gP.beamBase + j * 3u].w);
    if (g == 0) return false;
    return gGroups[groupSlot(parity, groupOff, uint(abs(g)))].load() != NO_GROUP;
}

// Beam bn (nodes a, b) of vehicle v against every proxy shape (surfSegment's).
uint surfSegmentProxies(uint v, uint4 bn, float3 x0, float3 x1, float r, uint boxCount, uint proxies, uint parity,
                        bool apply, uint mask, uint found)
{
    float3 tlo = ssub3(min(x0, x1), float3(r, r, r));
    float3 thi = sadd3(max(x0, x1), float3(r, r, r));
    // The top bit of `proxies`: the fast proxies only (the pair path meets the rest).
    bool fastOnly = (proxies >> 31) != 0u;
    uint count = proxies & 0x7FFFFFFFu;
    for (uint k = 0u, kStop = EB_END(523, k, count, 1u); k < kStop; k++)
    {
        uint b = boxCount + k;
        if (apply && (mask & surfMarkBit(b)) == 0u) continue;
        float3 vb;
        bool fast = surfProxyFast(v, k, vb);
        if (!fast && (fastOnly || !surfProxyMay(v, k, tlo, thi))) continue;
#ifdef EB_ABLATE
        if ((gP.ablate & 536870912u) != 0u) continue;
#endif
        uint j;
        FqShape s = surfProxyShape(v, k, j);
        float3 lo;
        float3 hi;
        fqBounds(s, lo, hi);
#ifdef EB_ABLATE
        if ((gP.ablate & 268435456u) != 0u) continue;
#endif
        float3 w;
        float3 nn;
        float g;
        float3 q;
        bool two;
        float3 w2;
        float3 q2;
        bool hit = fqSegNear(x0, x1, r, lo, hi) && !fqSeparated(s, x0, x1, x1, r) && fqSegContact(s, x0, x1, r, w, nn, g, q, two, w2, q2);
        float3 shift = float3(0.0, 0.0, 0.0);
        if (!hit && fast)
        {
            float3 ve = sscale(sadd3(gNodes[bn.x * 3u + 1u].xyz, gNodes[bn.y * 3u + 1u].xyz), 0.5);
            FqShape sm;
            hit = surfCastUse(v, j, parity, s, x0, x1, x1, 1u, sscale(ssub3(vb, ve), STEP), r, sm, shift)
                  && fqSegContact(sm, x0, x1, r, w, nn, g, q, two, w2, q2);
            if (!hit) shift = float3(0.0, 0.0, 0.0);
        }
        if (!hit) continue;
        if (!apply)
        {
            found |= surfMarkBit(b);
            surfCountSeg(v, bn.x, bn.y, w, two, w2);
            surfBodyHit(v, j);
            if (two) surfBodyHit(v, j);
        }
        else
        {
            surfApplyTo(v, uint4(bn.x, bn.y, bn.x, 0u), w, nn, g, r, k, j, ssub3(q, shift));
            if (two) surfApplyTo(v, uint4(bn.x, bn.y, bn.x, 0u), w2, nn, g, r, k, j, ssub3(q2, shift));
        }
    }
    return found;
}

// Beam gj of vehicle v (a segment: beam-edge contact) against every box slot, then
// every proxy shape: apply 0 counts its hits, 1 applies them (its nodes (a, b, a), w.z 0).
void surfSegment(uint v, uint gj, uint mk, float3 origin, float r, uint boxOff, uint boxCount, uint proxies,
                 uint groupOff, uint parity, bool apply)
{
    uint mask = surfMaskIn(mk, apply);
    if (gP.retireBase != 0u && surfSegRetired(gj))
    {
        surfMaskOut(mk, apply, 0u);
        return;
    }
    if ((apply && mask == 0u) || surfBroken(gj, groupOff, parity))
    {
        surfMaskOut(mk, apply, 0u);
        return;
    }
    uint4 bn = gStatic[gP.beamBase + gj * 3u];
    float3 w0 = nf3(origin + gNodes[bn.x * 3u].xyz);
    float3 w1 = nf3(origin + gNodes[bn.y * 3u].xyz);
    // Proxy records are vehicle-local (relative to the origin).
    float3 l0 = nf3(gNodes[bn.x * 3u].xyz);
    float3 l1 = nf3(gNodes[bn.y * 3u].xyz);
    uint found = 0u;
    for (uint b = 0u, bStop = EB_END(524, b, boxCount, 1u); b < bStop; b++)
    {
        float3 x0 = w0;
        float3 x1 = w1;
        if (apply && (mask & surfMarkBit(b)) == 0u) continue;
        float3 lo;
        float3 hi;
        FqShape s = surfSlot(boxOff, b, lo, hi);
        if (!fqSegNear(x0, x1, r, lo, hi)) continue;
        if (fqSeparated(s, x0, x1, x1, r)) continue;
        float3 w;
        float3 nn;
        float g;
        float3 q;
        bool two;
        float3 w2;
        float3 q2;
        if (!fqSegContact(s, x0, x1, r, w, nn, g, q, two, w2, q2)) continue;
        if (!apply)
        {
            found |= surfMarkBit(b);
            surfCountSeg(v, bn.x, bn.y, w, two, w2);
        }
        else
        {
            surfApply(v, uint4(bn.x, bn.y, bn.x, 0u), w, nn, g, r);
            if (two) surfApply(v, uint4(bn.x, bn.y, bn.x, 0u), w2, nn, g, r);
        }
    }
#ifndef EB_NO_COUPLING
    if (proxies != 0u) found = surfSegmentProxies(v, bn, l0, l1, r, boxCount, proxies, parity, apply, mask, found);
#endif
    surfMaskOut(mk, apply, found);
}

#include "explicit_beams_surface_points.slang"
