// --- A group's levels with each hit worked out once (PERF_LEVELS_ONCE); included at the
// end of explicit_beams_fleet.slang, after explicit_beams_fleet_hitlat.slang;
// engine/docs/measurements/contact-groups-design.md §8.11 ---
// A level is a chain: the hits' application, then three residual phases, each as long as
// its slowest hit, one lane's dependent loads (vehicle-perf-first-principles.md §8.32,
// §8.37). fleetLevelsLat already keeps a hit's residual staging from phase 0 to phase 2;
// each level still found its hit again in every phase (the owner, the hit list, the
// triangle and the node: four loads in a row), worked out the application's triangle,
// clip test or vote, reduced mass and force, and the residual phases' staging, each after
// the phase before. Nothing of that changes within the levels: positions, velocities, the
// snapshot, the two-body counts and the held clip sides are written before the snapshot
// and read only here; the levels write the accumulators, their residual stages, the
// position steps and the contact-force log, integer sums all.
// fleetLevelsOnce is fleetLevelsLat with the same rule, rounds, order and leaf
// functions, and these changes of when:
//   - a lane's hit (the group's flattened hit `lane`; a list past the lanes: fleetLevelsLat)
//     found once, after the snapshot, and kept in the lane's registers: its owner, list
//     entry, triangle, node and level;
//   - a two-body hit's application worked out there too, in the owner's coordinates as
//     vvTry works it out (lvTryStage: vvTry's expressions without its adds; a two-body hit
//     reads the snapshot, not the accumulators, so it is the same value whenever it is
//     taken), and only its adds made in its level (lvTryAdds). A two-body hit's force
//     reads nothing another hit writes, so each lane adds its own hit, in place of the
//     contact point's chain on one lane (integer adds: any order, the same sums). A
//     pair that is not two-body keeps vvApplyOrdered in its level, as before;
//   - the residual phases' staged hit (vvStagedHit, in world coordinates) taken there too;
//   - phase 1's residual r kept from phase 0 (both read the accumulators A, which phase 0
//     does not write: it adds to B);
//   - when every hit of the group is two-body, a level's merge (phase 2) beside the next
//     level's application: the merge reads and clears B and D and adds D into A, the
//     application of a two-body hit reads none of them and adds into A (integer adds),
//     and the next level's phase 0 is after both. The last level's merge after the loop.
// The same results bit for bit (fast-check.sh perf=4, fleet_contact_gpu).
static const uint PERF_LEVELS_ONCE = 4u;
// gsOff past the owners' hits' prefix (LAT_PRE + at most 65): per member its place among the
// owners with hits + 1, then per level its owners' touched vehicles (two words).
static const uint LV_INV = 640u;
static const uint LV_UNION = 704u;
// Bit 21 of the word after the beam order (explicit_plan/carried.rs, LEVELS_FULL_PAD): a
// substep with no hit in the group runs the whole levels pass (measurement only).
static const uint LV_FULL_PAD = 0x00200000u;
// Bit 20 (LEVELS_ONE_LANE_PAD): a hit's two stagings on one lane, as before (measurement only).
static const uint LV_ONE_LANE_PAD = 0x00100000u;
bool lvOnceOn() { return (gP.perfFlags & PERF_LEVELS_ONCE) != 0u; }

// A two-body hit's application as vvTry makes it, worked out ahead; its adds later.
struct LvApp
{
    bool hit;   // vvTry's hit test passed: the adds
    bool shift; // the position step's adds
    bool log;   // the contact-force log's adds (not dissipative)
    float alpha;
    float beta;
    float gamma;
    float3 f;
    float3 sh;
    float3 s1;
    float3 s2;
    float3 s0;
};

LvApp lvAppNone()
{
    LvApp s;
    s.hit = false;
    s.shift = false;
    s.log = false;
    s.alpha = 0.0;
    s.beta = 0.0;
    s.gamma = 0.0;
    s.f = float3(0.0, 0.0, 0.0);
    s.sh = float3(0.0, 0.0, 0.0);
    s.s1 = float3(0.0, 0.0, 0.0);
    s.s2 = float3(0.0, 0.0, 0.0);
    s.s0 = float3(0.0, 0.0, 0.0);
    return s;
}

// vvTry's values for a two-body pair (the caller has checked vvTwoBody on the triangle's
// first node's vehicle and vh, as vvTry does), its expressions in its order, without its
// adds. (vvTry's contact point force before the two-body branch is not used there.)
LvApp lvTryStage(VvTri t, uint gt, uint h, float3 p, uint vh, float r, uint parity, uint slot)
{
    LvApp s = lvAppNone();
    float alpha;
    float beta;
    float gamma;
    float pen;
    float3 nn;
    if (vvAnti(t, vh))
    {
        uint word;
        if (vvClip(t, gt, h, p, vh, r, alpha, beta, gamma, pen, nn, word) != 1u) return s;
    }
    else
    {
        float3 q = ssub3(p, t.p0);
        alpha = 0.0;
        beta = 0.0;
        float delta = 0.0;
        if (t.solvable)
        {
            alpha = sdot(t.ra, q);
            beta = sdot(t.rb, q);
            delta = sdot(t.rn, q);
        }
        gamma = nf(nf(1.0 - alpha) - beta);
        if (!(alpha >= 0.0 && beta >= 0.0 && gamma >= 0.0 && abs(delta) <= r)) return s;
        nn = t.n;
        if (vvVote(t, h, vh, delta))
        {
            nn = -t.n;
            delta = -delta;
        }
        pen = nf(r - delta);
    }
    float4 P = gNodes[h * 3u];
    float4 V = gNodes[h * 3u + 1u];
    float4 P0 = gNodes[t.tn.x * 3u];
    float4 P1 = gNodes[t.tn.y * 3u];
    float4 P2 = gNodes[t.tn.z * 3u];
    float3 vt = sadd3(sadd3(sscale(gNodes[t.tn.y * 3u + 1u].xyz, alpha), sscale(gNodes[t.tn.z * 3u + 1u].xyz, beta)),
                      sscale(gNodes[t.tn.x * 3u + 1u].xyz, gamma));
    float3 v = ssub3(V.xyz, vt);
    float imh = vvImmovable(h) ? 0.0 : sdiv(vvSplitK(vvSplitPoint(slot, h)), P.w);
    float i1 = (alpha > 0.0 && !vvImmovable(t.tn.y)) ? smul(smul(alpha, alpha), sdiv(vvSplitK(vvSplitTri(t.tn.y)), P1.w)) : 0.0;
    float i2 = (beta > 0.0 && !vvImmovable(t.tn.z)) ? smul(smul(beta, beta), sdiv(vvSplitK(vvSplitTri(t.tn.z)), P2.w)) : 0.0;
    float i0 = (gamma > 0.0 && !vvImmovable(t.tn.x)) ? smul(smul(gamma, gamma), sdiv(vvSplitK(vvSplitTri(t.tn.x)), P0.w)) : 0.0;
    float inv = nf(imh + nf(nf(i1 + i2) + i0));
    float m = inv > 0.0 ? sdiv(1.0, inv) : 0.0;
    float3 at = sadd3(sadd3(vvAccel(gBeams[gP.vvSnap + t.tn.y].xyz, t.tn.y, P1.w, alpha),
                            vvAccel(gBeams[gP.vvSnap + t.tn.z].xyz, t.tn.z, P2.w, beta)),
                      vvAccel(gBeams[gP.vvSnap + t.tn.x].xyz, t.tn.x, P0.w, gamma));
    float3 fh = sscale(ssub3(vvAccel(gBeams[gP.vvSnap + h].xyz, h, P.w, 1.0), at), m);
    Surface surf = contactSurfaceV(vh, gStatic[gP.nodeInfoBase + t.tn.x].w);
    float budget;
    float3 f = contactResponse(fh, v, m, nn, surf, pen, V.w, budget);
    s.hit = true;
    s.alpha = alpha;
    s.beta = beta;
    s.gamma = gamma;
    s.f = f;
    s.log = surf.dissipative == 0u;
    if (surf.dissipative != 0u && any(f != float3(0.0, 0.0, 0.0)))
    {
        float delta = shiftDepth(pen, budget, sdot(fh, nn));
        if (delta > 0.0)
        {
            float q = smul(delta, m);
            float im1 = vvImmovable(t.tn.y) ? 0.0 : sdiv(vvSplitK(vvSplitTri(t.tn.y)), P1.w);
            float im2 = vvImmovable(t.tn.z) ? 0.0 : sdiv(vvSplitK(vvSplitTri(t.tn.z)), P2.w);
            float im0 = vvImmovable(t.tn.x) ? 0.0 : sdiv(vvSplitK(vvSplitTri(t.tn.x)), P0.w);
            s.shift = true;
            s.sh = sscale(nn, smul(q, imh));
            s.s1 = sscale(nn, -smul(alpha, smul(q, im1)));
            s.s2 = sscale(nn, -smul(beta, smul(q, im2)));
            s.s0 = sscale(nn, -smul(gamma, smul(q, im0)));
        }
    }
    return s;
}

// vvTry's adds of a hit worked out by lvTryStage.
void lvTryAdds(LvApp s, uint h, uint4 tn)
{
    if (!s.hit) return;
    if (s.shift)
    {
        shiftAdd(h, s.sh);
        if (s.alpha > 0.0) shiftAdd(tn.y, s.s1);
        if (s.beta > 0.0) shiftAdd(tn.z, s.s2);
        if (s.gamma > 0.0) shiftAdd(tn.x, s.s0);
    }
    accAdd(h, s.f);
    accAdd(tn.y, -sscale(s.f, s.alpha));
    accAdd(tn.z, -sscale(s.f, s.beta));
    accAdd(tn.x, -sscale(s.f, s.gamma));
    if (!s.log) return;
    cfAdd(h, s.f);
    cfAdd(tn.y, sscale(s.f, s.alpha));
    cfAdd(tn.z, sscale(s.f, s.beta));
    cfAdd(tn.x, sscale(s.f, s.gamma));
}

// A hit's node as the residual phases read it (vvResAcc): what does not change within
// the levels (immovable, its beams' sum, its mass, its slide slot, the force log's flag),
// taken once; its accumulators read at each use.
struct LvNode
{
    bool still;
    float3 bs;
    float w;
    uint slot1;
    bool cf;
};

LvNode lvNode(uint x, uint vx, uint parity)
{
    LvNode n;
    uint4 info = gStatic[gP.nodeInfoBase + x];
    n.still = !vvImmovable(x);
    n.bs = vvBeamSumOf(x, vx, parity);
    n.w = gNodes[x * 3u].w;
#ifdef EB_AERO
    n.slot1 = info.x >> NODE_SLOT_SHIFT;
#else
    n.slot1 = 0u;
#endif
    n.cf = gP.cfAcc != 0u && (gStatic[info.w * 4u + 3u].x & FLAG_CFORCE) != 0u;
    return n;
}

// vvResAcc of a node taken by lvNode.
float3 lvAcc(LvNode n, uint x, bool withB)
{
    if (!n.still) return float3(0.0, 0.0, 0.0);
    int3 a = int3(gAcc[x * 3u].load(), gAcc[x * 3u + 1u].load(), gAcc[x * 3u + 2u].load());
    if (withB)
    {
        uint at = resAt(x);
        a += int3(gAcc[at + 1u].load(), gAcc[at + 2u].load(), gAcc[at + 3u].load());
    }
    float3 c = sadd3(n.bs, float3(float(a.x), float(a.y), float(a.z)) * (1.0 / FIXED));
#ifdef EB_AERO
    if (n.slot1 != 0u) c = sadd3(c, gBeams[gP.slideAcc + min(n.slot1 - 1u, max(gP.slotTotal, 1u) - 1u)].xyz);
#endif
    return sdiv3(c, n.w);
}

// A staged hit's residual phases' values that do not change within the levels: its four
// nodes (h, then the triangle's n1, n2, n0), vvResOf's inverse mass and vvGuardOf's.
struct LvRes
{
    LvNode nh;
    LvNode n1;
    LvNode n2;
    LvNode n0;
    float inv;
    float guardInv;
};

LvRes lvResStage(uint va, uint vh, uint h, uint4 tn, float alpha, float beta, float gamma, uint parity, uint slot)
{
    LvRes s;
    s.nh = lvNode(h, vh, parity);
    s.n1 = lvNode(tn.y, va, parity);
    s.n2 = lvNode(tn.z, va, parity);
    s.n0 = lvNode(tn.x, va, parity);
    // (vvResOf's.)
    float imh = vvImmovable(h) ? 0.0 : sdiv(vvSplitK(vvSplitPoint(slot, h)), gNodes[h * 3u].w);
    float i1 = (alpha > 0.0 && !vvImmovable(tn.y)) ? smul(smul(alpha, alpha), sdiv(vvSplitK(vvSplitTri(tn.y)), gNodes[tn.y * 3u].w)) : 0.0;
    float i2 = (beta > 0.0 && !vvImmovable(tn.z)) ? smul(smul(beta, beta), sdiv(vvSplitK(vvSplitTri(tn.z)), gNodes[tn.z * 3u].w)) : 0.0;
    float i0 = (gamma > 0.0 && !vvImmovable(tn.x)) ? smul(smul(gamma, gamma), sdiv(vvSplitK(vvSplitTri(tn.x)), gNodes[tn.x * 3u].w)) : 0.0;
    s.inv = nf(imh + nf(nf(i1 + i2) + i0));
    // (vvGuardOf's.)
    s.guardInv = nf(ownInvMass(h)
                    + nf(nf(selfTerm(alpha, ownInvMass(tn.y)) + selfTerm(beta, ownInvMass(tn.z))) + selfTerm(gamma, ownInvMass(tn.x))));
    return s;
}

// vvResOf with the staged values.
float lvResOf(LvRes s, uint h, uint4 tn, float alpha, float beta, float gamma, float3 nn, float3 v)
{
    float3 at = sadd3(sadd3(sscale(lvAcc(s.n1, tn.y, false), alpha), sscale(lvAcc(s.n2, tn.z, false), beta)),
                      sscale(lvAcc(s.n0, tn.x, false), gamma));
    float an = sdot(ssub3(lvAcc(s.nh, h, false), at), nn);
    float vn = sdot(v, nn);
    if (!(vn < 0.0 && nf(smul(an, STEP) + vn) < 0.0)) return 0.0;
    if (!(s.inv > 0.0)) return 0.0;
    float m = sdiv(1.0, s.inv);
    float r = nf(-smul(an, m) - sdiv(smul(vn, m), STEP));
    return r > 0.0 ? r : 0.0;
}

// vvGuardOf with the staged values.
bool lvGuardOf(LvRes s, uint h, uint4 tn, float alpha, float beta, float gamma, float3 v, float3 t, out float3 g)
{
    g = float3(0.0, 0.0, 0.0);
    if (all(t == float3(0.0, 0.0, 0.0))) return false;
    float3 a = ssub3(lvAcc(s.nh, h, true),
                     sadd3(sadd3(sscale(lvAcc(s.n1, tn.y, true), alpha), sscale(lvAcc(s.n2, tn.z, true), beta)),
                           sscale(lvAcc(s.n0, tn.x, true), gamma)));
    float inv = s.guardInv;
    float3 rest = ssub3(a, sscale(t, inv));
    float aa = sdot(t, sadd3(sadd3(v, v), sscale(rest, STEP)));
    float bb = smul(smul(STEP, sdot(t, t)), inv);
    if (!(nf(aa + bb) > 0.0 && bb > 0.0)) return false;
    float k = aa < 0.0 ? min(sdiv(-aa, bb), 1.0) : 0.0;
    g = sscale(t, -nf(1.0 - k));
    return true;
}

// resFinal with the force log's flags staged.
void lvResFinal(LvRes s, uint h, uint4 tn, float alpha, float beta, float gamma, float3 f1, float3 total)
{
    uint4 n4 = uint4(h, tn.y, tn.z, tn.x);
    for (uint role = 1u; role <= 4u; role++)
    {
        uint x = role == 1u ? n4.x : (role == 2u ? n4.y : (role == 3u ? n4.z : n4.w));
        bool cf = role == 1u ? s.nh.cf : (role == 2u ? s.n1.cf : (role == 3u ? s.n2.cf : s.n0.cf));
        float3 st = hitShare(total, role, alpha, beta, gamma);
        int3 d = toFixed3(st) - toFixed3(hitShare(f1, role, alpha, beta, gamma));
        uint at = resAt(x);
        if (d.x != 0) gAcc[at + 4u].add(d.x);
        if (d.y != 0) gAcc[at + 5u].add(d.y);
        if (d.z != 0) gAcc[at + 6u].add(d.z);
        if (cf) gAcc[gP.cfAcc + 3u * x].add(toFixed(ssqrt(sdot(st, st))));
    }
}

// fleetLevelsLat with each hit worked out once (see above). Every lane of the group's
// workgroup; more hits than lanes: fleetLevelsLat's levels, in this function (`lat`). 1 (and
// nothing done) when a hit list is past its room: the caller then runs fleetLevelsAny, at one
// call site (the compilers inline every call: a call at each fallback was a copy of
// fleetLevelsAny each, half the levels kernel); with `scan`, 2 (nothing done) when a member
// lists more than FL_SCAN_MOST hits: the caller then runs fleetGroupLevels (the check the
// callers made before, here so that it shares the setup's phases); 0 when done. Uniform.
// The setup takes five barriers (it was 25, and lane 0 walked the members four times, a
// chain of dependent loads each: the members' open counts, their hits, the hits' prefix
// and the highest level). A lane a member reads the member's words once: the open counts'
// sum, the longest list and the over-room test as integer atomics in the workgroup (the
// same sum, maximum and test in any order), the owner's place in the list of owners with
// hits and its hit count; lane 0 then takes the prefix of the counts from workgroup memory
// and packs the uniform answers into one word. The level rule and its order are unchanged;
// the highest level is lane 0's count of levels (`used`, at least 1), not a second walk.
uint fleetLevelsOnceTry(uint k, uint off, uint parity, uint lane, uint tag, bool scan)
{
    // (gsCount 0: owners with hits, 1: open counts' sum, 2: longest list, 3: over room.)
    if (lane == 0u)
    {
        gsCount[0].store(0u);
        gsCount[1].store(0u);
        gsCount[2].store(0u);
        gsCount[3].store(0u);
        gsUniformOpen = 0u;
    }
    sync();
    for (uint m = lane, mStop = EB_END(432, m, k, LANES); m < mStop; m += LANES)
    {
        uint v = vvMember(off, m);
        uint own = flOwn(v);
        uint offered = uint(gAcc[own + FL_OFFERED].load());
        gsCount[1].add(offered + uint(gAcc[own + FL_RESET].load()) + uint(gAcc[own + FL_FIX].load()));
        uint n = flHits(v);
        gsCount[2].max(n);
        uint j1 = 0u;
        if (n != 0u)
        {
            uint j = gsCount[0].add(1u);
            gsOff[j] = m;
            // (Its count, for lane 0's prefix: gsOff[LAT_PRE + j] once it is taken.)
            gsOff[LAT_PRE + 1u + j] = n;
            if (n > 2u * offered) gsCount[3].max(1u);
            j1 = j + 1u;
        }
        // (Its place among the owners with hits + 1, 0 without hits.)
        gsOff[LV_INV + m] = j1;
    }
    sync();
    uint H = gsCount[0].load();
    if (lane == 0u)
    {
        uint run = 0u;
        for (uint j = 0u, jStop = EB_END(434, j, H, 1u); j < jStop; j++)
        {
            uint n = gsOff[LAT_PRE + 1u + j];
            gsOff[LAT_PRE + j] = run;
            run += n;
        }
        gsOff[LAT_PRE + H] = run;
        uint f = gsCount[1].load() != 0u ? 1u : 0u;
        if (gsCount[3].load() != 0u) f |= 2u;
        if (gsCount[2].load() > FL_SCAN_MOST) f |= 4u;
        if (H != 0u) f |= 8u;
        if (run > LANES) f |= 16u;
        gsUniformLanes = f;
    }
    // Each owner with hits: its partners by member, then with itself (gsPart).
    for (uint j = lane, jStop = EB_END(437, j, H, LANES); j < jStop; j += LANES)
    {
        uint m = gsOff[j];
        uint v = vvMember(off, m);
        uint2 p = uint2(0u, 0u);
        uint e1 = gNext[flAdjFirst(v + 1u)];
        for (uint e = gNext[flAdjFirst(v)], eStop = EB_END(438, e, e1, 1u); e < eStop; e++)
        {
            uint d = gNext[flAdjAt(e)];
            if ((gNext[flBitsAt(d)] & 5u) != 1u) continue;
            uint rk = gMisc[vvRec(flPartner(d), VV_MEMBER)].x;
            if (rk < 32u) p.x |= 1u << rk;
            else if (rk < 64u) p.y |= 1u << (rk - 32u);
        }
        gsPart[4u * j] = p.x;
        gsPart[4u * j + 1u] = p.y;
        gsPart[4u * j + 2u] = p.x | (m < 32u ? 1u << m : 0u);
        gsPart[4u * j + 3u] = p.y | (m >= 32u ? 1u << (m - 32u) : 0u);
    }
    sync();
    uint f = gsUniformLanes;
    // A substep with no hit in the group (no owner with hits; uniform: f is lane 0's word)
    // ends here, with what the rest would write that is kept: each member's level word 0
    // when an owner is open (the level loop's, and fleetLevelsAny's with no hits), each
    // owner's end and the fleet-wide counts' zero. Everything else the rest does with no
    // hit is workgroup memory, this invocation's privates, or loops over no hit (the
    // snapshot, the application, the residual phases, the two-body counts); the first
    // level's throttle loop runs only without flPostOn, so that case keeps the rest.
    // Without an open owner the rest was fleetLevelsAny's, which with open 0 runs only the
    // same end. LV_FULL_PAD keeps the rest (measurement: --ab-switch levelsempty).
    if ((f & 8u) == 0u && flPostOn() && (gP.beamOrderPad0 & LV_FULL_PAD) == 0u)
    {
        for (uint m = lane, mStop = EB_END(1461, m, (f & 1u) != 0u ? k : 0u, LANES); m < mStop; m += LANES)
            gNext[flLevelAt(vvMember(off, m))] = 0u;
        for (uint m = lane, mStop = EB_END(1462, m, k, LANES); m < mStop; m += LANES) flOwnerEnd(vvMember(off, m));
        flArgsZero(lane);
        return 0u;
    }
    if (scan && (f & 4u) != 0u) return 2u;  // (the caller runs fleetGroupLevels)
    if ((f & 1u) == 0u) return 1u;  // (the caller runs fleetLevelsAny)
    if ((f & 2u) != 0u || (gP.ablate & (65536u | 32768u | 16384u | 262144u)) != 0u)
    {
        return 1u;  // (the caller runs fleetLevelsAny)
    }
    uint T = gsOff[LAT_PRE + H];
    // More hits than lanes (a lane with a second hit): fleetLevelsLatTry's levels, here
    // (`lat`): the same list, snapshot, rounds, ordered application and residual phases,
    // nothing worked out ahead. Both ways share one vvApplyOrdered call site (the
    // compilers inline every call: as a call of fleetLevelsLatTry it was a copy of its own
    // levels, and the lane's ordered application here another; kernel-compile-time.md).
    bool lat = (f & 16u) != 0u;
    gFl = 2u;
    gFlOff = off;
    gVvTag = 0u;
    // The snapshot: a lane a node of a listed hit (fleetLevelsLat's).
    if (gP.vvSplit != 0u)
    {
        for (uint x = lane, xStop = EB_END(435, x, 4u * T, LANES); x < xStop; x += LANES)
        {
            uint g = x >> 2u;
            uint j = latOwner(H, g);
            uint base = vvHitSmall(0u, 0u, gsOff[j], 0u);
            uint i = g - gsOff[LAT_PRE + j];
            uint4 tn = gStatic[gP.triBase + gNext[base + 2u * i]];
            uint h = gNext[base + 2u * i + 1u];
            uint which = x & 3u;
            // (One call site for the node: the compilers inline every call.)
            vvSnapNode(which == 3u ? h : (which == 0u ? tn.x : (which == 1u ? tn.y : tn.z)),
                       which == 3u ? gStatic[gP.nodeInfoBase + h].w : tn.w, parity, tag);
        }
    }
    // The owners' levels in one pass (contact-order-options.md): fleetLevelsAny's rule (an
    // owner's level is 1 + the highest level of an earlier owner whose touched vehicles meet
    // its own), found by lane 0 over the owners in member order, each level's touched
    // vehicles kept as their union (two words: at most 64 members). An owner meets a level's
    // union exactly when it meets one of that level's owners, so these are the levels the
    // relaxation rounds settled on (a round a barrier pair and every owner against every
    // other, as many as the longest chain plus one): the same order, the same results.
    // Beside the snapshot, which reads no level: a member without hits level 0 (its lane),
    // an owner with hits its level (lane 0); the highest level is lane 0's `used`.
    for (uint m = lane, mStop = EB_END(436, m, k, LANES); m < mStop; m += LANES)
    {
        if (gsOff[LV_INV + m] == 0u) gNext[flLevelAt(vvMember(off, m))] = 0u;
    }
    uint used = 0u;
    if (lane == 0u && (f & 8u) != 0u)
    {
        for (uint m = 0u, mStop = EB_END(1101, m, k, 1u); m < mStop; m++)
        {
            uint j1 = gsOff[LV_INV + m];
            if (j1 == 0u) continue;
            uint sx = gsPart[4u * (j1 - 1u) + 2u];
            uint sy = gsPart[4u * (j1 - 1u) + 3u];
            uint c = 0u;
            for (uint u = 0u, uStop = EB_END(1102, u, used, 1u); u < uStop; u++)
            {
                if ((gsOff[LV_UNION + 2u * u] & sx) != 0u || (gsOff[LV_UNION + 2u * u + 1u] & sy) != 0u) c = u + 1u;
            }
            if (c == used)
            {
                gsOff[LV_UNION + 2u * c] = 0u;
                gsOff[LV_UNION + 2u * c + 1u] = 0u;
                used++;
            }
            gsOff[LV_UNION + 2u * c] |= sx;
            gsOff[LV_UNION + 2u * c + 1u] |= sy;
            gNext[flLevelAt(vvMember(off, m))] = c + 1u;
        }
    }
    // (A barrier whether or not there is a snapshot: lane 0 writes gsUniformLanes next.)
    sync();
    if (gP.vvSplit != 0u) gVvTag = tag;
    bool res = gP.vvSplit != 0u && gP.selfSplit != 0u;
    // The lane's hit, found once and worked out once (not with `lat`). With the residual
    // phases and at most half a workgroup of hits (`two lanes`), a hit's two stagings, each
    // the same leaf calls on the same words, run side by side on two lanes in different
    // halves of the workgroup (so in different SIMD groups, not one diverged group): its
    // owner-frame application (lane x: lvTryStage, then lvTryAdds) and its World-frame
    // residual staging (lane LANES / 2 + x: vvStagedHit, lvResStage, then the residual
    // phases and the merge). The barrier after the staging orders both before every reader,
    // as one lane's did; which thread runs a call does not change its floats or the
    // atomics' sums. LV_ONE_LANE_PAD keeps one lane a hit (measurement).
    uint HALF = LANES / 2u;
    bool twoLanes = !lat && res && T <= HALF && (gP.beamOrderPad0 & LV_ONE_LANE_PAD) == 0u;
    bool doOwner = !lat && lane < T;
    bool doWorld = twoLanes ? lane >= HALF && lane < HALF + T : doOwner;
    bool mine = doOwner || doWorld;
    // (The lane's hit: its own index, or, a World lane, the hit HALF before it.)
    uint xi = doOwner ? lane : lane - HALF;
    uint a = 0u;
    uint va = 0u;
    uint base = 0u;
    uint i = 0u;
    uint n = 0u;
    uint gt = 0u;
    uint h = 0u;
    uint vh = 0u;
    uint4 tn = uint4(0u, 0u, 0u, 0u);
    float r = 0.0;
    bool two = false;
    LvApp app = lvAppNone();
    LatKept kept;
    LvRes rs;
    kept.staged = false;
    kept.alpha = 0.0;
    kept.beta = 0.0;
    kept.gamma = 0.0;
    kept.nn = float3(0.0, 0.0, 0.0);
    kept.v = float3(0.0, 0.0, 0.0);
    kept.f1 = float3(0.0, 0.0, 0.0);
    if (mine)
    {
        uint j = latOwner(H, xi);
        a = gsOff[j];
        va = vvMember(off, a);
        base = vvHitSmall(0u, 0u, a, 0u);
        i = xi - gsOff[LAT_PRE + j];
        n = flHits(va);
        r = asfloat(gStatic[va * 4u + 3u].z);
        gt = gNext[base + 2u * i];
        h = gNext[base + 2u * i + 1u];
        vh = gStatic[gP.nodeInfoBase + h].w;
        tn = gStatic[gP.triBase + gt];
        two = vvTwoBody(gStatic[gP.nodeInfoBase + tn.x].w, vh);
        // (vvApplyOrdered's coordinates: the owner's.)
        if (two && doOwner) app = lvTryStage(vvTriangle(gt, vvRel(va, va), r), gt, h, nf3(vvRel(vh, va) + gNodes[h * 3u].xyz), vh, r, parity, a);
        // (The residual phases' coordinates: the World's, as latResidual takes them.)
        if (res && doWorld)
        {
            VvTri t = vvTriangle(gt, asfloat(gMisc[va].xyz), r);
            float alpha;
            float beta;
            float gamma;
            float3 nn;
            float3 v;
            float3 f1;
            bool staged = vvStagedHit(t, gt, h, nf3(asfloat(gMisc[vh].xyz) + gNodes[h * 3u].xyz), vh, r, parity, a, alpha,
                                      beta, gamma, nn, v, f1);
            kept.staged = staged;
            kept.alpha = alpha;
            kept.beta = beta;
            kept.gamma = gamma;
            kept.nn = nn;
            kept.v = v;
            kept.f1 = f1;
            if (staged) rs = lvResStage(va, vh, h, tn, alpha, beta, gamma, parity, a);
        }
    }
    // Every hit two-body: a level's merge beside the next level's application (gsUniformOpen,
    // cleared at the start). The highest level, 1 without owners with hits (lane 0).
    if (mine && !two) gsUniformOpen = 1u;
    if (lane == 0u) gsUniformLanes = max(used, 1u);
    sync();
    uint notTwo = gsUniformOpen;
    uint top = gsUniformLanes;
    bool fuse = res && notTwo == 0u && !lat;
    uint lv = mine ? gNext[flLevelAt(va)] : 0u;
    // The phases' values of the lane's hit at its level.
    float rr = 0.0;
    for (uint l = 1u, lGuard = 0u; l <= top; l++)
    {
        EB_PASS_UNIFORM(442, lGuard, EB_MAX_MEMBERS + 1u);
        if (l == 1u && !flPostOn())
        {
            for (uint ta = 0u, taStop = EB_END(443, ta, k, 1u); ta < taStop; ta++)
            {
                uint vt = vvMember(off, ta);
                uint own = flOwn(vt);
                uint triOff = gStatic[vt * 4u + 1u].x;
                uint listed = uint(gAcc[own + FL_LISTED].load());
                bool fix = gAcc[own + FL_FIX].load() != 0;
                for (uint li = lane, liStop = EB_END(444, li, listed, LANES); li < liStop; li += LANES)
                {
                    uint lt = triOff + gNext[vvTestedAt(triOff + li)];
                    vvThrottleEnd(lt);
                    if (fix) gMisc[gP.vvTri + lt].x = 0u;
                }
            }
        }
        // The level before's merge (every hit two-body), beside this level's application.
        if (fuse && mine && kept.staged && lv + 1u == l) resMerge(h, tn.x, tn.y, tn.z);
        if (doOwner && lv == l && two) lvTryAdds(app, h, tn);
        // The ordered application (one call site): the lane's hit when it is not two-body;
        // with `lat` every hit of the level, a lane each (fleetLevelsLatTry's loop). Without
        // `lat` x is the lane (T at most LANES) and its hit the lane's.
        for (uint x = lane, xStop = EB_END(1030, x, T, LANES); x < xStop; x += LANES)
        {
            if (!lat && two) continue;
            uint j = latOwner(H, x);
            uint ax = gsOff[j];
            uint vx = vvMember(off, ax);
            if (gNext[flLevelAt(vx)] != l) continue;
            uint nx = flHits(vx);
            vvApplyOrdered(vx, vvHitSmall(0u, 0u, ax, 0u), nx, asfloat(gStatic[vx * 4u + 3u].z), parity, x - gsOff[LAT_PRE + j], nx, ax);
        }
        sync();
        if (res && lat)
        {
            // (fleetLevelsLatTry's residual phases, a lane a hit, staged in phase 0.)
            LatKept held;
            held.staged = false;
            held.alpha = 0.0;
            held.beta = 0.0;
            held.gamma = 0.0;
            held.nn = float3(0.0, 0.0, 0.0);
            held.v = float3(0.0, 0.0, 0.0);
            held.f1 = float3(0.0, 0.0, 0.0);
            for (uint ph = 0u; ph < 3u; ph++)
            {
                for (uint x = lane, xStop = EB_END(1031, x, T, LANES); x < xStop; x += LANES)
                {
                    uint j = latOwner(H, x);
                    uint ax = gsOff[j];
                    uint vx = vvMember(off, ax);
                    if (gNext[flLevelAt(vx)] != l) continue;
                    // (The lane's first hit is the one it keeps: x == lane.)
                    bool own = x == lane;
                    LatKept use = held;
                    latResidual(vx, vvHitSmall(0u, 0u, ax, 0u), x - gsOff[LAT_PRE + j], asfloat(gStatic[vx * 4u + 3u].z), parity, ax, ph,
                                own && ph != 0u, own, use);
                    if (own) held = use;
                }
                sync();
            }
        }
        else if (res)
        {
            if (mine && lv == l && kept.staged)
            {
                rr = lvResOf(rs, h, tn, kept.alpha, kept.beta, kept.gamma, kept.nn, kept.v);
                if (rr > 0.0) resStage(h, tn.x, tn.y, tn.z, kept.alpha, kept.beta, kept.gamma, sscale(kept.nn, rr));
            }
            sync();
            if (mine && lv == l && kept.staged)
            {
                float3 total = kept.f1;
                if (rr > 0.0) total = sadd3(total, sscale(kept.nn, rr));
                float3 g;
                if (lvGuardOf(rs, h, tn, kept.alpha, kept.beta, kept.gamma, kept.v, total, g)) total = sadd3(total, g);
                lvResFinal(rs, h, tn, kept.alpha, kept.beta, kept.gamma, kept.f1, total);
            }
            sync();
            if (!fuse)
            {
                if (mine && lv == l && kept.staged) resMerge(h, tn.x, tn.y, tn.z);
                sync();
            }
        }
    }
    // The last level's merge.
    if (fuse)
    {
        if (mine && kept.staged && lv == top) resMerge(h, tn.x, tn.y, tn.z);
        sync();
    }
    // The two-body counts the hits wrote, once all levels are applied (fleetLevelsLatTry's
    // loop; without `lat` x is the lane and its hit the lane's).
    if (gP.vvSplit != 0u)
    {
        for (uint x = lane, xStop = EB_END(1032, x, T, LANES); x < xStop; x += LANES)
        {
            uint j = latOwner(H, x);
            uint ax = gsOff[j];
            uint bx = vvHitSmall(0u, 0u, ax, 0u);
            uint ix = x - gsOff[LAT_PRE + j];
            uint4 tx = gStatic[gP.triBase + gNext[bx + 2u * ix]];
            gAcc[vvSplitTri(tx.x)].store(0);
            gAcc[vvSplitTri(tx.y)].store(0);
            gAcc[vvSplitTri(tx.z)].store(0);
            gAcc[vvSplitPoint(ax, gNext[bx + 2u * ix + 1u])].store(0);
        }
    }
    gVvTag = 0u;
    gFl = 0u;
    sync();
    for (uint m = lane, mStop = EB_END(445, m, k, LANES); m < mStop; m += LANES) flOwnerEnd(vvMember(off, m));
    flArgsZero(lane);
    return 0u;
}
