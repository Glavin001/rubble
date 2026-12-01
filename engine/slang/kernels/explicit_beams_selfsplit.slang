// --- Self-collision's listed pairs across workgroups (EB_SELF_SPLIT) ---
// engine/docs/measurements/selfcol-design.md. A solo frame a step a dispatch
// (EB_SOLO_STEP, the pair list's state saved between steps), cut at its self-collision
// tests: the step dispatch (explicit_beams_self_step, a workgroup a vehicle) runs step
// s - 1's rest (selfApply of its hits, the slides, the closing barrier) and step s up to
// its tests: the grid, the list's decision and build, the volatile triangles' tests and,
// past the list's room, the walk with its tests (all as pairReuseTests runs them); then
// the pairs dispatch (explicit_beams_self_pairs) tests every vehicle's listed pairs, a
// thread a pair over the whole GPU (pairReuseTest, as pairReuseTests' lanes test them).
// A last step dispatch (step = steps) runs the last step's rest and the frame's end.
// The same functions on the same state: tryContact's effects are order-free (fixed-point
// sums, clipRecord's storage atomics, idempotent flags) or ordered before use (selfApply
// applies the hit list in the specification's order), and every value the cut crosses
// is in storage: the hit flag (gsHit, soloStepSave; the pairs' hits from the hit count),
// the listed count, the hit list. So the results are the in-workgroup frame's bit for bit.
//
// gAcc in the vehicle's solo-step record (soloStepAt, a free word past REUSE_WORDS): the
// step's listed pairs for the pairs dispatch (0: none; written every step). The pairs
// dispatch's indirect arguments in their own buffer (bound by the step dispatch alone: a
// buffer cannot be storage and indirect in one dispatch), three slots of (x = the most
// chunks of SELF_PAIRS_WG pairs any vehicle listed, y = the vehicles, z = 1): step 0's (slot 2),
// then odd and even steps'. Step dispatch s clears step s + 1's slot (read last by pairs
// dispatch s - 1), the frame's last clears step 0's.
static const uint SELF_LISTED = REUSE_WORDS;
// The pairs and walk dispatches' workgroups: 64 threads (no barrier in either), so a
// list's threads spread over every core of the GPU (512-thread workgroups put ~10k
// pairs on ~20 cores, each core's threads a long dependent chain).
#define SELF_PAIRS_WG 64
#define SELF_WALK_WG 64
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<int>> gSelfArgs;
uint selfListedAt(uint v) { return soloStepAt(v) + SELF_LISTED; }
uint selfArgsAt(uint s) { return 3u * (s == 0u ? 2u : (s & 1u)); }
// The walk (a building step's list, from the walk dispatch): per vehicle the pairs it
// listed (a storage atomic, in place of gsPairCount) and whether it walks this step; its
// indirect arguments' slots after the pairs' (x = the most chunks of SELF_WALK_WG (triangle,
// share) threads, y = the vehicles, z = 1). A triangle's cells are spread over WALK_SUBS
// threads (its cells sub, sub + WALK_SUBS, ...: the list's order differs from the
// workgroup's walk, its pairs do not; nothing depends on the list's order).
static const uint SELF_WALK = REUSE_WORDS + 1u;
static const uint WALK_SUBS = 32u;
static const uint WALK_X = 1024u;
// selfListedAt on a building step: the pairs dispatch tests the walk's list (its count
// from the walk, at most TRI_PAIR_CAP; the walk tests the pairs past the room itself).
static const uint SELF_FROM_WALK = 0xFFFFFFFFu;
uint selfWalkAt(uint v) { return soloStepAt(v) + SELF_WALK; }
uint selfWalkArgsAt(uint s) { return 9u + selfArgsAt(s); }
// The walk's and pairs' dispatches' rows (y): the vehicles, or with vehicle sleep's
// awake-indexed dispatch the awake ones (row y's vehicle: selfSplitRow).
bool sleepListedOn();
uint sleepRows();
uint sleepRow(uint y);
uint selfSplitRows() { return sleepListedOn() ? sleepRows() : gP.vehicles; }
uint selfSplitRow(uint y) { return sleepListedOn() ? sleepRow(y) : y; }
// --- Self-collision's near list (EB_SELF_SPLIT; lossless; car-step-floor.md §7) ---
// explicit_plan::PERF_SELF_NEAR, carried in bit 28 of beamOrderPad0. A car's kept pair list
// (pairReuse*: every pair inside its triangle's box padded by the list's margin) holds about
// 6,800 pairs at rest, of which a few hundred lie within a few centimetres of their triangle;
// every step that reuses the list tested them all (the pairs dispatch). With the switch, the
// pairs dispatch of a building step also lists, at the end of the same storage, the pairs
// that could make a contact before the list is rebuilt (the near list), and the steps that
// reuse the list test only those while two conditions hold (selfNearDecide).
//
// Why that is exact. D is the contacter's distance to the closed triangle; x bounds h |Va - Vb|
// for any two tracked nodes this step (the contacters and the triangles' nodes; h = STEP):
// x = 2 h max |V - V0|, V0 the vehicle's first node's velocity. tryContact has an effect (a
// hit or a recorded side) only if:
//  * not held (selfClip's side 0), new: over the triangle within r of its plane, so D <= r
//    (without anti-clip, triangleHit: the same);
//  * not held, crossed: the plane's signed distances a step back (d0, of p - h V_h against the
//    triangle a step back) and now (delta) have opposite signs and the barycentric weights
//    interpolated at their zero lie on the triangle. With X that point carried onto today's
//    triangle, D <= |p - X| <= 2 |delta - d0| + h W, where |delta - d0| <= |n - n'| (E + D) + x,
//    |n - n'| <= (x E + x^2) / A and h W <= x (3 + 2 (D + 2x) / alt) (the old weights at most
//    1 + distance / altitude); E the sum of the edges, A the area, alt the smallest altitude.
//    So D <= a / (1 - b) =: J while x stays under the build's cap (selfNearKeep);
//  * held: a side recorded at the step before, which only a tested pair records.
// The near list holds every pair with D <= max(r, J) + 2 NEAR_SKIN + NEAR_EPS at the build (J
// with the triangle's edges, area and altitude widened by what NEAR_SKIN of motion can change,
// and x at the cap: twice the build step's, at least NEAR_XMIN), and every pair whose side is
// held at the build. While every tracked node has moved at most NEAR_SKIN since the build,
// apart from their common translation (half the length of the displacements' per-axis
// spread), D changes by at most 2 NEAR_SKIN, so a pair outside the list keeps
// D > max(r, J) + NEAR_EPS: no new or crossed contact; and no held side, since every pair with
// an effect at the step before was tested. The first step that breaks either condition tests
// the whole list again, and so does every later one until the next build (a pair the whole
// list's tests recorded a side for need not be near). NEAR_EPS covers the arithmetic. The
// pairs it does test run every test as before, and tryContact's effects do not depend on the
// pairs' order (selfApply orders the hits): the same results bit for bit.
//
// gAcc at soloStepAt(v): SELF_NEAR_COUNT the near list's pairs (the building step's pairs
// dispatch adds them), SELF_NEAR_CAP the build's cap on x (float bits; 0 no near list),
// SELF_NEAR_DONE 1 once that dispatch ran. gsCount past the buckets (kept between steps with
// the list's state): RU_NEAR_V the step's largest |V - V0| (bits), RU_NEAR_USE this step's
// decision, RU_NEAR_STATE 0 none, 1 built and not yet read, 2 usable; RU_NEAR_N its pairs,
// RU_NEAR_CAP the cap; RU_NEAR_ON, RU_NEAR_OFF the frame's steps on it and those that reused
// the kept list without it. The near list's pairs: (triangle, node) at
// triPairsAt(v) + 2 (CAP - 1 - k), after the kept list's pairs (both fit or it is not used).
bool selfNearOn() { return (gP.beamOrderPad0 & 0x10000000u) != 0u; }
static const uint SELF_NEAR_COUNT = REUSE_WORDS + 3u;
static const uint SELF_NEAR_CAP = REUSE_WORDS + 4u;
static const uint SELF_NEAR_DONE = REUSE_WORDS + 5u;
// The near list's triangles, a bit each (local index), from here to the vehicle's grid end
// (selfNearGeoSkip in explicit_beams_wide.slang reads them with these numbers).
static const uint SELF_NEAR_TRIS = REUSE_WORDS + 8u;
static const uint SELF_NEAR_TRI_MAX = (GRID_BUCKETS - REUSE_WORDS - 8u) * 32u;
static const uint RU_NEAR_V = 152u;
static const uint RU_NEAR_USE = 153u;
static const uint RU_NEAR_STATE = 154u;
static const uint RU_NEAR_N = 155u;
static const uint RU_NEAR_CAP = 156u;
static const uint RU_NEAR_ON = 157u;
static const uint RU_NEAR_OFF = 158u;
static const uint RU_NEAR_VB = 159u;
static const uint SELF_NEAR_FLAG = 0x40000000u;
static const float NEAR_SKIN = 0.005;
static const float NEAR_XMIN = 1.0e-4;
static const float NEAR_XMAX = 2.0e-3;
static const float NEAR_EPS = 2.0e-3;

float3 selfNearRef(uint nodeOff) { return selfNearOn() ? gNodes[nodeOff * 3u + 1u].xyz : float3(0.0, 0.0, 0.0); }
// x from a velocity key (with an allowance for the length's rounding); -1 unset (no
// tracking this step) or not finite.
float selfNearXOf(uint k)
{
    float x = 2.0 * STEP * asfloat(k - 1u) * 1.001;
    return k != 0u && x >= 0.0 && x < 1.0e30 ? x : -1.0;
}
float selfNearX() { return selfNearXOf(gsCount[GRID_BUCKETS + RU_NEAR_V].load()); }
// The lanes' tracked nodes' largest |V - V0| into key w, as its bits + 1 (a non-negative
// float's bits order as the float; 0 unset).
void selfNearKey(uint w, float dev)
{
    uint k = dev == dev && dev >= 0.0 ? asuint(dev) + 1u : 0x7F800001u;
    if (k > gsCount[GRID_BUCKETS + w].load()) gsCount[GRID_BUCKETS + w].max(k);
}
// pairReuseTrack's lanes.
void selfNearTrack(float dev)
{
    if (!selfNearOn()) return;
    selfNearKey(RU_NEAR_V, dev);
}

// Lane 0, pairReuseDecide's end (mode: 0 the walk, 1 build, 2 reuse; the displacement keys
// still set): this step's decision.
void selfNearDecide(uint v, uint mode)
{
    uint use = 0u;
    if (selfNearOn())
    {
        uint state = gsCount[GRID_BUCKETS + RU_NEAR_STATE].load();
        if (mode == 1u)
        {
            // (A build: selfSplitBuild takes its velocities, the pairs dispatch decides and
            // lists its near list.)
            gsCount[GRID_BUCKETS + RU_NEAR_VB].store(0u);
            uint st = soloStepAt(v);
            gAcc[st + SELF_NEAR_CAP].store(0);
            gAcc[st + SELF_NEAR_COUNT].store(0);
            gAcc[st + SELF_NEAR_DONE].store(0);
            state = 1u;
        }
        else if (mode == 2u && state == 1u)
        {
            // The first step after a build: its near list from storage.
            uint st = soloStepAt(v);
            uint cap = uint(gAcc[st + SELF_NEAR_CAP].load());
            state = gAcc[st + SELF_NEAR_DONE].load() == 1 && cap != 0u ? 2u : 0u;
            gsCount[GRID_BUCKETS + RU_NEAR_N].store(uint(gAcc[st + SELF_NEAR_COUNT].load()));
            gsCount[GRID_BUCKETS + RU_NEAR_CAP].store(cap);
        }
        else if (mode != 2u)
            state = 0u;
        if (mode == 2u && state == 2u)
        {
            float s = 0.0;
            bool ok = true;
            for (uint k = 0u; k < 3u; k++)
            {
                uint a = gsCount[GRID_BUCKETS + k].load();
                uint b = gsCount[GRID_BUCKETS + 3u + k].load();
                ok = ok && a != 0u && b != 0u && a < 0xFF800000u && b < 0xFF800000u;
                float d = pairReuseVal(a) + pairReuseVal(b);
                s += d * d;
            }
            float x = selfNearX();
            uint listed = min(gsCount[GRID_BUCKETS + RU_COUNT].load(), TRI_PAIR_CAP);
            ok = ok && 0.5 * sqrt(s) * 1.001 <= NEAR_SKIN && x >= 0.0
                && x <= asfloat(gsCount[GRID_BUCKETS + RU_NEAR_CAP].load())
                && gsCount[GRID_BUCKETS + RU_NEAR_N].load() <= TRI_PAIR_CAP - listed;
            use = ok ? 1u : 0u;
            if (!ok) state = 0u;
        }
        if (mode == 2u) gsCount[GRID_BUCKETS + (use != 0u ? RU_NEAR_ON : RU_NEAR_OFF)].add(1u);
        gsCount[GRID_BUCKETS + RU_NEAR_STATE].store(state);
        gsCount[GRID_BUCKETS + RU_NEAR_V].store(0u);
    }
    gsCount[GRID_BUCKETS + RU_NEAR_USE].store(use);
}

// selfSplitBuild's lanes (their tracked nodes' largest |V - V0|) then, after a barrier, lane 0: the
// build's near list allowed, its cap twice the step's x (uniform).
void selfNearBuild(uint v, uint lane, float dev, uint triCount)
{
    if (!selfNearOn()) return;
    // (No barrier here: selfSplitBuild's callers reach it in control flow Chrome cannot prove
    // uniform. The key reaches the pairs dispatch in the list's saved words.)
    selfNearKey(RU_NEAR_VB, dev);
    // (No triangle marked yet; the build's pairs dispatch marks the near list's.)
    uint words = min(triCount, SELF_NEAR_TRI_MAX) / 32u + 1u;
    for (uint k = lane, kStop = EB_END(1040, k, words, LANES); k < kStop; k += LANES)
        gAcc[soloStepAt(v) + SELF_NEAR_TRIS + k].store(0);
}

// The step's pairs for the pairs dispatch (lane 0, a step that reuses the list): the near
// list's count with SELF_NEAR_FLAG, or the kept list's.
uint selfNearListed(uint v, uint listed)
{
    if (gsCount[GRID_BUCKETS + RU_NEAR_USE].load() == 0u) return listed;
    return gsCount[GRID_BUCKETS + RU_NEAR_N].load() | SELF_NEAR_FLAG;
}

// Lane 0, the frame's end (pairReuseEnd): the frame's steps on the near list and without
// it into the vehicle's second statistics record (.y, .w; take_near_stats; .z
// selfNearHitStat's).
void selfNearEnd(uint v)
{
    if (!selfNearOn()) return;
    uint at = gP.pairBuild + gP.totalNodes + gP.vehicles + v;
    uint4 s = asuint(gBeams[at]);
    gBeams[at] = asfloat(uint4(s.x, s.y + gsCount[GRID_BUCKETS + RU_NEAR_ON].load(), s.z,
                               s.w + gsCount[GRID_BUCKETS + RU_NEAR_OFF].load()));
    gsCount[GRID_BUCKETS + RU_NEAR_ON].store(0u);
    gsCount[GRID_BUCKETS + RU_NEAR_OFF].store(0u);
}

// The distance from p to the closed triangle (a, b, c) (Ericson, Real-Time Collision
// Detection §5.1.5).
float selfNearDist(float3 p, float3 a, float3 b, float3 c)
{
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return length(ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return length(bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return length(p - (a + ab * (d1 / (d1 - d3))));
    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return length(cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return length(p - (a + ac * (d2 / (d2 - d6))));
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0)
        return length(p - (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))));
    float dn = 1.0 / (va + vb + vc);
    return length(p - (a + ab * (vb * dn) + ac * (vc * dn)));
}

// Whether pair (gt, h) of vehicle v goes on the near list (the building step's geometry, x at
// most `cap`; false only where the bound above shows no effect before the list is rebuilt).
bool selfNearKeep(uint gt, uint h, float r, float cap)
{
    uint4 tn = gStatic[gP.triBase + gt];
    if ((gStatic[tn.w * 4u + 3u].x & FLAG_ANTI_CLIP) != 0u
        && clipHeld(h, CLIP_SELF, gt - gStatic[tn.w * 4u + 1u].x) != 0.0)
        return true;
    float3 a = gNodes[tn.x * 3u].xyz;
    float3 b = gNodes[tn.y * 3u].xyz;
    float3 c = gNodes[tn.z * 3u].xyz;
    float3 p = gNodes[h * 3u].xyz;
    float l1 = length(b - a);
    float l2 = length(c - a);
    float l3 = length(c - b);
    float area = 0.5 * length(cross(b - a, c - a));
    // (E: the two shorter edges, those at the vertex between them, P0 of the bound.)
    float e = l1 + l2 + l3 - max(max(l1, l2), l3);
    float alt = 2.0 * area / max(max(l1, l2), l3);
    float S = NEAR_SKIN;
    float x = cap;
    float ep = e + 4.0 * S;
    float ap = area - S * e - 2.0 * S * S;
    float altp = alt - 2.0 * S - 2.0 * x;
    if (!(ap > 1.0e-5 && altp > 0.0)) return true;
    float q = x * ep + x * x;
    float aa = 2.0 * ep * q / ap + 5.0 * x + 4.0 * x * x / altp;
    float bb = 2.0 * q / ap + 2.0 * x / altp;
    if (!(bb < 0.5)) return true;
    float lim = max(r, aa / (1.0 - bb)) + 2.0 * S + NEAR_EPS + 1.0e-5 * (length(p) + e);
    return !(selfNearDist(p, a, b, c) > lim);
}

// The building step's pairs dispatch: listed pair i (`listed` the walk's) onto the near list
// when it may make a contact (its tests run as before, beside this).
void selfNearAdd(uint v, uint i, uint listed)
{
    if (!selfNearOn()) return;
    uint st = soloStepAt(v);
    // The build's cap on x: twice its x (its velocity key in the saved words), at least
    // NEAR_XMIN; none past NEAR_XMAX, with the pieces' volatile triangles (whose records the
    // step fills itself) or past the marks' room. Every thread the same; thread 0 keeps it.
    float x = selfNearXOf(uint(gAcc[st + RU_NEAR_VB].load()));
    float capF = max(2.0 * x, NEAR_XMIN);
    uint cap = x >= 0.0 && capF <= NEAR_XMAX && gStatic[v * 4u + 1u].y <= SELF_NEAR_TRI_MAX && !piecesOn(v) ? asuint(capF) : 0u;
    if (i == 0u)
    {
        gAcc[st + SELF_NEAR_CAP].store(int(cap));
        gAcc[st + SELF_NEAR_DONE].store(1);
    }
    if (i >= listed || cap == 0u) return;
    uint gt = gNext[triPairsAt(v) + 2u * i];
    uint h = gNext[triPairsAt(v) + 2u * i + 1u];
    if (!selfNearKeep(gt, h, selfRangeOf(v, asfloat(gStatic[v * 4u + 3u].z)), asfloat(cap))) return;
    uint t = gt - gStatic[v * 4u + 1u].x;
    gAcc[st + SELF_NEAR_TRIS + t / 32u].or(int(1u << (t % 32u)));
    uint n = uint(gAcc[st + SELF_NEAR_COUNT].add(1));
    if (n < TRI_PAIR_CAP - listed)
    {
        uint at = triPairsAt(v) + 2u * (TRI_PAIR_CAP - 1u - n);
        gNext[at] = gt;
        gNext[at + 1u] = h;
    }
}

// The wide passes' list kernel, lane 0: its decision (pairReuseDecide, which returns `mode`)
// with bit 8: the list kernel fills the tested triangles' records after its barrier, every
// one's without PERF_WIDE_GEO on a grid step (the beams dispatch fills none), or with
// PERF_SELF_NEAR those the beams dispatch skipped (selfNearGeoSkip: the step before tested
// the near list, `before` its state then) when this step does not test it.
uint selfNearDecideWide(uint s, uint before, uint mode, uint grid, uint candCount)
{
    bool wideGeo = (gP.perfFlags & 2048u) != 0u; // (PERF_WIDE_GEO)
    bool all = !wideGeo && grid != 0u && candCount > 0u && gP.triGeo != 0u;
    bool near = selfNearOn() && s > 0u && wideGeo && before == 2u && gsCount[GRID_BUCKETS + RU_NEAR_USE].load() == 0u;
    return (mode << 1) | (all || near ? 8u : 0u);
}
uint selfNearState() { return gsCount[GRID_BUCKETS + RU_NEAR_STATE].load(); }
// Then (bit 8 of the uniform decision): those records, before anything reads them (the
// tested triangles in reverse, as the beam phase's lanes left them; one call site of
// triGeoFill in the list kernel).
void selfNearGeoFill(uint v, uint lane, uint triOff, uint triCount, uint parity, float3 origin, float r)
{
    bool all = (gP.perfFlags & 2048u) == 0u;
    uint listed = triCount <= TRI_LIST ? gsTestedCount[parity].load() : triCount;
    uint st = soloStepAt(v);
    for (uint q = LANES - 1u - lane, qStop = EB_END(103, q, listed, LANES); q < qStop; q += LANES)
    {
        uint t = triCount <= TRI_LIST ? gsTested[q] : q;
        if (all || (uint(gAcc[st + SELF_NEAR_TRIS + t / 32u].load()) & (1u << (t % 32u))) == 0u)
            triGeoFill(triOff + t, origin, r, parity);
    }
}

// pairReuseTests in the step dispatch (uniform): the listed pairs left to the pairs
// dispatch, everything else as pairReuseTests runs it.
// True (and nothing tested): the listed pairs are past the list's room, so the step walks
// the grid itself (the caller's triangleGrid loop, selfSplitTests's below): one call site
// of the walk where the member step has its own (the compilers inline every call).
// What the step does after: 1 walk the grid (the listed pairs past the list's room), 2 the
// pieces' tests (piecesBegin and its triangleCandidates loop, then on a building step
// piecesClearBuild): for a caller with one call site for the walk and the candidates.
uint selfSplitTestsHow(uint v, uint lane, uint mode)
{
    sync();
    // A building step (mode 1): the walk dispatch lists and tests the pairs
    // (selfSplitBuild); the volatile triangles here as pairReuseTests tests them. Its
    // count, the list's validity and statistics after the walk (selfSplitWalkEnd).
    bool build = mode == 1u;
    uint listed = gsCount[GRID_BUCKETS + RU_COUNT].load();
    if (!build && listed > TRI_PAIR_CAP) return 1u;
    if (!build && lane == 0u)
    {
        // (PERF_SELF_NEAR: the near list's pairs in their place, flagged.)
        uint word = selfNearListed(v, listed);
        gAcc[selfListedAt(v)].store(int(word));
        listed = word & ~SELF_NEAR_FLAG;
        uint at = selfArgsAt(gP.pad2);
        // (listed <= TRI_PAIR_CAP: at most TRI_PAIR_CAP / SELF_PAIRS_WG workgroups a vehicle.)
        gSelfArgs[at].max(int(min((listed + SELF_PAIRS_WG - 1u) / SELF_PAIRS_WG, (TRI_PAIR_CAP + SELF_PAIRS_WG - 1u) / SELF_PAIRS_WG)));
        gSelfArgs[at + 1u].store(int(selfSplitRows()));
        gSelfArgs[at + 2u].store(1);
    }
    return 2u;
}
bool selfSplitTestsOrWalk(uint v, uint lane, uint mode, uint triOff, uint triCount, float3 origin, float r, float cell,
                          uint candOff, uint candCount, uint beamOff, uint groupOff, uint groupCount, uint parity)
{
    if (selfSplitTestsHow(v, lane, mode) == 1u) return true;
    piecesTests(v, lane, triOff, origin, r, cell, candOff, candCount, beamOff, groupOff, groupCount, parity);
    if (mode == 1u && lane == 0u && gP.pieceBase != 0u) piecesClearBuild();
    return false;
}
void selfSplitTests(uint v, uint lane, uint mode, uint triOff, uint triCount, float3 origin, float r, float cell,
                    uint candOff, uint candCount, uint beamOff, uint groupOff, uint groupCount, uint parity)
{
    if (!selfSplitTestsOrWalk(v, lane, mode, triOff, triCount, origin, r, cell, candOff, candCount, beamOff, groupOff,
                              groupCount, parity))
        return;
    uint tested = triCount <= TRI_LIST ? gsTestedCount[parity].load() : triCount;
    for (uint p = lane, pStop = EB_END(477, p, tested * GRID_SUBS, LANES); p < pStop; p += LANES)
    {
        uint t = triCount <= TRI_LIST ? gsTested[p / GRID_SUBS] : p / GRID_SUBS;
        triangleGrid(triOff + t, p % GRID_SUBS, origin, r, cell, candOff, candCount, beamOff, groupOff, groupCount,
                     parity, 0u);
    }
}

// The next step dispatch's start (lane 0, the pair list's state loaded): a walk's list
// as pairReuseTests records a build's.
void selfSplitWalkEnd(uint v)
{
    if (gAcc[selfWalkAt(v) + 1u].load() == 0) return;
    uint listed = uint(gAcc[selfWalkAt(v)].load());
    gsCount[GRID_BUCKETS + RU_VALID].store(listed <= TRI_PAIR_CAP ? 1u : 0u);
    gsCount[GRID_BUCKETS + RU_COUNT].store(listed);
    gsCount[GRID_BUCKETS + RU_STATS].add(1u);
    gsCount[GRID_BUCKETS + RU_STATS + 2u].add(listed);
    gsCount[GRID_BUCKETS + RU_STATS + 3u].max(listed);
}

// pairReuseBuild in the step dispatch (uniform, after the grid's scan): every node's
// build record and (labels in use) the volatile triangles' list and the contacters'
// separations, as pairReuseBuild / piecesBuild; the triangles' pairs are the walk
// dispatch's (the grid's offsets to storage for it, its arguments).
void selfSplitBuild(uint v, uint lane, uint triOff, uint triCount, uint nodeOff, uint nodeCount, float3 origin,
                    float r, float cell, uint candOff, uint candCount, uint parity)
{
    uint offBase = gP.gridOffBase + v * (GRID_BUCKETS + 1u);
    for (uint b = lane, bStop = EB_END(478, b, GRID_BUCKETS + 1u, LANES); b < bStop; b += LANES) gNext[offBase + b] = gsOff[b];
    if (lane == 0u)
    {
        gAcc[selfWalkAt(v)].store(0);
        gAcc[selfWalkAt(v) + 1u].store(1);
        uint at = selfWalkArgsAt(gP.pad2);
        // (At most WALK_X workgroups: past them each thread takes every WALK_X · SELF_WALK_WG-th.)
        gSelfArgs[at].max(int(min((triCount * WALK_SUBS + SELF_WALK_WG - 1u) / SELF_WALK_WG, WALK_X)));
        gSelfArgs[at + 1u].store(int(selfSplitRows()));
        gSelfArgs[at + 2u].store(1);
        // The walk's list is tested by the pairs dispatch after it (its count unknown
        // here: the list's room, threads past the count return at once).
        gAcc[selfListedAt(v)].store(int(SELF_FROM_WALK));
        uint pa = selfArgsAt(gP.pad2);
        gSelfArgs[pa].max(int((TRI_PAIR_CAP + SELF_PAIRS_WG - 1u) / SELF_PAIRS_WG));
        gSelfArgs[pa + 1u].store(int(selfSplitRows()));
        gSelfArgs[pa + 2u].store(1);
    }
    bool anti = (gStatic[v * 4u + 3u].x & FLAG_ANTI_CLIP) != 0u;
    if (piecesOn(v))
    {
        // piecesBuild without its triangles' lists.
        float margin = asfloat(gP.pairReuse);
        for (uint p = lane, pStop = EB_END(479, p, triCount * LIST_SUBS, LANES); p < pStop; p += LANES)
        {
            uint t = triOff + p / LIST_SUBS;
            if (!pieceVolatile(t)) continue;
            bool gone = ((gMisc[gP.vehicles + t].z & TRI_BREAKABLE) != 0u && triangleDead(t))
                || (gP.retireBase != 0u && pieceTriRetired(t));
            if (p % LIST_SUBS == 0u && !gone) gNext[pieceVolAt(triOff + gsCount[GRID_BUCKETS + RU_VOL].add(1u))] = t;
        }
        float vall = gsCount[GRID_BUCKETS + RU_VALL].load() != 0u ? pieceKey(RU_VALL) : 3.4e38;
        float pb = anti ? r + (vall + clipVmax(v, parity)) * STEP + CLIP_DEPTH : r;
        pb = pb + 1.0e-4 + 1.0e-5 * pb;
        for (uint c = lane, cStop = EB_END(480, c, candCount, LANES); c < cStop; c += LANES)
        {
            uint h = gLists[candOff + c];
            uint g = pieceLabel(h);
            float3 p = gNodes[h * 3u].xyz;
            for (uint a = 0u; a < PIECE_LOOSE; a++)
            {
                if (a == g) continue;
                float s = pieceGap(p, a);
                s = s < 3.0e38 ? max(s - pb, margin) : 3.4e38;
                if (g == 0u)
                {
                    if (s < 3.0e38) pieceKeyMax(RU_S + a, -s);
                }
                else
                    gNext[pieceSigmaAt(h, a)] = asuint(s);
            }
        }
    }
    bool nearOn = selfNearOn();
    float3 vRef = selfNearRef(nodeOff);
    float vDev = 0.0;
    for (uint i = lane, iStop = EB_END(481, i, nodeCount, LANES); i < iStop; i += LANES)
    {
        float3 P = gNodes[(nodeOff + i) * 3u].xyz;
        float3 V = gNodes[(nodeOff + i) * 3u + 1u].xyz;
        gBeams[gP.pairBuild + nodeOff + i] = float4(P, ssqrt(sdot(V, V)));
        // (The tracked nodes', as pairReuseTrack's: the contacters and the triangles' nodes.)
        if (nearOn && (gStatic[gP.nodeInfoBase + nodeOff + i].x & NODE_PAIR_TRACKED) != 0u) vDev = max(vDev, length(V - vRef));
    }
    // (PERF_SELF_NEAR: whether this build gets a near list; uniform.)
    selfNearBuild(v, lane, vDev, triCount);
    if (lane == 0u)
        gsCount[GRID_BUCKETS + RU_VMAX].store(asuint(anti ? clipVmax(v, parity) : 0.0));
}

// pairReuseList for the walk dispatch: share `sub` of WALK_SUBS of triangle gt's cells,
// the grid's offsets from storage (offBase), the count a storage atomic; the pairs
// dispatch after it tests the listed pairs (pairReuseTest, a thread a pair), and a pair
// past the list's room is tested here, so every pair is tested once (the workgroup walked
// with its tests there instead).
void selfWalkList(uint v, uint gt, uint sub, float3 origin, float r, float cell, uint candOff, uint candCount,
                  uint parity, uint listAt, float margin, uint offBase, uint beamOff, uint groupOff, uint groupCount)
{
    uint4 tn = gStatic[gP.triBase + gt];
    float3 p0 = nf3(origin + gNodes[tn.x * 3u].xyz);
    float3 p1 = nf3(origin + gNodes[tn.y * 3u].xyz);
    float3 p2 = nf3(origin + gNodes[tn.z * 3u].xyz);
    uint flags = gStatic[tn.w * 4u + 3u].x;
    bool anti = (flags & FLAG_ANTI_CLIP) != 0u;
    bool own = anti && (flags & FLAG_OWN_TRAVEL) != 0u;
    float pad = (anti ? triReach(tn, r, parity) : r) + margin;
    float3 mn = min(min(p0, p1), p2);
    float3 mx = max(max(p0, p1), p2);
    float3 lo = mn - float3(pad, pad, pad);
    float3 hi = mx + float3(pad, pad, pad);
    float tv = own ? clipTriSpeed(tn) : 0.0;
    float vm = own ? clipVmax(tn.w, parity) : 0.0;
    float3 f0 = floor((lo - origin) / cell);
    float3 fs = floor((hi - origin) / cell) - f0 + float3(1.0, 1.0, 1.0);
    bool every = !(all(fs <= float(GRID_MAX_CELLS)) && fs.x * fs.y * fs.z <= float(GRID_MAX_CELLS));
    int3 c0 = int3(0, 0, 0);
    int3 span = int3(1, 1, 1);
    uint yz = 1u;
    uint cells = 0u;
    if (!every)
    {
        c0 = int3(f0);
        span = int3(fs);
        yz = uint(span.y * span.z);
        cells = uint(span.x) * yz;
    }
    uint outer = every ? candCount : cells;
    for (uint i = sub, iStop = EB_END(482, i, outer, WALK_SUBS); i < iStop; i += WALK_SUBS)
    {
        uint e0 = 0u;
        uint e1 = 1u;
        if (!every)
        {
            uint b = gridBucket(c0 + int3(int(i / yz), int((i / uint(span.z)) % uint(span.y)), int(i % uint(span.z))));
            bool dup = false;
            int3 cj = int3(0, 0, 0);
            for (uint j = 0u, jStop = EB_END(483, j, i, 1u); j < jStop; j++)
            {
                if (gridBucket(c0 + cj) == b)
                {
                    dup = true;
                    break;
                }
                cj.z += 1;
                if (cj.z == span.z)
                {
                    cj.z = 0;
                    cj.y += 1;
                    if (cj.y == span.y)
                    {
                        cj.y = 0;
                        cj.x += 1;
                    }
                }
            }
            if (dup) continue;
            e0 = gNext[offBase + b];
            e1 = gNext[offBase + b + 1u];
        }
        for (uint e = e0, eGuard = 0u; e < e1; e++)
        {
            EB_PASS(484, eGuard);
            uint h;
            float3 p;
            if (every)
            {
                h = gLists[candOff + i];
                p = nf3(origin + gNodes[h * 3u].xyz);
            }
            else
            {
                float4 E = gBeams[gP.gridBase + candOff + e];
                p = origin + E.xyz;
                h = asuint(E.w);
            }
            if (h == tn.x || h == tn.y || h == tn.z) continue;
            if (any(p < lo) || any(p > hi)) continue;
            if (own)
            {
                float3 V = gNodes[h * 3u + 1u].xyz;
                float vh = ssqrt(sdot(V, V));
                float sp = vh < vm ? vh : vm;
                float q = nf(nf(r + smul(nf(tv + sp), STEP)) + CLIP_DEPTH) + margin;
                if (any(p < mn - float3(q, q, q)) || any(p > mx + float3(q, q, q))) continue;
            }
            uint n = uint(gAcc[selfWalkAt(v)].add(1));
            if (n < TRI_PAIR_CAP)
            {
                // Listed: the pairs dispatch after this one tests it.
                gNext[listAt + 2u * n] = gt;
                gNext[listAt + 2u * n + 1u] = h;
            }
            else
                pairReuseTest(gt, h, origin, r, cell, beamOff, groupOff, groupCount, parity);
        }
    }
}

// Whether vehicle v takes the split's walk and pairs dispatches this frame: every
// vehicle, except with vehicle contact (EB_VV_SOLO) a contact group's member whose step
// runs its tests in its own dispatch (PERF_MEMBER_LIST off: its solo-step words, which
// these dispatches read, are then whatever its last solo frame left). With
// PERF_MEMBER_LIST a member's step is cut at its tests as a solo vehicle's
// (contactMemberStep), so a member takes them too.
// Never a sleeping vehicle (vehicle sleep): its step dispatches do not run, and its
// listed and walk words are what its last awake step left.
bool sleepAsleep(uint v);
uint sleepPick(uint g, uint lane);
bool selfSplitVehicle(uint v)
{
    if (sleepAsleep(v)) return false;
#ifdef EB_VV_SOLO
    return ((gP.perfFlags & PERF_MEMBER_LIST) != 0u && pairReuseOn()) || gMisc[vvRec(v, VV_FLAGS)].y == 0u;
#else
    return true;
#endif
}

// The step dispatch's start (lane 0, before the step's clears): no pairs for the pairs
// dispatch unless selfSplitTests lists them.
void selfSplitClear(uint v)
{
    gAcc[selfListedAt(v)].store(0);
    gAcc[selfWalkAt(v) + 1u].store(0);
}

// The step dispatch's start (vehicle 0's lane 0): the next pairs dispatch's slot cleared
// (step s + 1's; after the last step, step 0's).
void selfSplitArgsClear(uint v, uint lane)
{
    uint s = gP.pad2;
    if (v != 0u || lane != 0u || s + 1u == gP.steps) return;
    uint next = s < gP.steps ? s + 1u : 0u;
    gSelfArgs[selfArgsAt(next)].store(0);
    gSelfArgs[selfWalkArgsAt(next)].store(0);
}

// Step s - 1's hit flag as the in-workgroup frame has it before selfApply (lane 0):
// the flag the step dispatch saved (gsHit, loaded at this dispatch's start) or a hit of
// the pairs dispatch (every hit counts in the hit list's count).
void selfSplitWalkEnd(uint v);
void selfNearHitStat(uint v, uint hits);
void selfSplitHits(uint v)
{
    selfSplitWalkEnd(v);
    if (gAcc[hitAcc(v)].load() != 0) gsHit = 1u;
    selfNearHitStat(v, uint(gAcc[hitAcc(v)].load()));
    gsUniformHits = gsHit;
    gsUniformOpen = 0u;
}

void explicitBeamsFrameStep(uint3 gid, uint3 lid);
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_self_step(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    selfSplitArgsClear(gid.x, lid.x);
    // Vehicle sleep's awake-indexed dispatch: the workgroup's awake vehicle.
    uint3 vid = gid;
    if (sleepListedOn()) vid.x = sleepPick(gid.x, lid.x);
    explicitBeamsFrameStep(vid, lid);
}

// The pairs dispatch of step gP.pad2: workgroup (x, v) tests vehicle v's listed pairs
// x · SELF_PAIRS_WG .. (x + 1) · SELF_PAIRS_WG - 1, a pair a thread. No barrier.
[shader("compute")]
[numthreads(SELF_PAIRS_WG, 1, 1)]
void explicit_beams_self_pairs(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint v = selfSplitRow(gid.y);
    uint lane = lid.x;
    uint s = gP.pad2;
    uint listed = v < gP.vehicles && selfSplitVehicle(v) ? uint(gAcc[selfListedAt(v)].load()) : 0u;
    // A building step: the walk's list (its pairs past the room the walk tested).
    bool build = listed == SELF_FROM_WALK;
    if (build) listed = min(uint(gAcc[selfWalkAt(v)].load()), TRI_PAIR_CAP);
    // (PERF_SELF_NEAR: a step on the near list, its pairs at the storage's end.)
    bool near = !build && (listed & SELF_NEAR_FLAG) != 0u;
    listed &= ~SELF_NEAR_FLAG;
    uint i = gid.x * SELF_PAIRS_WG + lane;
    if (build) selfNearAdd(v, i, listed);
    if (i < listed)
    {
        uint4 r0 = gStatic[v * 4u];
        uint4 r2 = gStatic[v * 4u + 2u];
        uint4 r3 = gStatic[v * 4u + 3u];
        float range = selfRangeOf(v, asfloat(r3.z));
        float cell = asfloat(r3.w);
        uint4 misc = gMisc[v];
        float3 origin = asfloat(misc.xyz);
        uint parity = (misc.w + s) & 1u;
        uint at = triPairsAt(v) + 2u * (near ? TRI_PAIR_CAP - 1u - i : i);
        pairReuseTest(gNext[at], gNext[at + 1u], origin, range, cell, r0.z, r2.z, r2.w, parity);
    }
    ebLoopCapFlush();
}

// The walk dispatch of step gP.pad2: workgroup (x, v) takes vehicle v's (triangle, share)
// threads x · SELF_WALK_WG .. (x + 1) · SELF_WALK_WG - 1 when v builds its list this step (every
// triangle, waiting or not, as pairReuseBuild lists them; with labels, not the volatile
// ones). No barrier.
[shader("compute")]
[numthreads(SELF_WALK_WG, 1, 1)]
void explicit_beams_self_walk(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint v = selfSplitRow(gid.y);
    uint walk = v < gP.vehicles && selfSplitVehicle(v) ? uint(gAcc[selfWalkAt(v) + 1u].load()) : 0u;
    uint4 r1 = gStatic[min(v, gP.vehicles - 1u) * 4u + 1u];
    if (walk != 0u)
    {
        uint4 r0 = gStatic[v * 4u];
        uint4 r2 = gStatic[v * 4u + 2u];
        uint4 r3 = gStatic[v * 4u + 3u];
        float range = selfRangeOf(v, asfloat(r3.z));
        float cell = asfloat(r3.w);
        uint4 misc = gMisc[v];
        float3 origin = asfloat(misc.xyz);
        uint parity = (misc.w + gP.pad2) & 1u;
        // The dispatch has WALK_X workgroups whenever some vehicle needs more (the args'
        // clamp): then this stride covers every share.
        for (uint p = gid.x * SELF_WALK_WG + lid.x, pStop = EB_END(485, p, r1.y * WALK_SUBS, WALK_X * SELF_WALK_WG); p < pStop;
             p += WALK_X * SELF_WALK_WG)
        {
            uint t = r1.x + p / WALK_SUBS;
            if (!(piecesOn(v) && pieceVolatile(t)))
                selfWalkList(v, t, p % WALK_SUBS, origin, range, cell, r2.x, r2.y, parity, triPairsAt(v),
                             asfloat(gP.pairReuse), gP.gridOffBase + v * (GRID_BUCKETS + 1u), r0.z, r2.z, r2.w);
        }
    }
    ebLoopCapFlush();
}
