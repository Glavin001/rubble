// --- Vehicle contact's kept candidates (PERF_FLEET_KEEP): their constants, the vehicles on
// the fleet-wide passes and the tracking of a node's motion since the list's build ---
// (contact-groups-design.md §8.10; the passes: explicit_beams_fleet.slang fk*.) Included
// with the split group path (EB_VV_SPLIT) ahead of explicit_beams_split.slang, whose
// members' rest (memberRest) tracks its vehicle's nodes when the host says so
// (PERF_KEEP_TRACK_REST), and of explicit_beams_fleet.slang, whose scans' dispatch does
// otherwise (fkTrack).

static const float FK_CALM = 0.05; // a calm node's motion and travel since the build, at most
static const float FK_WILD = 0.35; // a wild node's (a spinning wheel's, a flying piece's)
static const float FK_BETWEEN = 0.05; // two vehicles' relative motion, with the rounding, at least;
static const float FK_BETWEEN_MOST = 0.3; // at most; a build's own: FK_BETWEEN_PASSES passes of its
static const float FK_BETWEEN_PASSES = 16.0; // fastest pair of partners' relative motion (fkBetween)
static const float FK_WILD_SPEED = 1.0; // a node this fast relative to its vehicle is wild
static const float FK_FAR = 0.3; // two vehicles with no pair this much past a kept pair's box: this much more
static const uint FK_NEAR = 0x80000000u; // a covered partner's entry: not far
static const float FK_PER_CELL = 1.0 / 0.6; // the build's grid: cells of 0.6 m (a multiply: the
// gather's cell of a candidate and the walk's are the same bits)
static const uint FK_MAX_CELLS = 216u; // a box over more cells walks every candidate
static const uint FK_CAP = TRI_PAIR_CAP - 1u;
static const uint FK_MAGIC = 0xFFFFFFFFu;
static const uint FK_BACKOFF = 136u;
static const uint FK_SHORT = 3u; // a list that lasted fewer passes: today's path for FK_THRASH_WAIT
static const uint FK_THRASH_WAIT = 68u;
// The pass's mode (fkCtl(FK_MODE), written by the first plan).
static const uint FK_OFF = 0u; // today's front
static const uint FK_REUSE = 1u; // the kept pairs' tests alone
static const uint FK_BUILD = 2u; // the padded front, then the kept pairs' tests
static const uint FK_OVER = 3u; // a build past an owner's room: its tests in the walk's own boxes (fkWalk)
// fkCtl's words.
static const uint FK_MODE = 0u;
static const uint FK_VALID = 1u;
static const uint FK_EPOCH = 2u;
static const uint FK_WAIT = 3u;
static const uint FK_SUBS = 4u;
static const uint FK_BUILDS = 5u; // measurement: builds, reused passes, pairs kept (summed over
static const uint FK_REUSED = 6u; // builds), passes on today's path after a build failed, the
static const uint FK_KEPT = 7u; // most pairs an owner kept
static const uint FK_FELL = 8u;
static const uint FK_MOST = 9u;
static const uint FK_BY_CALM = 10u; // builds because a calm node passed its allowance,
static const uint FK_BY_COVER = 11u; // … a pair the build did not cover (or no list),
static const uint FK_DEV_MOST = 12u; // the largest motion bound a vehicle had at a build for motion (float bits)
static const uint FK_BTW = 13u; // the list's allowance for two vehicles' relative motion (float bits)
static const uint FK_PASS = 14u; // the passes so far (a clock for the hot nodes)
static const uint FK_BY_BETWEEN = 15u; // … two vehicles' relative motion (the rest: a wild node's)
// A node that has used more than half a calm node's allowance since a build is hot: wild
// at the builds of the next FK_HOT · 256 passes (its record's .w: the class at the build
// in bit 0, the pass / 256 its heat ends above).
static const uint FK_HOT = 16u;
// flPrefix's rows and counts of the kept candidates.
static const uint FK_ROW_RUN = 16u;
static const uint FK_ROW_PAIRS = 17u;
static const uint FK_W_RUN = 100u;
static const uint FK_W_PAIRS = 101u;

// The kept list's allowance for two vehicles' relative motion: the build's choice, the
// same for its boxes and for the bound that holds the list to them.
float fkBetween() { return min(max(asfloat(gNext[fkCtl(FK_BTW)]), FK_BETWEEN), FK_BETWEEN_MOST); }
// (One expression, no short circuit: it is inlined in many places, Chrome's compile.)
bool fkOn() { return all(bool2((gP.perfFlags & PERF_FLEET_KEEP) != 0u, gP.vvTriPairs != 0u)); }

// --- Car-against-car detection hoisted out of the substep loop (explicit_plan::PERF_FLEET_HOIST,
// bit 26 of the word after beamOrder; engine/docs/hoisted-detection.md steps 1-2; the build's and
// the plan's parts: explicit_beams_fleet_hoist.slang) ---
// The kept list (fk*) built with a fixed margin M: a (triangle, contact point) pair is kept when the
// point is within the triangle's raw corners' box grown by the base (the range, CLIP_DEPTH, the
// largest contact offset, room for rounding) plus M. Each node's slack is a third of the smallest
// room (distance less the base) of a pair left off the list within M more (the shell), (2M)/3 with
// none. Each substep the members' rest (fhTrackVehicle) holds every node's motion since the build
// relative to its group's reference motion, plus its travel over a step, to its slack; past it,
// its vehicle is stale, and the first plan builds the stale vehicles' contact groups again before
// that substep's tests. Sound: a pair today's walk lists has its point in the paint triangle's box
// grown by the range and (anti-clip) the two travels and CLIP_DEPTH; since the build its distance
// to the raw box closed by at most the point's motion and the farthest vertex's (relative to any
// one vector, the same for both: the group's reference), so with the travels at most the point's
// bound and twice the vertices' largest, under its room: an unlisted pair cannot pass. The check
// is a function of the positions now and at the build alone (no clock): any frame between, on any
// path, is held to it by the next substep's rest. Two vehicles whose references differ, or a pair
// the build did not cover, are stale (fhPairCheck).
static const uint FH_PAD = 0x04000000u; // the switch, PERF2_FLEET_HOIST (explicit_plan/carried.rs)
static const uint FH_PAD_CHECK = 0x02000000u; // the invariant check (set_fleet_hoist_check)
static const uint FH_BUILT = 2u; // fkAcc: the vehicle's list built this pass (fhDecide)
static const uint FH_STALE = 3u; // fkAcc: the vehicle's stale mark (a node past its slack)
static const uint FH_SUM = 11u; // fkAcc: its sampled nodes' predicted motion, fixed point (FH_FIX a metre)
static const float FH_FIX = 1024.0;
static const int FH_THRASH_UNIT = 32; // fhDecide's count of building passes
static const int FH_THRASH = 115; // ... past it (about 45 % of passes building): today's front a while
static const uint FH_TAG = 0x80000000u; // a hoisted list's signature (its second word's top bit)
static const uint FH_GIANT = 0u; // fkAcc: the pass its throttle step last saw a giant triangle in, FH_TAG set
static const float FH_GIANT_M = 15.9; // ... more than this across (fkWalk voids a build past 16 m)
// (fkOn() && fkTrackInRest(), in one test: it is read in many places.)
bool fhOn()
{
    uint k = PERF_FLEET_KEEP | PERF_KEEP_TRACK_REST;
    return all(bool3((gP.beamOrderPad0 & FH_PAD) != 0u, (gP.perfFlags & k) == k, gP.vvTriPairs != 0u));
}
// Giant triangles listed (explicit_plan::PERF2_FLEET_GIANT_LIST, bit 18 of the word after beamOrder):
// a live triangle up to FH_GIANT_LIST_M across is walked by a build (fkWalk's every-candidate walk,
// fhCand: each pair kept within its box grown by the base and the margin, as any triangle past the
// grid's cells), and its owner is not marked; past it, or once a build has ended past a room (the
// hoist's streak, fhCheckAt(3), until a build keeps its lists), FH_GIANT_M as before. A dead
// triangle (a kill beam broken: triangleDead, which only a full state upload undoes, and that
// uploads the lists too) neither marks its owner nor lists a pair: it tests nothing (triangleKill).
// The build's cost stays bounded: the walk is the same loop as any triangle over the grid's cells
// (its candidates over its parts, EB_END-capped), the pairs kept are capped by the owner's share
// of the room (past it the build is void, FK_OVER, and the streak sends giants back to the mark).
// A choice of path alone: the same pairs tested by the same tests.
static const uint FH_GIANT_LIST = 0x00040000u;
static const float FH_GIANT_LIST_M = 64.0;
bool fhGiantList();
// Giant triangles listed at any length (explicit_plan::PERF2_FLEET_GIANT_ANY, bit 19 of the word after
// beamOrder; with FH_GIANT_LIST): no FH_GIANT_LIST_M. The walk lists every pair inside a giant's grown box,
// as any triangle's (the throttle's had-candidate mark needs all of them), so the owner's share of the
// room alone bounds the build; past it the build is void (FK_OVER, exact) and the hoist's streak sends
// giants back to the FH_GIANT_M mark, its retries spaced out as the void builds repeat (fhGiantRetry).
static const uint FH_GIANT_ANY = 0x00080000u;
static const float FH_GIANT_ANY_M = 3.0e38;
bool fhGiantAny() { return (gP.beamOrderPad0 & FH_GIANT_ANY) != 0u; }
// The cost of listing giants (a choice of path alone). With FH_GIANT_ANY a triangle past FH_GIANT_LIST_M
// (which the switch off marks) is listed; when a build's such triangles keep more than FH_GIANT_PAIRS pairs
// between them, the list costs more than today's front (a 360 m triangle across a 20-car pile,
// mountain20_late: a build every third pass, +17 %), so the passes after it take today's front (the hoist's
// backoff, fhCheckAt(1)) for FK_BACKOFF << g passes, g the costly builds in a row (to FH_GIANT_TRIES), and
// the next build lists them again; one within FH_GIANT_PAIRS sets g back to 0. Triangles up to
// FH_GIANT_LIST_M go as with the switch off. fkAccCtl(4) (the hoist region's first word, otherwise unused):
// g in bits 0-3, the build's pairs of those triangles above bit 4 (fkWalk, fhKept: a walk thread's).
static const int FH_GIANT_PAIRS = 8192;
static const int FH_GIANT_TRIES = 5;
static uint fhKept;
uint fhGiantCostAt() { return fkAccCtl(4u); }
bool fhTriDead(uint gt) { return (gMisc[gP.vehicles + gt].z & TRI_BREAKABLE) != 0u && triangleDead(gt); }
// Triangle gt of vehicle v in its throttle step (the elements' dispatch, every pass): more than
// FH_GIANT_M across (torn and dragged across the scene), its vehicle marked for this pass, which the
// next first plan reads (fhDecide): a stale group with it takes today's front without a build, as
// a build would end past its room (fkWalk). A choice of path alone. (With FH_GIANT_LIST: above.)
void fhGiant(uint v, uint gt)
{
    uint4 tn = gStatic[gP.triBase + gt];
    float3 p0 = gNodes[tn.x * 3u].xyz;
    float3 p1 = gNodes[tn.y * 3u].xyz;
    float3 p2 = gNodes[tn.z * 3u].xyz;
    float3 ext = max(max(p0, p1), p2) - min(min(p0, p1), p2);
    float most = FH_GIANT_M;
    if (fhGiantList())
    {
        // (FH_GIANT_ANY: no mark at any length. One expression: this module is at its inline budget.)
        if (any(bool2(fhTriDead(gt), (gP.beamOrderPad0 & FH_GIANT_ANY) != 0u))) return;
        most = FH_GIANT_LIST_M - 0.1;
    }
    if (!all(ext <= float3(most, most, most))) gAcc[fkAcc(v, FH_GIANT)].store(int(FH_TAG | gNext[fkCtl(FK_PASS)]));
}
bool fhCheckOn() { return (gP.beamOrderPad0 & FH_PAD_CHECK) != 0u && gP.vvTriPairs != 0u; }
float fhMargin()
{
    // (0, the default: 15 cm, measured faster than 10 on every row; 1: 5 cm; 2: 10 cm.)
    uint m = (gP.beamOrderPad0 >> 23u) & 3u;
    return m == 1u ? 0.05 : (m == 2u ? 0.10 : 0.15);
}
// The slack of a node with no pair in the shell (two margins out): the shell's width is M.
float fhSlackMost() { return (2.0 * fhMargin()) / 3.0; }
// gAcc after the fleet's (explicit_plan::hoist_acc_words; the first word unused): per node its
// slack (float bits), per group 8 accumulators (0..2 the members' summed motion, 3 their sampled
// nodes, 7 stale), the check's counters.
uint fhBase() { return fkAccCtl(4u) + 1u; }
uint fhSlackAt(uint n) { return fhBase() + n; }
uint fhGroupAt(uint g, uint w) { return fhBase() + gP.totalNodes + 8u * g + w; }
uint fhCheckAt(uint i) { return fhBase() + gP.totalNodes + 8u * gP.vehicles + i; }
bool fhGiantList() { return (gP.beamOrderPad0 & FH_GIANT_LIST) != 0u && gAcc[fhCheckAt(3u)].load() == 0; }
// Vehicle v holds a list this switch built (no other path's since: today's walk writes its pairs
// over the first word, another kept build its own signature).
bool fkTrackInRest();
// (explicit_beams_fleet_hoist.slang, with the fleet's passes.)
bool fhRebuilt(uint v);
bool fhCand(uint va, uint gt, uint4 tn, float4 E, float3 tlo, float3 thi, float hb);
void fhPairStale(uint va, uint vb, bool covered);
bool fhListed(uint v) { return gNext[vvTriPairsAt(v)] == FK_MAGIC && (gNext[vvTriPairsAt(v) + 1u] & FH_TAG) != 0u; }
uint fkMode() { return fkOn() ? gNext[fkCtl(FK_MODE)] : FK_OFF; }
// FK_WAIT: the passes left on today's path (low 16 bits) and how many builds past a room
// in a row (above): each one doubles the next wait, to FK_BACKOFF << 4 at most; a build
// that keeps its list clears it. (Choices of path alone.)
uint fkWaitLeft() { return gNext[fkCtl(FK_WAIT)] & 0xFFFFu; }
void fkBackoff()
{
    uint streak = gNext[fkCtl(FK_WAIT)] >> 16u;
    gNext[fkCtl(FK_WAIT)] = (min(streak + 1u, 4u) << 16u) | (FK_BACKOFF << min(streak, 4u));
}
// A vehicle whose contact is the fleet-wide passes' this frame: a member of a group the
// small groups' levels take, or with PERF_FLEET_ANY of any group (else a larger group's
// pass, vvPass, is its own).
bool flAnySize() { return (gP.perfFlags & PERF_FLEET_ANY) != 0u; }
bool flVehicleOn(uint v)
{
    uint4 fl = gMisc[vvRec(v, VV_FLAGS)];
    if (fl.y == 0u) return false;
    // (Vehicle sleep: a sleeping group's members are no one's partners; its levels do
    // not run. explicit_beams_split.slang splitAwake.)
    if (sleepAsleep(v)) return false;
    uint k = gMisc[gP.vvGroups + fl.z].y;
    return k != 0u && (k <= VV_PART || flAnySize());
}
// A float's bits as an ordered key of a bound: itself when finite and not negative, else
// +inf's (NaN and negative values: never under a margin).
uint fkBits(float x)
{
    uint b = asuint(x);
    return b >= 0x7F800000u ? 0x7F800000u : b;
}

// A vehicle's motion since the build as its nodes' records have it: a node's is its
// position (the vehicle's frame) less its recorded one plus the origin's change, so a
// rebase cancels. The vehicle's reference motion of the pass (fkMean 0..2, the same for
// every thread of the pass): its tracked nodes' mean motion of the pass before plus that
// pass's change of it (fkDecide). Any vector is sound: a node's bound is its motion
// relative to it, and two vehicles' relative motion is taken from the same two vectors.
float3 fkOriginShift(uint v)
{
    return asfloat(gMisc[v].xyz) - asfloat(uint3(gNext[fkOrigin(v)], gNext[fkOrigin(v) + 1u], gNext[fkOrigin(v) + 2u]));
}
float3 fkReference(uint v) { return asfloat(uint3(gNext[fkMean(v, 0u)], gNext[fkMean(v, 1u)], gNext[fkMean(v, 2u)])); }
bool fkWild(float4 ref) { return (asuint(ref.w) & 1u) != 0u; }


// Node n of vehicle v (every node: a contact point or a triangle's node is one): how far
// it has moved since the build relative to the vehicle's reference motion, and its travel
// over a step, into the vehicle's bounds of the node's class at the build; its motion
// into the vehicle's sum (fixed point, a metre at most: the mean is a reference, not a
// result).
void fkTrackNode(uint n, uint v)
{
    float4 ref = gBeams[fkRef(n)];
    float3 m = (gNodes[n * 3u].xyz - ref.xyz) + fkOriginShift(v);
    float3 d = m - fkReference(v);
    float3 w = gNodes[n * 3u + 1u].xyz;
    uint c = fkWild(ref) ? 2u : 0u;
    float dev = sqrt(dot(d, d));
    float trav = sqrt(dot(w, w)) * STEP;
    // (A bound only grows within a pass: no atomic for a value under it.)
    int db = int(fkBits(dev));
    int tb = int(fkBits(trav));
    if (db > gAcc[fkAcc(v, FK_DEV + c)].load()) gAcc[fkAcc(v, FK_DEV + c)].max(db);
    if (tb > gAcc[fkAcc(v, FK_TRAV + c)].load()) gAcc[fkAcc(v, FK_TRAV + c)].max(tb);
    // (The mean of one node in eight: any reference is sound, fkSampled counts them.)
    if ((n & 7u) == 0u)
    {
        int3 q = int3(clamp(m, float3(-1.0, -1.0, -1.0), float3(1.0, 1.0, 1.0)) * 4096.0);
        gAcc[fkAcc(v, FK_SUM)].add(q.x);
        gAcc[fkAcc(v, FK_SUM + 1u)].add(q.y);
        gAcc[fkAcc(v, FK_SUM + 2u)].add(q.z);
    }
    // (Hot from now on; every thread that tracks the node writes the same record.)
    if (fkBits(dev + trav) > asuint(0.5 * FK_CALM))
    {
        uint heat = (gNext[fkCtl(FK_PASS)] >> 8u) + FK_HOT;
        uint bits = asuint(ref.w);
        if ((bits >> 1u) != heat) gBeams[fkRef(n)] = float4(ref.xyz, asfloat((heat << 1u) | (bits & 1u)));
    }
}
// The tracking of the pass in the members' rest dispatch, not the scans' (the host's
// PERF_KEEP_TRACK_REST, set with the kept candidates, the fused scans and the members'
// rest dispatches: the scans then stay in the plan's workgroup, fuseScansOn). The rest is
// the last dispatch to write a member's nodes before the scans, so the same positions and
// velocities; the bounds are maxima and the sum an integer sum, so in any order the same.
bool fkTrackInRest() { return (gP.perfFlags & (PERF_FLEET_KEEP | PERF_KEEP_TRACK_REST)) == (PERF_FLEET_KEEP | PERF_KEEP_TRACK_REST); }
// Workgroup v of the members' rest, after its rest (every lane; no barrier inside): its
// vehicle's nodes, a lane each, as fkTrack's threads take them.
// A pass after one in which no owner was offered a partner (the last pass's offered total,
// which this pass's first plan replaces after the rest) is not tracked: its plan then reuses
// no list (fkDecide's `untracked`). Cars in a group but apart track nothing.
bool fkTrackIdle() { return gNext[flPrefixAt(0u, gP.vehicles)] == 0u; }
// Workgroup v of the members' rest with PERF_FLEET_HOIST (every lane; no barrier): each node's
// motion since its list's build, less the vehicle's reference, plus its travel, against its slack
// (past it, or not finite: the vehicle stale); the sampled nodes' predicted motion summed for the
// group's next reference. Nothing for a vehicle without a list of the switch's (the plan builds it).
void fhTrackVehicle(uint v, uint lane)
{
    if (v >= gP.vehicles || !fhListed(v)) return;
    uint4 r0 = gStatic[v * 4u];
    float3 shift = fkOriginShift(v);
    float3 refm = fkReference(v);
    bool stale = false;
    int3 sum = int3(0, 0, 0);
    bool sampled = false;
    for (uint i = lane, iStop = EB_END(1050, i, r0.y, LANES); i < iStop; i += LANES)
    {
        uint n = r0.x + i;
        float3 m = (gNodes[n * 3u].xyz - gBeams[fkRef(n)].xyz) + shift;
        float3 w = gNodes[n * 3u + 1u].xyz;
        float3 d = m - refm;
        float e = sqrt(dot(d, d)) + sqrt(dot(w, w)) * STEP;
        if (!(e <= asfloat(gAcc[fhSlackAt(n)].load()))) stale = true;
        if ((n & 7u) == 0u)
        {
            sum += int3(clamp(m + w * STEP, float3(-8.0, -8.0, -8.0), float3(8.0, 8.0, 8.0)) * FH_FIX);
            sampled = true;
        }
    }
    if (stale) gAcc[fkAcc(v, FH_STALE)].store(1);
    if (sampled)
    {
        gAcc[fkAcc(v, FH_SUM)].add(sum.x);
        gAcc[fkAcc(v, FH_SUM + 1u)].add(sum.y);
        gAcc[fkAcc(v, FH_SUM + 2u)].add(sum.z);
    }
}
void fkTrackVehicle(uint v, uint lane)
{
    if (fhOn())
    {
        fhTrackVehicle(v, lane);
        return;
    }
    if (v >= gP.vehicles || gP.vvTriPairs == 0u || fkWaitLeft() > 1u || fkTrackIdle() || !flVehicleOn(v)) return;
    uint4 r0 = gStatic[v * 4u];
    // (fkTrackNode's values, each lane's maxima and sum kept in registers and put once: the
    // same maxima and the same integer sum, a quarter of the atomics on four words.)
    float3 shift = fkOriginShift(v);
    float3 refm = fkReference(v);
    int4 most = int4(0, 0, 0, 0);
    int3 sum = int3(0, 0, 0);
    bool sampled = false;
    uint hot = (gNext[fkCtl(FK_PASS)] >> 8u) + FK_HOT;
    for (uint i = lane, iStop = EB_END(446, i, r0.y, LANES); i < iStop; i += LANES)
    {
        uint n = r0.x + i;
        float4 ref = gBeams[fkRef(n)];
        float3 m = (gNodes[n * 3u].xyz - ref.xyz) + shift;
        float3 d = m - refm;
        float3 w = gNodes[n * 3u + 1u].xyz;
        float dev = sqrt(dot(d, d));
        float trav = sqrt(dot(w, w)) * STEP;
        int db = int(fkBits(dev));
        int tb = int(fkBits(trav));
        if (fkWild(ref))
        {
            most.z = max(most.z, db);
            most.w = max(most.w, tb);
        }
        else
        {
            most.x = max(most.x, db);
            most.y = max(most.y, tb);
        }
        if ((n & 7u) == 0u)
        {
            sum += int3(clamp(m, float3(-1.0, -1.0, -1.0), float3(1.0, 1.0, 1.0)) * 4096.0);
            sampled = true;
        }
        if (fkBits(dev + trav) > asuint(0.5 * FK_CALM))
        {
            uint bits = asuint(ref.w);
            if ((bits >> 1u) != hot) gBeams[fkRef(n)] = float4(ref.xyz, asfloat((hot << 1u) | (bits & 1u)));
        }
    }
    for (uint c = 0u; c < 4u; c++)
    {
        int b = c == 0u ? most.x : (c == 1u ? most.y : (c == 2u ? most.z : most.w));
        if (b > gAcc[fkAcc(v, c)].load()) gAcc[fkAcc(v, c)].max(b);
    }
    if (sampled)
    {
        gAcc[fkAcc(v, FK_SUM)].add(sum.x);
        gAcc[fkAcc(v, FK_SUM + 1u)].add(sum.y);
        gAcc[fkAcc(v, FK_SUM + 2u)].add(sum.z);
    }
}
// The kept pairs' places (explicit_beams_fleet.slang fkKeepPair): the fleet's pair regions
// as one room of vehicles · FK_CAP slots (slot g: region g / FK_CAP's pair g % FK_CAP, never
// its two signature words), each owner a share at the build (fkAlloc's prefix: its last
// build's count and an eighth more, the room left shared evenly; past the room, scaled
// down). An owner past its share: the list is void, as past the room before, and the next
// build's shares take its count. (Where a pair is kept decides nothing: fkTest tests every
// kept pair.)
static const uint FK_ROW_ALLOC = 18u;
static const uint FK_W_ALLOC = 102u;
uint fkRoom() { return gP.vehicles * FK_CAP; }
uint fkSlotAt(uint g) { return vvTriPairsAt(g / FK_CAP) + 2u * (1u + g % FK_CAP); }
// Owner v's want at a build: its last build's pairs and an eighth more, and 512 (a build
// past its shares counts every pair: fkKeepPair). After a build that skipped its listing
// (no counts), its share.
uint fkWant(uint v)
{
    uint last = min(uint(gAcc[fkAcc(v, FK_PAIRS)].load()), fkRoom());
    if (last == 0u && gNext[fkCtl(FK_VALID)] == 0u) return gNext[fkShareAt(v)];
    return min(last + (last >> 3u) + 512u, fkRoom());
}
// Owner v's first slot (v = vehicles: the room's end).
uint fkBase(uint v)
{
    uint nv = gP.vehicles;
    uint sum = gNext[fkAlloc(nv)];
    uint room = fkRoom();
    if (sum <= room) return v >= nv ? room : gNext[fkAlloc(v)] + v * ((room - sum) / nv);
    return v >= nv ? room : uint(float(gNext[fkAlloc(v)]) * (float(room) / float(sum)));
}
uint fkShare(uint v) { return fkBase(v + 1u) - fkBase(v); }
