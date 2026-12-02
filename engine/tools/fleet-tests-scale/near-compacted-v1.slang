// --- The walk near a partner's points (explicit_plan::PERF_FLEET_KEEP_PILE, with the walk box,
// PERF_FLEET_WALK_BOX, and the kept candidates, PERF_FLEET_KEEP, in a pass on today's front;
// engine/docs/measurements/fleet-tests-scale.md §6) ---
// On a pile almost every triangle is listed (a partner's approach resets the throttles every
// substep) and 92 to 98 % of the walk's threads list nothing: their triangle's box holds no
// partner's point. Here each owner's gathered candidates stamp the cells of a 16³ grid over the
// owner's box (fnMark, in the gather), and the grids' dispatch keeps, of the owner's listed
// triangles, those whose box grown past the walk's own touches a stamped cell (fnFilter): the
// walk runs over that list (fnListAt), sized by its prefix (fnPrefix).
// Why the same pairs: a pair the walk lists has its candidate inside the triangle's walk box
// (flWalkBoxed's position test, `blo`..`bhi`), which is the triangle's corners with their
// contact offsets grown by the range, the triangle's travel, the fastest candidate's travel,
// CLIP_DEPTH and 0.1 mm plus a millionth of the coordinates. fnNear's box holds that box: the
// raw corners grown by the vehicle's largest offset, the range, its corners' fastest travel,
// the same fastest candidate's, CLIP_DEPTH, 1 cm and 1e-5 of the coordinates (the margin also
// takes any last place a fused expression rounds differently in another module). A cell index
// is a monotone function of a coordinate (floor, then clamped to the grid: points and boxes past
// the owner's box land on its edge cells), so a point inside that box has its cell inside the
// box's cell range: the triangle is kept. A dropped triangle lists nothing and marks nothing
// (vvMark with no candidate writes nothing). Marked big triangles keep their own threads. Which
// triangles are kept is a choice of schedule; the walk's tests decide every pair as before, so
// the same pairs, and the pairs' order never decided anything (the levels apply hits in the
// specification's order). Cells are stamped with the pass's clock (FK_PASS + 1), so no clearing.
static const uint FN_CELLS = 16u;
static const uint FN_MOST = 512u; // a box over more cells is kept untested
// gNext after the pile's covers (explicit_plan::fleet_pile_words): per vehicle its kept
// triangles' count, their prefix (one more), the kept triangles at each owner's triangle
// offset, per vehicle its cells' stamps.
uint fnCountAt(uint v) { return fkPileBase() + 1u + gP.vehicles * (vvRoom() + 1u) + v; }
uint fnPrefixAt(uint v) { return fnCountAt(gP.vehicles) + v; }
uint fnListAt(uint i) { return fnPrefixAt(gP.vehicles + 1u) + i; }
uint fnOccAt(uint v, uint c) { return fnListAt(gP.totalTris) + v * (FN_CELLS * FN_CELLS * FN_CELLS) + c; }
// This pass walks near the points (the mode: today's front; uniform where the caller made it so).
bool fnOn(uint mode) { return fkPile() && fkOn() && flWalkBox() && mode == FK_OFF; }
uint fnStamp() { return gNext[fkCtl(FK_PASS)] + 1u; }
// Owner va's grid: its box this step (flOwnerPlan's), the cells per metre; false when the box
// is not finite or flat (then every listed triangle is kept).
bool fnDomain(uint va, out float3 lo, out float3 scale)
{
    lo = gBeams[flBoxAt(va)].xyz;
    float3 hi = gBeams[flBoxAt(va) + 1u].xyz;
    scale = float(FN_CELLS) / max(hi - lo, float3(1.0e-6, 1.0e-6, 1.0e-6));
    return all(hi > lo) && all(abs(lo) < 1.0e30) && all(abs(hi) < 1.0e30);
}
int3 fnCell(float3 x, float3 lo, float3 scale)
{
    float3 c = clamp(floor((x - lo) * scale), float3(0.0, 0.0, 0.0), float3(FN_CELLS - 1u, FN_CELLS - 1u, FN_CELLS - 1u));
    return int3(c);
}
// Candidate point x (world) of owner va's gather: its cell stamped.
void fnMark(uint va, float3 x)
{
    float3 lo;
    float3 scale;
    if (!fnDomain(va, lo, scale) || !all(abs(x) < 1.0e30)) return;
    int3 c = fnCell(x, lo, scale);
    gNext[fnOccAt(va, uint((c.x * int(FN_CELLS) + c.y) * int(FN_CELLS) + c.z))] = fnStamp();
}

#ifdef EB_VV_GLOBAL
// Triangle gt of owner va: whether a stamped cell is within its box grown past the walk's.
bool fnNear(uint va, uint gt, float3 lo, float3 scale, uint stamp)
{
    uint4 tn = gStatic[gP.triBase + gt];
    float3 o = asfloat(gMisc[va].xyz);
    float3 p0 = o + gNodes[tn.x * 3u].xyz;
    float3 p1 = o + gNodes[tn.y * 3u].xyz;
    float3 p2 = o + gNodes[tn.z * 3u].xyz;
    float3 w0 = gNodes[tn.x * 3u + 1u].xyz;
    float3 w1 = gNodes[tn.y * 3u + 1u].xyz;
    float3 w2 = gNodes[tn.z * 3u + 1u].xyz;
    float travel = sqrt(max(max(dot(w0, w0), dot(w1, w1)), dot(w2, w2))) * STEP;
    float vmax = asfloat(uint(gAcc[flOwn(va) + FL_FAST].load()));
    float pad = asfloat(gStatic[va * 4u + 3u].z) + contactOffMax(va) + travel + vmax * STEP + CLIP_DEPTH + 0.01;
    float3 tlo = min(min(p0, p1), p2);
    float3 thi = max(max(p0, p1), p2);
    float3 m3 = max(abs(tlo), abs(thi));
    pad += 1.0e-5 * max(m3.x, max(m3.y, m3.z));
    // (Not finite: kept, the walk decides.)
    if (!(pad < 1.0e30) || !all(m3 < 1.0e30)) return true;
    int3 c0 = fnCell(tlo - float3(pad, pad, pad), lo, scale);
    int3 c1 = fnCell(thi + float3(pad, pad, pad), lo, scale);
    int3 span = c1 - c0 + int3(1, 1, 1);
    uint cells = uint(span.x * span.y * span.z);
    if (cells > FN_MOST) return true;
    uint yz = uint(span.y * span.z);
    for (uint i = 0u, iStop = EB_END(1042, i, cells, 1u); i < iStop; i++)
    {
        int3 c = c0 + int3(int(i / yz), int((i / uint(span.z)) % uint(span.y)), int(i % uint(span.z)));
        if (gNext[fnOccAt(va, uint((c.x * int(FN_CELLS) + c.y) * int(FN_CELLS) + c.z))] == stamp) return true;
    }
    return false;
}
// Owner va in the grids' dispatch, after its offsets and sorted copy (every lane; uniform;
// `any`: the owner was offered candidates): its listed triangles near a candidate, at its
// triangle offset of fnListAt, their count (the owner's first grid count, zero after its
// offsets, as a counter; zero again after).
void fnFilter(uint va, uint lane, bool any)
{
    uint cnt = flGridCount(va);
    uint listed = any ? uint(gAcc[flOwn(va) + FL_LISTED].load()) : 0u;
    uint triOff = gStatic[va * 4u + 1u].x;
    float3 lo;
    float3 scale;
    bool ok = fnDomain(va, lo, scale);
    uint stamp = fnStamp();
    for (uint q = lane, qStop = EB_END(1043, q, listed, LANES); q < qStop; q += LANES)
    {
        uint t = gNext[vvTestedAt(triOff + q)];
        // (A big triangle: tested by its own threads, flWalkBig.)
        if ((gNext[fkListed(triOff + t)] & 2u) != 0u) continue;
        if (ok && !fnNear(va, triOff + t, lo, scale, stamp)) continue;
        gNext[fnListAt(triOff + uint(gAcc[cnt].add(1)))] = t;
    }
    sync();
    if (lane == 0u)
    {
        gNext[fnCountAt(va)] = uint(gAcc[cnt].load());
        gAcc[cnt].store(0);
    }
}
// Walk thread q of the kept triangles: its owner (a binary search of their prefix).
uint fnFind(uint q)
{
    uint lo = 0u;
    uint hi = gP.vehicles;
    for (uint it = 0u; it < 32u; it++)
    {
        if (hi - lo <= 1u) break;
        uint mid = (lo + hi) >> 1u;
        if (gNext[fnPrefixAt(mid)] <= q) lo = mid;
        else hi = mid;
    }
    return lo;
}
#endif

#ifdef EB_FLEET_PLAN
// The kept triangles' prefix over the owners (every lane; uniform), by lane 0.
void fnPrefix(uint lane)
{
    sync();
    if (lane == 0u)
    {
        uint run = 0u;
        for (uint v = 0u, vStop = EB_END(1044, v, gP.vehicles, 1u); v < vStop; v++)
        {
            gNext[fnPrefixAt(v)] = run;
            run += gNext[fnCountAt(v)];
        }
        gNext[fnPrefixAt(gP.vehicles)] = run;
    }
    sync();
}
#endif
