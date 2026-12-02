// --- The walk near a partner's points (explicit_plan::PERF_FLEET_KEEP_PILE, with the walk box,
// PERF_FLEET_WALK_BOX, and the kept candidates, PERF_FLEET_KEEP, in a pass on today's front;
// engine/docs/measurements/fleet-tests-scale.md §6) ---
// On a pile almost every triangle is listed (a partner's approach resets the throttles every
// substep) and 92 to 98 % of the walk's threads list nothing: their triangle's box holds no
// partner's point. Here each owner's gathered candidates stamp the cells of a 16³ grid over the
// owner's box (fnMark, in the gather), and a walk thread first asks whether its triangle's box,
// grown past the walk's own, meets a stamped cell (fnSkip): if not, it returns before the
// triangle's frame, its cells and their buckets.
// Why the same pairs: a pair the walk lists has its candidate inside the triangle's walk box
// (flWalkBoxed's position test, `blo`..`bhi`): the triangle's corners with their contact offsets
// grown by the range, the triangle's travel, the fastest candidate's travel, CLIP_DEPTH and 0.1 mm
// plus a millionth of the coordinates. fnSkip's box holds that box: the raw corners grown by the
// vehicle's largest offset, the range, its corners' fastest travel, the same fastest candidate's,
// CLIP_DEPTH, 1 cm and 1e-5 of the coordinates (the margin also takes any last place a fused
// expression rounds differently in another module). A cell index is a monotone function of a
// coordinate (floor, then clamped to the grid: points and boxes past the owner's box land on its
// edge cells), so a point inside that box has its cell in the box's cell range: the triangle is
// walked. A skipped triangle would have listed nothing and marked nothing (vvMark without a
// candidate writes nothing); which threads return early is a choice of schedule, so the same
// pairs. Cells are stamped with the pass's clock (FK_PASS + 1), so nothing is cleared.
static const uint FN_CELLS = 16u;
static const uint FN_MOST = 512u; // a box over more cells is walked untested
// gNext after the pile's covers (explicit_plan::fleet_pile_words): per vehicle its cells' stamps.
uint fnOccAt(uint v, uint c) { return fkPileBase() + 1u + gP.vehicles * (vvRoom() + 1u) + v * (FN_CELLS * FN_CELLS * FN_CELLS) + c; }
// This pass walks near the points (`mode`: the kept candidates' mode of the pass).
bool fnOn(uint mode) { return fkPile() && fkOn() && flWalkBox() && mode == FK_OFF; }
uint fnStamp() { return gNext[fkCtl(FK_PASS)] + 1u; }
// Owner va's grid: its box this step (flOwnerPlan's) and the cells per metre; false when the
// box is not finite or flat (then nothing is skipped).
bool fnDomain(uint va, out float3 lo, out float3 scale)
{
    lo = gBeams[flBoxAt(va)].xyz;
    float3 hi = gBeams[flBoxAt(va) + 1u].xyz;
    scale = float(FN_CELLS) / max(hi - lo, float3(1.0e-6, 1.0e-6, 1.0e-6));
    return all(hi > lo) && all(abs(lo) < 1.0e30) && all(abs(hi) < 1.0e30);
}
uint fnCell(float3 x, float3 lo, float3 scale)
{
    int3 c = int3(clamp(floor((x - lo) * scale), float3(0.0, 0.0, 0.0), float3(FN_CELLS - 1u, FN_CELLS - 1u, FN_CELLS - 1u)));
    return uint((c.x * int(FN_CELLS) + c.y) * int(FN_CELLS) + c.z);
}
// Candidate point x (world) of owner va's gather: its cell stamped.
void fnMark(uint va, float3 x)
{
    float3 lo;
    float3 scale;
    if (!fnDomain(va, lo, scale) || !all(abs(x) < 1.0e30)) return;
    gNext[fnOccAt(va, fnCell(x, lo, scale))] = fnStamp();
}

// Triangle gt of owner va in a walk thread: true when no stamped cell is within its box grown
// past the walk's (then the walk would list nothing for it).
bool fnSkip(uint va, uint gt)
{
    if (!fnOn(fkMode())) return false;
    float3 lo;
    float3 scale;
    if (!fnDomain(va, lo, scale)) return false;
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
    float3 tlo = min(min(p0, p1), p2);
    float3 thi = max(max(p0, p1), p2);
    float3 m3 = max(abs(tlo), abs(thi));
    float pad = asfloat(gStatic[va * 4u + 3u].z) + contactOffMax(va) + travel + vmax * STEP + CLIP_DEPTH + 0.01
                + 1.0e-5 * max(m3.x, max(m3.y, m3.z));
    // (Not finite: walked, the walk decides.)
    if (!(pad < 1.0e30) || !all(m3 < 1.0e30)) return false;
    float3 a = clamp(floor((tlo - float3(pad, pad, pad) - lo) * scale), float3(0.0, 0.0, 0.0), float3(FN_CELLS - 1u, FN_CELLS - 1u, FN_CELLS - 1u));
    float3 b = clamp(floor((thi + float3(pad, pad, pad) - lo) * scale), float3(0.0, 0.0, 0.0), float3(FN_CELLS - 1u, FN_CELLS - 1u, FN_CELLS - 1u));
    int3 c0 = int3(a);
    int3 span = int3(b) - c0 + int3(1, 1, 1);
    uint cells = uint(span.x * span.y * span.z);
    if (cells > FN_MOST) return false;
    uint stamp = fnStamp();
    uint yz = uint(span.y * span.z);
    for (uint i = 0u, iStop = EB_END(1042, i, cells, 1u); i < iStop; i++)
    {
        int3 c = c0 + int3(int(i / yz), int((i / uint(span.z)) % uint(span.y)), int(i % uint(span.z)));
        if (gNext[fnOccAt(va, uint((c.x * int(FN_CELLS) + c.y) * int(FN_CELLS) + c.z))] == stamp) return false;
    }
    return true;
}
