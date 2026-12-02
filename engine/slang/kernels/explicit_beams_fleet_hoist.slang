// --- Car-against-car detection hoisted out of the substep loop (explicit_plan::PERF_FLEET_HOIST;
// the design and its soundness: explicit_beams_fleet_track.slang's fh* head and
// engine/docs/hoisted-detection.md §3.3) ---
// The kept list's build, a contact group at a time, and the first plan's decision of the pass:
//   the rest     each node's motion since the build, less its vehicle's reference, plus its
//                travel, against its slack; past it the vehicle is stale (fhTrackVehicle)
//   the plan     a pair of partners this pass not covered by both lists, or whose two vehicles'
//                references differ, makes both stale; a stale vehicle (or one without a list of
//                this switch's) makes its contact group stale; a stale group is built this pass
//                (fkAcc FH_BUILT); every group's next reference is its members' predicted mean
//                motion since their builds (zero for a group built now) (fhDecide)
//   the build    the stale groups' owners only: their covers, their candidates within the shell
//                (fkPoint), every node's record and its slack at its most (fhNodeRecord), the
//                walk's pairs within the margin kept and the shell's rooms into the slacks
//                (fkWalk, fhCand); each owner's list in its own region, FK_CAP pairs at most
//   a pass       with no stale group: the kept pairs' tests alone (fkTest), as PERF_FLEET_KEEP's
// Room: an owner past FK_CAP pairs at a build (a torn triangle hundreds of metres long lists
// 40,000 pairs: mountain20_late) is not an error: that pass tests its build's candidates in the
// walk's own boxes (FK_OVER, exact) and the switch takes today's front for FK_BACKOFF passes
// (doubling to 16 times), as PERF_FLEET_KEEP does past its room. The same pairs tested by the
// same tests either way.

// Vehicle v's list built this pass (fkAcc's FH_BUILT, which fhDecide writes every pass).
bool fhRebuilt(uint v) { return gAcc[fkAcc(v, FH_BUILT)].load() != 0; }

#ifdef EB_VV_GLOBAL
// Workgroup v of a build's grids' dispatch (every lane; no barrier): when vehicle v is built this
// pass, each of its nodes' position (the vehicle's frame) and its slack at its most, before the
// walk takes the shell's rooms off the slacks.
void fhVehicleRecords(uint v, uint lane)
{
    if (!fhRebuilt(v)) return;
    uint4 r0 = gStatic[v * 4u];
    int most = asint(fhSlackMost());
    for (uint i = lane, iStop = EB_END(1059, i, r0.y, LANES); i < iStop; i += LANES)
    {
        uint n = r0.x + i;
        gBeams[fkRef(n)] = float4(gNodes[n * 3u].xyz, 0.0);
        gAcc[fhSlackAt(n)].store(most);
    }
    // (Its list's signature: a build that ends on today's front this pass, past the run's room,
    // leaves it void as the plan wrote it.)
    if (lane == 0u) gNext[vvTriPairsAt(v) + 1u] = FH_TAG | (gNext[fkCtl(FK_EPOCH)] & ~FH_TAG);
}
#endif

// Candidate E of the build's walk of triangle gt (nodes tn, raw corners' box tlo..thi) of owner va,
// within the shell's box (fkWalk's cells): kept within the margin of the base hb; in the shell, a
// third of its room (its distance less the base) is the most the point and each of the triangle's
// nodes may move. False: the walk ends (fkKeepPair).
#ifdef EB_VV_GLOBAL
bool fhCand(uint va, uint gt, uint4 tn, float4 E, float3 tlo, float3 thi, float hb)
{
    float3 dd = max(max(tlo - E.xyz, E.xyz - thi), float3(0.0, 0.0, 0.0));
    float d = max(dd.x, max(dd.y, dd.z));
    float m = fhMargin();
    if (!(d <= hb + 2.0 * m)) return true;
    uint h = asuint(E.w);
    if (d <= hb + m)
    {
        fhKept += 1u;
        return fkKeepPair(va, gt, h);
    }
    int s = asint((d - hb) / 3.0);
    if (s < gAcc[fhSlackAt(h)].load()) gAcc[fhSlackAt(h)].min(s);
    if (s < gAcc[fhSlackAt(tn.x)].load()) gAcc[fhSlackAt(tn.x)].min(s);
    if (s < gAcc[fhSlackAt(tn.y)].load()) gAcc[fhSlackAt(tn.y)].min(s);
    if (s < gAcc[fhSlackAt(tn.z)].load()) gAcc[fhSlackAt(tn.z)].min(s);
    return true;
}
#endif

#ifdef EB_FLEET_PLAN
// Pair (va, vb) of the plan, partners this pass (fkPairCheck's): covered by both vehicles' lists
// and the same reference motion for both (the rest held each side to its own), else both stale.
void fhPairStale(uint va, uint vb, bool covered)
{
    bool ok = covered;
    uint ma = fkMean(va, 0u);
    uint mb = ma + 6u * vb - 6u * va;
    for (uint i = 0u; i < 3u; i++)
    {
        if (gNext[ma + i] != gNext[mb + i]) ok = false;
    }
    if (ok) return;
    gAcc[fkAcc(va, FH_STALE)].store(1);
    gAcc[fkAcc(vb, FH_STALE)].store(1);
}
// A vehicle's contact group this frame (every vehicle is in one, a group of one alone).
uint fhGroup(uint v) { return min(gMisc[vvRec(v, VV_FLAGS)].z, gP.vehicles - 1u); }

// The first plan's decision of the pass (every lane; uniform; fkDecide's head, whose build section
// writes the records of the vehicles built): FK_BUILD when a group with something offered is stale, FK_REUSE when none is, FK_OFF with
// nothing offered or while backing off (or thrashing). `total`: the pass's offered contact points.
uint fhDecide(uint lane, uint total)
{
    uint nv = gP.vehicles;
    // (Backing off after a build past an owner's room, or thrashing: today's front, no build, and
    // nothing else decided. Its own count, fhCheckAt(1): PERF_FLEET_KEEP's FK_WAIT is that path's,
    // a state may carry it. The references stay as they are: still one a group, so still sound.)
    if (splitUniform(lane, gAcc[fhCheckAt(1u)].load() > 0 ? 1u : 0u) != 0u)
    {
        if (lane == 0u)
        {
            gAcc[fhCheckAt(1u)].add(-1);
            gNext[fkCtl(FK_PASS)] += 1u;
        }
        return FK_OFF;
    }
    // (The plan's pairs' stale marks and the groups' accumulators cleared: fkCheck, before the
    // barrier ahead of this.)
    if (lane == 0u) gsUniformOpen = 0u;
    sync();
    for (uint v = lane, vStop = EB_END(1053, v, nv, LANES); v < vStop; v += LANES)
    {
        uint g = fhGroup(v);
        if (gAcc[fkAcc(v, FH_STALE)].load() != 0 || !fhListed(v)) gAcc[fhGroupAt(g, 7u)].store(1);
        // (A giant triangle in its last throttle step, fhGiant.)
        if (gAcc[fkAcc(v, FH_GIANT)].load() == int(FH_TAG | gNext[fkCtl(FK_PASS)])) gAcc[fhGroupAt(g, 6u)].store(1);
        for (uint k = 0u; k < 3u; k++) gAcc[fhGroupAt(g, k)].add(gAcc[fkAcc(v, FH_SUM + k)].load());
        gAcc[fhGroupAt(g, 3u)].add(int(fkSampled(v)));
    }
    if (lane == 0u) gsUniformOpen = 0u;
    sync();
    bool any = false;
    bool giant = false;
    for (uint v = lane, vStop = EB_END(1054, v, nv, LANES); v < vStop; v += LANES)
    {
        uint g = fhGroup(v);
        bool build = total != 0u && gAcc[fhGroupAt(g, 7u)].load() != 0;
        if (build && gAcc[fhGroupAt(g, 6u)].load() != 0) giant = true;
        gAcc[fkAcc(v, FH_BUILT)].store(build ? 1 : 0);
        float3 r = float3(0.0, 0.0, 0.0);
        int c = gAcc[fhGroupAt(g, 3u)].load();
        if (!build && c > 0)
        {
            r = float3(float(gAcc[fhGroupAt(g, 0u)].load()), float(gAcc[fhGroupAt(g, 1u)].load()), float(gAcc[fhGroupAt(g, 2u)].load()))
                / (float(c) * FH_FIX);
        }
        uint3 rb = asuint(r);
        uint m = fkMean(v, 0u);
        gNext[m] = rb.x;
        gNext[m + 1u] = rb.y;
        gNext[m + 2u] = rb.z;
        for (uint k = 0u; k < 3u; k++) gAcc[fkAcc(v, FH_SUM + k)].store(0);
        if (build) any = true;
    }
    if (any) gsUniformOpen = 1u;
    sync();
    // (A stale group with a giant triangle: today's front this pass for every group, nothing built
    // and every stale mark kept (a build's section clears its vehicles'), so the pass costs today's
    // front and no build that would end past its room; seen again each pass. A choice of path.)
    if (giant) gsUniformOpen = 2u;
    sync();
    uint open = splitUniform(lane, gsUniformOpen);
    if (open == 2u)
    {
        for (uint v = lane, vStop = EB_END(1060, v, nv, LANES); v < vStop; v += LANES) gAcc[fkAcc(v, FH_BUILT)].store(0);
    }
    uint mode = splitUniform(lane, total == 0u || open == 2u ? FK_OFF : (open != 0u ? FK_BUILD : FK_REUSE));
    if (lane == 0u)
    {
        gNext[fkCtl(FK_PASS)] += 1u;
        // (Thrashing, a choice of path: a decaying count of the passes that built (FH_THRASH_UNIT
        // each, an eighth off a pass) past FH_THRASH, about 45 % of the passes building: a build
        // costs about today's front, so today's front for FH_THRASH_WAIT passes.)
        if (mode != FK_OFF)
        {
            int s = gAcc[fhCheckAt(2u)].load();
            s = s - (s >> 3) + (mode == FK_BUILD ? FH_THRASH_UNIT : 0);
            if (s > FH_THRASH)
            {
                s = 0;
                gAcc[fhCheckAt(1u)].store(int(FK_THRASH_WAIT));
            }
            gAcc[fhCheckAt(2u)].store(s);
        }
    }
    return mode;
}

// After a build's walk (every lane; uniform): an owner past its region (fkKeepPair voided its list)
// makes this pass FK_OVER: the built owners' pairs are tested in the walk's own boxes and their lists
// void (no count kept), the others' kept pairs as every pass. Returns whether.
bool fhOver(uint lane)
{
    if (splitUniform(lane, gAcc[fkAccCtl(2u)].load() != 0 ? 1u : 0u) == 0u) return false;
    for (uint v = lane, vStop = EB_END(1058, v, gP.vehicles, LANES); v < vStop; v += LANES)
    {
        if (!fhRebuilt(v)) continue;
        gAcc[fkAcc(v, FK_PAIRS)].store(0);
        gNext[vvTriPairsAt(v) + 1u] = 0u;
    }
    return true;
}
#endif
