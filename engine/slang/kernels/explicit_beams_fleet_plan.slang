#ifdef EB_FLEET_PLAN
// Threads the walk aims at: a listed triangle's cells or candidates in as many parts as
// fit (at most 64), the same pairs listed whatever the count.
static const uint FL_WALK_THREADS = 128u * LANES;
uint flWorkgroups(uint threads) { return (threads + LANES - 1u) / LANES; }

void fleetPlan(uint lane, uint word)
{
    uint s = word & SPLIT_STEP;
    uint nv = gP.vehicles;
    if ((word & (SPLIT_TESTS | SPLIT_LEVELS)) == 0u)
    {
        // After the scans: the owners' parts of the fleet-wide run, the prefix of their
        // offered counts; past the run's room no owner is offered anything this step
        // (FL_ERR_RUN: the pass is cut short, loudly).
        // (Whether the members' rest tracked this pass's nodes: fkTrackIdle reads the last
        // pass's offered total, which the prefix below replaces.)
        bool untracked = fkTrackInRest() && fkTrackIdle();
        if (lane == 0u) gAcc[flCtl(FL_CTL_BIG)].store(0);
        flPrefix(0u, FL_OFFERED, lane);
        uint total = splitUniform(lane, gNext[flPrefixAt(0u, nv)]);
        if (total > vvRoomCp())
        {
            for (uint v = lane, vStop = EB_END(379, v, nv, LANES); v < vStop; v += LANES) gAcc[flOwn(v) + FL_OFFERED].store(0);
            if (lane == 0u) flError(FL_ERR_RUN);
            flPrefix(0u, FL_OFFERED, lane);
        }
        // Each owner's records of the step; whether any owner resets (its triangles'
        // throttles then change even when nothing is offered: gsUniformOpen, free here).
        if (lane == 0u) gsUniformOpen = 0u;
        sync();
        bool resets = false;
        for (uint v = lane, vStop = EB_END(380, v, nv, LANES); v < vStop; v += LANES)
        {
            if (!flVehicleOn(v)) continue;
            flOwnerPlan(v, flParity(v, s));
            if (gAcc[flOwn(v) + FL_RESET].load() != 0 || gAcc[flOwn(v) + FL_FIX].load() != 0) resets = true;
        }
        if (resets) gsUniformOpen = 1u;
        // (The kept candidates' checks of the pass, beside the owners' records: fkDecide
        // reads their result after this barrier.)
        // (Nothing offered: the pass decides nothing, fkDecide.)
        if (fkOn() && (total != 0u || fhOn())) fkCheck(lane);
        sync();
        uint anyReset = gsUniformOpen;
        // The kept candidates' mode of the pass (PERF_FLEET_KEEP). A pass that reuses
        // them runs their tests where the grids' offsets were (the tests' module, the
        // step word alone) and nothing after; a build sizes the grids and the sorted copy
        // by its own run, and its tests are the listed pairs' dispatch.
        uint mode = FK_OFF;
        // (PERF_FLEET_HOIST: the stale groups built, explicit_beams_fleet_hoist.slang.)
        if (fkOn()) mode = fkDecide(lane, untracked, total);
        if (lane == 0u)
        {
            uint offered = gNext[flPrefixAt(0u, nv)];
            uint on = offered != 0u ? 1u : 0u;
            uint any = (offered != 0u || anyReset != 0u) ? 1u : 0u;
            uint grids = on * nv;
            uint sort = flWorkgroups(offered);
            if (mode == FK_REUSE)
            {
                grids = flWorkgroups(gNext[fkPrefix(nv)]);
                sort = 0u;
                on = 0u;
            }
            if (mode == FK_BUILD) sort = flWorkgroups(gNext[fkRun(nv)]);
            gArgs[FL_ARGS_ELEMENTS] = any * flWorkgroups(max(max(gP.totalTris, gNext[flPrefixAt(4u, nv)]), mode == FK_BUILD ? gP.totalNodes : 0u));
            gArgs[FL_ARGS_ELEMENTS + 1u] = 1u;
            gArgs[FL_ARGS_ELEMENTS + 2u] = 1u;
            gArgs[FL_ARGS_GRIDS] = grids;
            gArgs[FL_ARGS_GRIDS + 1u] = 1u;
            gArgs[FL_ARGS_GRIDS + 2u] = 1u;
            gArgs[FL_ARGS_SORT] = sort;
            gArgs[FL_ARGS_SORT + 1u] = 1u;
            gArgs[FL_ARGS_SORT + 2u] = 1u;
            gArgs[FL_ARGS_ONE] = on;
            gArgs[FL_ARGS_ONE + 1u] = 1u;
            gArgs[FL_ARGS_ONE + 2u] = 1u;
        }
        return;
    }
    // (The kept candidates' mode, uniform. A build: the walk a thread a part of every
    // triangle; then the kept pairs' prefix, their threads, and whether an owner's list
    // is past its room: then the pairs' dispatch walks again with its tests (the walk's own boxes),
    // a part of a listed triangle a thread, and the list is not kept.)
    uint mode = splitUniform(lane, fkMode());
    if (mode == FK_BUILD && (word & SPLIT_TESTS) != 0u)
    {
        // (The listed triangles' prefix, as today's front has it: a build past an owner's
        // room walks its tests over them.)
        flPrefix(1u, FL_LISTED, lane);
        if (lane == 0u)
        {
            // (No owner with a candidate: no walk.)
            uint any = 0u;
            for (uint v = 0u, vStop = EB_END(381, v, nv, 1u); v < vStop; v++) any += fkCands(v);
            uint subs = clamp(FL_WALK_THREADS / max(gP.totalTris, 1u), 1u, 64u);
            // A build that would be past an owner's room again: the candidates of the last
            // build past it (FK_SUBS above its 7 bits), and no fewer now. No listing (the
            // list would be void): the pass goes as one past the room, its tests in the
            // walk's own boxes. (A choice of path alone: those tests are exact either way;
            // repeated, a pile's every build attempt listed 32,767 pairs to throw away.)
            uint over = gNext[fkCtl(FK_SUBS)] >> 7u;
            bool skip = over != 0u && any >= over;
            if (skip) gAcc[fkAccCtl(2u)].store(2);
            gNext[fkCtl(FK_SUBS)] = subs | (over << 7u);
            gArgs2[FL_ARGS2_WALK] = any != 0u && !skip ? flWorkgroups(gP.totalTris * subs) : 0u;
            gArgs2[FL_ARGS2_WALK + 1u] = 1u;
            gArgs2[FL_ARGS2_WALK + 2u] = 1u;
        }
        return;
    }
    if (mode == FK_BUILD)
    {
        // (PERF_FLEET_HOIST: an owner past its region, the built owners' lists void; the others'
        // kept pairs are tested beside the walk's boxes, fleetWideTests.)
        bool hoistOver = fhOn() && fhOver(lane);
        flPrefix(FK_ROW_PAIRS, FK_W_PAIRS, lane);
        if (lane == 0u)
        {
            uint most = 0u;
            for (uint v = 0u, vStop = EB_END(382, v, nv, 1u); v < vStop; v++) most = max(most, uint(gAcc[fkAcc(v, FK_PAIRS)].load()));
            uint total = gNext[fkPrefix(nv)];
            gNext[fkCtl(FK_MOST)] = max(gNext[fkCtl(FK_MOST)], most);
            uint cands = 0u;
            for (uint v = 0u, vStop = EB_END(383, v, nv, 1u); v < vStop; v++) cands += fkCands(v);
            uint subs = gNext[fkCtl(FK_SUBS)] & 127u;
            if (gAcc[fkAccCtl(2u)].load() != 0)
            {
                gNext[fkCtl(FK_MODE)] = FK_OVER;
                // (Its tests: each listed triangle in parts, as today's walk: FK_SUBS's low
                // bits now the parts. The candidates this time above them: the next build
                // with no fewer skips its listing.)
                uint listed = gNext[flPrefixAt(1u, nv)];
                uint parts = clamp(FL_WALK_THREADS / max(listed, 1u), 1u, 64u);
                total = listed * parts;
                // (Only when the fleet's room itself was past: an owner past its share
                // has its count in the next build's shares.)
                uint listedAll = 0u;
                for (uint v = 0u, vStop = EB_END(384, v, nv, 1u); v < vStop; v++) listedAll += min(uint(gAcc[fkAcc(v, FK_PAIRS)].load()), fkRoom());
                bool pastRoom = listedAll > fkRoom() || gAcc[fkAccCtl(2u)].load() == 2;
                gNext[fkCtl(FK_SUBS)] = parts | (pastRoom ? min(max(cands, 1u), 0x1FFFFFFu) << 7u : 0u);
                // (Past the fleet's room, or the third time in a row: the backoff. Past an
                // owner's share alone: a build again two passes on, with the shares the
                // counts now ask for.)
                uint streak = gNext[fkCtl(FK_WAIT)] >> 16u;
                if (hoistOver && fhGiantAny()) gAcc[fhGiantCostAt()].store(gAcc[fhGiantCostAt()].load() & 15);
                if (hoistOver)
                {
                    total += gNext[fkPrefix(nv)];
                    gNext[fkCtl(FK_SUBS)] = parts;
                    // (Its own backoff, doubling to 16 times with each build past a room in a row.)
                    int streak = min(gAcc[fhCheckAt(3u)].load(), 4);
                    gAcc[fhCheckAt(1u)].store(int(FK_BACKOFF) << streak);
                    gAcc[fhCheckAt(3u)].store(streak + 1);
                }
                else if (pastRoom || streak >= 3u) fkBackoff();
                else gNext[fkCtl(FK_WAIT)] = ((streak + 1u) << 16u) | 2u;
            }
            else
            {
                if (hoistOver == false && fhOn()) gAcc[fhCheckAt(3u)].store(0);
                // (FH_GIANT_ANY: a costly giant build, fhGiantCostAt.)
                if (fhOn() && fhGiantAny())
                {
                    int c = gAcc[fhGiantCostAt()].load();
                    int g = c & 15;
                    if ((c >> 4) != 0)
                    {
                        if ((c >> 4) > FH_GIANT_PAIRS)
                        {
                            g = min(g + 1, FH_GIANT_TRIES);
                            gAcc[fhCheckAt(1u)].max(int(FK_BACKOFF) << g);
                        }
                        else g = 0;
                    }
                    gAcc[fhGiantCostAt()].store(g);
                }
                gNext[fkCtl(FK_SUBS)] = subs;
                // (Valid, and the pass it was built in: FK_PASS counts from 1 here.)
                gNext[fkCtl(FK_VALID)] = max(gNext[fkCtl(FK_PASS)], 1u);
                gNext[fkCtl(FK_WAIT)] = 0u;
                gNext[fkCtl(FK_BUILDS)] += 1u;
                gNext[fkCtl(FK_KEPT)] += total;
            }
            gArgs2[FL_ARGS2_PAIRS] = flWorkgroups(total);
            gArgs2[FL_ARGS2_PAIRS + 1u] = 1u;
            gArgs2[FL_ARGS2_PAIRS + 2u] = 1u;
        }
        return;
    }
    if ((word & SPLIT_TESTS) != 0u)
    {
        // After the gather: the listed triangles' prefix and the walk's threads.
        flPrefix(1u, FL_LISTED, lane);
        if (lane == 0u)
        {
            uint listed = gNext[flPrefixAt(1u, nv)];
            uint subs = clamp(FL_WALK_THREADS / max(listed, 1u), 1u, 64u);
            gNext[flCtlNext(0u)] = subs;
            // (The big triangles' threads after the listed ones': flWalkBig.)
            uint big = flWalkBox() ? min(uint(gAcc[flCtl(FL_CTL_BIG)].load()), gP.totalTris) : 0u;
            gNext[flCtlNext(FL_NEXT_BIG)] = big;
            gArgs2[FL_ARGS2_WALK] = flWorkgroups(listed * subs + big * FL_BIG_PARTS);
            gArgs2[FL_ARGS2_WALK + 1u] = 1u;
            gArgs2[FL_ARGS2_WALK + 2u] = 1u;
        }
        return;
    }
    // After the walk: the listed pairs' prefix and the pairs' threads (an owner past its
    // list's room tests its listed triangles inline there, each in `parts` threads as the
    // walk splits them: flWalkOver).
    flPrefix(2u, FL_PAIRS, lane);
    if (lane == 0u)
    {
        uint overListed = 0u;
        for (uint v = 0u, vStop = EB_END(385, v, nv, 1u); v < vStop; v++)
        {
            if (uint(gAcc[flOwn(v) + FL_PAIRS].load()) > TRI_PAIR_CAP) overListed += gNext[flPrefixAt(1u, v + 1u)] - gNext[flPrefixAt(1u, v)];
        }
        // (0: no owner past its room. A torn panel's triangle stretched hundreds of metres
        // across a pile lists thousands of pairs: one thread a triangle was its owner's
        // every candidate in a chain, 7.6 ms a pass, mountain20-spikes.md.)
        uint parts = overListed != 0u ? clamp(FL_WALK_THREADS / overListed, 1u, 64u) : 0u;
        gNext[flCtlNext(1u)] = parts;
        // (After them the big triangles' FL_BIG_PARTS threads each, as the walk's:
        // flPairsOver.)
        uint big = parts != 0u ? gNext[flCtlNext(FL_NEXT_BIG)] : 0u;
        gArgs2[FL_ARGS2_PAIRS] = flWorkgroups(max(gNext[flPrefixAt(2u, nv)], overListed * parts + big * FL_BIG_PARTS));
        gArgs2[FL_ARGS2_PAIRS + 1u] = 1u;
        gArgs2[FL_ARGS2_PAIRS + 2u] = 1u;
    }
}

// The later plans (SPLIT_TESTS, SPLIT_LEVELS: the listed triangles' and the listed pairs'
// prefixes) launched directly, one workgroup, with the first arguments at binding 10 in
// place of the spare (a WebGPU host's direct-dispatch switch: an indirect launch costs a
// browser a validation pass, empty or not). That host marks its first arguments' buffer
// (word FL_ARGS_ONE + 3, which no kernel writes; the spare's is 0), and the workgroup
// returns at once where the indirect launch would have had no workgroup (FL_ARGS_ONE's
// count 0), before anything is read or written: the same work, so the same results. Launched
// indirectly (every other host) the spare is bound and it never returns here.
bool fleetPlanDirectIdle(uint lane)
{
    uint idle = gArgs[FL_ARGS_ONE + 3u] != 0u && gArgs[FL_ARGS_ONE] == 0u ? 1u : 0u;
    return splitUniform(lane, idle) != 0u;
}

[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_fleet_plan(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    // (The levels across the GPU's plan: stage 3c below.)
    if ((gP.pad2 & 0xF0000000u) == SPLIT_LV)
    {
        fleetLevelsPlan(lid.x, gP.pad2);
        ebLoopCapFlush();
        return;
    }
    if ((gP.pad2 & (SPLIT_TESTS | SPLIT_LEVELS)) != 0u && fleetPlanDirectIdle(lid.x)) return;
    // (PERF_FLEET_FUSE: the pairs' scans in this workgroup first; not with the kept
    // candidates, whose scans' dispatch also tracks every node: fuseScansOn.)
    if (fuseScansOn() && (gP.pad2 & (SPLIT_TESTS | SPLIT_LEVELS)) == 0u) fuseScans(lid.x, gP.pad2 & SPLIT_STEP);
    fleetPlan(lid.x, gP.pad2);
    ebLoopCapFlush();
}
#endif

#ifdef EB_VV_GLOBAL
// The tests' module over every owner (PERF_FLEET_FRONT). The step word alone: workgroup g
// is vehicle g's, its grid's offsets (every lane; uniform). SPLIT_TESTS: thread tid of the
// walk (a part of a listed triangle); SPLIT_LEVELS: of the listed pairs.
void fleetWideTests(uint g, uint lane, uint word)
{
    uint nv = gP.vehicles;
    uint tid = g * LANES + lane;
    if ((word & (SPLIT_TESTS | SPLIT_LEVELS)) == 0u)
    {
        // (The kept candidates, the mode the word's top bits: a pass that reuses them
        // tests them here, a thread a kept pair; a build's grids are of its own run.)
        uint mode = fkMode();
        uint count = 0u;
        if (g < nv) count = mode == FK_BUILD ? gNext[fkRun(g + 1u)] - gNext[fkRun(g)] : uint(gAcc[flOwn(g) + FL_OFFERED].load());
        uint packed = splitUniform(lane, (mode << 30) | min(count, 0x3FFFFFFFu));
        // (PERF_FLEET_HOIST: a build's records of vehicle g's nodes.)
        if ((packed >> 30) == FK_BUILD && g < nv && fhOn()) fhVehicleRecords(g, lane);
        if ((packed >> 30) == FK_REUSE)
        {
            fkTest(tid);
            return;
        }
        if ((packed & 0x3FFFFFFFu) != 0u)
        {
            flOffsets(g, lane);
            // (PERF_FLEET_FUSE: the owner's sorted copy here, explicit_beams_fleet_hitlat.slang;
            // a build's of its own run.)
            // (A pile's build, PERF_FLEET_KEEP_PILE: its copy at the fleet room's offsets.)
            if (flFuseOn() && (packed >> 30) == FK_BUILD && fkPile()) fkPileSortCands(g, lane);
            else if (flFuseOn()) fuseSortCands(g, lane, (packed >> 30) == FK_BUILD);
        }
        return;
    }
    uint listed = gNext[flPrefixAt(1u, nv)];
    {
        uint mode = fkMode();
        if (mode == FK_BUILD || mode == FK_OVER)
        {
            if ((word & SPLIT_LEVELS) != 0u && mode == FK_BUILD)
            {
                fkTest(tid);
                return;
            }
            // (The build's walk, a part of every triangle a thread; or past an owner's room,
            // the tests of listed triangle q's part, as flWalk's. One call: fkWalk is large.)
            bool test = (word & SPLIT_LEVELS) != 0u;
            uint subs = gNext[fkCtl(FK_SUBS)] & 127u;
            // (PERF_FLEET_HOIST past an owner's region: after the walk's tests, the kept pairs of
            // the owners not built this pass, fhOver.)
            if (test && fhOn() && tid >= listed * subs)
            {
                fkTest(tid - listed * subs);
                return;
            }
            if (subs == 0u || tid >= (test ? listed : gP.totalTris) * subs) return;
            uint gt = tid / subs;
            if (test)
            {
                uint va = flFindAt(flPrefixAt(1u, 0u), gt);
                uint triOff = gStatic[va * 4u + 1u].x;
                gt = triOff + gNext[vvTestedAt(triOff + gt - gNext[flPrefixAt(1u, va)])];
            }
            fkWalk(gt, tid % subs, subs, test);
            return;
        }
    }
    if ((word & SPLIT_LEVELS) == 0u)
    {
        uint subs = gNext[flCtlNext(0u)];
        if (subs == 0u) return;
        if (tid >= listed * subs)
        {
            uint j = tid - listed * subs;
            if (j < gNext[flCtlNext(FL_NEXT_BIG)] * FL_BIG_PARTS) flWalkBig(gNext[flListAt(j / FL_BIG_PARTS)], j % FL_BIG_PARTS);
            return;
        }
        uint q = tid / subs;
        uint va = flFindAt(flPrefixAt(1u, 0u), q);
        flWalk(va, q - gNext[flPrefixAt(1u, va)], tid % subs, subs);
        return;
    }
    if (tid < gNext[flPrefixAt(2u, nv)])
    {
        uint va = flFindAt(flPrefixAt(2u, 0u), tid);
        flPairTest(va, tid - gNext[flPrefixAt(2u, va)]);
    }
    uint parts = gNext[flCtlNext(1u)];
    if (parts != 0u) flPairsOver(tid, parts);
}

// Thread tid of the inline tests of the owners past their pair list's room (`parts`
// from the plan; mountain20-spikes.md): first their listed triangles, `parts` threads a
// triangle in vehicle order (the cells or candidates split as the walk's parts split
// them), then the walk's big triangles (flListAt), FL_BIG_PARTS threads each, an owner
// past its room's alone. A big triangle (its stored mark, flWalkBox) is its threads'
// and skipped by the first ones, as the walk does: every (triangle, candidate) of such an
// owner tested once, the same tests as one thread a triangle.
void flPairsOver(uint tid, uint parts)
{
    uint nv = gP.vehicles;
    uint j = tid;
    uint va = 0u;
    uint gt = 0u;
    uint sub = 0u;
    uint subs = 0u;
    bool listed = false;
    for (uint v = 0u, vStop = EB_END(1201, v, nv, 1u); v < vStop; v++)
    {
        if (uint(gAcc[flOwn(v) + FL_PAIRS].load()) <= TRI_PAIR_CAP) continue;
        uint n = (gNext[flPrefixAt(1u, v + 1u)] - gNext[flPrefixAt(1u, v)]) * parts;
        if (j < n)
        {
            uint triOff = gStatic[v * 4u + 1u].x;
            va = v;
            gt = triOff + gNext[vvTestedAt(triOff + j / parts)];
            sub = j % parts;
            subs = parts;
            listed = true;
            break;
        }
        j -= n;
    }
    if (listed)
    {
        // (A big triangle is its own threads', below.)
        if (flWalkBox() && (gNext[fkListed(gt)] & 2u) != 0u) return;
    }
    else
    {
        if (j >= gNext[flCtlNext(FL_NEXT_BIG)] * FL_BIG_PARTS) return;
        gt = gNext[flListAt(j / FL_BIG_PARTS)];
        va = gStatic[gP.triBase + gt].w;
        if (uint(gAcc[flOwn(va) + FL_PAIRS].load()) <= TRI_PAIR_CAP) return;
        sub = j % FL_BIG_PARTS;
        subs = FL_BIG_PARTS;
    }
    // (One call site: the compilers inline every call.)
    gFl = 1u;
    gFlV = va;
    vvTriangleCandsGrid(0u, va, gt, sub, subs, 0u, uint(gAcc[flOwn(va) + FL_OFFERED].load()), flCands(va),
                        asfloat(gStatic[va * 4u + 3u].z));
    gFl = 0u;
}
#endif

// Stage 3c: the levels across the GPU (PERF_FLEET_LEVELS).
#include "explicit_beams_fleet_levels.slang"
// One hit's latency in the levels; the front's fused dispatches.
#include "explicit_beams_fleet_hitlat.slang"
// A group's levels with each hit worked out once.
#include "explicit_beams_fleet_once.slang"
