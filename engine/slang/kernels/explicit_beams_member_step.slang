// --- A grouped member's step with its drive beside its node phase (self split with vehicle
// contact: explicit_beams_split_member in the explicit_beams_selfsplit_member_vv modules) ---
// memberStepHead is contactMemberStepHeadPhase (explicit_beams_groups.slang) for this module
// alone, with the member's drive (splitDrive) inside it. With `ov` on (splitMemberHead: a step
// with the drive, not the rest's half; MEMBER_TYRES_SERIAL_PAD clear), the drive runs beside
// the node phase: the lanes past the drive's SIMD group (MEMBER_DRIVE_LANES) update the nodes
// the drive does not read (memberTyreNode), then the drive's barrier, then the other nodes.
// The drive (wheel context, rays, bars, tyres, end) reads, of this vehicle's nodes, only its
// frame's three nodes and each wheel's hub nodes (drvCtx, drvHub, drvAxle, drvForceNow:
// positions, velocities, masses, force slots, incidence entries, contact sums), and writes
// only those hubs' contact sums (accAdd), its scratch and its own records; a node update
// reads and writes its own node's words, the group words (read) and its beams' break marks,
// which the drive's sums read only when marking (they do not). The coupling's step ends at a
// barrier before this head. So every node update and the drive read and write the same words
// as before: the same results bit for bit. docs/measurements/perf-burn-down.md, "The grouped
// car's own step".

// The drive's lanes (its tyres on lanes below DRV_MAX_WHEELS) rounded up to a 32-lane SIMD
// group: lanes sharing a group with the tyres would run their node updates after them.
static const uint MEMBER_DRIVE_LANES = 32u;

// The word after the beam order's bit 14 (explicit_plan/carried.rs MEMBER_TYRES_SERIAL_PAD):
// the drive before the node phase, as before (measurement and `--ab-switch tyresserial`).
bool memberTyresBesideOn() { return (gP.beamOrderPad0 & 0x00004000u) == 0u; }

// Whether this step's drive reads node i (local) of vehicle v: its frame's three nodes and
// its wheels' hub nodes (drvCtx; the hubs as drvHub and drvAxle name them).
bool memberTyreNode(uint v, uint i)
{
    uint vr = driveBase(v);
    uint4 c2 = gMisc[vr + 2u];
    bool hit = i == c2.y || i == c2.z || i == c2.w;
    uint nw = min(c2.x, DRV_MAX_WHEELS);
    for (uint k = 0u, kStop = EB_END(1478, k, nw, 1u); k < kStop; k++)
    {
        uint4 w0 = gMisc[vr + DRV_VEH + k * DRV_WHEEL];
        hit = hit || i == w0.x || i == w0.y;
    }
    return hit;
}

// The nodes lane `lane` updates in stage `sel` of memberStepHead's node phase, as (first,
// b, d, n): n nodes, the lane's own index first when `first` is 1, then b, b + d, ...
// sel 0: every node, a lane each LANES apart (contactMemberStepHeadPhase's loop). sel 1
// (beside the tyres): the lane's own index from MEMBER_DRIVE_LANES on, unless the drive reads it.
// sel 2 (after the drive): the lane's own index below MEMBER_DRIVE_LANES or read by the drive,
// and the nodes past LANES spread over the lanes from MEMBER_DRIVE_LANES on, the last lane first
// (the drive's nodes, often a car's first, then seldom get a second node). Each node once.
uint4 memberNodeLanes(uint sel, uint lane, uint n, bool tyreNode)
{
    uint w = MEMBER_DRIVE_LANES;
    bool own = lane < n && (sel == 0u || (sel == 1u ? lane >= w && !tyreNode : lane < w || tyreNode));
    uint b = sel == 0u ? lane + LANES : LANES + (LANES - 1u - lane);
    uint d = sel == 0u ? LANES : LANES - w;
    uint rest = (sel == 0u || (sel == 2u && lane >= w)) && b < n ? 1u + (n - 1u - b) / d : 0u;
    return uint4(own ? 1u : 0u, b, d, (own ? 1u : 0u) + rest);
}

// The node updates of memberStepHead's stage `sel` (memberNodeLanes) on lane `lane`.
void memberNodes(uint v, uint lane, uint s, uint sel, bool tyreNode)
{
    uint4 r0 = gStatic[v * 4u];
    uint4 r1 = gStatic[v * 4u + 1u];
    uint4 r2 = gStatic[v * 4u + 2u];
    uint4 r3 = gStatic[v * 4u + 3u];
    uint nodeOff = r0.x;
    uint flagsV = r3.x;
    uint4 misc = gMisc[v];
    float3 origin = asfloat(misc.xyz);
    uint step = misc.w + s;
    bool centredV = gP.centredDv != 0u && (flagsV & FLAG_CENTRED) != 0u;
    uint4 at = memberNodeLanes(sel, lane, r0.y, tyreNode);
    for (uint q = 0u, qStop = EB_END(1477, q, at.w, 1u); q < qStop; q++)
    {
        uint i = at.x != 0u && q == 0u ? lane : at.y + (q - at.x) * at.z;
        if (centredV && (flagsV & FLAG_CENTRED_OBJECTIVE) != 0u) centredKeep(nodeOff + i);
        float3 v0 = centredV ? gNodes[(nodeOff + i) * 3u + 1u].xyz : float3(0.0, 0.0, 0.0);
        nodeUpdate(nodeOff + i, gStatic[gP.nodeInfoBase + nodeOff + i], v, i, step, origin, flagsV,
                   asfloat(r3.y), r1.z, r1.w, r0.z, r2.z, r2.w, true);
        if (centredV) centredDelta(nodeOff + i, v0);
    }
}

// Member v's step s up to its tail (contactMemberStepHeadPhase's contract), its drive
// (splitDrive with `driveOn` and `ahead`; not in phase 2) inside.
uint memberStepHead(uint v, uint lane, uint s, bool first, uint phase, out MemberTail t, uint driveOn, bool ahead, bool ov)
{
    t.v = v;
    t.s = s;
#ifdef EB_SOLO_STEP
    // The pair list kept over the frame's steps (PERF_MEMBER_LIST): none at the frame's
    // first step, else its state as the member's last step left it.
    bool keep = (gP.perfFlags & PERF_MEMBER_LIST) != 0u && pairReuseOn();
#else
    bool keep = false;
#endif
    // The prologue, then (`ov`) the nodes the drive does not read on the lanes from
    // MEMBER_DRIVE_LANES on (memberTyreNode) beside the drive, then the other nodes (`ov`
    // off: every node). The prologue before the drive, which contactMemberStepHeadPhase's
    // caller ran first: the drive reads and writes none of its words (the member list and
    // tested count in workgroup memory, the vehicles' counters, the continuous contact's
    // start positions and the contact offsets) and it reads none of the drive's. One call
    // site of the drive and of the node update (the compilers inline every call).
#ifdef EB_SOLO_STEP
    if (keep) memberListLoad(v, lane, s);
#endif
    {
        uint4 misc = gMisc[v];
        uint nodeOff = gStatic[v * 4u].x;
        uint nodeCount = gStatic[v * 4u].y;
        if (lane == 0u)
        {
            gsTestedCount[(misc.w + s) & 1u].store(0u);
#ifndef EB_SOLO_STEP
            if (first) vvClearCounters();
#endif
        }
        sync();
        // Continuous contact: the step's start positions (relative to the origin), for its pass.
        if (phase == 1u && gP.cc != 0u)
        {
            for (uint i = lane, iStop = EB_END(1463, i, nodeCount, LANES); i < iStop; i += LANES)
                gBeams[gStatic[gP.cc].x + 6u * (nodeOff + i)] = gNodes[(nodeOff + i) * 3u];
            // (The contact offsets at the step's start, which the pass reads: every step's
            // member computes them at its end; before the run's first step, here.)
            // (Uniform for Chrome: the step count is read from storage.)
            sync();
            if (lane == 0u) gsUniformLanes = gP.offsetBase != 0u && misc.w + s == 0u ? 1u : 0u;
            sync();
            uint first = gsUniformLanes;
            sync();
            if (first != 0u)
            {
                contactOffsets(v, lane, LANES);
                sync();
            }
        }
    }
    if (phase != 2u)
    {
        bool tyreNode = ov && lane >= MEMBER_DRIVE_LANES && lane < gStatic[v * 4u].y && memberTyreNode(v, lane);
        // (A loop, so one call site of each: stage 1 with `ov`, then the drive and stage 2,
        // or stage 0 alone.)
        for (uint k = ov ? 1u : 2u; k < 3u; k++)
        {
            if (k == 2u) splitDrive(v, lane, s, driveOn, ahead);
            memberNodes(v, lane, s, ov ? k : 0u, tyreNode);
        }
    }
    uint4 r0 = gStatic[v * 4u];
    uint4 r1 = gStatic[v * 4u + 1u];
    uint4 r2 = gStatic[v * 4u + 2u];
    uint4 r3 = gStatic[v * 4u + 3u];
    uint nodeOff = r0.x;
    uint nodeCount = r0.y;
    uint beamOff = r0.z;
    uint beamCount = r0.w;
    uint triOff = r1.x;
    uint triCount = r1.y;
    uint boxOff = r1.z;
    uint boxCount = r1.w;
    uint candOff = r2.x;
    uint candCount = noPositionSteps(v) ? 0u : r2.y;
    uint groupOff = r2.z;
    uint groupCount = r2.w;
    uint flagsV = r3.x;
    float ground = asfloat(r3.y);
    float range = selfRangeOf(v, asfloat(r3.z));
    float cell = asfloat(r3.w);
    bool fast = (flagsV & FLAG_FAST_INV_SQRT) != 0u;
#ifdef EB_AERO
    uint4 aero0 = gStatic[gP.aeroBase + v * 3u];
    uint4 aero1 = gStatic[gP.aeroBase + v * 3u + 1u];
    uint4 aero2 = gStatic[gP.aeroBase + v * 3u + 2u];
#endif
    uint4 misc = gMisc[v];
    float3 origin = asfloat(misc.xyz);
    uint step = misc.w + s;
    uint parity = step & 1u;
    bool pending = gMisc[vvRec(v, VV_FLAGS)].w != 0u;
    if (phase != 2u)
    {
        // The contact pass's box of this step (the other parity's keys cleared for the
        // next step), and the frame bounds check. (With `ov` a lane's nodes are not the
        // ones memberBox reads back: a barrier first.)
        if (lane < 6u) gAcc[vvBoxKey(v, parity ^ 1u) + lane].store(lane < 3u ? VV_INT_MAX : VV_INT_MIN);
        if (ov) sync();
        memberBox(v, nodeOff, nodeCount, origin, parity, lane, LANES);
    }
    if (gP.centredDv != 0u && phase != 2u)
    {
        centredPhase(flagsV, nodeOff, nodeCount, beamOff, beamCount, groupOff, groupCount, step, lane, LANES);
        if ((flagsV & FLAG_CENTRED) != 0u) memberBox(v, nodeOff, nodeCount, origin, parity, lane, LANES);
    }
    if (phase == 1u) return 0u;
#ifdef EB_SOLO_STEP
    if (keep) pairReuseTrack(nodeOff, nodeCount, lane);
#endif
    for (uint g = lane, gStop = EB_END(1464, g, groupCount, LANES); g < gStop; g += LANES) gGroups[groupSlot(parity, groupOff, g)].store(NO_GROUP);
    if (candCount > 0u)
    {
        for (uint t = lane, tStop = EB_END(1465, t, triCount, LANES); t < tStop; t += LANES)
        {
            int w = s > 0u ? triangleFinish(triOff + t) : asint(gMisc[gP.vehicles + triOff + t].x);
            if (s > 0u && pending)
            {
                w = 0;
                gMisc[gP.vehicles + triOff + t].x = 0u;
            }
            if (triCount <= TRI_LIST && w <= 0) gsTested[gsTestedCount[parity].add(1u)] = t;
        }
    }
    for (uint b = lane; b < GRID_BUCKETS; b += LANES) gsCount[b].store(0u);
    if (lane == 0u)
    {
        if (keep) gsPairCount.store(0u);
#ifdef EB_SELF_SPLIT
        // (No pairs for the pairs dispatch, no walk, unless this step lists them.)
        if (keep) selfSplitClear(v);
#endif
        gAcc[hitAcc(v)].store(0);
        gAcc[hitAcc(v) + 1u].store(0);
        clipVmaxClear(v, parity);
        gsUniformHits = 0u;
        gsUniformOpen = 0u;
    }
    sync();
    if (lane == 0u) grabApply(nodeOff, nodeCount, origin);
#ifdef EB_AERO
    if (lane == 0u) brakeApply(aero2.z, aero2.w);
#endif
    if (lane == 0u && s > 0u) gMisc[vvRec(v, VV_FLAGS)].w = 0u;
    if (lane == 0u)
    {
        // Bit 0: the grid this step; bit 1: self-collision hits or pending beams
        // possible (selfApply's barriers).
        // Bits 2..3 (PERF_MEMBER_LIST): the grid's pair list this step (pairReuseDecide:
        // 0 the walk, 1 build, 2 reuse).
        uint listed = triCount <= TRI_LIST ? gsTestedCount[parity].load() : triCount;
        uint grid = cell > 0.0 && candCount > 0u && listed * candCount > BRUTE_PAIRS_PER_LANE * LANES ? 1u : 0u;
        uint mode = 0u;
#ifdef EB_SOLO_STEP
        if (keep) mode = pairReuseDecide(v, grid, parity, origin);
#endif
        gsUniformLanes = grid | (triCount > 0u ? 2u : 0u) | (mode << 2);
    }
    if (cell > 0.0)
    {
        for (uint c = lane, cStop = EB_END(1466, c, candCount, LANES); c < cStop; c += LANES)
        {
            float3 p = gNodes[gLists[candOff + c] * 3u].xyz;
            uint b = gridBucket(int3(floor(p / cell)));
            gNext[candOff + c] = b | (gsCount[b].add(1u) << 10);
        }
    }
#ifdef EB_AERO
    for (uint w = lane, wStop = EB_END(1467, w, aero0.y, LANES); w < wStop; w += LANES) wingForces(aero0.x + w, origin);
    if (lane == LANES - 1u && (flagsV & FLAG_FUSEDRAG) != 0u) fuseDrag(aero1, origin, v);
    if ((flagsV & FLAG_KEYS) != 0u)
    {
        for (uint c = lane, cStop = EB_END(1468, c, aero0.w, LANES); c < cStop; c += LANES) commandUpdateKeys(aero0.z + c, v, parity ^ 1u);
    }
    else
    {
        for (uint c = lane, cStop = EB_END(1469, c, aero0.w, LANES); c < cStop; c += LANES) commandUpdate(aero0.z + c);
    }
    sync();
    if (lane == 0u) wingApply(aero0.x, aero0.y);
    if ((flagsV & FLAG_KEYS) != 0u)
    {
        for (uint k = lane; k < KEYS; k += LANES) gNext[keySlot(v, parity ^ 1u, k)] = 0u;
    }
#endif
    for (uint j = lane, jStop = EB_END(1470, j, beamCount, LANES); j < jStop; j += LANES) beamUpdate(beamOff + j, j, fast, groupOff, parity);
    // The grid this step (lane 0's decision above, from the same counts): each tested
    // triangle's geometry of this step for its walk, which loads it (triangleGridWalk,
    // triGeoLoad). Without this fill the walk read whatever the last solo or wide frame
    // left there: stale triangles for every member of a larger group.
    if (gP.triGeo != 0u && cell > 0.0 && candCount > 0u)
    {
        uint listedG = triCount <= TRI_LIST ? gsTestedCount[parity].load() : triCount;
        if (listedG * candCount > BRUTE_PAIRS_PER_LANE * LANES)
        {
            for (uint q = LANES - 1u - lane, qStop = EB_END(1471, q, listedG, LANES); q < qStop; q += LANES)
                triGeoFill(triOff + (triCount <= TRI_LIST ? gsTested[q] : q), origin, range, parity);
        }
    }
    sync();
    uint flagsU = gsUniformLanes;
    uint gridOn = flagsU & 1u;
#ifdef EB_SOLO_STEP
    uint reuse = flagsU >> 2;
#else
    const uint reuse = 0u;
#endif
    if (lane == 0u) resolvePending(v, parity);
    if (gridOn != 0u && reuse != 2u)
    {
        uint per = GRID_BUCKETS / LANES;
        uint block = LANES / GRID_BLOCKS;
        uint sum = 0u;
        for (uint k = 0u, kStop = EB_END(1472, k, per, 1u); k < kStop; k++) sum += gsCount[lane * per + k].load();
        gsPart[lane] = sum;
        sync();
        if (lane < GRID_BLOCKS)
        {
            uint run = 0u;
            for (uint k = 0u, kStop = EB_END(1473, k, block, 1u); k < kStop; k++)
            {
                uint x = gsPart[lane * block + k];
                gsPart[lane * block + k] = run;
                run += x;
            }
            gsBlk[lane] = run;
        }
        sync();
        if (lane == 0u)
        {
            uint run = 0u;
            for (uint k = 0u; k < GRID_BLOCKS; k++)
            {
                uint x = gsBlk[k];
                gsBlk[k] = run;
                run += x;
            }
            gsOff[GRID_BUCKETS] = run;
        }
        sync();
        uint run = gsPart[lane] + gsBlk[lane / block];
        for (uint k = 0u, kStop = EB_END(1474, k, per, 1u); k < kStop; k++)
        {
            gsOff[lane * per + k] = run;
            run += gsCount[lane * per + k].load();
        }
        sync();
        if (cell > 0.0)
        {
            for (uint c = lane, cStop = EB_END(1475, c, candCount, LANES); c < cStop; c += LANES)
            {
                uint br = gNext[candOff + c];
                uint h = gLists[candOff + c];
                gBeams[gP.gridBase + candOff + gsOff[br & (GRID_BUCKETS - 1u)] + (br >> 10)] =
                    float4(gNodes[h * 3u].xyz, asfloat(h));
            }
        }
        sync();
    }
    // One of four tests a step (the walk, its own or past the self split's list; the pieces;
    // the brute pairs; every candidate), from one loop of triangleCandidates (one tryContact).
    bool walk = candCount > 0u && cell > 0.0 && gridOn != 0u;
    bool listedTests = false;
    bool pieces = false;
#ifdef EB_SOLO_STEP
    if (gridOn != 0u && reuse != 0u)
    {
        listedTests = true;
#ifdef EB_SELF_SPLIT
        // The solo step's cut: the build's walk and the listed pairs' tests in the walk
        // and pairs dispatches after this one.
        if (reuse == 1u)
            selfSplitBuild(v, lane, triOff, triCount, nodeOff, nodeCount, origin, range, cell, candOff, candCount, parity);
        uint how = selfSplitTestsHow(v, lane, reuse);
        walk = how == 1u;
        pieces = how == 2u;
#else
        memberListTests(v, lane, reuse, triOff, triCount, nodeOff, nodeCount, origin, range, cell, candOff, candCount,
                        beamOff, groupOff, groupCount, parity);
        walk = false;
#endif
    }
#endif
    // (cmode: 3 the walk, 2 the pieces', 1 the brute pairs', 0 every candidate's.)
    uint cmode = 4u, cN = 0u, ck = 1u, cstride = LANES;
    if (walk)
    {
        cN = (triCount <= TRI_LIST ? gsTestedCount[parity].load() : triCount) * GRID_SUBS;
        ck = GRID_SUBS;
        cmode = 3u;
    }
    else if (pieces)
    {
        cN = piecesBegin(v, lane, ck);
        cN *= ck;
        cmode = 2u;
    }
    else if (!walk && !listedTests && candCount > 0u)
    {
        bool brute = cell > 0.0;
        uint listed = brute && triCount <= TRI_LIST ? gsTestedCount[parity].load() : triCount;
        ck = clamp(LANES / max(listed, 1u), 1u, candCount);
        cstride = (LANES / ck) * ck;
        cN = listed * ck;
        cmode = brute ? 1u : 0u;
    }
    for (uint p = lane, pStop = EB_END(1476, p, cN, cstride); p < pStop && lane < cstride; p += cstride)
    {
        uint q = p / ck;
        uint gt = cmode == 2u ? gNext[pieceVolAt(triOff + q)] : triOff + (cmode % 2u == 1u && triCount <= TRI_LIST ? gsTested[q] : q);
        triangleCandidates(gt, p % ck, ck, origin, range, cell, candOff, candCount, beamOff, groupOff, groupCount, parity,
                           cmode);
    }
    if (pieces && reuse == 1u && lane == 0u && gP.pieceBase != 0u) piecesClearBuild();
#ifdef EB_SELF_SPLIT
    if (keep)
    {
        // The step's rest (its hits applied, the slide nodes) after the walk and pairs
        // dispatches: memberRest.
        sync();
        memberListKeep(v, lane);
        return 0u;
    }
#endif
    t.origin = origin;
    t.range = range;
    t.beamOff = beamOff;
    t.groupOff = groupOff;
    t.groupCount = groupCount;
    t.parity = parity;
    t.flagsV = flagsV;
    return MT_TAIL | ((flagsU & 2u) != 0u ? MT_SYNC | MT_APPLY : 0u) | (keep ? MT_SAVE : 0u);
}
