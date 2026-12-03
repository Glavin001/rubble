// --- Every vehicle's own step on the wide passes under vehicle contact (mwOn) ---
// engine/docs/measurements/vehicle-perf-first-principles.md §8.67 and §8.68;
// engine_exec::explicit_plan::members_wide, the switch PERF2_MEMBERS_WIDE.
// With vehicle contact every vehicle is a member of a contact group (one without partners
// a group of its own), its step a workgroup of its own (splitMemberHead, contactMemberStep),
// its rest a second dispatch (memberRestStepHead: its hits, then the kept candidates'
// tracking, memberRestEnd). In a frame of explicit_plan::members_wide the members' steps
// run on the wide passes instead, a thread an element across the GPU: what a member's step
// runs that a wide step does not is here, each item the member's own function on the same
// values, so the same results bit for bit:
// - the coupling's step and the wheels' tyres at a step's start, and a pending reset of
//   the triangles' throttles: the members' module (explicit_beams_members_wide, EB_MW,
//   built with the members' module's defines and lanes);
// - the wheels' rays and bars of the next step: the wide hits' second row of workgroups
//   (mwWheelsAhead; PERF_SPLIT_WHEELS_AHEAD's argument);
// - the member's contact box by step parity and its frame-bounds check: the node pass and,
//   with centred damping, the close pass after the centred nodes (mwNodes, mwCentredBox);
// - its contact offsets at the step's end and the kept candidates' tracking of its nodes:
//   the wide hits' end (mwHitsEnd, EB_MW_HITS).
// Included at the end of explicit_beams.slang in those three builds alone.

#ifdef EB_VV_WIDE
// The member's contact box of the step (memberBox): node i's position after its update
// into this parity's keys, out past its largest contact offset, and the frame bounds
// check of it; a vehicle's first node also clears the other parity's keys for the next
// step. memberBox takes the minimum and maximum over a lane's nodes and then steps them
// out by the offset: each node stepped out alone gives the same keys (a float
// subtraction is monotone, so the smallest stepped-out value is the stepped-out
// smallest), and the check fails for a lane's box exactly when it fails for one of its
// nodes. The keys are atomic minima and maxima, the report an atomic maximum: any order.
void mwBoxNode(uint i, uint v, float3 origin, out float3 lo, out float3 hi)
{
    float3 x = nf3(origin + gNodes[i * 3u].xyz);
    float om = contactOffMax(v);
    lo = x - float3(om, om, om);
    hi = x + float3(om, om, om);
    if (any(lo < asfloat(gMisc[vvRec(v, VV_ALLOWED_LO)].xyz)) || any(hi > asfloat(gMisc[vvRec(v, VV_ALLOWED_HI)].xyz)))
        vvReportOutside(v);
}
void mwBoxPut(uint key, float3 lo, float3 hi)
{
    gAcc[key].min(vvKey(lo.x));
    gAcc[key + 1u].min(vvKey(lo.y));
    gAcc[key + 2u].min(vvKey(lo.z));
    gAcc[key + 3u].max(vvKey(hi.x));
    gAcc[key + 4u].max(vvKey(hi.y));
    gAcc[key + 5u].max(vvKey(hi.z));
}
uint mwParity(uint v) { return (gVt.rec[WIDE_MAX_VEHICLES * 4u + v].w + wideStep()) & 1u; }
// After the node pass (explicit_beams_wide_nodes_vv calls it, then this): node i's box
// (no solo bounds check: a member's is the box's).
void mwNodes(uint i)
{
    if (i >= gP.totalNodes) return;
    uint v = gStatic[gP.nodeInfoBase + i].w;
    uint4 misc = gVt.rec[WIDE_MAX_VEHICLES * 4u + v];
    uint parity = (misc.w + wideStep()) & 1u;
    if (gVt.rec[v * 4u].x == i)
    {
        uint other = vvBoxKey(v, parity ^ 1u);
        for (uint k = 0u; k < 6u; k++) gAcc[other + k].store(k < 3u ? VV_INT_MAX : VV_INT_MIN);
    }
    float3 lo;
    float3 hi;
    mwBoxNode(i, v, asfloat(misc.xyz), lo, hi);
    mwBoxPut(vvBoxKey(v, parity), lo, hi);
}
// With centred damping, after the centred nodes' pass: a centred vehicle's box again
// (memberBox after centredPhase: the union of both boxes in the keys). A thread a node,
// the workgroup's keys first in workgroup memory for the first MW_SLOTS vehicles of its
// nodes (a vehicle's nodes are consecutive), then one atomic a key: a minimum and a
// maximum are the same in any order and grouping, so the same keys bit for bit, with a
// key's atomics a workgroup instead of a node (the contention: every node of a vehicle on
// the same six words).
static const uint MW_SLOTS = 4u;
groupshared Atomic<int> gsMwBox[MW_SLOTS * 6u];
groupshared uint gsMwV0;
void mwCentredBox(uint3 id, uint3 lid)
{
    uint lane = lid.x;
    uint first = id.x - lane;
    if (lane < MW_SLOTS * 6u) gsMwBox[lane].store(lane % 6u < 3u ? VV_INT_MAX : VV_INT_MIN);
    if (lane == 0u) gsMwV0 = first < gP.totalNodes ? gStatic[gP.nodeInfoBase + first].w : 0u;
    sync();
    uint v0 = gsMwV0;
    uint i = id.x;
    if (i < gP.totalNodes && gP.centredDv != 0u)
    {
        uint v = gStatic[gP.nodeInfoBase + i].w;
        if ((gVt.rec[v * 4u + 3u].x & FLAG_CENTRED) != 0u)
        {
            float3 lo;
            float3 hi;
            mwBoxNode(i, v, asfloat(gVt.rec[WIDE_MAX_VEHICLES * 4u + v].xyz), lo, hi);
            uint slot = v - v0;
            if (slot < MW_SLOTS)
            {
                uint b = slot * 6u;
                gsMwBox[b].min(vvKey(lo.x));
                gsMwBox[b + 1u].min(vvKey(lo.y));
                gsMwBox[b + 2u].min(vvKey(lo.z));
                gsMwBox[b + 3u].max(vvKey(hi.x));
                gsMwBox[b + 4u].max(vvKey(hi.y));
                gsMwBox[b + 5u].max(vvKey(hi.z));
            }
            else
                mwBoxPut(vvBoxKey(v, mwParity(v)), lo, hi);
        }
    }
    sync();
    if (lane < MW_SLOTS * 6u)
    {
        uint v = v0 + lane / 6u;
        uint k = lane % 6u;
        int x = gsMwBox[lane].load();
        // (A key no node of the workgroup set: its atomic would change nothing.)
        if (v < gP.vehicles && x != (k < 3u ? VV_INT_MAX : VV_INT_MIN))
        {
            uint key = vvBoxKey(v, mwParity(v)) + k;
            if (k < 3u)
                gAcc[key].min(x);
            else
                gAcc[key].max(x);
        }
    }
    // (The close entry's own flush: mwBoxNode may report a node past its frame bounds.)
    ebLoopCapFlush();
}
#endif

#ifdef EB_MW_HITS
// The wide hits' module: the kept candidates' tracking (explicit_beams_fleet_track.slang,
// which the split group path's modules include with the fleet's).
#ifndef EB_VV_SPLIT
#include "explicit_beams_fleet_track.slang"
#endif
// The wide hits' end of vehicle v's step (every lane; uniform): its contact offsets (a
// member's step computes them at its end, before the step's contact pass reads them),
// then with the kept candidates' tracking in the members' rest (PERF_KEEP_TRACK_REST,
// which the host sets in such a frame as in the members' own) every node of the vehicle:
// as the rest's end (memberRestEnd), the last writes of its nodes before the contact
// pass's scans.
void mwHitsEnd(uint v, uint lane)
{
    if (gP.offsetBase != 0u)
    {
        sync();
        if (offsetsByTriOn())
            contactOffsetsByTri(v, lane, 256u);
        else
            contactOffsets(v, lane, 256u);
    }
    if (!fkTrackInRest()) return;
    sync();
    fkTrackVehicle(v, lane);
}
// The wide hits' second row of workgroups (workgroup nv + v; every lane, a uniform
// answer): whether member v's rays and bars of step s + 1 run there (the hits kernel's
// end runs them, driveAheadPart's parts 0 and 1, from its one call site), as the members'
// rest dispatch's second row runs them (splitWheelsAhead, PERF_SPLIT_WHEELS_AHEAD: they
// read the nodes' positions and velocities, final from a step's node phase to the next,
// the static shapes and the drive's records, and write the wheels' scratch records, which
// only the tyres read); step s + 1's members' module then runs the tyres alone
// (splitDrive with `ahead`). Not after the frame's last step; not for a vehicle in no
// group, nor without the drive.
bool mwWheelsAhead(uint v, uint lane)
{
    if (wideStep() + 1u >= gP.steps) return false;
    uint4 fl = gMisc[vvRec(v, VV_FLAGS)];
    sync();
    if (lane == 0u)
    {
        gsUniformLanes = fl.y != 0u ? gMisc[gP.vvGroups + fl.z].y : 0u;
        driveBegin();
    }
    sync();
    return gsUniformLanes != 0u && gsUniformDrive != 0u;
}
#endif

#ifdef EB_MW
// The members' module (the members' module's defines, EB_VV_SPLIT and EB_SOLO_STEP, and its
// lanes): a workgroup a vehicle on copy s (its step word s), at step s's start, what
// splitMemberHead runs before its node phase: the coupling's step (splitCoupleStep's
// calls, mwCoupleStep: the members' partition of lanes, a group past CPL_GS_VEHICLES
// members or with header bit 4 its integration without the reactions) and the wheels'
// tyres (their rays and bars ran ahead: the frame's first step's in
// explicit_beams_members_wide_first, a later step's in the wide hits of the step before,
// mwWheelsAhead). And a
// pending reset of the vehicle's triangles' throttles (a member's step zeroes them before
// its tests, contactMemberStep; the wide list kernel reads them at its step's tests):
// here each triangle's throttle as the list's triangleFinish leaves it, written back one
// step earlier ((1, idle - 1), its breakable mark kept: the list's triangleFinish then leaves (0, idle) and gives
// 0, as the member's pending reset), and the vehicle's pending mark cleared; nothing
// between reads them (no wide pass before the list peeks the throttles in such a frame:
// no PERF_WIDE_GEO). Every vehicle is a group's member (no vehicle sleep in such a frame);
// a vehicle in no group is not stepped, as by splitMemberHead.
// splitCoupleStep's calls with each helper from one call site (the one-call-site rule:
// its two branches inline every helper twice): the members' partition of lanes P (a group
// of at most CPL_GS_VEHICLES members without header bit 4) or the whole workgroup, the
// same calls on the same lanes with the same barriers (cplIntegrate and cplSpheres are
// cplIntegrateBy and cplSpheresBy on every lane).
void mwCoupleStep(uint v, uint k, uint lane, uint s, uint on)
{
    if (on == 0u) return;
    bool part = k <= CPL_GS_VEHICLES && (on & 4u) == 0u;
    uint P = part ? vvPartLanes(k) : LANES;
    bool act = lane < P;
    if (s > 0u)
    {
        if (part)
        {
            if (act) cplReactBy(v, lane, P);
            sync();
        }
        if (act) cplIntegrateBy(v, lane, P);
    }
    sync();
    if (act)
    {
        cplSpheresBy(v, lane, P);
        cplListShapes(v, lane, P, s);
    }
    sync();
    if (act) cplCountStep(v, lane, P, s);
    sync();
}
// splitDrive's tyres and end alone (its `ahead` case: the rays and the bars ran ahead), so
// that this module holds no copy of the rays (the one-call-site rule: drvRays' two kinds).
void mwTyres(uint v, uint lane, uint s, uint on)
{
    if (on == 0u) return;
    uint step = gMisc[v].w + s;
    uint w = lane < DRV_MAX_WHEELS ? lane : DRV_MAX_WHEELS;
    DrvCtx c;
    bool has = w < DRV_MAX_WHEELS && drvCtx(v, c);
    bool apart = has && drvWheelsApart(c);
    uint k0 = apart ? w : 0u;
    uint k1 = !has ? 0u : (apart ? min(w + 1u, c.nw) : (w == 0u ? c.nw : 0u));
    for (uint k = k0, kStop = EB_END(1502, k, k1, 1u); k < kStop; k++) drvTyre(c, k, step);
    if (has && w == 0u) drvEnd(c);
    sync();
}
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_members_wide(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint v = gid.x;
    uint lane = lid.x;
    uint s = gP.pad2;
    if (v >= gP.vehicles || s >= gP.steps) return ebLoopCapFlush();
    uint4 fl = gMisc[vvRec(v, VV_FLAGS)];
    uint4 G = fl.y != 0u ? gMisc[gP.vvGroups + fl.z] : uint4(0u, 0u, 0u, 0u);
    uint k = splitUniform(lane, G.y);
    if (k == 0u) return ebLoopCapFlush();
    bool pending = s > 0u && fl.w != 0u;
    if (pending)
    {
        uint4 r1 = gStatic[v * 4u + 1u];
        if (gStatic[v * 4u + 2u].y > 0u)
        {
            for (uint t = lane, tStop = EB_END(1500, t, r1.y, LANES); t < tStop; t += LANES)
            {
                uint gt = r1.x + t;
                triangleFinish(gt);
                uint4 th = gMisc[gP.vehicles + gt];
                gMisc[gP.vehicles + gt] = uint4(1u, asuint(asint(th.y) - 1), th.z, 0u);
            }
        }
    }
    if (lane == 0u)
    {
        if (pending) gMisc[vvRec(v, VV_FLAGS)].w = 0u;
        coupleBegin();
        driveBegin();
        splitCplTable(G.x, k);
        gsUniformHits = 0u;
        gsUniformOpen = 0u;
    }
    sync();
    uint coupleOn = gsUniformCouple;
    uint driveOn = gsUniformDrive;
    sync();
    mwCoupleStep(v, k, lane, s, coupleOn);
    mwTyres(v, lane, s, driveOn);
    ebLoopCapFlush();
}

// The frame's first step's rays and bars (the members' module's defines, its own module so
// that neither holds both the rays and the tyres: the one-call-site rule): a workgroup a
// vehicle after the groups' start (its rebase) and before step 0's members' module, which
// then runs the tyres alone as every later step does; splitWheelsAhead's calls for step 0
// (the wide hits' second row runs them for every later step, mwWheelsAhead), as
// driveAheadPart's parts 0 and 1 run them.
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_members_wide_first(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint v = gid.x;
    uint lane = lid.x;
    if (v >= gP.vehicles || gP.steps == 0u) return ebLoopCapFlush();
    uint4 fl = gMisc[vvRec(v, VV_FLAGS)];
    uint4 G = fl.y != 0u ? gMisc[gP.vvGroups + fl.z] : uint4(0u, 0u, 0u, 0u);
    uint k = splitUniform(lane, G.y);
    if (k == 0u) return ebLoopCapFlush();
    if (lane == 0u) driveBegin();
    sync();
    uint driveOn = gsUniformDrive;
    if (driveOn == 0u) return ebLoopCapFlush();
    // (driveAheadPart's parts 0 and 1, its calls alone: this module holds no tyre.)
    uint w = lane < DRV_MAX_WHEELS ? lane : DRV_MAX_WHEELS;
    DrvCtx c;
    bool has;
    bool apart;
    driveAheadCtx(v, w, c, has, apart);
    if (has && w == 0u && drvBodiesFlag(c)) ebLoopCapHit(1504);
    uint k0 = apart ? w : 0u;
    uint k1 = !has ? 0u : (apart ? min(w + 1u, c.nw) : (w == 0u ? c.nw : 0u));
    for (uint k = k0, kStop = EB_END(1503, k, k1, 1u); k < kStop; k++) drvRays(c, k);
    sync();
    if (has && w == 0u) drvBars(c);
    ebLoopCapFlush();
}
#endif
