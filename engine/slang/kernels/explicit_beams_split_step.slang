// A member's own step's parts that run before its node phase (the coupling's step, the
// wheels), shared by the split group path's members' module (explicit_beams_split.slang)
// and the members' wide frame's module (explicit_beams_vvwide.slang, mwOn): the same
// functions in both. Included once.
#ifndef EB_SPLIT_STEP_INCLUDED
#define EB_SPLIT_STEP_INCLUDED

// Lane 0 to every lane, uniform (gsUniformLanes: the WGSL post-process reads it with
// workgroupUniformLoad). Barriers on both sides.
uint splitUniform(uint lane, uint x)
{
    sync();
    if (lane == 0u) gsUniformLanes = x;
    sync();
    uint u = gsUniformLanes;
    sync();
    return u;
}

// The coupling's sphere and node-range table as contactGroup writes it for its k members
// (lane 0): each member from the bases the earlier ones left.
void splitCplTable(uint off, uint k)
{
    cplGsClear();
    if (k > CPL_GS_VEHICLES) return;
    uint base = 0u;
    uint nodeBase = 0u;
    for (uint m = 0u, mStop = EB_END(502, m, k, 1u); m < mStop; m++)
    {
        cplGsAdd(m, vvMember(off, m), base, nodeBase);
        base += gsCpl[CPL_GS_TAB + 5u * m + 2u];
        nodeBase += gsCpl[CPL_GS_TAB + 5u * m + 4u];
    }
}

// coupleStepMembers for member `rank` alone (uniform `on`, k the group's members): the
// same per-vehicle calls on the same lanes of its partition (the candidate list's
// shapes' maxima and its count pass included, as contactGroup runs them).
void splitCoupleStep(uint v, uint rank, uint k, uint lane, uint s, uint on)
{
    if (on == 0u) return;
    if (k <= CPL_GS_VEHICLES && (on & 4u) == 0u)
    {
        uint P = vvPartLanes(k);
        bool act = lane < P;
        if (s > 0u)
        {
            if (act) cplReactBy(v, lane, P);
            sync();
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
        return;
    }
    if (s > 0u) cplIntegrate(v, lane);
    sync();
    cplSpheres(v, lane);
    cplListShapes(v, lane, LANES, s);
    sync();
    cplCountStep(v, lane, LANES, s);
    sync();
}

// --- PERF_SPLIT_WHEELS_AHEAD: a member's wheels' rays and bars off its step's workgroup ---
// A member's step starts with its coupling's step and its wheels (splitDrive: the rays,
// the bars, the tyres, a barrier after each), a chain of a few lanes ahead of its node
// phase. The rays and the bars read the nodes' positions and velocities (final from a
// step's node phase to the next: the walk, the pairs, the members' rest and the groups'
// levels write accumulators and position steps, not nodes), the static shapes and the
// drive's records, and write the wheels' scratch records, which only the tyres read
// (driveAheadPart, as the solo frame's PERF_DRIVE_AHEAD and the wide passes'
// PERF_AHEAD_APART run them). So step s + 1's run on a workgroup of their own in step s's
// rest dispatch (its second row, splitWheelsAhead), beside the members' rests; step s + 1
// then runs only the tyres, which read their hubs' forces after the levels. The same calls
// on the same lanes with the same barriers between; the frame's first step runs all three.
// (Self split only: its rest dispatch is the one between a member's steps.)
bool splitWheelsAheadOn()
{
#ifdef EB_SELF_SPLIT
    return (gP.perfFlags & (PERF_SPLIT_WHEELS_AHEAD | PERF_MEMBER_LIST)) == (PERF_SPLIT_WHEELS_AHEAD | PERF_MEMBER_LIST)
           && pairReuseOn();
#else
    return false;
#endif
}
// Member v's wheels of step s (driveStepMembers for one member: its wheels on lanes
// 0 .. DRV_MAX_WHEELS - 1): driveWheelsSplit's work, or with `ahead` its tyres and end
// alone, the rays and bars having run ahead (driveAheadCtx and driveAheadPart's part 2,
// as before with the same context: a lane past the wheels has none, and the ahead
// schedules' context keeps step 0). One function for both, so one copy of drvTyre (the
// compilers inline every call: each path's own was a copy).
void splitDrive(uint v, uint lane, uint s, uint on, bool ahead)
{
    if (on == 0u) return;
    uint step = gMisc[v].w + s;
    uint w = lane < DRV_MAX_WHEELS ? lane : DRV_MAX_WHEELS;
    DrvCtx c;
    bool has = w < DRV_MAX_WHEELS && drvCtx(v, c);
    if (!ahead) c.step = step;
    bool apart = has && drvWheelsApart(c);
    uint k0 = apart ? w : 0u;
    uint k1 = !has ? 0u : (apart ? min(w + 1u, c.nw) : (w == 0u ? c.nw : 0u));
    if (!ahead)
    {
        for (uint k = k0, kStop = EB_END(647, k, k1, 1u); k < kStop; k++) drvRays(c, k);
        sync();
        if (has && w == 0u) drvBars(c);
        sync();
    }
    for (uint k = k0, kStop = EB_END(648, k, k1, 1u); k < kStop; k++) drvTyre(c, k, step);
    if (has && w == 0u) drvEnd(c);
    sync();
}
#endif
