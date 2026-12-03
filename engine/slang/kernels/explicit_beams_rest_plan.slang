// The fleet plan's first part as one more workgroup of the self split's rest dispatch
// (explicit_plan::PERF2_REST_PLAN, its own module: the shipped ones have none of this).
// Today's order in a substep: the members' rest (a workgroup a vehicle: its self hits
// applied, the slide nodes, its list, then the kept candidates' tracking of its nodes,
// memberRestEnd), then the plan's one workgroup (the fused scans, the owners' parts).
// Here the rest's workgroups are row 0 and the plan's is workgroup (0, 1), the row the
// rest dispatch already has (its other workgroups return at once, as there).
//
// The plan reads what the rest writes in one place only: the tracking (FH_STALE and
// FH_SUM with the hoist, fkTrack's bounds without). The tracking reads node positions and
// velocities, the reference motion and the slacks, which the rest does not write (its hits
// go to the accumulators, gAcc; the slide nodes, the one exception, are the aero frames',
// which have no module of this), so tracking at the rest's start or end reads the same
// values. Here the plan's workgroup tracks every vehicle the rest's workgroups would have
// (in their order of dispatch; the sums are integers, the stale mark one value), then
// plans, and the rest's workgroups track nothing. The scans read the vehicles' boxes and
// first nodes, the step's (written by the members' step dispatch before).
//
// The plan's dispatch had a workgroup when the plan's arguments said so (vvArgs' word 36,
// sleep's rewrite): the rest's then always had some, and with no group neither has. The
// one frame the rest runs and the plan does not: with PERF2_FLEET_HOIST or KEEP_PILE (bits
// 26 and 22 of the word after beamOrder) and the next plan's regions, no group of two or
// more members (vvArgs; sleep's rewrite runs it whenever a vehicle is awake). That is
// computed here from the groups' records (the host takes this path for at most
// VV_MAX_GROUP vehicles: no group past it, whose members' flags are cleared).
#ifdef EB_REST_PLAN
// Whether the plan's dispatch would have had its workgroup (every lane; uniform).
bool restPlanAny(uint lane)
{
    if (gP.sleepPad0 == 2u && gP.vvOn != 0u) return true;
    if ((gP.beamOrderPad0 & 0x04400000u) == 0u || gP.vvFleetNext == 0u) return true;
    uint nv = gP.vehicles;
    bool multi = false;
    for (uint v = lane, vStop = EB_END(1463, v, nv, LANES); v < vStop; v += LANES)
    {
        uint4 fl = gMisc[vvRec(v, VV_FLAGS)];
        if (fl.y != 0u && gMisc[gP.vvGroups + fl.z].y != 1u) multi = true;
    }
    sync();
    if (lane == 0u) gsUniformOpen = 0u;
    sync();
    if (multi) gsUniformOpen = 1u;
    sync();
    bool any = gsUniformOpen != 0u;
    sync();
    return any;
}

// Workgroup (0, 1): the rest's tracking of every vehicle, then the plan's first part.
// (The tracking whether the plan runs or not: the rest's ran whenever the rest did.)
void restPlan(uint lane)
{
    if (fkTrackInRest())
    {
        // (The rest's workgroups' vehicles: sleepPick's, the awake list's first entries.)
        bool listed = sleepListedOn();
        uint n = listed ? splitUniform(lane, gNext[sleepList()]) : gP.vehicles;
        // (Uniform: at most VV_MAX_GROUP vehicles on this path, the host's rule.)
        for (uint g = 0u, gStop = EB_END_UNIFORM(1464, g, n, 1u, VV_MAX_GROUP); g < gStop; g++)
        {
            uint v = listed ? gNext[sleepList() + 1u + g] : g;
            sync();
            fkTrackVehicle(v, lane);
        }
        sync();
    }
    if (!restPlanAny(lane)) return;
    uint s = gP.pad2 & SPLIT_STEP;
    if (fuseScansOn()) fuseScans(lane, s);
    fleetPlan(lane, s);
}

[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_rest_plan(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    if (gid.y != 0u)
    {
#ifdef EB_RIDE_BALLAST
        // (Measurement: rows 2 on are the ballast's.)
        if (gid.y >= 2u)
        {
            if (rideOn(RIDE_REST)) rideChain(lid.x, RIDE_REST_LINKS);
            ebLoopCapFlush();
            return;
        }
#endif
        if (gid.x == 0u) restPlan(lid.x);
        ebLoopCapFlush();
        return;
    }
    // The members' rest of step s as explicit_beams_split_member runs it (SPLIT_LEVELS),
    // without its tracking.
    uint3 vid = gid;
    if (sleepListedOn()) vid.x = sleepPick(gid.x, lid.x);
    MemberTail t;
    uint how = memberRestStepHead(vid.x, lid.x, gP.pad2 & SPLIT_STEP, t);
    if ((how & MT_TAIL) != 0u) memberTail(t, how, lid.x);
    ebLoopCapFlush();
}
#endif
