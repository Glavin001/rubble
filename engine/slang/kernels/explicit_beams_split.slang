// --- The split group path (engine/docs/measurements/contact-groups-design.md) ---
// A contact group's frame (contactGroup) as dispatches: each substep is two, the vehicles'
// steps (explicit_beams_split_member: a workgroup per vehicle, each member's step exactly
// as its group's workgroup ran it, on the same lanes of its partition, and each solo
// vehicle's step of its frame, EB_SOLO_STEP) and the groups' contact passes
// (explicit_beams_split_group: a workgroup per group, the same pass). Without a group
// the plan's arguments give these no workgroups and the solo frame runs whole. The
// group's frame start and end run in the group dispatches too: copy `steps + 1` of the
// parameters (pad2 = SPLIT_BEGIN) the start; the last step's pass then the end.
// Results are contactGroup's bit for bit: the same functions on the same state in the
// same order; nothing lives in workgroup memory from one dispatch to the next (every
// value contactGroup kept there across substeps is recomputed: the coupling's header and
// sphere table from the buffers, the contact pass's counters cleared at its start).
// Vehicle sleep (explicit_beams_sleep.slang) as contactGroup has it: the groups' frame
// start wakes a group with an awake member (sleepGroupSkip), a sleeping group's and
// member's dispatches return at once (splitAwake), each member's step marks its motion,
// the groups' frame end settles the members together (sleepGroupEnd).

static const uint SPLIT_BEGIN = 0xFFFFFFFFu;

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

// Group record G's members, 0 for a group asleep: after the groups' frame start (or the
// awake list's kernel) every member of a group is awake or every member asleep, so its
// first listed member says which (the unsorted list: a sleeping group's start never
// sorted it).
uint splitAwake(uint4 G)
{
    if (G.y == 0u || gP.sleepRec == 0u) return G.y;
    return sleepAsleep(gNext[gP.vvMembers + G.x]) ? 0u : G.y;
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
// --- The member's drive chain shortened (pad bits 15 and 16: PERF2_WIDE_RAYS_BESIDE and
// PERF2_WIDE_HUB_SUMS, which govern the wide path's same moves; measurements/member-wheels.md) ---
// splitDrive's chain on a wheel lane: the context, the rays, a barrier, the bars (lane 0),
// a barrier, the tyres (each with its hubs' beam sums), the end. Rays beside: a wheel's
// rays read of the context only its frame (drvCtx's frameOnly: wideRaysBesideOn), so wheel
// w's rays run on lane 32 + w (another SIMD group, idle in the drive) on the frame alone,
// beside the full context on lane w; wheels that see bodies keep theirs on the wheel lanes
// (wideRaysHere). Hub sums beside: a tyre's hub forces are drvForceNow's `beam sum +
// accForce`; the beam sum reads the hub node's force word and its beams, which nothing
// in the drive writes (the node phase follows it; the last step's pending beams resolved
// before), so wheel w's sums run on lane 64 + w at the drive's start into its records
// 8..9 (DRV_PRE, unused by the member step otherwise), the tyre adds the accumulators at
// its time (drvHubForce), and lane 64 + w clears them after the drive's last barrier (a
// frame leaves them zero). The same calls on the same values: the same bits.
bool splitRaysBesideOn() { return (gP.beamOrderPad0 & WIDE_RAYS_BESIDE_PAD) != 0u; }
bool splitHubSumsOn() { return (gP.beamOrderPad0 & HUB_SUMS_AHEAD_PAD) != 0u; }
// Wheel w's hubs' beam sums of `step` into its records 8..9 (clear: zero them).
void splitHubSums(uint v, uint w, uint step, bool clear)
{
    if (w >= DRV_MAX_WHEELS) return;
    uint vr = driveBase(v);
    uint nw = min(gMisc[vr + 2u].x, DRV_MAX_WHEELS);
    if (w >= nw) return;
    uint p = drvPreAt(vr, w);
    if (clear)
    {
        DSet(p + 8u, float4(0.0, 0.0, 0.0, 0.0));
        DSet(p + 9u, float4(0.0, 0.0, 0.0, 0.0));
        return;
    }
    uint4 w0 = gMisc[vr + DRV_VEH + w * DRV_WHEEL];
    uint nodeOff = gStatic[v * 4u].x;
    uint beamOff = gStatic[v * 4u].z;
    uint4 r2 = gStatic[v * 4u + 2u];
    for (uint hb = 0u, hbStop = EB_END(1463, hb, w0.x != w0.y ? 2u : 1u, 1u); hb < hbStop; hb++)
    {
        uint g = nodeOff + (hb == 0u ? w0.x : w0.y);
        float3 bs = beamSum(gNodes[g * 3u + 2u].xyz, gStatic[gP.nodeInfoBase + g], beamOff, r2.z, r2.w, (step + 1u) & 1u, false);
        DSet(p + 8u + hb, float4(bs, 0.0));
    }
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
    bool beside = !ahead && splitRaysBesideOn();
    bool hubs = !ahead && splitHubSumsOn();
    if (hubs) splitHubSums(v, lane - 64u, step, false);
    bool rayLane = beside && lane - 32u < DRV_MAX_WHEELS;
    uint w = rayLane ? lane - 32u : (lane < DRV_MAX_WHEELS ? lane : DRV_MAX_WHEELS);
    DrvCtx c;
    bool has = w < DRV_MAX_WHEELS && drvCtx(v, c, rayLane);
    if (!ahead) c.step = step;
    c.hubSums = hubs ? 1u : 0u;
    bool apart = has && drvWheelsApart(c);
    uint k0 = apart ? w : 0u;
    uint k1 = !has ? 0u : (apart ? min(w + 1u, c.nw) : (w == 0u ? c.nw : 0u));
    if (!ahead)
    {
        if (wideRaysHere(c, beside, rayLane))
            for (uint k = k0, kStop = EB_END(647, k, k1, 1u); k < kStop; k++) drvRays(c, k);
        sync();
        if (has && !rayLane && w == 0u) drvBars(c);
        sync();
    }
    // (A rays lane: no tyres.)
    if (rayLane) has = false;
    k1 = has ? k1 : 0u;
    for (uint k = k0, kStop = EB_END(648, k, k1, 1u); k < kStop; k++) drvTyre(c, k, step);
    if (has && w == 0u) drvEnd(c);
    sync();
    if (hubs) splitHubSums(v, lane - 64u, step, true);
}
// The rest dispatch's second row: member v's rays and bars of step s + 1 (every lane;
// uniform returns).
void splitWheelsAhead(uint v, uint lane, uint s)
{
    if (s + 1u >= gP.steps || !splitWheelsAheadOn()) return;
    uint4 fl = v < gP.vehicles ? gMisc[vvRec(v, VV_FLAGS)] : uint4(0u, 0u, 0u, 0u);
    uint4 G = fl.y != 0u ? gMisc[gP.vvGroups + fl.z] : uint4(0u, 0u, 0u, 0u);
    uint k = splitUniform(lane, v < gP.vehicles && sleepAsleep(v) ? 0u : G.y);
    if (k == 0u) return;
    if (lane == 0u) driveBegin();
    sync();
    uint driveOn = gsUniformDrive;
    if (driveOn == 0u) return;
    uint w = lane < DRV_MAX_WHEELS ? lane : DRV_MAX_WHEELS;
    DrvCtx c;
    bool has;
    bool apart;
    driveAheadCtx(v, w, c, has, apart);
    uint step = gMisc[v].w + s + 1u;
    driveAheadPart(c, has, apart, w, 0u, step);
    sync();
    driveAheadPart(c, has, apart, w, 1u, step);
}

// Vehicle v's step s (parameter copy s) when it is a member of a contact group this
// frame; any other vehicle returns at once.
uint splitMemberHead(uint v, uint lane, uint s, uint phase, out MemberTail t)
{
    t.v = v;
    t.s = s;
    // (With self-collision split the vehicles' dispatch runs once more after the last
    // step, s = steps: the solo vehicles' last rest and frame end; a member has none.)
    if (s >= gP.steps) return 0u;
    uint4 fl = v < gP.vehicles ? gMisc[vvRec(v, VV_FLAGS)] : uint4(0u, 0u, 0u, 0u);
    uint4 G = fl.y != 0u ? gMisc[gP.vvGroups + fl.z] : uint4(0u, 0u, 0u, 0u);
    // (A sleeping member is not stepped: its group sleeps.)
    bool awake = v < gP.vehicles && !sleepAsleep(v);
    // An awake vehicle in no group: this module has no solo step for it. A group past
    // VV_MAX_GROUP members is the host's error already (contact_status: "more than 64";
    // its vehicles are not stepped that frame); any other such vehicle fails the frame.
    if (awake && fl.y == 0u && gAcc[vvCtl(VV_TOO_BIG)].load() == 0) ebLoopCapHit(646);
    uint k = splitUniform(lane, awake ? G.y : 0u);
    if (k == 0u) return 0u;
    uint off = G.x;
    uint rank = gMisc[vvRec(v, VV_MEMBER)].x;
    if (lane == 0u)
    {
        coupleBegin();
        driveBegin();
        splitCplTable(off, k);
        gsUniformHits = 0u;
        gsUniformOpen = 0u;
    }
    sync();
    uint coupleOn = gsUniformCouple;
    uint driveOn = gsUniformDrive;
    uint surfOn = surfaceOn();
    sync();
    uint stepBase = gMisc[vvMember(off, 0u)].w;
    // (The coupling and the drive before the node update: not in the rest's half.)
    if (phase != 2u)
    {
        splitCoupleStep(v, rank, k, lane, s, coupleOn);
        // (PERF_SPLIT_WHEELS_AHEAD: this step's rays and bars ran in the last step's rest
        // dispatch; uniform.)
        splitDrive(v, lane, s, driveOn, s > 0u && splitWheelsAheadOn());
    }
    // Every member on the whole of its workgroup with the one member step
    // (contactMemberStep), whatever the group's size: the same results as a small
    // group's partitioned step in the groups' own workgroup (contactMembersStepAt, which
    // this module no longer holds), bit for bit (group_split_gpu, self_split_gpu).
    // (contactMemberStep up to its tail: the entry runs memberTail, then splitMemberEnd.)
    uint how = contactMemberStepHeadPhase(v, lane, s, rank == 0u, phase, t);
    t.stepBase = stepBase;
    return phase == 1u ? 0u : how | MT_STEPPED;
}
// Member t.v's step's end after its tail (splitMemberHead's caller): the surface pass and
// vehicle sleep's motion.
void splitMemberEnd(MemberTail t, uint lane)
{
    uint v = t.v;
    // (surfaceOn again, not through t: a barrier follows, whose uniformity Chrome does
    // not see through a struct handed back by pointer.)
    uint surfOn = surfaceOn();
    if (surfOn != 0u)
    {
        surfaceStep(v, lane, surfOn, (t.stepBase + t.s) & 1u);
        sync();
    }
    // Vehicle sleep: this step's motion (the velocities its node phase left; nothing
    // later in the step writes one), as contactGroup's sleepTrackMembers after its
    // members' steps.
    if (gP.sleepRec != 0u)
    {
        uint4 r0 = gStatic[v * 4u];
        sleepMark(v, sleepTrack(r0.x, r0.y, lane, false));
    }
}

// Group g's frame start (contactGroup's before its steps): the members in vehicle order,
// their run prefixes, each member's start.
void splitGroupBegin(uint g, uint lane)
{
    uint4 G = gMisc[gP.vvGroups + g];
    uint off = G.x;
    uint k = splitUniform(lane, G.y);
    if (k == 0u) return;
    // Vehicle sleep: a group with an awake member wakes the others; a group asleep is not
    // stepped (contactGroup's).
    if (gP.sleepRec != 0u)
    {
        if (sleepGroupSkip(off, k, lane)) return;
    }
    for (uint i = lane, iStop = EB_END(503, i, k, LANES); i < iStop; i += LANES)
    {
        uint v = gNext[gP.vvMembers + off + i];
        uint rank = 0u;
        for (uint j = 0u, jStop = EB_END(504, j, k, 1u); j < jStop; j++) rank += gNext[gP.vvMembers + off + j] < v ? 1u : 0u;
        gNext[gP.vvMembers + gP.vehicles + off + rank] = v;
        gMisc[vvRec(v, VV_MEMBER)].x = rank;
    }
    sync();
    // (The owners' state by vehicle: each member's group's step count, the parity of
    // the group's pass for its boxes: explicit_beams_fleet.slang flParity.)
    if (gP.vvFleetNext != 0u)
    {
        uint base = gMisc[vvMember(off, 0u)].w;
        for (uint i = lane, iStop = EB_END(505, i, k, LANES); i < iStop; i += LANES) gNext[flVehAt(0u, vvMember(off, i))] = base;
    }
    if (lane == 0u)
    {
        uint run = 0u;
        for (uint m = 0u, mStop = EB_END(506, m, k, 1u); m < mStop; m++)
        {
            gNext[vvPrefixAt(off, m)] = run;
            run += vvCpCount(vvMember(off, m));
        }
        // The coupling list's frame maxima cleared (contactGroup's frame start;
        // cplListBegin reads the header from workgroup memory: coupleBegin first).
        coupleBegin();
        for (uint m = 0u, mStop = EB_END(507, m, k, 1u); m < mStop; m++) cplListBegin(vvMember(off, m));
    }
    sync();
    for (uint m = 0u, mStop = EB_END_UNIFORM(508, m, k, 1u, EB_MAX_MEMBERS); m < mStop; m++) contactMemberBegin(vvMember(off, m), lane);
}

// The step word of a parameter copy (gP.pad2): the step, with the phase in its top bits.
// SPLIT_TESTS (the step's first group dispatch): the triangle tests run in their own
// dispatches across workgroups (explicit_beams_split_tests), the pass stops after its
// front; SPLIT_LEVELS (the step's second group dispatch, after the tests): the levels
// (and after the last step the group's frame end); for the tests' dispatches the second
// of them (the listed pairs).
static const uint SPLIT_TESTS = 0x20000000u;
static const uint SPLIT_LEVELS = 0x40000000u;
static const uint SPLIT_STEP = 0x000FFFFFu;
// Continuous contact's seam (the members' step in two dispatches, the continuous passes
// between): the node update's half and the rest's.
static const uint SPLIT_CC_NODES = 0x08000000u;
static const uint SPLIT_CC_REST = 0x04000000u;
// With both, the pass's part in bits 20..23 (explicit_plan::continuous): 0 its response, 1 its
// prep, 2 and 4 its grids' count and fill, 3 their prefix, 5 its listing.
static const uint SPLIT_CC_PART_SHIFT = 20u;
// Workgroups per group of the tests' dispatches (the host's SPLIT_TEST_WGS).
static const uint SPLIT_TEST_WGS = 64u;

// Group g's scratch for the tests across workgroups: GRID_BUCKETS words of gAcc and
// GRID_BUCKETS + 1 of gNext at its first member's place in vehicle contact's own scratch
// (gP.vvScratch, gP.vvScratchOff: not the member's self-collision grid words, which hold
// a solo step's saved pair-list state, soloStepAt).
// Words of the counts: per owner its pairs (0..3), hits (4..7), fastest candidate (8..11),
// listed triangles (12..15), candidates (16..19), offered (20..23), reset (24..27), fix
// (28..31); the partner bits (32..47); the front's flags (48: bit 0 open, bit 1 the grid).
uint splitVvAt(uint off) { return gP.vvScratch + vvMember(off, 0u) * GRID_BUCKETS; }
uint splitVvOffAt(uint off) { return gP.vvScratchOff + vvMember(off, 0u) * (GRID_BUCKETS + 1u); }

// The front's results out to the scratch (every lane; after the front's barriers).
void splitVvExport(uint off, uint front, uint lane)
{
    uint c = splitVvAt(off);
    if (lane < VV_PART)
    {
        uint a = lane;
        gAcc[c + a].store(0);
        gAcc[c + 1u * VV_PART + a].store(0);
        gAcc[c + 2u * VV_PART + a].store(int(gsCount[GRID_BUCKETS + a].load()));
        gAcc[c + 3u * VV_PART + a].store(int(gsVvList4[a].load()));
        gAcc[c + 4u * VV_PART + a].store(int(gsVvCand4[a].load()));
        gAcc[c + 5u * VV_PART + a].store(int(gsVvOff4[a].load()));
        gAcc[c + 6u * VV_PART + a].store(int(gsVvReset4[a]));
        gAcc[c + 7u * VV_PART + a].store(int(gsVvFix[a]));
    }
    if (lane < VV_PART * VV_PART) gAcc[c + 8u * VV_PART + lane].store(int(gsVvPair[lane]));
    if (lane == 0u) gAcc[c + 8u * VV_PART + VV_PART * VV_PART].store(int(front));
    if ((front & 2u) != 0u)
    {
        uint o = splitVvOffAt(off);
        for (uint b = lane; b <= GRID_BUCKETS; b += LANES) gNext[o + b] = gsOff[b];
    }
}

// The levels' inputs back from the scratch (lane 0, before a barrier).
void splitVvImport(uint off)
{
    uint c = splitVvAt(off);
    for (uint a = 0u; a < VV_PART; a++)
    {
        gsVvHit4[a].store(uint(gAcc[c + 1u * VV_PART + a].load()));
        gsVvList4[a].store(uint(gAcc[c + 3u * VV_PART + a].load()));
        gsVvCand4[a].store(uint(gAcc[c + 4u * VV_PART + a].load()));
        gsVvOff4[a].store(uint(gAcc[c + 5u * VV_PART + a].load()));
        gsVvReset4[a] = uint(gAcc[c + 6u * VV_PART + a].load());
        gsVvFix[a] = uint(gAcc[c + 7u * VV_PART + a].load());
    }
    for (uint a = 0u; a < VV_PART; a++)
    {
        for (uint b = 0u; b < VV_PART; b++) gsVvPair[a * VV_PART + b] = uint(gAcc[c + 8u * VV_PART + a * VV_PART + b].load());
    }
}

// Group g's contact pass of step s; after the last step, the group's frame end. Phase A
// (the step's first group dispatch): the whole pass, or with SPLIT_TESTS a small group's
// front only; phase B (SPLIT_LEVELS): a small group's levels when its tests were split,
// then (last step) the frame's end.
void splitGroupStep(uint g, uint lane, uint word)
{
    uint s = word & SPLIT_STEP;
    bool levels = (word & SPLIT_LEVELS) != 0u;
    bool tests = (word & SPLIT_TESTS) != 0u;
    uint4 G = gMisc[gP.vvGroups + g];
    uint off = G.x;
    uint runOff = G.z;
    uint points = G.w;
    uint k = splitUniform(lane, splitAwake(G));
    if (k == 0u) return;
    uint stepBase = gMisc[vvMember(off, 0u)].w;
    uint parity = (stepBase + s) & 1u;
    bool small = k <= VV_PART;
    // No vehicle pass: measured off (the ablation word's 512), or velocity contact, which
    // covers vehicle contact (the CPU's contact_pass returns).
    bool vvOff = (gP.ablate & 512u) != 0u || splitUniform(lane, noPositionSteps(vvMember(off, 0u)) ? 1u : 0u) != 0u;
#ifdef EB_VV_FLEET
    // The owners' state by vehicle (PERF_FLEET_STATE, explicit_beams_fleet.slang; the
    // host sets it only with the tests split, the candidates' grid and the pair list).
    // (PERF_FLEET_ANY, which the host sets only with the front fleet-wide: a group of any
    // size on the fleet-wide passes, its levels fleetLevelsAny; the second measurement word's
    // bit 0x80000000, tests only (set_ablation2), takes those levels whatever the hit lists.)
    bool anySize = (gP.perfFlags & (PERF_FLEET_FRONT | PERF_FLEET_ANY)) == (PERF_FLEET_FRONT | PERF_FLEET_ANY);
    if ((small || anySize) && (tests || levels) && (gP.perfFlags & PERF_FLEET_STATE) != 0u && !vvOff)
    {
        if (!levels)
        {
            // (With the front as fleet-wide dispatches this one runs only for a larger
            // group's pass: nothing here.)
            if ((gP.perfFlags & PERF_FLEET_FRONT) != 0u) return;
            if (lane == 0u)
            {
                gsUniformHits = 0u;
                gsUniformOpen = 0u;
            }
            sync();
            fleetGroupFront(g, k, off, runOff, parity, lane);
            return;
        }
        uint tag = (gP.perfFlags & PERF_VV_BEAM_SUM) != 0u ? ((stepBase + s + 1u) | 0x80000000u) : 0u;
        // With PERF_FLEET_ANY every group takes the levels for any number of owners (they
        // visit the owners with hits alone, on the lanes with a hit); a small group one of
        // whose owners lists more than FL_SCAN_MOST hits keeps the small groups' levels,
        // whose hits' order is by buckets, not by scan.
        uint longest = 0u;
        // (fleetLevelsOnceTry makes this check itself, in its setup's phases.)
        bool once = flHitLatOn() && lvOnceOn() && !flLevelsOn();
        bool scan = small && anySize && (gP.beamOrderPad0 & 0x80000000u) == 0u;
        if (scan && !once)
        {
            if (lane == 0u)
            {
                for (uint m = 0u, mStop = EB_END(509, m, k, 1u); m < mStop; m++) longest = max(longest, flHits(vvMember(off, m)));
            }
            longest = splitUniform(lane, longest);
        }
        // (PERF_FLEET_LEVELS: the levels of a group whose hit lists fit across the GPU,
        // explicit_beams_fleet.slang fleetLevelsDefer; the pass's end then in the levels'
        // end dispatch.)
        if (flLevelsOn() && fleetLevelsDefer(k, off, lane, s, !(small && (!anySize || longest > FL_SCAN_MOST)))) return;
        // (fleetLevelsAny at one call site: the others' fallbacks come back here.)
        uint how = 1u;
        if (small && (!anySize || longest > FL_SCAN_MOST)) how = 2u;
        else if (flHitLatOn() && lvOnceOn())
            how = fleetLevelsOnceTry(k, off, parity, lane, tag, once && scan);
        else if (flHitLatOn())
            how = fleetLevelsLatTry(k, off, parity, lane, tag) ? 1u : 0u;
        if (how == 2u) fleetGroupLevels(k, off, runOff, points, parity, lane, tag);
        if (how == 1u) fleetLevelsAny(k, off, parity, lane, tag);
        splitGroupEnd(off, k, lane, s);
        return;
    }
#endif
    if (!levels)
    {
        if (lane == 0u)
        {
            // The counters contactMemberStep / contactMembersStep clear at a step's start.
            vvClearCounters();
            vvClearSmall();
            gsUniformHits = 0u;
            gsUniformOpen = 0u;
        }
        sync();
        // Measurement only (time; contact-groups-design.md): the ablation word's 512 skips
        // the pass here too (the split modules have no EB_ABLATE build).
        if (vvOff)
        {
            if (lane == 0u && small) gAcc[splitVvAt(off) + 8u * VV_PART + VV_PART * VV_PART].store(0);
        }
        else if (small && tests)
        {
            uint front = vvPassSmallFront(k, off, runOff, points, parity, lane);
            splitVvExport(off, front, lane);
        }
        else if (small)
            vvPassSmall(k, off, runOff, points, stepBase + s, lane);
        else
            vvPass(k, off, runOff, points, stepBase + s, lane);
        // Without the tests split the frame's end follows the last pass here.
        if (tests || s + 1u != gP.steps) return;
    }
    else if (small)
    {
        // The levels after the tests' dispatches.
        uint front = splitUniform(lane, uint(gAcc[splitVvAt(off) + 8u * VV_PART + VV_PART * VV_PART].load()));
        if (front != 0u)
        {
            if (lane == 0u)
            {
                vvClearCounters();
                vvClearSmall();
                splitVvImport(off);
                gsUniformHits = 0u;
                gsUniformOpen = 0u;
            }
            sync();
            gVvTag = (gP.perfFlags & PERF_VV_BEAM_SUM) != 0u ? ((stepBase + s + 1u) | 0x80000000u) : 0u;
            vvPassSmallLevels(k, off, runOff, points, parity, lane, (front & 2u) != 0u);
            gVvTag = 0u;
        }
    }
    splitGroupEnd(off, k, lane, s);
}

// After the last step's pass: the group's frame end (contactGroup's after its steps).
void splitGroupEndNow(uint off, uint k, uint lane, uint s);
void splitGroupEnd(uint off, uint k, uint lane, uint s)
{
    // (With edge vehicle contact the frame's end follows the last step's edge pass:
    // explicit_beams_split_edges.slang runs it.)
    if (edgeOn()) return;
    splitGroupEndNow(off, k, lane, s);
}
void splitGroupEndNow(uint off, uint k, uint lane, uint s)
{
    if (s + 1u != gP.steps) return;
    if (lane == 0u)
    {
        coupleBegin();
        splitCplTable(off, k);
    }
    sync();
    uint coupleOn = gsUniformCouple;
    sync();
    coupleEndMembers(off, k, lane, coupleOn);
    // Vehicle sleep: each member's rule on the motion its steps marked; the members fall
    // asleep together (contactGroup's, its marks already in the flags).
    if (gP.sleepRec != 0u) sleepGroupEnd(off, k, lane, uint2(0u, 0u), gP.steps);
    for (uint m = 0u, mStop = EB_END_UNIFORM(510, m, k, 1u, EB_MAX_MEMBERS); m < mStop; m++) contactMemberEnd(vvMember(off, m), lane);
}

#ifdef EB_VV_GLOBAL
// The tests of small groups across workgroups (SPLIT_TEST_WGS a group): part `part` of
// group g's walk (phase A: each listed triangle's cells, listing its pairs or, without
// the pair list, testing inline) or its listed pairs' tests (SPLIT_LEVELS), as
// vvPassSmallTests runs them in the group's workgroup, the lanes of the group's
// workgroups taking its items in turn. The counters in the group's scratch.
void splitTests(uint g, uint part, uint lane, uint word)
{
    uint4 G = gMisc[gP.vvGroups + g];
    uint k = splitAwake(G);
    if (k == 0u || k > VV_PART) return;
    uint off = G.x;
    uint runOff = G.z;
    uint points = G.w;
#ifdef EB_VV_FLEET
    if ((gP.perfFlags & PERF_FLEET_STATE) != 0u)
    {
        fleetTests(g, part, lane, word);
        return;
    }
#endif
    gVvC = splitVvAt(off);
    gVvO = splitVvOffAt(off);
    uint front = uint(gAcc[gVvC + 8u * VV_PART + VV_PART * VV_PART].load());
    if (front == 0u) return;
    bool vvGrid = (front & 2u) != 0u;
    bool vvList = vvGrid && gP.vvTriPairs != 0u;
    uint at0 = part * LANES + lane;
    uint stride = SPLIT_TEST_WGS * LANES;
    if ((word & SPLIT_LEVELS) == 0u)
    {
        uint total = 0u;
        for (uint a = 0u, aStop = EB_END(511, a, k, 1u); a < aStop; a++) total += uint(gAcc[gVvC + 3u * VV_PART + a].load());
        // (Parts of a triangle's cells or candidates: as many as the group's threads
        // here hold, the same pairs listed whatever the count.)
        uint subs = clamp(stride / max(total, 1u), 1u, 64u);
        for (uint p = at0, pStop = EB_END(512, p, total * subs, stride); p < pStop; p += stride)
        {
            uint q = p / subs;
            uint a = 0u;
            for (uint c = 0u, cGuard = 0u; c + 1u < k; c++)
            {
                EB_PASS(513, cGuard);
                uint n = uint(gAcc[gVvC + 3u * VV_PART + a].load());
                if (q < n) break;
                q -= n;
                a++;
            }
            uint va = vvMember(off, a);
            uint4 ra1 = gStatic[va * 4u + 1u];
            uint t = gNext[vvTestedAt(ra1.x + q)];
            uint cands = uint(gAcc[gVvC + 4u * VV_PART + a].load());
            float r = asfloat(gStatic[va * 4u + 3u].z);
            if (vvList)
                vvTriangleCandsList(a, va, ra1.x + t, p % subs, subs, runOff, points, cands, r);
            else if (vvGrid)
                vvTriangleCandsGrid(a, va, ra1.x + t, p % subs, subs, runOff, points, cands, r);
            else
                vvTriangleCandsSmall(a, va, ra1.x + t, p % subs, subs, runOff, points, cands, r);
        }
        return;
    }
    if (!vvList) return;
    // The listed pairs, a lane each; an owner past the list's room tests inline.
    uint total = 0u;
    for (uint a = 0u, aStop = EB_END(514, a, k, 1u); a < aStop; a++)
    {
        uint n = uint(gAcc[gVvC + a].load());
        total += n <= TRI_PAIR_CAP ? n : 0u;
    }
    for (uint p = at0, pStop = EB_END(515, p, total, stride); p < pStop; p += stride)
    {
        uint q = p;
        uint a = 0u;
        for (uint c = 0u, cGuard = 0u; c < k; c++)
        {
            EB_PASS(516, cGuard);
            uint n = uint(gAcc[gVvC + c].load());
            n = n <= TRI_PAIR_CAP ? n : 0u;
            if (q < n)
            {
                a = c;
                break;
            }
            q -= n;
        }
        uint va = vvMember(off, a);
        uint at = vvTriPairsAt(va);
        vvPairTest(a, va, gNext[at + 2u * q], gNext[at + 2u * q + 1u], runOff, points, asfloat(gStatic[va * 4u + 3u].z));
    }
    uint over = 0u;
    for (uint a = 0u, aStop = EB_END(517, a, k, 1u); a < aStop; a++)
        over += uint(gAcc[gVvC + a].load()) > TRI_PAIR_CAP ? uint(gAcc[gVvC + 3u * VV_PART + a].load()) : 0u;
    uint subs = clamp(stride / max(over, 1u), 1u, 64u);
    for (uint p = at0, pStop = EB_END(518, p, over * subs, stride); p < pStop; p += stride)
    {
        uint q = p / subs;
        uint a = 0u;
        for (uint c = 0u, cGuard = 0u; c < k; c++)
        {
            EB_PASS(519, cGuard);
            uint n = uint(gAcc[gVvC + c].load()) > TRI_PAIR_CAP ? uint(gAcc[gVvC + 3u * VV_PART + c].load()) : 0u;
            if (q < n)
            {
                a = c;
                break;
            }
            q -= n;
        }
        uint va = vvMember(off, a);
        uint4 ra1 = gStatic[va * 4u + 1u];
        uint t = gNext[vvTestedAt(ra1.x + q)];
        vvTriangleCandsGrid(a, va, ra1.x + t, p % subs, subs, runOff, points, uint(gAcc[gVvC + 4u * VV_PART + a].load()),
                            asfloat(gStatic[va * 4u + 3u].z));
    }
}

[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_tests(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
#ifdef EB_VV_FLEET
    // The tests over every owner (a thread an element, not a group's workgroups).
    if ((gP.perfFlags & PERF_FLEET_FRONT) != 0u)
    {
        fleetWideTests(gid.x, lid.x, gP.pad2);
        ebLoopCapFlush();
        return;
    }
#endif
    splitTests(gid.x / SPLIT_TEST_WGS, gid.x % SPLIT_TEST_WGS, lid.x, gP.pad2);
    ebLoopCapFlush();
}
#endif

#ifdef EB_SELF_SPLIT
// A member's step s after its tests' dispatches (PERF_MEMBER_LIST with self-collision
// split: contactMemberStep ends at its tests): the walk's list recorded in the pair
// list's state (selfSplitWalkEnd), the step's self-collision hits applied (every hit,
// of the step's dispatch, the walk's and the pairs', counts in the hit list's count), the
// slide nodes, as contactMemberStep runs them after its tests; then the list's state for
// the next step, or its statistics at the frame's end. Before the groups' pass of the
// step, which reads what the hits leave. A solo vehicle returns at once.
uint memberRestStepHead(uint v, uint lane, uint s, out MemberTail t)
{
    t.v = v;
    t.s = s;
    uint4 fl = v < gP.vehicles ? gMisc[vvRec(v, VV_FLAGS)] : uint4(0u, 0u, 0u, 0u);
    bool keep = (gP.perfFlags & PERF_MEMBER_LIST) != 0u && pairReuseOn() && s < gP.steps;
    // (A sleeping member has no step to finish.)
    uint member = splitUniform(lane, keep && !(v < gP.vehicles && sleepAsleep(v)) ? fl.y : 0u);
    if (member == 0u) return 0u;
    uint4 r0 = gStatic[v * 4u];
    uint4 r1 = gStatic[v * 4u + 1u];
    uint4 r2 = gStatic[v * 4u + 2u];
    uint4 r3 = gStatic[v * 4u + 3u];
    uint4 misc = gMisc[v];
    float3 origin = asfloat(misc.xyz);
    uint parity = (misc.w + s) & 1u;
    soloStepLoad(v, lane);
    sync();
    if (lane == 0u)
    {
        selfSplitWalkEnd(v);
        gsUniformHits = gAcc[hitAcc(v)].load() != 0 ? 1u : 0u;
        gsUniformOpen = 0u;
        gsUniformLanes = r1.y > 0u ? 1u : 0u;
        // (PERF_SELF_HITS_LOCAL: the hits from workgroup memory.)
        if (gsUniformLanes != 0u && selfHitsLocalOn(v)) gsUniformHits = 2u;
    }
    sync();
    uint selfOn = gsUniformLanes;
    uint hitsOn = gsUniformHits;
    // (The tail, memberTail, in the entry: its hits applied, the slide nodes, the list.)
    t.origin = origin;
    t.range = selfRangeOf(v, asfloat(r3.z));
    t.beamOff = r0.z;
    t.groupOff = r2.z;
    t.groupCount = r2.w;
    t.parity = parity;
    t.flagsV = r3.x;
    return MT_TAIL | MT_SAVE | (selfOn == 0u ? 0u : (hitsOn == 2u ? MT_LOCAL : MT_APPLY));
}
// … then, with the kept candidates' tracking here (PERF_KEEP_TRACK_REST: the scans fused
// in the plan's workgroup), every node of the vehicle after its rest: the last writes of
// its nodes before the contact pass's scans (explicit_beams_fleet_track.slang).
void memberRestEnd(uint v, uint lane)
{
    if (!fkTrackInRest()) return;
    sync();
    fkTrackVehicle(v, lane);
}
#endif

#ifdef EB_SOLO_STEP
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_member(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    // (A second row of workgroups: the self split rest dispatch's wheels ahead,
    // PERF_SPLIT_WHEELS_AHEAD; nothing in any other dispatch of these arguments.)
#ifdef EB_SELF_SPLIT
    if (gid.y != 0u && (gP.pad2 & SPLIT_LEVELS) == 0u) return ebLoopCapFlush();
#else
    if (gid.y != 0u) return ebLoopCapFlush();
#endif
    // Vehicle sleep's awake-indexed dispatch: the workgroup's awake vehicle (gP.vehicles
    // or more past them: nothing to step).
    uint3 vid = gid;
    if (sleepListedOn()) vid.x = sleepPick(gid.x, lid.x);
#ifdef EB_SELF_SPLIT
    if ((gP.pad2 & SPLIT_LEVELS) != 0u && gid.y != 0u)
    {
        splitWheelsAhead(vid.x, lid.x, gP.pad2 & SPLIT_STEP);
        ebLoopCapFlush();
        return;
    }
    // The members' rest of step s (the step word's SPLIT_LEVELS: after the step's walk
    // and pairs dispatches, before the groups' pass).
    bool rest = (gP.pad2 & SPLIT_LEVELS) != 0u;
    // Self-collision split (explicit_beams_selfsplit.slang): the solo vehicles' steps cut
    // at their tests, the walk and pairs dispatches after this one; the next pairs
    // dispatch's slot cleared as the self split's step dispatch does (the dispatch's
    // first workgroup, whatever its vehicle).
    if (!rest) selfSplitArgsClear(gid.x, lid.x);
#else
    bool rest = false;
#endif
    // A member's step: with vehicle contact every vehicle is a member of a group, one
    // without partners a group of its own (explicit_beams_vv_group), so no solo
    // vehicle's step here (it was half this module, and its first-load compile). The
    // step and the rest dispatch share their tail (memberTail): one copy of selfApply.
    MemberTail t;
    uint how;
#ifdef EB_SELF_SPLIT
    if (rest)
        how = memberRestStepHead(vid.x, lid.x, gP.pad2 & SPLIT_STEP, t);
    else
#endif
        how = splitMemberHead(vid.x, lid.x, gP.pad2 & SPLIT_STEP,
                              (gP.pad2 & SPLIT_CC_NODES) != 0u ? 1u : ((gP.pad2 & SPLIT_CC_REST) != 0u ? 2u : 0u), t);
    if ((how & MT_TAIL) != 0u) memberTail(t, how, lid.x);
#ifdef EB_SELF_SPLIT
    if (rest) memberRestEnd(vid.x, lid.x);
#endif
    if ((how & MT_STEPPED) != 0u) splitMemberEnd(t, lid.x);
    // Contact offsets: the vehicle's offset vectors at its step's end, for every contact
    // path after it (the fleet-wide front reads them; the groups' pass computes the same).
    if ((how & MT_STEPPED) != 0u && gP.offsetBase != 0u)
    {
        sync();
        // (PERF_OFFSETS_BY_TRI: each triangle's normal once; the same vectors.)
        if (offsetsByTriOn())
            contactOffsetsByTri(vid.x, lid.x, LANES);
        else
            contactOffsets(vid.x, lid.x, LANES);
    }
    ebLoopCapFlush();
}
#endif

// Raycast wheels on each other (drive header bit 2; explicit_beams_drive.slang
// wheelsPartners): a workgroup a group before each substep's members' dispatch (parameter
// copy s: step s's rays after step s - 1's reactions) and after the frame's last pass (the
// copy SPLIT_BEGIN: the last step's reactions only). contactGroup's calls at its step's
// start and frame's end: the same function on the same state, so the same bits.
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_wheels(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint lane = lid.x;
    uint4 G = gMisc[gP.vvGroups + gid.x];
    uint k = splitUniform(lane, splitAwake(G));
    if (k == 0u) return ebLoopCapFlush();
    if (lane == 0u) driveBegin();
    sync();
    uint driveOn = gsUniformDrive;
    sync();
    bool end = gP.pad2 == SPLIT_BEGIN;
    if ((driveOn & 2u) != 0u) wheelsPartners(G.x, k, lane, end ? gP.steps : gP.pad2, !end);
    ebLoopCapFlush();
}

[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_group(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
#ifdef EB_VV_FLEET
    // (The levels across the GPU's end dispatch: explicit_beams_fleet.slang.)
    if ((gP.pad2 & 0xF0000000u) == SPLIT_LV)
    {
        fleetLevelsEnd(gid.x, lid.x, gP.pad2);
        ebLoopCapFlush();
        return;
    }
#endif
    if (gP.pad2 == SPLIT_BEGIN)
        splitGroupBegin(gid.x, lid.x);
    else
        splitGroupStep(gid.x, lid.x, gP.pad2);
    ebLoopCapFlush();
}

#ifdef EB_VV_FLEET
// explicit_beams_split_group's dispatches one kind at a time, each in a module of its
// own (explicit_plan::GroupEntry: the host picks one only for a dispatch it would run the
// same way). One kernel holding every pass of splitGroupStep took Metal 267 s to compile
// cold in Chrome, and those passes alone 0.2 to 35 s each (vehicle-perf-first-principles
// §8.51). The same functions on the same words: the same results.

// The groups' frame start (the word SPLIT_BEGIN).
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_group_begin(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    splitGroupBegin(gid.x, lid.x);
    ebLoopCapFlush();
}

// The levels across the GPU's end (a word with SPLIT_LV).
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_group_lv(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    fleetLevelsEnd(gid.x, lid.x, gP.pad2);
    ebLoopCapFlush();
}

// A step's levels (a word with SPLIT_LEVELS) where the copy's flags hold the owners'
// state, the front fleet-wide, groups of any size, the hits by latency and the levels
// once, but not the levels across the GPU, and the ablation word lacks 512
// (explicit_plan::levels_once_entry): splitGroupStep's fleet branch under those flags,
// the same calls in the same order.
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_split_group_levels(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    splitGroupLevelsOnce(gid.x, lid.x, gP.pad2);
    ebLoopCapFlush();
}

void splitGroupLevelsOnce(uint g, uint lane, uint word)
{
    uint s = word & SPLIT_STEP;
    bool levels = (word & SPLIT_LEVELS) != 0u;
    uint4 G = gMisc[gP.vvGroups + g];
    uint off = G.x;
    uint runOff = G.z;
    uint points = G.w;
    uint k = splitUniform(lane, splitAwake(G));
    if (k == 0u) return;
    uint stepBase = gMisc[vvMember(off, 0u)].w;
    uint parity = (stepBase + s) & 1u;
    bool small = k <= VV_PART;
    // (Without SPLIT_LEVELS: the front's word, which is fleet-wide here: nothing.)
    if (!levels) return;
    uint tag = (gP.perfFlags & PERF_VV_BEAM_SUM) != 0u ? ((stepBase + s + 1u) | 0x80000000u) : 0u;
    // (A small group one of whose members lists more than FL_SCAN_MOST hits keeps the small
    // groups' levels: fleetLevelsOnceTry checks it in its setup.)
    uint how = fleetLevelsOnceTry(k, off, parity, lane, tag, small && (gP.beamOrderPad0 & 0x80000000u) == 0u);
    if (how == 2u)
        fleetGroupLevels(k, off, runOff, points, parity, lane, tag);
    if (how == 1u)
        fleetLevelsAny(k, off, parity, lane, tag);
    splitGroupEnd(off, k, lane, s);
}
#endif
// The owners' state by vehicle and the fleet-wide front (included here, after this
// file's own code, as explicit_beams.slang did after including this file).
#ifdef EB_VV_FLEET
#include "explicit_beams_fleet.slang"
#endif
