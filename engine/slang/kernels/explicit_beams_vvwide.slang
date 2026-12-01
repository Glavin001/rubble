// --- A fleet with vehicle contact on the wide passes (EB_VV_WIDE) ---
// engine/docs/measurements/vehicle-perf-first-principles.md §8.57. With vehicle contact
// on, a frame in which the contact plan holds no group steps every vehicle alone
// (explicit_beams_frame under EB_VV_SOLO, or a step a dispatch: explicitBeamsFrameStep).
// The same frame as the wide passes (a thread an element across the GPU, as a fleet
// with contact off runs): the same per-element functions, plus the one thing the solo
// frame adds under EB_VV_SOLO, the frame-bounds check (wideVvBounds). The plan decides
// on the GPU whether a frame holds a group, so a host launches both schedules every
// frame and explicit_vv_gate sizes them: the wide passes get their workgroups when the
// plan holds no group, today's per-vehicle dispatches when it holds one.
// "No group" is no group of two or more members (§8.63): with vehicle contact the plan
// makes a vehicle without partners a group of its own (explicit_beams_vv_group), whose
// member step is the solo frame's bit for bit, so a frame of such groups alone runs the
// wide passes, and the groups' own dispatches, sized from the gate's buffer, get none.
//
// Three small modules, each one entry of this file: the gate, and the node and close
// passes with the bounds check (the wide modules themselves are unchanged: a fleet with
// contact off runs the code it ran).

// The gate's buffer (explicit_plan::schedule::ArgBuf::Wide): VW_SLOTS indirect
// arguments of four words (x, 1, 1, unused), read by the launches they size and bound
// by no launch but the gate's.
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> gVvWide;

// The slots (explicit_plan::vv_wide::WideSlot): the wide passes' workgroup counts as
// FramePlanner::wide_plan gives them, each 0 in a frame with a group; VW_OLD the
// vehicles in a frame with a group, 0 without (the per-vehicle dispatches that
// otherwise run every frame).
static const uint VW_NV = 0u; // a workgroup a vehicle: aux, hits, the list, the surface prep
static const uint VW_NV2 = 1u; // the list with a second workgroup a vehicle (PERF_AHEAD_APART)
static const uint VW_NV3 = 2u; // … and a third (PERF_WHEELS_APART)
static const uint VW_VEH = 3u; // a thread a vehicle: begin, close
static const uint VW_NODES = 4u; // a thread a node: rebase, the centred nodes
static const uint VW_NODES_ALL = 5u; // the node pass: nodes, group slots, grid buckets
static const uint VW_BEAMS = 6u; // a thread a beam: the centred beams
static const uint VW_BEAMS_ALL = 7u; // the beam pass: beams, candidates, triangles
static const uint VW_END = 8u; // the end pass: triangles, beams
static const uint VW_OLD = 9u;
// The split group path's dispatches sized from the plan's arguments (vvArgs words 16,
// 20, 24, 32, 36 and 44: the groups', the members', the tests', the fleet's scans, first
// plan and larger groups'): the plan's own counts in a frame with a group of two or
// more, 0 without (the groups of one are the wide passes' vehicles then).
static const uint VW_GROUPS = 10u;
// Words the gate's clear modes zero: the self split's arguments (two kinds, three step
// slots of three words: selfArgsAt, selfWalkArgsAt) and the surface pass's (five
// kinds: surfArgsAt).
static const uint VW_CLEAR_SELF = 18u;
static const uint VW_CLEAR_SURF = 45u;

// Workgroups of 256 threads for n elements (the plan's: at least one).
uint vwGroups(uint n) { return max((n + 255u) / 256u, 1u); }
void vwPut(uint slot, uint x)
{
    gVvWide[4u * slot] = x;
    gVvWide[4u * slot + 1u] = 1u;
    gVvWide[4u * slot + 2u] = 1u;
}
// The plan's arguments at word w into slot `slot`, x times `old` (0 or 1).
void vwPlan(uint slot, uint w, uint old)
{
    gVvWide[4u * slot] = old * gArgs[w];
    gVvWide[4u * slot + 1u] = gArgs[w + 1u];
    gVvWide[4u * slot + 2u] = gArgs[w + 2u];
}

// One workgroup, after the contact plan's passes, every frame. The step word picks what it
// does (a parameter copy each):
//   0  binding 10 the contact plan's arguments: from the plan's count of groups of two
//      or more (vvArgs word 15, that count plus one; 0 in a plan before that word: its
//      group count, word 3; with the arguments in every snapshot) the slots above.
//   1  binding 10 the self split's arguments: zeroed.
//   2  binding 10 the surface pass's arguments: zeroed.
// (1 and 2, at a frame's start where the wide frame's walk, pairs and surface dispatches
// are not today's path's own: a step's slot is otherwise cleared by the dispatch of the
// step before, which gets no workgroup in a frame with a group. Zeroing every slot at a
// frame's start changes nothing for a frame that writes them: the first step's is clear
// then already and each later one is cleared before its step.)
//   3  binding 10 the contact plan's arguments: every vehicle's own step on the wide
//      passes whatever the plan holds (explicit_plan::members_wide, §8.67): the wide
//      passes' counts; the other slots as in a frame with a group (that schedule sizes
//      its split group path dispatches from the plan's arguments, not from these).
[shader("compute")]
[numthreads(64, 1, 1)]
void explicit_vv_gate(uint3 id : SV_DispatchThreadID)
{
    uint mode = gP.pad2;
    if (mode == 1u || mode == 2u)
    {
        // (A thread a word: no loop.)
        if (id.x < (mode == 1u ? VW_CLEAR_SELF : VW_CLEAR_SURF)) gArgs[id.x] = 0u;
        return;
    }
    uint multi = gArgs[15] != 0u ? gArgs[15] - 1u : gArgs[3];
    uint wide = mode == 3u || multi == 0u ? 1u : 0u;
    // (Slot VW_GROUPS + k on thread k: the plan's words 16, 20, 24, 32, 36, 44.)
    if (id.x < 6u) vwPlan(VW_GROUPS + id.x, id.x < 3u ? 16u + 4u * id.x : (id.x < 5u ? 20u + 4u * id.x : 44u), 1u - wide);
    if (id.x != 0u) return;
    uint nv = gP.vehicles;
    vwPut(VW_NV, wide * nv);
    vwPut(VW_NV2, wide * 2u * nv);
    vwPut(VW_NV3, wide * 3u * nv);
    vwPut(VW_VEH, wide * vwGroups(nv));
    vwPut(VW_NODES, wide * vwGroups(gP.totalNodes));
    vwPut(VW_NODES_ALL, wide * vwGroups(gP.totalNodes + gP.groupTotal + nv * GRID_BUCKETS));
    vwPut(VW_BEAMS, wide * vwGroups(gP.totalBeams));
    vwPut(VW_BEAMS_ALL, wide * vwGroups(gP.totalBeams + gP.totalCands + gP.totalTris));
    vwPut(VW_END, wide * vwGroups(gP.totalTris + gP.totalBeams));
    vwPut(VW_OLD, (1u - wide) * nv);
}

// The solo frame's bounds check for node gi of vehicle v (nodeUpdateSolo and its
// variants under EB_VV_SOLO, and the frame's end): the position the last step left
// against the frame's allowed box, relative to the vehicle's origin; outside, the
// vehicle reported (an atomic maximum: in any order the same). The box as the solo
// frame's lane 0 keeps it (gsVvBounds: centre and half extents), here from the two
// records a thread.
void wideVvBounds(uint gi, uint v, float3 origin)
{
    float3 lo = asfloat(gMisc[vvRec(v, VV_ALLOWED_LO)].xyz) - origin;
    float3 hi = asfloat(gMisc[vvRec(v, VV_ALLOWED_HI)].xyz) - origin;
    float3 centre = 0.5 * (lo + hi);
    float3 half = 0.5 * (hi - lo);
    if (any(abs(gNodes[gi * 3u].xyz - centre) > half)) vvReportOutside(v);
}

// explicit_beams_wide_nodes with the bounds check: a node's thread checks the position
// its last step left before it updates it, as nodeUpdateSolo does (never a retired
// node's: its node phase returns before the check).
[shader("compute")]
[numthreads(256, 1, 1)]
void explicit_beams_wide_nodes_vv(uint3 id : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID)
{
    // (Every vehicle a group's member, its own step here: the members' box, mwNodes.)
    if (mwOn())
    {
        mwNodes(id, lid);
        return;
    }
    uint i = id.x;
    if (i < gP.totalNodes && !(gP.retireBase != 0u && nodeRetired(i)))
    {
        uint v = gStatic[gP.nodeInfoBase + i].w;
        wideVvBounds(i, v, vehicleOrigin(v));
    }
    explicit_beams_wide_nodes(id, lid);
}

// --- Every vehicle's own step on the wide passes under vehicle contact (mwOn; §8.67) ---
// With vehicle contact every vehicle is a member of a contact group (one without partners
// a group of its own), its step a workgroup of its own (contactMemberStep). In a frame of
// explicit_plan::members_wide the members' steps run on the wide passes instead: what a
// member's step runs that a wide step does not is here, each item on the same values.
// The member's contact box of the step (memberBox): node i's position after its update
// into this parity's keys, out past its largest contact offset, and the frame bounds
// check of it; a vehicle's first node also clears the other parity's keys for the next
// step. memberBox takes the minimum and maximum over a lane's nodes and then steps them
// out by the offset: each node stepped out alone gives the same keys (a float
// subtraction is monotone, so the smallest stepped-out value is the stepped-out
// smallest), and the check fails for a lane's box exactly when it fails for one of its
// nodes. The keys are atomic minima and maxima, the report an atomic maximum: any order.
void mwBox(uint i, uint v, uint nodeOff, float3 origin, uint parity, bool clear)
{
    if (clear && nodeOff == i)
    {
        uint other = vvBoxKey(v, parity ^ 1u);
        for (uint k = 0u; k < 6u; k++) gAcc[other + k].store(k < 3u ? VV_INT_MAX : VV_INT_MIN);
    }
    float3 x = nf3(origin + gNodes[i * 3u].xyz);
    float om = contactOffMax(v);
    float3 lo = x - float3(om, om, om);
    float3 hi = x + float3(om, om, om);
    uint key = vvBoxKey(v, parity);
    gAcc[key].min(vvKey(lo.x));
    gAcc[key + 1u].min(vvKey(lo.y));
    gAcc[key + 2u].min(vvKey(lo.z));
    gAcc[key + 3u].max(vvKey(hi.x));
    gAcc[key + 4u].max(vvKey(hi.y));
    gAcc[key + 5u].max(vvKey(hi.z));
    if (any(lo < asfloat(gMisc[vvRec(v, VV_ALLOWED_LO)].xyz)) || any(hi > asfloat(gMisc[vvRec(v, VV_ALLOWED_HI)].xyz)))
        vvReportOutside(v);
}
// The node pass, then each node's box (no solo bounds check: a member's is the box's).
void mwNodes(uint3 id, uint3 lid)
{
    explicit_beams_wide_nodes(id, lid);
    uint i = id.x;
    if (i >= gP.totalNodes) return;
    uint v = gStatic[gP.nodeInfoBase + i].w;
    uint4 misc = gVt.rec[WIDE_MAX_VEHICLES * 4u + v];
    mwBox(i, v, gVt.rec[v * 4u].x, asfloat(misc.xyz), (misc.w + wideStep()) & 1u, true);
}
// With centred damping, after the centred nodes' pass: a centred vehicle's box again
// (memberBox after centredPhase: the union of both boxes in the keys).
void mwCentredBox(uint i)
{
    if (i >= gP.totalNodes || gP.centredDv == 0u) return;
    uint v = gStatic[gP.nodeInfoBase + i].w;
    if ((gVt.rec[v * 4u + 3u].x & FLAG_CENTRED) == 0u) return;
    uint4 misc = gVt.rec[WIDE_MAX_VEHICLES * 4u + v];
    mwBox(i, v, gVt.rec[v * 4u].x, asfloat(misc.xyz), (misc.w + wideStep()) & 1u, false);
}

// The members' wide frame's own module (mwOn; explicit_plan::members_wide): a workgroup a
// vehicle, what of a member's step the wide passes do not run, with the member's own
// functions (explicit_beams_split_step.slang) on the same lanes as the members' module.
// Copy s (its step word s): the coupling's and the wheels' part at step s's start
// (splitMemberHead's before its node phase: the members' partition of lanes, a group
// past CPL_GS_VEHICLES members or with header bit 4 its integration without the
// reactions, the wheels whole, none of them ahead). (A member's contact offsets at its
// step's end: the wide hits kernel's end, explicit_beams_wide_hits.)
// Every vehicle is a group's member (no vehicle sleep in such a frame); a vehicle in no
// group is not stepped, as by splitMemberHead.
#include "explicit_beams_split_step.slang"
[shader("compute")]
[numthreads(EB_LANES, 1, 1)]
void explicit_beams_wide_members_vv(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    uint v = gid.x;
    uint lane = lid.x;
    uint s = gP.pad2;
    if (v >= gP.vehicles || s >= gP.steps) return ebLoopCapFlush();
    uint4 fl = gMisc[vvRec(v, VV_FLAGS)];
    uint4 G = fl.y != 0u ? gMisc[gP.vvGroups + fl.z] : uint4(0u, 0u, 0u, 0u);
    uint k = splitUniform(lane, G.y);
    if (k == 0u) return ebLoopCapFlush();
    uint rank = gMisc[vvRec(v, VV_MEMBER)].x;
    if (lane == 0u)
    {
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
    splitCoupleStep(v, rank, k, lane, s, coupleOn);
    splitDrive(v, lane, s, driveOn, false);
    ebLoopCapFlush();
}

// explicit_beams_wide_close with the frame's last bounds check: every node of the
// vehicle at the last step's position (the solo frame's end, retired nodes included),
// on the vehicle's thread. (With mwOn: no frame end here, the groups' end runs it; this
// module is the centred nodes' box pass, a thread a node, mwCentredBox.)
[shader("compute")]
[numthreads(256, 1, 1)]
void explicit_beams_wide_close_vv(uint3 id : SV_DispatchThreadID)
{
    if (mwOn())
    {
        mwCentredBox(id.x);
        return ebLoopCapFlush();
    }
    uint v = id.x;
    if (v < gP.vehicles)
    {
        uint4 r0 = gStatic[v * 4u];
        float3 origin = asfloat(gMisc[v].xyz);
        for (uint i = 0u, iStop = EB_END(606, i, r0.y, 1u); i < iStop; i++) wideVvBounds(r0.x + i, v, origin);
    }
    explicit_beams_wide_close(id);
}
