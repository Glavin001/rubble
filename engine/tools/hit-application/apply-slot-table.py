#!/usr/bin/env python3
# One-off: the levels' slot table (hit-application.md) into explicit_beams_fleet_once.slang.
import sys

fn = sys.argv[1]
s = open(fn).read()


def edit(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)


# 1. The table's function, before fleetLevelsOnceTry.
edit("""// fleetLevelsLat with each hit worked out once (see above).""", """// --- The owners' two-body slots and partners in one pass (hit-application.md) ---
// A hit's lane took its two-body slot (flSlot: the first entry of its owner's adjacency whose
// partner is the hit's vehicle) by walking the owner's adjacency, two dependent loads an
// entry; and one lane an owner walked it again for the owner's partners (the levels' masks).
// Here the lanes split every listed owner's adjacency between them (LANES / H lanes an
// owner, each entry once): each entry whose partner is a member puts its index into the
// table (owner j, partner's member rank) by atomic minimum, so the table holds the first
// matching entry, flSlot's; and its partner bit into the owner's masks by atomic or, the
// bits the walk ORed. In gsCount past word 0 (free here: the owners' count is read). Uniform;
// false (nothing done) when the table does not fit or the hits are past the lanes.
static const uint LVT_AT = 1u;
static const uint LVT_NONE = 0xFFFFFFFFu;
bool lvSlotTable(uint k, uint off, uint H, bool lat, uint lane)
{
    uint size = H * k;
    if (lat || H == 0u || LVT_AT + size + 2u * H > GRID_BUCKETS + REUSE_WORDS) return false;
    for (uint q = lane, qStop = EB_END(1202, q, size + 2u * H, LANES); q < qStop; q += LANES)
        gsCount[LVT_AT + q].store(q < size ? LVT_NONE : 0u);
    sync();
    uint per = LANES / H;
    uint j = lane / per;
    if (j < H)
    {
        uint v = vvMember(off, gsOff[j]);
        uint e1 = gNext[flAdjFirst(v + 1u)];
        for (uint e = gNext[flAdjFirst(v)] + lane % per, eStop = EB_END(1203, e, e1, per); e < eStop; e += per)
        {
            uint d = gNext[flAdjAt(e)];
            uint p = flPartner(d);
            uint rk = gMisc[vvRec(p, VV_MEMBER)].x;
            if (rk < k && vvMember(off, rk) == p) gsCount[LVT_AT + j * k + rk].min(e);
            if ((gNext[flBitsAt(d)] & 5u) != 1u) continue;
            if (rk < 32u) gsCount[LVT_AT + size + 2u * j].or(1u << rk);
            else if (rk < 64u) gsCount[LVT_AT + size + 2u * j + 1u].or(1u << (rk - 32u));
        }
    }
    sync();
    // The masks as the walk left them (fleetLevelsOnceTry's partner loop, skipped).
    for (uint q = lane, qStop = EB_END(1204, q, H, LANES); q < qStop; q += LANES)
    {
        uint m = gsOff[q];
        uint px = gsCount[LVT_AT + size + 2u * q].load();
        uint py = gsCount[LVT_AT + size + 2u * q + 1u].load();
        gsPart[4u * q] = px;
        gsPart[4u * q + 1u] = py;
        gsPart[4u * q + 2u] = px | (m < 32u ? 1u << m : 0u);
        gsPart[4u * q + 3u] = py | (m >= 32u ? 1u << (m - 32u) : 0u);
    }
    return true;
}

// The lane's hit's slot from the table (owner j, member a = gsOff[j], vehicle va; the hit's
// point of vehicle vh) as flSlot's kept value, so its vvSplitPoint reads it without the walk:
// the entry flSlot would find, the same slot. A partner that is not a member: flSlot walks.
void lvSlotSeed(uint j, uint k, uint off, uint va, uint vh)
{
    uint rk = gMisc[vvRec(vh, VV_MEMBER)].x;
    if (!(rk < k && vvMember(off, rk) == vh)) return;
    uint e = gsCount[LVT_AT + j * k + rk].load();
    gFlSlotVa = va;
    gFlSlotVh = vh;
    gFlSlotVal = e == LVT_NONE ? 0u : min(gNext[flSlotAt(gNext[flAdjAt(e)])], vvRoom() - 1u);
}

// fleetLevelsLat with each hit worked out once (see above).""")

# 2. The table before the lanes' hits.
edit("""    bool res = gP.vvSplit != 0u && gP.selfSplit != 0u;
    // The lane's hit, found once and worked out once (not with `lat`).""",
     """    bool res = gP.vvSplit != 0u && gP.selfSplit != 0u;
    // The owners' slots and partners in one pass (lvSlotTable).
    bool tab = lvSlotTable(k, off, H, lat, lane);
    // The lane's hit, found once and worked out once (not with `lat`).""")

# 3. The lane's slot seeded after its hit's vehicles are known.
edit("""        vh = gStatic[gP.nodeInfoBase + h].w;
        tn = gStatic[gP.triBase + gt];
        two = vvTwoBody(""", """        vh = gStatic[gP.nodeInfoBase + h].w;
        tn = gStatic[gP.triBase + gt];
        if (tab) lvSlotSeed(j, k, off, va, vh);
        two = vvTwoBody(""")

# 4. The partner walk only without the table.
edit("""    for (uint j = lane, jStop = EB_END(437, j, H, LANES); j < jStop; j += LANES)
    {""", """    for (uint j = lane, jStop = EB_END(437, j, tab ? 0u : H, LANES); j < jStop; j += LANES)
    {""")
open(fn, "w").write(s)
