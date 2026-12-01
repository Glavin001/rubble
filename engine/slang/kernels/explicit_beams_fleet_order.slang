// --- A group's levels in one pass (EB_CONTACT_ORDER modules only:
// explicit_beams_split_grouporder*; included by explicit_beams_fleet_once.slang under that
// define, so every other module's code is unchanged);
// engine/docs/measurements/contact-order-options.md ---
// Today (fleetLevelsOnceTry's rounds): owner v's level is 1 + the highest level of an
// earlier owner u < v with hits whose touched vehicles ({u} and its partners) meet v's,
// found by relaxation: a round a barrier pair and every owner against every other, until
// nothing changes (as many rounds as the longest chain, plus one). The same levels in one
// pass: lane 0 takes the owners in member order, and an owner's level is one past the
// highest level holding an owner it meets, each level's touched vehicles kept as a union
// (two words: a group has at most 64 members). An owner meets a level's union exactly
// when it meets one of the level's owners, so the levels are the rounds' own: the same
// order, the same results bit for bit. Mode 1 in bits 16-18 of the word after the beam
// order (gP.beamOrderPad0; explicit_plan's CONTACT_ORDER_CHAIN).
// (Measured and removed, results changed: other orders of the same hits, the hits applied
// together, levels past a cap deferred or applied together; the doc keeps their numbers.)
static const uint CO_INV = 640u; // gsOff: per member its place among the owners with hits + 1
static const uint CO_COL = 704u; // gsOff: per level its owners' touched vehicles (two words)

uint coMode() { return (gP.beamOrderPad0 >> 16u) & 7u; }

// Before the rounds (gsPart holds each listed owner's partners and touched vehicles; every
// owner with hits at level 1): the levels assigned here, true (uniform) when the rounds are
// not to run.
bool coAssign(uint k, uint off, uint lane, uint H)
{
    if (coMode() != 1u || H == 0u) return false;
    for (uint m = lane, mStop = EB_END(1101, m, k, LANES); m < mStop; m += LANES) gsOff[CO_INV + m] = 0u;
    sync();
    for (uint j = lane, jStop = EB_END(1102, j, H, LANES); j < jStop; j += LANES) gsOff[CO_INV + gsOff[j]] = j + 1u;
    sync();
    if (lane == 0u)
    {
        uint used = 0u;
        for (uint m = 0u, mStop = EB_END(1103, m, k, 1u); m < mStop; m++)
        {
            uint j1 = gsOff[CO_INV + m];
            if (j1 == 0u) continue;
            uint sx = gsPart[4u * (j1 - 1u) + 2u];
            uint sy = gsPart[4u * (j1 - 1u) + 3u];
            // One past the highest level holding an owner it meets.
            uint c = 0u;
            for (uint cc = 0u, ccStop = EB_END(1106, cc, used, 1u); cc < ccStop; cc++)
            {
                if ((gsOff[CO_COL + 2u * cc] & sx) != 0u || (gsOff[CO_COL + 2u * cc + 1u] & sy) != 0u) c = cc + 1u;
            }
            if (c == used)
            {
                gsOff[CO_COL + 2u * c] = 0u;
                gsOff[CO_COL + 2u * c + 1u] = 0u;
                used++;
            }
            gsOff[CO_COL + 2u * c] |= sx;
            gsOff[CO_COL + 2u * c + 1u] |= sy;
            gNext[flLevelAt(vvMember(off, m))] = c + 1u;
        }
    }
    sync();
    return true;
}
