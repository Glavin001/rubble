// --- The order car-to-car hits are applied in, as a measured option (EB_CONTACT_ORDER
// modules only: explicit_beams_split_grouporder*; included by explicit_beams_fleet_once.slang
// under that define, so every other module's code is unchanged);
// engine/docs/measurements/contact-order-options.md ---
// These options CHANGE RESULTS (a different order of the same hits, or hits deferred): they
// exist to measure what a cheaper resolution of a pile's hits would cost in physics. Off by
// default; never on in a profile or in production code without the owner's decision.
//
// Today (fleetLevelsOnceTry's rounds): owner v's level is 1 + the highest level of an
// earlier owner u < v with hits whose touched vehicles ({u} and its partners) meet v's.
// The mode, bits 16-18 of the word after the beam order (gP.beamOrderPad0; explicit_plan's
// CONTACT_ORDER_*), its cap K in bits 19-24:
//   1 colour: owners in member order, each the smallest colour no earlier owner it meets
//     has (greedy colouring of the same conflict graph); colours applied in turn. The same
//     sequential scheme in another fixed order, fewer rounds.
//   2 simultaneous: every owner with hits at level 1, one round: every hit's residual
//     reads the accumulators of every hit's application (the mass split counts already
//     divide a node among all its hits of the substep). Only when every hit is two-body
//     (a pair that is not reads the accumulators in its application: order-dependent);
//     otherwise today's levels.
//   3 bounded depth: today's levels, those past K not applied in this substep (deferred:
//     the next substep finds the pairs again if they still touch).
//   4 bounded depth, simultaneous tail: today's levels, those past K applied together at
//     level K (every hit two-body; otherwise today's levels).
static const uint CO_INV = 640u; // gsOff: per member its place among the owners with hits + 1
static const uint CO_COL = 704u; // gsOff: per colour its owners' touched vehicles (two words)

uint coMode() { return (gP.beamOrderPad0 >> 16u) & 7u; }
uint coCap() { return max((gP.beamOrderPad0 >> 19u) & 63u, 1u); }

// Before the rounds (gsPart holds each listed owner's partners and touched vehicles): the
// levels assigned here, true (uniform) when the rounds are not to run.
bool coAssign(uint k, uint off, uint lane, uint H, bool allTwo)
{
    uint mode = coMode();
    // (Every owner with hits is at level 1 already: the rounds' start.)
    if (mode == 2u) return allTwo;
    // (Controls: 5 today's rule over the members in reverse order, the chain mirrored; 6
    // today's rule in member order by this code, the same levels as the rounds: bit for bit.)
    if ((mode != 1u && mode != 5u && mode != 6u) || H == 0u) return false;
    bool chain = mode != 1u;
    bool rev = mode == 5u;
    for (uint m = lane, mStop = EB_END(1101, m, k, LANES); m < mStop; m += LANES) gsOff[CO_INV + m] = 0u;
    sync();
    for (uint j = lane, jStop = EB_END(1102, j, H, LANES); j < jStop; j += LANES) gsOff[CO_INV + gsOff[j]] = j + 1u;
    sync();
    if (lane == 0u)
    {
        uint used = 0u;
        for (uint i = 0u, mStop = EB_END(1103, i, k, 1u); i < mStop; i++)
        {
            uint m = rev ? k - 1u - i : i;
            uint j1 = gsOff[CO_INV + m];
            if (j1 == 0u) continue;
            uint sx = gsPart[4u * (j1 - 1u) + 2u];
            uint sy = gsPart[4u * (j1 - 1u) + 3u];
            uint c = 0u;
            if (chain)
            {
                // One past the highest level holding an owner it meets.
                for (uint cc = 0u, ccStop = EB_END(1106, cc, used, 1u); cc < ccStop; cc++)
                {
                    if ((gsOff[CO_COL + 2u * cc] & sx) != 0u || (gsOff[CO_COL + 2u * cc + 1u] & sy) != 0u) c = cc + 1u;
                }
            }
            else
            {
                for (uint cStop = EB_END(1104, c, used, 1u); c < cStop; c++)
                {
                    if ((gsOff[CO_COL + 2u * c] & sx) == 0u && (gsOff[CO_COL + 2u * c + 1u] & sy) == 0u) break;
                }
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

// After the rounds: the simultaneous tail's levels past K brought down to K.
void coAfterRounds(uint k, uint off, uint lane, bool allTwo)
{
    if (coMode() != 4u || !allTwo) return;
    uint cap = coCap();
    for (uint m = lane, mStop = EB_END(1105, m, k, LANES); m < mStop; m += LANES)
    {
        uint v = vvMember(off, m);
        if (gNext[flLevelAt(v)] > cap) gNext[flLevelAt(v)] = cap;
    }
    sync();
}

// The highest level applied: bounded depth defers the levels past K.
uint coTop(uint top) { return coMode() == 3u ? min(top, coCap()) : top; }
