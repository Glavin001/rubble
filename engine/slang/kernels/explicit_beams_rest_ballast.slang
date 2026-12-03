// --- Measurement only: a ballast workgroup in the self split's rest dispatch ---
// (engine/docs/measurements/perf-burn-down.md, "A plan beside the rest".) Built only into
// the measurement source explicit_beams_ballast_src.slang (RUBBLE_EB_SRC), never into a
// shipped module; at run time only with the word after the beam order's bit 14
// (explicit_plan::REST_BALLAST_PAD, `--ab-switch restballast`).
//
// The question: does a workgroup of another role ride in the rest dispatch's idle cores
// for free? The ballast stands in for the fleet plan's first part (one workgroup, a long
// chain of dependent loads with barriers): workgroup (0, 1) of the rest dispatch, whose
// second row has nothing to do without PERF_SPLIT_WHEELS_AHEAD, runs REST_BALLAST_LINKS
// links of a chain: lane 0 loads a member's index at an index the last load gave, every
// lane takes it through workgroup memory (splitUniform: three barriers). It reads and
// writes nothing any kernel reads (workgroup memory only; the status word only if a member
// index were impossible, which no state has), so the results are the same bit for bit.
#ifndef REST_BALLAST_LINKS
#define REST_BALLAST_LINKS 100u
#endif
static const uint REST_BALLAST_PAD = 16384u;

void restBallast(uint lane)
{
    if ((gP.beamOrderPad0 & REST_BALLAST_PAD) == 0u || gP.vehicles == 0u || gP.vvMembers == 0u) return;
    uint nv = gP.vehicles;
    uint u = 0u;
    for (uint i = 0u, iStop = EB_END_UNIFORM(1490, i, REST_BALLAST_LINKS, 1u, REST_BALLAST_LINKS); i < iStop; i++)
    {
        u = splitUniform(lane, lane == 0u ? gNext[gP.vvMembers + (u + i) % nv] : 0u);
    }
    if (u == 0xFFFFFFFFu) ebLoopCapHit(1491);
}
