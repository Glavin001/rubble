// --- Measurement only: ballast workgroups riding in other dispatches ---
// (engine/docs/measurements/perf-burn-down.md, "Rides: inventory and bounds".) Built only
// into the measurement source explicit_beams_ride_src.slang (RUBBLE_EB_SRC), never into a
// shipped module. At run time each part is selected by a bit of the ablation mask in the
// word after the beam order (bits 0..13, which only EB_ABLATE builds read otherwise;
// FramePlanner::set_ride_ballast, `--ab-switch ridepairs | riderest | rideoffsets`):
//   RIDE_PAIRS (16): RIDE_PAIRS_ROWS more rows of the self split's pairs dispatch (in both
//     halves of an A/B; the rows past the vehicles' return at once), whose x < RIDE_PAIRS_COLS
//     workgroups (64 lanes) run a ballast: every lane a dependent chain of RIDE_PAIRS_LINKS loads.
//   RIDE_REST (128): RIDE_REST_ROWS more rows of the members' rest dispatch (SPLIT_MEMBER_ARGS,
//     both halves), every workgroup of them a ballast of RIDE_REST_LINKS links a lane.
//   RIDE_SKIP_OFFSETS (1): the members' contact offsets skipped (time only: the results
//     differ), to time the offsets inside the step dispatch.
// The ballast reads gNext and writes nothing any kernel reads (the status word only if a
// member index were impossible, which no state has), so with RIDE_SKIP_OFFSETS clear the
// results are the same bit for bit; the extra rows change only the dispatches' sizes.
#ifndef EXPLICIT_BEAMS_RIDE_BALLAST
#define EXPLICIT_BEAMS_RIDE_BALLAST
// (Calibrated on the 8-car pile, Metal, by dispatch profile with chains longer than the
// dispatch: the pairs' ballast 600 links 82 us, 1200 links 158 us; the rest's 104 and 201 us.
// So 120 and 94 links ≈ 22 us a workgroup, the fleet elements' dispatch, 22 us. 32 extra
// pairs rows cost 11 us a dispatch empty, 8 rows ~2 us: 8 rows, columns 0..3 the ballast's.)
#ifndef RIDE_PAIRS_ROWS
#define RIDE_PAIRS_ROWS 8u
#endif
#ifndef RIDE_PAIRS_COLS
#define RIDE_PAIRS_COLS 4u
#endif
#ifndef RIDE_PAIRS_LINKS
#define RIDE_PAIRS_LINKS 120u
#endif
#ifndef RIDE_REST_ROWS
#define RIDE_REST_ROWS 2u
#endif
#ifndef RIDE_REST_LINKS
#define RIDE_REST_LINKS 94u
#endif
static const uint RIDE_SKIP_OFFSETS = 1u;
static const uint RIDE_PAIRS = 16u;
static const uint RIDE_REST = 128u;

bool rideOn(uint bit) { return (gP.beamOrderPad0 & bit) != 0u; }

// A lane's chain of `links` dependent loads (no barrier: the lanes run apart, as the
// thread-per-element kernels they stand in for).
void rideChain(uint lane, uint links)
{
    if (gP.vehicles == 0u || gP.vvMembers == 0u) return;
    uint nv = gP.vehicles;
    uint u = lane % nv;
    for (uint i = 0u, iStop = EB_END(1465, i, links, 1u); i < iStop; i++)
        u = gNext[gP.vvMembers + (u + i) % nv];
    if (u == 0xFFFFFFFFu) ebLoopCapHit(1466);
}
#endif
