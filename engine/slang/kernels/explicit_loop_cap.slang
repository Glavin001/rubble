// Loop caps, in the source so every target has them (WGSL, MSL, CUDA). A kernel
// loop that never ends holds the GPU (on Apple Silicon it can stall the window
// server and the whole machine), so no loop of the explicit kernels runs unbounded:
// * a loop with a constant bound (a literal or a static const, a constant step)
//   is finite as written;
// * a counted loop `for (uint i = a; i < n; i += s)` with n and s loop-invariant
//   takes its end once: `for (uint i = a, iStop = EB_END(ID, i, n, s); i < iStop;
//   i += s)`, n clamped to at most EB_LOOP_CAP passes from a and below the
//   counter's wrap (a zero step: no pass);
// * any other loop counts its passes, `EB_PASS(ID, guard)` first in its body.
// ID is the loop's own number, written in the source once and never reused (not
// __LINE__: a line added anywhere above would change every module below it, and
// with it Chrome's and nvcc's caches of modules whose code did not change).
// engine-webgpu's tests/explicit_loop_cap.rs checks every id is there and used once,
// and names the next free one.
// EB_LOOP_CAP is far above any legitimate count, so a capped loop computes what
// an uncapped one does. A loop held to its cap (a clamped end, or a counter past
// the cap) raises the sticky flag gAcc[EB_LOOP_CAP_WORD] (atomic max of
// EB_LOOP_CAP_TAG | its id, where the entry point ends: ebLoopCapFlush)
// and the host reports the frame as an error
// (engine_exec::explicit_plan::explicit_loop_cap_hit). engine-webgpu's
// tests/explicit_loop_cap.rs checks every loop of explicit_beams.slang and its
// includes has one of the three forms; explicit_loop_cap_test.slang runs a runaway
// on each target (engine-webgpu, engine-metal, engine-cuda tests explicit_loop_cap).
//
// The including file declares `gAcc` (RWStructuredBuffer<Atomic<int>>) and defines
// EB_LOOP_CAP_WORD, the flag's index in it (explicit_beams.slang: gP.loopCapWord,
// gAcc's last word).
static const uint EB_LOOP_CAP = 1u << 20;
static const uint EB_LOOP_CAP_TAG = 1u << 24;
// The stopped loop (the highest id), kept per invocation and written to gAcc
// once, where the entry point ends (a flag write at each loop changes the
// kernels' codegen: Metal's fast math then rounds differently).
static uint ebLoopHit = 0u;
void ebLoopCapHit(uint id)
{
    ebLoopHit = max(ebLoopHit, EB_LOOP_CAP_TAG | id);
}
// Every entry point with a capped loop ends with this: `ebLoopCapFlush();` last
// and `return ebLoopCapFlush();` for each return.
void ebLoopCapFlush()
{
    if (ebLoopHit != 0u)
    {
#ifdef EB_LOOP_CAP_STORE
        // An including file with its own status word (vehicle_coupling.slang).
        EB_LOOP_CAP_STORE(ebLoopHit);
#else
        gAcc[EB_LOOP_CAP_WORD].max(int(ebLoopHit));
#endif
    }
}
// The pass budget (an including file that defines EB_LOOP_BUDGET, the explicit frame
// kernels: gP.loopBudget, the host's bound on one invocation's legitimate passes in a
// frame; 0 none). The caps above bound each loop, but nested loops multiply them, so
// a corrupt count could hold the GPU for minutes. Every budgeted loop draws its passes
// from one per-invocation count (a register): EB_END its granted passes, EB_PASS one a
// pass. Past the budget the loops end at once and the sticky flag above is raised, so
// a bad state fails its frame in milliseconds. A loop that reaches a barrier must end
// alike on every lane, so it takes EB_END_UNIFORM / EB_PASS_UNIFORM, capped as above
// but not budgeted (engine/tools/explicit-2khz/barrier_loops.py lists them). The
// budget is far above any legitimate count, so a budgeted loop computes what an
// uncapped one does.
static uint ebSpent = 0u;
// The loop census (measurement only: a census build, `explicit_beams_census.slang`, which
// defines EB_LOOP_CENSUS; no shipped module defines it, so none of this is in them). Per
// loop id, two words at gAcc's end (found from the buffer's length, so past every region of
// any layout): the loop's entries (an EB_END / EB_END_UNIFORM loop: once per invocation that
// reaches it; an EB_PASS loop: none) and its passes. The host appends the region when
// RUBBLE_LOOP_CENSUS=1 (`pad_fleet_next`) and marks it with EB_LOOP_CENSUS_MAGIC in its
// first word; without the mark nothing is written. Counts only: no value the frame computes
// reads them, so a census build's results are its own build's (not timed: every loop
// entry is an atomic).
#ifdef EB_LOOP_CENSUS
static const uint EB_LOOP_CENSUS_IDS = 2048u;
static const int EB_LOOP_CENSUS_MAGIC = 0x43454E53; // "CENS"
void ebCensus(uint id, uint entries, uint passes)
{
    uint words, stride;
    gAcc.GetDimensions(words, stride);
    if (words < 1u + 2u * EB_LOOP_CENSUS_IDS || id >= EB_LOOP_CENSUS_IDS) return;
    uint at = words - 1u - 2u * EB_LOOP_CENSUS_IDS;
    if (gAcc[at].load() != EB_LOOP_CENSUS_MAGIC) return;
    if (entries != 0u) gAcc[at + 1u + 2u * id].add(int(entries));
    if (passes != 0u) gAcc[at + 2u + 2u * id].add(int(passes));
}
#define EB_CENSUS(id, entries, passes) ebCensus(id, entries, passes)
#else
#define EB_CENSUS(id, entries, passes)
#endif
// (Branch-free, selects in place of the ifs: the same ends and counts. Every capped loop
// inlines it (~220 copies in a frame module), and its branches cost the GPU drivers'
// compilers ~20% of the frame's compile; engine/docs/measurements/kernel-compile-time.md.)
uint ebEnd(uint start, uint bound, uint step, uint id, bool budgeted)
{
    uint end = min(bound, max(start + min(step, 0xFFFFFFFFu / EB_LOOP_CAP) * EB_LOOP_CAP, start));
    end = min(end, 0xFFFFFFFFu - max(step, 1u) + 1u);
#ifdef EB_LOOP_BUDGET
    uint budget = select(budgeted, EB_LOOP_BUDGET, 0u);
    uint s = max(step, 1u);
    // Passes this loop grants (none when it is empty), then the budget's rest: past
    // it, the loop ends at the budget and the count is spent; else the count grows.
    uint passes = select(end > start, (end - start - 1u) / s + 1u, 0u);
    uint left = budget - min(ebSpent, budget);
    bool over = select(budget != 0u, passes > left, false);
    end = select(over, start + left * s, end);
    ebSpent = select(budget == 0u, ebSpent, select(over, budget, ebSpent + passes));
#endif
    ebLoopHit = max(ebLoopHit, select(end < bound, EB_LOOP_CAP_TAG | id, 0u));
#ifdef EB_LOOP_CENSUS
    EB_CENSUS(id, 1u, select(end > start, (end - start - 1u) / max(step, 1u) + 1u, 0u));
#endif
    return end;
}
// One pass of a counted loop from the budget (false: none left).
bool ebSpend()
{
#ifdef EB_LOOP_BUDGET
    uint budget = EB_LOOP_BUDGET;
    if (budget != 0u)
    {
        if (ebSpent >= budget) return false;
        ebSpent += 1u;
    }
#endif
    return true;
}
#define EB_END(id, start, bound, step) ebEnd(start, bound, step, id, true)
// A barrier loop also stops at `most` passes, its real maximum (steps a frame, members a
// group, ...), uniform across the workgroup like its bound.
// The end from the cap and `most` alone (never the budget's per-invocation count: Tint's
// uniformity analysis must see the bound uniform, so the barriers inside stay legal).
uint ebEndMost(uint start, uint bound, uint step, uint id, uint most)
{
    uint s = max(step, 1u);
    uint passes = max(min(EB_LOOP_CAP, most), 1u);
    uint end = min(bound, max(start + min(s, 0xFFFFFFFFu / passes) * passes, start));
    end = min(end, 0xFFFFFFFFu - s + 1u);
    end = select(step == 0u, min(end, start), end);
    ebLoopHit = max(ebLoopHit, select(end < bound, EB_LOOP_CAP_TAG | id, 0u));
#ifdef EB_LOOP_CENSUS
    EB_CENSUS(id, 1u, select(end > start, (end - start - 1u) / s + 1u, 0u));
#endif
    return end;
}
#define EB_END_UNIFORM(id, start, bound, step, most) ebEndMost(start, bound, step, id, most)
#ifdef EB_LOOP_CENSUS
// (A census build: each pass of a pass-counted loop counted too; its entries are not seen.)
#define EB_PASS(id, guard) EB_CENSUS(id, 0u, 1u); if (++guard > EB_LOOP_CAP || !ebSpend()) { ebLoopCapHit(id); break; }
#define EB_PASS_UNIFORM(id, guard, most) EB_CENSUS(id, 0u, 1u); if (++guard > min(EB_LOOP_CAP, most)) { ebLoopCapHit(id); break; }
#else
#define EB_PASS(id, guard) if (++guard > EB_LOOP_CAP || !ebSpend()) { ebLoopCapHit(id); break; }
#define EB_PASS_UNIFORM(id, guard, most) if (++guard > min(EB_LOOP_CAP, most)) { ebLoopCapHit(id); break; }
#endif
