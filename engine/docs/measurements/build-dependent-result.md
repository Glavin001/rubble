# The force computed twice: why the end state changed (2026-12-01)

## Verdict

**Not an engine defect, and not build-dependent. The measurement was not inert.** Measurement bit
2^16 of `tools/hit-application/measure.diff` recomputes each two-body self hit's force by calling
`selfTwoBodyForce` a second time. That function is not pure: it calls
`selfTwoBodyCore(..., shifts = true, ...)`, which on a dissipative surface also adds the hit's §37
position step (`shiftAdd`, atomic fixed-point adds into `gAcc` at `shiftAt(x)`) to the contacter
and the triangle's three nodes. The comment in the core says so ("Called once per hit"). The
duplicate therefore applied every hit's position step twice. The force it returned was the same
bits, so the census (which compared only the forces) saw zero mismatches, while the nodes'
positions moved further than they should have.

- The two halves of the A/B ran the same binary. `a2=MASK` is a runtime bit (`gP.beamOrderPad0`),
  so "code compiled in" was never the variable: executing the duplicate was.
- Each half repeated itself because double shifting is deterministic.
- The controls stayed bit for bit because none of them repeats a side effect: 2^0, 2^1 and 2^2
  recompute inside the core without a second `shiftAdd`; 2^14, 2^15 and 2^19 store the same words
  again; 2^17 adds zeros; 2^18 adds barriers.

**Which side is right:** the off half (the production kernel). The CPU reference
(`engine-softbody/src/explicit_beams.rs`, `apply_two_body_self_hits`) applies one position step
per hit, `q = δ·m`, shared by inverse mass. The on half applied 2·q.

**The fix** is to the measurement patch, not the engine. The duplicate (and the census's third
copy) must call the core with `shifts = false`:
`engine/tools/build-dependent/measure-force-twice-fix.diff`. Apply it after `measure.diff`. The
production kernels are unchanged, so **no scenario-matrix row's results change**, and there is
nothing that was wrong before. No permanent engine test is needed for an engine bug, because there
isn't one. The lesson for measurements is below.

## Evidence (CUDA, Modal T4, `ENGINE_CUDA_FMAD=0`, bit-exact, one build per line)

| Run | On half | pile8 | headon |
|---|---|---|---|
| `ha-bd-force` (repro (b)) | 2^16: `selfTwoBodyForce` again (shifts on) | **NO** | **NO** |
| `ha-bd-noshift` (same patch plus bit 2^24) | 2^24: the same force again via `selfTwoBodyCore(..., shifts = false, ...)` | yes | yes |
| `ha-bd-fixed` (`measure.diff` + the fix) | 2^16 with the fix | yes | yes |

- `ha-bd-fixed` was run on all five repro rows: pile8, pile32, headon, clash8 and mountain20_t7 are
  all bit for bit (PASS).
- `ha-bd-force` reproduces the first differing words exactly as the repro file lists them:
  - pile8: nodes [0] 0x3f375b2b / 0x3f368677; acc [39] 0xffffe944 / 0x0
  - headon: nodes [0] 0x3ee1924c / 0x3edbc57b
- The `acc` words that are non-zero on the on half and zero on the off half are consistent with a
  shift accumulator that holds an extra share.
- The only difference between the 2^16 and 2^24 duplicates is the `shifts` argument. Both store
  the same force bits, both call the same helpers, and both add similar code. One differs and the
  other is bit for bit, so the side effect is the whole cause.
- The experiment diff (2^24) is `engine/tools/build-dependent/no-shift-duplicate.diff` (it
  includes `measure.diff`).

I did not narrow to a first substep or move the duplicate around: once the side effect was found
in the code, a single A/B on the `shifts` argument settled it more directly than bisecting would.

## Candidates ruled out

- Uninitialised locals, a stale `groupshared` tail, races, and the compiler: not needed to explain
  anything. The A/B is one binary, and the one-argument change accounts for the whole difference.
- `budget` (lead 3): `contactResponse` sets `budget = 0.0` first, on every path.

## Other backends

The same patch would double the shift on Metal and WGSL too: it is the Slang source's semantics,
not a code-generation difference, so nothing is masked by zero-initialisation. There is no
backend defect to confirm. If you want a Mac check anyway, run
`engine/tools/explicit-2khz/fast-check.sh a2=65536` on pile8 with the unfixed patch, then with the
fixed one. Expect it to differ, then to be bit for bit.

## Rule for measurement patches

A "compute it twice" measurement must duplicate only pure work. Before duplicating a call, check
it for writes: atomics (`shiftAdd`, `accAdd`, `cfAdd`), stores, and `out` parameters that feed
later code. Kernel helpers named for their result can still have side effects:
`selfTwoBodyForce` returns a force and also applies a position step. A census that compares
only the returned value cannot see those side effects.
