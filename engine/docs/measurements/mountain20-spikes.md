# The 20-car mountain's 300 ms steps (2026-12-01)

Branch `claude/mountain20-spikes` (from `claude/vehicle-architecture` with
`claude/vehicle-sleep-lab` merged). Every number: generated sedan (`out/gen/sedan_new`,
byte for byte the sleep study's car), wgpu on Metal (Apple M3 Max, the GPU shared with
other sessions through the lock), `vehicle_lab --measure mountain-perf --terrain ledges
--rockslide 0 --surface 0 --self-split 1 --timing step --vehicle-sleep 0` with
`RUBBLE_VV_WIDE=0` (Chrome's schedule), the `fast` cargo profile (same kernels and
optimisation level as release).

## Cause

**An owner past its pair list's room took the one-thread-a-triangle fallback.** At
t = 25.433 s one car of the 20 (car 9) lists 39,887 (triangle, contact point) pairs in a
pass, past the kernel's `TRI_PAIR_CAP` (32,768, `explicit_beams_triangles.slang`). The
fleet-wide pairs dispatch (`GroupOp::Fleet` part 8, "explicit fleet pairs",
`fleetWideTests` in `explicit_beams_fleet_plan.slang`) then tested that owner's listed
triangles inline, **one thread a triangle** (`flWalkInline(va, q, 0, 1)`). Car 9 has 24
collision triangles 40 to 363 m long that sweep through the pile; each walks every one of
the owner's ~8,500 candidates (vvInBox, then vvFind on ~5,000 of them) in one chain of
loads: **7.6 ms a pass, 34 passes, 259 ms of the 296 ms frame**. The pair count stays past
the room from then on, so every step to the end of the run is 270 to 306 ms (155 steps
from t 25.43 to 28.0).

Dispatch split of a spike step (`--ab-profile` on the saved state `cars20_t25.42`, ms a
frame of 34 steps, each dispatch a timed pass):

| dispatch kind | t 25.0 (under the room) | t 25.42 before | after fix 1 | after fix 2 |
|---|---|---|---|---|
| explicit fleet pairs | 0.65 (19 µs each) | **259.16 (7,622 µs each)** | 7.58 (223 µs) | 4.45 (131 µs) |
| explicit fleet walk | 3.88 | 5.77 | 5.81 | 5.76 |
| explicit split levels | 13.94 | 13.98 | 14.18 | 13.89 |
| timed span | 35.52 | 296.37 | 48.04 | 41.14 |
| untimed frame (wall) | 34.29 | 291.98 | 46.59 | 39.71 |

Nothing else moves: no contact group crosses 64 vehicles (one group of 20 throughout,
because torn parts stretch every car's bounds over hundreds of metres), no fallback to the
old single-workgroup contact kernel (`Kernel::ContactBig`; the profile has no "large
groups" dispatch), the levels stay at 7 levels of one owner and 1 to 6 hits
(`AB_LEVELS=2`), no hit list overflows (car 9 has 0 hits; the error words are clean), no
loop runs to its cap, no NaN (the A/B's physical line: finite). Host time is not it:
the GPU's timestamps (frame 284 ms) and the wall clock (308 ms worst) agree.

**Why the triangles are 360 m long** (vehicle_lab `TRI_SPAN_DIAG=1` on the fixtures, and
`--beams`): the generated sedan's collision triangles 98 to 122 (and 367/390/446/451 on
some cars) bridge two parts that can tear apart, and they never die: some have no kill
beam at all (`tri_breaks` empty, e.g. tri 99 = nodes 441, 453, 36; its sides are joined
only by `JbeamAeroTri` records, k = 0, which are not structure), others have a kill beam
on the side that does not tear (e.g. tri 98 killed by beam 188 between nodes 33 and 36,
0.2 m, intact, while node 441 is 459 m away). When a part tears off and slides down the
ledges, its triangles stay alive and stretch with it. At t 25.42 car 9's longest is 363 m;
the triangles with no kill beam alone list 22,028 pairs at t 25.0 and 32,307 at t 25.42
(box test without the speed pads, a lower bound of the GPU's 39,887).

This is a content bug of its own, not fixed here (it changes physics: a collision surface
hundreds of metres long between a torn part and its car can stop other cars' nodes; it
needs the generator's kill rule, `evidence-before-physics-changes`): see "Follow-ups".

## Why 20 cars and not 8 or 32

Chance, not the car count. Every run has such triangles: at t 27.9 the 8-car run's
car 7 has 103 m triangles listing 6,836 pairs and car 4 74 m ones listing 6,968; the
32-car run's car 17 has 236 m triangles listing 15,022 pairs and car 4 62 m ones listing
7,698 (`TRI_SPAN_DIAG` on `cars8_t27.9` and `cars32_t27.9`). What crosses the room is how
many of the other cars' nodes a long triangle sweeps: in the 20-car run car 9's torn part
slid past the resting pile on the ledge at y ≈ −130 to −165 m with its triangles across
it. The 8-car (max 21.8 ms) and 32-car (max 87.5 ms) runs stay under the room to t 28
(re-run with the fix, same behaviour as the sleep study's runs).

## The fix (lossless, a plain bug fix, no switch)

`explicit_beams_fleet_plan.slang` only (the fleet tests' kernel file, owned by
`claude/fleet-tests-scale`: the edit is local to the over-room fallback).

1. The plan (after the walk) counts the over-room owners' listed triangles and gives each
   `parts = clamp(FL_WALK_THREADS / that, 1, 64)` threads (the walk's own split; 0 when no
   owner is past its room, so the dispatch's size is unchanged on every other state).
2. The pairs dispatch's over-room threads (`flPairsOver`): first the over owners' listed
   triangles in `parts` threads each (`vvTriangleCandsGrid`'s sub/subs: cells, or
   candidates for a triangle past the grid's 64 cells), skipping a triangle the walk marked
   big (`fkListed` bit 1, `flWalkBox`); then the walk's big triangles (`flListAt`),
   `FL_BIG_PARTS` (128) threads each, an over owner's alone. Exactly the walk's own
   division of a triangle's candidates among threads (`flWalkBoxed`), with the tests the
   inline path always ran. One call site of `vvTriangleCandsGrid` (the compilers inline
   every call).

Every (triangle, candidate) of an over owner is tested once, as before; the hits go to
the same list by atomic add as before (the levels order them canonically), so the results
are the same bit for bit. It is a plain bug fix (a pathological serial fallback), not a
setting: on any state with no owner past its room nothing runs differently (the plan
writes 0 where it wrote 0), and where one is past, the results are the same.

## Before / after

**The spike state** (`cars20_t25.42`, `--ab-switch kernel --ab-kernel-dir` the base
build's WGSL, bit-exact, 4 frames): bit for bit; **353.2 → 42.4 ms a frame**
(bit-exact arithmetic is slower than the page's; fast arithmetic: 292 → 39.7 ms).
Step by step: base → fix 1 353.8 → 45.3, fix 1 → fix 2 46.1 → 42.2, each bit for bit.

**The whole run** (28 s, the page's arithmetic, GPU ms a step over t ≥ 8 s,
vehicles = the explicit frame and the coupling passes):

| run | median | p99 | max | final energy |
|---|---|---|---|---|
| before (sleep study's `m20-off`) | 30.24 | 292.08 | 306.34 | −68,528.938 kJ |
| after fix 1 | 30.90 | 43.29 | 49.90 (t 25.57) | −68,528.938 kJ |

The same trajectory to the joule (kinetic 1,687.485, potential −70,216.422 kJ both): the
fix changed no result over 1,680 steps. The worst step is now 50 ms at t 25.57 (the
ghost triangles' pairs tested inline, 4.5 ms of it after fix 2): the run's peak is the
pile, as on the other rows, no longer a cliff.

## Other spikes (step ≥ 3× the run's median)

Scanned every per-step CSV of the sleep study (`m8`, `m20`, `m32`, `d8`, `d32`, sleep
on and off, the sweeps, the wake runs) and this branch's runs:

| run | steps ≥ 3× median | in the explicit frame? | verdict |
|---|---|---|---|
| m20 off / on | 155 (t 25.43–28.0) | yes (frame 284–303 ms) | this bug |
| d8 off | 3 (t 3.98–4.08, span 46–59 ms) | no (frame 11–13 ms; wall worst 25.7 ms) | timestamp artefact |
| d8 bit-exact off / on | 26 / 14 (t 0.5–4.1, span ramps 53 → 140 ms) | no (frame 7 ms; wall worst 38 / 34 ms) | timestamp artefact |
| wake runs (flat arena) | 90–183 | no (frame ~6 ms; wall worst ≤ 22 ms, span worst 230–423 ms) | timestamp artefact (`gpu-marks-misattribute`) |
| m8, m32, d32, sweeps | 0 | | |

The non-m20 ones are the World step's span column (coupling passes' timestamps, which
misattribute on Metal), ramping by ~10 ms a step while the explicit frame and the wall
clock stay flat. The unexplained 443 ms step of the 8-car lab at t 7.9 s
(`profiling-webgpu.md`) is not in any of these 8-car runs (explicit frame max 21.8 ms);
by its shape (one step, 8 cars, no torn triangles that far yet) it was most likely the
same span artefact. Inference: that run's log is gone.

## Chrome and CUDA

**CUDA (Modal)**: see the matrix section below (the spike state as a portable fixture,
`mountain20_late.pfx`, two builds).

**Chrome: an argument, not a measurement.** The page runs the same schedule (the fleet
front and pairs are `GroupOp::Fleet` parts from the same planner, `RUBBLE_VV_WIDE=0`
matches it, and the same Slang module `explicit_beams_split_fleetplan*` is what Chrome
compiles), so whenever an owner passes 32,768 pairs in Chrome it takes the same
one-thread-a-triangle fallback, with Chrome's bounds checks on top. Whether it happens at
t 25 in Chrome is chance (the page's fast arithmetic differs from Metal's in the last
bits, and the trajectory with it), but the ghost triangles are in every run, so a player
who keeps the 20-car mountain running for half a minute will meet steps like these. The
peak gate's lab20 window ends at about 11 s of simulated time and never saw it. No
release web build was made (disk and the one-profile limit of this task).

## Recommendation for the peak gate

The gate's window reaches 11 s (lab20) and 8 s (lab32) of simulated time; the pages run
for minutes. Two cheap additions:

1. **Replay late saved states** in Chrome: the matrix row `mountain20_late` (this state)
   and, generally, a state every 5 s of a 60 s native run of each gate scenario, replayed
   with the page's frame-locked A/B harness (`--abSaveAll` states are already loadable);
   seconds each, and it covers what the page reaches only after minutes.
2. **A native long-window pre-gate**: `tools/vehicle-sleep/native-window.sh` with `SECS=60`
   for the gate's rows and the 3×-median scan above (frame column, wall-clock confirmed)
   as a check. Native Metal is 2–3× faster than the page, so it reaches t 60 s in about a
   minute a row.

## Checks

**CUDA, two builds** (`ENGINE_CUDA_FMAD=0 run.sh --cuda --base 527b44f29` = this branch
before the fix, head = the fix; Modal T4, one container, 3 processes a side, ms a frame):

| row | bit for bit | head | base | delta |
|---|---|---|---|---|
| drive | yes | 3.948 | 3.952 | −0.1 % |
| tumble | yes | 4.121 | 4.120 | +0.0 % |
| wall | yes | 4.266 | 4.274 | −0.2 % |
| pile2 | yes | 12.406 | 12.404 | +0.0 % |
| pile8 | yes | 21.666 | 21.674 | −0.0 % |
| pile32 | yes | 103.465 | 103.626 | −0.2 % |
| headon | yes | 13.383 | 13.397 | −0.1 % |
| side | yes | 15.607 | 15.575 | +0.2 % |
| bricks | yes | 4.516 | 4.524 | −0.2 % |
| rocks | yes | 4.059 | 4.069 | −0.2 % |
| barrier | yes | 11.753 | 11.781 | −0.2 % |
| truss | yes | 1.319 | 1.312 | +0.5 % |
| **mountain20_late** | yes | **79.394** | **574.877** | **−86.2 %** |

PASS. **CUDA reproduces the spike** (575 ms a frame on the T4 before, the same fallback)
and the fix (79 ms). CUDA's frame by module at the spike state with the fix
(`PROFILE_SPLIT=1`): split tests (front, walk, pairs) 27.8 ms, group 21.1, self-collision
member 16.2, pairs 4.7, front 3.7, self walk 3.1, fleet plan 2.9.

| check | result |
|---|---|
| spike state, kernel A/B against the base build's WGSL (Metal, bit-exact, 4 frames) | bit for bit, 355.9 → 42.3 ms |
| `fast-check.sh kernel` (`EXTRA=--ab-kernel-dir` the base WGSL), 21 fixtures incl. `cars20_t25.4` | 20 bit for bit; `cars1_t20.0` differs, and differs identically with the *same* kernels on both sides (`--ab-kernel-dir` this build's own store): the kernel-override harness on that one-car fixture, not this change (no vehicle contact there) |
| the 28 s 20-car run with the fix | same final energy as before to the joule; max 49.9 ms (was 306) |
| 8- and 32-car 28 s runs with the fix | max 21.8 / 87.5 ms, as the sleep study's |
| `explicit_loop_cap` | 6 passed |
| `fleet_contact_gpu` | 1 passed |
| `fleet_walk_gpu` | 1 passed |
| `group_split_gpu` | 3 passed |
| `levels_once_offsets_gpu` | 2 passed |
| `explicit_contact_gpu` | 26 passed, 2 ignored |
| `fleet_pair_room_gpu` (new: a column of six into a car whose torn front's triangles cross the column, kept candidates off, the fleet front against the group's own) | 1 passed: 30 frames bit for bit, 21 of them with an owner past the room (up to 39,238 listed pairs, 178 hits). It guards the over-room path's results; the spike's time is guarded by the fixture `cars20_t25.4` (`fast-check.sh --make 20`) and the matrix row `mountain20_late` (both: 355 ms a frame before the fix, 42 ms after) |
| `check.py` | ok (the lab's size lines raised: it was already past them on this branch) |
| `compile_cost.py --check` / `--dup-check` (this build's WGSL) | 0 failing / 0 failing; split_tests 4.7 s predicted, as before |
| `inline_budget.py` | ok after raising split_tests* 76,330 → 76,351 (+21 lines) |
| `fanout.py --check` | 120 files within their lines |
| Chrome validation (`kernels --browser-wgsl`, `EXPLICIT_WGSL_MODULES_ONLY=1`) | all 598 modules compile |

Not run: the Mac scenario matrix (the CUDA two-build matrix is the gate here; the Mac
one was stopped to keep the shared GPU free, owner instruction 2026-12-01), Chrome's
frame-locked A/B and a Chrome run to t 30 s (no release web build: one cargo profile
for this task), `perf-verify.sh` and Metal `vehicle_parity` (rung 3: the change has no
switch and changes no result on any state tested; the CPU reference has no fleet pair
list to compare against).

## Follow-ups (not fixed here)

- **Ghost collision triangles** on the generated sedan (tris 98–122, 367, 390, 446, 451):
  triangles bridging two parts that tear apart, with no kill beam or a kill beam on a side
  that does not tear, stay alive and stretch hundreds of metres. They are collision
  surfaces (they can stop other cars' nodes) and they are what put an owner past its pair
  room. A generator fix (every collision triangle killed by the beams that hold its
  nodes together, or killed when its nodes' pieces separate) changes physics: owner's
  decision per `evidence-before-physics-changes`.
- The over-room path is still ~7× the pair list's cost for the same pairs (4.45 against
  0.65 ms a frame): the inline tests re-walk every listed triangle of the owner. A room
  sized by need (a fleet-wide pool) would remove it; it is a layout change in the fleet
  kernels' domain.
