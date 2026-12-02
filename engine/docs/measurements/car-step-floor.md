# One car's step against its floor: where the generated sedan's step goes (2026-12-01)

Branch `claude/car-step-floor` (main 222de927 plus `claude/perf-tools-2`). The question:
why does one generated sedan's own explicit step cost about 92 µs (the lab's lone-car
path, `drive`) and 177 µs (a member's step in the self-collision split mode, `pile8`) when
the hand-written floor kernel (`gpu-floor-vs-production.md`, perf doc §8.42) steps the same
car in 32–37 µs, and is there a lossless change that gives a multiple in Chrome?

**Answer (lead).** No single lossless change gives a multiple on the per-car step on the
WebGPU path the lab and Chrome run. The step is not one slow thing: it is a dozen dependent
phases, each 2–20 µs, each 1.5–4× its floor phase, and the one change that would remove
most of them at once (the floor's layout, state on chip for the frame) was already built in
Slang and lost through WGSL (PR #139). The largest single item is **self-collision**: on
the engine's default schedule (one workgroup a car, a frame a dispatch) it is 56–63 % of a
car's step at rest (66 µs of 117), 4.7× its floor, and that is a near-2× for that schedule.
On the lab's own paths (the ones Chrome runs) self-collision is already partly spread over
the GPU and is 27–44 % of a car's step. So **the STOP condition of the brief holds**: this
branch measures and ranks; it does not build a kernel change. What was built is the
measurement tooling (below), committed.

All figures: native wgpu on Metal, M3 Max (shared with other sessions through the GPU
lock), the generated sedan (`out/gen/sedan_new`, made by main's generator: 548 nodes,
4,343 beams, 574 collision triangles, 426 contact candidates, raycast wheels), bit-exact
on, ms per 60 Hz frame of 34 steps; µs a step = ms a frame / 34 × 1000. CUDA: Modal T4,
`ENGINE_CUDA_FMAD=0` not needed (one build, `perf=0`).

## 1. The decomposition

### 1.1 A car's step by feature (the feature ladder, measured)

`car_step_ladder` (new, `crates/engine-world-lab/examples/car_step_ladder.rs`) loads the
sedan as the lab does, parks N copies 8 m apart (vehicle contact off), and takes features
off one at a time, cumulatively. Each rung is a whole-frame wall time (submit and wait,
median of 60 frames after 30 warm-up). Stripping a feature is not shipped physics; this is
attribution only. Two runs (`out/logs/ladder-2.log`, `ladder-3.log`); one run's figures:

| rung (cumulative) | 1 car, frame kernel | 1 car, lab wide | 8 cars, frame kernel | 8 cars, wide | 20 cars, frame kernel | 20 cars, wide |
|---|---|---|---|---|---|---|
| full | 3.99 | 2.98 | 5.49 | 3.48 | 7.99 | 5.44 |
| − raycast wheels and drive | 4.12 | 3.10 | 5.99 | 3.64 | 8.44 | 5.27 |
| − self-collision (no candidates) | 1.76 | 2.16 | 2.02 | 2.37 | 3.06 | 3.41 |
| − anti-clip, two-body, dissipative words | 1.70 | 2.07 | 1.91 | 2.27 | 2.79 | 3.17 |
| − centred damping | 1.31 | 1.68 | 1.46 | 1.77 | 2.12 | 2.47 |
| − air drag | 1.29 | 1.69 | 1.46 | 1.81 | 2.11 | 2.47 |

"Frame kernel" is the engine's default (`explicit_beams_frame`, a workgroup of 512 lanes a
car, the whole frame one dispatch: what a World outside the lab runs). "Wide" is the lab's
lone-car path (`set_wide`, `set_wide_list`, `set_wide_fused`, self split: the `drive`
row's schedule).

Reading:
- **Self-collision is the largest part of a car's own step**: frame kernel 2.24 ms of 3.99
  (56 %) for one car, 3.47 of 5.49 (63 %) at eight, 4.92 of 7.99 (62 %) at twenty; wide
  0.82–2.0 ms (27–37 %). This is with the car at rest on flat ground: no hits, so it is
  pure detection and bookkeeping.
- **The core (nodes and beams) is near its floor**: 1.29 ms a frame for one car in one
  workgroup (38 µs a step), against the floor's same phases at 0.76 fast / ≈0.87 strict
  (§8.45): 1.5×, the same as #139 found.
- **Centred damping** 0.39 ms (11.5 µs a step; floor 7.4 fast). **Wheels** are within the
  noise (taking them off was slower in both runs: −0.1 to −0.5 ms, i.e. the car's own
  state changes more than the wheels cost). **Anti-clip etc.'s words** 0.06–0.27 ms.
- **Cars apart scale well on one workgroup a car** (1 → 8 cars +38 %), less well to 20
  (+100 %); the wide passes scale better (+83 % to 20 cars from a lower base).

### 1.2 Self-collision on the frame kernel, by phase (ablation, measured)

The same harness with `LADDER_ABLATE` (the frame kernel's ablation module, `EB_ABLATE`;
time only, results then differ; `out/logs/ladder-abl.log`). The ablation module itself is
slower than the shipped one (5.38 against 4.03 ms for one car: its extra branches alone
cost 1.35 ms, a measured case of "code that does not run still costs"), so the parts are
read as differences against it:

| left out (mask) | 1 car | 8 cars | µs a step (1 car) | what it is |
|---|---|---|---|---|
| nothing (ablation module) | 5.38 | 5.90 | 158 | |
| the reused list's pair loop (`ablate` 256) | −1.87 | −2.08 | 55 | every listed pair, a lane a pair, in the workgroup |
| … only past the box test (2^26) | −1.33 | −1.51 | 39 | `triGeoLoad` (the triangle's records again per pair) and `tryContact` |
| … only past the triangle's geometry (2^27) | −0.67 | −0.78 | 20 | `tryContact` from its start |
| … only past the exclusions (2^30) | −0.43 | −0.54 | 13 | the box, own-travel and the rule |
| … only past the box in `tryContact` (2^24) | −0.38 | −0.47 | 11 | the anti-clip rule (`selfClip`) |
| the triangles' finish and tested list (A2 2: no self-collision at all) | −2.28 | −2.64 | 67 | everything self-collision does in the step |
| the triangles' step geometry (A2 32) | −1.61 | −1.77 | | (downstream: stale boxes, fewer pairs pass) |
| the grid's clears and counts (A2 4) / the grid's scan (`ablate` 1) | −1.92 / −1.94 | −2.13 / −2.10 | | (downstream: no list, no pairs) |
| node updates (`ablate` 2) | −0.52 | −0.60 | 15 | |
| the wheels' step (A2 1) | +0.33 | +0.14 | | (the car's state changes more than it saves) |

So the in-workgroup pair loop is about 55 µs of a 117 µs step at rest: box tests about 16,
reloading each pair's triangle geometry about 19 (`triGeoLoad`, every listed pair loads its
triangle's records from device memory again), the head of `tryContact` about 7, the
anti-clip rule about 11. The floor does the same work as rows: a lane a triangle, its
geometry once, the rule's cheap tests in the row (crossed the plane over the step; holds a
side; inside the band *and over the triangle*), the full rule a lane a candidate. At rest
that is 0.27 + 0.09 ms a frame (11 µs a step) against production's 1.87.

### 1.3 A member's step (self split), by phase (ablation, measured)

The lab's contact frames step each car in its own workgroup a step a dispatch
(`explicit_beams_selfsplit_member`); self-collision's listed pairs and walk run in their
own dispatches across the GPU. The drive row with `--wide 0` takes that path for one car
(`tools/car-step-floor/ablate.sh drive MASKS --wide 0`; `out/logs/abl-drive-w0.log`, `-c.log`):
the step dispatch 145.7 µs a step, the pairs dispatch 11.5, the walk once a frame.
4.35 ms a frame shipped, 4.46 the ablation module:

| left out | ms a frame | µs a step |
|---|---|---|
| everything in the step dispatch and the pairs/walk (A2 4096, skip 3) | 0.32 left | 9 (the dispatches alone) |
| everything but the dispatch's prologue (A2 8192) | 0.56 left | 3 more (prologue: statics, coupling and drive begins, the list state's load) |
| the step loop's body (A2 1024) | 1.39 left | the body is 90 µs |
| self-collision in the step (A2 2: finish, list, grid, geometry) | −0.63 | 19 |
| the pairs and walk dispatches (skip 3) | −0.40 | 12 |
| node updates (`ablate` 2) | −0.52 | 15 |
| the wheels' step (A2 1) | −0.39 | 11 |
| the coupling's step (A2 512) | −0.08 | 2 |
| what no mask isolates: beams, centred damping (0.39 by §1.1), barriers | ≈1.45 | ≈43 |

In `pile8` a member's step is 177.6 µs (34 dispatches, `PROFILE_SPLIT`, below); the extra
over one car is its hits' application from the step before and its member work. Next to it
in every step: the members' hits 58.7 µs, the self pairs 25.5, the self walk 38.5 on half
the steps.

The ablation module could not attribute `pile8` itself: with any nonzero mask the host
swaps in the old in-workgroup contact-group kernel (`AltPipes`), 242 ms a frame
(`out/logs/abl-pile8-1.log`). Two masks are unsafe: `ablate` 64 (one barrier a `sync`)
and 128 (none) hung the drive replay past its cap (killed; the GPU recovered). Do not use
them.

### 1.4 The rows by dispatch kind (measured)

`PROFILE_SPLIT=1 tools/scenario-matrix/run.sh perf=0 drive pile8 apart8 pile32` (Mac,
`out/logs/mac-split-1.log`) and `--cuda` (T4, `out/logs/cuda-split-1.log`); ms a frame,
µs a dispatch:

| row | Mac frame | Mac by kind | T4 frame | T4 by kernel |
|---|---|---|---|---|
| drive | 3.14 | 175 wide dispatches, 21.6 µs each (5 a step) | 3.95 | list 1.05, nodes 0.67, self pairs 0.54, beams/centred 0.50 + 0.49 + 0.39, walk 0.21 |
| pile8 | 13.28 | self step 6.04 (177.6), members' hits 2.00 (58.7), levels 1.10, owners' parts 1.09, self pairs 0.87 (25.5), self walk 0.64, fleet grids 0.58, triangles 0.52, fleet walk 0.43; 147 of 446 launches empty | 21.63 | member step 12.65 (58 %), fleet plan 1.98, self pairs 1.95, tests 1.84, self walk 1.66 |
| apart8 | 11.26 | surface pipelines about 5.9, wide passes about 3.5 | 18.50 | surface pipelines and wide passes alike |
| pile32 | 56.64 | **levels 31.5 (58 %)**, self step 6.9 (203), fleet walk 3.8, self pairs 2.6 | 103.2 | group 48.4 (47 %), member 22.9, tests 15.8 |

### 1.5 The table the brief asks for: µs a step, one sedan, against the floor

| component | production, frame kernel (one workgroup) | production, lab path | floor (§8.42, fast; strict ≈ ×1.15) | reason for the gap |
|---|---|---|---|---|
| core: nodes, beam forces, the gather | 38 | wide 50 (1.69 ms: more launches, each a short chain) | 15 (beams 7.1 + nodes 2.4 + gather 5.6) | state re-read from device memory each step; the floor's on-chip layout loses in WGSL (#139) |
| centred damping (two phases) | 11.5 | 11.5 | 7.4 | two more device-memory passes; same structure as the floor's |
| anti-clip, two-body, dissipative words | 2–8 | 2–3 | in the above | every node reads/clears its words each step (§8.47 a: 1–3 % ceiling) |
| self-collision at rest | 66 (pair loop 55, bookkeeping 12) | 24–31 (in-step 19 + the pairs dispatch 12) | 11.5 (rows 7.9, candidates 2.6, rebuilds 0.9) | a lane a pair reloads the triangle per pair; no cheap row filter before `selfClip`; per-step finish, grid counts and geometry for every triangle |
| self-collision hits (pile8) | | 58.7 (members' hits dispatch) | ≈22 with hits (§8.46, strict) | each item's chain of device loads before its first barrier (§8.44) |
| wheels and drive | ≈0–11 | 11 | none (the floor has no wheels) | ray chains on a few lanes |
| coupling (no proxies near) | 2 | 2 | none | |
| launches, prologue | 3 (one a frame) | 9–13 (2–5 a step at 2–4 µs) | 2.9 (an empty frame) | a step a dispatch; per-step re-entry of the prologue |
| **whole step** | **117** (one car) | **92** (drive), **178 + 59 + 26 + 19** (a pile8 member and its self-collision dispatches) | **32–37** | |

Verified by measurement: every production figure in this table (§1.1–§1.4). From
documents, not re-measured: the floor's phases (§8.42) and its hits (§8.46).

## 2. The changes, ranked (lossless; expected gains are estimates from §1)

| # | change | where it acts | expected, Mac ms a frame (1 / 8 / 20 / 32 cars) | multiple? | effort |
|---|---|---|---|---|---|
| 1 | Self-collision's listed pairs as rows a triangle (geometry once, the rule's cheap tests in the row, the full rule on a compact list), and the per-step bookkeeping only where needed (no grid counts or scans on a reuse step; finish only waiting triangles) | frame kernel: in-workgroup pair loop; lab: the self pairs dispatch and the member step's in-step part | frame kernel 4.0 → ≈2.4 / 5.5 → ≈3.3 / 8.0 → ≈4.6 / –; lab: drive 3.1 → ≈2.6, pile8 13.3 → ≈12.0, pile32 −1 to −2 of 57 | **≈1.7× on the frame kernel only**; 4–20 % on the lab's rows | weeks: a new list layout and its filter, bit for bit through `selfClip`'s side memory |
| 2 | Every member's own step on the wide passes in frames with a group (§8.57's map) | pile8-type frames | pile8 ≤ −30 % (bound measured with contact off), pile32 −6 % | no | weeks (the map's eight items) |
| 3 | No launch without a workgroup (147 of 446 in pile8) | contact frames | −0.3 to −0.7 | no | days (§8.57's hint generalised) |
| 4 | The members' hits from workgroup memory (`PERF_SELF_HITS_LOCAL`, built, off) | pile8 | −1.7 to −2 % (§8.36) | no | exists |
| 5 | The floor's on-chip layout for the core | everything | measured slower in WGSL (#139) | no | — |
| 6 | The contact levels (pile32's 58 %) | piles | the largest item at 32 cars | — | other agents' scope (fleet LEVELS code) |

None is a multiple on the lab's path. Together 1–4 would take `pile8` from about 13.3 to
about 8–9 ms natively (an estimate; they overlap).

## 3. What would reach ≤ 8 ms peak in Chrome, honestly

Chrome today (peak gate, surface contact off): mountain 8 cars 13.65 median / 20.10 peak,
20 cars 25.99 / 50.35, derby 8 cars 16.42 / 22.94. The vehicle frame is 95 % of the step.

- **8 cars**: items 1–4 above are worth roughly a third of the native `pile8` frame. If
  Chrome follows (it runs the same modules; its injected checks add 5–12 %, §8.48), the
  median would come near 8–9 ms but the peak (20 ms, contact-heavy moments, where levels and
  the fleet tests grow) would not reach 8 ms. Not reachable by these lossless changes alone.
- **20 cars**: no. The pile's contact work (levels and fleet tests) dominates and grows with
  the pile (pile32: levels 58 %).
- **What would**: (a) the contact levels and fleet tests made proportional to real contact
  (other agents' current work); (b) a native lockstep path for cars in contact (the floor's
  mechanism 2, 3.5–4 ms for a head-on pair; not expressible safely in WebGPU, #138, and an
  owner decision); (c) lossy options the owner has not taken (vehicle sleep thresholds, the
  rigid stand-in for intact cars). The physical minimum per car in one workgroup, measured
  by the floor, is 32–37 µs a step (1.1–1.25 ms a frame), and 40 cars apart cost what one
  does; a frame of 8 cars in contact cannot be cheaper than a car's step plus their contact,
  about 3.5–4 ms with lockstep, so the 8 ms goal is physically reachable, but not on
  WebGPU's dispatch-a-phase model with today's contact structure.

## 4. What was built

Measurement only; no kernel, schedule or default changes (`main`'s behaviour is unchanged):

- `crates/engine-world-lab/examples/car_step_ladder.rs`: the feature ladder (§1.1) and, with
  `LADDER_ABLATE=M:M2,...`, the frame kernel's ablation masks on the same fleet (§1.2).
  `engine/scripts/gpu-lock.sh --limit 500 -- target/fast/examples/car_step_ladder out/gen/sedan_new 1,8,20`.
- `tools/car-step-floor/ablate.sh ROW MASKS [args]`: a matrix row's saved state replayed
  under `--ab-ablate` (§1.3). Run under `scripts/gpu-lock.sh --limit N` (not under a
  `perl alarm`, which kills the lock wrapper and orphans the GPU job).

## 5. Not run, and why

- No switch was built, so no fast-check, matrix verdict, Chrome A/B or compile checks of a
  kernel change were needed. `tools/build-time/check.py` passes with the new example.
- CUDA hardware counters (`COUNTERS=1`, two-build mode, HEAD against HEAD, `pile8 drive`)
  for the member kernel: not obtained. Modal pre-empted the container during the base's
  `ncu` pass (over 6 minutes for one row), the restart ran into the run's 25-minute bound.
  One-build `COUNTERS=1` prints no counters. Registers, occupancy and stall reasons of
  `selfsplit_member_vv` remain the next measurement (name one row only).
- An Xcode capture with per-line cost: the vehicle hosts' capture covers `metal_profile`'s
  procedural car, not the generated sedan.
- Counts of listed pairs and box passes a step at rest (they would size item 1 directly).
  Done in §6.1.

## 6. Change 1 sized, then stopped: self-collision's listed pairs, cheap tests first (2026-12-01)

Branch `claude/self-collision-by-triangle` (this branch plus `claude/perf-tools-2`). The
brief: size change 1 of §2 before building it, and stop if it cannot save 0.3 ms a frame on
`drive` and 0.5 ms on `pile8` on the lab's path. **It cannot: the stop holds.** What was
built on the way is a lossless switch, off by default, measured below.

### 6.1 The counts (measured)

`vehicle_lab --self-census N` (new, `census::self_pairs`, `ExplicitBeamsGpu::self_pair_census`):
20 frames from each matrix row's state, after each the frame's last step's pairs counted on
the CPU from the buffers (what a list built then holds: every triangle's box with its reach,
padded by the list's margin; then the anti-clip rule's tests, with the kernels' records).
A step, summed over the row's cars:

| row | listed | triangles with a pair (most a triangle) | in the step box | \|delta\| ≤ max(r, 0.1 m) | and over the triangle | crossed (signs) | cheap survivors (on triangles) | hits |
|---|---|---|---|---|---|---|---|---|
| drive (1 car, rest) | 6,805 | 573 (60) | 3,866 | 2,778 | 111 | 4.3 | 115 (91) | 0 |
| headon (2) | 13,874 | 1,148 (55) | 7,355 | 5,119 | 288 | 11.5 | 300 (220) | 24 |
| clash8 (8) | 55,116 | 4,591 (62) | 29,321 | 20,418 | 1,103 | 40.1 | 1,142 (845) | 81 |
| pile8 (8) | 76,626 | 4,592 (421) | 41,120 | 21,837 | 1,489 | 32.1 | 1,521 (1,047) | 264 |

The GPU's own count agrees (`drive`: 6,796 pairs a build; `pile8`: 9,123 a car). So about
2 % of the listed pairs can make a contact; about 12 pairs a triangle (most 60, 421 in the
pile). Every triangle was tested every step on these rows (no throttle waits).

### 6.2 The ceilings (measured, time only)

- **Lab path, `drive`:** every listed pair rejected at its first test (`pairReuseNear`
  returning at once; the results then differ) takes the row from 3.172 to 2.994 ms a frame:
  **0.18 ms is all that testing the listed pairs costs there**, under the 0.3 ms the brief
  asks for. The pairs dispatch is 0.42 ms a frame timed apart (12 µs a step), most of it the
  dispatch and its pair records, not the tests. So no layout of the tests reaches 0.3 ms on
  `drive`; what is left of self-collision there is the list kernel (1.1 ms a frame timed
  apart, with the coupling's and wheels' workgroups in the same dispatch) and the launches.
- **Lab path, `pile8`:** the same rejection takes 13.19 → 11.53 ms, but the state diverges
  (no self hits), so that bound includes less contact work downstream; not a clean ceiling.
- **The engine's default schedule (one workgroup a car):** §1.2's "pair loop 55 µs a step"
  does not hold for the shipped module. With `car_step_ladder` (parked cars, the frame
  kernel as shipped) the listed pairs' loop removed outright (its count 0) changes nothing:
  1 car 4.08 against 4.05–4.07 ms, 8 cars 5.48 against 5.44–5.59. There the shipped module
  keeps no pair list at all (`take_pair_reuse_stats`: 0 builds, 0 reused steps over the
  timed frames), while the ablation module, on the same cars, builds and reuses one (90
  builds, 2,910 reused steps): §1.2's attributions were measured on a module that takes a
  different self-collision path. `LADDER_DEBUG=1` prints both. Where the shipped frame
  kernel's 2.2 ms of self-collision (§1.1) goes is not attributed here.

### 6.3 What was built: `PERF_SELF_BY_TRIANGLE` (off by default)

`explicit_plan::PERF_SELF_BY_TRIANGLE` (perf bit 28, carried in bit 29 of the word after
`W_BEAM_ORDER` like `PERF_FLEET_WALK_BOX`: bit 28 of the split copies' perf word is the
level slots', and `fleet_flags_for` leaves it out of those copies), `RUBBLE_SELF_BY_TRIANGLE=1`,
`FramePlanner::set_self_by_triangle`, `--ab-switch selftri` (or `perf=268435456`) in
`vehicle_lab` and `explicit_replay`. Kernel: `pairCheapKeep` in
`explicit_beams_tri_cands.slang`, called first in `pairReuseNear` behind the switch (every
reused-list test: the self split's pairs dispatch, the frame kernel's pair loop, the
groups' `pairReuseTests`). It rejects a listed pair only where tryContact returns before
any effect: outside tryContact's box (its expression), or neither over the triangle within
max(r, CLIP_DEPTH) of its plane nor (with anti-clip's frame a step back) crossed over the
step within CLIP_DEPTH, computed by `triangleHit` on triGeoFill's records as selfClip does,
each bound widened by an allowance (so the fast arithmetic cannot reject a pair the rule
takes). Kept pairs run every test as before. The records are loaded in the order the tests
need them. It is the cheap-tests-first half of change 1, a pair a thread: the pairs are not
grouped by triangle (no new list layout), the survivors are not compacted, and the grid's
counts are not moved off reuse steps.

| row (Mac, wgpu, generated sedan; `run.sh selftri`) | off ms | on ms | | bit for bit |
|---|---|---|---|---|
| drive | 3.175 | 3.205 | +0.9 % (noise) | yes |
| tumble | 3.135 | 3.163 | +0.9 % (noise) | yes |
| wall | 3.877 | 3.876 | | yes |
| pile2 | 8.629 | 8.617 | | yes |
| pile8 | 13.157 | 12.944 | −1.6 % | yes |
| pile32 | 56.141 | 55.416 | −1.3 % | yes |
| headon | 9.082 | 9.101 | | yes |
| side | 10.747 | 10.754 | | yes |
| bricks, rocks, barrier, truss | | | within ±0.8 % | yes |

Verdict PASS (12 rows bit for bit; an earlier four-row run: clash8 19.22 → 18.56). `pile8`
by dispatch kind (`--ab-profile`): self pairs 0.906 → 0.660 ms a frame. The engine's
default schedule (`car_step_ladder`, parked cars): no change, as §6.2 explains.

CUDA (Modal T4, `ENGINE_CUDA_FMAD=0 run.sh --cuda selftri`): PASS, 12 rows bit for bit, every
row but truss 0.4–2.7 % faster (drive 3.938 → 3.865, pile8 21.711 → 21.344, pile32 103.08 →
101.50 ms; directional timing).

Checks: `tests/self_by_triangle_gpu.rs` (new: a sedan with anti-clip and no throttle into a
wall at 108 km/h, 60 frames of 34 steps each from one state off then on, every state word
the same, 561 self hits at the frames' last steps, the list built 107 times and reused on
1,933 steps; on the self split and on a workgroup a car); `engine-metal` `vehicle_parity`;
`explicit_loop_cap`; Chrome's module validation (all 598 modules); `check.py`,
`compile_cost.py --check` and `--dup-check`, `fanout.py --check`; `inline_budget.py` (the
eight `selfsplit_pairs` modules +25 inlined lines, their lines raised).

### 6.4 What it would take, and what is next

- Grouping the list by triangle (geometry once a triangle) would cut the record loads that
  remain, but on the lab path the ceiling is the dispatch: 0.18 ms on `drive`. On `pile8`
  the pairs dispatch is now 0.66 ms a frame; grouping might take another 0.2–0.3 (inferred).
- The engine's default schedule needs its own attribution on the shipped module before any
  self-collision change there (§6.2): which path it takes at rest, and why it keeps no list.
- Larger items for the 8 ms goal remain §2's 2–4 and the contact levels.

## 7. Self-collision at rest: attributed per path, and the near list (2026-12-01)

Branch `claude/self-collision-at-rest` (on `claude/self-collision-by-triangle`). The question:
self-collision should cost (near) nothing while a car's panels are not approaching each other;
find where its time goes on each path and remove it losslessly. Generated sedan (548 nodes, 574
triangles, 426 contacters, r = 0.025 m), wgpu on Metal (M3 Max, shared through the GPU lock),
bit-exact on, ms a frame of 34 steps.

### 7.1 Which path "the engine's default schedule" is (measured; corrects §1.1, §1.2, §6.2)

A sedan is a big vehicle, so a fleet of them starts on the **wide passes** (`wide_default`), and
`car_step_ladder`'s "frame kernel" column ran the wide passes **without the kept pair list**
(`set_wide_list` off: no list kernel, so no list is ever built; §6.2's "0 builds"). Evidence: an
early return at the top of `explicit_beams_frame` (every module of it) and a counter in its step
loop changed nothing in that column, while the same kind of edits in the wide list kernel did.
So that column is the wide passes' per-step grid walk, not the frame kernel, and §1.2's
ablation module (which forces the frame kernel) measured another path. Its self-collision (full
car − no contacters): about 2.2 ms (1 car) and 3.4 ms (8 cars). The lab's schedule for the same
parked cars (list kernel, fused aux work, self split) is 2.95 / 3.50 against the default's
4.03 / 5.45: **turning the kept list on for that path is −1.1 ms (1 car), −1.95 ms (8 cars)**,
lossless (the lab's default, held by the matrix), but a schedule default (`set_wide_list`, self
split: the owner's decision, outside this branch's scope). Not built.

### 7.2 The lab's wide path (Chrome's path for cars apart), parked cars (time only)

`car_step_ladder` with `LADDER_A2` (new: the second measurement word without the ablation
module) and temporary measurement bits in the list kernel, the beams dispatch and the pairs
dispatch (reverted; results then differ). Base 2.95 (1 car) / 3.55 (8 cars):

| left out (time only) | 1 car | 8 cars | what it is |
|---|---|---|---|
| every self-collision phase of the list kernel (so no pairs either) | −0.28 | −0.64 | tracking, throttle, decision, scan and build, saved state |
| the triangles' throttle loop (no tested triangle: nothing downstream) | −0.29 | −0.64 | everything hangs on it |
| the bucket clears | 0.00 | −0.03 | |
| the triangles' step records (`wideGeoThread`, beams dispatch) | −0.15 | −0.38 | 574 triangles × 9 records a step |
| the pairs dispatch's tests (an empty list) | −0.17 | −0.37 | 6,080 listed pairs a step a car |
| the tracking (so a build every step) | +3.5 | +3.9 | a build ≈ 0.10–0.12 ms; one a frame today, at the frame's start |

Each dispatch timed apart on `drive`: list kernel 1.10–1.18 (with the coupling's and wheels'
workgroups), pairs 0.42–0.45, beams 0.52, hits 0.75–0.82 ms a frame. At one car the dispatches
are latency-bound: the pairs dispatch costs the same with 150 pairs as with 6,800, the beams
dispatch the same with 90 triangles' records as with 574 (§7.5). **Removable at-rest work**:
about 0.3 ms a frame at one car and 0.75 at eight (pairs and records), the rest being launches
and the list kernel's serial phases. The census (`--self-census`, new distance census): of
6,812 listed pairs on `drive`, 37 lie within r of their triangle, 147 within 5 cm, 1,077 within
10 cm; `pile8` 77,370 / 484 / 1,553 / 7,662; nodes' velocity spread 0.47 m/s driving, 0.12 m/s
tumbling, 46 m/s in the pile, 8.7 m/s in `clash8`.

### 7.3 The self split for cars in contact

Not re-attributed here; §1.3 and §1.4 stand (`pile8`: self step 6.0 ms, members' hits 1.98,
pairs 0.87 → 0.66 with `PERF_SELF_BY_TRIANGLE`, walk 0.64). In contact the nodes' relative
speeds are far past any useful cap (above), so a list filtered by distance cannot be reused
there; what is left on that path is §2's items 2–4.

### 7.4 What was built: the near list (`PERF_SELF_NEAR`, off by default)

`explicit_plan::PERF_SELF_NEAR` (1 << 30, carried in bit 28 of the word after `W_BEAM_ORDER`;
`explicit_plan/self_near.rs`), `RUBBLE_SELF_NEAR` (=0 turns it off since §7.6a), `FramePlanner::set_self_near`,
`--ab-switch selfnear` in `vehicle_lab` and `explicit_replay`, the lab page's checkbox
"self-collision near list" (`selfNear`, OR'd into `perfFlags()`). Kernel: the near list's part
of `explicit_beams_selfsplit.slang` (`EB_SELF_SPLIT` only), with hooks in `pairReuseTrack` and
`pairReuseDecide` (`explicit_beams_pieces.slang`, behind `#ifdef EB_SELF_SPLIT`),
`wideGeoThread` and the wide hits kernel (statistics), the list kernel and the pairs dispatch.
On the self split's paths (the wide passes' list kernel, the self split's step and members'
steps):

- **Build.** The building step's pairs dispatch, beside each listed pair's tests, puts the pair
  on the near list (at the end of the kept list's storage) when it could make a contact before
  the list is rebuilt: its contacter within `max(r, J) + 2 S + ε` of the closed triangle (S =
  5 mm, ε = 2 mm, J below), or its side held (anti-clip memory). It marks the pair's triangle.
  A near list is made only when the step's relative motion is small (x ≤ 2 mm, below).
- **Reuse.** A step that reuses the kept list tests only the near list while (a) every tracked
  node has moved at most S since the build apart from their common translation (half the
  length of the displacements' per-axis spread: the list's own tracking), (b) x = 2 h max|V − V0|
  (V0 the vehicle's first node's velocity) stays at most the build's cap (twice its x, at least
  0.1 mm), and (c) the near list fits. The first step that breaks one tests the whole list
  again, and so does every step until the next build. Then the beams dispatch fills only the
  marked triangles' step records; a step that does not test the near list after one that did
  fills the others in the list kernel first.

**Why it is exact** (the same hits, so bit for bit). D is a contacter's distance to the closed
triangle; tryContact has an effect only (1) for a new contact: over the triangle within r of its
plane, so D ≤ r; (2) for a crossing: the plane's signed distances a step back (d0) and now (δ)
have opposite signs and the interpolated weights lie on the triangle; with X that point carried
onto today's triangle, D ≤ |p − X| ≤ 2|δ − d0| + hW, where |δ − d0| ≤ |n − n'|(E + D) + x,
|n − n'| ≤ (xE + x²)/A and hW ≤ x(3 + 2(D + 2x)/alt) (a barycentric weight is at most 1 +
distance / altitude); E the two shorter edges, A the area, alt the smallest altitude; so
D ≤ a/(1 − b) = J; (3) for a held side, which only a pair tested at the step before records. J is
computed with the triangle's E, A and alt widened by what S of motion can change, x at the cap.
While (a) holds D changes by at most 2S, so a pair off the list keeps D > max(r, J) + ε: no new
contact, no crossing, and (by induction from the build, whose held pairs are listed) no held
side. The tested pairs run every test as before, and tryContact's effects do not depend on the
pairs' order. The test below drives the bound through a crash whose wreck keeps 9–15 self hits a
step while the near list is in use.

### 7.5 Results

The near list holds about 100–160 pairs a car at rest or driving (of 6,080–6,840 listed),
used on 73–75 % of the reusing steps of parked cars and on 96 % of `drive`'s.

| row (`run.sh selfnear`, final build) | Mac on / off ms | | T4 on / off ms (strict floats) | | bit for bit (Mac / T4) |
|---|---|---|---|---|---|
| drive | 3.829 / 3.815 | +0.4 % | 3.899 / 3.939 | −1.0 % | yes / yes |
| tumble | 3.149 / 3.146 | +0.1 % | 4.107 / 4.146 | −0.9 % | yes / yes |
| wall | 3.865 / 3.858 | +0.2 % | 4.263 / 4.238 | +0.6 % | yes / yes |
| pile2 | 10.053 / 10.092 | −0.4 % | 12.783 / 12.737 | +0.4 % | yes / yes |
| pile8 | 13.284 / 13.279 | 0.0 % | 21.756 / 21.727 | +0.1 % | yes / yes |
| pile32 | 56.406 / 56.382 | 0.0 % | 104.049 / 103.981 | +0.1 % | yes / yes |
| headon | 9.289 / 9.260 | +0.3 % | 13.694 / 13.659 | +0.3 % | yes / yes |
| side | 11.031 / 11.023 | +0.1 % | 15.778 / 15.745 | +0.2 % | yes / yes |
| bricks | 3.745 / 4.002 | −6.4 % (noise: the GPU was shared) | 4.496 / 4.470 | +0.6 % | yes / yes |
| rocks | 3.806 / 3.797 | +0.2 % | 4.071 / 4.052 | +0.5 % | yes / yes |
| barrier | 8.376 / 8.345 | +0.4 % | 11.856 / 11.823 | +0.3 % | yes / yes |
| truss | 1.601 / 1.731 | −7.5 % (noise: no vehicle) | 1.305 / 1.305 | 0.0 % | yes / yes |
| apart8 | 10.571 / 10.994 | **−3.8 %** | 18.059 / 18.596 | **−2.9 %** | yes / yes |
| clash8 | 19.387 / 19.386 | 0.0 % | 27.994 / 27.931 | +0.2 % | yes / yes |

Both verdicts PASS. An earlier Mac run of the same switch (before the build's barrier was
removed; the same near lists): apart8 −1.9 %, the one-car rows +0.0 to +1.2 %.

Parked cars on the lab's wide path (`LADDER_PERF_AB`, three alternating rounds): 1 car 3.01 →
3.03 (noise), **8 cars 3.54 → 3.36 (−0.19 ms, −5 %)**.

**Reading.** The near list removes most of the at-rest *work* (pairs 6,800 → about 150 a car,
the triangles' records 574 → about 90), but at one car that work is not what costs: the
dispatches are latency-bound, and the switch's own bookkeeping (a velocity key in the tracking,
the decision, the build's extra test) costs about what it saves (0 to +1 % on one-car rows on
the Mac, −1 to +0.6 % on the T4). It pays where the work is spread over many cars (8 parked
−5 %; `apart8` −2 to −3 %). It never pays in contact or crashes (relative speeds past the cap).
It is far from the brief's hope of self-collision near zero at rest: what remains at rest is the
list kernel's serial phases, one build a frame (≈ 0.1 ms: `pairReuseBegin` drops the list at
every frame's start) and the launches. Off by default; not proposed as a default on these
numbers.

### 7.6 Checks

- `tests/self_near_gpu.rs` (new): a sedan with anti-clip into a wall at 108 km/h, 150 frames,
  each from one state off then on, every state word the same, on the self split's step
  dispatches and on the wide passes with the list kernel: 1,287 self hits at the frames' last
  steps, 163 lists built after the first contact, 681 steps on the near list, 582 of which found
  self hits (the wreck at rest against the wall). PASS.
- Scenario matrix (12 default rows, `apart8`, `clash8`), Mac wgpu and CUDA (Modal T4,
  `ENGINE_CUDA_FMAD=0`): PASS, 14 rows bit for bit on both.
- Chrome's module validation (`EXPLICIT_WGSL_MODULES_ONLY=1 explicit-wgsl-check.mjs`): all 598
  modules (a first version with a barrier in `selfSplitBuild` failed 12: its callers are not
  provably uniform; the build's velocity key now reaches the pairs dispatch through the saved
  words instead).
- `check.py` ok; `compile_cost.py --check` 0 failing; `--dup-check` 0 failing (the list kernel
  keeps one `triGeoFill` site: the old loop for `PERF_WIDE_GEO` off moved behind the decision's
  barrier, which only that non-default path pays); `fanout.py --check` ok.
- `inline_budget.py`: **8 past** — the `explicit_beams_selfsplit_pairs*` modules are about 300
  inlined lines past their budgets (5,684 / 5,730 against 5,384 / 5,430: the near test on build
  steps). Raising those lines was refused to this session by the permission classifier; the
  owner decides (raise them, or move the build's near test elsewhere).
- Not run: `fast-check.sh` (no fixtures in this worktree; the matrix covers its rung),
  `engine-metal` `vehicle_parity` (native Metal is always unsplit and every shared hook is behind
  `#ifdef EB_SELF_SPLIT`), Chrome's A/B on the lab page (rung 3: the switch is not proposed as a
  default).

### 7.6a Both self-collision switches together (superseded: see §8)

**Now (2026-12-01, later):** `PERF_SELF_NEAR` is removed from the branch (neutral at one car;
its build test put the pairs modules past their inline budget). `PERF_SELF_BY_TRIANGLE` is
back to off by default, pending its Chrome gate (≥ 2 % on a gate scenario or removal). The
text below records the measurement only.

Owner's rule (2026-12-01): a switch that stays off has no value; it goes on by default with
evidence or is removed. `PERF_SELF_BY_TRIANGLE` (§6) and `PERF_SELF_NEAR` together
(`run.sh --cuda perf=1342177280`, T4, `ENGINE_CUDA_FMAD=0`): PASS, 14 rows bit for bit, every
row faster: drive −2.2 %, tumble −1.6 %, wall −0.3 %, pile2 −0.4 %, pile8 −1.6 %, pile32 −1.3 %,
headon −0.3 %, side −0.3 %, bricks −1.6 %, rocks −0.8 %, barrier −0.2 %, truss −0.4 %, apart8
−3.8 %, clash8 −0.7 %. With the Mac's matrices (§6.3 for the first, §7.5 for the second) both
are **on by default** (`perf_flags_default`; `RUBBLE_SELF_BY_TRIANGLE=0`, `RUBBLE_SELF_NEAR=0`
turn them off; the lab page's two checkboxes start checked).

Evidence not obtained (blocked or out of time, the owner's to require before merge): Chrome's
bit-for-bit A/B on the lab page and the Chrome peak gate (the web build stops in this worktree:
its Git LFS assets are pointers; `git lfs pull` was not run), `fast-check.sh` (no fixtures),
`perf-verify.sh`, `engine-metal` `vehicle_parity` (both switches are `EB_SELF_SPLIT`-only or
behind its `#ifdef`; native Metal is unsplit), the 40 s whole runs, and the inline budget of the
eight `selfsplit_pairs` modules (§7.6).

### 7.7 What would remove the rest (not built)

- Keep the kept list across frames: every frame's first step rebuilds it today (≈ 0.1 ms a
  frame, and the near list's build with it). Its validity is already the tracked displacement
  since the build, which survives the origin rebase (a common translation); every host path
  that rewrites nodes between frames (restore, teleport, a layout change) would need to
  invalidate it.
- The default schedule's −1.1 / −1.95 ms (§7.1), by its schedule default.
- At one car what remains is the list kernel's serial phases and a launch a phase: the floor's
  one-workgroup frame is the structural answer (§3).

## 8. The kept pair list on the engine's default path, and the coupled-row mismatch (2026-12-01; resolved)

**State: the kept list is on by default (`perf_bits::wide_list_default`; `RUBBLE_WIDE_LIST=0`
off).** The coupled-row mismatch was a CUDA-only miscompile, now fixed (§8.1).

Measured before the fix:
- Mac, parked generated sedans, default vs default + list (`car_step_ladder` `LADDER_LIST=1`):
  1 car neutral, 8 cars 7.63 → 6.76 ms (−11 %), 20 cars 12.68 → 9.77 ms (−23 %).
- `tests/wide_list_default_gpu.rs` (list off vs on, every state word): bit for bit on tiny,
  1 parked, driving, wall crash (static box, 440 self hits).
- CUDA (T4, `ENGINE_CUDA_FMAD=0`), `--ab-switch` against a workgroup a vehicle (self split
  off, unfused): `wl` bit for bit on wall, bricks, rocks, drive, pile2, headon; `wnl` (the
  wide walk without the list) **not** on wall, bricks, rocks. First difference on wall's first
  substep: the wide walk recorded self contacts (29 anti-clip side records, throttle words reset
  to −20000) where the frame kernel and the list recorded none.

### 8.1 The cause: Slang's CUDA `asint` is unsigned (found by data)

A temporary `printf` dump on CUDA (wall, `AB_STEPS=1 FRAMES=1 ROUNDS=1 ENGINE_CUDA_FMAD=0
SHOW_HALVES=1 run.sh --cuda wnl wall`; the instrumentation is kept as
`engine/out/dbg/debug-instrumentation.diff`, not committed), for triangle 100 (one the wide walk
hit), on both paths:
- Same inputs on both: 574 tested triangles, 426 candidates, cell 0.5204, range 0.025, origin 0,
  triangle 100's box (−0.017, −0.066, 2.210)–(1.014, 0.279, 3.204) from its step records,
  throttle word −20000 (hit at the fixture's step before), no pieces, no retirement.
- Frame kernel: grid on, list built this step (6,874 pairs), 13 of them on triangle 100
  (node 331 among them). Every one rejected by `pairReuseNear` before `tryContact`; reason
  code 2: `if (asint(gMisc[gP.vehicles + gt].x) > 0) return false;` while the same word
  printed as −20000.
- Wide walk: the same candidates reach `tryContact`; node 331 makes an anti-clip contact
  (`selfClip` 1).

The generated CUDA: `if((U32_asint(...)) > int(0))`, and Slang 2026.19's CUDA prelude defines
`uint32_t U32_asint(int32_t x)`: the comparison is unsigned, so −20000 > 0. WGSL, MSL and SPIR-V
return a signed int. Every `asint(throttle) > 0` test (`pairReuseNear`, `trianglePairs`, the grid
list, the members' and hit roles' tests) skipped each triangle hit at a recent step, **on CUDA
only**; the wide walk assigns `int w = asint(...)` and was right. The CPU reference
(`collision_pass`: `if tri.wait > 0 { skip }`, signed) tests those triangles as the wide walk
does. The rows were "coupled" only because they are the matrix's single-car rows with self
contact (crushes); coupling played no part.

**So the wrong side was the frame kernel and the kept list on CUDA**; the lab page, Chrome,
Metal and every wgpu host were right (the Mac's wgpu test above was bit for bit). The fix is at
the cause: `engine_slang_build::cuda_layout::fix_prelude` (`cuda_prelude.rs`) renames the
prelude's definition around its `#include` (or replaces it inline) and defines the signed one;
a prelude in another form fails the build. **What changes: CUDA (engine-cuda, Modal) results
on every path but the wide walk wherever a triangle was hit at a recent step;** no other
host's results change.

**Do not compare CUDA timings across the fix (commit 44ef6aae6).** Every CUDA measurement
before it ran with too little self-collision work wherever a car had self contact: the frame
kernel (solo, contact and big-group modules), the kept pair list (wide passes and self split:
the scenario matrix's own path, since its fixtures carry the lab's schedule), the split group
path's members' tests, the early pairs, the grid list and the hit roles all skipped every
triangle hit at a recent step. Only the wide walk without the list was right. That covers every
CUDA crash or contact row (wall, bricks, rocks, pile2/8/32, headon, side, barrier, clash8,
mountain20, derby20 and their `_peak`/`_late` variants) in every CUDA matrix, two-build A/B,
`COUNTERS` profile and Modal baseline before 2026-12-01 evening; drive, tumble and truss had no
self contact at their fixtures' moments and are comparable. The fix's own cost on the contact
rows (two builds, same container): §8.1a.

Evidence after the fix (T4, `ENGINE_CUDA_FMAD=0`):
- `run.sh --cuda wnl wall bricks rocks drive pile2 headon`: PASS, 6 rows bit for bit (was FAIL
  on wall, bricks, rocks). `wl`: PASS.
- `engine-cuda/tests/self_collision_paths.rs` (new, the lowest rung that catches it): a
  generated sedan with anti-clip into a wall, 50 frames each from one state on the frame
  kernel, the wide walk and the wide passes with the list, every state word the same: PASS
  (36 frames end with self hits; up to 39 triangles hit at a frame's start).
- `engine-slang-build` unit test `asint_is_signed_on_cuda`.

### 8.1a The fix's own cost on CUDA (restating the CUDA baselines)

Two builds in one container (`ALLOW_DIFF=1 PROCS=3 run.sh --cuda --base 88f5b66ff --head
44ef6aae6`, T4, default floats; the base the tree just before the fix, the head the fix alone),
ms a frame of 34 steps, the matrix's own schedule (the fixtures' lab path):

| row | before (base) | after (head) | delta | end state |
|---|---|---|---|---|
| pile8 | 21.876 | 21.859 | −0.1 % | the same (no triangle hit recently at this moment) |
| pile32 | 102.892 | 102.799 | −0.1 % | differs |
| headon | 13.630 | 14.439 | **+5.9 %** | differs |
| side | 15.638 | 16.559 | **+5.9 %** | differs |
| wall | 4.346 | 5.074 | **+16.8 %** | differs |
| bricks | 4.594 | 4.820 | +4.9 % | differs |
| rocks | 4.166 | 4.729 | **+13.5 %** | differs |

The "after" column is the self-collision work these rows always should have done: restate
today's CUDA baselines for crash rows from after the fix.

### 8.2 The kept list on by default

`run.sh --cuda widelist` (the 12 default rows, T4, `ENGINE_CUDA_FMAD=0`): PASS, 12 rows bit for
bit, no row slower: drive −41 %, tumble −52 %, wall −43 %, bricks −41 %, rocks −51 %, the
multi-car rows and barrier and truss ±0.2 %. With the Mac's numbers above it is on by default
(every host but the lab now runs big vehicles' self-collision from the kept list).

The `wnl` / `wl` A/B stays (`set_wide_against_frame` on both hosts; `widelistu` now also runs
with the self split off).

Negative control: the same test with `fix_prelude` disabled (a temporary worktree, not
committed) fails at frame 14 ("wide, no list differs from the frame kernel", 8,425 words), so
the test would have caught the miscompile. The Mac's wgpu `run.sh wnl wall bricks rocks drive`
(before the fix, which touches no wgpu code): PASS, every row bit for bit (0.000 mm): the
mismatch never existed on wgpu.

### 8.3 `PERF_SELF_BY_TRIANGLE`: removed

After merging `claude/vehicle-architecture` its host bit (28) collided with
`PERF_LEVELS_ONCE_OFFSETS`; `explicit_plan/perf_bits.rs` now holds `PERF_ALL` and a
compile-time assert that no two `PERF_*` switches share a bit (`perf_consts_listed` checks the
list is complete), and the pad word's layout (`pad_of`, `flags_of_pad`).

Judged on CUDA (merged tree, `run.sh --cuda selftri`): the version with two `triangleHit` call
sites in `pairCheapKeep` gained 2.5 % on drive and tumble twice, but put the eight
`explicit_beams_selfsplit_pairs*` modules at 5384 / 5430 inlined lines against the budget's
5359 / 5409, and budgets are not raised. With one call site (a two-pass loop: 5242 / 5288 lines)
it no longer gained: drive −0.6 / +2.5 %, tumble +0.4 / +0.5 %, pile8 −1.4 / −1.5 %, no row 2 %
faster in either run. **So it is removed** (its kernel code, switch, lab checkbox, A/B name and
`self_by_triangle_gpu.rs`); the kernels are the architecture branch's byte for byte. The CPU
census of the cheap tests (`vehicle_lab --self-census`, a measurement) stays.

After the merge and the kept-list default (T4, `ENGINE_CUDA_FMAD=0`): `run.sh --cuda widelist` PASS, 12
rows bit for bit (drive −42 %, tumble −53 %, wall −44 %, bricks −42 %, rocks −52 %, the rest
±0.1 %); `run.sh --cuda wnl` 12 rows bit for bit (its verdict flags truss, a frame with no vehicle,
as slower on the wide passes than on the frame kernel, 1.06 against 0.51 ms: not a default this
branch changes, the wide passes were already the default); `self_collision_paths` PASS.

Final tree (limits equal to `claude/vehicle-architecture`'s, kernels byte for byte its own; T4,
`ENGINE_CUDA_FMAD=0`): `run.sh --cuda widelist` on 19 rows (the 12 defaults, apart8, clash8,
mountain20_t2/t7/t12, derby20_t2/t5): PASS, all bit for bit, none slower (the one-car rows
−42 to −53 %, apart8 −16 %, the rest ±0.1 %); `run.sh --cuda wnl` on wall, bricks, rocks,
headon, side, clash8, pile8, pile32, barrier: PASS, all bit for bit; `self_collision_paths`
PASS. `check.py`, `compile_cost.py --check`, `--dup-check`, `inline_budget.py`: ok with
`git diff origin/claude/vehicle-architecture -- engine/tools/build-time/` empty.

### 8.4 The lab's schedule as the engine's default: fused aux work and self split on

**State: `wide_fused` and `self_split` are on by default on every host
(`perf_bits::wide_fused_default`, `perf_bits::self_split_default`; `RUBBLE_WIDE_FUSED=0`,
`RUBBLE_SELF_SPLIT=0` off). The group split stays off: it adds nothing measurable once self
split is on.** Before this, the World ran a slower schedule than the lab page. On the Mac, one
moving generated sedan with identical results took 4.37 ms a frame on the World's defaults
(kept list on) and 3.16 ms on the lab's.

CUDA (T4, `ENGINE_CUDA_FMAD=0`, every fixture row: 29). `explicit_replay` now takes
`RUBBLE_REPLAY_SWITCHES=group_split=0:self_split=0:wide_fused=0`, so both halves start
from the World's switches instead of the lab fixture's. Use `:` as the separator: gpu_run's
`--env` splits on `,`. It also has two new switches, `worldsched` and `labsched`.
`SHOW_HALVES=1` prints each half's switches and launches.
- `fused`, self split and group split off on both halves: PASS, 29 rows bit for bit. The
  one-car rows are faster (drive 4.90 → 4.08 ms, wall 6.27 → 5.12, bricks 6.30 → 4.88, rocks
  5.97 → 4.79, tumble 5.37 → 4.24; 313 → 280 launches a frame). Every other row is within
  ±0.4 %. `Switches::wide_fused_on` still leaves the fused work out while wheels see bodies or
  surface contact is on.
- `selfsplit`, fused and group split off: PASS, 29 rows bit for bit. One car: ±0.2 %. Cars
  in contact or several cars are far faster, because self split with vehicle contact runs the
  split group path (`schedule::frame_with`: `group = self_split_vv || group_split_on`). pile8
  444 → 21.9 ms, headon 66.6 → 14.4, apart8 52.4 → 19.1, mountain20_t2 896 → 37.5,
  derby20_t2 120 → 43.9.
- `labsched`, all three on against all three off (the World's old defaults), on pile2, pile8,
  headon, side, clash8, apart8, mountain20_t2 and derby20_t2: PASS, all bit for bit. The on
  half matches `worldsched` (fused and self split on, group split off) within noise, so the
  group switch adds nothing on top.
  - The old default's frame is 5 launches, almost all of it one contact-kernel dispatch: one
    workgroup per contact group runs all 34 steps. pile8, one 8-car group: ContactBig 446 ms;
    apart8: Contact 52.7 ms.
- `self_collision_paths` (engine-cuda) now also checks "frame kernel, self split" and "wide,
  list, fused": 50 frames bit for bit on all five paths.
- `world_replay` on drive, bricks and rocks, World step (median, wall), old switches → new:
  5.03 → 4.29, 6.67 → 5.49, 6.33 → 5.27 ms. These ran in separate containers, so read them as
  directional.

Mac (wgpu, release, `RUBBLE_BIT_EXACT=1`, one binary per lock hold, new defaults):
`explicit_beams_bitwise` 12/12, `explicit_rigid_gpu` 6/6 and `engine-world`'s
`explicit_vehicles` 11/11 all pass. `run.sh fused ROW` with `EXTRA="--self-split 0"` (the off
half is the World's old schedule), one row per hold, every row bit for bit (0.000 mm):
drive 3.79 → 3.14 ms (−17 %), wall 4.95 → 4.09 (−17 %), bricks 4.52 → 3.53 (−22 %), rocks
4.86 → 3.88 (−20 %).

Browser compile cost: no module is added to any page's blocking warm-up. The ring page keeps
`ahead_reachable(specs, false)`. Warming the self split there would add selfsplit_step
(28.7 s predicted) to the load of a lone car that runs the wide passes and never takes it.
`compute_specs_for` already lists the self-split and split-group modules, as deferred:
compiled in the background after the load, with frames gated on `pipeline_ready`. That was
already the case before this change. Fused adds no module.

Not changed (the lab sets these; the World does not):
- `piece_labels`: a hint for the kept list; any labels give the same results (doc of
  `set_piece_labels`).
- `piece_windows`: already on by default in the World; with no labels it is one window.
- `own_travel_reach`: a vehicle flag that pads each contacter's anti-clip box by its own
  travel instead of the fastest node's. The fixtures carry it on, since the lab makes them.
  It is not proven bit for bit.
