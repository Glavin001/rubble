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
