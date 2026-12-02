# A car's own step as a dependency-depth problem: the map, the bound, and a stop (2026-12-01)

Branch `claude/car-step-depth` (`claude/vehicle-architecture` + `claude/car-step-floor` +
`claude/hoisted-detection`). The hypothesis under test (the brief's): a member's step in
contact frames (`explicit_beams_selfsplit_member_vv`, 177 µs a substep on the Mac in
`pile8`) costs about (depth of its phase graph) × (latency of one barrier interval,
supposed 10–15 µs on Apple GPUs), and today's kernel runs its phases one after another
where they do not depend on each other; running the independent producers side by side
would cut the step toward 50–70 µs.

## 0. Verdict first

**Falsified. STOP at step 2 of the brief; nothing was restructured.**

- The dependency graph's depth is about 7–8 barrier intervals against 16–20 in today's
  kernel (§2), so the depth part of the hypothesis holds: half the intervals are
  removable.
- But a barrier interval is cheap. Measured by adding intervals to the shipped member
  step (time only, §3): **0.2 µs per empty interval and 0.7 µs per interval with a device
  load and a workgroup store a lane on a CUDA T4** (pile8); **≤ 0.5 µs on the Mac's M3
  Max** (§3.2). Not 10–15 µs.
- So removing the ~9–12 removable intervals is worth **at most 2–8 µs a substep** (1–4 %
  of the member step), plus the overlap of the few chains that really are independent
  and short-laned (coupling's 4 intervals with the wheels' 3): bounded by the cheaper of
  the two, ≤ 10–18 µs on the T4 (§4). Total ≤ ~8 % of the step: under the 25 % stop line.
- The step's time is in the *length of each lane's own chain inside a phase* (node
  update's gathers, beam updates, the contact offsets' per-node triangle loop, the tyres
  on four lanes, the coupling's chain), and those phases are on the true critical path
  (tyre → node → centred beam → centred node → beams/offsets). Making the step shorter
  means shortening those chains (more lanes per item, fewer dependent loads per lane),
  not fewer barriers.

Verified facts are marked (measured); estimates (inference). Every ablation below is a
**time-only bound: its results differ from today's and are never reported as results.**

## 1. Which path, and how it was measured

- Path: cars in contact on the self split with vehicle contact (`EB_SOLO_STEP`,
  `EB_SELF_SPLIT`, `EB_VV_SPLIT`): `explicit_beams_split_member` →
  `splitMemberHead` (explicit_beams_split.slang) → `contactMemberStepHeadPhase`
  (explicit_beams_groups.slang), cut at its tests by `PERF_MEMBER_LIST`
  (`memberListKeep`), then `splitMemberEnd` and `contactOffsets`. The same kernel's second
  launch a substep is the members' rest (`memberRestStepHead` → `memberTail`: hits).
  Default perf flags (`perf_flags_default`; `PERF_SPLIT_WHEELS_AHEAD` is off).
- Measurement switch: the second measurement word (`set_ablation2`, the parameter word
  after `W_BEAM_ORDER`, `gP.beamOrderPad0`), bits 18–27 read only by a temporary patch of
  the member step (`tools/car-step-depth/measure.diff`, not in the build): 2^20 eight
  extra empty barrier intervals; 2^21 eight extra intervals each of one dependent device
  load and one workgroup store per lane; 2^22 no coupling step; 2^23 no wheels; 2^24 no
  node phase; 2^25 no centred damping; 2^26 no beams; 2^27 no triangles' finish, tested
  list and tracking; 2^19 no contact offsets; 2^18 no grid counts. Mac: `vehicle_lab
  --ab-split-ablate 0:M2` (shipped modules, no kernel swap); CUDA: `explicit_replay` with
  the new `RUBBLE_REPLAY_A2=M2` (both halves), `run.sh --cuda perf=0` with
  `PROFILE_SPLIT=1`.
- Car: the generated sedan (`out/gen/sedan_new`, 548 nodes, 4,343 beams, 574 triangles);
  states: the matrix's `pile8`, `pile32` portable fixtures (made 2026-12-01 on a sibling
  worktree of the same layout).

## 2. The phase map (from the code) and its DAG

A member's step dispatch, a substep that reuses its self-collision list (the common case
in contact; a building step adds the grid scan's five intervals and the build). Each row
is one barrier interval (one `sync()`, which is a device and a workgroup barrier):

| # | interval | lanes | reads | writes |
|---|---|---|---|---|
| 1–3 | `splitUniform` (group size k, broadcast) | lane 0 | group record | workgroup word |
| 4 | coupling/drive begin, `splitCplTable` | lane 0 | coupling header | `gsCpl`, uniform words |
| 5 | read the uniform words (surface) | all | workgroup | — |
| 6–9 | coupling step (when on): react, integrate, spheres + shape lists, counts | P lanes | last node phase's reactions, bodies | bodies, spheres, `gsCpl` node ranges |
| 10–12 | wheels (`splitDrive`): rays, bars, tyres + end | 4 lanes | nodes (step start), shapes, hub forces after the levels | wheel scratch, hub accumulators (fixed point) |
| 13 | list state load (`soloStepLoad`), counters clear | all | solo-step record | `gsCount` words |
| 14 | node update (+ centred keep/delta), box keys, `memberBox` | node lanes | beams' records of step s − 1, accumulators, `gsCpl`, ground/boxes | nodes, accumulators cleared, box keys |
| 15 | `centredBeam` | beam lanes | nodes after 14 | beam records |
| 16 | `centredNode`, box again, list tracking, group slots, triangles' finish + tested list, bucket clears | node / tri lanes | 15's records, nodes | nodes, tested list, `gsCount` |
| 17 | grab, decide (lane 0), grid counts, **beam update**, triangles' geometry | all | nodes after 16 | beam records, counts, list mode |
| 18 | pending breaks; `selfSplitTestsHow`'s barrier | lane 0 | — | — |
| 19 | pairs dispatch's arguments (lane 0) | lane 0 | list count | args |
| 20 | `memberListKeep` (list state out); sleep motion | all | `gsCount` words | solo-step record |
| 21 | `contactOffsets` (each node's outer triangles' normals) | node lanes | nodes after 16 | offset vectors |

True edges (a phase reads what another writes in the same substep):

```
 [k broadcast + header]                                        (1 interval: Chrome needs one)
        |                 \
 coupling react->integrate->spheres->counts      rays->bars->tyres     (independent; 4 and 3)
        \_______________________________________________/
                                |
                         node update (14)
                                |
                         centred beam (15)
                                |
                         centred node (16) + finish/tested/track
                                |
          beams (17) || offsets (21) || decide (lane 0) || wheels' rays+bars of s+1
                                |
                         list keep + args (19, 20)
```

Depth: 1 + max(4, 3) + 1 + 1 + 1 + 1 + 1 = **10 with the coupling on, 7 with it off or
moved**, against **20 / 16** intervals today. The chains that force it: the tyres'
forces into the node update (accumulators the node phase reads); the node update →
centred damping's beam phase → its node phase (each reads every node the one before
wrote); the beams read positions the centred node phase wrote. Everything a step's own
detection and its list need sits beside the beams.

The lab's wide path's per-substep units (aux, nodes, centred beams, centred nodes,
beams + list, hits) are the same chain as separate dispatches; §8.67 of the perf doc
already measured that moving members onto them is slower (a launch costs more than a
barrier). The frame kernel runs the same phase code in one workgroup with the same chain.

## 3. The bound: what an interval costs (measured)

### 3.1 CUDA T4 (Modal, `run.sh --cuda perf=0`, PROFILE_SPLIT; member kernel = step +
rest launches, 69 a frame; ms a frame of 34 substeps; directional timing)

| measurement word | pile8 frame | pile8 member kernel | pile32 frame | pile32 member kernel |
|---|---|---|---|---|
| none (baseline) | 21.63 | 12.62 | 103.12 | 22.94 |
| +8 empty intervals (2^20) | 21.88 | 12.68 (+0.06 = +1.8 µs a substep, 0.2 µs an interval) | 104.10 | 23.45 (+0.5, noise-level) |
| +8 load-and-store intervals (2^21) | 21.86 | 12.81 (+0.19 = +5.4 µs, 0.7 µs an interval) | 103.31 | 23.03 (+0.08) |
| no coupling step (2^22) | 21.00 | 12.01 (−0.61 = 18 µs) | 102.35 | 21.90 (−1.03) |
| no wheels (2^23) | 20.60 | 11.60 (−1.02 = 30 µs) | | |
| no node phase (2^24) | 16.93 | 10.47 (−2.15) | | |
| no beams (2^26) | 20.45 | 10.86 (−1.76 = 52 µs) | | |
| no triangles' finish/list/track (2^27) | 15.61 | 9.89 (−2.73) | | |
| no contact offsets (2^19) | 20.69 | 11.64 (−0.98 = 29 µs) | | |
| no centred damping (2^25) | 44.27 | 35.02 (state blows up: unusable) | 132.15 | 46.30 |
| existing `PERF_SPLIT_WHEELS_AHEAD` (rays and bars off the step) | 21.78 vs 21.72 | 12.70 vs 12.71 | +1.4 % | 22.89 vs 22.88 |

Read: one barrier interval costs 0.2 µs empty and about 0.7 µs with a round trip to
device memory, on the T4 at eight cars. Phases cost what their lanes' chains cost:
beams 52 µs, wheels up to 30, offsets 29, coupling 18 µs a substep (time only, results
differ). Moving the wheels' rays and bars to another workgroup (the existing switch) gains
nothing on CUDA.

### 3.2 Mac (wgpu on Metal, M3 Max, `vehicle_lab --ab-split-ablate`, ms a frame)

`pile8` from its saved state, 20 frames a mask, untimed wall ms a frame (the GPU shared
with other sessions through the lock; the list ran once and its first three masks twice,
so the spread between the two baselines, 13.99 and the repeats, is the noise: about
±0.15 ms). Per dispatch kind with every mask off (`--ab-profile`): self step 6.07 ms a
frame (178.6 µs a dispatch), members' hits 2.00 (58.7), self pairs 0.87 (25.5), self walk
0.64 (38.2 on half the steps): the brief's figures, reproduced.

| measurement word | pile8 ms a frame | per substep | per interval |
|---|---|---|---|
| none | 13.99 | | |
| +8 empty intervals (2^20) | 14.12, 13.87 | +0.0 ± 0.15 ms: ≤ 4 µs | **≤ 0.5 µs** |
| +8 load-and-store intervals (2^21) | 14.06, 14.07 | +0.07 ms: +2 µs | **≈ 0.3 µs** |
| no coupling step (2^22) | 13.47 | −15 µs | |
| no wheels (2^23) | 13.39 | −18 µs | |
| no contact offsets (2^19) | 13.37 | −18 µs | |
| no grid counts (2^18) | 12.90 | (state differs) | |
| no node phase (2^24) | 11.82 | (state differs) | |
| no triangles' finish/list/track (2^27) | 10.33 | (state differs) | |
| no beams (2^26) | 16.15 | (state differs: slower) | |
| no centred damping (2^25) | 25.05 | (state blows up) | |

`drive` (one car: the wide passes, not this path) is unchanged by every mask within noise
(3.2–3.7 ms), as expected.

**On Apple's GPU a barrier interval costs under half a microsecond**, empty or with a
round trip to device memory a lane: two orders of magnitude below the 10–15 µs the
hypothesis assumed. A phase costs what its lanes' chains cost (the coupling 15, the wheels
18, the offsets 18 µs a substep, time only).

## 4. The predicted gain (inference from §3)

Per substep, pile8, removing every interval the DAG does not need and overlapping the
independent chains:

- intervals removed: 16 → 7 (coupling off) or 20 → 10: 9–10 intervals × 0.2–0.7 µs =
  **2–7 µs** on the T4 (≤ 5 µs on the Mac: ≤ 0.5 µs an interval);
- coupling ∥ wheels in the same intervals: saves at most the cheaper chain. The tyres are
  what remains of the wheels' chain once rays and bars are moved (the switch above shows
  rays and bars cost nothing on the critical path), so ≤ the tyre interval, ≤ ~10 µs;
- offsets ∥ beams: on disjoint lanes the beams (4,343 items, already on every lane) would
  lose lanes; on the same lanes the chains add. Saves the barrier only (≤ 0.7 µs).

Total ≤ ~8–18 µs of a ~280 µs step dispatch on the T4 (pile8: 12.6 ms a frame for the
member kernel's two launches, about three quarters of it the step), i.e. ≤ 3–6 %; on the
Mac ≤ 5 µs of intervals plus ≤ 15 µs of overlap of 178.6 µs, ≤ 11 %; pile32
and drive the same or less (drive does not take this path on any backend: one car runs
the wide passes). Under the brief's 25 %: **stop**.

## 5. What would shorten the step (inference; not built here)

The critical path is node → centred beam → centred node → beams, and its cost is each
lane's serial chain inside those phases, plus three side chains that end on it or after
it:

1. **Contact offsets, 29 µs a substep on the T4** (measured by its removal): each node
   walks its outer triangles serially (a dependent `gLists → gStatic → 3 × gNodes` chain per
   triangle, two nodes on a few lanes). A triangle's unit normal computed once a triangle
   (574, a lane each) into workgroup or device memory, then each node summing its
   triangles' normals in the same order, is the same arithmetic in the same order (bit for
   bit if the normal is one function, strict ops) with the chain cut to one load round per
   triangle. Largest lossless item found on this path; lane layout, not depth.
2. **The tyres and the coupling's step** (up to 30 and 18 µs): chains on 4 and P lanes
   ahead of the node phase. Overlapping them saves the smaller; moving the coupling's
   chain into the previous dispatch beside the beams needs its workgroup state (`gsCpl`)
   saved and reloaded (perf doc §8.36: the reload is most of its chain).
3. **Beams (52 µs) and the node update's gathers** are at 1.5× their floor already
   (car-step-floor.md §1.5); the floor's on-chip layout lost in WGSL (#139).

## 6. What was run, and what was not

- Run: the code map (all member-step phases, §2); CUDA T4 bounds (§3.1, 12 containers);
  Mac bounds (§3.2).
- Not run, because the brief stops at step 2: no restructure, so no fast-check, matrix
  verdict, Chrome A/B, peak gate, compile checks or default flip. The measurement patch
  is kept as `tools/car-step-depth/measure.diff` (apply, build, `--ab-split-ablate 0:M2` or
  `RUBBLE_REPLAY_A2`); it is not in the build. `explicit_replay`'s `RUBBLE_REPLAY_A2` is
  committed (measurement only; 0 by default).
- Chrome: not measured (no change to measure). Apple's interval cost in Chrome is
  expected to be at least the native one plus Tint's checks (§8.48); a native interval
  cost under 2 µs leaves no room for a 25 % gain in Chrome either.

## 7. Built from §5 item 1: contact offsets by triangle (`PERF_OFFSETS_BY_TRI`, on by default)

`explicit_plan::PERF_OFFSETS_BY_TRI` (2^31 in the host's perf mask, carried in bit 27 of the
word after `W_BEAM_ORDER`: `explicit_plan/carried.rs`, beside `PERF_FLEET_WALK_BOX`), the
kernel's `contactOffsetsByTri` (explicit_beams_members.slang), called at the member step's
end in place of `contactOffsets`. Each of the vehicle's collision triangles' unit normal is
computed once, a lane a triangle, into the workgroup's tested list (free at that point; three
words a triangle, a dead breakable triangle marked with a NaN pattern no normal has); then
each node adds its outer triangles' normals in its list's order. The same function of the
same positions per triangle and the same adds in the same order per node: the same bits. A
triangle past the list's room, or outside the vehicle's collision triangles, is computed
inline as before.

**Where offsets are computed** (from the code): only on the contact paths. The self split's
member step (changed) and, without the self split, the groups' pass (`vvPass`,
`vvPassSmallFront`: not changed, since a barrier there would sit inside a loop over members).
The wide passes and the frame kernel compute no offsets (no vehicle contact there), so
`drive` and the ring page's single car do not change (measured: `drive` +0.2 %, `tumble`
−0.3 %, `apart8/32` 0.0 %).

| row (CUDA T4, `ENGINE_CUDA_FMAD=0 run.sh --cuda perf=2147483648`, 6 containers) | on ms | off ms | | bit for bit |
|---|---|---|---|---|
| drive | 3.910 | 3.901 | +0.2 % | yes |
| tumble | 4.224 | 4.235 | −0.3 % | yes |
| wall | 4.261 | 4.254 | +0.2 % | yes |
| pile2 | 12.019 | 12.466 | **−3.6 %** | yes |
| pile8 | 21.340 | 21.835 | **−2.3 %** (−15 µs a substep) | yes |
| pile32 | 103.071 | 103.556 | −0.5 % | yes |
| headon | 13.060 | 13.501 | **−3.3 %** | yes |
| side | 15.237 | 15.709 | **−3.0 %** | yes |
| bricks | 4.495 | 4.496 | 0.0 % | yes |
| rocks | 4.064 | 4.066 | 0.0 % | yes |
| barrier | 11.292 | 11.745 | **−3.9 %** | yes |
| truss | 1.360 | 1.360 | 0.0 % | yes |
| apart8 | 18.570 | 18.563 | 0.0 % | yes |
| apart32 | 35.172 | 35.127 | +0.1 % | yes |
| clash8 | 27.199 | 27.722 | −1.9 % | yes |
| clash32 | 48.567 | 48.993 | −0.9 % | yes |

Verdict PASS: 16 rows bit for bit, none slower past the noise line (5 % and 0.05 ms).
`mountain20_t7` has no portable fixture in this worktree (its state is made on the Mac): not
run.

Checks: Chrome compiles all 162 explicit modules, strict and fast
(`EXPLICIT_WGSL_MODULES_ONLY=1 explicit-wgsl-check.mjs`); `compile_cost.py --check` 0 failing,
`--dup-check` 0 failing, `inline_budget.py` 0 past (no budget raised); `check.py` ok
(`explicit_plan.rs` held at its 3,890 lines: the carrying moved to `carried.rs`); new loop ids
874–876. `tests/offsets_by_tri_gpu.rs`: two generated sedans (low resolution, 4 cm offsets)
head-on at 15 m/s each on the self split, 40 frames each from one state off then on, every
state word compared; asserts car-against-car hits, self hits and raycast wheels.

Default: on (`perf_flags_default`; the lab page's "contact offsets by triangle" box starts
checked). Opt-out: clear the bit (`RUBBLE_PERF_FLAGS`, `set_perf_flags`, the box,
`--ab-switch perf=2147483648`).

## 8. Self-collision in a pile, attributed (measurement only; no kernel kept)

The skip of "triangles' finish, tested list and list tracking" (§3, 2^27) took `pile8` from
13.99 to 10.33 ms a frame on the Mac (−108 µs a substep) and 21.63 to 15.61 on the T4. That
skip empties the tested list, so it removes **everything self-collision does downstream**
(the list's build and tests, the walk and pairs dispatches, the hits): it is the whole of
self-collision in a pile, not the cost of that phase. This section splits it.

Tools (kept as patches, not in the build): `tools/car-step-depth/self-census.diff` (counters
and do-twice bounds in the member step and the members' rest, read by `explicit_replay`'s new
`RUBBLE_REPLAY_SELF_CENSUS=1` with `RUBBLE_REPLAY_A2=8388608`; ten frames of 34 substeps from
each matrix row's state, CUDA T4). Bounds by doing a part twice keep the results bit for bit
(both halves of every row compared: all "yes").

### 8.1 The phase's own cost: do it twice (T4, ms a frame of the member kernel, pile8 / pile32)

| measurement word | pile8 member kernel | Δ a substep | pile32 member kernel |
|---|---|---|---|
| none | 12.73 | | 23.32 |
| the finish's loads and stores again (2^20) | 12.79 | +2 µs | 23.16 (noise) |
| the tested list again, into scratch (2^21) | 12.84 | +3 µs | 23.44 |
| the list tracking twice (a maximum, idempotent) (2^22) | 13.12 | **+12 µs** | 23.56 |

So the phase itself is about 17 µs a substep on the T4 in `pile8`, three quarters of it the
**list tracking** (`pairReuseTrack`): every node's lane loads its build record, position and
velocity and then does eight workgroup atomic maxima on the same eight words, 548 nodes × 8
atomics into 8 addresses a substep. The other 63 of the skip's 80 µs (T4) are downstream.

### 8.2 What the self-collision dispatches do per substep (counts, T4, ten frames)

Per car and substep (all cars, mean; most hits in one car-substep in brackets):

| row | tested triangles | tested list changes | pairs tested (the kept list) | hits | hits / pairs |
|---|---|---|---|---|---|
| pile2 (first contact) | 574 of 574 | 0 | 8,274 | 0.04 (2) | 0.0005 % |
| side | 574 | 0 | 6,442 | 1.1 (6) | 0.02 % |
| headon | 574 | 0 | 6,899 | 4.4 (17) | 0.06 % |
| clash8 | 574 | 0 | 6,840 | 3.0 (18) | 0.04 % |
| pile8 | 574 | 0 | 9,045 | 32.1 (74) | 0.35 % |
| pile32 | 574 | 0 | 8,315 | 17.8 (76) | 0.21 % |

`mountain20_t7` and parked cars: not run here (no portable fixture of the first in this
worktree; parked cars run the wide passes, which this patch does not count). For parked cars
the at-rest branch's census (`car-step-floor.md` §6.1, §7.2 on `claude/self-collision-at-rest`)
stands: `drive` 6,805 listed pairs a step, 0 hits; 37 within r of their triangle.

Where this agrees with the at-rest branch's census (§6.1 there, `pile8`): listed pairs 76,626
a step for 8 cars = 9,578 a car (here 9,045 over ten frames from the same moment), hits 264 a
step = 33 a car (here 32.1). Its finer counts on the same row: 54 % of listed pairs inside the
step box, 28 % within max(r, 0.1 m) of the plane, **1.9 % over the triangle** (186 a car),
0.04 % crossed. Nothing here disagrees with it.

Two facts the counts add:
- **The tested list never changes**: every triangle of the generated sedan is tested every
  substep (the throttle's `th.w` mark pins `wait` at −20,000), in every row. Rebuilding the
  list each substep is pure bookkeeping (≈ 5 µs on the T4, §8.1).
- **The kept list is rebuilt about every second substep in contact** (Mac `pile8`: the walk
  dispatch runs on 17 of 34 substeps, 38 µs each; T4 1.67 ms a frame). The hoisted-detection
  oracle (`docs/hoisted-detection.md` §2) needs only about 3 self-collision rebuilds a frame at
  a 10 cm margin in `pile32`: the list's validity test (the tracked nodes' spread) is several
  times more conservative than what the motion requires.

### 8.3 Where a pile's self-collision time goes (Mac `pile8`, µs a substep; T4 in brackets)

| part | µs a substep | what it does a car-substep |
|---|---|---|
| in the member step: finish, tested list, tracking | ≈ 15–20 (17) | 574 triangles, 548 nodes' tracking (atomics) |
| walk dispatch (a build) | 19 averaged (49) | 38 µs on every second substep |
| pairs dispatch (kept-list tests) | 25.5 (57) | ≈ 9,000 pairs, ≈ 190 over their triangle |
| members' rest: hits applied (`selfApply`) | 58.7 (shared kernel) | ≈ 32 hits |
| **total** | **≈ 120 (≈ 170)** | |

So **the hits are half of it, not the tests**: 58.7 µs to apply about 32 hits a car (perf doc
§8.36: `selfApply` 1.35 of the rest's 1.7 ms a frame; §8.46's floor applies a pile's hits in
≈ 22 µs).

### 8.4 If it scaled with the pairs near contact, and the design that gets there

What the work could be: the tests' useful set is ≈ 2 % of the listed pairs (≈ 190 a car), the
hits ≈ 0.35 %. Work proportional to those is sub-microsecond on a GPU; what remains is
latency: a dispatch or a chain of a few dependent loads, ≈ 10 µs each (§8.42/§8.46 floors:
self-collision at rest 11.5 µs a substep, with a pile's hits ≈ 22). A target of **≈ 35–45 µs a
substep against ≈ 120 today (Mac `pile8`), about 2.5–3 ms of the 13.3 ms frame**, by:

1. **Hits from workgroup memory** (`PERF_SELF_HITS_LOCAL`, built, bit for bit, off since §8.36
   because its Chrome gain was inside the noise): the rest dispatch 1.69 → 1.18 ms a frame at
   eight cars (−15 µs a substep). The owner's rule now says on with evidence or removed: rerun
   its Chrome A/B on one trajectory (`EXTRA_QUERY=bitExact=1` both sides) and decide. Next,
   §8.46's hit slot map on this path (applied in the wide hits kernel already).
2. **Tracking as a reduction** (lossless: maxima are order-free): each lane's eight keys
   reduced across its subgroup (`WaveActiveMax`), then one atomic per subgroup and key, in
   place of 548 × 8 contended atomics. Bound: up to 12 µs a substep on the T4 (§8.1).
3. **The tested list kept, not rebuilt**: when no triangle of a vehicle is throttled (every
   `wait` pinned; known at upload or from a per-vehicle count kept by the finish), skip the
   finish's list and reuse it. ≈ 3–5 µs.
4. **Fewer builds in contact**: a sound per-pair validity test (hoisted-detection §2's "pair"
   trigger: a listed pair's build distance minus its base against the point's motion relative
   to its triangle's vertices) in place of the whole car's spread. Today ≈ 17 builds a frame in
   a pile; the oracle needs ≈ 3. Bound: up to the walk's 19 µs a substep (Mac).
5. **The pairs dispatch's cheap tests first** (`PERF_SELF_BY_TRIANGLE` on the at-rest branch:
   −1.6 % `pile8`, pairs 0.906 → 0.660 ms a frame) and, beyond it, compacting the ≈ 190 pairs
   a car that survive the plane-and-triangle test so the full rule runs on a dense list.

Ownership: items 2–5 are in the kept list's code (`pairReuseTrack` and `pairReuseDecide` in
`explicit_beams_pieces.slang`, the walk and pairs in `explicit_beams_selfsplit.slang` /
`explicit_beams_tri_cands.slang`): `claude/self-collision-at-rest`'s files. Item 1 is a
switch already built (`hit_roles` / the self split's rest). Recommended order for an
implementer: 1 (exists; a Chrome A/B), 2 (small, lossless, bit for bit by construction), 4 (the
largest; needs its validity proof as §7.4 of the at-rest doc did for the near list), 3, 5.

## 9. §8.4's items 1, 2 and 4 tried (2026-12-01): none is kept

Rows: the CUDA matrix on 29 rows (the 12 defaults, `apart1/2/4/8/32`, `clash2/8/32`,
`mountain20_t2/t7/t12`, `derby20_t2/t5`, `pole`, `wall_s`, `bricks_s`, `pile8_s`), T4,
`ENGINE_CUDA_FMAD=0`, 8 containers.

### 9.1 `PERF_SELF_HITS_LOCAL` (item 1): never engages on the generated sedan

`run.sh --cuda perf=33554432`, 29 rows: PASS, every row bit for bit, every row within ±1.0 %
(`pile8` +0.9 %, `headon` −0.9 %, `side` −0.9 %, the 20-car rows −0.7 to +0.3 %). The member
kernel (step and rest, `PROFILE_SPLIT`): `pile8` 12.680 on / 12.678 off ms a frame, `pile32`
22.83 / 22.84. It does nothing to the hits' 58.7 µs because it never runs: `selfHitsLocalOn`
needs `hitRolesOn(v)`, i.e. `selfResidual(v)`, a two-body **and** dissipative vehicle, and the
generated sedan is neither (its JBeam carries no `rubble_two_body_contact` and no dissipative
flag; the authoring code sets two-body only for the two-tier authored car). §8.36 measured it
on the sedan of that time; its reason for staying off (a Chrome gain inside the runs' spread)
is moot: on today's car the switch is inert. Not flipped; by the owner's rule a candidate for
removal (the coordinator's call: the code still serves authored two-body dissipative cars).
The hit slot map does not follow (it lives inside the same local path).

(Corrected by §10's measurement: the generated sedan's self hits are two-body, not
dissipative. `selfResidual` fails on the dissipative flag alone, and the hits take
`selfRound`'s two-body branch: one round, no scan. An earlier version of this paragraph read
them as RoR's order in rounds; that was wrong.)

### 9.2 List tracking with banked maxima (item 2): bit for bit, no gain; removed

Built as `memberTrackBanked` / `memberTrackFold` (each lane's eight keys into bank lane % 16
of a 128-word workgroup array cleared at the step's start; lane 0 folds the banks into the
list's words before `pairReuseDecide`), with `pairReuseTrack` split into `pairReuseTrackKeys`
plus its old atomics (the only edit in `explicit_beams_pieces.slang`). No subgroup
operations: our WGSL route uses none, and the banks compile on all three backends (Chrome
validated all 162 modules; the member modules at 32,136 of 32,768 bytes of workgroup
storage). Two-build A/B (`run.sh --cuda --base 6b3343551`, 29 rows): PASS, every row bit for
bit, every row within ±0.3 % (`pile8` 21.700 / 21.712, `pile32` 103.04 / 103.00). So §8.1's
+12 µs for "tracking twice" is the tracking's device loads (each node's build record,
position and velocity), not its contended atomics. Removed (not committed): the patch is
`tools/car-step-depth/track-banks.diff`.

### 9.3 The tested list kept when nothing is throttled (item 4): proved, bounded, not built

Condition. `triangleFinish` (explicit_beams_beam_phase.slang) with `throttleCap = 0` (the
vehicle's `FLAG_NO_THROTTLE`, from `triangle_throttle` off, as on the generated sedan): when
the stored `wait ≤ 0` the else branch runs; `idle > 0` sets `wait = min(idle, 12)`, `idle =
0`, then `wait = th.w ? −20000 : min(wait + 1, 0)`; so the result is `wait ≤ 0`, `idle = 0`,
and the triangle is tested. A pending reset stores 0 and also tests it. By induction every
later step tests it. The only way a no-throttle triangle is skipped is a stored `wait > 0`,
which no kernel writes for it and the host uploads only from a CPU state with the throttle on
(the CPU's cap is the same 0). So **"every triangle is tested" holds exactly when the vehicle
has no throttle and no triangle's stored `wait` is above 0**; then the rebuilt list is the
whole triangle range every step (in the atomics' order, which never mattered: results are bit
for bit across runs). Measured on every row of §8.2: 574 of 574 tested, 0 changes.

Bound. Building the list is ≤ 3 µs a substep on the T4 (§8.1, doing it twice), ≤ 1–2 % of
the member step, and `triangleFinish` must still run (it writes the throttle and clears the
hit mark). Under the 2 % line, and exactness needs a host-side guarantee about the uploaded
throttle state: not built.

### 9.4 With 1, 2 and 4 together

All three are neutral on CUDA (1 and 2 measured, 4 bounded at ≤ 3 µs), so `pile8` and
`pile32` stay at today's 21.7 / 103.0 ms a frame (T4), and a pile's ≈ 120 µs a substep of
self-collision (Mac) is unchanged by part: in-step phase ≈ 15–20 (of which the tracking's
loads ≈ 12 on the T4), walk ≈ 19, pairs ≈ 25.5, hits ≈ 58.7 (what the hits are: §10).

## 10. The hits' rounds measured: one round, chain length 1, no scan (2026-12-01)

The question: is the members' hits dispatch (58.7 µs a substep on the Mac's `pile8`) a
dependency-depth problem, `selfApply`'s rounds (a barrier each) with every lane scanning every
hit, like the car-against-car levels before `claude/levels-one-pass` (1a34845f9)?
**No.** Measured on CUDA (T4, ten frames of 34 substeps from each row's state; the patch is
`tools/car-step-depth/hits-rounds.diff`, read by `explicit_replay`'s census mode with
`RUBBLE_REPLAY_A2=8388608`; not in the build):

| row | hits a car-substep (mean) | rounds run a call (mean / max) | longest chain (highest round of any hit) |
|---|---|---|---|
| pile8 | 32.1 | 1.0 / 1 | 1 |
| pile32 | 18.4 | 1.0 / 1 | 1 |
| headon | 12.8 | 1.0 / 1 | 1 |
| clash8 | 12.1 | 1.0 / 1 | 1 |
| mountain20_t7 | 26.4 | 1.0 / 1 | 1 |

Every call to `selfApply` that had hits ran exactly one round, and every hit was computed in
round 1. The reason (from the code): the generated sedan is **two-body** (`selfTwoBody`), so
`selfRound` takes its two-body branch, which reads no other hit's force and never scans
(spec §36, "no hit reads another's force"); RoR's order with its per-node chains applies only
to one-body cars. Consistent with it, the time-only bound of the scan (the scan run twice,
2^20; bit for bit) changes nothing: member kernel `pile8` 12.706 → 12.643, `pile32` 22.81 →
22.93, `headon` 8.81 → 8.82, `clash8` 10.88 → 10.87, `mountain20_t7` 16.17 → 16.01 ms a frame
(noise: the scan does not run).

So (a) one barrier round per level actually needed is what runs today (one level), with no
scan to remove; (b) chains are all of length 1. The one-pass levels design of 1a34845f9 has
nothing to remove here. What the 58.7 µs a substep is, by the code's phases on this path:
`hitFbFill` (each hit's beam-force sums, a node a lane, before its barrier), one round of
`selfTwoBodyForce` per hit (the force from each node's beam sum and the pair's relative
acceleration), the role adds (`PERF_HIT_ROLES`: a (hit, role) a lane), and the dispatch with
its prologue (the list state's load, the walk's end). Its next measurement is a time-only
split of those three phases (do each twice, bit for bit) against the floor's ≈ 22 µs for a
pile's hits (§8.46); not run here. Not built: the bound of the brief's step 2 is 0.

