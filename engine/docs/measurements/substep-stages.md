# A substep's dispatches as a dependency graph: the census, the fixed cost, the streams bound (2026-12-01)

Branch `claude/substep-stages` (`origin/claude/levels-one-pass` + `origin/claude/vehicle-architecture`,
plus two cherry-picks: 44ef6aae6, CUDA's signed `asint`, from `origin/claude/self-collision-at-rest`,
and 2bf8c5453, `explicit_replay --ab-profile` applying its switch, from `origin/claude/hoisted-fleet`;
both applied cleanly). **Every CUDA number here is on the fixed side of the `asint` fix** (correct
self-collision on CUDA; crash rows cost 8-15 % more than before it) and has the levels fix on in both
halves (`RUBBLE_REPLAY_PERF_SET=268435460`: the matrix fixtures carry it off). Car: the generated
sedan; states: the scenario matrix's portable fixtures (pile8, pile32, headon, clash8, mountain20_t7,
drive; copied from `agent-af0f1cd4eacac85fa`). Backend: CUDA on Modal, T4, strict floats
(`ENGINE_CUDA_FMAD=0`), split path with self-collision on (the lab's path). Timing on Modal is
directional; bit-for-bit verdicts are exact.

The hypothesis under test (the brief's): a frame is roughly (dispatches that do work a substep) x (a
per-dispatch latency of 15-25 µs of fixed start-up) x 34, and independent dispatches that run one
after another today could overlap if they were one dispatch (workgroup ranges doing different jobs)
or, on CUDA, launched on separate streams.

## 0. Verdict

**The hypothesis is false.** Overlapping every pair of dispatches that the measured dependency graph
allows, on CUDA streams, makes the frame 0.4-2.1 % faster with every dependency kept, and at best
0.9-5.0 % with the write-after-read dependencies dropped (still bit for bit on these frames, an
optimistic bound); bit for bit and slower on headon and clash8. The stop line was 15 %.

| row | (i) today, T4 ms a frame | (ii) stages overlapped on streams, T4 (measured, bit for bit) | (iii) Chrome, the levels that fit fused (estimate) |
|---|---|---|---|
| pile8 | 21.77 (21.72) | 21.34 (-2.0 %); 20.97 (-3.4 %) without write-after-read edges | today's ~13.6 ms median / 20 ms max (8 cars) less at most 2-3 %: no change at the 8 ms target's scale; dispatches 13 -> 12 a substep |
| pile32 | 71.95 (72.07) | 71.64 (-0.4 %); 71.44 (-0.9 %) without them | today's less at most ~1 %; dispatches 13 -> 11 a substep |
| mountain20_t7 | 64.04 (63.97) | 62.66 (-2.1 %); 60.76 (-5.0 %) without them | today's ~26 ms median / 53 ms max (20 cars) less at most 2-5 %; dispatches 25 -> 22-23 a substep |
| headon | 13.94 | 14.29 (+2.6 %, dependencies learned on all 34 substeps) | no change |
| clash8 | 28.99 | 30.12 (+3.9 %, dependencies learned on 18 substeps) | no change |
| drive (one car, not a contact row) | 3.99 | 3.66 (-8.4 %, learned on all 34) | at most ~8 % of a single car's step |

((i) is each streams run's off half, the second run's in brackets. (ii) halves in one container,
`run.sh --cuda streams`, 3 rounds x 10 frames each way. (iii) is CUDA's measured bound applied to
Chrome's medians: a fused level is at best what streams give, and Chrome has no streams. headon and clash8 ran first with dependencies learned on 3 substeps only and came out
-5 % but **not** bit for bit: a dependency that shows only in other substeps was missing. Learned on
every substep (headon) or every other one (clash8) they are bit for bit and slower: the events and
waits cost more than the little overlap. Runs that dropped the write-after-write
dependencies were 24-56 % "faster" and neither bit for bit nor repeatable: races, not a bound; §3.)

What the measurements say the time is instead:

1. **The substep is a chain, not a wide graph.** Depth against launches (in sequence, µs a substep,
   substep 17): pile8 depth 7 of 13 launches (8 doing work), critical path 526 of 569 µs; pile32 11 of
   13, 2249 of 2322; mountain20_t7 15 of 25, 1504 of 1654; headon 8 of 13, 530 of 561; clash8 11 of 25,
   893 of 1009. The only independent pairs among working dispatches are the fleet's triangles-and-
   points beside its grids (and, on pile32, the grids beside the listed prefix), plus surface-contact
   finds that wrote nothing in that substep. The launches at level 1 of each graph are the empty ones
   (they wrote nothing in that state, so nothing depends on them there).
2. **The time is in a few long dispatches, and it is their own work.** pile8 a substep: the cars' own
   step 307 µs (one workgroup a car), the members' self hits 66, self pairs 51, the fleet's owners'
   parts 46 (one workgroup), the levels 26 (one workgroup); pile32: own step 622, the levels 616 (one
   workgroup), the fleet walk 462, self pairs 178, self walk 161; mountain20_t7: own step 404, levels
   178, fleet walk 299, self pairs 109. Launched twice in a row, each of these costs about twice its
   time; the levels launched twice cost nothing extra (the second finds no hits): it is work, not
   start-up (§2).
3. **The fixed cost of a dispatch in sequence is 6-10 µs, not 15-25.** An empty indirect launch costs
   4.9-9.6 µs in sequence (pile8: five a substep, 33 µs, 1.1 ms a frame, 5 %). A working dispatch pays the same 6-10 µs of start-up plus 0-24 µs of first touch; work is the rest (§4). Every launch's start-up is 16 % of a substep on pile8, headon and clash8, 11 % on the mountain, 4 % on pile32.
4. **A dispatch timed alone costs 10-25 µs more than in sequence** (an idle GPU starting one launch
   between two events): that is where a "15-25 µs a dispatch" reading comes from. In sequence the
   launches pipeline and that latency is hidden.

So overlap saves 0.4-5 %, and fusing a level's kernels removes one or two launches a substep (1-2 %).
The start-up every launch pays (4-16 % of a substep, plus 2-7 % first touch) sits on the chain: only
merging *dependent* dispatches (a grid-wide barrier, or one workgroup doing both) could remove it,
and that is a different design from the one under test. Per the brief, no further design here. What the time is: the
chain of long, narrow dispatches (a workgroup a car, or one workgroup for the levels and the owners'
parts) whose length is each lane's own dependent work; the same conclusion car-step-depth.md §0
reached inside the member step, now for the whole substep.

## 1. Method

### 1.1 The census (`CudaExplicitBeams::census`, engine-cuda `src/explicit/stages.rs`)

Measurement only; off unless `explicit_replay` is run with `RUBBLE_STAGES_CENSUS=s,...` or the
`streams` switch. For a window of two substeps (s, s + 1) of the first frame from the fixture's state:

- **In sequence**: the whole frame with an event pair around every launch (each launch's GPU time as
  it runs among the others; the GPU is first warmed for a second with frames from the state, because a
  T4 left idle runs several times slower: the first unwarmed run read 2.2x).
- **Alone**: the frame run up to the window, every buffer captured (the 11 bindings and the split
  paths' argument buffers), then each launch of the window replayed from exactly that state, `REPS`
  times (median), and its variants: **twice** (two launches back to back, the second on the first's
  result: time only), **zero** (the indirect entry pointed at zero workgroups: the launch, its blocks
  and the counts' read), **exact** (the plain entry at the exact grid the counts say, as a host that
  read them back: the grid-stride entry's own cost is alone minus exact), **reps2** (with
  `tools/substep-stages/reps.diff` applied: every workgroup walked twice in one launch).
- **Writes**: every word that differs after the launch; words that differ between repeated runs from
  the same state are the launch's own order-dependent scratch (the walk's and the pairs' lists in
  atomic order) and are left out of the tests below.
- **Dependencies**, by replaying from edited states: launch i *reads after write* launch j (j before
  i) when undoing j's writes (those i still sees) changes what i writes; j *reads what i writes later*
  (write after read) when applying i's writes before j changes what j writes; both *write* one word
  (write after write). Exact for that state; another state can add edges (a list that builds, a pair
  that hits), which is why the streams bound learns several windows and is checked bit for bit.
- From those: each launch's level (1 + its deepest dependency), the substep's depth and widths, and
  the critical path (the longest chain of in-sequence times) against the sum.

`tools/substep-stages/census_table.py LOG` turns the log's lines into the tables below.

### 1.2 The streams bound (`set_streams`)

The same launches, kernels and inputs on six CUDA streams: each launch waits (CUDA events) only for
the launches the census found it depends on, by its key in the substep (label, module, occurrence)
and in the substep before; for every launch of two substeps back; for anything before the first
substep; and for the last launch of its own module (a module's bank of globals in constant memory is
rewritten between its launches). A launch whose key no window saw waits for everything. Plan
commands and copies run on the main stream after all others. The replay compares every state word
of the halves and repeats each half three times (a race shows as a half that differs from itself).

## 2. The census tables (CUDA T4, µs; substep 17 of the first frame; levels fix on)

Columns: **seq** in sequence (the number that adds up to the frame: pile8's launches sum to 22.3 ms
a frame against 21.8 measured without events); **alone**, **twice**, **zero**, **exact** as in §1.1
(alone-type columns are sensitive to the T4's clock, which drops while the census copies buffers;
compare them within a row). Writes: words changed, by buffer. Dependencies: on launch # of this
substep (raw, war, waw), and how many of the substep before.

### headon, substep 17

| # | dispatch | module | workgroups | seq µs | alone µs | twice µs | zero µs | exact µs | writes | depends on (this substep; the one before) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | self step | selfsplit_member_vv_wide | 2 | 243.0 | 280.4 | 508.4 | 9.0 | 255.7 | nodes 6576w, beams 96038w, acc 483w, misc 142w, next 354w, selfargs 2w (430 words vary run to run) | -; 8 before |
| 1 | self walk | selfsplit_walk_vv_wide | 0 (empty) | 5.1 | 13.0 | 18.1 | 7.8 | - | none | -; 1 before |
| 2 | self pairs | selfsplit_pairs_vv_wide | 216 | 20.5 | 29.7 | 42.8 | 9.2 | 21.6 | acc 100w, misc 20w, next 326w (192 words vary run to run) | 0:waw; 7 before |
| 3 | self members' hits | selfsplit_member_vv_wide | 4 | 53.0 | 71.3 | 90.8 | 8.7 | 48.5 | acc 350w, next 811w | 0:waw 2:waw; 6 before |
| 4 | fleet owners' parts | split_fleetplan_wide | 1 | 22.9 | 29.0 | 45.0 | 10.2 | 23.8 | beams 28w, acc 17w, misc 2w, next 14w, fleet1 2w | 0:waw 2:war 3:waw; 6 before |
| 5 | fleet triangles, points | split_fleetfront_wide | 3 | 12.3 | 19.5 | 25.1 | 10.8 | 12.4 | acc 2w, next 124w (125 words vary run to run) | 0:raw 2:raw 3:raw 4:raw; 8 before |
| 6 | fleet grids | split_tests_wide | 50 | 30.9 | 38.0 | 58.9 | 9.0 | 30.0 | acc 33w, next 78w | 0:waw 2:war 4:raw 5:war; 7 before |
| 7 | fleet listed prefix | split_fleetplan_wide | 0 (empty) | 9.4 | 12.4 | 14.2 | 8.4 | - | none | - |
| 8 | fleet walk | split_tests_wide | 0 (empty) | 6.1 | 15.3 | 12.1 | 7.9 | - | none | - |
| 9 | fleet pairs' prefix | split_fleetplan_wide | 0 (empty) | 6.2 | 12.0 | 14.5 | 8.8 | - | none | - |
| 10 | fleet pairs | split_tests_wide | 0 (empty) | 4.3 | 14.7 | 13.8 | 8.0 | - | none | - |
| 11 | fleet throttles | split_fleetpost_wide | 3 | 9.6 | 18.4 | 21.2 | 10.8 | 9.8 | next 68w | 0:war 2:war 4:raw 6:waw; 6 before |
| 12 | split levels | split_grouplevels_wide | 1 | 137.9 | 161.5 | 139.7 | 8.4 | 124.4 | beams 126w, acc 134w, fleet1 2w | 0:waw 2:war 3:waw 4:waw 5:waw 6:waw 11:war; 8 before |

13 launches (8 with workgroups), depth 8 (widths [6, 1, 1, 1, 1, 1, 1, 1]); alone: sum 715.1 us, critical path 647.7 us; in sequence: sum 561.2 us, critical path 530.1 us

### pile8, substep 17

| # | dispatch | module | workgroups | seq µs | alone µs | twice µs | zero µs | exact µs | writes | depends on (this substep; the one before) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | self step | selfsplit_member_vv_wide | 8 | 307.2 | 322.3 | 636.3 | 16.6 | 303.1 | nodes 26254w, beams 379948w, acc 3936w, misc 627w, next 1583w, selfargs 2w (1878 words vary run to run) | -; 7 before |
| 1 | self walk | selfsplit_walk_vv_wide | 0 (empty) | 6.0 | 22.0 | 18.4 | 10.5 | - | none | -; 1 before |
| 2 | self pairs | selfsplit_pairs_vv_wide | 1416 | 51.1 | 83.1 | 144.4 | 18.1 | 71.9 | acc 874w, misc 199w, next 3520w (3008 words vary run to run) | 0:waw; 7 before |
| 3 | self members' hits | selfsplit_member_vv_wide | 16 | 65.5 | 106.3 | 162.7 | 14.8 | 87.5 | acc 2904w, next 8800w | 0:waw 2:waw; 4 before |
| 4 | fleet owners' parts | split_fleetplan_wide | 1 | 46.4 | 71.8 | 120.0 | 18.5 | 65.4 | beams 91w, acc 62w, misc 8w, next 50w, fleet1 2w | 0:waw 2:war 3:waw; 5 before |
| 5 | fleet triangles, points | split_fleetfront_wide | 9 | 12.3 | 37.6 | 38.1 | 12.8 | 19.3 | acc 8w, next 3979w (4037 words vary run to run) | 0:war 2:war 4:raw; 5 before |
| 6 | fleet grids | split_tests_wide | 2 | 20.5 | 42.3 | 59.3 | 13.0 | 34.2 | next 5w | 0:war 2:war 4:raw; 5 before |
| 7 | fleet listed prefix | split_fleetplan_wide | 0 (empty) | 8.2 | 23.9 | 18.7 | 11.9 | - | none | - |
| 8 | fleet walk | split_tests_wide | 0 (empty) | 5.0 | 21.1 | 14.6 | 10.2 | - | none | - |
| 9 | fleet pairs' prefix | split_fleetplan_wide | 0 (empty) | 6.5 | 24.2 | 20.5 | 12.3 | - | none | - |
| 10 | fleet pairs | split_tests_wide | 0 (empty) | 4.6 | 22.2 | 20.4 | 11.6 | - | none | - |
| 11 | fleet throttles | split_fleetpost_wide | 9 | 9.6 | 36.9 | 42.3 | 21.5 | 20.7 | next 5w | 0:war 2:war 4:raw 6:waw; 6 before |
| 12 | split levels | split_grouplevels_wide | 1 | 26.0 | 53.7 | 59.7 | 12.0 | 34.9 | acc 30w, fleet1 2w | 0:war 2:war 4:waw 5:waw 6:war 11:war; 7 before |

13 launches (8 with workgroups), depth 7 (widths [6, 1, 1, 1, 2, 1, 1]); alone: sum 867.5 us, critical path 716.4 us; in sequence: sum 569.0 us, critical path 526.3 us

### clash8, substep 17

| # | dispatch | module | workgroups | seq µs | alone µs | twice µs | zero µs | exact µs | writes | depends on (this substep; the one before) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | self step | selfsplit_member_vv_wide | 8 | 287.7 | 641.3 | 1259.0 | 19.6 | 608.3 | nodes 26224w, beams 383632w, acc 1717w, misc 605w, next 1346w, selfargs 3w (1862 words vary run to run) | -; 14 before |
| 1 | self walk | selfsplit_walk_vv_wide | 0 (empty) | 4.6 | 28.9 | 22.6 | 12.6 | - | none | -; 1 before |
| 2 | self pairs | selfsplit_pairs_vv_wide | 864 | 38.9 | 114.0 | 193.4 | 16.9 | 102.1 | acc 352w, misc 77w, next 1212w (835 words vary run to run) | 0:waw; 12 before |
| 3 | self members' hits | selfsplit_member_vv_wide | 16 | 61.4 | 154.8 | 232.4 | 15.9 | 128.0 | acc 1198w, next 2958w | 0:waw 2:waw; 11 before |
| 4 | self solo hits | selfsplit_rest_vv_wide | 8 | 6.1 | 29.7 | 26.7 | 12.3 | 12.3 | none | - |
| 5 | explicit_surface_prep_args | explicit_surface_prep_args | 8 | 35.9 | 81.4 | 128.0 | - | - | beams 13152w, acc 5w, surfargs 6w | 0:raw 2:war 3:raw; 11 before |
| 6 | explicit_surface_cull_x | explicit_surface_cull_x | 0 (empty) | 6.3 | 29.3 | 22.1 | 12.8 | - | none | - |
| 7 | explicit_surface_plan | explicit_surface_plan | 8 | 5.4 | 17.5 | 18.1 | - | - | none | - |
| 8 | explicit_surface_find_tri_x | explicit_surface_find_tri_x | 72 | 84.0 | 222.5 | 413.4 | 11.2 | 202.3 | acc 4w | 0:war 2:war 5:waw; 10 before |
| 9 | explicit_surface_find_seg_x | explicit_surface_find_seg_x | 352 | 50.7 | 118.8 | 208.9 | 10.8 | 101.8 | acc 2w | 0:war 2:war 5:waw 8:waw; 8 before |
| 10 | explicit_surface_find_point_x | explicit_surface_find_point_x | 72 | 9.5 | 24.2 | 31.9 | 12.1 | 14.8 | none | - |
| 11 | explicit_surface_find_pair_x | explicit_surface_find_pair_x | 0 (empty) | 5.5 | 16.5 | 18.4 | 11.9 | - | none | - |
| 12 | explicit_surface_apply_tri_x | explicit_surface_apply_tri_x | 72 | 77.2 | 209.9 | 389.7 | 12.8 | 196.4 | acc 12w | 0:waw 2:war 3:waw 5:raw 8:raw 9:raw; 11 before |
| 13 | explicit_surface_apply_seg_x | explicit_surface_apply_seg_x | 352 | 53.2 | 134.8 | 227.6 | 12.1 | 111.2 | acc 12w | 0:waw 2:war 3:waw 5:raw 9:raw 12:waw; 10 before |
| 14 | explicit_surface_apply_point_x | explicit_surface_apply_point_x | 72 | 6.5 | 23.9 | 25.7 | 11.6 | 11.2 | none | - |
| 15 | explicit_surface_apply_pair_x | explicit_surface_apply_pair_x | 0 (empty) | 5.6 | 22.4 | 19.1 | 12.0 | - | none | - |
| 16 | fleet owners' parts | split_fleetplan_wide | 1 | 28.7 | 68.9 | 108.4 | 21.0 | 54.2 | beams 98w, acc 55w, misc 6w, next 48w, fleet1 2w | 0:waw 2:war 3:waw; 7 before |
| 17 | fleet triangles, points | split_fleetfront_wide | 9 | 11.9 | 43.5 | 48.2 | 16.5 | 24.3 | acc 6w, next 423w (447 words vary run to run) | 0:raw 2:war 16:raw; 7 before |
| 18 | fleet grids | split_tests_wide | 157 | 60.4 | 152.3 | 277.3 | 20.7 | 138.2 | acc 81w, next 223w (6 words vary run to run) | 0:waw 2:war 5:raw 8:raw 13:raw 16:raw; 9 before |
| 19 | fleet listed prefix | split_fleetplan_wide | 0 (empty) | 8.3 | 32.8 | 23.0 | 13.9 | - | none | - |
| 20 | fleet walk | split_tests_wide | 0 (empty) | 6.1 | 18.8 | 18.8 | 12.3 | - | none | - |
| 21 | fleet pairs' prefix | split_fleetplan_wide | 0 (empty) | 6.3 | 27.7 | 30.8 | 15.6 | - | none | - |
| 22 | fleet pairs | split_tests_wide | 0 (empty) | 4.7 | 25.1 | 20.5 | 12.2 | - | none | - |
| 23 | fleet throttles | split_fleetpost_wide | 9 | 8.4 | 36.2 | 43.3 | 18.1 | 20.4 | next 208w | 0:war 2:war 16:raw 18:waw; 7 before |
| 24 | split levels | split_grouplevels_wide | 5 | 135.4 | 337.5 | 354.3 | 17.9 | 319.5 | beams 308w, acc 288w, next 3w, fleet1 2w | 0:waw 2:war 3:waw 5:war 16:waw 17:waw 18:waw 23:war; 10 before |

25 launches (17 with workgroups), depth 11 (widths [13, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1]); alone: sum 2613.0 us, critical path 2203.5 us; in sequence: sum 1008.9 us, critical path 893.3 us

### pile32, substep 17

| # | dispatch | module | workgroups | seq µs | alone µs | twice µs | zero µs | exact µs | writes | depends on (this substep; the one before) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | self step | selfsplit_member_vv_wide | 32 | 621.8 | 1058.6 | 2106.4 | 20.6 | 1013.9 | nodes 105192w, beams 1546062w, acc 12039w, groups 2w, misc 1812w, next 9472w, selfargs 4w (9763 words vary run to run) | -; 13 before |
| 1 | self walk | selfsplit_walk_vv_wide | 9184 | 161.2 | 423.2 | 821.2 | 17.2 | 340.8 | acc 3w, next 47638w (47353 words vary run to run) | 0:waw; 13 before |
| 2 | self pairs | selfsplit_pairs_vv_wide | 16384 | 178.2 | 437.7 | 842.5 | 21.0 | 402.2 | acc 2103w, misc 462w, next 7924w (5319 words vary run to run) | 0:waw 1:raw; 13 before |
| 3 | self members' hits | selfsplit_member_vv_wide | 64 | 79.7 | 182.6 | 296.9 | 18.2 | 148.0 | acc 6780w, next 19569w | 0:waw 1:raw 2:waw; 8 before |
| 4 | fleet owners' parts | split_fleetplan_wide | 1 | 59.4 | 147.4 | 264.2 | 24.8 | 141.0 | beams 448w, acc 90w, misc 32w, next 3w, fleet1 4w | 0:waw 1:war 2:war; 8 before |
| 5 | fleet triangles, points | split_fleetfront_wide | 36 | 50.8 | 114.0 | 181.2 | 23.3 | 94.5 | beams 66580w, acc 3690w, next 32117w (98272 words vary run to run) | 0:raw 1:raw 2:raw 3:raw 4:raw; 13 before |
| 6 | fleet grids | split_tests_wide | 32 | 13.2 | 51.2 | 67.1 | 23.4 | 39.0 | beams 65658w, acc 3596w, next 25374w | 0:war 1:war 2:war 4:raw 5:waw; 8 before |
| 7 | fleet listed prefix | split_fleetplan_wide | 1 | 17.8 | 58.8 | 83.2 | 20.5 | 43.1 | next 20w, fleet2 1w | 0:war 1:war 2:war 4:raw 5:raw; 9 before |
| 8 | fleet walk | split_tests_wide | 128 | 461.9 | 1233.7 | 2440.4 | 18.2 | 965.2 | acc 29w, next 39363w (26778 words vary run to run) | 0:raw 1:raw 2:raw 3:raw 4:raw 5:raw 6:raw 7:raw; 13 before |
| 9 | fleet pairs' prefix | split_fleetplan_wide | 1 | 20.2 | 62.1 | 95.2 | 22.5 | 58.7 | next 31w, fleet2 1w | 0:war 1:war 2:war 4:raw 5:war 8:raw; 9 before |
| 10 | fleet pairs | split_tests_wide | 36 | 29.6 | 93.3 | 151.3 | 16.1 | 80.5 | acc 885w, next 579w (285 words vary run to run) | 0:waw 1:raw 2:waw 3:raw 4:raw 5:raw 6:raw 7:raw 8:raw 9:raw; 13 before |
| 11 | fleet throttles | split_fleetpost_wide | 36 | 12.3 | 40.3 | 50.3 | 20.6 | 25.3 | next 3437w | 0:war 1:war 2:war 4:raw 5:war 8:waw 10:waw; 8 before |
| 12 | split levels | split_grouplevels_wide | 1 | 616.0 | 1520.6 | 1551.0 | 18.6 | 1491.1 | beams 3885w, acc 3402w, next 59w, fleet1 4w, fleet2 2w | 0:waw 1:war 2:war 3:waw 4:waw 5:waw 6:war 7:waw 8:waw 9:waw 10:waw 11:war; 13 before |

13 launches (13 with workgroups), depth 11 (widths [1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1]); alone: sum 5423.4 us, critical path 5224.8 us; in sequence: sum 2322.0 us, critical path 2249.4 us

### mountain20_t7, substep 17

| # | dispatch | module | workgroups | seq µs | alone µs | twice µs | zero µs | exact µs | writes | depends on (this substep; the one before) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | self step | selfsplit_member_vv_wide | 20 | 403.5 | 741.3 | 1465.0 | 15.1 | 708.2 | nodes 65619w, beams 952519w, acc 8726w, misc 1413w, next 3613w, selfargs 3w (4406 words vary run to run) | -; 17 before |
| 1 | self walk | selfsplit_walk_vv_wide | 0 (empty) | 6.0 | 27.1 | 19.7 | 12.3 | - | none | -; 1 before |
| 2 | self pairs | selfsplit_pairs_vv_wide | 3160 | 109.3 | 267.7 | 506.1 | 18.0 | 232.1 | acc 1836w, misc 417w, next 7429w (5561 words vary run to run) | 0:waw; 16 before |
| 3 | self members' hits | selfsplit_member_vv_wide | 40 | 57.8 | 140.1 | 224.4 | 16.0 | 120.2 | acc 6002w, next 17956w | 0:waw 2:waw; 10 before |
| 4 | self solo hits | selfsplit_rest_vv_wide | 20 | 6.4 | 29.9 | 22.6 | 13.2 | 14.2 | none | - |
| 5 | explicit_surface_prep_args | explicit_surface_prep_args | 20 | 59.4 | 115.8 | 203.7 | - | - | beams 32880w, acc 169w, misc 40w, surfargs 6w | 0:raw 2:war 3:raw; 11 before |
| 6 | explicit_surface_cull_x | explicit_surface_cull_x | 1220 | 92.5 | 184.0 | 348.7 | 15.8 | 176.5 | acc 20w, next 5868w (5610 words vary run to run) | 0:raw 2:raw 3:raw 5:waw; 16 before |
| 7 | explicit_surface_plan | explicit_surface_plan | 20 | 9.0 | 29.7 | 29.2 | - | - | misc 40w, surfargs 4w | 0:war 2:war 5:waw 6:raw; 8 before |
| 8 | explicit_surface_find_tri_x | explicit_surface_find_tri_x | 180 | 26.9 | 70.8 | 100.2 | 10.0 | 48.4 | none | - |
| 9 | explicit_surface_find_seg_x | explicit_surface_find_seg_x | 880 | 37.0 | 77.5 | 130.5 | 12.3 | 67.6 | none | -; 1 before |
| 10 | explicit_surface_find_point_x | explicit_surface_find_point_x | 180 | 9.5 | 30.8 | 34.3 | 15.0 | 18.4 | none | -; 1 before |
| 11 | explicit_surface_find_pair_x | explicit_surface_find_pair_x | 200 | 56.6 | 153.1 | 285.8 | 16.7 | 139.0 | acc 149w, next 443w (24 words vary run to run) | 0:raw 2:war 5:waw 6:raw 7:raw; 11 before |
| 12 | explicit_surface_apply_tri_x | explicit_surface_apply_tri_x | 180 | 13.3 | 36.0 | 36.9 | 10.8 | 18.5 | none | - |
| 13 | explicit_surface_apply_seg_x | explicit_surface_apply_seg_x | 880 | 12.3 | 38.8 | 50.2 | 9.8 | 22.6 | none | - |
| 14 | explicit_surface_apply_point_x | explicit_surface_apply_point_x | 180 | 6.3 | 28.6 | 24.6 | 12.3 | 14.4 | none | - |
| 15 | explicit_surface_apply_pair_x | explicit_surface_apply_pair_x | 200 | 18.4 | 50.5 | 68.6 | 13.2 | 36.9 | acc 527w | 0:waw 2:war 3:waw 5:raw 6:war 7:raw 11:raw; 10 before |
| 16 | fleet owners' parts | split_fleetplan_wide | 1 | 74.9 | 174.3 | 334.2 | 18.4 | 165.9 | beams 204w, acc 59w, misc 20w, next 3w, fleet1 4w | 0:waw 2:war 6:war 11:war; 10 before |
| 17 | fleet triangles, points | split_fleetfront_wide | 23 | 84.3 | 176.1 | 328.8 | 26.4 | 168.5 | beams 151753w, acc 5654w, next 48173w (200755 words vary run to run) | 0:raw 2:raw 3:raw 5:raw 6:raw 7:raw 11:raw 15:raw 16:waw; 16 before |
| 18 | fleet grids | split_tests_wide | 20 | 28.6 | 97.7 | 143.6 | 23.9 | 85.9 | beams 149790w, acc 5597w, next 13117w | 0:war 2:war 6:war 16:raw 17:waw; 9 before |
| 19 | fleet listed prefix | split_fleetplan_wide | 1 | 14.2 | 48.2 | 54.0 | 14.7 | 26.7 | fleet2 1w | 0:war 2:war 6:war 11:war 16:raw 17:raw; 9 before |
| 20 | fleet walk | split_tests_wide | 114 | 298.7 | 968.7 | 1911.3 | 20.2 | 846.1 | acc 7w, next 8643w (6799 words vary run to run) | 0:raw 2:raw 3:raw 5:raw 6:raw 7:raw 11:raw 15:raw 16:raw 17:raw 18:raw 19:raw; 17 before |
| 21 | fleet pairs' prefix | split_fleetplan_wide | 1 | 15.2 | 50.6 | 75.4 | 18.6 | 41.4 | next 20w, fleet2 1w | 0:war 2:war 6:war 16:raw 17:war 20:raw; 9 before |
| 22 | fleet pairs | split_tests_wide | 9 | 25.2 | 74.0 | 116.7 | 21.0 | 63.2 | acc 103w, next 70w (40 words vary run to run) | 0:waw 2:raw 3:raw 5:raw 6:war 7:raw 11:war 15:raw 16:raw 17:raw 18:raw 19:raw 20:raw 21:raw; 14 before |
| 23 | fleet throttles | split_fleetpost_wide | 23 | 10.7 | 36.6 | 50.1 | 19.8 | 23.8 | next 360w | 0:war 2:war 6:war 16:raw 17:war 20:waw 22:waw; 9 before |
| 24 | split levels | split_grouplevels_wide | 1 | 178.4 | 407.6 | 438.0 | 21.9 | 399.4 | beams 469w, acc 445w, next 16w, fleet1 4w, fleet2 2w | 0:waw 2:war 3:waw 5:war 6:war 16:waw 17:waw 18:war 19:waw 20:waw 21:waw 22:waw 23:war; 15 before |

25 launches (24 with workgroups), depth 15 (widths [9, 1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1]); alone: sum 4055.7 us, critical path 3617.4 us; in sequence: sum 1654.5 us, critical path 1504.1 us

### 2.1 drive (one car, the wide passes)

One car on the wide passes (no car-against-car contact): 8 launches a substep (279 a frame), 3.88 ms
a frame on the T4 (`PROFILE_SPLIT=1`: the wide list 1.01 ms, Wide(2) 0.66, self pairs 0.54, Wide(7)
0.50, Wide(9) 0.49, Wide(3) 0.39, self walk 0.21, Wide(8) 0.18). Substep 17 (census, in sequence):

| # | dispatch | module | workgroups | seq µs | depends on |
|---|---|---|---|---|---|
| 0 | wide list (the step's start and its self-collision list) | selfsplit_list_wide | 3 | 31.4 | the substep before |
| 1 | self walk | selfsplit_walk_wide | 0 (empty) | 5.6 | - |
| 2 | self pairs | selfsplit_pairs_wide | 106 | 17.7 | the substep before (its nodes and beams) |
| 3 | hits | wide_hits | 1 | 16.2 | 0 (waw) |
| 4 | nodes | wide_nodes | 7 | 20.5 | 0, 2 (war), 3 (waw) |
| 5 | centred beams | wide_centred_beams | 17 | 6.1 | 4 (raw) |
| 6 | centred nodes | wide_centred_nodes | 3 | 14.5 | 0 (war), 4 (waw), 5 (raw) |
| 7 | beams | wide_beams | 21 | 12.3 | 2, 3 (war), 4, 6 (raw), 5 (waw) |

Depth 6 of 8, critical path 101 of 124 µs in sequence (-18 %): the self pairs (2) depend only on the
substep before, so they can run beside the list and the hits. (In this state the pairs found no hit, so the census saw no edge
from them to the hits; the code has one.) Streams, dependencies learned on all 34 substeps: **3.656
against 3.991 ms a frame, -8.4 %, bit for bit** (every kind kept; -7.9 % without the write-after-read
edges). The one row where overlap is worth something is the single car, whose frame is already 3.9 ms.

### 2.2 What the dependencies are, from the code

- The cars' own step (`selfsplit_member_vv`, `SelfMember(s)`) writes every node, beam and the
  self-collision list state; every later launch of the substep reads them. It depends on the previous
  substep's levels and throttles (it reads the hits the levels applied and the fleet's state).
- Self walk -> self pairs (the list the walk builds; empty when the list is reused) -> members' hits
  (`SelfRest`, the member module again: applies the self hits, then, with the kept candidates,
  `memberRestEnd` -> `fkTrackVehicle`: the car-against-car list's tracking of every node after the
  hits, explicit_beams_split.slang:705). **That last call ties the two contact kinds together:** the
  members' rest is "the last dispatch to write a member's nodes before the contact pass's scans"
  (explicit_beams_fleet_track.slang), so car-against-car detection reads positions after the self
  hits by design. The census agrees: the fleet's triangles and points read after the members' hits
  wrote (raw) on pile32 and the mountain, and the owners' parts write words the members' rest writes
  (waw: the fleet state in `acc`).
- The fleet front is a chain through its argument buffers: owners' parts (`fleetplan`, one workgroup,
  writes `fleet1`) -> triangles and points and grids (both sized by `fleet1`; independent of each
  other in every row) -> listed prefix (`fleetplan`, writes `fleet2`) -> walk (`tests`, sized by
  `fleet2`) -> pairs' prefix -> pairs -> throttles (`fleetpost`) -> levels (`grouplevels`, one
  workgroup: applies every listed hit in order). With the kept list reusing (pile8, headon, clash8)
  the prefix, walk, pairs' prefix and pairs launch with zero workgroups; on pile32 and the mountain
  the kept list falls back to today's front and they all work.
- Surface contact (clash8, the mountain): prep (reads nodes after the hits) -> cull -> plan -> the
  four finds -> the four applies. The finds of different kinds wrote nothing in the substeps measured
  (no hit), so the census saw no dependency for them; the applies write the same accumulators (waw).

## 3. The streams result in detail

`run.sh --cuda streams ROW` (3 rounds x 10 frames each way, each frame's best round; the census of
the learned windows runs first, before the timed halves). ms a frame, T4.

| row | dependencies learned on | kinds kept | on (streams) | off (one stream) | delta | bit for bit | streams used |
|---|---|---|---|---|---|---|---|
| pile8 | substeps 0, 16, 33 (each with the next) | raw, war, waw | 21.339 | 21.766 | -2.0 % | yes | 5 of 6 |
| pile32 | 0, 16, 33 | raw, war, waw | 71.638 | 71.953 | -0.4 % | yes | 5 of 6 |
| mountain20_t7 | 0, 16, 33 | raw, war, waw | 62.664 | 64.037 | -2.1 % | yes | 6 of 6 |
| headon | 0, 16, 33 | raw, war, waw | 13.194 | 13.902 | -5.1 % | **no** (a missed edge) | 5 of 6 |
| headon | all 34 | raw, war, waw | 14.292 | 13.936 | +2.6 % | yes | 2 of 6 |
| clash8 | 0, 16, 33 | raw, war, waw | 27.490 | 28.856 | -4.7 % | **no** | 6 of 6 |
| clash8 | 0, 2, ..., 32, 33 | raw, war, waw | 30.120 | 28.985 | +3.9 % | yes | 6 of 6 |
| pile8 | 0, 16, 33 | raw only | 14.293 | 21.839 | (-34.6 %) | **no**, and the on half differs from itself | 6 of 6 |
| pile32 | 0, 16, 33 | raw only | 31.836 | 72.068 | (-55.8 %) | **no**, not repeatable | |
| mountain20_t7 | 0, 16, 33 | raw only | 49.156 | 64.216 | (-23.5 %) | **no**, not repeatable | |
| pile8 | 0, 16, 33 | raw, war (no waw) | 15.626 | 21.759 | (-28.2 %) | **no**, not repeatable | |
| pile32 | 0, 16, 33 | raw, war | 40.807 | 71.748 | (-43.1 %) | **no** | |
| mountain20_t7 | 0, 16, 33 | raw, war | 32.056 | 64.713 | (-50.5 %) | **no** | |
| **pile8** | 0, 16, 33 | **raw, waw (no war)** | **20.974** | **21.715** | **-3.4 %** | **yes** (3 rounds, each repeatable) | |
| **pile32** | 0, 16, 33 | **raw, waw** | **71.443** | **72.072** | **-0.9 %** | **yes** | |
| **mountain20_t7** | 0, 16, 33 | **raw, waw** | **60.762** | **63.965** | **-5.0 %** | **yes** | |

drive (one car, the wide passes) in the first run had no substep the streams path recognised: its
launches all ran on the main stream (3.98 -> 4.19 ms, +5.5 %: the per-launch event cost alone). With
the wide list as the substep's mark and dependencies learned on all 34 substeps: 3.656 / 3.991,
-8.4 %, bit for bit (§2.1).

Reading:
- Without the write-after-read edges (some are the census's conservative calls on launches whose
  outputs vary run to run) the three rows stay bit for bit and gain -0.9 to -5.0 %: **the best bound
  measured**, and an optimistic one (a write-after-read race that did not show in these 30 frames a
  half could show elsewhere). Write-after-write edges are needed: without them every row races (the
  accumulators and counters several dispatches add into, and the next substep's own step writing
  nodes the levels still read).
- With every dependency kind kept, the bound is -0.4 to -2.1 % on the rows whose dependencies were
  learned well enough to stay bit for bit, and nothing (slower) on headon and clash8 once their
  dependencies are complete. It matches the census: in sequence the critical path is 3-11 % shorter
  than the sum, and the waits between streams cost about what the overlap saves.
- The "raw only" runs are races, not a bound: they let a substep's own step start while the substep
  before still applies its hits and tracks the kept list (the write-after-read and write-after-write
  edges between the levels, the throttles and the next own step), so they compute different (and
  unrepeatable) results. They show only that the GPU has idle room beside the narrow dispatches
  (8 workgroups on 40 SMs), which the dependencies do not let today's schedule use.


## 4. The fixed cost of a working dispatch

Measured in sequence (the census's `RUBBLE_STAGES_SEQ_VARIANTS=1`, on a build with
`tools/substep-stages/reps.diff` applied; the kernels on the branch are unchanged): for each launch of
substep 17, the frame is queued up to it (the GPU busy, no wait) and the launch timed between two
events, three times each (median), every variant on the launch's exact input:

- **a**: the launch as is;
- **b**: its workgroups walked twice in one launch (the grid-stride entry's loop run `rubble_reps` = 2
  times, a barrier between): the work again, with no new launch;
- **c**: launched twice in a row (the second on the first's result);
- **z**: the same entry launched with zero workgroups (the launch, its resident grid of blocks, the
  counts' read).

Then b - a is the work (where the second pass repeats it: the owners' parts, the grids, the pairs,
the walks; the levels, the throttles and the small fleet passes find nothing left to do the second
time and are marked), c - a the whole dispatch again, **c - b the cost of a second launch beyond a
second pass: 1-6 µs** (launch scheduling on a busy GPU), z **the start-up every launch pays: 6-10 µs**
(the `fleetplan` module's 8.6-10, the others' 6-8), and a - (b - a) - z what the first pass pays
beyond z (first touch of data last written by other launches).

#### headon, substep 17 (µs, in sequence)

| dispatch | module | a as is | b work twice | c launched twice | z empty | work b-a | second launch c-a | c-b | start a-(b-a) |
|---|---|---|---|---|---|---|---|---|---|
| self step | selfsplit_member_vv_wide | 240.6 | 464.8 | 467.0 | 6.2 | 224.2 | 226.4 | 2.2 | 16.4 |
| self walk | selfsplit_walk_vv_wide | 6.1 | 6.9 | 8.4 | 6.0 | 0.8 | 2.3 | 1.5 | 5.3 (pass two repeats no work) |
| self pairs | selfsplit_pairs_vv_wide | 20.5 | 34.5 | 38.9 | 6.8 | 14.0 | 18.4 | 4.4 | 6.5 |
| self members' hits | selfsplit_member_vv_wide | 55.3 | 87.3 | 91.8 | 6.2 | 32.0 | 36.5 | 4.5 | 23.3 |
| fleet owners' parts | split_fleetplan_wide | 21.8 | 34.8 | 37.8 | 9.4 | 13.0 | 16.0 | 3.0 | 8.8 |
| fleet triangles, points | split_fleetfront_wide | 10.6 | 16.7 | 18.4 | 6.5 | 6.1 | 7.8 | 1.7 | 4.5 (pass two repeats no work) |
| fleet grids | split_tests_wide | 32.0 | 50.8 | 59.6 | 6.1 | 18.8 | 27.6 | 8.8 | 13.2 |
| fleet listed prefix | split_fleetplan_wide | 8.6 | 10.6 | 13.3 | 8.5 | 2.0 | 4.7 | 2.7 | 6.6 (pass two repeats no work) |
| fleet walk | split_tests_wide | 5.8 | 6.6 | 8.9 | 6.1 | 0.8 | 3.1 | 2.3 | 5.0 (pass two repeats no work) |
| fleet pairs' prefix | split_fleetplan_wide | 6.5 | 9.3 | 10.9 | 7.1 | 2.8 | 4.4 | 1.6 | 3.7 (pass two repeats no work) |
| fleet pairs | split_tests_wide | 5.8 | 6.3 | 8.3 | 6.0 | 0.5 | 2.5 | 2.0 | 5.3 (pass two repeats no work) |
| fleet throttles | split_fleetpost_wide | 9.7 | 12.5 | 16.1 | 7.2 | 2.8 | 6.4 | 3.6 | 6.9 (pass two repeats no work) |
| split levels | split_grouplevels_wide | 135.2 | 143.4 | 145.4 | 6.2 | 8.2 | 10.2 | 2.0 | 127.0 (pass two repeats no work) |

sum a 558 µs; every launch's start-up (min(a, z)) 87 µs (16 %); first touch where measurable (a - (b - a) - z) 34 µs (6 %); c - b over working launches 27 µs

#### pile8, substep 17 (µs, in sequence)

| dispatch | module | a as is | b work twice | c launched twice | z empty | work b-a | second launch c-a | c-b | start a-(b-a) |
|---|---|---|---|---|---|---|---|---|---|
| self step | selfsplit_member_vv_wide | 315.7 | 614.4 | 632.8 | 6.2 | 298.7 | 317.1 | 18.4 | 17.0 |
| self walk | selfsplit_walk_vv_wide | 7.3 | 7.0 | 10.2 | 7.6 | -0.3 | 2.9 | 3.2 | 7.6 (pass two repeats no work) |
| self pairs | selfsplit_pairs_vv_wide | 51.2 | 92.4 | 97.4 | 6.8 | 41.2 | 46.2 | 5.0 | 10.0 |
| self members' hits | selfsplit_member_vv_wide | 67.0 | 109.7 | 112.6 | 6.4 | 42.7 | 45.6 | 2.9 | 24.3 |
| fleet owners' parts | split_fleetplan_wide | 47.8 | 81.9 | 86.0 | 9.8 | 34.1 | 38.2 | 4.1 | 13.7 |
| fleet triangles, points | split_fleetfront_wide | 12.3 | 19.5 | 22.1 | 8.0 | 7.2 | 9.8 | 2.6 | 5.1 (pass two repeats no work) |
| fleet grids | split_tests_wide | 21.0 | 32.1 | 36.3 | 7.2 | 11.1 | 15.3 | 4.2 | 9.9 |
| fleet listed prefix | split_fleetplan_wide | 8.8 | 11.1 | 12.9 | 8.6 | 2.3 | 4.1 | 1.8 | 6.5 (pass two repeats no work) |
| fleet walk | split_tests_wide | 4.9 | 7.2 | 9.5 | 6.0 | 2.3 | 4.6 | 2.3 | 2.6 (pass two repeats no work) |
| fleet pairs' prefix | split_fleetplan_wide | 6.9 | 9.9 | 10.8 | 7.2 | 3.0 | 3.9 | 0.9 | 3.9 (pass two repeats no work) |
| fleet pairs | split_tests_wide | 5.0 | 6.8 | 9.4 | 6.1 | 1.8 | 4.4 | 2.6 | 3.2 (pass two repeats no work) |
| fleet throttles | split_fleetpost_wide | 10.2 | 14.8 | 17.2 | 7.7 | 4.6 | 7.0 | 2.4 | 5.6 (pass two repeats no work) |
| split levels | split_grouplevels_wide | 26.6 | 33.5 | 36.9 | 6.5 | 6.9 | 10.3 | 3.4 | 19.7 (pass two repeats no work) |

sum a 585 µs; every launch's start-up (min(a, z)) 91 µs (16 %); first touch where measurable (a - (b - a) - z) 38 µs (7 %); c - b over working launches 41 µs

#### clash8, substep 17 (µs, in sequence)

| dispatch | module | a as is | b work twice | c launched twice | z empty | work b-a | second launch c-a | c-b | start a-(b-a) |
|---|---|---|---|---|---|---|---|---|---|
| self step | selfsplit_member_vv_wide | 290.5 | 571.0 | 579.1 | 8.0 | 280.5 | 288.6 | 8.1 | 10.0 |
| self walk | selfsplit_walk_vv_wide | 6.4 | 8.0 | 10.2 | 6.8 | 1.6 | 3.8 | 2.2 | 4.8 (pass two repeats no work) |
| self pairs | selfsplit_pairs_vv_wide | 40.6 | 69.7 | 75.8 | 8.0 | 29.1 | 35.2 | 6.1 | 11.5 |
| self members' hits | selfsplit_member_vv_wide | 63.5 | 96.3 | 100.3 | 6.1 | 32.8 | 36.8 | 4.0 | 30.7 |
| self solo hits | selfsplit_rest_vv_wide | 7.8 | 8.9 | 10.9 | 7.3 | 1.1 | 3.1 | 2.0 | 6.7 (pass two repeats no work) |
| explicit_surface_prep_args | explicit_surface_prep_args | 35.0 | 35.7 | 57.0 | 2.0 | 0.7 | 22.0 | 21.3 | 34.3 (pass two repeats no work) |
| explicit_surface_cull_x | explicit_surface_cull_x | 8.2 | 9.8 | 12.1 | 7.7 | 1.6 | 3.9 | 2.3 | 6.6 (pass two repeats no work) |
| explicit_surface_plan | explicit_surface_plan | 6.1 | 5.2 | 7.6 | 2.0 | -0.9 | 1.5 | 2.4 | 7.0 (pass two repeats no work) |
| explicit_surface_find_tri_x | explicit_surface_find_tri_x | 85.2 | 160.8 | 162.2 | 5.2 | 75.6 | 77.0 | 1.4 | 9.6 |
| explicit_surface_find_seg_x | explicit_surface_find_seg_x | 52.3 | 88.1 | 92.2 | 6.1 | 35.8 | 39.9 | 4.1 | 16.5 |
| explicit_surface_find_point_x | explicit_surface_find_point_x | 9.1 | 12.3 | 15.9 | 7.3 | 3.2 | 6.8 | 3.6 | 5.9 (pass two repeats no work) |
| explicit_surface_find_pair_x | explicit_surface_find_pair_x | 6.4 | 7.5 | 9.3 | 6.1 | 1.1 | 2.9 | 1.8 | 5.3 (pass two repeats no work) |
| explicit_surface_apply_tri_x | explicit_surface_apply_tri_x | 78.2 | 149.1 | 151.6 | 6.1 | 70.9 | 73.4 | 2.5 | 7.3 |
| explicit_surface_apply_seg_x | explicit_surface_apply_seg_x | 53.4 | 94.3 | 96.5 | 6.1 | 40.9 | 43.1 | 2.2 | 12.5 |
| explicit_surface_apply_point_x | explicit_surface_apply_point_x | 8.2 | 9.4 | 12.6 | 6.7 | 1.2 | 4.4 | 3.2 | 7.0 (pass two repeats no work) |
| explicit_surface_apply_pair_x | explicit_surface_apply_pair_x | 6.3 | 8.2 | 9.7 | 6.2 | 1.9 | 3.4 | 1.5 | 4.4 (pass two repeats no work) |
| fleet owners' parts | split_fleetplan_wide | 30.5 | 45.1 | 49.0 | 10.0 | 14.6 | 18.5 | 3.9 | 15.9 |
| fleet triangles, points | split_fleetfront_wide | 13.2 | 18.4 | 20.6 | 8.2 | 5.2 | 7.4 | 2.2 | 8.0 (pass two repeats no work) |
| fleet grids | split_tests_wide | 59.6 | 105.6 | 111.3 | 6.4 | 46.0 | 51.7 | 5.7 | 13.6 |
| fleet listed prefix | split_fleetplan_wide | 9.6 | 11.8 | 14.1 | 8.9 | 2.2 | 4.5 | 2.3 | 7.4 (pass two repeats no work) |
| fleet walk | split_tests_wide | 6.1 | 7.7 | 9.0 | 6.1 | 1.6 | 2.9 | 1.3 | 4.5 (pass two repeats no work) |
| fleet pairs' prefix | split_fleetplan_wide | 7.3 | 10.2 | 11.0 | 8.1 | 2.9 | 3.7 | 0.8 | 4.4 (pass two repeats no work) |
| fleet pairs | split_tests_wide | 5.9 | 6.5 | 9.3 | 6.1 | 0.6 | 3.4 | 2.8 | 5.3 (pass two repeats no work) |
| fleet throttles | split_fleetpost_wide | 10.2 | 13.8 | 16.3 | 8.2 | 3.6 | 6.1 | 2.5 | 6.6 (pass two repeats no work) |
| split levels | split_grouplevels_wide | 138.6 | 144.1 | 147.5 | 6.6 | 5.5 | 8.9 | 3.4 | 133.1 (pass two repeats no work) |

sum a 1038 µs; every launch's start-up (min(a, z)) 165 µs (16 %); first touch where measurable (a - (b - a) - z) 66 µs (6 %); c - b over working launches 67 µs

#### pile32, substep 17 (µs, in sequence)

| dispatch | module | a as is | b work twice | c launched twice | z empty | work b-a | second launch c-a | c-b | start a-(b-a) |
|---|---|---|---|---|---|---|---|---|---|
| self step | selfsplit_member_vv_wide | 634.8 | 1266.3 | 1296.3 | 6.1 | 631.5 | 661.5 | 30.0 | 3.3 |
| self walk | selfsplit_walk_vv_wide | 163.6 | 316.7 | 322.6 | 6.4 | 153.1 | 159.0 | 5.9 | 10.5 |
| self pairs | selfsplit_pairs_vv_wide | 178.2 | 356.4 | 351.8 | 8.1 | 178.2 | 173.6 | -4.6 | 0.0 |
| self members' hits | selfsplit_member_vv_wide | 79.8 | 127.1 | 132.6 | 6.7 | 47.3 | 52.8 | 5.5 | 32.5 |
| fleet owners' parts | split_fleetplan_wide | 59.4 | 104.5 | 109.4 | 9.9 | 45.1 | 50.0 | 4.9 | 14.3 |
| fleet triangles, points | split_fleetfront_wide | 51.2 | 84.5 | 90.5 | 7.5 | 33.3 | 39.3 | 6.0 | 17.9 |
| fleet grids | split_tests_wide | 14.5 | 21.4 | 24.6 | 6.1 | 6.9 | 10.1 | 3.2 | 7.6 |
| fleet listed prefix | split_fleetplan_wide | 17.4 | 28.7 | 30.8 | 9.0 | 11.3 | 13.4 | 2.1 | 6.1 |
| fleet walk | split_tests_wide | 428.3 | 891.1 | 886.8 | 6.1 | 462.8 | 458.5 | -4.3 | -34.5 |
| fleet pairs' prefix | split_fleetplan_wide | 19.4 | 34.6 | 37.1 | 7.2 | 15.2 | 17.7 | 2.5 | 4.2 |
| fleet pairs | split_tests_wide | 29.4 | 53.3 | 57.5 | 6.0 | 23.9 | 28.1 | 4.2 | 5.5 |
| fleet throttles | split_fleetpost_wide | 13.1 | 16.9 | 20.6 | 7.6 | 3.8 | 7.5 | 3.7 | 9.3 (pass two repeats no work) |
| split levels | split_grouplevels_wide | 596.3 | 630.1 | 631.3 | 6.6 | 33.8 | 35.0 | 1.2 | 562.5 (pass two repeats no work) |

sum a 2285 µs; every launch's start-up (min(a, z)) 93 µs (4 %); first touch where measurable (a - (b - a) - z) 46 µs (2 %); c - b over working launches 60 µs

#### mountain20_t7, substep 17 (µs, in sequence)

| dispatch | module | a as is | b work twice | c launched twice | z empty | work b-a | second launch c-a | c-b | start a-(b-a) |
|---|---|---|---|---|---|---|---|---|---|
| self step | selfsplit_member_vv_wide | 409.1 | 821.2 | 831.6 | 7.1 | 412.1 | 422.5 | 10.4 | -3.0 |
| self walk | selfsplit_walk_vv_wide | 6.8 | 8.3 | 10.6 | 8.2 | 1.5 | 3.8 | 2.3 | 5.3 (pass two repeats no work) |
| self pairs | selfsplit_pairs_vv_wide | 111.9 | 207.8 | 219.2 | 8.3 | 95.9 | 107.3 | 11.4 | 16.0 |
| self members' hits | selfsplit_member_vv_wide | 59.7 | 92.2 | 96.1 | 7.7 | 32.5 | 36.4 | 3.9 | 27.2 |
| self solo hits | selfsplit_rest_vv_wide | 8.2 | 9.7 | 12.3 | 7.5 | 1.5 | 4.1 | 2.6 | 6.7 (pass two repeats no work) |
| explicit_surface_prep_args | explicit_surface_prep_args | 59.4 | 60.4 | 102.4 | 2.4 | 1.0 | 43.0 | 42.0 | 58.4 (pass two repeats no work) |
| explicit_surface_cull_x | explicit_surface_cull_x | 97.3 | 174.6 | 189.8 | 8.2 | 77.3 | 92.5 | 15.2 | 20.0 |
| explicit_surface_plan | explicit_surface_plan | 10.4 | 10.3 | 14.0 | 2.0 | -0.1 | 3.6 | 3.7 | 10.5 (pass two repeats no work) |
| explicit_surface_find_tri_x | explicit_surface_find_tri_x | 28.7 | 43.5 | 47.1 | 7.6 | 14.8 | 18.4 | 3.6 | 13.9 |
| explicit_surface_find_seg_x | explicit_surface_find_seg_x | 38.9 | 67.6 | 78.1 | 7.0 | 28.7 | 39.2 | 10.5 | 10.2 |
| explicit_surface_find_point_x | explicit_surface_find_point_x | 12.3 | 13.9 | 16.7 | 8.2 | 1.6 | 4.4 | 2.8 | 10.7 (pass two repeats no work) |
| explicit_surface_find_pair_x | explicit_surface_find_pair_x | 55.1 | 110.7 | 105.1 | 6.8 | 55.6 | 50.0 | -5.6 | -0.5 |
| explicit_surface_apply_tri_x | explicit_surface_apply_tri_x | 15.7 | 18.4 | 22.4 | 7.5 | 2.7 | 6.7 | 4.0 | 13.0 (pass two repeats no work) |
| explicit_surface_apply_seg_x | explicit_surface_apply_seg_x | 14.4 | 19.4 | 23.8 | 6.6 | 5.0 | 9.4 | 4.4 | 9.4 (pass two repeats no work) |
| explicit_surface_apply_point_x | explicit_surface_apply_point_x | 8.3 | 10.0 | 13.3 | 7.9 | 1.7 | 5.0 | 3.3 | 6.6 (pass two repeats no work) |
| explicit_surface_apply_pair_x | explicit_surface_apply_pair_x | 21.9 | 32.0 | 34.8 | 6.8 | 10.1 | 12.9 | 2.8 | 11.8 |
| fleet owners' parts | split_fleetplan_wide | 76.7 | 141.3 | 143.5 | 10.9 | 64.6 | 66.8 | 2.2 | 12.1 |
| fleet triangles, points | split_fleetfront_wide | 87.8 | 153.6 | 169.1 | 8.6 | 65.8 | 81.3 | 15.5 | 22.0 |
| fleet grids | split_tests_wide | 29.5 | 49.2 | 51.6 | 7.4 | 19.7 | 22.1 | 2.4 | 9.8 |
| fleet listed prefix | split_fleetplan_wide | 16.4 | 24.4 | 26.6 | 10.2 | 8.0 | 10.2 | 2.2 | 8.4 (pass two repeats no work) |
| fleet walk | split_tests_wide | 315.7 | 632.8 | 638.0 | 8.1 | 317.1 | 322.3 | 5.2 | -1.4 |
| fleet pairs' prefix | split_fleetplan_wide | 17.7 | 26.6 | 29.3 | 8.2 | 8.9 | 11.6 | 2.7 | 8.8 |
| fleet pairs | split_tests_wide | 28.4 | 46.2 | 49.2 | 6.7 | 17.8 | 20.8 | 3.0 | 10.6 |
| fleet throttles | split_fleetpost_wide | 13.7 | 17.0 | 20.5 | 8.4 | 3.3 | 6.8 | 3.5 | 10.4 (pass two repeats no work) |
| split levels | split_grouplevels_wide | 181.2 | 190.5 | 194.6 | 7.6 | 9.3 | 13.4 | 4.1 | 171.9 (pass two repeats no work) |

sum a 1725 µs; every launch's start-up (min(a, z)) 184 µs (11 %); first touch where measurable (a - (b - a) - z) 75 µs (4 %); c - b over working launches 150 µs

Per-launch-kind time-only frame variants (`run.sh --cuda twice:KIND` / `reps2:KIND`, every substep,
pile8, ms a frame, on / off): own step 35.41 / 22.19 and 35.03 / 22.16; members' hits 25.00 / 22.27 and
24.81 / 22.12; self pairs 24.90 / 22.11 and 24.79 / 22.11; owners' parts 25.83 / 22.19 and 26.01 /
22.35 (both **bit for bit**: the owners' parts are idempotent); grids 22.59 / 22.07 and 22.60 / 22.13
(bit for bit); levels 22.98 / 22.15 and 22.84 / 22.10. Twice and reps2 agree within 0.2 ms a frame for
every kind: on a whole frame, a second launch costs what a second pass costs plus 0-6 µs. (These
include downstream effects where results differ, e.g. doubled hits; the in-sequence table above does
not.) The reps patch itself costs about 2 % (pile8's off halves 22.1-22.4 against 21.7-21.8).

**What the fixed part is made of** (CUDA):
- **Launch scheduling**: c - b, 1-6 µs a working launch on a busy GPU (the second launch's start when
  the first has primed everything).
- **The indirect entry's start and its counts' read**: z - (c - b), about 3-6 µs. CUDA has no
  indirect dispatch: each indirect launch starts as many blocks as the GPU keeps resident (the
  `_gs` entry), each reads the three count words and walks its share. Timed alone, the grid-stride
  entry costs 4-19 µs more than the plain entry at the exact grid (census columns alone and exact,
  pile8: own step 322 / 303, members' hits 106 / 88, triangles and points 38 / 19, throttles 37 / 21,
  levels 54 / 35). WebGPU's `dispatchWorkgroupsIndirect` has no such grid: this part is CUDA's.
- **First touch**: a - (b - a) - z, 0-24 µs where measurable (the members' hits 18, the own step 11,
  the owners' parts 4; pile8's sum 38 µs a substep, 7 %): the first pass reads lines another launch
  wrote; the second pass finds them in L2.
- **Argument and record loads**: inside the repeated body (b - a), not separable here. The counters
  say what the bodies are bound by: on pile8 (Nsight Compute, a frame, clocks unlocked) every kernel
  runs at 1-7 % of the SMs' throughput (self pairs and walk 21-22 %), 1-14 % of DRAM bandwidth, with
  74-98 % L2 hit rates and 47-73 % achieved occupancy of the SMs it uses: neither compute nor memory
  bandwidth, i.e. latency (dependent loads in few warps). The own step runs 8 workgroups (one a car)
  on a 40-SM T4; the owners' parts and the levels one workgroup.

| row | a summed over substep 17 (µs) | start-up z of every launch | first touch | fixed share |
|---|---|---|---|---|
| pile8 | 585 | 91 | 38 | 16 % + 7 % |
| headon | 558 | 87 | 34 | 16 % + 6 % |
| clash8 | 1038 | 165 | 66 | 16 % + 6 % |
| mountain20_t7 | 1725 | 184 | 75 | 11 % + 4 % |
| pile32 | 2285 | 93 | 46 | 4 % + 2 % |

So a working dispatch's fixed part in sequence is 6-10 µs plus 0-24 µs of first touch, not 15-25 µs
of start-up; across a substep it is 4-16 % (plus 2-7 % first touch), and it sits on the chain: only
fewer launches along the chain (dependent dispatches merged, which needs a grid-wide barrier or one
workgroup doing both) could remove it, not overlap.


## 5. What it would take in WebGPU: one dispatch a level

WebGPU has no streams, so overlap means one dispatch whose workgroup ranges run different kernels:
the kernels of a level in one module. Predicted first-load compile (Chrome on Metal) by
`tools/build-time/compile_cost.py`'s model, seconds = 2.327e-7 x (inlined statements)^1.7578, the
fused module's statements the sum of its kernels' (each kernel's body is one call site, so no heavy
helper is inlined twice unless two kernels share it). Statements from the WGSL of a sibling
worktree's store of today (`sweet-proskuriakova-ce9ffa`, kernel store e89b89df, built 18:51; it lacks
this branch's fleet_once/fleet_plan edits from `claude/levels-one-pass`, which the levels-one-pass
commit says leave grouplevels at 8.5-8.7 s); the `_wide` variants the rows run.

| level (as the census found it) | kernels | statements | predicted s | under the 10 s cap? |
|---|---|---|---|---|
| own step | selfsplit_member_vv | 28,000 | 15.3 | already over (allowlisted); nothing to fuse with |
| self walk / self pairs | walk_vv / pairs_vv (in a chain; one each) | 1,047 / 804 | 0.0 | yes, but nothing at their level to fuse |
| members' hits | the member module again on CUDA; rest_vv (6,253, 1.1 s) on a host that splits it | | | nothing at its level |
| fleet owners' parts | fleetplan | 4,140 | 0.5 | nothing at its level |
| **triangles and points + grids** | fleetfront + tests | 14,832 | **5.0** | **yes, as is** |
| pile32: grids + listed prefix | tests + fleetplan | 18,373 | 7.3 | yes, as is |
| walk, pairs' prefix, pairs, throttles | tests, fleetplan, tests, fleetpost | | | chain: one each |
| levels | grouplevels | 21,992 | 10.0 | at the cap; nothing to fuse with |
| surface: the four finds (if independent) | find_tri/seg/point/pair_x | 30,153 | 17.4 | no; two at a time fit (tri + point 12,929: 3.9 s) |
| surface: the four applies | apply_* | 31,206 | 18.5 | no, and they write the same accumulators (waw): not a level |

Dispatches a substep before and after (fusing only what the graph allows in every substep, i.e. the
pairs that are independent in all states measured): pile8 13 -> 12, pile32 13 -> 11 (the grids with
the triangles, or with the listed prefix), headon 13 -> 12, clash8 and mountain20_t7 25 -> 22-23 (the
surface finds in pairs). Chrome's decode cost scales with the dispatch count (first-load-peaks.md:
about 3.3 µs of GPU-process decode a command, 1,200 commands a World step at 8 cars), so the fusion
would cut about 8 % of the commands, about 0.4 ms of decode wall time a frame at 8 cars; decode is
wall time outside the GPU's, so it does not change the step's GPU ms the target is judged by. The
empty launches cannot be fused away statically: they are empty because the kept list reused its
pairs in that substep, and the schedule cannot know that without a readback (hoisted-detection.md
§8.1, task 2).

## 6. What was not run, and why

Logs (gitignored, in the worktree that ran them, `agent-adcf7b61b535322bd`): `engine/out/substep-stages/`
(`streams_all.log` the census and streams of six rows, `streams_*.log` the variants, `seqvar.log` the
in-sequence variants, `fixed_*.log` the frame variants, `counters_pile8.log`, `profile_today.log`,
`census_drive.log`); the commands are in `tools/substep-stages/runs.sh.txt`.


- Chrome and the Mac: not run (the brief: timing on Modal; the verdict stopped before any design).
  Column (iii) is an estimate: CUDA's measured overlap bound applied to Chrome's medians, which it
  cannot exceed by construction (Chrome has no streams; a fused level is at best what streams give).
- The census windows: substeps 0-1, 16-17 and 33-34 of the first frame from each fixture (all 34 for
  headon's and every other one for clash8's streams run). A dependency that appears only in other
  states is not in the tables; the streams runs' bit-for-bit checks are what make (ii) valid.
- Not run: `compile_cost.py` on this branch's own WGSL (no local build: about 4 GB of disk free; the
table in §5 uses a sibling worktree's store of today), Chrome module validation of any fused module
(none was built), `explicit-wgsl-check.mjs`, and the CUDA census of pile32 and the mountain over
more than three windows (their copies are 75-130 MB a state; each window took 1-2 minutes).
- drive's first streams run (§3's last line) predates the wide list as a substep mark; its rerun
  with the mark is in §2.1.
- Nothing here changes a kernel or a default: the measurement code is host code in engine-cuda
  (`src/explicit/stages.rs`) reached only from `explicit_replay`'s `RUBBLE_STAGES_*` variables and
  its `streams`, `twice:KIND`, `reps2:KIND` switches; `tools/substep-stages/reps.diff` is a patch,
  not applied. The frame's launch loop moved from explicit.rs to stages.rs unchanged (explicit.rs
  1092 -> 1032 lines; every row of the matrix runs bit for bit through it, the streams switch's
  off halves).
