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
