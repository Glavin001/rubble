# Performance burn-down: what the profile says to fix, in order

Written 2026-12-02 from the Nsight profile of 13 scenario rows (`out/modal-profile/matrix-1202`,
tree 1ade04f51) and the Chrome peak gate on PR #176. This is the work list for agents: take the
top open item, follow "How to work an item", update the status table when it lands.

**Target:** the peak physics step is at most 8 ms in WebGPU in Chrome (M3 Max), 60 steps/s,
34 vehicle substeps a step at 2 kHz, self-collision on. Beyond the target, the aim is the
floor: the least GPU time the best known lossless algorithm needs.

## 1. Where we stand (Chrome, GPU ms per step, peak)

| Row (`peak-gate.sh` name) | Peak | Over 8 ms by | Limited by |
|---|---|---|---|
| Ring 110k + generated sedan, bricks asleep (`ring-gen-sleep`) | 6.7–8.4 | 0–5 % | car 4.8–5.8 + rigid ~3 at the wedge |
| Ring 110k + ETK (`ring-etk-sleep`) | 7.4–7.7 (two runs) | 0 % | same, plus `cpl_plan` up to 0.7 |
| Ring 110k, every brick awake (`ring-sedan`, `sleep=0`) | 17.3 | 2.2× | rigid step |
| Lab, 8/20/32 cars (`lab8-gen`, `lab20-gen`, `lab32-gen`) | 18–58 | 2–7× | split-group frame |
| Derby, 8/32 cars (`derby8-gen`, `derby32-gen`) | 18–58 | 2–7× | split-group frame |

(Ranges are the runs' peaks. The ring rows include the coupling records (2026-12-02): in
Chrome they are within run-to-run spread of the runs before them, generated sedan 6.9–8.2,
ETK 7.1–9.6. The other rows were measured before the records.)

## 2. What the profile says

1. **No kernel is compute-bound.** Nsight Compute marks every kernel on every row as
   limited by latency. Memory bandwidth limits nothing. So the gains are in fewer launches,
   fewer barriers, shorter dependent-load chains and more warps in flight; faster arithmetic
   buys nothing.
2. **Cars in contact are the largest gap** (2–7× over). The split-group frame is 83–95 % of
   those rows, in three kernels:

   | Row | launches | `split_member` | `split_group` | `split_tests` |
   |---|---|---|---|---|
   | headon / side (2 cars) | 446 | 53 % | 29 % | 7 % |
   | pile8 | 446 | 60 % | 4 % | 8 % |
   | pile8_s (surface on) | 854 | 24 % | 31 % | 15 % |
   | mountain20_t7 | 854 | 21 % | 18 % | 21 % |
   | derby20_t5 | 854 | 23 % | 27 % | 14 % |
   | pile32 | 446 | 20 % | 50 % | 16 % |

3. **A lone car is launch-bound.** 279 launches a frame, each filling 0.02–0.09 of one wave
   of the GPU; the GPU is idle 10–15 % of the frame between them. Self-collision is 36–45 %
   of kernel time, the kept-list pass (`wide_list`) alone 21–27 %.
4. **Surface contact is one kernel.** `surface_find` is 24–43 % of the frame (bricks_s,
   apart8) at 15–17 % occupancy (149 registers), in 136 launches a frame.
5. **One barrier shows up everywhere.** `sync()` (`explicit_beams.slang`, the
   `DeviceMemoryBarrierWithGroupSync` line) holds 20–33 % of the samples of `split_member`
   and `wide_list`, 71 % of `wide_aux`, 13–14 % of `split_group`/`split_tests` at 32 cars.
6. **Every split kernel runs at half occupancy on CUDA**: 121–128 registers a thread, 50 %
   theoretical occupancy. This is a CUDA fact; check Metal and Chrome before counting it.

The profile's milliseconds were taken under tracing with unlocked clocks. Use its shares;
take times from the timed A/B and the Chrome gate.

## 3. Work list, highest return first

Status: `open`, `in progress (who)`, `done (commit, Chrome before → after)`, `rejected (why)`.

| # | Item | Rows it moves | Evidence | Status |
|---|---|---|---|---|
| A1 | `split_member`: fewer or cheaper barriers | every contact row | 20–31 % of its samples on the barrier line; it is 52–60 % of 2–8 car rows | done for the barrier instruction (af4f497c8: `sync()` one barrier, 29 rows bit for bit, −0.0 to −1.0 % CUDA; Chrome not measured); the rest rejected: the samples are warps waiting on uneven phases, not barrier cost (notes) |
| A2 | `split_group` step: the dependent-load chain | pile32, derby, lab | four adjacent lines of the step hold 90 % of its samples (long scoreboard, instruction-cache miss); 50 % of pile32 | open, re-scoped: those lines were the first launch's (profiler fixed, a3684fbc0); the step's longest launch is 71–82 % barrier, a few lanes' serial chains (notes) |
| A3 | Split kernels below 128 registers (occupancy 50 → 75 %+) | every contact row, CUDA first | all three at 121–128 registers | rejected on CUDA: 128 is the cap 512-thread blocks force, a second block a multiprocessor needs ≤ 64, and the grid is 40 blocks on the T4's 40 (notes) |
| A4 | `split_tests`: its barrier and `fleet` scan | 20–32 car rows | 14–21 % of those rows; 102 launches a frame | open |
| B1 | Lone car: fewer launches a frame | drive, wall, rocks, ring + car | 279 launches, 0.02–0.09 waves each, GPU idle 10–15 % | open |
| B2 | `wide_list` and `wide_aux`: the barrier | lone car, bricks_s | 33 % and 71 % of their samples on the barrier line | rejected with A1: drive −0.0 %, bricks_s −0.2 % from halving the barriers; `wide_aux` is a few lanes' serial work with the rest idle at the barrier |
| C1 | `surface_find`: registers, launches (11 → 7), hot loop | bricks_s, apart*, lab with surface | 24–43 % of the frame, occupancy 17 % | open |
| D1 | `cpl_plan`: replace its quadratic scans with a sort or hash | ring + ETK peak | 0.18 ms cruising, up to 0.7 ms at the peak; cause read from the code, not yet measured | open |
| D2 | Coupling's remaining ~0.9 ms of latency in the node pass | ring + car peak | records took 0.4 of the 1.3 ms; a time-only bound gives 0.76 ms with coupling off | open |
| E1 | Rigid step, every brick awake | ring `sleep=0` | 17.3 ms; tail colours ~0.9 ms, sleep gate 0.7 ms, stable resting rows up to 3 ms (plan items 4, 5) | open |
| F1 | Profile mode: cheaper and wider | all | hot lines only for the top three kernels; 26 min for apart8; `nsys` in the image is old | open |

Notes per item:

- **A1, B2 (barriers), 2026-12-02 result.** `sync()` was `DeviceMemoryBarrierWithGroupSync`
  then `GroupMemoryBarrierWithGroupSync`: CUDA two `__syncthreads()`, WGSL `storageBarrier();
  workgroupBarrier(); workgroupBarrier();`, Metal two `threadgroup_barrier`. Now one
  `AllMemoryBarrierWithGroupSync` (CUDA one `__syncthreads()`, WGSL `storageBarrier();
  workgroupBarrier();`, Metal one `threadgroup_barrier` with device and threadgroup flags):
  lossless by each target's barrier semantics, 29 rows bit for bit on CUDA, −0.0 to −1.0 %.
  That is ablate bit 64's bound on CUDA (there bit 64 is the same single `__syncthreads()`).
  Bit 128 (no barrier) cannot be timed: headon and pile8 fault (illegal address), bricks_s
  diverges and runs +160 %. The barrier line's samples are warps parked while other warps of
  the workgroup finish an uneven phase (`wide_aux`: lane 0 and the wheel lanes work, the
  rest wait), so removing a correct barrier cannot recover them; the gain is in evening the
  phases' work across warps or shortening the serial lanes' chains (A2, B1), not in barriers.
- **A1, B2 (barriers), as first written.** `sync()` is two device-wide barriers by default. The measurement
  switches already exist: ablate bit 64 (one barrier) and 128 (none) bound the gain without
  a correct result. Then find which `sync()` calls only need workgroup visibility of
  group-shared values and which need storage writes visible; remove or merge the ones that
  need neither. Chrome requires barriers in uniform control flow (`gsUniformLanes`), so run
  `softbody-check.mjs`.
- **A2, A3, 2026-12-02 result (branch `claude/split-group-loads`).** Profile mode took each
  kernel's hot lines from its first launch, often a short one; `nsight.py` now takes the
  longest launch in the profiled frame (`HOT_LAUNCH=first` keeps the old pick). On that
  launch, the `split_group` step on pile32 is one workgroup for 1.5–2.7 ms and 71–82 % of
  its samples are the barrier: about 15 levels a step of 1–2 owners each, every level an
  apply phase and three residual phases, and lane 0 looping over the members while the
  others wait. The time is in those serial chains, not in a load chain the other lanes could
  overlap. The dependent load chains found:
  - `beamUpdate`: state, then static record, then nodes (`explicit_beams_centred.slang`,
    `jbeamUpdate`).
  - `centredBeam`: record and list, then slope, then velocities and nodes.
  - `beamSum`: header, then group check, then entries four a pass and a serial tail.

  Time-only bounds (CUDA T4, `ablate=MASK` switch of `explicit_replay`, bit 0x80000000):
  - `beamSum` done twice: headon +14.8 %, pile32 +3.5 %.
  - `vvApplyOrderedIn`'s earlier-hit scan done twice: +0.1 %, +1.1 %. Rejected.

  Built and dropped:
  - `beamUpdate`'s static record loaded with its state. Two-build A/B: headon −0.4 %,
    pile32 +0.3 %, bit for bit. Neutral.
  - `centredBeam`'s end records loaded with the slope. Not timed: local Docker was down.
  - `beamSum`'s tail loaded together, and eight entries a pass. These fail the build
    ratchets: the duplication check fails on 87 kernels (`beamSum` is inlined at 41 sites),
    and the inline budget is exceeded (`wide_centred_nodes` 683 and 857 lines against 656).
    The eight-wide version also pushes two `selfsplit_member_vv` kernels past their
    compile-cost line. `beamSum` needs one call site per kernel before its loads can widen.

  A3: the split kernels run 512-thread blocks, so `fatbin_threads` sets
  `-maxrregcount=128`. A second block on a multiprocessor would need 64 registers, and the
  40-block grid already fills the T4's 40 multiprocessors, so cutting registers buys no
  occupancy on CUDA.
- **Levels' barriers, 2026-12-02 (branch `claude/levels-barriers`): rejected, every bound
  under 2 %.** `fleetLevelsOnceTry` (the default levels pass) spends 31 barriers a substep
  before level 1 (six `splitUniform` broadcasts of three, seven single ones) and 3 a level
  with every hit two-body (4 without). Time-only bounds in one build (`ablate` 2^31 with a
  selector), CUDA T4 (`--env RUBBLE_REPLAY_PERF_SET=268435460`, so the replay runs the
  levels-once pass) and native Metal (M3 Max, `vehicle_lab --ab-split-ablate`, wall ms a
  frame, rounds interleaved):
  - 31 more barriers in the setup: CUDA −0.1 to +0.1 % (headon, pile32, derby20_t2/t5,
    mountain20_t7, clash8); Metal pile32 +0.8 %, derby20_t5 and mountain20_t7 +0.0 to
    +0.3 %. Packing the broadcasts (at most 18 barriers fewer) is under that.
  - 3 more barriers a level: CUDA −0.1 to +0.3 %; Metal pile32, derby20_t5, mountain20_t7,
    headon ±0.3 %. The barriers are not the levels' cost: a level waits on its slowest
    hit's chain. Sharing a barrier between level l's last residual phase and level l+1's
    application is also not lossless: level l+1's owners meet level l's (that is the
    level rule), so their nodes can be the same, and the merge of level l reads the
    residual sums the other lanes wrote in that phase.
  - The residual phases' accumulator loads (`lvResOf`, `lvGuardOf`) done twice: CUDA
    pile32 +1.4 %, derby +0.4 to +0.7 %, others ≤ +0.4 %; Metal pile32 +5 %, derby20_t5
    +1.3 %, mountain20_t7 +1.4 %, pile8 +1.1 %, headon +0.0 %. The only lossless saving
    found there (phase 2 reuses phase 1's `A` words, unchanged between them: 12 of its 24
    loads) is a fraction of that bound.
  - The `l == 1` member loop does not run by default (`flPostOn()`: the throttles are
    updated fleet-wide).
  - Lane 0's member walks in the setup done twice: CUDA pile32 +1.3 %, others ≤ +0.5 %;
    Metal pile32 +4.9 %, pile8 +2.0 %, derby20_t5 +0.8 %, mountain20_t7 +0.9 %. Built on
    `claude/levels-barriers-setup-side` (6b6181e38: the walks over the lanes, the setup
    25 → 5 barriers): bit for bit on Metal (12 rows, kernel A/B, `engine-metal` parity
    passes), pile32 −1.8 %, pile8 −3.5 %, other rows within noise; CUDA two-build not run.
    Shipped after its CUDA two-build passed (below): bit for bit on both backends, slower
    nowhere.
  - **Where the levels kernel's time is (2026-12-02).** Each piece of
    `explicit_beams_split_group_levels` was done twice in one build. The repeat is bit for
    bit: the same loads, or atomic adds of operands times a runtime zero. A selector in the
    second measurement word picks the piece (`ablate` 2^31, A2 = selector). The bound
    selectors are saved, not committed (`out/levels-decomp/bound-selectors-full.patch`
    in the worktree). On Metal the measure is the kernel's own time: GPU timestamps around each
    launch, the metal profile's frame (the second from the saved state), 5 repetitions an
    entry, rounds interleaved, median of 3–4 rounds (`vehicle_lab`, temporary
    `AB_KSPLITS`). On CUDA it is the matrix A/B in one container
    (`--env RUBBLE_REPLAY_PERF_SET=268435460 --env RUBBLE_REPLAY_A2=SEL`), as ms of the
    frame. ms a frame on Metal M3 Max:

    | piece (selector) | pile32 | headon | pile8 | derby20_t5 |
    |---|---:|---:|---:|---:|
    | kernel, the profile's frame | 14.30 | 3.84 | 1.11 | 5.29 |
    | lane 0's member walks (open sum, prefix, top, `longest`) (5) | 0.99 | 0.09 | 0.21 | 0.17 |
    | snapshot, a lane a node (1) | 0.40 | 0.06 | 0.00 | 0.10 |
    | each lane's hit staged (2) | 1.20 | 0.69 | 0.00 | 1.10 |
    | — its address chain alone (26) | 0.00 | 0.01 | – | 0.03 |
    | — `lvTryStage` + owner-frame `vvTriangle` (27) | 0.59 | 0.44 | – | 0.38 |
    | — `vvStagedHit` + world-frame `vvTriangle` (28) | 0.49 | 0.40 | – | 0.41 |
    | — `lvResStage` (29) | 0.00 | 0.17 | – | 0.09 |
    | partner masks (3) | 0.15 | 0.07 | 0.00 | 0.04 |
    | lane 0's level assignment (4) | 0.82 | 0.00 | 0.00 | 0.09 |
    | two-body application, `lvTryAdds` (7) | 1.56 | 0.30 | 0.01 | 0.58 |
    | residual phase 0, `lvResOf` + `resStage` (9) | 1.60 | 0.16 | 0.01 | 0.54 |
    | residual phase 1, `lvGuardOf` + `lvResFinal` (10) | 2.58 | 0.36 | 0.00 | 0.95 |
    | merge, `resMerge` (11) | 0.80 | 0.08 | 0.00 | 0.30 |
    | barriers a level (3 more a level) (12) | 0.42 | 0.06 | 0.00 | 0.07 |
    | two-body counts cleared (13) | 0.00 | 0.05 | 0.02 | 0.04 |
    | setup barriers (31 more, the wall bound above, scaled to ~25) | ~0.23 | ~0.25 | ~0.10 | ~0.10 |
    | fixed launch cost (34 × the frame's shortest launch, 5–7 µs) | 0.23 | 0.18 | 0.21 | 0.22 |
    | the last substep's frame end (`splitGroupEnd`: coupling, sleep, member end; last launch − median) | 0.38 | 0.02 | 0.10 | 0.00 |
    | **sum** | **11.37 (79 %)** | **2.38 (62 %)** | **0.67 (60 %)** | **4.31 (81 %)** |
    | not repeated (rest) | 2.93 | 1.46 | 0.45 | 0.98 |

    Rows 26–29 split row 2 and are not added again. The phases were also repeated after a
    barrier of their own, so a repeat could not overlap the first pass's memory traffic
    (selectors 17, 19, 20, 21, 22). They measured the same within 0.3 ms: on Metal,
    overlap does not hide the residual phases' cost. The rest is the work no selector
    repeats: the gather's atomic counter, the level init and inverse-map loops, `notTwo`,
    the ordered-application loop's skip, `flOwnerEnd` / `flArgsZero`, `splitAwake`, the
    fused last merge, and with no hits (pile8, most of headon's substeps) the second open
    walk in `fleetLevelsAny`. The rest also holds what a warm repeat does not pay: each
    pass's first touch of a hit's nodes.

    Levels and hits, from `AB_LEVELS=4` (each frame's last pass, all groups):
    - headon: 2 levels, 1 owner and 1–3 hits each, then 0.
    - pile32: 12–15 levels of 1–2 owners and 2–48 hits.
    - pile8: none at t 8.
    - derby20_t5: 5 levels, owners 5, 3, 3, 2, 1, hits 5–23 a level.

    So headon pays ~113 µs a substep for one or two levels of a few hits. That is the
    setup's serial chain and the launch, not the levels.

    CUDA T4, the same selectors, % of the matrix frame (pile32 73.5 ms, headon 14.5 ms). In
    Nsight, the levels kernel is 26.4 ms of pile32's profiled frame (27.8 %) and 9.1 ms of
    headon's (22.1 %). Its last substep is 1.0 ms against ~0.57 ms for the others (frame
    end), and its top stall is the barrier.
    - Staging is the large piece on CUDA:
      - each hit's staging (2): pile32 +8.6 %, headon +2.2 %;
      - the same with the repeat made dependent on the first pass (22): +8.2 %, +2.2 %;
      - its address chain alone (26): +0.5 %, +0.1 %.
    - Residual phase 1 (10): +3.3 %, +0.6 %. With its own barrier (20): +3.4 %, +0.7 %.
    - Two-body application (7): +2.3 %, +0.6 %. With its own barrier (17): +2.4 %, +0.5 %.
    - Everything else is under 2 %:
      - residual phase 0: 9 is +1.4 %, 19 is +1.3 %;
      - snapshot (1): +1.3 %;
      - level assignment (4): +1.1 %;
      - lane-0 walks (5): +0.7 %;
      - partner masks (3): +0.6 %;
      - merge (11): +0.3 %;
      - per-level barriers (12): +0.3 %;
      - end clear (13): +0.1 %.
    - On pile32 the CUDA rows sum to about 14.5 ms, about three quarters of the kernel's
      ~20 ms in a steady frame.

    Where a lossless change could matter, each with its bound:
    1. The hit staging. Bound: the whole piece, CUDA pile32 8.6 %, Metal 3–4.5 % of the
       frame on pile32, headon and derby.
       - It is not the address chain (bound 26: ≤ 0.5 %). Handing the snapshot pass's
         `tn` / `h` to the staging lane would save at most that.
       - It is the hit's geometry, worked out twice: `vvTriangle` and the hit test once in
         the owner's frame for `lvTryStage`, once in the World's for `vvStagedHit`.
         About half each on Metal (27, 28).
       - Doing it once would change the floats: the two frames round differently, and each
         path's results are defined in its own frame. So it is not bit for bit and was not
         built.
       - What would be lossless is keeping the staged values out of local memory on CUDA.
         `LvRes`, `LatKept` and `LvApp` live through the whole level loop, and the doubled
         staging's 6 ms there is out of proportion to Metal's 1.2 ms. This needs a register
         and spill read of that kernel before anyone builds it. The bound above is its
         ceiling.
    2. Residual phase 1. Bound: CUDA pile32 3.4 %; Metal pile32 6.6 %, derby 3 % of the
       frame.
       - The only lossless saving found: `lvGuardOf` reloads the `A` accumulators that
         `lvResOf` read in phase 0. They cannot change in between: the apply and merge
         write `A`, phase 0 writes `B`, phase 1 writes `D`.
       - That half of the guard's 24 atomic loads, done twice (25), costs Metal pile32
         +0.58 ms (1.5 % of the frame), derby +0.32 ms (1.0 %), headon +0.09 ms (0.6 %).
         CUDA: pile32 +0.5 %, derby +0.3 %, headon +0.2 %. Under 2 % on both, so not
         built.

    No kernel change: nothing lossless clears 2 %.
  - **The setup side commit on CUDA (2026-12-02).** `claude/levels-barriers-setup-side`
    (6b6181e38) against origin/main, 29 rows, two builds, with 0x…c5: 29/29 bit for bit,
    no row slower (largest +0.2 %, within its noise). pile32 −0.7 %, side −1.2 %,
    mountain20_t7 −0.8 %, pile8 −0.6 %, headon −0.5 %, the rest −0.4 to +0.2 %. With
    Metal's kernel A/B (pile32 −1.8 %, pile8 −3.5 %), it is bit for bit on both backends
    and slower nowhere.
  - **The levels with no hit (2026-12-02, branch `claude/levels-empty`): shipped, on by
    default.** The levels kernel ran its whole pass every substep, hit or not.
    - The bound. Metal profile (`run.sh --metal-profile`, each launch timed in its own pass,
      7 repetitions, median a launch), the whole pass (`levelsfull`) against the early end
      (`levelsempty`). Launches that got much cheaper are the substeps with no hit:

      | row | substeps with no hit | a launch with no hit, whole / early end | levels kernel a frame, whole / early end | saving (% of the profiled frame) |
      |---|---:|---:|---:|---:|
      | lab8_t2 | 30 / 34 | 21.1 / 12.4 µs | 0.82 / 0.52 ms | 0.30 ms (3.0 %) |
      | pile8 | 31 / 34 | 21.2 / 12.4 µs | 0.83 / 0.52 ms | 0.30 ms (2.1 %) |
      | lab8_t16, headon, clash8, pile32 | 0 / 34 | – | unchanged | 0 |
      | derby20_t5 | ≤ 1 / 34 | – | – | ~0 |

      headon has hits in every substep of its frame (1–3 a level), so its ~113 µs a
      substep is the setup's chain with hits, not a pass with none. The last substep of a
      frame costs ~110 µs with or without hits: the frame's end (`splitGroupEnd`), which
      stays. The 1.1 ms a frame quoted for lab8_t2 and pile8 includes it and the fixed
      launch cost (5–7 µs a launch).
    - Mechanism (A), an early end in the kernel. `fleetLevelsOnceTry`'s setup already
      makes lane 0's uniform word (`gsUniformLanes`, bit 8: an owner with hits) after its
      third barrier. When it is 0 and the throttles are fleet-wide (`flPostOn`, the
      default), the pass writes each member's level word 0 when an owner is open, runs
      each owner's end (`flOwnerEnd`) and the fleet-wide counts' zero (`flArgsZero`), and
      returns; `splitGroupEnd` follows as before. Chrome's form validates
      (`explicit-wgsl-check.mjs`, modules only, 598 modules): the branch is on a
      workgroup-uniform load and holds no barrier.
    - (B), zero workgroups, was not built: a hit-less group must still run each owner's
      end (its record back to zero for the next substep, its counts for the host), the
      counts' zero and, in the last substep, the frame's end, so sizing the launch to zero
      needs that work moved into another kernel. What (A) leaves is ~12 µs a launch,
      5–7 µs of it the launch itself; the rest (~6 µs × 31 ≈ 0.19 ms, 1.3–1.9 % of
      lab8_t2's and pile8's frames) is under 2 %.
    - Why it is lossless. With no owner with hits, the rest of today's pass writes only:
      workgroup memory; the invocation's privates (`gFl` back to 0, so `gFlOff` is not
      read; `gVvTag` 0); loops over no hit (the snapshot, the application, the residual
      phases, the two-body counts' clear); the level words (kept); the first level's
      throttle loop, which runs only without `flPostOn` (that case keeps the whole pass);
      the owners' ends and the counts' zero (kept). Without an open owner today's pass
      went to `fleetLevelsAny`, which with nothing open runs only the same ends. The level
      words of members without hits are read nowhere else (every reader writes them
      first or reads owners with hits; `contact_levels` filters on hits), but they are
      kept so every state word matches.
    - `LEVELS_FULL_PAD` (bit 21 of the word after the beam order, `carried.rs`) keeps the
      whole pass, for measurement: `--ab-switch levelsempty` (on: the early end) or
      `levelsfull` (its inverse, for the profile modes) on Metal and on CUDA's replay.
    - Metal A/B, `run.sh levelsempty` (one build, from saved states, every state word
      compared), ms a frame on / off: lab8_t2 9.315 / 9.523 (−2.2 %), lab8_t16 17.671 /
      17.659 (+0.1 %), pile8 12.741 / 12.957 (−1.7 %), headon 8.845 / 8.897 (−0.6 %),
      apart8 11.300 / 11.415 (−1.0 %), clash8 18.994 / 18.999 (−0.0 %), derby20_t5
      30.787 / 30.744 (+0.1 %), pile32 34.393 / 34.642 (−0.7 %). Bit for bit in all 8,
      PASS.
    - Tests: engine-webgpu `fleet_contact_gpu`, `levels_once_offsets_gpu`,
      `levels_once_offsets_fast_gpu`, `group_split_gpu`, `explicit_vv_wide_gpu`;
      engine-metal `explicit_parity`, `explicit_drive_parity`: pass. Build ratchets on
      fresh WGSL (`check.py`, `compile_cost.py --check` and `--dup-check`,
      `inline_budget.py`, `fanout.py --check`): pass, no limit raised.
    - CUDA two-build against `claude/levels-barriers` (29 rows, `ENGINE_CUDA_FMAD=0`,
      `--env RUBBLE_REPLAY_PERF_SET=268435460`, fixtures made by this branch; barrier and
      side's `--make-portable` failed, the known tool problem, so theirs are today's from
      another worktree): 29/29 bit for bit, PASS. pile8 −1.5 %, mountain20_t2 −1.3 %,
      side −1.0 %, barrier −0.7 %, clash2 −0.5 %, the rest −0.4 to +0.2 % (pile32 +0.2 %,
      tumble +0.2 %, within noise).
  - **The levels with few hits (2026-12-02, branch `claude/levels-few-hits`): shipped, on
    by default.** The 8-car lab's mid-run plateau (lab8-late.md on `claude/lab-t16`): a
    levels launch costs ~30 µs with no hit and 93–107 µs with 2–7 hits, all between cars 0
    and 6 of the group of eight. The question was what in a substep with hits scales with
    the group (8 cars, 4384 points) rather than with the hits.
    - Decomposition, each piece done twice in one build (time only, bit for bit: the same
      loads, or atomic adds of operands times a runtime zero; selectors as above,
      `ablate` 2^31 + A2, temporary, not committed). Metal M3 Max, the levels kernel's own
      GPU time a frame (the profile's frame, 5 repetitions, median of 3 interleaved
      rounds), ms:

      | piece (selector) | kind | lab8p_t17 | headon | derby20_t5 | pile8 |
      |---|---|---:|---:|---:|---:|
      | levels kernel, the frame | | 3.13 | 3.66 | 5.11 | 0.48 |
      | 5 more setup barriers (14) | group, fixed | +0.00 | +0.06 | +0.01 | +0.05 |
      | setup member walk's loads (5) | group | +0.02 | +0.05 | +0.02 | +0.04 |
      | lane 0's level assignment over the members (4) | group | +0.07 | +0.05 | +0.07 | +0.04 |
      | owners' end loads (6) | group | −0.02 | +0.05 | +0.03 | +0.04 |
      | partner masks, owners with hits (3) | owners | +0.10 | +0.06 | +0.03 | +0.03 |
      | snapshot, a lane a node of a hit (1) | hits | +0.09 | +0.11 | +0.09 | +0.02 |
      | staging, a lane a hit (2) | hits | **+0.65** | **+0.77** | **+1.14** | −0.00 |
      | — owner frame, `lvTryStage` (27) | | +0.31 | +0.40 | +0.46 | |
      | — World frame, `vvStagedHit` (28) | | +0.39 | +0.35 | +0.45 | |
      | — `lvResStage` (29) | | +0.17 | +0.13 | +0.12 | |
      | 3 more barriers a level (12) | levels, fixed | +0.00 | +0.07 | +0.05 | +0.04 |
      | two-body application (7) | hits | +0.23 | +0.30 | +0.61 | +0.04 |
      | residual phase 0 (9) | hits | +0.12 | +0.21 | +0.53 | +0.04 |
      | residual phase 1 (10) | hits | +0.25 | +0.44 | +0.94 | +0.04 |
      | merge (11) | hits | −0.01 | +0.11 | +0.28 | +0.04 |
      | two-body counts cleared (13) | hits | +0.02 | +0.04 | +0.03 | +0.02 |

      (pile8 has hits in 3 of 34 substeps; its rows are noise.)
    - Nothing scales with the group. The pieces that walk every member (the setup's walk,
      lane 0's level assignment, the owners' end) and the fixed barriers are 0.1 ms a frame
      or less each, all of them together ~0.1–0.2 ms. The hit-bearing substep's cost is the
      hits' own chain, and it does not grow with their count: each lane works one hit, so
      a substep with 2 hits pays the latency of one hit's staging, application and residual
      phases, level by level (lab8p_t17.5 has two levels: cars 0 and 6 meet). The largest
      piece is the staging, ~19 µs a substep on lab8p_t17: each hit's geometry worked out
      twice in one lane, in the owner's frame (`lvTryStage`) and then in the World's
      (`vvStagedHit`, then `lvResStage`). Doing it once changes floats (above).
    - Built: the two stagings on two lanes. With the residual phases and at most LANES/2
      hits, lane x stages hit x in the owner's frame and runs its two-body application;
      lane LANES/2 + x stages it in the World's frame and runs its residual phases and
      merge. Same leaf calls on the same words, ordered by the same barriers. Which thread
      makes a call changes no float, and the atomics are integer sums. Bound: the smaller
      half, ≤ 0.31 ms lab8p_t17 (~1.8 % of its 17.5 ms frame), ≤ 0.40 ms headon (~4.5 %),
      ≤ 0.46 ms derby20_t5 (1.5 %). The first build put the World lane at T + x, in the
      same SIMD group as the owner lanes. The halves then ran one after the other in a
      diverged group, and headon was +1.8 % slower. Half a workgroup apart they run side by
      side.
    - `LEVELS_ONE_LANE_PAD` (bit 20 of the word after the beam order) keeps one lane a hit,
      for measurement: `--ab-switch levelstwolanes` (on: two lanes) or `levelsonelane`.
    - Metal A/B, `run.sh levelstwolanes` (one build, saved states, every state word
      compared), on / off ms a frame: lab8p_t17 17.702 / 18.117 (−2.3 %), lab8p_t16_5
      17.931 / 18.546 (−3.3 %), headon 8.822 / 8.919 (−1.1 %), pile8 13.322 / 13.247
      (+0.6 %, within noise), derby20_t5 29.905 / 30.784 (−2.9 %), pile32 32.428 / 33.940
      (−4.5 %), clash8 18.661 / 18.846 (−1.0 %), lab8_t16 17.869 / 18.331 (−2.5 %). Bit for
      bit in all 8, PASS. A second run: lab8p_t17 −2.2 %, lab8p_t16_5 −0.6 %, headon
      −2.5 %, pile8 −0.4 %, derby20_t5 −2.3 %, pile32 −4.1 %, clash8 −0.9 %, lab8_t16
      −2.7 %, bit for bit, PASS.
    - CUDA two-build against `claude/levels-empty` (29 rows, `ENGINE_CUDA_FMAD=0`,
      `--env RUBBLE_REPLAY_PERF_SET=268435460`, the same fixtures): 29/29 bit for bit,
      PASS. pile32 −5.4 %, derby20_t5 −3.3 %, pile8_s −3.1 %, derby20_t2 −2.9 %,
      mountain20_t7 −2.3 %, side −1.7 %, headon, clash2, clash8 and mountain20_t12 −0.9 %;
      the rest −0.5 to +0.2 %.
    - Tests: the same engine-webgpu suites as above, and engine-metal `explicit_parity`,
      `explicit_drive_parity` and `vehicle_parity`: pass. Ratchets on fresh WGSL: pass, no
      limit raised. Chrome's form (modules only): all 598 modules compile.
- **beamSum's loads, 2026-12-02 (branch `claude/beamsum-once`).** The node update's four
  forms summed the incidence entries at four call sites; the sum now runs once above the
  forms' dispatch (`nodeBeams`). The fast path then loads eight entries a pass (indices past
  the node's last entry clamped to it) and adds them in entry order with a select per add:
  the same additions in the same order, a round trip every eight entries instead of every
  four plus one per tail entry. beamSum is smaller as well (111 → 99 inlined statements a
  copy; split_member 24 → 22 copies), so the ratchets pass and come down (87 duplication
  lines, 66 compile-cost lines, each by exactly what it freed). Bound first (CUDA T4,
  `ablate=` switch, the eight-wide loads behind a bit): drive −8.6 %, apart8 −5.3 %, headon
  −4.4 %, pile8 −2.5 %, derby20_t5 −2.0 %, pile32 −1.2 %, bit for bit. Two-build matrix,
  strict floats, base fd747ec69: 29 rows bit for bit, PASS, −0.3 to −10.1 % (single cars
  −6 to −10 %, headon −2.9 %, pile8 −1.0 %, pile32 +0.5 % and clash32 +0.1 % within noise).
  Not built: the hit roles' sites (resAccNow, selfAcc, hitForce, selfSerialResidual, the
  tyre's drvForceNow) stay separate copies; with beamSum smaller no budget needed them.
  The streamed node record (§8.16): its scattered words read twice first (time only)
  cost −0.8 to +2.2 % on the same six rows, so its ceiling is about 2 %.
- **A2.** Re-profile `pile32` and `headon` first: the line numbers in `matrix-1202` are from
  1ade04f51 and the file has moved. Expect a chain of loads where each address depends on
  the last (group header → member → hit record). The fix is to read the chain's ends once
  per phase or to pack what the loop reads into one record.
- **A3.** Values alive through the whole kernel cost registers; re-read bounds and bases at
  each phase's start instead. Judge on wall time, not on the register count.
- **B1.** Options, each to bound first by timing the launches alone
  (`RUBBLE_SPLIT_DISPATCH_TIMING=1`): fuse passes that never run together with work, more
  substeps a launch where no host decision sits between them. Plan item 3 has the list.
- **C1.** Two changes wait on the owner (section 5); the launch count and the register
  count do not.
- **D1.** Measure before building: one fixture at the ETK's peak, `cpl_plan` timed alone,
  candidates and shapes counted.
- **E1.** Design for the stable store goes to the owner first (`docs/large-maps.md` §1c).

## The 8-car lab frame in wall time

2026-12-02, branch `claude/lab8-wall-breakdown` on `claude/wave1-integration` (eec2c5eed). M3 Max,
`vehicle_lab` (wgpu on Metal), fast profile, bit-exact on, generated sedan, surface off,
self-collision on, 34 substeps a frame. Rows `lab8_t2` (cars 7–40 cm apart, no hit),
`lab8p_t17` (the page's own state at t 17) and `lab8_t16`. All 8 cars are one contact group of
4,384 points in every row, so the pair-less wide path never runs. Nothing was built: no lossless
lead in the files this work could change clears 2 %.

### How it was measured

The per-dispatch profile (`--ab-profile`, a timed pass per dispatch, 446 passes) adds 1.5–1.9 ms a
frame and misattributes. Two other ways were tried first and are not valid at this level:
- A dispatch launched twice: most classes append with atomics or advance the kept list's
  counters. A second `fleet_plan` launch keeps the state bit for bit but makes the walk build 10
  times a frame instead of once, so it costs +1.97 ms that is not its own.
- A dispatch skipped: later indirect launches read stale arguments. Skipping `fleet_plan` empties
  every fleet launch after it, and `lab8p_t17` diverges.

What is used instead: **grouped timed passes.** Consecutive launches of one class share one timed
compute pass, and the frame runs in its normal order (a temporary `WB_GROUPS` in the
per-dispatch path, not committed). With 4 classes a substep (138 passes) the timing adds
0.29–0.33 ms (2–3 %). With 9 classes (274 passes) it adds 0.77–0.81 ms, about 3 µs a pass: about
0.10 ms on each class that runs 34 times a frame. Two checks:
- On `lab8_t2`, skipping the whole fleet front (every `explicit fleet …` launch, time only)
  leaves the state bit for bit, because nothing in it hits. It saves 2.57 ms a frame. The grouped
  front measures 2.58.
- Launching the car's own step twice adds 4.85 ms. Its grouped time is 5.23.

Repeat runs agree within 0.05 ms. Wall times are 10 frames from the saved state, with 3–5
interleaved rounds.

### The frame by class (ms a frame, grouped passes; each row includes ~0.10 of pass cost)

| class (launches a frame) | `lab8_t2` | `lab8p_t17` | `lab8_t16` | t2 → t17 |
|---|---:|---:|---:|---:|
| the cars' own step, `self step` (34) | 5.23 | 5.65 | 5.50 | +0.42 |
| `fleet_plan`, "owners' parts" (34, one workgroup) | 1.24 | 1.30 | 1.31 | +0.06 |
| fleet triangles and points, grids (68) | 1.03 | 1.86 | 1.82 | +0.83 |
| fleet listed prefix, walk, pairs' prefix, pairs (136) | 0.09 (1 of 34 non-empty) | 2.87 | 2.87 | +2.78 |
| fleet throttles (34) | 0.21 | 0.22 | 0.22 | +0.01 |
| self-collision walk and pairs (68) | 0.79 | 1.45 | 1.12 | +0.66 |
| self-collision members' rest, "members' hits" (34) | 0.59 | 1.81 | 1.84 | +1.22 |
| split levels (34) | 0.42 | 2.59 | 3.02 | +2.17 |
| frame start, vv plan and bounds (3) | 0.09 | 0.07 | 0.07 | |
| between passes (empty indirect launches) | 0.35 | 0.22 | 0.23 | |
| **timed span** | **10.05** | **18.05** | **17.98** | |
| **frame, untimed (wall)** | **9.28** | **17.24** | **17.19** | **+7.96** |

The classes and the gaps sum to the timed span. The span exceeds the untimed frame by the
timing's 0.8 ms, about 3 µs a pass. After taking that off, about 0.1 ms on `lab8_t2` and 0.2 ms on
`lab8p_t17` are left unexplained.

### Why the late frames cost twice the early ones

- **Detection every substep, +2.8 ms (walk and pairs) and part of the +0.8 (triangles,
  grids).** At t 17, car 2's torn triangles exceed the hoisted list's 15.9 m limit, so the
  list falls back to the full front in every substep. On `lab8_t2` the walk runs once a frame.
  The fix is the peer's #183 / #190 (`PERF2_FLEET_GIANT_LIST`/`_ANY`), which is not in this base.
  Measured with that branch's `vehicle_lab` (`claude/lab-t16`, `--ab-switch perf2=4`, this
  `lab8p_t17` fixture): 16.07 ms with the list on against 17.90 off (−1.83 ms, −10 %), bit for
  bit. `lab8_t2` is unchanged (9.85 against 9.75, noise).
- **Levels with hits, +2.2 ms.** Cars 0 and 6 hit in every substep (4 hits, 2 levels). A
  levels launch costs 78 µs against 13 µs without a hit. That is the hits' dependent chain:
  staging, application, the residual phases, the merge. It was decomposed above ("The levels
  with few hits"), and every remaining piece is under 2 %.
- **Self-collision in crumpled cars, +1.9 ms.**
  - Each car has 27–62 self-collision hits a step at t 17, against 0 at t 2.
  - The self lists are rebuilt 26 times a frame (9,826 pairs a build), against 8 (7,462).
  - The members' rest applies those hits and also carries the kept candidates' tracking.
  - Time-only bound (`--ab-skip 3`: the self walks and pairs left out): −2.96 ms on
    `lab8p_t17`, −0.94 ms on `lab8_t2`.
- **The cars' own step, +0.4 ms** (154 → 166 µs a substep).

### Leads, ranked by wall-time bound

1. **Peer, lossless, measured:** the giant list (#183 / #190) saves −1.83 ms on `lab8p_t17`.
2. **Not in this work's files:** self-collision in crumpled cars (`explicit_beams_selfsplit*`).
   It costs 3.26 ms at t 17 against 1.38 ms at t 2, and its time-only bound is 2.96 ms. It is
   the largest open lead after the giant list. Decomposed in "Self-collision in crumpled cars"
   below: no lossless piece over 2 %.
3. **Levels with hits:** 2.5 ms at t 17. No new lossless piece over 2 % (the prior
   decomposition).
4. **`fleet_plan`:** 1.1–1.2 ms in every frame (12 % of `lab8_t2`, 7 % of `lab8p_t17`).
   - Its pieces, each done twice, total about 0.5 ms; none is over 0.17. The kept checks read
     ahead gave 0.0 % ("The fleet plan's floor").
   - The rest is one workgroup's serial chain and the launch.
   - Fusing it into the members' rest launch (for example, the last workgroup to finish runs
     the plan) could save only fixed cost: an estimated 5–10 µs a substep, 0.17–0.34 ms. That
     needs the self-split kernel and was neither bounded nor built.
5. **Empty indirect launches:** `lab8_t2` has 163 a frame. Done twice they cost 1–3 µs each
   (walk +0.09, listed prefix +0.04, pairs' prefix +0.06, pairs +0.03 ms a frame), about 0.2 ms
   in all. The host cannot know a launch is empty without reading it back.
6. **Under 2 %:** the throttles (about 0.1 ms after the timing's cost) and the levels without a
   hit (zero workgroups: 0.19 ms, rejected above).

## Self-collision in crumpled cars

Lead 2 above, decomposed on native Metal with the grouped timed passes (same method and harness
as the section before; harness patch kept outside the repo, not committed). Nothing was built:
no lossless piece clears 2 % of `lab8p_t17` (0.34 ms), and the one piece over that bound needs a
results change.

### The self path by class (ms a frame, grouped)

| row | wall | car | front | levels | self-rest | self-pairs | self-walk |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lab8_t2` (no-hit control) | 9.29 | 5.23 | 2.57 | 0.42 | 0.57 | 0.70 | 0.08 (1 launch) |
| `lab8_t16` | 17.12 | 5.50 | 5.81 | 3.02 | 1.83 | 0.85 | 0.28 (7 launches) |
| `lab8p_t17` | 17.18 | 5.62 | 5.91 | 2.56 | 1.81 | 0.88 | 0.59 (15 launches) |

The self path (walk + pairs + rest) is 3.28 ms at t 17 against 1.35 at t 2. The growth is
+1.24 in the members' rest, +0.51 in the walk and +0.18 in the pairs.

### (a) Why the lists are rebuilt 26 times a frame

Builds are per car, counted by the pair-reuse statistics over 20 frames:

- `lab8_t2`: 20 per car, the frame starts only. `pairReuseBegin` at s = 0 clears the state, so
  every car builds at every frame's start (8 a frame).
- `lab8_t16`: [20, 75, 56, 20, 35, 20, 20, 40].
- `lab8p_t17`: [20, 20, 40, 115, 96, 126, 20, 83], i.e. 26 a frame: 8 forced and about 18 motion
  builds.

The causes recorded by `pairReuseDecide` on `lab8p_t17`:

- The spread (R > M) is the main cause: 91 builds on car 3, 87 on car 5, 47 on car 4, 25 on
  car 7, 18 on car 2.
- Growth causes 4–38 builds per car; pieces, backoff and non-finite values cause about none.

The criterion is a vehicle-wide per-axis displacement spread. A tumbling or sliding crumpled car
rotates, so the spread exceeds the 0.1 m margin even though no two nodes came closer by that much.
A criterion that tolerates rotation (for example a per-node relative bound) would rebuild less
often.

Every rebuild is needed for identical results. The list in use decides the set of pairs tested
and the hit order, so keeping an older list where today's code rebuilds changes that set even
when it holds every true contact.

### (b) The cost of a rebuild

The margin sweep shows that fewer builds trade against a larger list (`lab8p_t17`; grouped, ms a
frame):

| M (m) | builds a frame | pairs a build | self-walk | self-pairs | self-rest | wall |
|---|---:|---:|---|---:|---:|---:|
| 0.05 | — | — | 0.82 (21 launches) | 0.82 | 1.82 | 18.49 |
| 0.1 (default) | 26 | 9,826 | 0.59 (15) | 0.86 | 1.80 | 17.22 |
| 0.2 | 15.6 | 15,874 | 0.38 (8) | 1.04 | 1.82 | 17.28 |
| 0.3 | 12.2 | 23,661 | — | — | — | 17.50 / 18.55 |

- A motion build costs about 30–40 µs of walk: one walk launch for the substep, over the step-0
  launch.
- The pairs class barely moves with the build count (0.82–0.86 at 21 to 15 launches). Its cost is
  the per-substep test of the kept list, not the rebuild. It grows with the list: +0.18 at
  M = 0.2.
- The prefix is inside these launches and was not separated: it is under the noise of the
  grouped classes.

### (c) The members' rest with 27–62 hits a step

The self-hits per car per step:

- `lab8p_t17`: [44, 43, 34, 64–68, 48–52, 54–56, 30, 18]. 99 car-steps were over the 48-hit
  local cap in 34 steps.
- `lab8_t16`: [24, 37, 45, 37, 51, 50, 64, 36]. 102 car-steps were over the cap.

Time-only skips on `lab8p_t17` (`memberRestStepHead` drops the car's hits, state discarded):

- Only cars over 48 hits skipped: self-rest 1.81, no change.
- All hits skipped: self-rest 0.53 (15.6 µs a launch).
- `PERF_SELF_HITS_LOCAL` off: wall 17.30 against 17.18; on `lab8_t16`, 17.28 against 17.19.

So applying the hits costs about 1.28 ms a frame (about 38 µs a substep). The cost is fixed per
substep: the hit chain's barrier-separated phases (load, round, shares, the restitution pass, the
kept force), not the hit count and not the device path for cars over 48 hits.

### Ranked by wall bound (`lab8p_t17`)

1. **The hit chain's phases, 1.28 ms bound.** It is lossless only as a rewrite that keeps every
   integer add and float operation in today's order: for example, fewer barriers by moving the
   phases to per-hit lanes. Nothing such was found inside the existing phase structure; each
   phase reads the previous one's shared sums. Not built; it would be a kernel redesign of shared
   `selfApply` code with no measured piece to target.
2. **Fewer motion rebuilds (a rotation-tolerant criterion), 0.4–0.5 ms bound** (the walk launches
   beyond step 0), and only if the list size stays at M = 0.1's. Not lossless: a different rebuild
   schedule changes the list in use, so the set of pairs tested and the hit order change.
   **Owner decision**, not built. The margin sweep also suggests the net gain is smaller than the
   bound, because a list kept longer must be wider.
3. **Forced frame-start builds, 0.08–0.15 ms:** the step-0 walk. Under 2 %, and also not
   lossless (same reason).
4. **The local hit path past 48 hits:** about 0.1 ms. Under 2 %.

## 4. How to work an item

Rules that bind every item: lossless only (same results, bit for bit); on by default once
proven; no CPU in the runtime path; build limits are not raised without the owner; one GPU
job at a time on the Mac; every job under a 5–10 minute kill timer.

1. **Bound it** before building: a time-only switch (do the work twice or ablate it) on the
   item's row. If the bound is under ~2 % of the row, mark it rejected with the number.
2. **Build** in your own worktree and branch, behind a switch that can be A/B'd.
3. **Prove on CUDA** (Modal T4), from `engine/`:

   ```bash
   ENGINE_CUDA_FMAD=0 MODAL_OPTS="--pack 5" RUBBLE_REPLAY_PERF_SET=268435460 \
     tools/scenario-matrix/run.sh --cuda --base BASE_REF --head HEAD_REF ROW ROW ...
   ```

   PASS means every row bit for bit and none slower. Run the item's rows first, then all 29.
   In zsh pass the rows literally, not through a variable.
4. **Build ratchets** on fresh WGSL (`cargo run -q --profile fast -p engine-webgpu --bin
   kernels`, then the newest `target/fast/kernel-store/*/wgsl`): `check.py`,
   `compile_cost.py --check DIR`, `compile_cost.py --dup-check DIR`, `inline_budget.py`,
   `fanout.py CLOSURES --check`.
5. **Metal parity:** `cargo test --release -p engine-metal --test explicit_parity --test
   explicit_drive_parity`.
6. **Chrome verdict**, last and small. Rebuild the page (`wgsl_export`, then `wasm-pack build
   crates/engine-world-wasm ...`), then:

   ```bash
   tools/webgpu-profile/peak-gate.sh --tag TAG --warm-cache --repeat 3 ROW ROW
   ```

   A change that wins on CUDA and not in Chrome is recorded as such and not counted.
7. **Record:** this table's status, `tools/perf-progress/progress.json`, re-render the chart.

### Re-profiling

```bash
PROFILE=1 PROFILE_TAG=mytag tools/scenario-matrix/run.sh --cuda SWITCH ROW ...
```

Runs the timed A/B, then Nsight Systems and Nsight Compute on the same frame. Results land
in `out/modal-profile/TAG/ROW/`: `kernels.md` (time, share, launches, registers, occupancy,
what bounds each kernel), `hot-lines.md` (source lines of the top three kernels),
`summary.json`, the run's charts in `out/modal-profile/TAG/report.html` (`tools/modal/profile_viz.py`),
and the raw `timeline.sqlite` and `ncu-raw.csv` on the Modal volume
`rubble-gpu-profiles`. Query with `tools/modal/profile_query.py`. Cost follows the launch
count: about 2 minutes and 8 cents for a 279-launch row, 26 minutes and 44 cents for
apart8. The 13 rows of 2026-12-02 took 27 minutes of wall time and about $2.40.

Rows to profile per group: `drive wall rocks truss` (lone car), `headon side pile8 pile32`
(contact), `bricks_s apart8 pile8_s` (surface), `mountain20_t7 derby20_t5` (lab scenes).

### Feeling it in a browser

Serve `engine/crates/engine-webgpu` with cross-origin isolation headers (not `file://`) and
open `brick-ring-drive.html?timing=step` (`car=gen|etk`), `vehicle-lab.html?mode=mountain&
terrain=ledges&car=gen&cars=8`, `vehicle-lab.html?mode=derby&car=gen&derbyCars=8`. Keep the
page visible: a hidden page throttles. `demo.html` needs the scene table first: `cargo run
--release -p engine-scenes --bin scene_export`.

## 5. Waiting on the owner

| Change | Gain | What it needs |
|---|---|---|
| Ghost-triangle fix | correctness of surface contact | +76 statements on 60 kernels' duplication limits |
| Surface cull | fewer surface tests | +1 on 37 fan-out lines |
| Coupling hits, hit-word version | −4.7 % on coupled rows (CUDA) | limits raised on 63 kernels |

## 6. Already tried (do not repeat without new evidence)

- Slot table: −4.5 % claimed, 0.0 % on the merged tree. Reverted.
- Coupling hits, restructured version: no gain on the wide path.
- Hoist: −10 % on CUDA, neutral in Chrome. Stays on.
- Self split: no effect on the ETK in Chrome (its cost was the slide nodes, fixed). Stays on.
- Coupling record cap 3 → 8: no change; overflowing nodes are not the cost.
