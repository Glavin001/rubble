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
| G1 | Hoisted list after a tear: list giant torn triangles (`PERF2_FLEET_GIANT_LIST`, perf2=4) | lab8 after t 14, any torn car | lab8: from t 14 one car's nine 25-35 m triangles marked it giant on every pass, so every pass went to today's front (0 % reuse; the room was not the cause: ~8.5k pairs of 262k) | done (claude/lab-peak, default on; CUDA T4 31 rows + mountain20_late bit for bit with the hoist check on: lab8_t18 −12.1 %, mountain20_late +0.5 %, the rest ±0.5 %; Mac lab8_t18 −9.1 %; reuse 76-85 % from t 15; Chrome not measured). The cap is 64 m, not unbounded: mountain20_late's 360 m triangle grows a box that holds most of the field, its build ends past the room and is void every time (the reason for the 16 m mark, bcaf84b83), so past 64 m the old mark stays and that row keeps its old path (its +0.5 % is at the matrix's noise; the cost a giant up to 64 m can add is bounded to one void build before the streak restores the mark, hoisted-detection.md §8.3) |
| H1 | Cars apart on the wide passes in the browser (`vvWide` default on in wasm) | derby while apart, any page of cars apart | Dawn: derby8 steps 0–210 median 8.06 → 5.83 ms; the default was off in wasm only | done (claude/vv-wide-wasm: on up to 32 cars like native, page control the opt-out; bit for bit under Dawn; lab8 unchanged; notes "H1") |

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
- **H1 (2026-12-03): cars apart on the wide passes in the browser.** §8.57's wide frame for a
  plan without a group of two or more (`vvwide`) was on natively and off in wasm: it was set
  off there in a973e8cf4 until Chrome's rung-3 A/B, and §8.64 then saw no wide frame in
  Chrome's derby, so it stayed off. It was not a compile-cost or watchdog decision.
  - Taken under Dawn (Chrome's WebGPU, npm `webgpu` in Node, the release World wasm, M3
    Max). `runConfig().vvWide` now reports group frames, wide frames, the host's reads of
    the plan's count, the last count seen, the read's state and `vv_wide::blocker`
    (sampled every 16th group frame not taken). With the page's `vvWide=on`, derby 8: reads
    complete (14 by step 60), wide frames from frame 4 to 211, then "no plan without a
    group seen (seen Some(1))". So the asynchronous read works in wasm; §8.64's "never
    taken" does not reproduce on main (a sibling's Chrome run agrees: 8.60 → 6.02 ms).
  - Default: `default_on` is now `vehicles <= 32` on every host (wasm included); the page's
    control (`vvWide` default/on/off, `host_setting`) stays the opt-out. Native unchanged.
  - Bit for bit (bit-exact 1, derby 8, self split on, same build): car hashes (nodes with
    origin, beams) equal at steps 60, 150, 200, 240, 300 between the default and
    `vvWide=off`; `explicitAbSwitch('vvwide')`, 20 frames of 34 steps from steps 60, 150,
    200, 240, 300, bit for bit. The A/B from step 200 holds the wide schedule in all 20
    frames (no reads run inside an A/B) while the plan forms its first group at step ~212:
    the case of a group forming inside a frame that started wide. The live run's frames
    212–215 also held both schedules while the read caught up.
  - Timing (bit-exact 0, self split on, 3 runs a side interleaved, GPU ms a step, median of
    the runs' medians / p99 / max):

    | scene, steps | off | default (on) |
    |---|---|---|
    | derby 8, 0–210 (apart) | 8.06 / 8.91 / 13.96 | 5.83 / 8.39 / 15.86 |
    | derby 8, 210–640 (contact) | 13.11 / 15.40 / 16.84 | 13.57 / 15.93 / 16.97 |
    | lab 8, 0–210 | 9.63 / 14.22 / 16.52 | 9.57 / 14.09 / 14.68 |
    | lab 8, 210–640 | 14.09 / 18.15 / 19.07 | 14.09 / 17.76 / 18.35 |

    The derby's contact window differs between runs at bit-exact 0 (different
    trajectories); paired step by step at bit-exact 1 (same states) it is equal, median
    ratio 1.000 over steps 220–300, and the apart window 0.692 (6.16 against 8.85 ms).
    The lab's plan holds one group of all eight cars from the start (§8.66): no wide frame
    in 640 steps, unchanged.
  - Per-kernel split (`--split-time`, each dispatch in a pass of its own): derby 8 takes the
    wide frame in steps 4–211 (208 steps: the `explicit_beams_wide_*` kernels about 3–4 ms
    a step, `explicit_beams_selfsplit_member_vv_wide` 0.07–0.4 ms of empty launches against
    ~5.1 ms in steps 1–3); steps 212–215 hold both schedules (~1 ms of empty wide launches
    beside the member kernel's full cost) and from 216 today's frame. Lab 8: no wide kernel
    time in 260 steps.
  - Load cost: three pipelines more for a fleet of 2–32 cars without surface contact
    (`explicit_vv_gate`, `explicit_beams_wide_nodes_vv`, `explicit_beams_wide_close_vv`;
    the reused pair list's module was listed already). With the lab's warm-up (the page's
    default) they compile asynchronously before the first step: 31 / 22 / 3 ms on a load
    with Dawn's cache warm (47 / 536 / 42 ms the first time), `compile_cost.py` predicts
    0.0 / 0.3 / 0.0 s cold. No pipeline is created after the first step before its compile
    (`coldPipelines` empty in every run). Without warm-up they are deferred and compile
    after the larger deferred modules (`explicit_beams_contact_wide_nosurf` first, ~25 s):
    under Dawn the derby's apart window was over before they were ready, every frame ran
    today's path (blocker "modules not ready"), bit for bit with `vvWide=off` at all five
    hashes, with no stall and no cold pipeline. A fleet with surface contact lists the
    three modules too but does not take the frame in a browser (it needs
    `surffast_contact`, off there).
  - The first-seconds peak is step 0, both ways (off 11.7–14.0 ms, on 12.1–19.5 ms over
    three runs; the first frame never runs wide: no plan has been read yet). In the split
    it is the member kernel at 8.2 ms against ~5.1 ms a step after, plus the rigid
    solver's first `solve_primal_color_compact` (3.3 ms against ~0.4). Other single spikes
    in the apart window (step 160 off, 176 on, 12.6–17.1 ms) appear in one run each.
  - Gates: `cargo test --release -p engine-webgpu --test explicit_vv_wide_gpu` (6 tests,
    native Metal) and `tools/build-time/check.py` pass. No kernel changed.
  - Not measured: Chrome itself (the owner's number), a cold Metal shader cache, fleets
    past 8 cars in the browser, an "apart" page. Harness and logs:
    `~/Development/rubble-artifacts/vv-wide-wasm/` (`world_ab.mjs --ab-switch`, `runs/`).

### A plan beside the rest (bound, 2026-12-03, branch `claude/plan-beside-rest`)

**Idea.** On the 8-car rows each substep runs the self split's rest dispatch (`SelfRest`, a
workgroup a car) and then the fleet plan's first part (`owners' parts`, one workgroup, a
chain of dependent loads) in series. The GPU has ~40 cores and these use 1–16. Could the plan
ride in the rest dispatch on an idle core for free?

**Bound (time only).** A measurement source,
`RUBBLE_EB_SRC=slang/kernels/explicit_beams_ballast_src.slang`, compiles a ballast into the
four `selfsplit_member_vv*` modules (`explicit_beams_rest_ballast.slang`, under
`#ifdef EB_REST_BALLAST`; the default build's 447 WGSL and 279 SPIR-V files are byte-identical
to main's). With pad bit 14 (`REST_BALLAST_PAD`, `--ab-switch restballast`,
`RUBBLE_REST_BALLAST=1`; Dawn: `--alternate` side `{"switches":{"restballast":true}}`),
workgroup (0, 1) of the rest dispatch (its second row is idle without
`PERF_SPLIT_WHEELS_AHEAD`) runs 100 links of a dependent chain: lane 0 loads a member index
at the index the last load gave, every lane takes it through `splitUniform` (three
barriers). It writes nothing any kernel reads. Calibrated by dispatch profile (`--ab-profile`,
the chain longer than the rest so it shows): 160 links 67 us, 320 links 138 us, so 100 links
≈ 41–45 us, the plan's own 37–41 us on Metal.

**Bit for bit:** `RUBBLE_EB_SRC=$PWD/slang/kernels/explicit_beams_ballast_src.slang
FRAMES=20 tools/explicit-2khz/fast-check.sh restballast cars8`: all six 8-car fixtures
(t 2, 3.7, 8, 16, 20, 30) bit for bit, and again in each of the 18 timed processes below.

**Metal (wgpu, M3 Max, generated sedan, bit-exact on, surface contact off).** One binary,
`AB_ROUNDS=6 AB_WARM_MS=1500`, 20 frames of 34 substeps a side a round, on and off in turn,
three processes: 18 rounds a fixture. Median ms a frame; Δ is the median of the 18 paired
round deltas (on − off) and their range.

| Fixture | rest / plan alone (us) | off | on | Δ (range) |
|---|---|---|---|---|
| t 2.0, falling | 17 / 37 | 9.95 | 10.96 | **+1.02** (+0.95..+1.25) |
| t 3.7, first collisions | 52 / 37 | 18.58 | 18.71 | +0.06 (−0.21..+0.23) |
| t 8.0, pile | 53 / 41 | 14.28 | 14.03 | −0.02 (−0.38..+0.25) |
| t 16, pile | | 14.54 | 14.52 | +0.01 (−0.48..+0.07) |
| t 20, pile | | 14.57 | 14.60 | +0.02 (−0.10..+0.35) |
| t 30, pile at rest | | 14.63 | 14.66 | +0.03 (−0.53..+0.31) |

**Dawn in Node (Metal), the lab page's World:** `world_ab.mjs --page lab --cars 8 --car gen
--bit-exact 0 --spec-extra '{"selfSplit":true}' --split-time --at 60,700 --alternate
'[{"switches":{"restballast":false}},{"switches":{"restballast":true}}]'` (steps A B B A),
two runs. Paired on − off GPU ms a step: steps 0–239 (falling, first contacts) +0.5 to +1.1;
steps 240–700 (the pile, 115 groups) median +0.00 and −0.10, p10/p90 about −0.8/+0.6
(the split timer's 0.033 ms steps), off median 14.7–14.8 ms. The fleet plan's kernel is
1.4–2.1 ms a step there.

**Verdict: the ride is free.** A workgroup of another role in the rest dispatch costs nothing
beyond the dispatch lasting as long as its longest workgroup: on the pile, where the rest
(~53 us) outlasts the plan (~41 us), the frame does not move (within ±0.05 ms, under the
0.3 ms bar); on the falling frames, where the rest is 17 us, the frame grows by exactly the
difference (28 us × 34 = 0.95 ms). So the fusion's ceiling a substep is min(rest, plan) plus
one launch gap: on the 8-car pile about the plan's own 41 us × 34 ≈ 1.4 ms a frame on Metal
(1.2–1.3 in the brief's Chrome numbers), on falling frames the rest's ~0.6 ms. What the real
fusion must solve first: the plan reads what the rest writes (the kept candidates' tracking
in the rest, `PERF_KEEP_TRACK_REST`, and the fused scans read the nodes after it), and
WebGPU has no wait between workgroups of one dispatch; the plan's reads of the rest's output
must move to step s + 1's rest or the tracking to the step dispatch. Nothing is on by default.

**The fusion (`PERF2_REST_PLAN`, `perf2=256`, off by default).** The dependency turned out to
be the tracking alone: the rest writes no node position or velocity (its hits go to the
accumulators; aero's slide nodes are the one exception, and aero has no module of this), so
the tracking reads the same values at the rest's start or end. The ballast is gone; the module
`explicit_beams_split_restplan` (explicit_beams_rest_plan.slang, non-aero only) runs the rest
in row 0 without its tracking, and in workgroup (0, 1) tracks every vehicle the rest's
workgroups would have (integer sums, one stale mark: order-free), then the plan from the
rest's copy (the host checks every word but the step word equals the plan's copy). The plan's
dispatch had a workgroup unless no group has two members under the pile/hoist flags; the
module recomputes that from the groups' records (the host takes the path at ≤ 64 vehicles).
Shipped modules byte-identical; CUDA builds no module of it and never takes it.
Rung 1 bit for bit on all 23 fixtures (1, 2, 4, 8, 32 cars). Metal, 8 cars, 10 alternated
rounds of 20 frames (ms a frame, paired median): t2 +0.15 (falling), t3.7 −1.02, t8 −1.29,
t16 −1.15, t20 −1.17, t30 −1.10. Build checks: compile cost 2.8 s (passes); the new module needs
lines in duplication-allowlist (8061 < its parts 3665 + 4536), inline-budget (53371 < 22082 +
35658) and fanout (+2 compiles for every explicit kernel file), which are not added.

Dawn in Node (Metal), 8 cars, `--car gen --bit-exact 0 --spec-extra '{"selfSplit":true}'`,
steps alternated off/on A B B A (`--alternate '[{"perf2Off":256},{"perf2On":256}]'`), GPU ms
a step, paired on − off median by 120-step window (falling 0–239, pile 240–719):

| page | 0–119 | 120–239 | 240–359 | 360–479 | 480–599 | 600–719 | ten worst off | ten worst on |
|---|---|---|---|---|---|---|---|---|
| lab | −0.30 | −0.05 | −0.79 | −1.15 | −0.71 | −0.52 | 19.46 … 17.69 | 18.22 … 16.97 |
| derby | −0.20 | −0.20 | −0.75 | −0.79 | −0.71 | −0.98 | 16.91 … 16.06 | 16.84 … 15.20 |

(Off steps 9–15 ms. The worst step falls 1.2 ms on the lab, 0.1 ms on the derby; every one of
the ten worst is lower on.) The browser host compiles the module deferred with the split path's
others (non-aero), so the frames take it once it is ready.

The ladder, switch off by default:
- `explicit_loop_cap` (engine-webgpu): 6 passed.
- Scenario matrix (`run.sh perf2=256`, states made from this branch's generated sedan): 10 rows
  bit for bit, none slower past the threshold. pile2 −9.4 %, pile8 −9.2 %, headon −8.9 %,
  pile32 −1.7 %. The one-car and rigid rows are within +0.2..+1.6 %, at most +0.03 ms:
  tumble (falling) +0.9 %, truss +1.6 % (no vehicle). side and barrier do not run ("a fixture
  of 1 cars, this run has 2" at `--make`, the same with any switch): a matrix bug, not this.
- `engine-metal` `explicit_parity`, `explicit_drive_parity`: pass (that host has no split path).
- Chrome bit for bit on the lab page (`tools/vehicle-lab/run.sh --probe --locked --ab perf2=256
  --abUntil 40 "m8:..."`): 40 samples, 0 differ.
- The deferred compile costs about 2.8 s predicted (`compile_cost.py`, 10653 statements). The
  page's compile list is built from the vehicles before any perf flags reach the host. To
  compile it only when the switch is on, the flags would need to go into `compute_specs`, or
  the host would compile it on the switch's first use.

### The plan beside the rest in Chrome (2026-12-03)

`peak-gate.sh --warm-cache`, one run a cell, same build, order off / on / off / on; on is
`perfFlags2` with `| 256` in `vehicle-lab.html` for the run only. Generated sedan, M3 Max,
GPU ms a step (first run / second run).

| Row | Switch | Median | p99 | Max | rAF Hz |
|---|---|---:|---:|---:|---|
| lab8-gen | off | 12.95 / 13.37 | 17.40 / 17.98 | 18.50 / 19.33 | 58 / 58 |
| lab8-gen | on | 12.21 / 12.21 | 16.45 / 16.29 | 18.05 / 17.54 | 60 / 59 |
| derby8-gen | off | 14.12 / 14.99 | 16.48 / 17.69 | 17.84 / 19.09 | 60 / 47 |
| derby8-gen | on | 12.94 / 14.26 | 15.21 / 16.64 | 16.08 / 18.24 | 59 / 59 |

The lab gains in both pairs: median 0.7 to 1.2 ms, p99 1.0 to 1.7 ms, max 0.5 to 1.8 ms.
The derby gains within each pair (median 0.7 to 1.2 ms) but its two pairs sit at different
levels and the second off run was contended (47 Hz), so its size is not settled; it needs
repeats on a quiet machine. Both rows still fail the 8 ms target.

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
