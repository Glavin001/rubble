# Resting contacts and the sleeping floor: design

Status: **proposed** (2026-12-01). Design only; no engine code changed. Question: what makes
the rigid step's cost proportional to what is awake and changing, losslessly, on the product
path (`WgpuSim` in Chrome), and what does that buy on `brick-ring-drive.html` against the
8 ms peak?

## Decisions (read these first)

1. **No new resting-row store on `WgpuSim`.** The product path already keeps no rows for a
   pair at rest. `World` with sleep runs the sleep archive in its compact form: carry off,
   touch query, cold wakes (`gpu.rs:3065-3170`, `features.rs:210-241`,
   `brick_ring_drive.rs:286`). A pair whose bodies are both asleep or static is never
   emitted, so it costs zero threads a step. A touched sleeper's pairs are re-formed by
   the touch query in the step it is touched.
   - A stored row would hold nothing that anything reads: woken pairs restart cold by the
     owner's 2026-11-02 decision (`large-maps-progress.md`, "The struck grid").
   - The archive was gated against the carry: the 61-shot house is bit-identical
     (`large-maps-progress.md`, "Archive against carry").
   - The question's option B (`large-maps-progress.md` §"Decision: the resting-pair carry")
     was the route to cheap carry behaviour. The touch query is that route, and it is
     already the default.
2. **MetalSim's and CUDA's numbers overstate the sleeping cost.**
   - Both hard-code the carry, with no archive and no awake broadphase
     (`engine-metal/src/sim.rs:214-227`, `engine-cuda/src/lib.rs:296`).
   - The 28k ring keeping 270–290k rows at 98 % asleep is MetalSim's carry. So is the
     62k-awake ring with 1.2M contacts, about the all-awake count.
   - On `WgpuSim` the rows fall with the awake count: ring110k at step 1,500 has 0 awake and
     0 rows (`large-maps-progress.md`, demo recordings table).
3. **The real floor on the product path is small, and this design closes most of it.**
   - What is left: O(bodies) bookkeeping passes, the touch query's two per-collider scans,
     the full broadphase in the 10–30 % awake band, and the fixed chain of about 100
     dependent dispatches.
   - Measured rigid GPU time in Chrome with the car and the ring asleep:
     - 0.6–1.4 ms cruising;
     - 1.6–2.4 ms with the struck bricks awake (`brick-ring-drive.md`, 2026-11-07).
   - This design's lossless changes buy about 0.3 ms there (estimate), and up to about
     1 ms in the 10–30 % awake band (unmeasured).
4. **The 8 ms peak on the ring page is not set by sleeping cost.** Three things set it:
   - the car: 5.5–12.5 ms a step in the wall;
   - load-time settling: 110k → 27k awake over the first 2–3 s, at 7.7–30 ms a step;
   - with `sleep=0`, the all-awake colour solve: 10.6 ms of rigid time.

   This design fixes none of the three. §4 says what would.
5. **Every change below sits behind a default-off switch** (`main`'s behaviour never changes
   on merge). Each comes with a same-state A/B test.

## 1. The default path, pass by pass

Configuration: `ring_world_def` (`brick_ring_drive.rs:118-155`) with the page's sleep
(`ring_drive.rs:162-166`, 0.5 s).
- Persistent contacts with reuse, the split uniform grid (boxes only, so no hierarchical
  levels; `gpu.rs:3911`).
- Archive compact, carry off, `awake_body_passes`.
- No CCD body, no kinematic, no characters, and no soft arena: the explicit car couples
  through impulse records (`explicit_plan/coupling/world.rs:7-14`).
- The awake-indexed uniform broadphase runs only while ≤ 10 % of bodies are awake, and stops
  above 15 % (`gpu.rs:728-729, 2561-2574, 3657-3659`).

Line numbers are `engine-exec/src/rigid_plan.rs` unless a file is named. "Size" is the
thread count. N = bodies (110,442), C = colliders (110,441), A = awake, M/K = this step's
manifolds/contacts (only pairs with a moving endpoint or a touched sleeper), T = listed
touched sleepers.

| Pass (plan line) | Size | Scales with sleepers? |
|---|---|---|
| `list_moving_colliders` (499; `world_step_awake_queries.slang:393`) | C | **yes**: reads every collider's body flags |
| `build_aabbs_listed`, `broadphase_insert/query_awake_uniform`, `broadphase_clear_awake_uniform` (509, 532-533, 602-608) | movers | no (≤ 10 % awake) |
| `rest_sleepers_mark`, `rest_unlink`, `rest_push` (1051-1054) | movers that slept | no |
| full grid: `build_aabbs`, `broadphase_clear`, `broadphase_insert`, `broadphase_query` (551-564) | C, grid words | **yes, above 10–15 % awake**: every collider inserted; sleepers' query threads exit early |
| `archive_touch_snap/seed` (617-618) | 1, T | no |
| `archive_touch_spread`, `archive_touch` (619, 622; `world_step_sleep.slang:321, 345`) | **C** whenever T > 0 | **yes**: a thread per collider (slot 84, sleep.slang:299, 337) while anything is touched, that is every step the car presses the wall |
| `update_refs` (668; `world_step_margins.slang:201`) | N | **yes**: reads every dynamic body's state and ref pose (its moved-only mode, HOST_S(19), is off in `World`) |
| `contact_hash_clear` (669) | 4 · max(prev K / 2, 4N) words | **yes**: the record table is at least 4 slots a body (`rigid_plan.rs:1291-1297`), 2M words on the ring |
| `contact_hash_insert_manifolds`, `narrowphase_defer/fresh` (672, 685-686) | prev M, candidates | no: candidates come from movers and touched sleepers only |
| `persist_list`, `pack_solver_pairs` (726, 750) | listed K, M | no |
| `clear_awake_bits` / `build_awake_list_bits` (763-764) | N/32, N | **yes** (one word a body) |
| `csr_clear`, `csr_prefix_blocks/add` (769, 777-779) | N | **yes** |
| `csr_degree/scatter_contacts`, `csr_sort`, `init_colors`, colouring, `record_color_degrees` (770-812) | M, A | no |
| `count/scatter_color_tiles_bits` (808-810) | N | **yes** (a bit test a body) |
| `predict_bodies`, `extract_velocity_sleep` (836, 991) | A | no |
| primal colours, sparse tail, `solve_dual` (919-953) | per colour, K | no. The dual loads both bodies before its early exit for a both-asleep pair (`world_step_primal.slang:416-421`), but with the carry off only touched sleepers' rows are both-asleep |
| `sleep_island_gate` × rounds (1025) | M | no (manifolds only) |
| `sleep_island_commit` (1032; `world_step_sleep.slang:95`) | **N** when any candidate: `write_sleep_args` sets slot 67 to the body count (sleep.slang:13) | **yes** |
| `pose_pack` (1059; `pose_pack.slang:37`) | N | **yes**: reads every body and its last pose |

**So the remaining floor is bookkeeping, not contacts.** Nine passes run a thread per body or
collider with almost no work each (two per-collider touch scans, `list_moving_colliders`,
`update_refs`, the hash clear, the awake bits, the three CSR body passes, the two tile passes,
`sleep_island_commit`, `pose_pack`). There is also the full broadphase in the band above 10 %
awake. No contact-, manifold- or row-sized pass scales with sleepers on this path.

**Weights (what is measured, what is not).**
- Native wgpu, all awake: `contact_hash_clear` 0.07–0.08 ms; `build_aabbs` 0.11 ms over C
  with real work (`rigid-backend-gap.md`, S10 table).
- The other O(N) passes have no measurement of their own. A 110k-thread pass that reads one
  or two records is about 0.02–0.05 ms, so the bookkeeping total is **about 0.25–0.4 ms**
  (estimate).
- Chrome, the ring asleep with the sedan cruising: rigid 0.6–0.7 ms in one round, 1.4 ms in
  another (`brick-ring-drive.md`). That bounds the whole floor: the bookkeeping plus about
  100 dependent dispatches.
- Ring at 26k awake (above the band, full grid): broadphaseGrid 1.44–1.49 ms in Chrome
  (`large-maps-progress.md`, cost-floor table).

**The one measurement that settles the weights.** A per-kernel replay of the ring page in
Chrome with sleep on (the page's default) while the car is in the wall, on
`origin/claude/perf-tools-2`, from `engine/`:

```
tools/webgpu-profile/run.sh --page brick-ring-drive.html \
  --query 'car=sedan&auto=1&timing=phases' --warm 8 --secs 10 --replay 9 --name ring-sleep-wall
```

- `--replay` times every dispatch of one step alone (`RUBBLE_KERNEL_REPLAY_AT`).
- Run it a second time with `--warm 3` to catch the settling transient.
- Add the same query (`timing=step`, without `sleep=0`) as a `ring-sedan-sleep` row to
  `peak-gate.sh`: its only ring row today is `sleep=0`, which is not the product page.
- Native twin for the dev loop:
  `BR_SLEEP=1 BR_CAR=sedan BR_RUNUP=30 BR_SPEED=15 RUBBLE_KERNEL_REPLAY_AT=480 cargo run
  --release -p engine-world-lab --example brick_ring_drive_probe` under
  `engine/scripts/gpu-lock.sh --limit 600 --`. Naga's primal is 40–60 % slower than
  Chrome's, so take the bookkeeping rows from it, not the solve.

## 2. Design

### 2.0 The resting store that exists (invariant R)

- **R1.** A pair whose bodies are both non-moving (`contactPairAtRest`,
  `world_step_warmstart.slang:257`: asleep or static, kinematics not moving) has no row in
  either ping-pong half. No pass of the step reads, writes or launches a thread for it.
  - Sleepers do not query (`broadphase_query*`).
  - The carry is off (`carry_rest_pairs`, `world_step_csr.slang:725-739`, is not planned,
    `rigid_plan.rs:634`).
  - The archive is compact: no rows and no `archive_free..seal` (`rigid_plan.rs:1099-1103`).
- **R2.** A sleeper that a moving body's candidate includes, and that the touch can wake, is
  listed, along with the sleepers it overlaps (one hop).
  - Its colliders are queried against the colliders at rest (`archive_touch`).
  - Its resting pairs go through the fresh narrowphase this step and are stored cold
    (`persistContact` at-rest branch, `world_step_persist.slang:~70`).
- **R3.** A body that wakes restarts every pair cold. The next step's warm start finds only
  rows written in the step before (R2's or its own).

R is the store: its memory is the touch query's 3 words a body (`gpu.rs:3108`), and its
per-step cost is O(T). A stable store of rows (§3, A1) would add memory and per-wake reads,
and remove nothing per step.

### 2.1 What changes: bookkeeping over awake ∪ changed, not over N

**The changed list D (shared by D1 to D3).** D is a GPU list (a new work slot) of every body
whose `BodyState` may have changed since the end of the previous step other than through the
solve:
- `apply_commands` targets;
- `apply_impulses` targets, including the coupling's records and the late projectile pass;
- bodies woken by `wakeFromContact`, the touch query and `ccd_wake*`;
- `ccd_respond_apply` targets (end of the previous step);
- GPU re-frames (`noteReframed`, threshold splits);
- host writes (`write_bodies`, which also sets `rest_stale`).

Each writer appends with an atomic and a per-body stamp (`step + 1`) so a body is listed
once. Overflow sets an overflow flag and falls back to the N-sized pass that step. The
fallback is a scheduling choice, never a silent loss.

> **Invariant D.** At the start of a step, any body not in (last step's awake list ∪ D) has a
> `BodyState`, ref pose and pose record bit-identical to what the last `update_refs` and
> `pose_pack` saw.

Each of the passes below writes nothing for such a body. So running them over awake ∪ D
gives the same buffers word for word.

- **D1 `update_refs` over last awake ∪ D.** It reuses the moved-only mode
  (`world_step_margins.slang:206-210`, HOST_S(19)), extended to D.
  - Test: `gRefPoses` and every body's `generation`, bit for bit after the pass, on the same
    saved state with the switch off and on.
- **D2 `pose_pack` over this step's awake list ∪ D ∪ this step's sleepers.** Sleepers are on
  the awake list when they fall asleep.
  - Test: `gPoses` bit for bit, and `gMoved` equal as a multiset (its order is atomic today).
- **D3 `sleep_island_commit` over the awake list** (its PASS_U = 1 path exists,
  sleep.slang:99-103), under exactly `awake_body_passes`' conditions (`rigid_plan.rs:1117`),
  for the same reason `extract_velocity_sleep` may.
  - Test: body flags and sleep timers after the gate, the comparison
    `ccd_wake_colliders.rs` makes for extraction.
- **D4 hash clear by list.** `contact_hash_insert_manifolds` appends each slot it claims to
  a list; the next step clears those slots only.
  - Run the full clear when the table's size (HOST_S(9)) changed, after an insert overflow,
    and on the first step.
  - Invariant: after the clear, every word of the warm table is `CONTACT_HASH_EMPTY`. The
    test reads the whole region back.
- **D5 the touch scans by collider run.** While the host knows colliders are sorted by body,
  `archive_touch_spread` / `archive_touch` take a thread per listed sleeper (slot 83) and
  walk its collider run, instead of a thread per collider (slot 84).
  - The flag is cleared by any re-parenting (`fr_reparent`) or collider write that breaks
    the order. Threshold worlds then keep today's scan.
  - Invariant: the multiset of `touchQueryCollider(c, spread)` calls is unchanged, so the
    emitted candidates are equal as a multiset.
  - The same runs make `list_moving_colliders` O(movers) once a mover list by body exists,
    which is the awake list built later. Not proposed: that pass is about 0.03 ms on the
    ring.
- **D6 the broadphase band.** Above 10 % awake the uniform rest pass was slower than the full
  pass (ring110k at 22 %: 0.8 → 1.0 ms), because its R walks load a link and a stamp per
  entry.
  - First re-measure the crossover in Chrome on the ring (`UNIFORM_REST_ENTER/LEAVE`,
    `gpu.rs:728-729`, swept at A = 5–30 %).
  - Then, if the walk is the cost, keep R's links in the AABB spare word, as W does.
  - Lossless by construction: `tests/awake_broadphase.rs` already asserts the same pairs.
- **D7 the island gate stops after a quiet round** (for the awake-heavy case).
  - The in-place gate revokes nothing in round r+1 if round r revoked nothing: same state,
    same reads.
  - A round counter word lets later rounds return after one load.
  - Test: body flags bit for bit after the gate, over the steps of `ccd_wake_colliders.rs`
    and a settling `ring_hold`.

**Boundaries (an awake body touching a sleeper).**
- The pair has an awake endpoint, so it is an ordinary row: emitted by the mover's query
  against R, narrowphase (reuse copy, `world_step_margins.slang:268-277`), persisted, in the
  CSR of the awake body only, solved with the sleeper as a static.
- Its dual updates λ because one end moves (`world_step_primal.slang:418-421`).
- Nothing here changes it, and no lossless change can drop it.
- If the contact wakes the sleeper (`wakeFromContact`), the sleeper joins D (for D1/D2) and
  the awake list from the next pass that builds it, exactly as today.

**Bounds and overflow.**
- D holds at most N entries (a body once a step, by stamp).
- The D4 list holds at most the hash table's slots.
- Both overflow into today's N-sized pass for that step, with a flag counted and exported.
  The flag is not an error: results are identical either way.
- No new capacity is exposed. Nothing is dropped.

## 3. Alternatives considered

- **A1. A stable store of resting rows** (rows parked in the archive region past the two
  halves, `gpu.rs:3083-3101`, addressed by CSR, pack and dual by a second base; a woken pair
  takes its parked row by a "virtual hit" in the warm hash). Rejected for `WgpuSim`:
  - Under cold wakes (decision 2026-11-02) the parked row's λ and k are thrown away on wake,
    so R already reproduces it with zero rows.
  - The store would cost up to (max contacts) × 96 B more memory: the 2.4 → 3.6 GB on
    gables506k that the compact archive was made to avoid (`gpu.rs:3086-3088`).
  - It is the right design only for a host that must keep the carry's warm λ through sleep,
    and the product no longer does.
- **A2. Swap-only, without a store** (keep resting rows in the current half, skip the
  per-step copy by not swapping them). The two halves are rebuilt compactly in this step's
  atomic order (`emitReusedRun`, `world_step_margins.slang:237-299`), so a row that stays
  put needs a hole-tolerant CSR and pack. That is all of A1's complexity, for rows R does not
  keep anyway.
- **A3. Host-side lists** (the CPU tracks awake and changed bodies). Rejected: no CPU in the
  step path, and pipelined steps read counters a step late.
- **A4. Lossy options** (fewer island rounds, skipping the dual of slow pairs, coarser sleep
  thresholds, a smaller hash table): rejected by `AGENTS.md`. A smaller hash table changes
  probe sequences and overflow behaviour (`large-maps-progress.md`, "What is left in the
  floor").
- **A5. Colour lists from the awake list.** Rejected: they keep body-index order, which sets
  the solve's float sums. Building them from atomic order needs a sort to match; the N-sized
  tile passes are cheaper than that sort at these sizes.

## 4. Expected gain

**Model** (Chrome, rigid only): `t(A) ≈ F + c·A (+ B in the band)`.
- `F` = 0.6–1.4 ms: the floor with the ring asleep. It holds the bookkeeping (0.25–0.4,
  estimated) and about 100 dependent dispatches.
- `c` ≈ 0.10 µs an awake brick with its ~10 contacts:
  - the ring settling, sleep on: 26k awake 5.3 ms, 65k awake 9.2 ms, so
    (9.2 − 5.3) / 39k = 0.10 µs;
  - all awake: 10.6 / 110k = 0.096 µs.
- `B` ≈ 0.8–1.0 ms between 10–15 % and about 30 % awake: the full grid (broadphaseGrid
  1.44–1.49 at 26k) against about 0.5 in the awake path (unmeasured on the ring).
- This design removes about 0.3 ms of `F` (D1–D5) and up to `B`'s excess (D6). D7 cuts the
  island gate, which is O(A).

**How many bricks a car wakes.**
- The wall holds 110,440 / (2π · 80.5 m) ≈ 218 bricks a metre.
- **Head-on breach:** the car opens a column `w = car width + 2s` wide, with `s` = 1–2 m of
  side spread.
  - Awake: N ≈ 218 · w ≈ 218 · (1.8 + 2–4) ≈ 1,300–1,700.
  - They stay awake through their tumble (1–2 s) plus the 0.5 s sleep time.
  - This matches the ETK's tunnel with the wall above standing (`brick-ring-drive.md`).
- **Scraping along the face** at v = 15 m/s, disturbing h ≈ 6–20 bricks a metre:
  - rate = v · h = 90–300 bricks/s;
  - residence about 2.5 s;
  - N ≈ 230–750.
- Planning value: **N = 2,000** typical. A full-height collapse of a 20 m section is
  N ≈ 218 · 20 ≈ 4,400; take **N = 10,000** as the bad case.

| Scenario | Rigid today (Chrome) | After D1–D7 | What else ≤ 8 ms needs |
|---|---|---|---|
| Ring all awake (`sleep=0`) | 10.6 ms replay (primal 4.45, dual 1.76, narrowphase 1.91, broadphase 0.84) | 10.6: nothing here applies. All passes already run over A = N; D7 needs sleep on | The backend-gap list: primal tail −0.4, `narrowphase_fresh` clamps −0.45, primal code shape −0.1..0.6 → about 9.2–9.7. With the car (2.4–5.4) that is 11.6–15. ≤ 8 needs a 2–3× cheaper colour solve and contact pipeline. That is algorithmic (8dx: fewer bytes per contact or fewer passes over contacts), with no lossless candidate known. |
| Mostly asleep, car front N = 2,000 | 0.8–1.6 ms model; measured 1.6–2.4 (sedan in the wall) | 1.3–2.1 (−0.3) | The car: sedan in the wall 5.5–7.5 ms, so the total is 6.8–9.6. The peak is the car's explicit frame (`perf/explicit-2khz` follow-ups), not the rigid step. |
| Mostly asleep, N = 10,000 (≤ 10 %, awake path) | 0.6–1.4 + 1.0 = 1.6–2.4 | 1.3–2.1 | as above |
| Collapse band, N = 15–30k | 0.6–1.4 + 1.5–3.0 + B (0.8–1.0) = 2.9–5.4 | 2.3–4.4 with D6 (unmeasured) | Car 5.5–7.5 makes 8 ms marginal. D7 plus the backend-gap items help here. |
| Load-time settling (110k → 27k awake, first 2–3 s) | 7.7–30 ms a step | about −1 (D6 in its band) | **Ship the ring pre-settled**: a settled snapshot loaded asleep (§6, Q3). Then the first step costs `F`. |
| 28k ring settled on MetalSim (607 awake, ~280k carried rows) | 1.5–1.9 (MetalSim) | `WgpuSim` already keeps rows only for the 607 awake bricks' pairs | MetalSim/CUDA on the archive (step S6): 1.5–1.9 → about F_metal (0.4–0.7, unmeasured). That is about 4 ns a carried row: (1.7 − 0.55) / 280k. |

The honest summary:
- On the product page, sleeping bricks already cost about nothing but bookkeeping.
- The lossless remainder is about 0.3 ms, plus up to about 1 ms in a 10–30 % awake band.
- The 8 ms peak needs work on the car's frame, pre-settled content and, for `sleep=0`, the
  colour solve.

## 5. Implementation plan

Each step is behind a default-off switch: `EngineFeatures::<name>`, `ENGINE_<NAME>=1`, and a
parameter-word bit set only on steps that take it. Steps are ordered by gain per effort, and
each lands with its test.

Every step also runs these gates:
- `rigid_gate` hashes with the switch off (the frozen path);
- the same-state A/B harness of `ccd_wake_colliders.rs:122-227` with the switch on;
- `ring_hold`, `columns_hold`, `gables_hold`;
- `awake_broadphase.rs`;
- the 61-shot `sleep_policy_power` house and arch ensemble (the gate carry-off once
  failed), bit-identical per shot;
- Chrome `brick-ring-drive.html` timing, two interleaved rounds.

| # | Step | Files | Size | Gain (Chrome ring) |
|---|---|---|---|---|
| S0 | **Measure**: the §1 replay with sleep on, the car in the wall and while settling; add the `ring-sedan-sleep` peak-gate row | `tools/webgpu-profile/peak-gate.sh` (perf-tools-2) | XS | settles every weight above |
| S1 | D3 commit over the awake list, plus D7 island-gate quiet rounds | `world_step_sleep.slang` (gate, `write_sleep_args`), `rigid_plan.rs:1020-1032`, `gpu.rs` modes | S | 0.03–0.05 (D3); D7 up to 0.2–0.3 while settling (unmeasured) |
| S2 | D6 band: sweep `UNIFORM_REST_ENTER/LEAVE` on the ring in Chrome; then R links in the AABB spare word if the walk is the cost | `gpu.rs:728-729`, `world_step_rest_tables.slang`, `world_step_rest_inserts.slang` | S then M | up to 0.5–1.0 in the 10–30 % band |
| S3 | D4 hash clear by list | `world_step_warmstart.slang:77,166`, `rigid_plan.rs:669`, slot table | S | 0.05–0.08 |
| S4 | D1 + D2 over awake ∪ D: the changed list (stamp + append in each writer), `update_refs` and `pose_pack` over it, N-pass fallback on overflow | `world_step_margins.slang:201`, `pose_pack.slang:37`, writers in `world_step.slang` / `world_step_sleep.slang` / `ccd_step.slang`, `rigid_plan.rs:668,1059` | M | 0.08–0.15 |
| S5 | D5 touch scans by collider run (sorted-colliders flag) | `world_step_sleep.slang:294-354`, `gpu.rs` (flag; cleared by `fr_reparent` and collider writes) | S | 0.03–0.05 on the ring; more on gables (506k colliders) |
| S6 | MetalSim and CudaSim on the archive path: awake broadphase, compact archive, touch query. Metal's HOST_S(26+) slots overlap the large-body list in `gScratchAtomics` (DECISIONS 8ep), so they need their own words first | `engine-metal/src/sim.rs:214`, `engine-cuda/src/lib.rs:296`, `world_step_sleep.slang` `#if` guards | L | 0 in Chrome. MetalSim 28k settled 1.5–1.9 → about 0.5; native and CUDA rankings then match the product |

Each step's test is the A/B named in its row of §2.1, run from the same saved state
(`save_state` / `debug_step_until`):
- the reference run twice, to catch the reference's own spread;
- buffers compared with `f32::to_bits`;
- lists compared as multisets where today's order is atomic.

The scene must hit the case each step touches, and the test asserts that it did:
- a touched sleeper (S5);
- an impulse or command waking a sleeper (S4);
- a step with sleep candidates (S1);
- awake fractions on both sides of the threshold (S2);
- a table-size change (S3).

## 6. Risks and questions, with the recommended answer

- **Q1. Build the stable resting store anyway, to be lossless against the carry?**
  **No.** The product's behaviour is the archive (2026-11-02). Against today's default R is
  already exact. A1 only reproduces MetalSim's and CUDA's carry, which S6 retires.
- **Q2. Move MetalSim and CUDA to the archive path (S6)?** **Yes, behind a switch, default
  off.**
  - It changes those hosts' woken pairs from the carry's rows to cold re-formed ones, so
    turning it on is the owner's call.
  - Without it, native and Modal benchmarks rank a carry cost the product does not pay.
    "CUDA on Modal is the target" for A/Bs.
- **Q3. Ship the ring pre-settled?** **Yes, as content behind `?settled=1`.**
  - A tool settles the ring once with the page's solver and writes the poses, all asleep.
    That is fixing it at the source, `AGENTS.md`.
  - It removes the 7.7–30 ms load transient, the page's worst peak with sleep on.
  - It is not a physics change: the same solver runs from a different initial state. The
    owner decides the default, because it changes what the first 3 s show.
- **Q4. Is ≤ 8 ms reachable on the ring page?**
  - With sleep on: yes for the rigid side, which is 1.3–2.4 ms. The car's explicit frame
    (5.5–12.5 ms) is the work to do next.
  - With `sleep=0`: not with any known lossless change. The rigid side alone is about
    9.2 ms after the backend-gap list.
  - Recommend that the peak gate's ring row use the product configuration (sleep on), and
    keep `sleep=0` as a stress row.
- **Q5. Should `uniform_rest_wanted`'s hysteresis stay a fixed fraction?** Re-derive it from
  S0/S2's Chrome sweep: the crossover depends on the walk cost per entry, not on a fraction.
  This is lossless either way (same pairs), so decide it by the measurement without asking.
- **Risk: D's completeness.** A writer missing from D makes D1/D2 skip a changed body.
  - Mitigation: in the test build, D's pass runs alongside the N-sized pass and asserts no
    write outside D.
  - The full pass stays the control and the overflow fallback.
- **Risk: Metal host slots (S6).** HOST_S(26+) is WGSL-only today. Moving the large-body list
  is a prerequisite: run `engine-metal vehicle_parity` and the Metal slice tests after it.

## Not verified here

- No GPU run was made for this document.
- From the code only: the per-pass sizes and the claim that no row-sized pass scales with
  sleepers on the default path.
- Estimates, not measured individually (S0 measures them): the O(N) passes' times, B on
  the ring, D7's share, the brick counts a car wakes, and MetalSim's floor.
- The Chrome rigid times with the ring asleep (0.6–2.4 ms) are from 2026-11-07
  (`brick-ring-drive.md`), before later merges.
- Assumed: the explicit car adds no rigid kinematic bodies, which would turn the awake body
  passes and the uniform rest pass off. The coupling uses impulse records, but `has_kinematic`
  was not read back on a live page.
