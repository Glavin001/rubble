# Applying contact hits: the self hits and the car-to-car levels, split by measurement (2026-12-01)

Branch `claude/hit-application`, based on `origin/claude/vehicle-architecture`. The early
measurements were taken before the one-pass levels (1a34845f9). The levels split was taken again
after it, and the result is on top of it.

Car: the generated sedan (`out/gen/sedan_new`). States: the scenario matrix's portable fixtures.
Backend: CUDA on Modal (T4), strict floats (`ENGINE_CUDA_FMAD=0`), with the levels fix on in both
halves (`RUBBLE_REPLAY_PERF_SET=268435460`) wherever the levels kernel must run.

## Verdict

**Built and kept, on by default with no switch: the levels' two-body slots and partners in one
pass (`lvSlotTable` in `explicit_beams_fleet_once.slang`).**
- It is bit for bit on all 29 matrix rows against the older levels path, which is an independent
  implementation of the same physics.
- It is faster where cars pile up:

| row | change a frame (CUDA T4, 29 rows, table off against on in one container) |
|---|---|
| pile32 | 72.65 → 69.25 ms, **−4.7 %** |
| mountain20_t7 | 64.65 → 63.21 ms, **−2.2 %** |
| pile8_s | −1.5 % |
| derby20_t5 | −1.0 % |
| every other row | within ±0.4 % (noise) |

**Not built: the self hits' path.** The split shows the hits' own work is short ALU chains and
the residual's phases, not barriers or order. The coordinator's decision, on the prediction then
(−5 to −10 µs a substep, −0.8 to −1.6 % of pile8, under the brief's 3 %), was not to build it.

That prediction counted the fill and the round only. The corrected split (§2.1, §3) adds the
residual pass's phases that the sedan does run: about 13 µs a substep of pure work, plus their
adds. A restructuring that reaches into those phases should be predicted again before it is
ruled out.

**Side findings:**
- `explicit_replay --ab-profile` timed its per-kernel table with the snapshot's flags on both
  halves. It is fixed here by cherry-picking 2bf8c5453 (§4).
- **The generated sedan's self contact is dissipative.** Its hits take the residual pass on the
  (hit, role) lanes (`hitRolesOn` is true; measured, §2.1). car-step-depth §9.1 and §10 read it as
  not dissipative, and that is wrong. That doc's account of `PERF_SELF_HITS_LOCAL` being inert
  needs another look.
- The force-twice "mismatch" was the measurement's own side effect, not an engine defect (§3).

## 1. How it was measured

**Do twice in one launch, never skip.** Each part of a dispatch was run a second time in the same
launch. Where the part writes order-free integer sums, the second copy's values are scaled by a
runtime 0, so it does the same atomics and leaves the same state.
- The bits are in the second measurement word (`HA_M`), from `tools/hit-application/measure.diff`.
- `explicit_replay`'s new switch `a2=MASK` sets the bit on one half only, so both halves run in
  one container from one state. Three rounds of 10 frames of 34 substeps each.
- Each part's cost is the change of its kernel in the per-kernel table, divided by 34, in µs a
  substep.
- The second copy runs with warm caches, so every number is a **lower bound** on the part's cost.
- Every bound was bit for bit except the force twice (§3).
- Scripts: `tools/hit-application/run-bound.sh`, `parse.py`, `census.py`.

**Censuses.** `RUBBLE_REPLAY_SELF_CENSUS=1` with bit 2^20 (self) or 2^21 (levels) counts over 10
frames from each row's state.

## 2. The split

### 2.1 Self hits: the members' rest dispatch (`selfApply` on the generated sedan)

The sedan is two-body and dissipative, measured with the census's flags: `selfTwoBody`,
`selfResidual` and `hitRolesOn` are all true on every car. Its hits run:
1. one round (no scan, car-step-depth §10), each lane computing its hit's force and its §37
   position step;
2. `selfResidualRoles`'s seven phases, each followed by a barrier:
   - 0: the first pass's adds, a (hit, role) a lane;
   - 1: the roles' accelerations;
   - 2: the residual r, a hit a lane;
   - 3: its adds;
   - 4: the accelerations with B;
   - 5: the total with its guard;
   - 6: the total's adds, the log and the merge.

`selfAddOne` does not run on this path.

Census, per car-substep:

| row | hits (most) | (hit, role) items | distinct nodes | beam entries a node | hits with a force |
|---|---|---|---|---|---|
| pile8 | 32.1 (74) | 128 | 76 | 18.1 | 84 % |
| pile32 | 18.9 (47) | 76 | 51 | 18.7 | 83 % |
| headon | 12.6 (17) | 50 | 39 | 18.4 | 78 % |
| clash8 | 12.1 (18) | 48 | 37 | 18.7 | 82 % |
| mountain20_t7 | 26.1 (38) | 104 | 66 | 18.6 | 84 % |

Every car-substep in a pile has hits.

How the work is laid out across lanes:
- The fill (`hitFbFill`) runs one (hit, role) a lane. Each lane walks its node's ~18 beam entries
  4 loads at a time, about 5 dependent load rounds after 3 address loads.
- The round runs one hit a lane, which is 1 to 3 warps. Each lane does a chain of strict-float
  arithmetic: 4 accelerations in a loop that is not unrolled, the reduced mass, and
  `contactResponse`.
- The hits are spread over the lanes, not serial in a few.

Do-twice bounds, µs a substep:

| part | pile8 | headon | mountain20_t7 | pile32 |
|---|---|---|---|---|
| the beam forces' records (`hitFbFill`) | 8.0 | 7.8 | 8.0 | 10.9 |
| the force round (`selfTwoBodyForce`, duplicated without its position step) | 11.6 | ≈ 12 | 11.4 | 8.3 |
|   of it: the 4 accelerations | 2.3 | 2.4 | 2.1 | 2.0 |
|   of it: the inverse masses | 1.0 | 1.2 | 1.2 | 1.4 |
|   of it: the surface and `contactResponse` | 4.3 | 5.2 | 4.0 | 2.8 |
| the residual's pure phases (1, 2, 4, 5; `hitRolePhase` / `hitCombinePhase` again) | 13.3 | ≈ 10 | 10.3 | 12.2 |
| `selfAddOne`'s adds (not on this path: the bound was a no-op) | — | — | — | — |
| 4 barriers (the residual phases') | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |
| the prologue (list state) and the list save | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |

"≈ 0" means within ±0.7 µs.

(An earlier version of this table had 14.0 µs for the force round on pile8. That duplicate
called `selfTwoBodyForce` again, which also applied each hit's position step a second time (§3),
so it was not a pure duplicate. The row above is re-taken with the pure duplicate, bit for bit on
all five rows. Its parts, 2^0, 2^1 and 2^2, were pure duplicates inside the core and stand.
headon's ≈ figures share a profile line with clash8, both at t 0.7.)

So the hits' own measured work is about 33 µs a substep on pile8 (T4): the fill 8, the round
11.6, and the residual's pure phases 13.3, plus the adds' phases 0, 3 and 6, which were not
bounded. Against that, the dispatch takes 58.7 µs (Mac,
car-step-depth §8.3) or 66 (T4, substep-stages). The rest of the dispatch is its cold start:
- the launch's fixed 6–10 µs (substep-stages §0);
- first touch of the hit records and nodes.

Restructuring the work cannot remove that.

The form that would reach this part's floor, and why it was not built:
- Move each node's acceleration and inverse mass into the fill lanes, which run in parallel.
- Have the round read one level of records.
- Issue the fb walk's loads 8 to 12 at a time.

That form is lossless and the same arithmetic in the same order. Its reach is the loop and
inverse masses (3.3 µs), part of the record chain, and part of the fill's rounds: −5 to −10 µs, or
−0.8 to −1.6 % on pile8, about −2 % on headon, and under 0.5 % on pile32. Under the brief's 3 % on
pile8, so the coordinator's decision was not to build it.

### 2.2 Car-to-car: the levels kernel (`fleetLevelsOnceTry`)

Census, per group call:

| row | hits T (most) | owners with hits H | path |
|---|---|---|---|
| pile32 | 167.6 | 21 | the lanes' way; never `lat` |
| mountain20_t7 | 33.3 | 3.9 | the lanes' way |
| clash8 | 2.9 | 1.2 | the lanes' way |
| headon | 3.0 | 1.2 | the lanes' way |
| pile8 (t 8) | 0 | 0 | no car-to-car hits in this state |

Every hit is two-body. `vvStagedHit` returns at once because the sedan is not dissipative, so the
residual staging does nothing.

Do-twice bounds, µs a substep:

| part | pile32 | mountain20_t7 |
|---|---|---|
| the lane's hit found and worked out (staging), whole | 152 | 53 |
|   of it: the masses with the two-body slot (`flSlot`'s walk of the owner's adjacency, 2 dependent loads an entry) | **68.7** | **47.5** |
|   of it: the accelerations and the response | 17 | 15 |
|   of it: the triangle | 4.7 | 4.1 |
|   of it: the hit test (clip or vote) | ≈ 0 | 13 |
| the partner masks (one lane an owner walking its adjacency) | 4.2 | 12.3 |
| the snapshot | ≈ 21 | ≈ 0 |
| the adds | ≈ 35 | ≈ 0 |
| relaxation rounds (before 1a34845f9; gone on this base) | 136 | 20 |

The pile32 and mountain20_t7 values for the slot walk, staging and partner masks are on the
one-pass base. The others were taken before it, and that part of the kernel did not change.

Before the change, pile32's levels kernel was 17.0 ms a frame, 500 µs a substep, on the one-pass
base. The largest lossless item is the slot walk, which every hit's lane does on its own.

## 3. The force computed twice (resolved: the measurement's side effect)

Bit 2^16 made `selfRound` compute each self hit's force a second time by calling
`selfTwoBodyForce` again. That A/B was not bit for bit on any row, although a census showed the
two copies' forces equal word for word.

The cause, found by the coordinator's separate agent (`origin/claude/build-dependent-result`,
b6337f3c5, `docs/measurements/build-dependent-result.md`): `selfTwoBodyForce` is not pure. Through
`selfTwoBodyCore(..., shifts = true, ...)` it also applies the hit's §37 position step (`shiftAdd`)
on a dissipative surface, and this sedan's is dissipative. So the duplicate stepped every hit
twice.

The engine is right and nothing changes in it. The measurement patch now duplicates with
`shifts = false`, and is bit for bit on all five rows.

Rule: a do-twice bound duplicates only pure work. Check the call for atomics, stores and `out`
parameters first. Two of my bounds were affected:
- the force round: re-taken, §2.1;
- the adds' bound (2^17): it guarded on `!hitRolesOn`, so on this sedan it was a no-op. It is
  removed from the table.

`tools/hit-application/force-twice-repro.md` keeps the original note, marked resolved.

## 4. The `--ab-profile` tool bug

`explicit_replay`'s profile (`PROFILE_SPLIT=1` on `run.sh --cuda`) restored the fixture's snapshot
before its timed frames and before its per-kernel table, without setting the switch again. The
snapshot holds the planner's words, the perf flags among them, so **both halves of every
per-kernel table, and of its GPU-frame line, ran the snapshot's flags.** The matrix's frame times,
its verdict and its bit-for-bit check were not affected: they set the switch after every restore.

- I found it here: a do-twice bit showed 0 µs in the table and +14 µs once the switch was set
  again.
- It was fixed independently on `claude/hoisted-fleet` (2bf8c5453). That commit is cherry-picked
  here as 7747ac0f9, so the merge does not conflict.

Void as a result: every on/off per-kernel table from `run.sh --cuda SWITCH` with `PROFILE_SPLIT=1`
before that fix. Measurement words applied to both halves, such as `RUBBLE_REPLAY_A2` and
`AB_PERF_BOTH`, were unaffected. Named instances:
- car-step-depth §9.1's member-kernel on/off pair (12.680 / 12.678).
- §10's "time-only bound of the scan" member-kernel pairs. These came from `A2` on both halves
  compared between runs, so they stand as between-run numbers. They are not void, but they are
  noisy.

## 5. What was built: the slot table (`lvSlotTable`, `lvSlotSeed`)

Before the lanes work out their hits, one pass over the listed owners' adjacency entries does the
following:
- It splits the entries between the lanes: `LANES / H` lanes an owner, each entry once.
- Each entry whose partner is a group member puts its index into a workgroup table (owner j,
  partner's member rank) by atomic minimum. So the table holds the first matching entry, the one
  `flSlot`'s walk finds.
- Each entry ORs its partner bit into the owner's masks, by `fleetLevelsOnceTry`'s rule.
- Then a lane an owner writes the masks to `gsPart` as the walk did. The walk loop runs zero times
  when the table exists.

Each hit's lane then reads its partner's member rank and the table entry, and sets `flSlot`'s
kept value to (va, vh, that entry's slot). Its `vvSplitPoint` calls read the slot without the
walk: the same entry, the same slot. That entry's slot is clamped to the room, or 0 when there is
no match.

When it does not apply, the walk runs as before:
- a partner that is not a member;
- a table that does not fit (1 + H·k + 2H words of `gsCount`, which is free once the owners' count
  is read; at most 1,184 words);
- hits past the lanes (`lat`).

Costs and limits:
- No new workgroup storage.
- Two functions, each called from one place.
- The predicted Chrome compile of `split_grouplevels` goes from 8.5 / 8.7 s to 8.6 / 8.8 s
  (the cap is 10 s).
- `compile_cost --check`, `--dup-check`, `inline_budget.py`, `fanout.py --check` and `check.py`
  all pass with no line raised.

## 6. Proof and checks

- **CUDA, bit for bit against the older levels path** (`run.sh --cuda perf=268435460`, 29 rows,
  strict floats): PASS, every row bit for bit. The halves are the levels-once module with the
  table against `fleetLevelsAny`.
- **CUDA, the table's own A/B** (a temporary measurement gate, `a2=16384`, 29 rows, not
  committed): PASS, every row bit for bit, timings as in the verdict.
- **New permanent test:** `levels_once_offsets_gpu::levels_once_slot_table_many_partners_is_bit_for_bit`.
  Nine cars driven together on a 3 × 3 grid, so owners have several partners. Levels-once with the
  table, against the older path, every state word, 40 frames.
- **Mac, wgpu suites: not run.** These are `levels_once_offsets_gpu` (with the new test),
  `fleet_contact_gpu`, `group_split_gpu`, `explicit_contact_gpu` and `explicit_loop_cap`.
  - The Mac's GPU was wedged from about 22:50 local by another agent's runaway kernels, according
    to the coordinator. Every job hung or hit its time cap waiting on the lock. Per the
    coordinator, any Mac result from then on counts as not run.
  - One result came in before the hangs were noticed. The new test reported a single word,
    `misc[43936]` (0x1 against 0x0), different at frame 26 of 40 between levels-once with the
    table and the older path, with nothing else different. It is unconfirmed: it ran in the
    wedged window, and a control run with the table off never got the GPU.
  - That word is car 2's `VV_FLAGS.x` ("too big for the vehicle grid"), found from the layout:
    `vvVeh` is record 10968, and 10984 is car 2's record 4. It belongs to the vehicle-contact
    plan's records, which are planning state: which vehicle overflowed a bucket first can differ
    between two runs of one path. The lab's verdict and the CUDA replay's both mask those records
    (`vv_record_words`), and this test did not. The test now masks them as they do (101d1ffd3).
  - The same nine-car scene on CUDA (`examples/many_partners.rs`, Modal T4, 300 s container cap,
    strict floats): it terminates, with every frame's kernel status clean. All 40 frames of 17
    steps are bit for bit between levels-once with the table and the older levels path, with the
    plan's records masked. A frame takes 13.7–24 ms with the table and 24–95 ms on the older path.
  - The Mac hangs in this window (blocked in `Device::poll`) were another agent's stale-layout
    replays leaving kernels running on Metal, per the coordinator.
  - The slot table's loops:
    - 1202, the table's clear: q < H·k + 2H ≤ 1,183 by the fit check, step LANES.
    - 1203, the adjacency entries: e from the owner's first entry to the next owner's, step
      LANES / H. The same data-given bound as `flSlot`'s walk (181) and the partner loop (438)
      it replaces.
    - 1204, the masks: q < H ≤ 64.
    - All three are `EB_END`, so they are capped and draw from the frame's pass budget, with the
      loop-cap status bit. No barrier sits inside any of them.
    - No probe or while loop.
  - The Mac suites need a clean re-run before the default is accepted.
- **Chrome: not run yet** (Mac GPU). Module validation is pending; the browser WGSL is generated
  in `out/browser-wgsl`. Also pending: one frame-locked bit-for-bit A/B on the 8-car mountain
  with `--ab 268435460`.

## 6a. On the merged tree with the hoist (c33088097 merged, 2026-12-02)

The base now includes hoisted detection, the fixture layout check and the cold-pipeline guard. The
29 CUDA rows were run with the levels fix and `RUBBLE_REPLAY_PERF2_SET=1` (the hoist) on both
halves, strict floats:
- **Against the older levels path** (`perf=268435460`): PASS, every row bit for bit.
- **The table's own A/B** (the temporary gate again, not committed): PASS, every row bit for bit.
  - pile32: 72.33 → 69.11 ms a frame, −4.5 %.
  - mountain20_t7: 64.99 → 63.64 ms, −2.1 %.
  - pile8_s −1.5 %, derby20_t5 −1.3 %.
  - Every other row within ±0.8 % (apart4 +0.8 %, noise; no row slower with the table).
- I could not confirm that the hoist engages in these replays. Its own A/B on pile32 (`--ab-switch
  hoist`) was +0.0 %, with the same launches each way.

## 7. Owed: the Mac rungs (run when the Mac's GPU is clear)

From `engine/`, one GPU job at a time, each under `alarm 300` (the test binaries take the GPU lock
themselves; never wrap them in `with-gpu-lock.py`):

```bash
# the five wgpu suites, one binary per lock hold, then Chrome's module validation
bash tools/hit-application/mac-rungs.sh          # log: out/logs/mac-final.log (EXIT lines; 142 = the 300 s cap)
# (by hand, one of them:)
cargo test --profile fast --no-run -p engine-webgpu --test levels_once_offsets_gpu
cargo run -q --profile fast -p engine-webgpu --bin kernels
(cd crates/engine-webgpu && perl -e 'alarm 300; exec @ARGV' ../../target/fast/deps/levels_once_offsets_gpu-<hash> --test-threads 1)
# the same for fleet_contact_gpu, group_split_gpu, explicit_contact_gpu, explicit_loop_cap

# Chrome's module validation (the browser WGSL: cargo run -q --profile fast -p engine-webgpu --bin kernels -- --browser-wgsl out/browser-wgsl)
python3 scripts/with-gpu-lock.py --limit 300 -- env EXPLICIT_WGSL_DIR=out/browser-wgsl EXPLICIT_WGSL_MODULES_ONLY=1 \
  node --experimental-websocket crates/engine-webgpu/explicit-wgsl-check.mjs

# the one frame-locked bit-for-bit A/B on the 8-car mountain (after the web build:
# RUBBLE_WEB_PROFILE=fast RUBBLE_WEB_PARTS="kernels world" bash scripts/build-web.sh, and
# crates/engine-webgpu/__mods/sedan_new linked to out/gen/sedan_new); the mask flips the levels
# once with offsets (the slot table) against the older levels path
LIMIT=300 tools/vehicle-lab/run.sh --probe --locked --ab 268435460 --abUntil 40 "m8:mode=mountain&cars=8&terrain=ledges&timing=step&car=gen"
```

A failing suite or a differing A/B sample blocks the merge. A sample's state is saved to
`out/chrome-ab/` for `tools/explicit-2khz/fast-check.sh perf=268435460 FILE`.
