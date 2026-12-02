# `world.poll` on the ring: where 2.4 ms went, and `flags 0x100`

2026-12-01, M3 Max, `brick-ring-drive.html?car=sedan&auto=1&sleep=0&timing=step` (110,440
awake bricks, one car), release web build, Chrome through `tools/webgpu-profile/run.sh`
(`--warm 8 --secs 20 --trace 0`). Native twin: `brick_ring_drive_probe` with
`RUBBLE_HOST_PROFILE=1 BR_POLL=1` (it polls like the page: `poll_coalesced`, never waits, and
prints each host span's median, mean and max).

## Result

`world.poll` is host work that scales with the awake bodies, not a GPU wait. Of its 2.3 ms, 2.0
is `World::frame` turning the step's 110k pose records into one move event per body (`frame.moves`
1.5 ms, ordering the records `frame.records` 0.47 ms), 0.24 is `take` (copying the records out
of the mapped buffer) and 0.12 is `coalesce`.

The page never reads those events. It draws from the GPU's body buffer
(`one-world-render.mjs`: `world.bodyBuffer()`), and its `onFrame` reads only the counters and
the GPU times. So the largest saving is not doing the work: `createBrickRingDrive` takes
`bricksReportMoves` (default `true`, so every other caller is unchanged) and the page passes
`false`, which sets `MoveReports::None` on the bricks. The host still tracks every body (a
test checks that a silent body's `body_transform` is the GPU's pose); it stops building,
sorting and folding 110k events a poll.

JS per rAF frame on the ring in Chrome (median / p90 / max, ms; `out/webgpu-profile/ring-*`):

| Build | JS in rAF | `world.poll` | `frame.moves` | `frame.records` | `take` | `coalesce` |
|---|---|---|---|---|---|---|
| before (spans only), run 1 | 2.81 / 3.16 / 4.50 | 2.29 / 2.56 / 3.07 | 1.51 | 0.465 | 0.235 | 0.115 |
| before, run 2 | 2.84 / 3.20 / 15.9 (one 11.4 ms `coalesce`) | 2.36 / 2.67 / 4.27 | 1.58 | 0.48 | 0.24 | 0.115 |
| before, run 3 | 2.85 / 3.21 / 4.58 | 2.37 / 2.65 / 3.02 | 1.60 | 0.48 | 0.245 | 0.12 |
| after (`bricksReportMoves: false`), run 1 | 2.02 / 2.34 / 3.03 | 1.66 / 1.82 / 2.44 | 1.08 | 0.415 | 0.14 | 0.005 |
| after, run 2 | 2.30 / 2.99 / 4.39 | 1.72 / 2.43 / 3.07 | 1.04 | 0.46 | 0.155 | 0.005 |

JS per frame fell from 2.8 ms to 2.0 to 2.3 ms (median) and the maximum did not get worse. The
GPU step is unchanged (17.1 to 17.4 ms: the page is GPU-bound at 60 Hz). Two runs per side
over the same wasm builds swapped in turn; run to run the median moves by 0.1 to 0.3 ms, so
read the after rows as "about 0.5 to 0.8 ms less", not as a precise figure.

What is left (1.7 ms) is the per-body bookkeeping in `World::frame`, which the page does not
consume either but the World's other consumers do (queries, kill bounds, the resync diff,
debug draw): `last_transform`, `last_solver` and `last_asleep` are written for every moved
body into a 300-byte `BodySlot`, so each body costs several cache lines.

## Findings along the way

- **Every brick moves every step.** With `sleep=0` the GPU's moved list holds all 110k
  awake bodies, and 0 of 52,900,761 records were bit-identical to the previous delivered pose
  (checked in a temporary counter, removed). So "read back only what changed" has nothing to
  skip here: the poses really do change in the last bit each step.
- **Two steps in one poll cost 11 ms.** When two steps' frames landed in one poll (a 120 Hz
  step with a 60 Hz page; the ring's GPU-bound 17 ms step never does this), `coalesce` folded
  each body through a `BTreeMap`: 11.3 ms for two steps of 110k (best of 20, the ignored test
  `coalesce_two_ring_steps`). It is now one linear merge of the two body-ordered lists:
  2.0 ms including cloning the inputs. One run above caught it once: the 11.4 ms `coalesce`
  maximum, which is why that run's JS maximum is 15.9 ms.
- Natively, ordering the records allocated a 40-byte `Option` per slot (5 MB) and a second
  vector every frame; with 4 bytes a slot it is 0.54 ms against 1.83 ms natively. In Chrome
  (wasm memory stays committed) it is neutral (0.42 against 0.47 ms), so it is kept for the
  native hosts only.
- A `#[repr(C)]` hot-first `BodySlot` layout made `frame.moves` four times slower natively
  (8.0 against 1.9 ms) and was dropped.

Native, the same spans (ms, median; the machine is shared so absolute values wander by a
factor of up to 2 between runs):

| Span | before | after, all bricks report | after, `BR_MOVES=none` |
|---|---|---|---|
| `world.poll` | 4.95 | 2.52 | 2.23 |
| `frame.moves` | 2.27 | 1.60 | 1.30 |
| `frame.records` | 1.83 | 0.54 | 0.58 |
| `take` | 0.58 | 0.27 | 0.27 |
| `coalesce` | 0.39 (max 4.4) | 0.25 | 0.004 |

## Proof the outputs are the same

- `events::tests::merged_moves_equal_the_map_fold_on_random_steps`: 300 random runs of 2 to
  5 steps (unsorted lists, repeated bodies, sleep/wake flags, first reports, empty steps):
  the merge equals the old `BTreeMap` fold, field for field.
- `pose_order::tests::records_come_out_in_body_order_as_before`: the new ordering equals the
  old placement byte for byte over dense, sparse, sorted and out-of-range lists.
- `tests/move_reports.rs`: a silent body is absent from frames and still tracked.
- `engine-world` tests `outputs` (coalesced polling, resync after dropped frames),
  `kill_bounds`, `host_state`, `queries` pass.
- A byte-for-byte comparison of two whole GPU runs is not possible: native wgpu worlds are
  not bit-reproducible run to run. The two changed pieces are pure host functions, so they are
  compared against their old selves on the same inputs.

## `flags 0x100` is `OVERFLOW_WARM_HASH`

Bit 0x100 (256) is `OVERFLOW_WARM_HASH`: the warm-start hash's 64-slot linear probe ran out
while recording a previous-step manifold (`insertWarmRecord`, `world_step_warmstart.slang`). It
is raised by the GPU and read by `World::frame`, which fails the poll with "capacity overflow
(flags 0x100); raise the WorldCapacity".

**The message is wrong: no `WorldCapacity` field fixes it.** The table is sized by
`rigid_plan::warm_hash_slots`: `max(prev_contacts / 2, 4 x bodies, 1024)` rounded up to a power
of two (four words a slot), capped by the contact capacity. The guess behind it is "about
2 slots per manifold". On the ring that guess fails as the wall collapses (native probe,
`BR_CAR=sedan BR_FAR=1`, the same overflow as the page's at step 1000; the page's was step 924):

| Sim time | contact points | manifolds | slots | load |
|---|---|---|---|---|
| 1 s | 1.17 M | 214 k | 1,048,576 | 0.20 |
| 12 s | 1.06 M | 269 k | 1,048,576 | 0.26 |
| 13 s | 1.035 M | 280 k | **524,288** (contacts / 2 < 524,288, so the 4 x 110k bodies floor) | 0.53 |
| 16.7 s | 0.935 M | 299 k | 524,288 | 0.57 -> overflow at step 1000 |

Points per manifold fall from 5.5 to 3.1 as the bricks scatter, so contacts / 2 stops tracking
manifolds, the table halves, and a load of 0.57 with a 64-slot probe is near-certain to fail
for 300k inserts (my estimate from linear-probing theory, not measured: a probe limit of 64 holds
up to a load of about 0.45 at this many inserts).

Are results affected once it is raised? The warm-start of the manifolds that failed to insert is
lost (they restart cold for that step); no contact is dropped. The engine does not carry on
silently: `World::frame` turns the flag into an error and the page stops. That is the AGENTS.md
behaviour (fail with a clear error), only the advice in it is wrong.

Check: the same native run with `BR_HASH=manifold` (the page's `?hashInsert=manifold`: heads
sized `4 x contacts` up to 2^21) gets through 20 s (1,170 steps) without the flag. That is a
different, slower-to-clear table mode, not a fix I adopted.

**Not fixed here**, deliberately: the size is decided in `engine-exec/src/rigid_plan.rs`
(`warm_hash_slots`, `host_words`), which another agent is editing, and it is shared with the
Metal and CUDA backends (`engine-metal` calls the same function). The fix to make there:
size the record table from the manifold count (`StepCounters::manifold_count`, load at most a
third: `3 x manifolds` rounded up to a power of two), keep the `contacts / 2` and `4 x bodies`
floors, stay within the region `constraint_id_words` already reserves (its bound is the
same function at the capacity's maxima: 1,048,576 slots for the ring, enough for 300k
manifolds), and fix the message to name the hash, not `WorldCapacity`. `set_plan_hints`
(the poll path) updates contacts and colours only, so it must carry the manifold count too, or
the table sizes from a stale one.

Box Pile 32k (native Metal, `flags=0x100` once at step 400): not run. By the same formula its
floor is 4 x 32k = 131,072 slots, which a pile of 32k boxes with about 3 manifolds a body
(100k) loads at 0.76, so this is the likely cause; unverified.

## Not done

- The remaining 1.0 ms of `frame.moves` (bookkeeping per body). The way to take it: keep the
  last pose of every body in a dense slot-indexed array beside the slots (8 MB, written in slot
  order) instead of inside each `BodySlot`; 43 use sites in 8 files.
- A kill-bounds test on the GPU, which would let `readback_poses = false` (no pose readback at
  all; the field exists) apply to the ring page. Slang kernels were not mine to edit.
- A release `build-web.sh` build and the Chrome peak gate: the numbers above are from the
  release world wasm (`wasm-pack ... --release`, the doc's Build section) on this page only.

## Warm hash sizing fix (`claude/warm-hash-sizing`)

**What is keyed.** One record per previous-step *manifold* (`insertWarmRecord`: key =
`pairWarmKey(colliderA, colliderB)`, a murmur3 finalizer; four words a slot: claim = manifold + 1,
both colliders, run start | length). Contact points are not keyed. The table is cleared and
rebuilt every step (`contact_hash_clear`), so no record outlives a step and the table may change
size between steps with no hysteresis. A lookup (reuse, persistence) probes from the key's slot to
the first EMPTY and takes the minimum run start of matching colliders, so its result does not
depend on the table size, only on whether every insert succeeded.

**Measured safe load.** Linear probing with the real `pairWarmKey` over neighbour pairs, 64-probe
limit, 6 seeds a size (a Python model of the kernel, not the GPU): zero failed inserts up to load
0.50 at 131,072 and 524,288 slots; first failures at 0.55 (1 in 6 runs at both sizes), 6 at 0.60
for 524,288 slots, 69 at 0.65, 418 at 0.70. The ring's real failure at 0.57 agrees. The rule keeps
the load at or below 1/3, which leaves 1.5x growth in the manifold count (it arrives a step late)
before the first failures.

**New rule** (`rigid_plan::warm_hash_slots`, record mode): `pow2(max(contacts / 2, 4 x bodies,
3 x manifolds, 1024))`, at most `max_record_slots(capacity)`: the table `constraint_id_words`
always reserved (half the contact capacity, at least 4 x the bodies, within the id region), so
memory is unchanged. The previous step's manifold count is `last.manifold_count` (the plan's own
input); `WgpuSim::set_plan_manifolds` (called by `World::frame` beside `set_plan_hints`) carries it
on the pipelined path. The ring's late state (299k manifolds, 0.935M contacts) keeps 1,048,576
slots instead of halving; the unit test `record_hash_follows_manifolds_not_points` pins this.

**Explicit limit.** More than about 0.4 x `max_record_slots` live manifolds (ring110k: 1,048,576
slots, about 420k manifolds; failures begin near 575k) still raise `OVERFLOW_WARM_HASH`. The bound
is `WorldCapacity::max_contacts` (and `max_bodies`), and the error now says so: "the warm-start
hash is full (OVERFLOW_WARM_HASH): ... raise max_contacts".
