# Contact detection hoisted out of the substep loop: bounds, validity at the peak, design (2026-12-01)

Branch `claude/hoisted-detection` (from `claude/vehicle-architecture`). The question: the explicit
vehicles' frame (34 substeps of 1/2040 s) re-detects contact every substep (self-collision's walk
and pair listing, the car-against-car fleet front of nine to ten dispatches). Does detecting once
per frame, with a fixed inner loop of "integrate, test kept pairs, apply hits", give the multiple
the 8 ms peak target needs, losslessly?

## 0. Decision first

**The hypothesis is partly falsified. Do not build step 1 yet (task 4's gate is not met).**

- Detection is not most of the frame. With detection removed from substeps 1..33 for *both*
  contact kinds (a time-only bound, results differ), the frame falls 1.45x on `pile8`, 1.49x on
  `pile32`, 1.21x on `clash8`, 1.26x on `derby20_t5`, 1.47-1.69x on the 20-car mountain (CUDA T4;
  2.0-2.1x on the mountain if its surface-contact pipelines, which the bound does not touch, are
  left out). The gate was 1.8x on `pile8` and the 20-car mountain; `pile8` misses it on every
  backend measured (Mac wgpu, car-against-car only: 1.39x).
- What remains is (i) each car's own step, a workgroup a car, 330-670 us a substep in two
  launches (33-77 % of every bounded frame), and (ii) the contact levels (CUDA `pile32`: 37 of 69
  ms in the bound; on the Mac with the levels-once offsets fix much less). Self-collision's
  detection is already hoisted today (a Verlet list, `pairReuse*`): forcing one build a frame saves
  only 0-5 ms a frame.
- "Detect once a frame" is not lossless at the peak with any useful margin. At the worst moments
  a point moves 1.4-3.5 cm a substep relative to its partner triangle (20-car mountain peak, p50
  to max); holding a list for 34 substeps needs a 45-110 cm margin. Measured exactly (the oracle,
  §2): `pile32` car-against-car needs 5 rebuilds a frame at a 10 cm margin (2.8x today's pairs),
  self-collision 3 (2x pairs). A practical sound trigger roughly doubles the rebuilds.
- So the architecture is still right in shape (one kept candidate list, rebuilt on a GPU-side
  trigger every few substeps, a short fixed inner loop) and is worth about 1.2-1.4x on the peak
  rows after validity costs, lossless. It does not reach 8 ms on its own. The 8 ms peak also
  needs the car's own step at its floor (32-37 us a substep, measured by the floor kernel) and a
  shorter levels chain; the latter has a results-changing option that is the owner's (§5).

Verified facts are marked (measured); estimates are marked (inference). Every bound below is a
**time-only bound: its results differ from today's and are never reported as results.**

## 1. The bounds (task 1)

### 1.1 How they were made

Measurement switch `RUBBLE_HOIST_BOUND=MASK` (the patch is `tools/hoisted-detection/bounds.diff`;
it is not in the default build). Bits in the parameter copies' ablate word, which only `EB_ABLATE`
builds read otherwise:

- **1, car against car hoisted ("reuse").** Substep 0 runs today's fleet front (scans, owners'
  parts, triangles and points, grids, sorted copy, both prefixes, walk, pairs, throttles). On
  substeps 1..33 the schedule (`group_split_ops`) keeps only the pairs dispatch (part 8) and the
  levels; the levels' end (`flOwnerEnd`, `flArgsZero`) keeps the owners' counts, listed pairs and
  the pairs' indirect arguments until the frame's last substep. So substeps 1..33 run the exact
  tests on substep 0's listed pairs ("reuse", not "skip": the tests and levels still run on real,
  slightly stale, pairs). Needs `PERF_FLEET_KEEP` off (the kept candidates would move the tests to
  the grids' dispatch).
- **2, self-collision hoisted.** `pairReuseDecide` builds on substep 0 and reuses on 1..33 whatever
  the spread criterion says; the walk dispatches of 1..33 are dropped.
- **3 = both. 7 = both, plus the levels skipped** (the levels' dispatch runs only its owners' end;
  hits are not applied: an upper bound for an order-free application that costs one launch).
- Baseline rows: "today" is the defaults plus `PERF_LEVELS_ONCE_OFFSETS`; "keep off" the same
  without `PERF_FLEET_KEEP` (the bounds' own baseline).
- CUDA: `tools/scenario-matrix/run.sh --cuda perf=0` with `PROFILE_SPLIT=1`, flags forced through
  `RUBBLE_REPLAY_PERF_CLEAR/SET` (new in `explicit_replay`: a portable fixture carries its maker's
  flags, so `RUBBLE_PERF_FLAGS` does not reach it). Mac: the same rows on wgpu under the lock, one
  round (the Mac GPU was shared by eight agents; its timings are noisy).
- Car: the generated sedan from this branch's generator; states from `run.sh --make` here
  (`mountain20_t12`, `derby20_t5`, the peaks) or copied from sibling worktrees made today.
- The 20-car rows of the matrix have **surface contact on** (full fidelity); the Chrome pages ship
  with it off. The bound does not touch the surface pipelines, so the 20-car ratios are given with
  and without them.

### 1.2 Results, CUDA T4 (ms a frame of 34 substeps; directional timing, one container a run)

| row | today | keep off | (a) car-car | (b) self | (c) both | (d) both, no levels | (c) gain | (c) gain, no surface |
|---|---|---|---|---|---|---|---|---|
| pile8 | 21.7 | 25.5 (noisy) | 16.8 | 23.6 | 14.9 | 14.9 | 1.45x | 1.45x |
| clash8 (surface on) | 27.6 | 27.4 | 23.4 | 26.5 | 22.9 | 22.0 | 1.21x | 1.35x |
| pile32 | 103.2 | 102.5 | 74.1 | 97.8 | 69.3 | 32.4 | 1.49x | 1.49x |
| mountain20_t7 (surface on) | 70.7 | 69.8 | 45.5 | 66.9 | 41.8 | 34.7 | 1.69x | 2.0x |
| mountain20_t12 (surface on) | 85.6 | 85.1 | 61.3 | 81.8 | 58.1 | 56.0 | 1.47x | 2.1x |
| derby20_t5 (surface on) | 58.4 | 54.5 | 46.3 | 54.5 | 46.2 | 34.3 | 1.26x | 1.4x |

(`pile8`'s two halves differ by 10-18 % on the T4 in every run, the first half slower: one-host
warm-up. The table takes the faster half. "No surface": the explicit kernels' timed sum without
the `explicit_surface_*` pipelines. CUDA runs the levels on `split_group` here: 48 ms on today's
`pile32`, where the Mac's levels-once path is far cheaper, so `pile32`'s (d) column overstates what
the levels cost on the Mac and in Chrome.)

Mac wgpu (M3 Max, shared GPU, one round, untimed wall): `pile8` keep off 15.07, (a) 10.83 ms
(1.39x). The Mac's (b)-(d) runs in the first batch hit a bug in the bound itself (the spread
criterion's backoff cleared the list's validity before the forced reuse read it; fixed for the
CUDA runs). The rerun was not made: the owner's instruction of 2026-12-01 moves timing to Modal
(the Mac's GPU is shared by eight agents).

### 1.3 What remains per substep, (c) and (d) (CUDA, us a substep, launches a substep)

| stage | pile8 | pile32 | mountain20_t7 | launches |
|---|---|---|---|---|
| car's own step + members' rest (`selfsplit_member_vv`) | 333 | 668 | 448 | 2 |
| self-collision listed pairs (`selfsplit_pairs_vv`) | 46 | 150 | 103 | 1 |
| car-against-car listed pairs (`split_tests`, part 8) | 21 | 45 | 36 | 1 |
| levels (`split_group`; (d): its end only) | 26 (20) | 1141 (35) | 238 (29) | 1 |
| solo rest (`selfsplit_rest_vv`) | 6 | 6 | 6 | 1 |
| **sum** | **432** | **2010** | **831** | **6** |

Today's frame runs about 13 launches a substep in contact (446 a frame on `pile8`, 139-147 of them
empty). The bound runs 6. The member kernel alone is 33-77 % of what remains: hoisting detection
cannot move it.

## 2. How long a kept set stays valid at the peak (task 2)

Node dumps (`vehicle_lab` `HOIST_DUMP`, 69 states one substep apart) from the saved moments
`pile32` (t 4), `mountain20_peak` (t 15.0, the 20-car mountain's worst whole step of a 20 s run),
`derby20_peak` (t 13.5, the derby's worst vehicle step), `mountain20_t7`, `pile8`; analysed by
`tools/hoisted-detection/validity.rs` (std-only Rust). A list `set(t0, m)` holds every (point,
triangle) pair whose point is within the triangle's box padded by base + m (L-infinity; base =
band 2.5 cm + CLIP_DEPTH 10 cm, the walk's pad without travel); today's tests at t need
`set(t, 0)`. "Exact" is the oracle (`set(t, 0)` inside `set(t0, m)`); the practical triggers are
"pair" (some unlisted pair's build distance minus base is within the point's motion relative to
its triangle's vertices: sound), "translation" (each car's nodes against its mean translation plus
the cars' relative translation: the fleet's `PERF_FLEET_KEEP` reference), "global" (largest
point displacement + largest vertex displacement: Verlet).

**Displacement (cm; p50 / p90 / p99 / max).** Absolute, per substep: `pile32` 1.1 / 1.5 / 2.1 /
2.9, mountain peak 0.1 / 1.4 / 2.1 / 3.0, derby peak 0.04 / 0.3 / 0.7 / 1.2. Relative to the
partner triangle's vertices (pairs in today's set):

| row, kind | 1 substep | 4 | 8 | 16 | 34 |
|---|---|---|---|---|---|
| pile32 car-car | 0.3 / 0.7 / 1.4 / 3.1 | 1.1 / 2.7 / 5.3 / 11.5 | 2.2 / 5.3 / 10.6 / 19.4 | 4.4 / 10.3 / 19.9 / 32.3 | 9.0 / 21.4 / 35.7 / 62.5 |
| pile32 self | 0.1 / 0.3 / 0.6 / 2.3 | 0.4 / 1.1 / 2.4 / 9.3 | 0.8 / 2.3 / 4.7 / 18.4 | 1.5 / 4.4 / 9.0 / 30.9 | 2.9 / 8.8 / 17.8 / 42.4 |
| mountain peak car-car | 1.4 / 1.8 / 2.8 / 3.5 | 5.6 / 7.4 / 11.1 / 12.7 | 11.2 / 14.6 / 22.2 / 25.4 | 22.5 / 29.3 / 44.4 / 50.7 | 47.5 / 62.1 / 94.2 / 107 |
| mountain20_t7 car-car | 1.1 / 1.5 / 1.7 / 1.9 | 4.4 / 6.1 / 6.8 / 7.6 | 8.7 / 12.2 / 13.5 / 15.1 | 17.5 / 24.3 / 26.9 / 29.3 | 37.1 / 51.0 / 55.9 / 59.0 |
| mountain20_t7 self | 0.1 / 0.3 / 0.7 / 1.9 | 0.5 / 1.3 / 2.7 / 7.5 | 1.0 / 2.6 / 5.4 / 14.5 | 2.0 / 5.1 / 10.7 / 26.0 | 4.2 / 10.6 / 21.5 / 52.9 |
| derby peak car-car | 0.02 / 0.08 / 0.2 / 0.7 | 0.1 / 0.2 / 0.5 / 1.5 | 0.1 / 0.3 / 0.8 / 1.9 | 0.2 / 0.6 / 1.6 / 2.7 | 0.4 / 1.2 / 2.8 / 5.3 |
| derby peak self | 0.01 / 0.03 / 0.09 / 0.8 | | 0.05 / 0.2 / 0.6 / 5.3 | | 0.2 / 0.8 / 2.6 / 16.1 |

**Candidates by margin** (pairs listed at a build; today = margin 0, mean a substep):

| row, kind | today | 2.5 cm | 5 cm | 10 cm | 25 cm |
|---|---|---|---|---|---|
| pile32 car-car | 12,095 | 16,494 | 21,367 | 34,267 | 106,738 |
| pile32 self | 117,860 | 145,060 | 173,920 | 236,847 | 509,381 |
| mountain20_t7 car-car | 9,187 | 9,734 | 10,318 | 11,877 | 19,446 |
| mountain20_t7 self | 75,298 | 93,376 | 111,805 | 152,606 | 325,570 |
| derby peak car-car | 3,571 | 5,154 | 7,125 | 11,983 | 34,880 |
| derby peak self | 70,436 | 85,517 | 101,264 | 132,825 | 268,685 |
| mountain peak car-car | 70,142 | 70,425 | | 72,821 | 78,577 |

(The mountain peak's 70,000 car-car pairs barely grow with the margin: torn panels' metre-long
triangles whose boxes cover whole cars. They are a separate problem: a triangle's box is a poor
filter once it is torn; `PERF_FLEET_WALK_BOX` shares such triangles out today.)

**Rebuilds a frame** (greedy over 68 substeps; 34 = every substep):

| row, kind, margin | exact (oracle) | pair (sound) | translation ref. | global |
|---|---|---|---|---|
| pile32 car-car 2.5 / 5 / 10 / 25 cm | 13.5 / 8.5 / 5.0 / 2.5 | 18 / 10.5 / 6.0 / 3.0 | 34 / 17 / 10.5 / 5.0 | 34 / 21 / 13 / 6 |
| pile32 self | 8.5 / 4.5 / 3.0 / 1.0 | 14.5 / 8.5 / 4.5 / 2.0 | 34 / 17 / 10 / 4.5 | 34 / 21 / 13 / 6 |
| mountain20_t7 car-car | 4.0 / 3.5 / 2.0 / 1.0 | 12 / 7.0 / 4.5 / 2.5 | 34 / 17 / 11.5 / 6.0 | 34 / 34 / 17 / 7 |
| mountain20_t7 self | 8.5 / 4.5 / 2.5 / 1.5 | 16.5 / 9.0 / 5.0 / 2.5 | 34 / 17 / 11.5 / 5.0 | 34 / 17 / 11.5 / 6 |
| derby peak car-car | 1.5 / 1.0 / 0.5 / 0.5 | 3.0 / 1.5 / 1.0 / 0.5 | 6.0 / 8.5 / 4.5 / 2.0 | 17 / 9.5 / 5.5 / 2.5 |
| derby peak self | 2.0 / 1.0 / 0.5 / 0.5 | 5.0 / 2.5 / 1.0 / 0.5 | 10 / 5.5 / 3.0 / 1.0 | 17 / 9.5 / 5.5 / 2.5 |
| pile8 self | 7.5 / 4.5 / 2.5 / 1.0 | 16 / 9.0 / 5.0 / 2.5 | 28.5 / 15 / 8.0 / 3.5 | 34 / 17 / 11.5 / 6 |

(The mountain peak's rebuild rows did not finish inside the analysis' time cap.)

Reading (inference from the tables):
- The per-car **translation** reference fails at the peak (10-34 rebuilds a frame), confirming
  fleet-tests-scale.md's finding; the simpler **per-pair relative criterion** is the best sound
  trigger here, about twice the oracle's rate. fleet-tests-scale.md's **rigid** reference holds
  `pile32` (1.2 % of nodes past 2.5 cm in 8 substeps) but not the deforming mountain (25 %).
- **A speculative margin sized by closing speed** (a frame's worth of relative motion) is
  45-110 cm on the mountain and pile peaks: 9x (car-car) to 4x (self) today's pairs on `pile32`,
  every substep testing them. Not a win; only the derby peak (closing under 3 cm a frame at p99)
  could hold one list a frame.
- **What the peak implies at a 10 cm margin with the pair trigger:** car-car 4.5-6 rebuilds a
  frame with 1.3-2.8x today's pairs tested every substep; self 4.5-5 rebuilds with 2x pairs. So
  per frame: about 5-6 detection passes instead of 34 (a 6x cut of detection launches), and each
  substep's tests over 2-3x today's pairs (they are 1-3 % hits; tests are 20-45 us a substep
  today). The trigger itself is a per-pair check over the watched pairs: as costly as one test
  pass unless it is evaluated per node (each node's relative-motion budget from its nearest
  unlisted pair, computed at the build: the design below).

## 3. Design

### 3.1 In fifteen lines

1. One kept candidate list for all kinds: records `(point node, triangle, kind)` 8 bytes, grouped by
   owner car, built by one wide build pass (a thread a triangle against a grid of points).
2. Margin m = 10 cm (an engine-wide setting with a loud capacity error, never a silent cut).
3. At a build each node records its slack: half the smallest room (build distance minus base)
   over the unlisted pairs it belongs to within base + 3m.
4. Every substep each node's displacement since the build is compared with its slack; a node past
   it marks its owner car and partner cars stale. Sound: an unlisted pair closes by at most the
   sum of its two sides' motions, each under half the pair's room.
5. Stale owners rebuild in the next substep's build pass (indirect, zero workgroups when none):
   partial rebuild by owner, on the GPU, no readback.
6. The fixed inner loop per substep: (A) every car's step (one workgroup a car, today's member
   kernel) which also tracks slack and runs each triangle's throttle step; (B) the tests: a thread
   a kept pair, all kinds, the exact existing tests (`vvPairTest`, `pairReuseTest`/`tryContact`);
   (C) the application: self hits in the members' rest, car-car hits by the levels; (R) the
   rebuild pass, empty unless triggered.
7. Lossless: kept set covers today's set on every substep, the tests are the same functions on the
   same values, and the levels sort hits canonically, so the same hits apply in the same order.
8. Throttles (triangle `cwait`) are today's semantics: a kept pair is tested only if its triangle
   is listed this substep by its throttle step (as `fkPairTry` does already).
9. Anti-clip side memory is written by the same tests on the same pairs: unchanged.
10. Overflow: a build past room sets the contact status word (`FL_ERR_RUN`-style) and the host
    fails the step; never a dropped pair.
11. Today's fleet front, self walk dispatches and their prefixes go; the levels stay (C).
12. WebGPU: indirect args in their own buffer, prefixes by last-workgroup-done atomics, no
    cross-workgroup barrier, one call site per heavy test function (Chrome compile cap).
13. Metal: the same modules; CUDA: the same, plus optional graph capture of the fixed loop.
14. Expected: 1.2-1.4x on the peak rows after validity costs (§4); not 8 ms alone.
15. The rest needs the car's step at its floor and a shorter levels chain (§5).

### 3.2 Data structures

- `cand` region (gNext): per owner car a segment `[start, count, cap]`; records `(point u32,
  triangle u32)` with the kind in the triangle word's top bits (self: point on the owner;
  car-car: point on a partner; later static and rigid shapes as pseudo-triangles of kind 2/3).
  Bounded: `contact_candidates_max` engine-wide (default from §2: `pile32` at 10 cm is 34k car-car
  + 237k self = 271k records, 2.2 MB; default 512k records, 4 MB). A build past an owner's cap or
  the total sets the status word and fails the step loudly (AGENTS.md: explicit limit, clear error).
- `slack` (gBeams, per node, 4 bytes) and `buildPos` (per node, 12 bytes, reuses `pairBuild`).
- `stale` bits per owner (gAcc), the rebuild pass's indirect args (own buffer).
- Self-collision's list today (`triPairs`, `pairBuild`, `RU_*` words) becomes the self kind's
  segment; the fleet's kept list (`fkRun`, `fkCover`, PERF_FLEET_KEEP_PILE's cover/room) becomes
  the car-car kind's.

### 3.3 The rebuild trigger and partial rebuild (GPU only)

- Build (per stale owner): grid of the owner's and its plan partners' points (today's
  `flPoint`/grid code), a thread a triangle walks its padded box (base + m), lists pairs inside,
  and for pairs in the shell base + m .. base + 3m records `room = d - base` on both nodes:
  `slack[node] = min(slack, room / 2)`. A node with no unlisted pair within base + 3m gets slack
  1.5 m: half of the 3m it would have to close before any pair could reach the hit range.
- Each substep (in the car step, after the node update): `|x - buildPos| > slack` sets the owner's
  and the partners' stale bit (atomic OR). Cost: one subtraction and compare per node, inside a
  pass that already touches every node.
- Soundness: an unlisted pair (p, T) closing requires its relative motion, at most |dp| + max over
  T's vertices |dv|, to reach its room; both are under room / 2 while not stale. Same argument as
  `PERF_FLEET_KEEP`'s §8.10 proof with the reference motion set to zero and the bound local.
- Expected rate (§2, "pair" column, a local trigger of this kind): 4.5-6 owner rebuilds a frame at
  the peaks, fewer elsewhere, each only for the owners that tripped.

### 3.4 The inner loop: which of today's kernels survive

| today | fate |
|---|---|
| `selfsplit_member_vv` (car's step, a workgroup a car) | survives; gains the slack check and the triangles' throttle step |
| `selfsplit_walk_vv`, in-step grid counts and scan on reuse steps | merge into the build pass (R) |
| `selfsplit_pairs_vv` | merges with the fleet pairs into one tests dispatch (B) |
| fleet scans, owners' parts, triangles/points, grids, sorted copy, listed prefix, walk, pairs' prefix | go from the substep; their bodies are the build pass (R), run only when stale |
| fleet throttles (part 9) | folds into the car step (A) |
| fleet pairs (part 8) | (B) |
| members' rest, levels (`split_group` / levels-once) | (C), unchanged |

### 3.5 Order of hits

Unchanged by construction: self hits are applied per car in the members' rest from the hit list
in the specification's order (selfApply sorts); car-car hits by the levels, which sort hits
canonically (`fleet-tests-scale.md` §2). Finding them in another thread order is therefore free.

### 3.6 Backends

- WebGPU: the tests dispatch's size comes from the build's counts through an indirect buffer that
  no launch binds as storage while sized by it (today's rule for `gSelfArgs`); prefixes over owners
  by last-workgroup-done (an atomic counter, the last workgroup scans) instead of one-workgroup
  launches; no barrier across workgroups; the build pass's walk and the tests' `vvPairTest` and
  `tryContact` each with one call site (Chrome's 10 s compile cap: today's `split_tests` is the
  model); workgroup storage within Chrome's 16 KB.
- Metal: same modules (fast-math codegen rule: the new paths in their own functions behind early
  returns, then `vehicle_parity`).
- CUDA: same modules from Slang; the fixed 3-4 launch loop is a CUDA-graph candidate (launch cost
  only; measured separately).

### 3.7 Why it is bit for bit (the invariant to test)

For every substep s and every kind: `today_set(s)` (the pairs today's walk passes to the exact
tests) is a subset of `kept(s)`, and every pair in `kept(s) \ today_set(s)` is rejected by the
same first test today's walk applies (the box test with today's pad, travel included), before any
side effect. Then the tests see the same pairs, set the same hits, marks and anti-clip records;
the application is unchanged. Test hook: a debug build that, every substep, also runs today's
walk into a scratch list and counts pairs missing from `kept(s)` (must be 0), plus every state
word compared on the ladder below.

## 4. Expected numbers per Chrome scenario (inference, from §1-§2)

Method: the bound's saving on the comparable row times the share that survives validity costs
(5-6 builds a frame instead of 34, tests over 2-3x pairs: about 75 % of the detection saving
kept), applied to today's Chrome step. Chrome today (generated sedan, surface contact off, GPU ms a
step, median / max).

| scenario | today | bound's (c) saving on its row | x 0.75 | expected median / peak |
|---|---|---|---|---|
| mountain 8 cars | 13.7 / 21 | pile8: 31 % | 23 % | 10.5 / 16 |
| mountain 20 cars | 26 / 37 (levels fix) | mountain20 no surface: 50 % | 37 % | 16 / 23 |
| mountain 32 cars | 33 / 51 (levels fix) | pile32, CUDA's levels excluded: 44 % | 33 % | 22 / 34 |
| derby 8 cars | 18 / 23-31 | derby20 no surface: 29 % | 22 % | 14 / 18-24 |
| derby 32 cars | 29 / 39 | derby20: 29 % | 22 % | 23 / 30 |

None reaches 8 ms. What else would be needed:

- **Lossless:** the car's own step at its floor (today 330-670 us a substep in two launches; the
  floor kernel steps the same car in 32-37 us, car-step-floor.md; its on-chip layout lost through
  WGSL in #139, so this needs a WGSL-specific layout or the floor's mechanism made safe in WebGPU).
  Bound: on `pile8` the member kernel is 11.3 of the (c) bound's 14.9 ms; at the floor it would be
  about 2.5, leaving about 6 ms (CUDA) before Chrome's checks. Also: the levels' chain shortened
  losslessly where groups are independent (already in progress elsewhere).
- **Results-changing (owner's decision; described and bounded, not adopted):** applying car-car
  hits colour-ordered or simultaneously instead of the levels' sequential order. Bound (d) - (c):
  0-0.9 ms on the 8-car rows, 2-12 ms on the 20-car rows, 37 ms on CUDA `pile32` (where CUDA
  runs the costly `split_group` levels). A coarser contact cadence or thicker skins are not offered
  (they change what contact does).

## 5. Implementation plan (each step ends ON BY DEFAULT with its evidence, or is removed)

Every step runs the full ladder before it is turned on: `fast-check.sh SWITCH`; scenario matrix bit
for bit on the Mac and on CUDA (`ENGINE_CUDA_FMAD=0 run.sh --cuda SWITCH`, all rows); contact GPU
tests (`explicit_contact_gpu`, `fleet_contact_gpu`, `group_split_gpu`, `self_split_gpu`,
`levels_once_offsets_gpu`, `fleet_keep_pile_gpu`) with the switch on; `explicit_loop_cap`;
`perf-verify.sh`; Metal `vehicle_parity`; Chrome module validation and `compile_cost.py --check`,
`--dup-check`, `inline_budget.py`; Chrome's frame-locked bit-for-bit A/B on the lab page; rung 4:
the 40 s runs natively and in Chrome; the Chrome peak gate on one trajectory (bit-exact both
sides) with no scenario's median or peak worse; inert or faster on rows it does not target. Then
one commit turns it on (the switch kept as an opt-out for bisecting), the default-path suites are
re-run, and the path it replaces is deleted in the following step once no default uses it.

| # | step | gain per effort | size | files |
|---|---|---|---|---|
| 1 | Car-car kept list with the local slack trigger (3.3), replacing `PERF_FLEET_KEEP`'s translation reference; the cover lifted as `PERF_FLEET_KEEP_PILE` did | (a)-bound x validity: about 20-25 % on pile/mountain rows | M | `explicit_beams_fleet_keep.slang`, `_fleet.slang` `fkDecide`, `schedule.rs` (owned by fleet-tests-scale: coordinate or take over) |
| 2 | The fleet's throttle step and listing folded into the car step; prefixes by last-workgroup-done; no launch without work | 3-5 launches a substep; 1-3 ms on piles | S-M | `explicit_beams_fleet_plan.slang`, member kernel, `schedule.rs` |
| 3 | Self list on the same trigger (slack per node, not the car's spread) and its rows by triangle (`PERF_SELF_BY_TRIANGLE`, already on CUDA/Mac bit for bit) | self walk/pairs 0.5-4 ms | M | `explicit_beams_pieces.slang`, `_tri_cands.slang`, `_selfsplit.slang` (owned by self-collision-at-rest) |
| 4 | One tests dispatch for both kinds over one candidate region; delete the fleet front's per-substep dispatches and the self walk dispatches | launches; code removal | L | new `explicit_beams_cand.slang`, new `explicit_plan/cand.rs`, schedule path of its own |
| 5 | Static and rigid shapes as candidate kinds | coupling rows | M | `coupling` modules |
| 6 | The car's step toward its floor (separate design: car-step-floor.md §2) | the largest remaining item | L | member kernels |

Old path removal: after step 4 is on by default on all three backends, the fleet front parts 0-7
and 9, `PERF_FLEET_KEEP`'s translation reference and the self walk dispatch are deleted with their
switches; one contact pipeline remains.

## 6. What is reused or superseded

- fleet-tests-scale (`PERF_FLEET_KEEP_PILE`): its cover, room and "no launch without a group of
  two" are reused as they are; its translation reference is superseded by the local slack trigger
  (its own data showed the rigid reference holds piles but not deforming cars; §2 shows the local
  trigger at about twice the oracle on both).
- self-collision-at-rest / self-collision-by-triangle: the self list is already a Verlet list;
  `PERF_SELF_BY_TRIANGLE`'s cheap-tests-first stays as the tests' head; the spread criterion is
  superseded by the per-node slack.
- levels-once-offsets: unchanged (C).

## 7. Not run, and why

- Chrome per-dispatch bounds: the bound is an environment switch read by the native hosts, not an
  A/B mask the page can flip; exposing it through `WebWorld.explicitProfileAb` needs plumbing a
  measurement-only bit through the web build (about a 10-minute release build plus the queue). Not
  done; the CUDA and Mac numbers rank the design.
- Mac (b)-(d) rerun with the fixed bound: not made (timing moved to Modal by the owner's
  instruction; the first Mac batch's (a) agrees with CUDA's in direction: 1.39x against 1.45x at (c)).
- The mountain peak's rebuild-rate rows (the analysis' time cap); its displacement and candidate
  rows are in.
- Task 4 (build step 1): the gate (1.8x on `pile8` and the 20-car mountain at (c)) is not met.

## 8. Step 1 built (`PERF_FLEET_HOIST`; on by default since §8.2; branch `claude/hoisted-fleet`, 2026-12-01)

**Result: lossless (all 20 CUDA matrix rows bit for bit, with a direct invariant check), but far from the
bound, so not turned on.** CUDA T4, `ENGINE_CUDA_FMAD=0 run.sh --cuda hoist`, 15 cm margin, on / off ms a
frame: derby20_t5 54.5 / 59.8 (-8.8 %), clash32 47.1 / 49.2 (-4.3 %), side 15.4 / 15.7 (-2.1 %),
mountain20_t7 69.9 / 70.9 (-1.4 %), pile32 102.8 / 103.2 (-0.4 %), mountain20_t12 85.4 / 85.7, pile8
22.5 / 22.3 (+1.0 %), mountain20_late 83.5 / 79.8 (+4.6 %, worst frame 100 / 90), the rest within
+-1.5 %; verdict PASS (no row past 5 %). The time-only bound (§1) was pile8 -23 %, pile32 -28 %,
mountain20_t7 -36 %, derby20_t5 -21 %.

What is built (kernels `explicit_beams_fleet_hoist.slang` and the fh* parts of `_fleet_track.slang`,
`_fleet_keep.slang`, `_fleet_plan.slang`, on the kept list's passes; host `explicit_plan/keep_pile.rs`):
- Switch: since the merge of `claude/car-step-depth` (whose `PERF_OFFSETS_BY_TRI` took callers' bit 31 and pad
  bit 27), the callers' **second** perf word: `PERF2_FLEET_HOIST` (bit 0; pad bit 26) and `PERF2_FLEET_KEEP_PILE`
  (bit 1; pad bit 22). `FramePlanner::set_perf_flags2` / `perf_flags2`, `RUBBLE_PERF_FLAGS2`, `--ab-switch
  perf2=MASK` (`hoist`, `keeppile` still work), the lab page's `perfFlags2` and `WebWorld.explicitAb2`
  (`vehicle-lab-record.mjs --ab perf2=1`). The word's one table, and compile-time asserts that no two flags or
  pad uses share a bit, are in `explicit_plan/carried.rs`. Margin in bits 23..24 (0: 15 cm, the default:
  faster than 10 cm on every row measured, half the builds); invariant check in bit 25. After the merge and the
  move: all 30 CUDA matrix rows bit for bit with the check on (`ENGINE_CUDA_FMAD=0`, commit d5e9294bc).
- Build: a pair is kept within base + M of the triangle's raw box. Each node's slack is a third of its
  smallest room in the shell (base + M .. base + 2M), 2M/3 with none. Per-owner regions (FK_CAP pairs), so a
  build of some groups leaves the others' lists in place.
- Trigger: the members' rest (the existing `fkTrackVehicle` call: no new call site in another file)
  holds each node's motion since its build, less its contact group's reference (the group's predicted
  mean motion), plus its travel, to its slack. Past it, the vehicle is stale. A pair not covered by both
  lists, or with two references, is stale too. The first plan builds the stale groups only, before that
  substep's tests; no readback.
- Room: an owner past its region, or a triangle more than 16 m across (torn and dragged:
  mountain20_late's is 360 m), voids that build. That pass tests exactly in the walk's boxes (FK_OVER) and
  the switch backs off (136 passes, doubling to 16 times). Since bcaf84b83 a giant triangle is seen before
  any build: each triangle's throttle step marks its owner when it is more than 15.9 m across (`fhGiant`,
  fkAcc word 0, tagged with the pass), and the next first plan takes today's front, building nothing, when a
  stale group holds such an owner (stale marks then kept: a build's section clears them). mountain20_late
  +4.7 % -> +1.9 % (inside the gate), the other rows unchanged. No error, no dropped pair. Thrash rule: while
  builds pass about 45 % of passes, today's front for 68 passes.
- Invariant: `RUBBLE_FLEET_HOIST_CHECK=1` counts, every pass, the pairs inside today's box test, by
  today's walk (its listed pairs) and by the kept list's tests, into a word `state_words` compares. A
  missed pair then differs even when it would not have hit.

Why it falls short (measured with `HOIST_STATS=1` in `explicit_replay`; builds a frame of 34 passes, the
old translation-reference list beside it): pile8 6.0 (old 1.9), clash8 7.6 (old 0.5), derby20_t5 5.2 (old
0.6), pile32 17 at 15 cm (33 at 10 cm: every pass). The per-node bound (the point plus twice the
vertices, each with its absolute travel, a third of the room each) is 2-5x the design's per-pair relative
criterion (§2), so builds stay frequent, and a build costs about today's front. On the 20-car mountain
rows torn triangles over 16 m void every build, so those rows run today's front. A quiet pass still
launches the plan, the throttles, the kept tests, four empty indirect launches and the post-throttles:
step 2's folding is not built.

### 8.1 Second session (2026-12-01): the trigger, the quiet pass, the mountain, the verdict

**Verdict: not on by default, and stopped by the rule "under 10 % on the contact rows after tasks 1-2".**
The hoist is lossless (30 CUDA rows bit for bit with the invariant check on, HEAD of `claude/hoisted-fleet`),
but against today's default (`PERF_FLEET_KEEP`, the translation-reference list) it is -8.5 % on derby20_t5,
-10.5 % on mountain20_t2, -4 % on clash32 and within +-2 % on every other contact row. What limits it is
measured, below; neither a better trigger nor folding the quiet pass's launches can reach the bound with
a static launch schedule.

The baseline is not today's front. Every matrix "off" half runs `PERF_FLEET_KEEP`, which already reuses its
list on most passes (builds a frame, `HOIST_STATS` off side: pile8 1.9, side 0.8, headon 0.4, clash8 0.5,
derby20_t5 0.6; pile32, mountain20_t7/t12/late and pile8_s on today's front by its own back-off). The hoist
can only win on (a) fewer kept pairs tested a substep and (b) staying off today's front where KEEP falls back.

Where the frame goes (CUDA T4, `PROFILE_SPLIT=1`, ms a frame, on / off; the harness bug that ran both
halves on the snapshot's flags is fixed in `explicit_replay --ab-profile`):

| row | car step (`member`) | levels (`group`) | self walk+pairs | fleet tests | fleet plan | throttles | post | fleet total |
|---|---|---|---|---|---|---|---|---|
| pile8 | 12.7 / 12.8 | 0.9 / 0.9 | 3.6 / 3.6 | 2.0 / 1.9 | 2.4 / 2.4 | 0.6 / 0.5 | 0.3 / 0.3 | 5.3 / 5.0 of 22.2 |
| side | 8.9 / 9.2 | 2.5 / 2.6 | 0.9 / 0.9 | 1.3 / 1.4 | 1.2 / 1.1 | 0.4 / 0.3 | 0.3 / 0.3 | 3.1 / 3.1 of 14.9 |
| derby20_t5 | 15.7 / 15.8 | 12.1 / 12.2 | 3.7 / 3.7 | **3.9 / 8.9** | 2.2 / 2.2 | 0.6 / 0.5 | 0.3 / 0.3 | 7.0 / 11.9 of 59.4 |
| pile32 | 23.2 / 23.1 | 48.9 / 48.9 | 10.7 / 10.7 | 16.3 / 15.8 | 2.4 / 3.6 | 1.6 / 1.7 | 0.4 / 0.4 | 20.7 / 21.5 of 105 |

- The car-against-car detection that hoisting can remove is 20-23 % of the frame on pile8 and side, and it is
  mostly launch latency (inference): 238 fleet launches a frame (7 a substep: the plan, the throttles, the
  tests' module three times, the one-workgroup plan twice, the post), 5.0 ms on pile8, 21 us a launch on
  average, while a pass that reuses its list does real work in three of them. It still launches all seven. The hoist changes
  none of that: on pile8 and side its "on" column equals "off".
- derby20_t5's gain (-4.9 ms) is all in the tests: the hoist's lists hold 44,000 pairs a build where KEEP's
  hold 290,000 (its allowance of 5 cm a node and up to 30 cm between cars). That is the hoist's real win.
- pile32 is levels (47 %) and the car step (22 %); the hoist builds every other pass there (33 builds, 44
  reuses, then today's front for 263 passes by the thrash rule), so it cannot move it.

Task 1, the trigger (`tools/hoisted-detection/per-vehicle-reference.diff`, measured, not kept): each
vehicle's own reference (its sampled nodes' predicted mean motion) instead of its group's, each vehicle's
least headroom (slack less motion) kept by the rest, and a pair of partners stale when their references'
difference (with the origins' rounding, as KEEP's fkPairCheck computes it) is past three times either's
headroom; a rest-pass tag so an untracked vehicle is never trusted. Sound (each node's share plus a third of
the difference is under a third of its room) and bit for bit on 30 rows with the check on. Builds a frame
(10 frames from each state), group reference -> per-vehicle reference: pile8 6.0 -> 9.3 (+9 % slower than
KEEP, a FAIL), side 3.5 -> 4.2, headon 2.5 -> 2.6, clash8 1.2 -> 1.1, pile32 3.3 -> 3.6, derby20_t5 5.2 ->
4.1, mountain20_t2 1.2 -> 0.7. The difference term is charged against the vehicle's tightest node (a
spinning wheel's, a crumpling corner's), so it trades one coupling for another; the per-pair relative
criterion (§2) would need a test of every shell pair each substep, a second tests pass. Kept pairs a build
(the same 10 frames): pile8 43, side 3,100, headon 2,200, derby20_t5 44,500, pile32 108,500.

Task 2, the quiet pass: not built. Folding needs the GPU to skip launches, which a static schedule cannot
do without a readback: the build's four launches (the one-workgroup plans, the walk, the pairs) must be in
every substep's schedule because any substep may build. Ways that would work, none lossless-cheap here:
CUDA graph conditional nodes (engine-cuda only; WebGPU has nothing like them); building on a fixed cadence
with an exact single-launch fallback (a brute-force walk) for the substeps between; folding the post into
the next substep's throttle step (saves 33 launches a frame, about 0.3 ms on pile8, and needs the post's
inputs of the pass before saved per triangle). The throttle step and the post are each a triangle's own
state machine each substep (bit for bit), so they stay.

Task 3, the mountain (`tools/hoisted-detection/oversize-exempt.diff`, `RUBBLE_REPLAY_A2=2097152`): **a
time-only bound, results differ** (the giant triangles are left out of the hoist's half only; the KEEP half
still walks them on today's front): mountain20_t7 68.3 / 71.5 (-4.5 %; 7.4 builds a frame, 131 passes on
today's front by the thrash rule), mountain20_t12 70.4 / 86.0 (-18.2 %, 6.6 builds a frame), mountain20_late
70.4 / 79.4 (-11.3 %; 4.7 builds a frame, 186 thrash passes). `origin/claude/ghost-triangles` (d8539cc18)
has the generator fix pushed (watcher beams kill a triangle once its part's fastenings are all gone; on the
late states the longest live edge falls from 459 m to 2.5 m). To measure on regenerated states: merge it,
regenerate the sedan (`vehicle_gen_rig sedan --out out/gen/sedan_new`, CPU), remake the mountain and derby
states on the Mac (`run.sh --make mountain20_t7 mountain20_t12 derby20_t5`, `BIT_EXACT=0 run.sh --make
mountain20_late`, under the GPU lock), `matrix.py --make-portable`, then `run.sh --cuda hoist` on them.

Task 4: done (the giant-triangle mark above).

The kept state (HEAD, group reference, giant mark), all 30 CUDA rows with the check on, on / off ms a frame:
PASS, every row bit for bit; derby20_t5 54.0 / 59.1 (-8.7 %), mountain20_t2 32.2 / 36.1 (-10.6 %), clash32
47.2 / 49.2 (-4.0 %), side 15.2 / 15.5 (-2.3 %), pile8_s -1.9 %, derby20_t2 -0.9 %, pile32 -0.5 %,
mountain20_t7 0.0 %, mountain20_t12 0.0 %, pile8 +1.0 %, headon +0.9 %, barrier +1.4 %, pile2 +1.7 %,
mountain20_late +2.3 %; rows without contact within +-0.4 %.

Not run: Chrome module validation, `compile_cost.py`, `inline_budget.py`, `fanout.py` (they need the WGSL
built locally; the engine target was deleted for disk), and every Mac rung (no default flip). `check.py`
passes. The wgpu crates' compile (vehicle_lab, engine-world, the wasm `explicitAb2`, the tests) was not
built: two remote builds of that selection ran past the 10-minute cap.

### 8.2 Third session (2026-12-01): merged, back under every build limit, on by default

**Decision: `PERF2_FLEET_HOIST` is on by default** (`perf_bits::perf_flags2_default`, the lab page's
"car-to-car detection hoisted" checked). Opt-out: `RUBBLE_FLEET_HOIST=0`, `RUBBLE_PERF_FLAGS2=0`, the lab's
control or `fleetHoist=0`. The bar was the project's gate (every row bit for bit, none slower past 5 % and
0.05 ms), not "contact rows 10 % faster" (§8.1's stop).

- Merged `claude/vehicle-architecture` (levels fix, contact offsets by triangle and the kept self-collision
  list on by default). The second word's defaults are `perf_bits.rs`'s; `carried.rs` keeps the one table of
  the word after the beam order and its compile-time check.
- Build limits: every line of `tools/build-time/` is vehicle-architecture's, plus one new line,
  `kernels/explicit_beams_fleet_hoist.slang 44` (fan-out, its siblings' value; coordinator's go-ahead). The
  branch had raised the inline budget of `split_fleetfront` and the duplication of `split_fleetplan`; both
  now come in under the old lines: every prefix row is a run of words, so `flPrefix` takes its row's first
  word once and `flFind` became `flFindAt(row, x)` with each caller's own row helper (the same integer
  addresses): `split_fleetfront` 3121 -> 2896 inlined lines (vehicle-architecture: 2972), `split_fleetplan`
  22144 -> 20160 (20126), its duplication 3686 -> under 3665. `compile_cost.py --check`, `--dup-check`,
  `inline_budget.py`, `fanout.py --check`, `check.py`: pass. The size-allowlist lines the second word's
  plumbing had raised are back (code moved to `explicit_fleet_keep_debug.rs`, `vehicle_lab/options.rs`,
  `examples/vehicle_lab/ab.rs`).
- Compile: `cargo check` of engine-webgpu, engine-world, engine-world-lab (tests, examples) and the wasm host
  (`explicitAb2`) on wasm32.
- CUDA T4, all 29 portable rows, `ENGINE_CUDA_FMAD=0`, `RUBBLE_FLEET_HOIST_CHECK=1`,
  `RUBBLE_REPLAY_PERF_SET=268435460` (the levels kernel as it now runs by default), on / off ms a frame:
  **PASS, every row bit for bit**; derby20_t5 48.5 / 54.0 (-10.3 %), mountain20_t2 33.9 / 37.8 (-10.5 %),
  clash32 -3.7 %, side -2.6 %, pile8_s -1.9 %, derby20_t2 -1.4 %, pile32 -0.1 %; slowest barrier +1.4 %,
  pile2 +1.3 %, pile8 +1.0 %; rows without contact within +-0.4 %.
- Mac GPU suites with `RUBBLE_FLEET_HOIST=1` (`RUBBLE_BIT_EXACT=1`, `--profile fast`): `fleet_hoist_gpu` (its
  first run: a pile and a head-on crash that rebuilds mid-frame, bit for bit with the check on),
  `explicit_loop_cap`, `fleet_contact_gpu`, `group_split_gpu`, `explicit_contact_gpu`,
  `levels_once_offsets_gpu`, `fleet_keep_pile_gpu`, and perf-verify's list (`explicit_beams_bitwise`,
  `explicit_pair_reuse_gpu`, `explicit_beam_order_gpu`, `debris_retire_gpu`, `showcase_car_gpu`,
  `vv_grid_gpu`, engine-world `explicit_vehicles`, `vehicle_lab_reset`, `vehicle_lab_piece_windows`): all
  pass. `fleet_keep_pile_gpu` measures its own switch with the hoist off (the hoist covers piles the same
  way, so with it on both halves reuse alike).
- Not run: `fast-check.sh` on fresh fixtures (none in this worktree; the matrix's `.fx` here predate the
  merge's layout and must not be replayed: one hung the Mac GPU). Chrome: below.


### 8.3 Giant triangles listed (`PERF2_FLEET_GIANT_LIST`; branch `claude/lab-peak`, 2026-12-02)

**Why.** On the lab page's 8-car mountain (surface off; matrix rows `lab8_t13`, `lab8_t18`), car 4 tears at
t 14. Nine of its collision triangles stretch to boxes of about 15 x 20 x 25 m (25-35 m across); three of
them have no kill beam. From then on `fhGiant` marked car 4 on every pass, its stale group held all eight
cars, and `fhDecide` sent every pass to today's front: 0 builds and 0 reused passes in 2,000, every second to
t 20 (`FK_DEBUG=1`: backoff 0, streak 0, nothing past a room). Listing those nine triangles takes about 8,500
pairs (794-1,006 other cars' nodes in each grown box); the room is 8 x 32,767. So the mark, not the room,
stopped the list. The mark (bcaf84b83) exists for `mountain20_late`'s 360 m triangle, whose builds ended past
the room and backed off (+4.6 %, then +1.9 % with the mark).

**What it does** (`explicit_beams_fleet_track.slang` `fhGiantList`, `fhTriDead`, `fhGiant`;
`explicit_beams_fleet_keep.slang` `fkWalk`; switch: the callers' second word, bit 2, pad bit 20):
- A live triangle up to `FH_GIANT_LIST_M` (64 m) across does not mark its owner; the build lists it with the
  every-candidate walk and `fhCand`, the same as any triangle past the grid's 216 cells (a pair kept within
  the box grown by the base and the margin; slack as before). Past 64 m: today's 16 m mark.
- A bound on the build: the walk is the existing loop (its owner's candidates over its parts, EB_END-capped);
  the pairs kept are capped by the owner's share of the room (past it the build is void, `FK_OVER`). After a
  build past a room the hoist's streak (`fhCheckAt(3)`) is non-zero, and until a build keeps its lists the
  16 m mark applies again: a giant that overflows costs one void build, then today's behaviour.
- A dead triangle (a kill beam broken, `triangleDead`) neither marks its owner nor lists a pair. It tests
  nothing (`triangleKill` gives it an empty box), and a broken beam stays broken until a full state upload,
  which uploads the lists too.

**Lossless.** The same pairs tested by the same tests. Mac (`run.sh perf2=4 lab8_t13 lab8_t18`, bit-exact):
both bit for bit; lab8_t18 16.9 / 18.6 ms (-9.1 %), lab8_t13 unchanged. CUDA T4 (`ENGINE_CUDA_FMAD=0`,
`RUBBLE_REPLAY_PERF_SET=268435460`, `RUBBLE_FLEET_HOIST_CHECK=1`, `run.sh --cuda perf2=4`, 31 portable rows
plus `mountain20_late`): **PASS, every row bit for bit with the invariant check on**; lab8_t18 24.8 / 28.2
ms (-12.1 %), mountain20_late +0.5 %, mountain20_t7 -0.5 %, every other row within +-0.5 %.

**Reuse holds.** Live lab8 run to t 20 (`RUBBLE_FLEET_GIANT_LIST=1 FK_DEBUG=1`): from t 15 the kept list
reuses 76-85 % of passes every second (298-472 builds a second), 0 passes on today's front, backoff 0, streak
0, the thrash count 35-63 (its trigger is 115). Before: 0 % from t 15.

Other checks: Mac `vehicle_parity` (engine-metal), `fleet_hoist_gpu`, `fleet_contact_gpu`, `group_split_gpu`,
`explicit_loop_cap` with the switch on: pass. Chrome's validation of the 36 changed `split_fleet*` /
`split_tests*` modules: pass. `check.py`, `inline_budget.py` (0 past), `compile_cost.py --check` and
`--dup-check` (0 failing): pass, no line raised.

**Default on** (`perf_bits::perf_flags2_default`; the lab page's "torn triangles kept in the hoisted list",
checked). Opt-out: `RUBBLE_FLEET_GIANT_LIST=0`, `perf2` without bit 2, the lab's control.

### 8.4 Giant triangles of any length (`PERF2_FLEET_GIANT_ANY`; branch `claude/lab-late`, 2026-12-02)

**Why.** On the lab page (frame-locked, 8 generated sedans on the ledges, surface off), car 2 tears at t 9.
Its seven torn triangles grow about 9 m a simulated second and pass 64 m at t ≈ 19.3; from there the list
falls back (the list-off run matches list-on from t 19.5) and Chrome's frame climbs +2 to 2.5 ms
(measurements/lab8-late.md).

**Why not a table of giants.** A lossless list has to hold every pair that passes `vvInBox`, not only
those that touch: `vvInBox` sets the triangle's had-candidate mark, and `vvThrottleEnd` raises a triangle's
throttle when it had none, which decides what later steps test. So a giant's stored pairs grow with its
box, and a count of giants bounds nothing (`mountain20_late`'s one 360 m triangle).

**What it does** (`fhGiant`, `fkWalk`, `fhCand`, the build's end in `explicit_beams_fleet_plan.slang`;
switch: the callers' second word, bit 3, pad bit 19; with `PERF2_FLEET_GIANT_LIST`):
- No length limit: a live triangle of any length is listed by the every-candidate walk and marks nothing.
  The owner's share of the room is the only bound (past it the build is void and tested exactly, `FK_OVER`,
  and the streak puts back the 16 m mark, as in §8.3).
- The list is not always cheaper. `mountain20_late`'s 360 m triangle fits the room (13,964 pairs its owner,
  49,000 a build), but it builds every third pass: +17 % over today's front, which the switch off takes
  every pass. So a build whose triangles past 64 m (the ones the switch off marks) keep more than
  `FH_GIANT_PAIRS` (8,192) pairs between them sends the next `FK_BACKOFF << g` passes to today's front, g
  the costly builds in a row (to 5, 4,352 passes); a build within the budget sets g back to 0. Triangles up
  to 64 m go as with the switch off. The count and g live in the hoist region's unused first word
  (`fkAccCtl(4)`). A choice of path alone.

**Lossless.** The same pairs tested by the same tests. CUDA T4 (`ENGINE_CUDA_FMAD=0`,
`RUBBLE_REPLAY_PERF_SET=268435460`, `RUBBLE_REPLAY_PERF2_SET=4`, `RUBBLE_FLEET_HOIST_CHECK=1`,
`run.sh --cuda perf2=8`, 36 portable rows with `lab8_t2/t16/t20/t26` and `mountain20_late`): **PASS, every
row bit for bit with the invariant check on, none slower**; `mountain20_late` 50.9 / 51.4 ms (-0.9 %), every
other row within +-0.5 %. `HOIST_STATS=1` on `mountain20_late` (10 frames, 340 passes): the switch off marks
the 360 m triangle and takes today's front every pass (0 builds); on without the budget, 112 builds and 227
reused passes, no void build (+17 %); with the budget 9 builds (one costly, then 4,352 passes at most
between tries: below one costly build a simulated second), then today's front (-0.9 %). A first budget of
the owner's whole count (8,192) made `lab8_t16` +10 % (its owners keep 11,000 pairs a build with
triangles under 64 m, listed by the switch off too); counting only the triangles past 64 m fixed it.

Other checks: Mac `vehicle_parity` (engine-metal, 4), `fleet_hoist_gpu`, `fleet_contact_gpu`,
`group_split_gpu`, `explicit_loop_cap`, `fleet_keep_pile_gpu`, `fleet_pair_room_gpu`, `fleet_walk_gpu` with
the switch on (default): pass. Chrome's validation of all 162 fast-setting modules: pass. `check.py`,
`inline_budget.py` (0 past; `split_fleetfront` was at its budget, so `fhGiant`'s test is one expression),
`compile_cost.py --check` and `--dup-check` (0 failing): pass, no line raised.

The native lab rows do not reach the page's 72–97 m state (the native fleet layout and trajectory differ),
so the page is confirmed in Chrome with `peak-gate.sh`'s `lab8-late` row.

**Default on** (`perf_bits::perf_flags2_default`; the lab page's "torn triangles of any length", checked).
Opt-out: `RUBBLE_FLEET_GIANT_ANY=0`, `perf2` without bit 3, the lab's control.
