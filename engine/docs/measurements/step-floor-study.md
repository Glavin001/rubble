# The lossless floor of an 8-car frame in contact (Metal, Chrome): a design study (2026-12-03)

Branch `claude/step-floor-study` (from `claude/members-wide` 659e2a4f4). Measurement and a
written design only: no product code. Native wgpu on Metal, M3 Max, the generated sedan
(548 nodes, 4,343 beams, 574 collision triangles a car), bit-exact on (strict), matrix
fixtures `lab8_t2`, `pile8`, `lab2_t2`, `own8`. "Lossless" means the same arithmetic in the
same order per node, beam and contact, bit for bit with today's strict results.

## 0. Verdict

> **Corrected 2026-12-03 (§7).** Candidate (e) was wrong. Its 1.5 ms counted state machines
> and the hit tests themselves as removable. Its lossless remainder is measured at ≤ 1.3 %
> of the frame. Without it, the median floors below rise by about 1.5 ms: `lab8_t2` is
> ≈ 7.5–8 ms native and ≈ 8.5–9 ms in Chrome. So an 8 ms median in Chrome is not
> reachable with the structures in this study either. The one large lossless lead left is
> the inside of the owners' parts kernel: one workgroup, 37 µs a substep timed (§7).

**An 8 ms peak is not reachable losslessly for 8 cars in contact. The original verdict
said a median of 8 ms was reachable on `lab8_t2`; §7 withdraws that.**

- **Floor estimate (derived from the measured unit costs, §5; the medians before §7's
  correction).**

  | row | native today | native floor | Chrome floor |
  |---|---|---|---|
  | `lab8_t2`, median | 9.5 ms | ≈ 6.0–6.5 ms (≈ 7.5–8 after §7) | ≈ 7–7.5 ms (≈ 8.5–9 after §7) |
  | `lab8_t2`, peak frame (car-against-car levels with hits) | — | ≈ 8.5–9 ms | ≈ 10 ms |
  | `pile8` (every substep in contact) | 13.0–14.3 ms | ≈ 10–11 ms | ≈ 11.5–12.5 ms |

- **Why.** The physics needs only 3–4 global synchronisations a substep (§1). Today's
  member kernel already sits close to its own floor: its biggest parts are pure serial
  arithmetic, with the beams 26 µs and the centred beams 11 µs a substep at 9 items a lane.
  What remains is:
  - the car-against-car front on substeps that find no hit (≈ 1.5 ms a frame, derived);
  - the ordered car-against-car levels when there are hits (Dawn worst 3.7 ms a frame);
  - 34 substeps × 3–4 launches × 5–7 µs a launch (≈ 0.6–0.9 ms native, ≈ +0.2 ms more in Chrome).
- **Structures worth building, all lossless (§4).**
  1. ~~**(e) A front sized to the hit work on reuse substeps.** Bound ≈ 1.5 ms a frame on
     `lab8_t2`.~~ Withdrawn: the measured lossless bound is ≤ 1.3 % (§7).
  2. **(a′) A hybrid member path:** the beam stages (A4, A8) as wide launches across 17
     workgroups a car, and the node stages kept in the member. Bound 0.2–0.6 ms a frame
     (microbenchmark plus measured stage costs). It is marginal: +2 launches a substep.
  3. **(d) Levels launched only when the hit count is non-zero.** Bound ≈ 0.3 ms a frame
     at the median and 0 at the peak.
- **What does not work.**
  - Several substeps a launch (b) cannot be made lossless without a rewind.
  - Fusing the wide stages (c) is blocked by the all-to-all node↔beam edges.
  - More lanes in one workgroup gains nothing (measured).
- **The one non-lossless owner decision (sized, not recommended).** Car-against-car
  contact could be resolved unordered: one Jacobi-style pass over the hits instead of the
  ordered levels. That turns the levels' ~3.7 ms Dawn worst into about one launch a
  substep (≈ 0.8 ms a frame). It saves up to ≈ 2.9 ms of the Chrome peak, which brings
  the `lab8_t2` peak to ≈ 7–7.5 ms in Chrome. `pile8` would still be ≈ 9–10 ms.
  - A smaller alternative is car-against-car contact at 1 kHz (every other substep). It
    halves the front and the levels: ≈ 1.5–2.5 ms.
  - Both change results, so both need the owner's decision.

Measured against derived: the unit costs in §2 and the member decomposition in §3 are
measured. The floors and the bounds in §4 are derived from them, and the derivations are
shown.

**Load caveat.** These runs were taken while a third session (worktree
`sweet-proskuriakova-ce9ffa`) ran release examples at 100 % CPU:
- `twice_lab8_3`, `twice_pile8_3`, `twice_lab2_3` and `launch_chain_2`.

These ran before that load was reported, so they may have been under it as well:
- `launch_chain_1`, `prof_on`, `prof_off` and `twice_lab8_1`.

The repeated runs agree with each other:
- the `lab8_t2` beams delta was +24.5 µs before and +26.1 µs under the load;
- the microbenchmark agrees within ≈ 5 % at k ≥ 4.

## 1. Dependency model of one substep (a car in a contact group)

Today's member path (`RUBBLE_PERF_FLAGS2=13`, the member kernel
`explicit_beams_split_member` in `explicit_beams_selfsplit_member_vv_wide`, 512 lanes a car,
one workgroup a car, one launch a substep) runs these stages. *R* = what it reads, *W* =
what it writes. "Items a lane" is the most any lane runs serially at 512 lanes.

| # | stage | where today | items a lane | R | W |
|---|---|---|---|---|---|
| A0 | prologue: statics, group record, `splitUniform` (3 barriers), coupling/drive begin, list state load | member launch, lane 0 + all | 1 (lane 0 serial) | gStatic, group, list record | workgroup words |
| A1 | coupling step: react → integrate → spheres + shape lists → counts (4 intervals) | member, P lanes | serial chain | last node phase's reactions, bodies | bodies, spheres, `gsCpl` |
| A2 | wheels: rays → bars → tyres (+ end) (3 intervals) | member, 4 lanes | serial chain a wheel | nodes (step start), shapes, hub forces after last levels | wheel scratch, hub accumulators |
| A3 | node update: incident beam forces gathered (`nodeBeams`, ≈16 entries a node), accumulators (self hits, levels), tyres, coupling, ground/boxes; integrate; contact box | member, node lanes | 2 (548 nodes) | beam records of step s−1, accumulators, A1, A2 | nodes, accumulators cleared, box keys |
| A4 | centred damping, beam part (`centredBeam`) | member, beam lanes | 9 (4,343) | nodes after A3, slope | incidence records |
| A5 | centred damping, node part (`centredNode`: gather + v, x correction) + box | member, node lanes | 2 | A4 | nodes |
| A6 | list tracking (atomic maxima), group slots, triangles' finish + tested list, bucket clears | member | 2 | nodes after A5 | workgroup counts, throttles |
| A7 | lane 0: grab, pending breaks, list decision | member, lane 0 | serial | counts | uniform word |
| A8 | grid counts (426 candidates), **beam update** (4,343), triangles' step geometry on grid steps | member | 1 / 9 / 2 | nodes after A5 | beam records, incidence forces, counts, triangle geometry |
| A9 | list keep, arguments; on builds the grid scan | member | small | counts | list record, args |
| A10 | contact offsets by triangle (574 normals → 548 node sums) | member | 2 + 2 | nodes after A5 | offset vectors |
| B1 | self walk (builds only, ~1–17 of 34 substeps) | own launch, across the GPU | 1 | triangle geometry, candidates | kept self list |
| B2 | self pairs: the kept self list's tests | own launch, a lane a pair (~6–9k pairs a car) | 1 | A5 positions, A8 triangle geometry | self hits |
| C1 | car-against-car front: owners' parts, triangles/points (throttle step, point gather), grids, throttles; on builds scans, walk, prefixes, pairs | 4 launches a substep (+3–4 on builds) | 1 | all cars' A5 positions, A10 offsets, kept candidates | vv hit lists, args |
| D1 | members' rest: self hits applied (`selfApply`: `hitFbFill` reads this step's beam-force sums), wheels' rays and bars of s+1 (second row) | own launch, a workgroup a car | serial a hit | B2 hits, **A8 beam forces** | accumulators |
| D2 | split levels: ordered car-against-car contact, a workgroup a group | own launch | a level a chain | C1 hits, accumulators after D1, beam sums | accumulators |

**True edges** (one stage reads what another writes in the same substep):

```
 A0 ─┬─ A1 coupling (4 intervals) ─┐
     └─ A2 tyres (rays,bars | tyres)┴─ A3 nodes ─ A4 centred beams ─ A5 centred nodes ─┬─ A8 beams ───────────────┐
                                                                                      ├─ A6 track/finish ─ B1/B2 self tests ─┤
                                                                                      ├─ A10 offsets ─┐                     │
                                                                                      └──────────────┴─ C1 car-car tests ───┤
                                                                         D1 self hits (needs A8 and B2) ─ D2 levels (needs C1, D1) ─ next A3
```

- **Truly ordered:** A1 → A3, A2(tyres) → A3, A3 → A4 → A5, A5 → {A6, A8, A10}, {A8, B2} → D1
  (`hitFbFill` reads the beam forces of this step), {C1, D1} → D2 (the levels' residual
  phases read accumulators after the self hits: the sum's order is part of the result),
  {A8, D1, D2} → next A3.
- **Only sequenced:** A1 ∥ A2 (independent chains); A6 ∥ A8 ∥ A10 ∥ grid counts (all read
  A5's positions only); A2's rays and bars of s+1 ∥ anything after A5 (already moved,
  `PERF_SPLIT_WHEELS_AHEAD`); B2 ∥ C1 (self tests and car tests read the same positions,
  write different lists); A8 ∥ C1 (beams are not read by the car tests).
- **Cross-car edges:** only C1 (reads every car's positions) and D2 (a group's members).
  Everything else is per car.

**Critical path.** Per car: A0 → max(A1, A2) → A3 → A4 → A5 → A8 → D1 → D2 → (A3). Across
cars: C1 must wait for every car's A5/A10 and D2 for C1, so in WebGPU (no cross-workgroup
barrier) the substep has at least three global synchronisations, i.e. **three launches**:
[per-car step through A10] → [B2 ∥ C1 tests, one launch with two kinds of rows] →
[D1 then D2]. D1 and D2 can share a launch only if a group's workgroup applies its
members' self hits before its levels (serialising 8 cars' self hits onto one core), so the
practical minimum is 3–4 launches a substep (+B1 and C1's build launches on build substeps).

| | launches a substep (non-empty / empty) | dependent stages on the critical path | barriers inside |
|---|---|---|---|
| member path today (`lab8_t2`) | 8.0 / 4.7 (self step, self pairs, 4 front parts, members' hits, levels; ~446 a frame) | A0..A10 in one launch (≈20 intervals) + 7 launches | ≈20 + levels' 31 |
| wide path (`claude/members-wide`) | 14 / 4.6 (~652 a frame) | every A-stage boundary is a launch (members/aux, nodes, centred ×2, beams, list, close, hits, self pairs) + the same 5 fleet/levels launches | few |
| minimum the physics requires | 3 (4 with D1 and D2 apart) | 7 per-car stage boundaries (A1∥A2, A3, A4, A5, A8, D1, D2) + 2 cross-car | — |

In dependent device loads the per-car chain is: A3 ≈ 2 nodes × (info → incidence header →
2–3 rounds of 8 entries → records) ≈ 2 × 6–8; A4 ≈ 9 beams × (static → slots → slope →
dv/nodes) ≈ 9 × 4; A5 ≈ 2 × 5; A8 ≈ 9 beams × (state → static → nodes → slots) ≈ 9 × 4–5,
plus the strict arithmetic between loads; the beam stages dominate because a lane runs 9 of
them in series.

## 2. Unit costs on Metal

### 2.1 Microbenchmark (`launch_chain`, native Metal, M3 Max)

Each lane walks a chain of k dependent loads through a 4 MB table. A "phase" is the same
work between `storageBarrier(); workgroupBarrier();` inside one launch. The cost of one
unit is (T(257 units) − T(1)) / 256, the median of 9 runs. Each cell gives
direct launch / indirect launch / phase, in µs. The first value in a cell is run 1; the
value in brackets is run 2, taken under the load.

| layout | k0 | k4 | k16 |
|---|---|---|---|
| 8 wg × 512 (a car each) | 1.89 / 2.78 / 0.50 (6.4 / 6.5 / 0.66) | 5.00 / 5.05 / 2.71 (4.91 / 5.38 / 2.79) | 10.81 / 10.88 / 8.68 (11.27 / 11.68 / 8.68) |
| 136 × 256 (a lane a beam, 8 cars) | 3.75 / 4.07 / 0.60 | 6.58 / 7.16 / 4.34 | 18.71 / 19.01 / 16.43 |
| 24 × 256 (a lane a node) | 2.18 / 2.62 / 0.53 | 3.55 / 4.09 / 1.47 | 6.59 / 7.01 / 4.74 |
| 1 × 256 | 1.87 / 2.43 / 0.32 | 3.69 / 3.58 / 1.80 | 6.69 / 6.95 / 4.93 |

| unit | cost | source |
|---|---|---|
| a dependent load inside a phase (8 × 512, 4 MB working set) | **≈ 0.51 µs** (k0 → k16: 0.50 → 8.68) | microbenchmark |
| a barrier phase with no loads | ≈ 0.3–0.6 µs | microbenchmark; prior ≤ 0.5 |
| a launch, over a phase doing the same work | **+2.1–2.6 µs** direct; indirect +0.1–0.9 more | microbenchmark |
| an empty launch, native / Chrome | 2.1 / ~3.6 µs; Dawn validation ≈ 1.5 µs a launch | prior (#137, Dawn profile) |
| a serial item a lane (k4, 8 × 512 phase) | **≈ 2.1 µs an item**, linear: 1 → 2.7, 2 → 4.9, 4 → 8.9, 9 → 19.8, 17 → 36.3 | microbenchmark |
| beams stage (8 × 4,343 items, k4 / k8) | one wg of 512 a car (9 items a lane): 19.4 / 38.4; 1,024 lanes: 21.6 / 42.0 (no help); 2 × 512: 13.4 / 23.6; 4 × 256: 8.7 / 13.7; **17 × 256: 7.1 / 11.2** | microbenchmark |
| nodes stage (8 × 548, k4 / k8) | one wg a car: 5.0–5.2 / 8.9; spread (3 × 256): 4.4–4.8 / 5.6–5.9 | microbenchmark |
| a launch with no hits (levels empty end, shipped) | ≈ 12 µs, of which 5–7 µs is the launch | prior |

Reading: one core's lanes in a workgroup are the limit. Serial items add linearly, and
512 → 1,024 lanes on one core does not shorten them. Spreading a car's 4,343 beams over
17 workgroups wins ≈ 12 µs (k4) to 27 µs (k8) a stage, even after paying for the launch.
The node stages are too small for spreading to matter.

### 2.2 Profiles (`PROFILE_SPLIT=1`, 5 frames; per launch timing adds +23 % member, +47 % wide)

| row | frame untimed | top launches (µs a launch, timed) |
|---|---|---|
| `lab8_t2`, member path (`RUBBLE_PERF_FLAGS2=13`) | 9.475 ms | self step 153.7 (×34, 5.23 ms a frame); owners' parts 37.0; self pairs 21.0; grids 19.9; members' hits 17.8; triangles/points 14.9; levels 14.4; throttles 6.4; 161 empty launches |
| `pile8`, member path | 13.0 ms | self step 162.6; hits 52.8; owners' parts 40.9; self walk 38.8 (×17); self pairs 25.3; grids 22.7; triangles 22.3; levels 13.8 |
| `lab2_t2`, member path | 7.04 ms | self step 161.2 (flat in car count) |
| `lab8_t2`, wide path (default on this branch) | 9.55 ms | members 42.0; owners' parts 36.5; list 29.9; nodes 29.5; hits 29.3; self pairs 21.8; beams 20.6; grids 20.3; levels 15.4; triangles 14.9; centred beams 11.9; centred nodes 11.3; 156 empty |
| `pile8`, wide | 13.70 ms | hits 77.6; members 47.7; list 46.3; owners' parts 42.7; nodes 32.6 |
| `own8` (no group), wide | 5.05 ms | list 31.5; hits 23.5; beams 21.3; nodes 21.1; self pairs 20.6; centred 12.1 / 11.4 |

Wall-time A/B of the member path against the wide path, in one process:
- `lab8_t2`: 9.598 / 9.634 and 9.332 / 9.724, so the two paths tie.
- `pile8`: the wide path is 3.5–5.5 % slower.

## 3. Where the member kernel's time goes (do-twice bounds)

Method:
- Each probe runs one stage of the member kernel twice in the same launch: the same code,
  looped, with the same inputs. The second run rewrites the same values, so results stay
  bit-identical ("=" against the base). The probe's switch is a pad word in the uniform
  (`gP.beamOrderPad0`).
- Timing is wall time a frame, the median of 20 frames × 3–5 rounds, interleaved, with the
  base run first and last.
- A delta is the frame delta / 34 substeps, the µs that stage costs a substep.

Pairs that disagreed by more than 3 % were to be discarded. None did: the bases agree
within 0.2 % (`lab8_t2`), 1.1 % (`pile8`) and 0.3 % (`lab2_t2`).

| stage (probe bit) | items a lane | `lab8_t2` run 1 | `lab8_t2` run 3 (under load) | `pile8` (under load) | `lab2_t2` (under load) |
|---|---|---|---|---|---|
| base (0:0 first / last) | — | 10.100 / 10.067 ms | 9.925 / 9.939 | 14.301 / 14.453 | 7.349 / 7.326 |
| A8 beam update (1) | 9 | **+24.5 µs** = | **+26.1** = | +23 (≠: a crash's beam state is not idempotent; time only) | +22 = |
| A4 centred beams (32) | 9 | (run 1 invalid: objective not covered) | **+11.1** = | +9.5 = | +11 = |
| A10 offsets by triangle (128) | 2 + 2 | +7.7 = | +9.4 = | +4.6 (near noise) | +7 = |
| A3 node gather `nodeBeams` (16) | 2 × ~16 | +3.7 = | +6.9 = | +7.6 | +2 |
| A5 centred gather (64) | 2 | +1.9 = | +4.3 = | +3.8 | — |
| A8 triangle step geometry (2048) | 2 | — | +3.3 = | +5.3 | — |
| A2 wheel rays (512) | 1 a wheel | — | +2.9 = | +4.6 | — |
| contact box (2), list tracking (4), list load (8), 8 extra barriers (256) | — | ≈ 0 each (−0.8 to −0.1) | — | +7 to +8 each, within noise (p10s 13.48–13.81) | — |

Per substep on `lab8_t2`, the kernel takes about 125 µs untimed (153.7 µs timed).

- **Measured, ≈ 65–70 µs:**
  - beams ≈ 25
  - centred beams ≈ 11
  - offsets ≈ 8–9
  - node gather ≈ 4–7
  - centred gather ≈ 2–4
  - rays ≈ 3
  - triangle geometry ≈ 3
- **Not isolable by repetition, ≈ 55–60 µs.** These stages are not idempotent:
  - the node update's remainder: accumulators, ground and boxes, shapes, integrate;
  - the centred node remainder;
  - coupling (≈ 15) and wheels (≈ 18), from earlier skip estimates on `pile8`;
  - triangles' finish and the tested list, grid counts, and lane 0's serial decisions;
  - the prologue and the launch itself (≈ 7).
- **Barriers are not the cost.** Eight extra barrier pairs cost nothing measurable (`lab8_t2`).
- **The beam stages are 9 serial items a lane.** At the microbenchmark's ≈ 2.1 µs an item
  per 4 loads, the beam update's ≈ 25 µs is ≈ 12 µs an item-chain of loads plus the strict
  arithmetic, consistent with k ≈ 4–5 dependent loads an item plus about 2 µs of math.

## 4. Candidate structures

The bounds are in ms a frame (34 substeps), native Metal, untimed.

| candidate | mechanism | why results are identical | bound `lab8_t2` | bound `pile8` | Chrome launches | compile-size risk |
|---|---|---|---|---|---|---|
| (a) more lanes in the member | 1,024 lanes a car | same per-item arithmetic, same sums | **0** (measured in the microbenchmark: 19.4 → 21.6 µs a beam stage, slower) | 0 | 0 | low |
| (a′) several workgroups a car: hybrid | A4 and A8 (beam-type, 9 items a lane) become wide launches across 17 × 256 a car; the node stages stay in the member, split into 3 launches (pre-A4, A5..A7, after A8) | each beam is still computed by one lane with the same code; the node gathers read per-incidence slots in the same fixed order (`nodeBeams`), so sums are unchanged | the stage saves ≈ (26 − 14) + (11 − 6) = 17 µs, minus 2 extra launch boundaries and repeated prologue state ≈ 11–15 µs → **net 2–18 µs a substep ≈ 0.1–0.6 ms** | similar, ≈ 0.2–0.6 (flat in car count) | +2 a substep ≈ +68 a frame ≈ +0.1 ms validation | medium: splits the member into 3 entry points; the wide beams / centred modules already exist and compile (`members-wide`); check `inline_budget.py` / `compile_cost.py` |
| (b) several substeps a launch | k substeps in one launch, cars synchronised only inside a workgroup | lossless only if no car-against-car hit (and no cross-car read) can occur in the k substeps: needs a sound certificate from the gap and a bound on displacement | **≈ 0 in practice:** explicit dynamics has no a-priori acceleration bound; the beam-strength bound gives ~cm a substep, while lab gaps are 7–40 cm, so k ≈ 1 near contact. Guessing and redoing is a rewind (excluded). Cars that are apart run as `own` rows already (`own8` 5.05 ms) | 0 (always in contact) | −(k−1) × 5–7 a substep, where it applies | — |
| (c) fusing the wide stages | merge the nodes → centred → beams launches | — | **0, blocked:** every node needs all its beams (degree ≈ 16) and every beam both nodes; fusion across workgroups needs a k-ring halo recomputed per workgroup, which on a dense car graph is most of the car; the floor is the 7 per-car boundaries of §1 | 0 | — | — |
| (d) levels sized from the hit count | skip the levels launch when C1 found no hit (args from the count; the early end is shipped, so only the launch remains) | no hit, no work: same result | (12.4 − 2.1) µs × ~30 substeps ≈ **0.3 ms** median; **0 at the peak** (peak substeps have hits) | ≈ 0 (hits every substep) | −1 a hitless substep | low (host / args; `explicit_beams_fleet_levels.slang` is owned by another session) |
| (e) front on reuse substeps | on substeps that reuse the kept candidate list, run only the hit tests (1 launch) instead of owners' parts + triangles/points + grids + throttles (≈ 78 µs timed, ~60 untimed today) | the same kept candidates, tested with the same arithmetic; the grids and throttles only rebuild what reuse keeps | (60 − 15) µs × ~34 ≈ **1.5 ms** (derived; the "kept-pair tests" result, ~2 %, covers only the tests launch) | ≈ 0.5–1 (builds are frequent in a pile) | −3 a reuse substep ≈ −100 a frame ≈ −0.15 ms validation | low to medium (fleet_front is owned by another session) |
| (e′) D1 into the levels launch | a group's workgroup applies its members' self hits, then its levels | same order: D1 before D2 per group | ≈ +0.1 to −0.2 (saves a launch, but serialises 8 cars' self hits onto one core) | likely worse (hits 53 µs serial) | −1 a substep | low |

## 5. Verdict details

**The floor a substep on `lab8_t2`, untimed native.**

| part | floor | basis |
|---|---|---|
| member kernel | ≈ 110–120 µs | 125 µs today, minus (a′) at best |
| self pairs | ≈ 15 µs | ~17 untimed today |
| front | ≈ 15 µs | ~60 today; (e) |
| members' hits (D1) | ≈ 12–15 µs | |
| levels, no hits | ≈ 2–3 µs | (d) |
| **total** | **≈ 155–170 µs a substep → 5.3–5.8 ms a frame** | |

Adding the host and frame-level work outside the substeps (about 0.5 ms today) gives
≈ **6.0–6.5 ms native**.

Chrome adds:
- validation ≈ 1.5 µs × ~4 launches × 34 ≈ 0.2 ms;
- the bounds clamps, 0.5–0.9 ms today. These scale with the work, so a lossless
  structure does not remove them.

So the floor in Chrome is ≈ **7–7.5 ms median**.

**The peak** is a frame where car-against-car levels carry hits.
- The levels cost 85–109 µs a substep (Dawn worst `lab8_t2` 3.72 ms a frame, 109 µs a
  launch against a median of 24).
- The front rebuilds on those substeps.
- That gives ≈ 8.5–9 ms native and ≈ 10 ms Chrome.

**`pile8`.** Every substep is in contact. The floor is a member of ~120, self pairs 25,
the front on builds ≈ 60–80 (owners' parts, grids, triangles, walk), hits 53 and levels 14.
That is ≈ 270–290 µs a substep, **≈ 9.5–10.5 ms native**.

The ordered levels are the part that cannot be made lossless and cheap together. A level
is a dependency between contacts that share a node, and its order is part of today's
bit-exact result. So the peak cannot reach 8 ms without changing results.

**The owner decision, sized and not recommended.**
- **Unordered car-against-car contact:** one pass, Jacobi-style accumulation in a fixed
  order. It saves up to ≈ 2.9 ms of the Chrome peak on `lab8_t2`, so the peak becomes
  ≈ 7–7.5 ms. `pile8` saves ≈ 0.5–1 ms.
- **Car-against-car contact at 1 kHz** instead (front and levels every other substep): it
  saves ≈ 1.5–2.5 ms.

Either one changes the results, and contact quality (crossings) would have to be
re-gated against the interpenetration acceptance.

**Assumptions.**
- 34 substeps a frame.
- The wide-path floors scale from the measured unit costs; launch costs are those of an
  M3 Max.
- Chrome's overhead over native is taken from the ring row (native 7.68 / Dawn 8.75 /
  Chrome 8.97 ms).
- Coupling and wheel costs are earlier skip estimates, not re-measured.
- (e) and (d) are derived, not built.
- `lab2_t2`'s p10 is noisy (4.1–4.5 against a median of 7.3), so its row is supporting
  evidence only.

## 6. Commands and paths

Everything is run from `engine/` in `rubble-artifacts/lab-late`, branch
`claude/step-floor-study`.

- **Microbenchmark.** The throwaway example is kept at `out/step-floor/launch_chain.rs`. To
  run it, copy it to `crates/engine-webgpu-lab/examples/` and then run:

  ```
  cargo build --profile fast -p engine-webgpu-lab --example launch_chain
  LC_ONLY=123 perl -e 'alarm 280; exec @ARGV' target/fast/examples/launch_chain </dev/null
  ```

- **Profiles:**

  ```
  [RUBBLE_PERF_FLAGS2=13] PROFILE_SPLIT=1 FRAMES=5 ROUNDS=1 tools/scenario-matrix/run.sh perf2=16 lab8_t2 pile8 lab2_t2
  ```

  The output is in `out/step-floor/prof_on.log` (wide) and `prof_off.log` (member).

- **Do-twice ladders.** First apply `out/step-floor/measure.diff`: it holds the SF_*
  probes in the slang kernels and the interleaved `--ab-split-ablate` rounds in
  `vehicle_lab.rs`. Then rebuild the kernels with
  `cargo run --profile fast -p engine-webgpu --bin kernels` and run:

  ```
  RUBBLE_PERF_FLAGS2=13 AB_SPLIT_ROUNDS=4 target/fast/examples/vehicle_lab --mode gpu \
    --measure mountain-perf --rockslide 0 --self-split 1 --timing step --bit-exact 1 \
    --car out/gen/sedan_new --cars 8 --from-fixture out/scenario-matrix/pile8.fx \
    --ab-split-ablate 0:0,0:1,0:32,0:512,0:2048,0:16,0:64,0:128,0:2,0:4,0:256,0:0
  ```

  Probe bits:

  | bit | stage |
  |---|---|
  | 1 | beams |
  | 2 | box |
  | 4 | track |
  | 8 | list load |
  | 16 | node gather |
  | 32 | centred beams |
  | 64 | centred gather |
  | 128 | offsets |
  | 256 | 8 barriers |
  | 512 | rays |
  | 2048 | triangle geometry |
  | 1024 | tyres (not idempotent; not used) |
  | 4096 | nodes (not idempotent; not used) |

  The logs are `out/step-floor/twice_{lab8_1,lab8_3,pile8_3,lab2_3}.log`. The `*_2` logs
  were killed by the alarm and hold no data.

None of the probes is in product code. The patch was reverted after measuring.

## 7. Candidate (e) reconciled, and measured (2026-12-03)

**Verdict: (e) is under 2 % on every row measured, so it was not built.** Its lossless
remainder, folding the front's post into the next substep's triangle step, has a
bit-identical bound of at most +1.3 % of the frame. The other parts of the claimed 1.5 ms
are not removable. Three of them are state machines or the hit tests themselves, and the
four build launches must stay in a static schedule.

### 7.1 What a reuse substep launches

These are the default flags on main (03eadd1c2): `PERF_FLEET_KEEP`, `PERF_FLEET_FUSE`,
`PERF_FLEET_POST`, `PERF2_FLEET_HOIST`; `schedule.rs` `group_split_ops`. The work on a
reuse pass (`FK_REUSE`) is:

| launch (part) | kernel | work on a reuse pass | state it writes that a later pass or build reads | removable? |
|---|---|---|---|---|
| owners' parts (1) | `fleetPlan`, one workgroup | the pairs' scans (`fuseScans`), the offered prefix, `flOwnerPlan` per car (`FL_RESET` / `FL_FIX`), `fkCheck`, `fkDecide` (the hoist's stale groups, reuse or build), the pass's indirect arguments | owner records, the mode `FK_MODE`, every later front launch's arguments | no: it decides reuse or build and sizes everything after it |
| triangles / points (2) | `fleetFront` with `SPLIT_TESTS` | each triangle's throttle step `flTriangle` (`cwait` / `cidle`, near-box test, the tested list, the `fkListed` mark), `fhGiant` | the throttle record `gMisc[vvTri]`, `fkListed` (read by the tests' `fkPairTry` and the post), the giant mark (read by the next `fkDecide`) | no: it is a per-triangle state machine every pass (the earlier dissection found that skipping it changed results on `lab8_t18`) |
| grids (3) | `fleetWideTests`, step word | `fkTest`: the kept pairs' hit tests (`fkPairTry`) | the hits, the marks, anti-clip memory | no: these are the hit tests |
| sorted copy (4) | — | not scheduled with FUSE | — | — |
| listed prefix (5), walk (6), pairs' prefix (7), pairs (8) | plan / tests | none: zero workgroups on reuse | — | not with a static schedule: any substep may build (hoisted-detection.md §8.1, task 2) |
| post (9) | `fkPost` | `vvThrottleEnd` for each triangle listed this pass | the throttle record, the marks cleared | as a launch, yes, by folding it into the next pass's `flTriangle` (the same thread and triangle); the work stays |

**Why folding the post is bit-identical, and what it needs.**
- `vvThrottleEnd(t)` reads and writes only triangle t's record and marks. Nothing reads
  them between the post and the next `flTriangle` of t (`fkListed` readers: the tests,
  the walk and the walk's big triangles, all before the post).
- It also reads the owner's `FL_FIX` of that pass, which the next plan rewrites before the
  next triangle step. That bit must be saved per owner.
- A triangle whose next element launch is empty (`any == 0`), or whose car leaves the
  fleet passes, must still get its update before the record is next read.
- The last substep of a frame keeps its post launch, so the state at frame end is the same.

### 7.2 Its bound, measured bit for bit

The measurement build (`engine/out/step-floor/post_twice.diff`, reverted after use) launches
the post a second time. The second launch costs the launch and each triangle's prologue,
and finds nothing to do:
- `PERF2_POST_TWICE` (second word, bit 8, pad bit 14) adds a second launch after the post.
- `fkPost` toggles bit 2 of `fkListed`: set by the first launch, cleared by the second.

Its cost is an upper bound on what folding can save, because folding removes one such
launch and keeps the work. Command: `ROUNDS=2 tools/scenario-matrix/run.sh perf2=256 ROW…`.
Every row was bit for bit (`yes`), with each side twice, interleaved. All runs were under
the third session's CPU load.

| row | run 1, on / off ms | run 2, on / off ms | bound |
|---|---|---|---|
| `lab8_t2` (97.4 % of passes reuse) | 10.291 / 10.161 (+1.3 %) | 10.239 / 10.229 (+0.1 %) | ≤ 0.13 ms, ≤ 1.3 % |
| `pile8` (82.4 % reuse) | 13.232 / 13.245 (−0.1 %) | 13.907 / 13.774 (+1.0 %) | ≤ 0.13 ms, ≤ 1.0 % |
| `lab8_t18` | 13.960 / 13.841 (+0.9 %) | 13.888 / 13.818 (+0.5 %) | ≤ 0.12 ms, ≤ 0.9 % |
| `derby20_t2` | 25.806 / 25.507 (+1.2 %) | 25.663 / 25.467 (+0.8 %) | ≤ 0.30 ms, ≤ 1.2 % |

`pile8`'s two runs differ by 4–5 % from each other: the machine's load changed between
runs. Within each run, the on and off sides agree within 1 %.

The bound for fusing the triangle step, the tests and the post into one workgroup per owner
on reuse passes is the same size: their launches stay in the schedule (builds need them
apart) and would run empty instead.

### 7.3 Candidate (d) by launch sizing alone: not bit-identical

A group's levels launch on a substep with no hit takes the early end in
`explicit_beams_fleet_once.slang`. That end still writes, for each member:
- the level word 0 (when an owner is open);
- `flOwnerEnd`: the per-car counts `flVehAt(1..4)` and the owner words cleared;
- `flArgsZero`.

A zero-size launch would leave all of these unwritten. They would have to move to another
launch, and that touches the levels' kernel (PR #193), so (d) was not built.

### 7.4 Where the reuse substep's time is

From the §2.2 member-path profile of `lab8_t2`, µs a launch timed:

| launch | µs |
|---|---|
| owners' parts | 37.0 |
| grids (the kept tests) | 19.9 |
| triangles / points | 14.9 |
| post | 6.4 |

The owners' parts are one workgroup doing per-car and per-pair serial work: the scans,
`flOwnerPlan`, `fkCheck` and `fkDecide`. At about 1 ms a frame untimed, it is the only
large lossless target left in the front. Speeding it up means changing the kernel's
inside, not removing launches. It is not measured here.
