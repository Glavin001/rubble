# Car-against-car contact tests that scale with real contact (2026-12-01)

Branch `claude/fleet-tests-scale` (from `claude/pile32-levels-chrome`: main, the measurement
tools and `PERF_LEVELS_ONCE_OFFSETS`). The question: the tests between cars (the fleet front:
scans, owners' parts, triangles and points, grids, walk, prefixes, pairs, throttles;
`GroupOp::Fleet` parts 0–9) should cost nothing for cars far apart, little for cars resting
against each other, and only the new near-pairs otherwise. What do they cost today, how often
does what they compute change, and what architecture makes them scale, losslessly?

Machine: M3 Max, wgpu on Metal (the lab's split path), the GPU shared with other sessions
through the lock. Car: the generated sedan (`out/gen/sedan_new`). Bit-exact on. Rows: the
scenario matrix's states (`pile8`, `pile32`, `clash32`, `apart32`, `mountain20_t7`); the levels
fix on (`RUBBLE_PERF_FLAGS=970457029`, the defaults plus `PERF_LEVELS_ONCE_OFFSETS`) unless said.

## 1. Where the tests' time goes (measured)

`PROFILE_SPLIT=1 tools/scenario-matrix/run.sh perf=268435460 ROW` (each dispatch a timed pass,
ms a frame of 34 substeps; `RUBBLE_SPLIT_DISPATCH_TIMING=1` gave the same table to 0.05 ms):

| kind | pile8 | pile32 | clash32 | apart32 | mountain20_t7 |
|---|---|---|---|---|---|
| frame, untimed (on side of the matrix) | 13.2 | 36.8 | 27.3 | 21.5 | 39.4 |
| fleet scans (own dispatch when not fused) | – | – | 0.49 | 0.47 | 0.41 |
| fleet owners' parts (one workgroup) | 1.10 | 1.41 | 0.80 | 0.73 | 1.43 |
| fleet triangles, points | 0.52 | 0.92 | 0.07 | – | 1.75 |
| fleet grids (with kept candidates: their tests) | 0.58 | 0.63 | 0.13 | – | 0.97 |
| fleet listed prefix (one workgroup) | 0.04 | 0.61 | 0.00 | – | 0.48 |
| fleet walk | 0.43 (2 builds) | 3.78 | 0.06 | – | 6.03 |
| fleet pairs' prefix (one workgroup) | 0.08 | 0.75 | 0.00 | – | 0.57 |
| fleet pairs | 0.13 | 0.61 | 0.00 | – | 0.58 |
| fleet throttles | 0.22 | 0.24 | 0.03 | – | 0.24 |
| **tests, sum** | **3.1** | **8.9** | **1.6** | **1.2** | **12.5** |
| launches a frame (empty, untimed) | 446 (146) | 446 (7) | 378 (222) | 378 (240) | 378 (2) |

The levels (resolution, not tests) are another 0.6 (apart32, groups of one) to 11.8 ms
(mountain20_t7); the cars' own steps the rest.

**Threads launched against threads that find work**, per substep (a throwaway probe, counters
and per-owner set hashes in gAcc read back after 10 frames, 338 substeps; the patch and its
scripts are in `tools/fleet-tests-scale/`):

| per substep | pile32 | mountain20_t7 | pile8 | clash32 | apart32 |
|---|---|---|---|---|---|
| kept candidates' mode | front (never kept) | front (never kept) | reused (≈1 build a frame) | mixed | – |
| plan pairs / overlapping this substep | 125 / 65 | 125 / 109 | 18 / 16 | 15 / 6 | 0 / 0 |
| triangles, points: threads → listed triangles, gathered candidates | 18,432 → 15,841, 16,296 | 11,776 → 11,273, 39,057 | 4,608 → kept | 8,616 → kept | 0 |
| grids: workgroups → owners with candidates | 32 → 30 | 20 → 18 | (kept tests: ~640 pairs) | (kept tests: ~68,000 pairs) | 0 |
| walk: threads → threads that list a pair | 63,576 → 5,208 (8 %) | 58,368 → 1,315 (2 %) | – | – | 0 |
| pairs: threads → pairs → hits | 14,737 → 14,479 → 169 (1.2 %) | 4,856 → 4,637 → 33 (0.7 %) | | → 14.5 hits | 0 |

**How often the outputs change from one substep to the next** (owners whose set changed, of
the owners with a non-empty set):

| | pile32 | mountain20_t7 | pile8 | clash32 |
|---|---|---|---|---|
| listed triangles (throttle output) | 2.6 of 31 (7 % of substeps no change) | 0.04 of 20 (96 % no change) | 0.17 of 8 | 2.1 of 11 |
| gathered candidates (points in an owner's box) | 20.7 of 30 (never unchanged) | 9.0 of 18 (never) | kept | kept |
| listed (triangle, point) pairs | 23.5 of 28 (never) | 4.6 of 6.8 (never) | kept | kept |

So the exact sets change every substep for most owners in a pile: a "rebuild only what
changed" scheme keyed on exact set equality would rebuild nearly everything. What changes
slowly is geometry within a margin, which is what a skin (Verlet list) exploits.

**Why `PERF_FLEET_KEEP` is unused on piles** (`FK_DEBUG=1`): `fkDecide`'s third rule, a car with
more plan partners than a build covers (`FK_COVER` = 8). pile32's cars have 2–11 partners in
the plan (14 of 32 have more than 8), mountain20_t7's 3–19. Every attempt stops before its
gather and backs off (136 passes doubling to 2,176). pile8 and clash32 (at most 8) keep lists.

**What apart32 spends 1.2 ms on with nothing touching:** the plan forms a group of one per car
(contact groups' rule), so `vvArgs` sizes the fleet's scans (a thread a pair, of zero pairs, and
with the kept candidates a thread a node) and the first plan (one workgroup) for every substep:
owners' parts 0.73–0.82 and scans 0.47–0.49 ms a frame, plus the groups' levels for groups of
one 0.56–0.60 (their frame end runs there) and 240 empty launches (0.34 ms between passes).
The vv gate (`plan::vv_wide`) would zero these, but only on the wide frame, which a browser
never takes (`vv_wide_gpu::default_on`: off on wasm32) and the lab's rows do not take either.

## 2. Designs weighed

What every candidate must keep: the same hits found on the same substep, applied by the
levels in the specification's order with the same fixed-point sums. The front's output is
the hit list and the triangles' marks and throttle states; the levels sort hits canonically,
so a design may find hits in any order but must find exactly today's set and set the same
marks (the throttle update reads them).

**(a) Candidate sets kept across substeps for groups of any size.** The machinery exists
(`PERF_FLEET_KEEP`, contact-groups-design.md §8.10, §8.12): a Verlet list of (triangle, point)
pairs built with a skin, every substep's exact tests on the kept pairs, rebuilt on the GPU when
a node's motion relative to its car's reference passes the skin. Conservative by §8.10's
argument: a pair today's walk would list has its point within the triangle's box grown by the
range and CLIP_DEPTH plus travel; since the build each node has moved relative to its car's
reference by at most its class's bound, and the two references relative to each other by at
most the allowance between cars, so the point was in the build's padded box. Lifting the cover
changes none of that (a covered partner is covered whatever their number). Built (§3).

The data says what limits it on piles, beyond the cover:
- *The skin is too thick in a pile.* At a pile build every node was wild (pile32 17,536 of
  17,536, mountain20_t7 10,960 of 10,960), so the triangle boxes are padded by the wild
  allowance (35 cm) plus the allowance between cars (up to 30 cm). pile32's build listed 1.72
  million pairs (most an owner 124,000) against today's 14,500 a substep, past the fleet's room
  (32 × 32,767): the build is voided. mountain20_t7's lists fit (211,000 pairs, 46 × today's
  4,600) and are reused on 32 of 34 substeps, about a wash against today's walk.
- *Why every node is wild:* a node is "hot" (wild for 4,096 substeps) once it moves 2.5 cm
  relative to its car's reference, and the reference is a translation. Rotation is not in it.
  Measured from node positions dumped every 8 substeps (`tools/fleet-tests-scale/rigid.py`):

  | share of nodes past 2.5 cm (5 cm) of the reference | 8 substeps | 16 | 32 |
  |---|---|---|---|
  | pile32, translation | 21.6 % (5.7 %) | 49.3 % (21.5 %) | 80.0 % (48.0 %) |
  | pile32, best rigid motion | **1.2 % (0.3 %)** | **7.5 % (1.0 %)** | 19.5 % (6.2 %) |
  | mountain20_t7, translation | 40.7 % (12.4 %) | 72.0 % (40.3 %) | 90.2 % (71.7 %) |
  | mountain20_t7, best rigid motion | 25.3 % (8.8 %) | 51.2 % (25.1 %) | 73.1 % (50.7 %) |
  | pile8, translation | 43.2 % (10.0 %) | 71.5 % (43.2 %) | 83.6 % (71.7 %) |
  | pile8, best rigid motion | 36.4 % (5.5 %) | 64.1 % (36.2 %) | 76.8 % (64.6 %) |

  In pile32 the cars mostly tumble as bodies: a rigid (rotation and translation) reference
  would keep 99 % of nodes calm for 8 substeps and 92 % for 16, so a 5 cm calm skin would hold
  for tens of substeps. On the mountain and in pile8 the cars deform and vibrate: a quarter to
  a third of nodes leave 2.5 cm of any rigid motion within 8 substeps, so no node-motion skin
  of a few centimetres lasts there; only a thick skin does, and its lists are tens of times
  today's pairs.

**(b) Grids per group, or only for the triangles in the group's overlap volume.** The grids
are 0.6–1.0 ms a frame on the piles and their work is already per owner (owners with
candidates: 30 of 32, 18 of 20); the walk that reads them is where the cost is, and 92–98 % of
its threads find nothing because a pile's listed triangles (86–96 % of all triangles: the
approach test resets throttles every substep) are walked whatever their neighbourhood.
Restricting the walk to triangles whose box meets a partner's *points* box (not the partner's
whole box) is lossless (a triangle whose padded box holds no partner point lists nothing) but
moves the per-triangle test into the throttles' dispatch; it saves part of 3.8–6.0 ms. Not
built.

**(c) Owner-pair culling by swept bounds.** Already the scans' job (the plan's frame boxes,
then each substep's box test per pair: 65 of 125 plan pairs overlap on pile32). Cars in a pile
touch most of their partners, so this culls little more. Not built.

**(d) No launches for a frame without a group of two.** Lossless: with groups of one only there
is no pair, so the scans find no partner, the first plan offers nothing and no test runs;
what the plan's run also kept (the kept candidates' reference motion and clock) are choices of
path. Built with (a) under the same switch: `vvArgs` sizes the fleet's scans and first plan 0
when the plan has no group of two or more, and sets the offered total to 0 as that plan would
(the members' rest then tracks nothing). The groups' levels still launch (a group of one's frame
end runs there); gating them needs an argument slot of their own (not built).

**Ranking by the data:** (a)+(d) first (built: the cover, the room and the gate, which every
pile design needs); then a rigid reference for the kept candidates (the measured route to
pile32: §4); (b) after.

## 3. What is built (`PERF_FLEET_KEEP_PILE`)

Switch: `explicit_plan::PERF_FLEET_KEEP_PILE` = 1073741824 (bit 30 for `set_perf_flags`'
callers), **off by default**. The split copies' perf word has no free bit (27–31 are the level
slots), callers' bits 0–29 are taken (28 is the host-only `PERF_LEVELS_ONCE_OFFSETS` here and
`PERF_SELF_BY_TRIANGLE` on `claude/self-collision-by-triangle`, which carries it as bit 29 of the
word after the beam order; 29 is `PERF_FLEET_WALK_BOX`, carried as bit 30 there). So callers'
bit 30 is carried as **bit 28 of the word after the beam order** (`keep_pile::pad_of`; first bit
31, which collided with the tests' small-groups bit: §6). Turned on by
`RUBBLE_FLEET_KEEP_PILE=1`, `FramePlanner::set_fleet_keep_pile`, `--ab-switch perf=1073741824`
or `--ab-switch keeppile` (vehicle_lab and engine-cuda's explicit_replay), and the lab page's
"contact candidates kept on piles" checkbox (`fleetKeepPile`, URL `fleetKeepPile=1`, ORs the bit
into `perfFlags()`). Edge contact leaves it off (`PERF_FLEET_FAMILY`). It needs
`PERF_FLEET_KEEP` (on by default).

Kernels (`explicit_beams_fleet.slang` `fkPile`, `fkCoverAt`, `fkRunRoom`, `fkPileRun`;
`explicit_beams_fleet_keep.slang`; `explicit_beams_fleet_plan.slang`; `explicit_beams_vv.slang`
`vvArgs`):
- **The cover.** A build covers up to `vvRoom()` partners a car (every other car of a fleet of at
  most 33; 32 at most), in a region after the levels' (`plan::fleet_pile_words`: an epoch word,
  then per car a count and its partners). The owners' rooms and their prefix in the build's run
  are worked out once a build (`fkPileRun`, lane 0), not in `flPrefix`'s count.
- **The run's room.** The build's candidate run, its sorted copy and ranks at the fleet's room
  (`vvRoomCp`, as the front's own run), not `VV_PART` times the contact points.
- **Whose cover.** The pile region's epoch is the build's that wrote it; a pass with the switch
  whose list another path built (the switch off for a while) builds, after two substeps of
  tracking (that path's waits, the cover's backoff first, and its record of builds past the room
  are cleared: choices of path); a pile build zeroes the counts of the cover without the switch,
  so a pass without it after builds too. Without this, switching would let a stale cover call a
  pair covered that the list does not hold.
- **(d)** in `vvArgs`, above.
- One schedule change on the default path, results the same: the build walk's two `fkWalk` call
  sites are one (it is large; one copy fewer in `split_tests`).

Old states load: the pile region is at the end of the fleet's gNext words, so a fixture saved
before it reads zeros there (wgpu: `snapshot_from_bytes` pads; CUDA:
`portable::pad_fleet_next`). An edge-contact fixture (`*_e` rows) has regions after the fleet's
and is not readable by this layout (not in the gate).

## 4. Evidence

### Bit for bit

- `tools/scenario-matrix/run.sh keeppile` on the 12 default rows and clash8, clash32, apart8,
  apart32 (Mac): see the table below.
- CUDA (Modal, `ENGINE_CUDA_FMAD=0 tools/scenario-matrix/run.sh --cuda keeppile`): see below.
- `fleet_keep_pile_gpu` (new): 18 generated sedans, nine parked 15 cm apart and nine dropped on
  them sliding off (approach, touch, rest, separate; one group of 18; most hits an owner 22),
  80 frames of 17 substeps each way from one state, every state word compared: bit for bit with
  and without self split. With self split the switch built 15 lists and reused them on 451
  substeps (without it: none; the cover); without self split the lists pass an owner's share
  and the pile takes today's front. The test masks one word per car, `VV_FLAGS.x` (the vehicle
  grid's "big" flag): **a finding**, it differs run to run with the *same* flags on both sides
  in this dense scene (a vehicle-grid bucket over `VV_SLOTS`: which car is "big" follows atomic
  order). Physics words are unaffected; reported as a follow-up, not fixed here.
- `fleet_contact_gpu` (1), `group_split_gpu` (3), `explicit_contact_gpu` (26, 2 ignored as on
  main), `levels_once_offsets_gpu` (1) with `RUBBLE_FLEET_KEEP_PILE=1` (the switch on both sides
  of every A/B they run), `RUBBLE_BIT_EXACT=1`: pass. `explicit_loop_cap` (6): pass (new loop
  ids 1040, 1041). `engine-exec` lib tests (29): pass.
- Build checks: `check.py` ok (allowlist lines raised: `explicit_plan.rs` +3, engine-cuda
  `explicit.rs` +1); `compile_cost.py --check` 0 failing; `--dup-check` 0 failing (fleetplan back
  to its line by computing a pile build's rooms once, `fkPileRun`; split_tests under its line by
  one `fkWalk` call site); `inline_budget.py`: the fleetfront modules' line raised 2979 → 3089
  (+110 inlined lines: the pile cover's addresses in `fkPoint`); Chrome's validation
  (`EXPLICIT_WGSL_MODULES_ONLY=1 node --experimental-websocket explicit-wgsl-check.mjs`): all 598
  modules compile. No new `#include` (fan-out unchanged).

### Time

Mac, wgpu, `WORST=1 tools/scenario-matrix/run.sh keeppile ROWS` on the commit, the matrix's
own flags (the defaults: levels-once off for these cars), on vs off in one process, 3 rounds of
10 frames, ms a frame (worst frame on / off):

| row | on | off | delta | bit for bit |
|---|---|---|---|---|
| drive | 3.161 | 3.159 | +0.1 % | yes |
| tumble | 3.109 | 3.106 | +0.1 % | yes |
| wall | 3.876 | 3.865 | +0.3 % | yes |
| pile2 | 8.768 | 8.760 | +0.1 % | yes |
| pile8 | 13.342 | 13.372 | −0.2 % | yes |
| pile32 | 57.780 | 58.154 | −0.6 % (71.8 / 66.9) | yes |
| headon | 9.238 | 9.233 | +0.1 % | yes |
| side | 10.735 | 10.764 | −0.3 % | yes |
| bricks | 3.563 | 3.547 | +0.5 % | yes |
| rocks | 3.766 | 3.762 | +0.1 % | yes |
| barrier | 8.018 | 8.054 | −0.4 % | yes |
| truss | 1.611 | 1.593 | +1.1 % (no vehicle contact: noise) | yes |
| clash8 | 19.262 | 19.274 | −0.1 % | yes |
| clash32 | 27.920 | 27.883 | +0.1 % | yes |
| apart8 | 10.990 | 10.968 | +0.2 % | yes |
| **apart32** | **20.115** | **21.844** | **−7.9 %** (21.3 / 24.0) | yes |
| mountain20_t7 | 43.254 | 44.290 | −2.3 % (47.4 / 51.0) | yes |

`verdict: PASS; 17 rows in 77.9 s`. With the levels fix on both halves
(`RUBBLE_PERF_FLAGS=970457029`): pile8 12.88 / 12.94, pile32 37.18 / 36.33 (+2.4 %, worst frame
42.2 / 39.4), clash32 27.18 / 27.18, **apart32 19.11 / 21.64 (−11.7 %)**, mountain20_t7 38.74 /
39.66 (−2.3 %, worst 42.6 / 45.1); PASS.

Where it moved (`PROFILE_SPLIT=1`, switch on, levels fix on, ms a frame): apart32's tests 1.2 →
0.07 ms (no scans, no owners' parts; 308 of 378 launches empty and the groups' levels 0.44 ms
left); mountain20_t7's tests 12.5 → about 8.4 ms (the walk 6.0 → 2.6 in two builds a frame, the
grids' dispatch 1.0 → 2.4 now testing 211,000 kept pairs a substep, the prefixes and pairs gone
on reused substeps). pile32 does not move: its pile builds list 1.7 million pairs, past the
fleet's room, and back off (the +2.4 % and the worst frame are the failed builds' listings,
one each 136 to 2,176 substeps).

CUDA (Modal T4, `ENGINE_CUDA_FMAD=0 MODAL_OPTS="--pack 4 --env WORST=1"
tools/scenario-matrix/run.sh --cuda keeppile` on the same 16 rows, the matrix's own flags; the
clash32 and apart32 portable fixtures made on this branch, the others older and padded at load,
`portable::pad_fleet_next`): **every row bit for bit, `verdict: PASS; 16 rows on Modal T4, in 4
container(s)`**. ms a frame on / off: drive 4.155 / 4.000 (+3.9 %, one car, no fleet dispatch:
noise), tumble 4.133 / 4.120, wall 4.247 / 4.250, pile2 12.543 / 12.570, pile8 21.994 / 21.982,
pile32 105.865 / 104.051 (+1.7 %, the failed builds), headon 13.352 / 13.385, side 15.711 /
15.712, bricks 4.482 / 4.489, rocks 4.074 / 4.065, barrier 11.672 / 11.704, truss 1.306 / 1.306,
clash8 27.797 / 27.806, clash32 49.149 / 49.046, apart8 18.558 / 18.557, apart32 34.368 / 34.373.
apart32 does not move on CUDA: that host takes the wide frame for a plan without a group of two
(`set_vv_wide_seen`), whose gate already zeroes these launches (inference from the code path; not
profiled on the T4).

Reading: (d) is a clean win wherever no two cars are near (apart32 −8 to −12 %, 1.7–2.5 ms a
frame; in a browser every frame of a spread-out fleet). (a) holds a list on the mountain but
with the translation reference's thick skin it buys about 1 ms of the frame, and on pile32 it
cannot hold a list at all. The tests are not yet proportional to contact on piles; §5 says what
would make them so.

**Not run:** `fast-check.sh` (no fast-check fixtures in this worktree; the matrix replaced the
rung); Chrome's frame-locked bit-for-bit A/B on the lab page and the peak gate with
`EXTRA_QUERY=fleetKeepPile=1` (the switch is off by default; no release web build here), so no
Chrome timing; `perf-verify.sh` and Metal `vehicle_parity` (native Metal runs the unsplit path,
where the switch does nothing); the mountain rows on CUDA (no portable fixtures made for them).

## 5. What remains for 20–32 cars

- **A rigid reference for the kept candidates** (pile32): per car a rotation and translation
  fitted to its tracked nodes (sums of r × m and the build's second moments, a 3×3 solve in
  `fkDecide`), node bounds against that field, and the bound between two cars as the largest
  difference of their two affine fields over their boxes' overlap (corners: a convex bound),
  plus |ω|·(the largest triangle) for a point against a triangle's nodes. Sound for any fitted
  motion, as today's translation is. By the rigid-fit table, pile32's nodes would stay calm for
  16–30 substeps: kept lists of a few times today's pairs, the walk, grids, two prefixes and the
  pairs gone on most substeps: about 5–6 of pile32's 8.9 ms of tests (inference from §1's
  split). It does not help the mountain or pile8 (deforming cars).
- **The serial plans.** Owners' parts, listed prefix, pairs' prefix: one workgroup each, 17–42 µs
  a substep, 1.4–2.8 ms a frame on the piles, mostly latency (a prefix over 20–32 values). Fusing
  the prefixes into the dispatches that produce their counts (a last-workgroup-done prefix) is
  lossless and saves launches and waits; not built.
- **The walk on deforming piles** (mountain20, pile8): 92–98 % of walk threads find nothing.
  Listing only triangles whose padded box meets a partner's points' box (design b).
- **The groups' levels for groups of one** (apart32 0.6 ms): their own argument slot, sized only
  for the last substep's frame end when no group of two exists.
- Options that change results (owner's decision, not proposed): coarser contact (a node skin of
  a few cm tested every k substeps) or approach-based throttling of whole car pairs.

## 6. Round two (2026-12-01): the walk restricted, the rigid reference, the serial plans

Merged `origin/claude/vehicle-architecture` first. Each lever behind the same switch, measured on
the Mac (wgpu, `run.sh keeppile`, levels fix on both halves) and, from the owner's instruction
on, on CUDA (Modal T4, `ENGINE_CUDA_FMAD=0`).

**A bit collision, fixed.** The switch was carried in bit 31 of the word after the beam order;
that bit is also the tests' "levels for any size for the small groups too" (`fleet_contact_gpu`,
`set_ablation2(0x8000_0000)`, read in `explicit_beams_split.slang`). So `keeppile` also changed
the small groups' levels schedule (bit for bit, as that test proves: no wrong result). Moved to
**bit 28** (`keep_pile::pad_of`, `flags_of_pad`, `PAD_MASK`; bits 0..13 of that word are the
`EB_A2` ablation mask, 29 another branch's `PERF_SELF_BY_TRIANGLE`, 30 the walk box, 31 the
tests'). Re-measured (Mac, levels fix on): pile8 13.04 / 13.02, pile32 37.67 / 36.67 (+2.7 %),
mountain20_t7 38.76 / 39.88 (−2.8 %), clash32 27.62 / 27.26, apart32 19.05 / 21.55 (−11.6 %);
every row bit for bit. The collision did not explain the times.

**Lever 1, the walk restricted to triangles near a partner's points: removed.** Each owner's
gathered candidates stamped the cells of a 16³ grid over the owner's box (the pass clock as the
stamp, no clearing); a triangle whose box (grown past the walk's own by 1 cm and 1e-5 of the
coordinates: the raw corners with the largest contact offset, the range, the corners' fastest
travel, the fastest candidate's) meets no stamped cell lists nothing (a monotone, clamped cell
index: conservative). Two placements, both bit for bit, both slower on pile32, the row it targets
(Mac, levels fix on): a compacted list built in the grids' dispatch, the walk sized from its
prefix: pile32 **+13.0 %** (41.39 / 36.64); an early return in each walk thread: pile32 **+18.2 %**
(43.77 / 37.01). A triangle's cell test (60 to 500 cells, a dependent load each, all of them when
nothing is there) costs about what the walk's own empty thread did; the first placement also
moves it onto 32 workgroups. Patches: `tools/fleet-tests-scale/near-compacted-v1.*`,
`near-early-exit-v2.*`.

**Lever 2, the rigid reference: removed (superseded).** Each car's reference became t + ω × (r −
c), ω the least-squares rotation of its sampled nodes' motions (fixed-point sums in the owner's
grid counts between the grids' dispatch and the next gather; a 3×3 solve in `fkDecide`; predicted
a pass ahead); node bounds against it; two cars' bound the largest difference of their affine
fields at the corners of each car's box at the build (convex), plus the larger rotation times the
diagonal of the two boxes' union (every node lies in its own car's box). CUDA (T4, the matrix's
own flags): bit for bit on pile8, pile32, clash32, apart32, but **pile8 +25.6 %** (27.52 / 21.91),
pile32 +1.8 %, clash32 −3.1 %: the reach term (metres times the rotation) rebuilds the lists as
often as before at a dearer build. Superseded by the hoisted-detection design's per-pair
relative-motion trigger. Patch: `tools/fleet-tests-scale/rigid-reference-lever2.diff`.

**Lever 3a, the plans' prefixes over the lanes: kept in the switch.** `flPrefix` ran lane 0's
serial chain of loads for fleets of at most 64 cars; with the switch the lanes' scan (integer
sums: the same prefix). Mac, levels fix on, with the bit fix: pile8 −1.9 %, pile32 +0.8 % (from
+2.7 % without it), mountain20_t7 −2.2 %, clash32 −0.3 %, apart32 −11.6 %; bit for bit. The
fleet-plan modules' duplication line raised 3665 → 3686 (`flPrefix`'s branch).

**Lever 3b, the levels for groups of one on their own argument slot: built, reverted unrun.**
`vvArgs` words 48..50 (`ARGS_BYTES` 192 → 208), zero without a group of two, sizing the levels of
the substeps before a frame's last (not on a wide frame, whose gate already zeroes them): a group
of one with nothing offered runs only `flOwnerEnd` on zero counters and `flArgsZero` on zero
arguments until its frame's end, which the last substep still runs. Reverted with lever 2 before a
run, since the next design (§7) changes the frame's launches wholesale.

**CUDA's own split** (pile32, T4, the switch on): the group kernel (levels) 48.5 of 104 ms, the
members 22.8, the tests' kernel (grids, walk, pairs) 15.6, the fleet's plans 3.7 (102 launches,
37 µs each), the front 1.6, the throttles 0.4.

## 7. Next: the hoisted detection (the owner's chosen design)

`origin/claude/hoisted-detection` bounds detection hoisted out of substeps 1–33 at 1.45–1.69× on
CUDA (car-against-car alone: pile8 21.7 → 16.8 ms, pile32 103 → 74.1, mountain20_t7 70.7 → 45.5)
and measures the trigger that is sound at the peak: a node's motion relative to its partner
triangle's vertices (about 5–6 rebuilds a frame at a 10 cm margin, 1.3–2.8× today's pairs tested
each substep), where this branch's per-car translation reference rebuilds 34 times a frame at
2.5 cm on pile32. Its steps 1 and 2 for car-against-car (a per-node slack recorded at each build,
a stale mark for owner and partners when a node passes it, a partial rebuild of the stale owners
only, indirect and empty when nothing tripped; throttles and listing folded so a quiet substep
launches only the kept pairs' tests and the levels) build on this branch's cover, room and "no
launches without a group of two". Not started on this branch.
