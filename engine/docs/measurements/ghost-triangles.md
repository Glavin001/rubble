# Ghost collision triangles (2026-12-01)

Branch `claude/ghost-triangles` (from `claude/vehicle-architecture` with
`claude/mountain20-spikes` merged). Cars: the generated sedan before the fix
(`out/gen/sedan_base`, `RIG_TRI_DETACH=0`, the same JBeam as the sleep study's and the spike
study's car) and after (`out/gen/sedan_new`); both from `vehicle_gen_rig sedan` on this branch.

## The decision

**A collision triangle dies when the structure it stands for comes apart, written into
the content by the generator.** Every triangle on two or more parts whose own kill list
does not already cover its separation gets Rubble's `rubbleDetach` (spec §18.5): a list of
conditions, each an all-of list of the fastenings (break groups) of one way its part can
come off the body; the triangle dies once one condition holds. JBeam's own rule (any side
beam, or one break group) cannot express "every fastening has let go", so this needed a
minimal engine feature: the loader turns each condition into **watcher beams** (zero-force
records on one node, after every other beam) placed in the triangle's free kill slots, so
the kill test stays spec §18's "any listed beam broken", unchanged in the contact kernels. A
watcher breaks once every group it watches has been set off (read from the last step's
group slots, as a torsion bar's watch), and sets off a group of its own, which chains
watchers past 8 groups and feeds an any-of watcher when a triangle has several conditions.
No length threshold: the stretch ratio appears only as a detector in the diagnostics.
Intact structure keeps its whole skin (the triangles, their order, the beams and the 172
open edges are unchanged), and a car that does not lose a part runs bit for bit as before.

**For review:** the only kernel code is `jwatchUpdate` in `explicit_beams_jbeams.slang` (the
beam phase), about 20 statements. `beamUpdate`, which inlines it, has two call sites in 60
kernels (the beam phase and the hits' re-updates), so `compile_cost.py --dup-check` puts
those 60 kernels 76 statements past their lines; those lines are left for the owner's
decision, not raised (below). An earlier form (a record walked inside `triangleDead`) grew
the contact modules by about 2,000 inlined lines and was replaced.

## Extent (static analysis of the loaded cars)

`cargo run --profile fast -p engine-softbody-lab --example ghost_triangles -- MOD [--all] [--json F]`
loads a car as the lab does and lists every collision triangle whose nodes can come apart
without any beam of its kill list breaking (an edge not joined through beams that pull and
never break plus its kill beams and their groups); `tools/vehicle-gen/tools/tri_cuts.py`
gives each open edge's minimal cut in break units, `part_graph.py` the parts and their
fastenings.

| car | collision triangles | ghosts | with no kill beam | spanning two or more parts |
|---|---|---|---|---|
| generated sedan | 574 | **94** | 9 | 94 |
| police sedan | 574 | 94 | 9 | 94 |
| wagon | 544 | 91 | 9 | 91 |
| Mach 1 (1969) | 414 | 67 | 10 | 67 |
| 4x4 | 504 | 71 | 7 | 71 |
| authored sedan (`.truck`, not shipped) | 740 | 654 | 499 | (one structure: RoR cab triangles break only by Rubble's `.truck` extension, 241 have a list) |

The sedan's 94 by the parts they join: a wheel and the body or bumpers 28 (the closed
underside and hole caps use the tyre-front nodes `whe*_f3`/`_f2`: tris 98-123, 152, 153);
rear bumper and body 27; hood and the front bumper 10, the body 9, each fender 8; corner
triangles of bumper, fender and hood 4. Why: their cross-part sides carry no beam
(`JbeamAeroTri` records, k = 0) or a SUPPORT beam that breaks only past about 100 times its
length, and the seam bridges have no group (one group per triangle killed 19 bridges with
one bolt, `generated-vehicles-lessons.md` §4). What holds the parts (break units,
`part_graph.py`): a front wheel one group to its hub (the hub four to the subframe and
body), a rear wheel its group plus the half-shaft, the hood four (two hinges, two latches),
each fender eight, the rear bumper with its impact beam seven; the front bumper is part of
the body's never-breaking structure.

## The fix

- `engine-softbody`: `rubbleDetach` parsed (`jbeam_triangles.rs`: group names or a beam's
  two nodes); `ExplicitBeams::tri_detach` (the conditions, as beams standing for their
  groups) for the audit; `explicit_tri_detach`: the structure, the rule, the audit, and the
  watchers (`add_detach_watchers`, `watch_beam`, ext bit `EXT_WATCH` / `EXT_WATCH_ANY`).
  A condition entry that is a beam with no group gets a group of its own. On the sedan: 31
  watcher records (4,343 records before, 4,374 after).
- Slang: `jwatchUpdate` in `jbeamExtUpdate` (the beam phase). `triangleDead`, the plan and
  every contact kernel are main's.
- Generator (`gen2/export.rs`): the car is written, loaded, the rule computed on what the
  solver sees, and written again with each triangle's `rubbleDetach` (a modifier row like
  `breakGroup`; the triangle rows are not reordered). `RIG_TRI_DETACH=0`: as before.
- The rule (`explicit_tri_detach::detach_conditions`): components = the nodes the pulling,
  never-breaking beams join; units = a break group or a lone breakable beam; for each
  component the triangle touches other than the main (heaviest) one, every minimal cut
  between it and the main one round a connected set of at most 3 components (each set's
  boundary, with the rest connected), except sets that hold all the triangle's components
  (they leave together and its nodes stay joined). Triangles already covered by their kill
  list get none. On the sedan: 94 triangles, 196 conditions, at most 7 on a triangle and 15
  groups in one.
- Sizes 1-5 of the set (sedan, audit ghost samples of 1.7 million): 40,810 / 5,911 / 2,162 /
  1,273 / 577, at most 2 / 3 / 7 / 15 / 26 conditions on a triangle (each condition costs
  a watcher record at load, shared by equal conditions).

## Audit against random damage

`explicit_tri_detach::audit`: per sample every break unit broken with probability 1/4, 1/2 or
3/4; a ghost is a triangle alive with its nodes apart, an early death one killed by a
condition with its nodes still joined. 3,000 samples, every generated design
(`tests/ghost_triangles.rs`):

| design | triangles on two or more parts | before: ghost triangles (samples) | after: ghost triangles (samples) | after: early deaths |
|---|---|---|---|---|
| sedan | 107 | 94 (61,866) | 28 (2,162) | 0 |
| police sedan | 107 | | 28 (2,162) | 0 |
| wagon | 103 | | 28 (2,162) | 0 |
| Mach 1 | 73 | | 34 (3,435) | 0 |
| Mach 1 gasser | 53 | | 14 (620) | 0 |
| 4x4 | 79 | | 21 (1,392) | 0 |
| truck cab | 216 | | 0 | 0 |
| box trailer | 560 | | 0 | 0 |

What remains are separations of four or more parts as one assembly with the triangle's part
still attached to them (a subframe torn out with its hubs and wheels): uniform random
damage at 3/4 breaks them; a crash rarely does.

## Physics evidence

### CPU reference (`ghost_triangles --tear GROUP V SECS`: a part thrown at V from rest, 3 s)

| part thrown | before: longest live edge at 0.1 / 1 / 3 s | after | dead triangles before / after | positions before and after |
|---|---|---|---|---|
| none (intact, 3 s) | 1.60 m | 1.60 m | 0 / 0 | bit for bit (hash cc13a977 both) |
| front left wheel, 60 m/s | 7.1 / 46.2 / 98.7 m (9 triangles past 2x) | 1.60 m | 0 / 9 | equal at 0; differ from the first frame after the wheel group broke (28 beams) |
| rear left wheel, 60 m/s | 7.2 / 47.3 / 104.2 m (10 past 2x) | 1.58 m | 0 / 10 | as above (23 beams) |
| hood, 60 m/s up | 1.61 m (no beam broke) | the same | 0 / 0 | bit for bit |
| left fender, 60 m/s | 2.97 m (20 beams broke, fender still held) | the same | 6 / 6 (side beams) | bit for bit |
| rear bumper, 60 m/s back | 1.60 m (14 beams) | the same | 7 / 7 | bit for bit |
| front left door, 60 m/s | 1.62 m (1 beam) | the same | 0 / 0 | bit for bit |

Differences begin exactly when a wheel's group breaks, never before; where no part comes off
the runs are identical.

### CPU crash suites (the generated sedan rigged in memory; before = `RIG_TRI_DETACH=0`)

`ghost_headon` steps the two cars of a head-on with and without the conditions in
lockstep and reports the first step the runs differ and the first step a condition alone
killed a triangle.

| crash (CPU reference) | first condition kill | first difference | before | after |
|---|---|---|---|---|
| 100 + 100 km/h head on, edge contact, then 1 s reverse | never | never | 12.56 m apart, 8.77 m/s, 127 beams broken, 12 dead, longest live edge 1.59 m | the same, bit for bit |
| 60 + 60 km/h, 0.9 m offset, edge contact, then reverse | never | never | 13.73 m, 10.22 m/s, 73 broken | the same, bit for bit |
| 100 + 100 km/h head on, continuous velocity contact (`continuous_backs_apart`), then reverse | step 62 (31.5 ms): the left fender's 8 fastening groups all broken (at step 60), in both cars; its watcher breaks two steps later | step 63 (32.0 ms) | 18.85 m apart, separating at 15.40 m/s; 186 broken; 12 dead; longest live edge 3.79 m | 16.11 m, 13.14 m/s; 196 broken (10 of them watchers); 34 dead (the 11 fender seam triangles of each car: 107, 367, 390-396, 446, 451); longest live edge 1.61 m |

The runs are identical until the first condition holds and differ from the next step, as
they must: the detached fender's bridges to the hood, bumper and body no longer stop
nodes. Both runs back apart (the guard asks more than 6 m).

`engine-softbody-authoring` suites on this branch: `collision_skin_open_edges` 172 of 932
(limit 172; unchanged), `continuous_backs_apart` 2 passed (offset: 13.55 m, 9.56 m/s before
and after; head on: above), `crash_invariants` 9 passed (the ledgers, "energy never
rises", the pole crashes, the cannonball: the same values as before), `gen_sedan_contact`
10 passed and the 6 on the expected-failure list failing with the same numbers before and
after (60 + 60 head on: 4 / 2 nodes past the band, 14 / 28 edges through; 100 + 100: 7 / 5
nodes, 36 / 48 edges; offset 6 / 6 nodes, 24 / 23 edges; 100 into 10: 3 / 3 nodes, 26 / 22
edges; pole 64 km/h: 64 own edges), "car-to-car crash creates no energy" the same rises
(232.5, 190.1, 125.7, 3.2 J), `generated_vehicle_lint` 13 passed and the 2 expected
failures (`skin_holes` and the every-design rule, as before).

### The late mountain states: the old and the fixed rule on the same state

`tools/vehicle-gen/tools/fixture_spans.py STATE.fx OLD.json NEW.json` reads a saved lab state
(the old car's, `--save-fixtures`: the fleet's GPU buffers) offline and judges every live
triangle twice on the same broken flags: with the old kill lists, and with the fixed car's
lists and conditions (the triangles and beams are identical; a condition holds once each of
its groups' beams has broken; on the GPU the watcher kills it 2 steps later). Its old-rule
numbers match the GPU diagnosis (`TRI_SPAN_DIAG`) exactly (car 9: 459.1 m; live 574 / 567 /
561). States: the spike study's (`mountain20-spikes.md`).

| state | old: longest live edge | old: live > 2 m | fixed: longest | fixed: > 2 m | killed by a condition |
|---|---|---|---|---|---|
| 20 cars, t 25.0 | 452.6 m | 85 | 2.4 m | 3 | 111 |
| 20 cars, t 25.42 (the spike) | 459.1 m (car 9; cars 2, 13, 17: 55, 67, 80 m) | 79 | 2.5 m | 3 | 105 |
| 20 cars, t 25.5 | 460.1 m | 79 | 2.5 m | 3 | 105 |
| 8 cars, t 27.9 | 134.4 m | 54 | 1.7 m | 0 | 68 |
| 32 cars, t 27.9 | 316.0 m | 63 | 1.8 m | 0 | 92 |

On the spike state the old cars' long triangles listed 32,307 (triangle, other car's node)
pairs in their boxes (car 9, the GPU's count 39,887 past the 32,768 room); none of those
triangles is live under the fixed rule. What broke on those cars (GPU diagnosis): the wheel
groups (54, 56, 58, 60) and half-shafts (105, 106), and the fender and hood fastenings.

Old car, the spike state, Mac (Metal, fast arithmetic, Chrome's schedule, 8 frames of 34
steps): 40.9 ms a frame median (40.1-48.0). The fixed car cannot be replayed on the old car's saved states on the GPU: its watcher
records lengthen every vehicle's beam range (the old snapshot's beams land on the wrong
records), and a watcher learns of a group's break only in the step it fires, which a
restored state does not replay. A GPU replay attempted (`out/ghost/bound_cars20_t25.42_new.log`)
is invalid for both reasons and is not reported; the offline table above is the comparison
on the same state, and the fixed car's own states are made from the start (`mountain20_late`,
queued).

### The lab's mountain to 30 s (Mac, wgpu, bit-exact)

Queued (see "Not run").

## Performance

### The engine change alone is lossless (CUDA, two builds, the old car's states)

`ENGINE_CUDA_FMAD=0 STATES=<the old car's states> tools/scenario-matrix/run.sh --cuda --base
569263c55 --head 7e1281654` (merge base against the watcher form; Modal T4, one container,
ms a frame, every state word compared). The old car has no conditions, so this checks that
the loader, the beam-phase kernel and everything else change nothing and cost nothing
without them:

| row | bit for bit | head | base | delta | noise |
|---|---|---|---|---|---|
| drive | yes | 3.892 | 3.894 | −0.1 % | 9.2 % |
| tumble | yes | 4.112 | 4.106 | +0.1 % | 0.0 % |
| wall | yes | 4.209 | 4.197 | +0.3 % | 0.1 % |
| pile2 | yes | 12.616 | 12.558 | +0.5 % | 0.2 % |
| pile8 | yes | 21.750 | 21.676 | +0.3 % | 0.2 % |
| pile32 | yes | 103.213 | 102.933 | +0.3 % | 0.2 % |
| headon | yes | 13.491 | 13.420 | +0.5 % | 0.1 % |
| side | yes | 15.682 | 15.653 | +0.2 % | 0.3 % |
| bricks | yes | 4.466 | 4.451 | +0.3 % | 0.1 % |
| rocks | yes | 4.017 | 4.009 | +0.2 % | 0.2 % |
| barrier | yes | 11.724 | 11.664 | +0.5 % | 0.0 % |
| truss | yes | 1.301 | 1.298 | +0.2 % | 0.8 % |
| mountain20_late | yes | 79.184 | 79.173 | +0.0 % | 0.1 % |

(The record form, c0bcf79a5, passed the same matrix too: 13 rows bit for bit, −1.6 to +1.1 %.)

The fixed car's own states (frame ms on CUDA and the Mac, candidate and listed-pair counts): queued (see "Not run"). On the same saved states the fixed rule leaves no live triangle longer than 2.5 m, so none of the 32,307 box pairs of the old long triangles remains (table above).

## Compile cost of the kernel change

`compile_cost.py` on this build's WGSL against the merge base's (164 modules): +0.2 %
predicted in all (3,258.9 → 3,265.5 s summed), at most +0.2 s a kernel; no kernel newly past
the 10 s cap (`--check`: 0 failing). `inline_budget.py`: 0 past their budget (main's lines).
`--dup-check`: 60 kernels 76 statements past their lines, all from `beamUpdate`'s two call
sites in a kernel inlining `jwatchUpdate` twice. Not raised: the owner's decision.

Why it cannot be one call site per kernel without a schedule change: `beamUpdate` has 14
call sites in 11 files. The wide kernels (`explicit_beams_wide.slang`, `ref_wide`,
`baseline_vv_records`) run one thread a beam across the fleet with no per-vehicle rejoin in
the dispatch where a loop over the watchers could run; the duplicate copy in each failing
kernel is the hits' re-update of beams marked w = 2 (`hit_roles.slang`, `ref_hits.slang`).
Placement does not change results (a watcher reads only the previous step's group slots,
which nothing writes during the step, and what it writes is read the next step or by
contact after the phase), so a once-a-step pass after the beam phase would do it, at the
cost of a planner change. The list of the 60 kernels and the lines they need is
`out/ghost/dup_raise.txt` (worktree, regenerated by `compile_cost.py --dup-check`).

Chrome (`explicit-wgsl-check.mjs`, modules only): all 598 modules compile.

## The ripple

A generator change invalidates what was made from the old car:

| what | where | update |
|---|---|---|
| the generated sedan | `out/gen/sedan_new` (matrix `CAR`, lab `car=gen`), `__mods/sedan_new` (web) | regenerate (below); the web build does it itself |
| other generated designs | `__mods/<design>_new`, `out/gen/*` | regenerate |
| scenario-matrix states | `out/scenario-matrix/*.fx` | `run.sh --make` |
| portable fixtures (CUDA) | `out/scenario-matrix/portable/*.pfx` (they carry the car's static records) | `matrix.py --make-portable` |
| fast-check fixtures | `out/fixtures/cars*_t*.fx` | `fast-check.sh --make` (old ones do not replay with the fixed car: the watchers lengthen every vehicle's beam range, and a watcher only learns of group breaks it sees fire) |
| the mountain spike states | `out/m20/fx`, `mountain20_late` | `BIT_EXACT=0 run.sh --make mountain20_late` |
| Chrome A/B fixtures, vehicle-sleep fixtures | `out/chrome-ab/`, `tools/vehicle-sleep/*` states | remake when used |

No test pins the sedan's counts (548 nodes, 3,548 beams, 574 collision triangles, 4,343
records: unchanged) or a hash of its files. The committed ratchets that read the rigged car
in memory (`collision_skin_open_edges` 172, `generated_vehicle_lint`) see the same
triangles.

Commands after merging (from `engine/`):

```bash
cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- sedan --out "$PWD/out/gen/sedan_new"
tools/scenario-matrix/run.sh --make              # the matrix states (Mac, GPU lock)
python3 tools/scenario-matrix/matrix.py --make-portable
tools/explicit-2khz/fast-check.sh --make         # rung-1 fixtures
BIT_EXACT=0 tools/scenario-matrix/run.sh --make mountain20_late
```

## Not run (2026-12-01; the Mac's GPU lock had about 30 jobs queued, an hour a job)

- The fixed car's frame on the spike state, the fixed car's own `mountain20_late` and its
  portable fixture (so no CUDA frame ms on the fixed car's late states yet), and the 8- and
  20-car 30 s mountain runs before and after (bit-exact, `TRI_SPAN_EVERY`, energy, broken
  beams, the first difference): queued (`out/ghost/ev_bound.sh`, `after_bound.sh`,
  `ev_mountain.sh`), not returned. The 32-car 30 s run was dropped to keep each GPU hold
  under 5 minutes.
- Chrome: no release web build (one cargo profile, disk at 8-15 GB free, the GPU queue), so
  no peak gate and no Chrome A/B. Chrome's WGSL validation of every module passed.
- The derby, `side`, `wall` and `barrier` with the fixed car on the GPU; `perf-verify.sh`;
  Metal `vehicle_parity`. The CPU crash suites cover head-on, offset head-on, 100 into 10,
  the pole and the wall; the CUDA two-build matrix covers every row on the old car's states.
