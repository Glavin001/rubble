# The ring's slow stretch: what the car's frame costs after the impact (2026-12-01/02)

Branch `claude/ring-impact` (from `claude/vehicle-architecture` abb49fcf4, later merged with
4060a92af; `origin/claude/world-lab-schedule` did not exist when the work started, so it was
not merged; its schedule arrived with 4060a92af). Page: `brick-ring-drive.html`, ring of
110,440 bricks, rigid sleep on, one car, surface contact off, self-collision on.

## Verdict

- **The slow stretch is the coupling's contact work with the wreck resting among bricks.**
  After the impact, the car's frame grows with the number of node-in-brick contacts. It does
  not grow with the number of proxies, the awake bricks, self-collision hits, pair-list builds
  or the frame kind: the path never changes. Proxies that touch nothing cost 1.5 % of the
  frame. Measured on CUDA from states saved natively at the slow moment, each part removed in
  turn.
- **Every World car runs the per-vehicle frame kernel.** `World::add_explicit_vehicles` turns
  the coupling on, which turns the wide passes off (`set_coupling_on` → `set_wide(false)`). On
  the ring, the kept self pair list and the fused aux work never apply. With the self split on,
  the car takes the self-split frame from its first frame after those modules compile, not at
  the impact. The ring page's warm-up comment assumed the lone car runs on the wide passes;
  that is false (handed to the agent on the Chrome device losses).
  - Since `claude/vehicle-architecture` 1361795b0 (coupled wide, on by default), a coupled car
    keeps the wide passes. The ring states' frames there are 5.0 to 5.9 ms on CUDA (§3).
- **Built, on by default, proven (dd445a8f6): the node phase takes a one-shape range at once.**
  When the count pass's per-node range holds one shape, the node phase applies that shape's
  contact without walking the candidates or their cull tests. The count pass is unchanged, so
  every build ratchet holds (§3).
  - **Gain only on the per-vehicle frame kernel**, the path that has per-node ranges: authored
    sedan −4.3 % (step 1100) and −0.9 % (step 800), generated −1.4 % and −1.2 %. Bit for bit.
  - **On the wide passes, now the World's default for a coupled car (coupled wide), it gains
    0**: those passes keep no per-node ranges. Browsers run with ranges off, so 0 there too.
  - CUDA scenario matrix, all 29 rows: bit for bit, none slower.
  - The first version (32f96cb32, a hit word from the count pass) also gained on the wide
    passes (−1 to −6 %), but it failed the duplication ratchet on 63 kernels; §3 gives its
    numbers.
- **The generated sedan's frame is twice the authored car's because of its self-collision
  tests serialised in one workgroup** (about 6,000 listed node–triangle pairs against 575).
  The self split cuts its frame by 27 to 38 % on the ring's states but costs the authored car
  5 to 11 %. That is the largest lever on this page; it is a schedule choice, not built here.

## 1. Attribution, native (wgpu on the M3 Max)

`brick_ring_drive_probe` with `BR_LOG=1` (`examples/brick_ring_probe/impact.rs`) prints one
line a step:
- the GPU ms of the step, the car's frame, the rigid step and the coupling's passes;
- the frame's paths and launches (`ExplicitBeamsGpu::last_frame`);
- car 0's proxy shapes, those touching it (a nonzero impulse in the window) and those awake;
- the coupling's candidates, the self-collision hits of the last substep, pair lists built
  and reused, broken beams and detached pieces, the awake bodies, speed and position;
- later also the node–proxy census (`engine_exec::explicit_plan::coupling::census`).

The drive is the page's script (`BR_AUTO=1`: throttle from 0.3 s, brakes 9 m past the wall's
inner face), run-up 100 m from rest (`showA`, `genA`; logs in the worktree's
`out/ring-impact/logs/`).

Means over 40-step buckets, GPU ms:

| car | phase | car frame | proxies | touching | path, launches | self hits | lists a frame |
|---|---|---|---|---|---|---|---|
| authored | driving (t 1–10 s) | 2.72 | 0 | 0 | frame kernel, 1 | 0 | 1 |
| authored | impact (10.2–10.8 s) | 3.4–4.9 (max 6.6) | 0–41 | 0–10 | frame kernel, 1 | 0–0.3 | 1 |
| authored | wedged at the wall (11–20 s) | 4.04–4.19 | 63–114 | 25–44 | frame kernel, 1 | 0 | 1 |
| generated | driving | 4.86–5.16 | 0 | 0 | frame kernel, 1 | 0 | 1 |
| generated | impact (6.2–6.8 s) | 7.96 (max 10.9) | 104 | 19 | frame kernel, 1 | 5 | 2.2 |
| generated | through, among debris (7.5–20 s) | 6.63–7.23 | 58–70 | 18–21 | frame kernel, 1 | 12 | 1 |

- The rise is +1.35 ms (authored) and +1.6 ms (generated) once the car rests against bricks.
- From 63 to 114 proxies it rises only 0.12 ms.
- It holds while the awake bodies fall from 2,500 to 20 and the awake proxies from 70 to 20.
- The frame kind never changes: the solo frame kernel, one launch, every frame of both runs.

The page's Chrome numbers (slow runs: car frame 6.1–6.3 ms against 4.0–4.6) match this picture.
The slow kind is a run whose car ends up resting in the bricks.

Not measured natively: the step-by-step census of contacts. The runs that carried it were
lost: one waited on the GPU lock, the next was stopped.

## 2. The frame on CUDA (Modal T4) from the saved states

Portable states (`BR_SAVE`): the World (`.wfx`, 36.8 MB) and the explicit frame's own
fixture (`.pfx`, 4.4 MB) at steps 300 (driving, the control), 800 and 1100 (wedged) of each
run.
- **What was kept:** the `.pfx` holds every binding of the frame, with the proxies as the
  window left them. That is exactly the car frame's inputs.
- The `.wfx` is over the Modal data cap (32 MB), so the World replay was not run.
- These fixtures were saved with bit-exact results off (the World's default). The proofs
  below use the scenario matrix's bit-exact rows.

The frame is one dispatch on this path, so `--ab-profile` has one row. It was split instead
by measurement variants:
- `explicit_replay`'s `RUBBLE_REPLAY_COUPLING` (`empty`, `off`, `far`, `idle`, `census`) and
  `RUBBLE_REPLAY_CPL_BITS`;
- a throwaway kernel build with skip bits (time only, never committed:
  `out/ring-impact/measure*.slang`).

**Authored sedan, step 1100**: 987 nodes, 105 proxies, 42 touched, 592 node-in-brick pairs
(576 nodes inside a brick, at most 46 in one), 2,518 node–sphere pairs. GPU ms a frame, medians:

| variant | ms | the part removed |
|---|---|---|
| as saved | 11.9–12.0 | |
| node phase's reaction atomics skipped | 11.14 | atomics 0.79 (6.6 %) |
| node phase stops after the face test | 9.36 | contact maths, body reads, atomics 2.6 (22 %) |
| node phase skips the face test | 8.73 | face tests again 0.65 (5.4 %) |
| node phase's proxy contact skipped | 7.92 | the list walk and sphere tests again 0.79 (6.6 %) |
| untouched proxies 1 km away (`idle`) | 11.68 | proxies that touch nothing 0.18 (1.5 %) |
| every proxy 1 km away (`far`) | 7.48 | |
| no proxies, coupling on (`empty`) | 6.44 | per-step proxy bookkeeping 1.04 |
| coupling off | 6.26 | the coupling's barriers 0.18 |

Step 800 (64 proxies, 432 pairs): 10.8 → atomics 0.66, the node phase's re-tests 1.22,
`far` 7.41.

**Generated sedan, step 1100**: 548 nodes, 58 proxies, 20 touched, 169 pairs. As saved:
14.03 ms. Removing parts in turn:
- untouched proxies away: 14.01;
- node-phase atomics skipped: 13.81;
- after the face test: 13.29;
- no node-phase contact: 12.59;
- `far`: 12.41;
- `empty`: 11.78;
- off: 11.66.

The coupling header's lossless switches change little on the authored car's slow state. Each
is a time ratio against the shipped settings:

| switch | ratio |
|---|---|
| list off | 1.09 |
| node ranges off, as browsers run | 0.98 (step 1100), 1.07 (step 800) |
| skins at their ceiling | 1.26 |
| fold off | 0.99 |

The candidate list is not churning.

## 3. What is avoidable

| work | share in the slow state (authored, T4) | avoidable? |
|---|---|---|
| node phase re-walking its list and re-testing the faces the count pass found this step | 1.44 ms, 12 % | **yes, lossless: built (below)** |
| reaction atomics (6 a contact, up to 46 contacts on one brick) | 0.79 ms, 6.6 % bound | partly: workgroup-memory sums would be exact (integer adds), but the frame kernel's workgroup memory is nearly full (`soft-rigid-world.md`). Not built: the realistic gain is under 5 % |
| proxies that touch nothing | 0.18 ms, 1.5 % | under the 5 % line |
| per-step bookkeeping of the proxies (integration, spheres, records) | 1.0 ms, 8.7 % | not losslessly: the plan proxies only bodies within reach, and their integration decides whether they come into contact |
| frame kind (a fallback by a count limit) | none seen | – |
| self-collision lists rebuilt by the wreck's deformation | lists built once a frame before and after | – |
| contact maths for the 592 real contacts | 1.9 ms | no: the physics |

### Built: the one-shape range (dd445a8f6)

The node phase (`cplContacts`) already reads the count pass's per-node range: the first and
last shape the count found the node inside, this step, from the same position and step
frames.
- When that range holds exactly one shape, it now applies that shape's contact at once. It
  skips walking the candidate list and the cull test. The count found the node inside that
  shape after the same sphere test with the same words, so the walk would reach that shape
  alone, and it passes.
- The arithmetic, the sums and their order are unchanged.
- The coupling header's bit 2048 (`COUPLING_HITS_OFF`, `--ab-switch cplhits`) turns it off.
- The count pass, its helpers and the list cap (16) are as on `claude/vehicle-architecture`.
  The change adds one flag and two conditions to `cplContacts`, which is inlined once per
  kernel.
- It needs the per-node ranges in workgroup memory. Only the per-vehicle frame kernels have
  them: not the wide passes (`wide_nodes` clears them) and not browsers (ranges off).

Evidence (CUDA T4; each frame's best of 5 rounds; ms a frame):

| state | per-vehicle kernel: on | off | change | wide passes: on | off | change |
|---|---|---|---|---|---|---|
| authored, step 1100 | 11.33 | 11.84 | −4.3 % | 5.21 | 5.21 | 0 |
| authored, step 800 | 10.52 | 10.62 | −0.9 % | 4.99 | 5.00 | 0 |
| generated, step 1100 | 13.71 | 13.91 | −1.4 % | 5.78 | 5.78 | 0 |
| generated, step 800 | 13.77 | 13.94 | −1.2 % | 5.89 | 5.89 | 0 |
| authored, step 300 (no proxies) | – | – | – | 3.02 | 3.01 | 0 |

How the runs were set up:
- Per-vehicle kernel: `RUBBLE_REPLAY_SWITCHES=wide=0`.
- Wide passes: `wide=1:wide_fused=1:self_split=1:group_split=0`.
- Script: `out/ring-impact/cuda4.sh NAME cplhits TAG`.
- Every half's end state is bit for bit.

Scenario matrix, CUDA, `run.sh --cuda cplhits`, all 29 rows (12 default, 17 more):
- **PASS: every row bit for bit, none slower.**
- Largest deltas: drive +3.7 % (under the 5 % threshold; that row has no rigid bodies, so the
  change does not run in it) and pile2 −0.7 %. Every other row is within ±0.3 %.

Build ratchets, on WGSL built from this tree after merging `origin/claude/vehicle-architecture`
37617ec66 (`kernels`: `target/fast/kernel-store/5464ee5292869914/wgsl`):
- `compile_cost.py --dup-check`: 0 failing.
- `compile_cost.py --check`: 0 failing.
- `inline_budget.py`: 0 past their budget.
- `fanout.py --check`, on a fresh `kernels --closures` file: 121 files within their lines.
- `check.py`: ok.
- No limit line was raised.

### Not merged: the count pass's hit word (32f96cb32)

The first version had the count pass leave each node a hit word in its candidate-list record
(word 11; the list cap 14, not 16): no shape, one box and its nearest face, or many. The node
phase then skipped the walk for no shape or one box.
- It works without per-node ranges, so it also gains on the wide passes and in browsers.
- It grows the count helpers, which are inlined at two or three sites per kernel:
  `cplCountShapes` +61 and `cplCountOne` +59 statements a copy, plus `cplFaceId` (276) at
  every site.

The ratchet it fails (measured on this tree with the patch applied):

| kernels | over their duplication line by |
|---|---|
| 33 (frame, solo, wide, aero, selfsplit_step and _nocpl/_nosurf/_seg variants, `wide_aux` …) | +396 |
| 28 (contact, contact_big, split_member, selfsplit_member_vv and their variants) | +457 |
| 2 (`selfsplit_list`, `selfsplit_list_wide`: count helpers at 6 sites) | +4,266 |

`compile_cost.py --check` and `inline_budget.py` still pass with it.

Its gain on the wide passes, the World's default for a coupled car (CUDA, same setup as
above):
- authored, step 1100: 5.34 → 5.02 ms (−6.0 %);
- authored, step 800: 5.10 → 5.04 ms (−1.1 %);
- generated, step 1100: 5.90 → 5.62 ms (−4.6 %);
- generated, step 800: 6.00 → 5.72 ms (−4.7 %);
- every end state bit for bit.

The cheapest way to get this without raising a line is to give the count helpers one call site
per kernel. Then `coupleStep`, `coupleStepMembers`, `splitCoupleStep`, `selfsplit_frame` and the
list kernel's fused steps would share one count call. That is a refactor of their schedules,
not part of this change.

## 4. The generated sedan's frame

The two cars run the identical path: the solo frame kernel, 1 launch, nothing set differently.
With the self split, the per-vehicle step kernel (everything but the self-collision tests)
costs the same for both before the impact:

| car | step 300, coupling off | frame kernel | self split: step + walk + pairs |
|---|---|---|---|
| authored (987 nodes, 6,865 beams) | | 5.96 | 6.32 + 0.18 + 0.20 = 6.64 (+11 %) |
| generated (548 nodes) | | 11.44 | 6.50 + 0.21 + 0.41 = 7.06 (−38 %) |

So about 5 ms of the generated car's frame is its self-collision tests, serialised in one
workgroup.
- It is the car's data, not a switch.
- Its reused self pair list holds about 6,000 node–triangle pairs a build, against about 575
  (`take_pair_reuse_stats` in the native logs; 426 against 306 self nodes, 574 against 608
  triangles).
- Its skin nodes sit within the pair margin of about 10× more triangles.

Self split on the slow states (fast-mode fixtures):
- generated: 13.83 → 10.13 ms (−27 %);
- authored: 11.22 → 11.74 ms (+4.7 %), since 103 launches buy only about 0.4 ms of self tests.

The halves of the slow states were not bit for bit on these fast-mode fixtures (authored 8,646
node words differ, generated 29); the pre-impact halves were. This is not a proof failure in
fast mode, but the self split's bit-exact proof should be repeated on a bit-exact ring state.

**Bit-exact proof of the self split with coupling (CUDA, strict floats, `ENGINE_CUDA_FMAD=0`).**
The frame kernel against the self-split frame, from one state each, 40 frames of 34 steps,
every state word compared:
- authored sedan at the first impact steps (showB step 130), wedged at steps 800 and 1100;
- generated sedan at steps 800 and 1100.

All five are bit for bit, so the fast-mode differences above are float order, not a fault of
the split. Not covered: a generated-car state during the impact (needs the Mac to make).

A per-car choice of the self split (taken only when the listed pairs are many) would gain on
both cars. It is the self split's owners' to decide; not built here. With `coupled_wide` (another branch: a lone coupled car on the wide
passes), the frame-kernel/self-split choice reaches only non-wide frames without vehicle
contact (sleep-listed fleets, test variants). Contact frames take the split group path, a
separate choice. So the rule is not built.

## 5. The self-collision pair census (rest topology)

`BR_SELF_CENSUS=1` (CPU) counts the node–triangle pairs the reused pair list holds. A pair is
a candidate node in the triangle's box padded by the collision range, plus `CLIP_DEPTH`
(0.1 m) with anti-clip, plus the list's margin (0.1 m). Each pair is classed by the fewest
beams from the node to a vertex of the triangle at rest. "In range" counts the pairs with the
node within the collision range of the triangle: at most the hits, since a hit also needs the
node over the face.

| car | anti-clip | pad | pairs at rest | 1 beam | 2 beams | 3 beams | 4+ | in range (rest; wedged, step 1100) |
|---|---|---|---|---|---|---|---|---|
| authored sedan (306 nodes, 608 triangles) | off | 0.12 m | 577 | 576 | 1 | 0 | 0 | 0; 0 |
| generated sedan (426 nodes, 574 triangles) | on | 0.225 m | 4,334 | 2,617 | 1,507 | 173 | 37 | 15; 24 (18 / 4 / 2 / 0 by class) |
| generated wagon | on | 0.225 m | 4,200 | 2,436 | 1,541 | 176 | 47 | 20 |
| generated 4x4 | on | 0.225 m | 4,046 | 2,280 | 1,460 | 190 | 116 | 26 |

- **The exclusions today** (CPU `explicit_beams.rs` self pass, the GPU's the same):
  - the triangle's own three nodes;
  - with JBeam self groups, a node in the group of a triangle all in that group;
  - the spawn exclusion `tri_excl`: the nodes inside the triangle's range at spawn (spec
    §10.1; 19 pairs on the generated sedan, none on the authored one).
- Nothing excludes beam neighbours.
- **Anti-clip roughly doubles the pairs.** Its box reaches `CLIP_DEPTH` behind the triangle.
  The generated cars have it on (the BeamNG profile); the authored sedan has it off. Without
  that term the generated sedan has 2,316 pairs.
- 60 % of the generated sedan's pairs are a node one beam from the triangle and 35 % two
  beams; 99.8 % of the authored car's are one beam.
- The GPU's own count (`take_pair_reuse_stats`, about 6,000 a build) is higher still. Its
  boxes also grow by the step's travel, which this census leaves out.
- **Unreachable? Not provably.** A node one beam from a triangle vertex reaches the
  triangle's plane when the panel folds or the beam yields, and crushed panels do both.
  - 14 to 18 one-beam pairs are within range at rest and in the wedged states: neighbours
    pressed close by the skin's shape.
  - In the wedged states two-beam and three-beam pairs come within range too (4 and 2).
  - So no class is unreachable, and the exclusion rule stays as it is. This is a census for
    the generator's rulebook (how closely its skin packs nodes against neighbouring
    triangles), not a proposal.
- Hits by class in a whole crash were not counted (the GPU keeps no per-pair hit record). The
  "in range" column at the saved moments is the bound.

## The saved ring states (for other work)

- Worktree `.claude/worktrees/ring-impact/engine/out/ring-impact/`:
  - `showA/ring_{300,800,950,1100}.{pfx,wfx}`: authored sedan, run-up 100 m from rest,
    impact at step about 600;
  - `genA/ring_{...}`: the generated sedan, the same drive, impact at step about 380;
  - `showB/ring_130.{pfx,wfx}`: authored sedan, run-up 30 m at 11 m/s, at the first impact
    steps.
- Copies: `cuda/{show,gen}_{300,800,1100}.pfx` and `engine/ring-impact-pfx/*.pfx` (shipped to
  Modal from there).
- How they were made: `brick_ring_drive_probe` at abb49fcf4 (`BR_SLEEP=1 BR_AUTO=1 BR_LOG=1
  BR_SAVE=...`), on the Mac (wgpu), bit-exact off (the World's default).
- `.pfx` is the explicit frame's portable fixture (every binding, the proxies as the window
  left them). `.wfx` is the portable World with 30 steps of inputs: 36.8 MB, over Modal's
  32 MB data cap.
- For a bit-exact comparison on CUDA, replay them with strict floats (`ENGINE_CUDA_FMAD=0`).

## Proof status

- Committed:
  - 556384090, bb5f30af2 (measurement tools: no engine behaviour change);
  - 32f96cb32 (the hit word), replaced by dd445a8f6 (the one-shape range);
  - the merges of 4060a92af, c33088097 and 37617ec66;
  - the replay fix after the merge;
  - the `wide` key for `RUBBLE_REPLAY_SWITCHES`.
- Mac tests (bit-exact), not run yet; the Mac GPU was unavailable from about 22:50
  (another agent's runaway replays). Native numbers from after 22:50 are not used here:
  showB's later steps, genB, showC and showD. The tests still to run:
  - `explicit_vehicles the_coupling_candidate_list*` with a new case for bit 2048;
  - `explicit_loop_cap`;
  - Metal `explicit_parity`, `explicit_surface_proxy_parity` and `vehicle_parity`.

## Tools

- `brick_ring_drive_probe` options: `BR_CAR=gen`, `BR_AUTO`, `BR_OFFSET`, `BR_LOG`, `BR_SAVE`,
  `BR_AB` (a same-state ablation A/B: the native ablation pipeline compiles too slowly to be
  useful) and `BR_WALL_CAP`.
- `explicit_replay`:
  - `RUBBLE_REPLAY_COUPLING=empty|off|far|idle|census`;
  - `RUBBLE_REPLAY_CPL_BITS=MASK`;
  - `--ab-switch cplhits`.
- `engine_exec::explicit_plan::coupling::census`: node–proxy pairs from the buffers.
