# Cheaper ways to resolve car-to-car hits in a pile: the options measured (2026-12-01)

Branches: `claude/contact-order-options` (the options, the evidence harness, the removal),
then `claude/levels-one-pass` (the levels in one pass in the levels-once kernel itself, on
`claude/levels-once-offsets-default-on` with `claude/vehicle-architecture`). Car: the generated sedan (`out/gen/sedan_new`, copied
from today's matrix states). Reference: today's levels on the levels-once path
(`PERF_LEVELS_ONCE` with `PERF_LEVELS_ONCE_OFFSETS`, `perf=268435460`, the "levels fix" of
`vehicle-perf-first-principles.md` §8.65). Backend: CUDA on Modal (T4), bit-exact
arithmetic (`ENGINE_CUDA_FMAD=0`), because the owner asked for Modal while eight agents
shared the Mac's GPU (2026-12-01). Mac and Chrome numbers: see "Not run".

## Decision

**Ship: the levels in one pass** (branch `claude/levels-one-pass`). It is not a trade-off:
`fleetLevelsOnceTry` finds the same levels as before, in one pass over the owners in member
order (each level's touched cars as a 64-bit union), instead of relaxation rounds (a round a
barrier pair and every owner against every other, as many as the longest chain plus one).
The same levels, the same order, the same results bit for bit; no switch, no new module, no
fanout line raised. On the 32-car pile the levels dispatch falls from 21.1 to 17.4 ms a frame
(T4; the frame −4.6 to −4.9 %); every other row within noise. Measured first as a separate
module family behind a switch (`grouporder`, `RUBBLE_CONTACT_ORDER=chain`: 25 rows bit for bit,
twice); that form cost four more modules at 8.6–8.7 s of Chrome compile and +4 compiles per
kernel edit for a 4.8 % gain on one row, so the shipped form is the edit in the levels-once
kernel itself (verdict: "The shipped form", below).

**Do not turn on any option that changes the order** (colour, simultaneous, bounded depth,
bounded depth with a simultaneous tail). Each one, in the 32-car pile, left **30–55 % more
collision-skin edges through another car's triangles** than the reference and every nudged
copy of it, for the whole 15 s run; simultaneous did the same in the 20-car derby. That is
rule 3 of `deciding-tradeoffs` (no crossings), so they are not offerable, and they were
removed from the branch (their numbers are below). Their gains were also small: −9 % (colour)
and −14 % (simultaneous) of the 32-car pile's frame on a T4, ≤ 4 % on every other row; none
of them is a path to the 8 ms peak.

A finding the owner should know about: the crossings come with **any** change of order,
including a control that is today's rule over the cars in reverse index order (75–78 against
55–56). So the reference's low count is partly the luck of index order in this pile, and the
nudged runs (0.02 mm, which do not move the first 0.25 s where the stuck pairs are decided)
underestimate the scene's spread of crossings. The honest reading: an order change moves the
pile to a different set of interlocked pairs, and by our measure it was never a better set.
Whether index order is truly better or just lucky here would need a reference spread that
varies the first contacts (larger nudges, other start times); that is not needed for the
decision, since the gains do not justify an unproven guard.

## Why the levels exist, and what each option does

Hits between cars are applied in a fixed order (`contact-groups-design.md` §8.3): owner v's
level is 1 + the highest level of an earlier owner u < v with hits whose touched vehicles
meet v's. Inside the levels-once kernel (`fleetLevelsOnceTry`, §8.11) the two-body hits'
application reads the snapshot (any order gives the same sums); what depends on the order is
the residual phases: phase 0 computes each hit's residual r (the force that stops the
pair's remaining closing) from the accumulators A, which hold every earlier level's totals;
phase 1 guards the hit's total against doing positive work, reading A + B (B: this level's
staged residuals); phase 2 merges. So a later level sees earlier levels' corrections, a
Gauss–Seidel sweep; owners in one level touch disjoint cars, so they commute.

| option | what changes | determinism |
|---|---|---|
| **chain** (kept) | the same levels, found in one pass on lane 0 (each level's touched cars as a 64-bit union) instead of relaxation rounds (a round = a barrier pair and every owner against every other) | the same results bit for bit |
| colour (removed) | greedy colouring of the same conflict graph in member order: an owner takes the lowest level holding no car it meets (a different Gauss–Seidel order, ≤ degree + 1 levels) | deterministic |
| simultaneous (removed) | every owner at level 1: every residual from A holding every application, none of the others' residuals (Jacobi); the mass-split counts already divide a node among all its hits | deterministic only if every hit is two-body (otherwise today's levels in that substep) |
| bounded depth K (removed) | today's levels, those past K not applied in the substep (the pairs found again next substep if they still touch) | deterministic |
| bounded, simultaneous tail K (removed) | today's levels, those past K applied together at level K | as simultaneous |
| reverse (control, removed) | today's rule over the members in reverse order | deterministic |

Momentum: every option applies the same per-hit adds (the point gets f, the triangle's nodes
−αf, −βf, −γf, with the residual and guard in the same shares), so linear momentum is
conserved to the fixed point's rounding by construction, and measured so (below). No option
can guarantee "nothing crossed at the substep's end" by itself: one Gauss–Seidel sweep does not
either (a later level's residual can push a node through an earlier level's triangle); the
crossings below are measured, not proven.

## Cost (CUDA, T4, ms a frame, on against off in one container)

Levels-once with offsets in both halves (`AB_PERF_BOTH=268435460`), each row's frame median
of the best of 3 rounds (5 for `chain_final`), `PROFILE_SPLIT=1`; levels = the
`explicit_beams_split_grouplevels`/`grouporder` dispatches (34 a frame).

| row | reference | chain | colour | simultaneous | cap 4 | cap 8 | cap+tail 4 | cap+tail 8 |
|---|---|---|---|---|---|---|---|---|
| pile32 frame | 75.5–76.3 | **72.0–72.5 (−4.6 to −4.9 %)** | 69.1 (−8.9 %) | 65.3 (−13.6 %) | 73.8 (−2.7 %) | 75.4 (0) | 71.8 (−5.9 %) | 73.7 (−2.6 %) |
| pile32 levels | 21.0–21.1 | **17.4** | 14.2 | 10.8 | 17.8 | 19.5 | 16.6 | 18.8 |
| pile8 | 21.8 | ±0.1 % | ±0.1 % | +0.1 % | +0.1 % | +0.1 % | +0.1 % | +0.1 % |
| clash8 / clash32 | 27.0 / 48.3 | ±0.0 % | ±0.0 % | +0.3 / −0.1 % | ±0.1 % | ±0.3 % | ±0.0 % | ±0.1 % |
| headon | 13.0 | −0.3 % | ±0.0 % | **+2.5 %** | +0.1 % | +0.5 % | +0.2 % | +0.1 % |
| side | 15.1 | −0.1 to −0.3 % | ±0.0 % | −1.0 % | +0.4 % | +0.4 % | +0.5 % | +0.4 % |
| barrier | 11.6 | ±0.4 % | +0.2 % | ±0.0 % | +0.4 % | ±0.0 % | +0.1 % | +0.4 % |
| mountain20_t2 / t7 / t12 | 36.3 / 64.6 / 84.1 | +0.0 / −0.2 / +0.1 % | +0.1 / −0.1 / +0.1 % | +0.1 / −2.5 / +0.0 % | | | | |
| derby20_t2 / t5 | 40.8 / 53.5 | −0.1 / −0.4 % | −0.0 / −0.7 % | −1.5 / −3.8 % | | | | |

Rounds a substep (the levels the last substep of a frame used, sampled every 30 frames over
the 32-car run; sample 0, the fixture's own, left out): reference 2–6 after the first second,
14 at t 4; colour 2–8 (5 frames from the same start, where the reference used 12 levels: 6); simultaneous 1; cap 4: 4; cap+tail 4: 3–4.

Where the time goes, from the table: one round of the levels on the 32-car pile costs about
0.5 ms a frame (15 µs a level a substep); the part that no order removes (the snapshot, each
hit worked out once, the lists) is about 10.8 ms of the 21 (simultaneous, one level). The
relaxation rounds alone were 3.7 ms: that is what chain removes, losslessly. The rest of the
levels' cost is not the chain's depth.

Bit for bit with chain (every state word, `run.sh --cuda order=chain`): drive, tumble, wall,
pile2, pile8, pile32, headon, side, bricks, rocks, barrier, truss, clash2, clash8, clash32,
apart32, pile8_s, pole, wall_s, bricks_s, mountain20_t2, t7, t12, derby20_t2, t5. (One run
flagged tumble +5.5 % with retries off; with retries it was +0.3 %: noise, no contact there.
The final run, after the other options were removed, 5 rounds a row: every row bit for bit,
pile32 71.98 against 75.58 ms (−4.8 %), every other row −0.6 to +0.3 %.)

## Physics evidence (CUDA, whole runs)

`explicit_replay --evidence` (`tools/contact-order/evidence.sh`): from each row's portable
state, the reference and the option, each also from the state with car k's first node moved
0.02 mm (k = 1..3): 8 runs. Every 30 frames (10 for the short rows): kinetic and
gravitational energy, momentum, broken and bent beams, every collision-skin edge of one car
through a triangle of another (crossings), the levels used, each car's centre; and **one
substep's car-to-car contact from that state**, read exactly from the accumulators it adds
(the substep with vehicle contact off and on): its net impulse, its gross impulse, its net
angular impulse about the fleet's centre, and its work on the kinetic energy (each node's
m Δv · (v + Δv / 2), v the node's velocity after the next substep without the contact).

**Limits of these runs** (read every number with them): the replay is the explicit frame
alone, no World: the mountain's terrain is the World's, so the pile rows' cars fall freely
while in contact (kinetic energy 178 MJ at the end of the 32-car run), and rigid props stand
still. The comparison is like for like (every run the same), but it is not the lab's scene.
The flat-ground rows (headon, side, barrier, clash, the derby's arena floor) are physical.

### The guard that eliminated them: crossings

Mean crossings over the run after its first sample (32-car pile: 15 s from t 4; derby: 10 s
from t 2), the reference and its nudged copies against the option and its nudged copies:

| scene | reference ×4 | colour ×4 | simultaneous ×4 | cap 4 ×4 | cap+tail 4 ×4 | reverse (control) ×4 |
|---|---|---|---|---|---|---|
| pile32 (starts with 340) | 54.6, 56.2, 54.6, 56.4 | **80.2, 85.1, 80.2, 83.0** | **73.3, 75.5, 74.0, 68.2** | **434, 220, 590, 598** | **71.7, 75.4, 81.1, 68.4** | 74.8, 74.9, 74.8, 78.3 |
| derby20 (starts with 4) | 24.9, 10.4, 9.9, 24.6 | bit for bit with the reference | **32.1, 33.2, 33.4, 32.1** | | | |
| pile8, clash8, clash32, headon, side, barrier | 0–1.4 | bit for bit or equal | 0–1.4, ≤ the reference | | | |

The pile32 time series (crossings at each sample): the reference falls 340 → 153 → 87 → 56
and settles at 43–55; colour settles at 70–83, simultaneous at 57–65 after a slower fall
(161, 162, 128, 107 …). The counts that persist are pairs that stay interlocked (contact never
repairs a crossing). Bounded depth (cap 4) drops the hits of every level past 4 and lets
hundreds of edges through, as expected.

### The other guards (no option broke them)

| measure (pile32 / derby / short rows) | reference | colour | simultaneous |
|---|---|---|---|
| contact's work on the kinetic energy, per sampled substep | ≤ −9.1 J (pile32), ≤ 0 everywhere | ≤ −14.9 J, ≤ 0 | ≤ −4.9 J, ≤ 0 |
| samples where contact created more than 1 mJ | 0 | 0 | 0 |
| net linear impulse / gross (pile32) | ≤ 7.4e-6 | ≤ 5.4e-6 | ≤ 7.6e-6 |
| contact's removal over the samples, pile32 | 7.2–7.6 kJ | 7.5–8.1 kJ | 7.4–7.9 kJ |

Momentum: conserved to the fixed point's rounding in every option (net/gross ≤ 8e-6 where
the gross impulse is over 1 N s; the angular net is a few mm of lever on the gross, the same
in every option). Energy: no sampled substep of any option's contact did positive work.

### Outcomes against the scene's spread

- **Head-on** (two cars at 50 km/h each, symmetric: in physics the cars mirror each other):
  the reference ends at 2.168 / 2.195 m/s apart (each car's centre, 3 s after t 0.7), the
  nudged copies within 0.001 m/s; simultaneous at 2.014 / 2.045 (−7 % rebound, outside the
  spread, though both restitutions, 0.157 and 0.146, sit in NHTSA's 0.13–0.20). Neither is
  more symmetric (the speeds differ by 0.027 and 0.031 m/s). Simultaneous removes 0.9 kJ
  more (0.4 % of the pre-impact energy). Colour, chain: bit for bit (two cars, two levels).
- **pile32** car-centre divergence from the reference (m, 1.5, 3.5, 7.5 and 15 s into the run): nudged
  references 0.02–2.6, 0.08–6.8, 0.3–25, 6.8–64; colour 2.3–4.3, 8.6–14.3, 21–36, 51–69;
  simultaneous 2.5–3.4, 8.1–10.6, 18.7–30.2, 58–72. Early (1.5–3.5 s) the options sit at or past
  the top of the nudged spread; by 15 s everything has diverged by tens of metres. Broken
  beams: reference 917–962, colour 930–944, simultaneous 934–962: inside the spread.
- **derby20**: simultaneous's final kinetic energy 157–221 kJ against 126–290; broken 65–70
  against 55–69: inside or at the edge of the spread; its crossings (above) are not.

## Suites with the switch on

Queued on the Mac (`tools/contact-order/suites.sh chain`: `explicit_contact_gpu`,
`group_split_gpu`, `fleet_contact_gpu`, `levels_once_offsets_gpu`, `explicit_loop_cap`),
waiting on the GPU lock (other sessions held it for hours): not returned at the
time of writing. With chain every one of them should pass unchanged (they compare paths bit
for bit, and chain is bit for bit on every matrix row); no pin needs re-recording. The
options that changed results were removed before their suites ran; by design they would have
failed every bit-for-bit comparison that crosses the levels (`levels_once_offsets_gpu`,
`fleet_contact_gpu`'s path comparisons), which would not have been a physical failure.

The CPU guards (`continuous_backs_apart`, `crash_invariants`) run the CPU reference, which has
no levels kernel: no option touches them.

Build checks with chain's module: `check.py` (lines raised: `explicit_plan.rs`,
`schedule.rs`, `engine-cuda/src/explicit.rs`), `compile_cost.py --check` (grouporder 8.6–8.7 s
predicted), `--dup-check` and `inline_budget.py` (grouporder at grouplevels' values),
`fanout.py --check` (+4 compiles per file the module includes, lines raised), and every
default module's WGSL compared byte for byte with the build before (447 of 447 the same).

## The default commit (superseded)

On `claude/contact-order-options`, the last commit made the levels in one pass the default where the levels-once
module runs (`contact_order_default()` is chain unless `RUBBLE_CONTACT_ORDER=off`; the
grouporder module ahead in a browser where grouplevels was; the lab's checkbox checked). No
pin changes: the results are bit for bit. A cleaner long-term form (the one-pass levels in
`fleetLevelsOnceTry` itself, no second module, no fanout increase) touches the levels-once
kernel, which `claude/levels-once-offsets-ship` owns; it is the natural follow-up once that
branch has merged.

## The shipped form: one pass inside `fleetLevelsOnceTry` (branch `claude/levels-one-pass`)

The relaxation rounds in `explicit_beams_fleet_once.slang` are replaced by the one-pass code
(lane 0, member order; gsOff past the hits' prefix as scratch: 640 + member, 704 + 2 · level).
The levels-once modules (`explicit_beams_split_grouplevels*`, and `explicit_beams_split_group*`,
which inlines the same function) change; no other module does, no new module exists.

Proof against the committed kernel (CUDA has no kernel-directory A/B, and a two-build A/B
builds locally, with 20 GB of disk free): during development the old rounds stayed in the same
kernel behind ablation bit 31 (`--ab-switch ablate=2147483648`, a development-only switch
removed before the commit), so one Modal build ran both on every row from one state, with
`RUBBLE_REPLAY_PERF_SET=268435460` (the levels fix on in both halves: the matrix fixtures carry
it off) and `ENGINE_CUDA_FMAD=0`. **PASS: all 25 rows bit for bit** (every state word, 5 rounds a
row), and no row slower with the one pass: pile32 71.97 ms against the rounds' 75.50 (−4.7 %;
the levels-once module ran there, `explicit_beams_split_grouplevels_wide` 34 dispatches a
frame); every other row from −0.5 % to +0.4 % (drive, a single car with no levels, +0.4 %:
noise). Rows: drive, tumble, wall, pile2, pile8, pile32, headon, side, bricks, rocks, barrier,
truss, clash2, clash8, clash32, apart32, pile8_s, pole, wall_s, bricks_s, mountain20_t2, t7,
t12, derby20_t2, t5 (log `out/levels-one-pass/ab25.log`). The committed kernel is that
build's one-pass branch with the rounds' branch and its switch deleted.

Checks on the committed kernel: `compile_cost.py --check` passes; the levels-once module is
predicted at 8.5 s (`explicit_beams_split_grouplevels`, `_wide`) and 8.7 s (`_aero`,
`_aero_wide`), the same as before the edit; `--dup-check` passes; `inline_budget.py` passes
with no budget raised; `check.py` passes (loop ids 439 and 440 reused for the one-pass loops,
1101 and 1102 new); `fanout.py --check` passes with no line raised. Chrome's module validation:
queued on the Mac's GPU lock (`explicit-wgsl-check.mjs`,
`EXPLICIT_WGSL_MODULES_ONLY=1`, the 16 `explicit_beams_split_group*` browser modules that
include the edit; log `out/levels-one-pass/chrome_validation.log`): not returned when this
was written. The one-pass code keeps its barriers on uniform control flow (`H` and `lane`'s
branch are uniform; the `sync()`s sit outside lane 0's block), as the rounds did.

## The reference's own crossings (for whoever takes it on)

The reference itself, today's order with nothing changed, shows collision-skin edges through
other cars' triangles. What the numbers are: the explicit frame alone replayed on CUDA from the
matrix's saved states, with no World, so on the mountain rows there is no terrain and the cars
fall freely while they touch, and rigid props stand still. In the 32-car pile from t 4 the
count averages about 55 over 15 s (it settles at 43–55); in the 8-car pile 1.4 (at most 42);
in the derby from t 2 (arena floor, which this replay keeps) 10–25 on average, at most 44;
on the clash rows (pairs head on, flat ground) 0.7 on average, at most 12. It is zero
throughout on the head-on, side and barrier rows. But the states these runs start from were
saved by the lab with the World running, terrain included, and already hold crossings: the
32-car pile's state at t 4 has 340, the derby's at t 2 has 4, the side row's at t 1 has 4
(none in the 8-car pile at t 8, the clash rows, the head-on or the barrier). So the lab's real
32-car mountain does reach crossed states. What would settle how many and when: the lab's
32-car mountain run with the World (`vehicle_lab --measure mountain-perf --cars 32 --bit-exact
1`, terrain and coupling on, from t 0 to 20 s) with this crossing count (each car's skin
edges against every other car's triangles, as in `explicit_replay/evidence.rs` on
`claude/contact-order-options`) read every half second, and the same with a few nudged starts
for its spread: whether the count is zero until the first hard contact, when it first rises,
and whether the crossed pairs back apart. Not done here; not fixed.

## Not run, and why

- **The wgpu suites**: `tools/contact-order/suites.sh chain` (on `claude/contact-order-options`)
  was queued on the Mac's GPU lock and builds whatever this worktree holds when the lock comes:
  not returned when this was written (the lock was held by about 25
queued jobs). Its second half (`simultaneous`, an option removed) was cancelled.
- **Mac (wgpu/Metal) timing, Chrome's module validation, Chrome's
  frame-locked A/B and the peak gate**: the Mac's GPU lock was held by other sessions for
  hours (the matrix states for the mountain and derby rows waited over 1 h 30 for it); the owner's instruction was not to wait on it. The suites are queued; the Chrome
  gate needs a release web build (disk was at 25 GB free and falling) and the lock. The
  levels in one pass is bit for bit, so the Chrome gate would compare one trajectory: its
  peak would change only by the levels' cost.
- **Metal**: native Metal runs the unsplit group path (known bug P1), which has no
  levels-once module: chain does not apply there.
- **Lab runs with the World** (mountain to 20 s with terrain, the derby with props, "do the
  cars back apart"): need the Mac's GPU; the CUDA runs above are the explicit frame alone.
- **Penetration depth**: not measured (crossings only).
- Strain energy: not in the ledger (kinetic and gravitational only); broken and bent beams
  are.

## Commits

See `git log claude/contact-order-options` (the options, the evidence harness, the controls,
the removal, the default).
