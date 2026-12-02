# FE import: where the work stands and how to pick it up

Written 2026-11-29 for whoever continues the converter from public finite-element (LS-DYNA)
vehicle models to Rubble node-beam cars. Read this first, then `engine/docs/fe-import.md`
(how it works) and `engine/docs/fe-import-rules.md` (the rulebook; section 12 records every
measurement, decision and rejected attempt, newest entries last by letter: 12.s to 12.aq).

## The goal

Convert any public FE crash model automatically into a Rubble car that follows the BeamNG-style
rulebook by construction, with painted solid panels bound to its nodes, and report its 56 km/h
wall crash against the real NHTSA tests. The acceptance set is five models: 2012 Camry,
2010 Yaris, 2001 Taurus, 2020 Rogue, 2007 Silverado.

Done means: all five convert with zero failed rules (the converter exits non-zero naming any
rule that fails), no paint more than 70 mm into the wall at 60 ms, and the Camry's crush,
timing and restitution reported against NHTSA 8545 and 7520.

## State in one page (2026-11-30)

**Done and on by default** (`claude/fe-import-next`, pull request #166):
- The pipeline end to end: deck to summary (Python) to reduced car (Rust) to a JBeam folder
  with painted closed solid panels bound to its nodes, and a rule gate that fails the
  conversion naming each rule not met.
- All five models convert to a drivable, crashable car and are listed in the lab page's Car
  menu (`tools/fe-import/web_view.sh`); each ran the 56 km/h full wall on the page at this head.
- The Camry converts with zero failed rules. Against NHTSA 8545 / 7520 at the tests' mass:
  crush 0.652 / 0.663 m (tests 0.663 / 0.685), maximum crush at 68 / 69 ms (71 / 76),
  restitution 0.26 (0.095 / 0.057).
- Paint in the wall at 60 ms is within 70 mm on all five (45, 36, 55, 54, 42 mm).
- The cabin holds at its collapse force; glass panes; hub grouping; a pickup's bed as its own
  part; bumper covers; mirror-symmetric skin.

**Not done** (details and what was tried: "Open work" below):
- Four models fail rules, so the converter exits non-zero on them by design: Yaris C1 C9;
  Taurus B3 C1 C9; Rogue N9 C1 C9 Y1 P16; Silverado N6 B3 C1 Y1 Y5.
- C1 and C9 (skin coverage) fail on all four for one measured reason: the body's outer surface
  needs about three times the nodes its share allows (rulebook 12.af). The ways on are the
  owner's decision ("Decisions waiting"): a looser skin band for converted cars, more nodes,
  or a band set from evidence. Placement is exhausted (rulebook 12.ah).
- The Camry's restitution is about three times the tests'. The Silverado parks 22.7 mm off
  (limit 5) and the Taurus 6.4 mm. The cabin still depends on its doors.
- Five built improvements stay off because the wall crash creates energy with them on; the
  cause is on the solver's side (rulebook 12.ae), outside this work's scope.

**On main since 2026-11-30.** #166 and its base #168 (`claude/crash-reference-suite`) were
merged into main on 2026-11-30 (merge commit fd0d63a50). The merge was then checked against
main as it was before (b1bf3814f) on the scenario matrix, CUDA on Modal: all 12 rows bit for
bit, none slower past the 5 % gate (pile2 +3.0 %, pile8 +1.5 %, one run; the table is in #168's
description). Two later commits are on `claude/fe-import-next` only and need a pull request:
the skin fit (c305d6536, rulebook 12.ai) and the Taurus's B3 fixes (85363f93a, 12.aj), both
off by default.

**The goal was closed by the owner on 2026-11-30 with four models still failing rules.** At
default settings: Camry none; Yaris C1 C9; Taurus B3 C1 C9 (count and edge); Rogue N9 C1 C9
edge Y1 P16; Silverado N6 B3 C1 Y1 Y5. The fixes that clear the Yaris (`FE_SKIN_FIT=1`) and the
Taurus's B3 (`FE_SNAP_B3=1 FE_SKIN_UNHELD=1`) are off by default. Corrected by the re-evaluation
(rulebook 12.ak): the default Yaris itself creates 370-419 J in a step, the fit adds none; the
Taurus's B3 fixes do add energy (0-22 J to 32-108 J). See "Fix plan" below.

## Fix plan (2026-11-30, after the re-evaluation on merged main; rulebook 12.ak)

**Progress on it (same day, rulebook 12.al).** Step 2 is done and it found the cause: 12.ag's
front-wall seeds on a beam group that also holds the radiator support (Yaris, Silverado). They
are now limited to groups as deep as a beam (`BEAM_DEPTH_MOST`), on by default: the Yaris is back
to 0, 0, 0, 15.2 J, and **with `FE_SKIN_FIT=1` it has no failed rule and creates no energy in
four runs of four**. The Taurus with `FE_SKIN_FIT=1 FE_SNAP_B3=1 FE_SKIN_UNHELD=1` has no failed
rule either, and creates 27-55 J in every run (light front cover nodes thrown 78-94 mm by the
position step), so the three switches stay off by default. **Before changing the conversion, and after (rulebook 12.an).** `fe_convert` prints the
conversion audits (`audit A1..A3`: a cover off the car's face, a beam group deeper than a beam,
a light node loaded with mounts); their tests are `fe_import_faults` and `fe_import_cover_face`
(synthetic decks). A change is proven on the real models with `fleet_accept.py convert`,
`check`, `s11` and then `layers`, which says whether created energy belongs to the contact
position step or not. Read the synchronised energy a step over four runs, on one build, against
the same car without the change: three wrong conclusions on 2026-11-30 came from a stale
baseline, the 4 ms samples, or the unsynchronised sum.

**Converter faults fixed after that (rulebook 12.ao, the owner: fix the converter; created
energy is the engine's to prevent).** The Silverado fails C1 alone at defaults (was N6 B3 C1 Y1
Y5), parks 13.5 mm (was 22.8) and creates 0 J in four runs of four: its ladder frame's count now
holds its rails' stations after its mounts, and a surface node's mirror image stands on its
part's own surface. Left: the bed's skin (C1), the Rogue's N9, C1 and C9 with every switch on,
and the switches themselves, which wait on the contact.

**The contact fixed on the CPU reference (rulebook 12.ap, the owner's go-ahead 2026-12-01).**
The created energy was the wall's contact, three faults in a row on one node (an equal mass
split, nothing keeping a node out of the wall, a position step per hit). Fixed behind
`ExplicitBeams::weighted_split`, `static_guard` and `budgeted_shift`, all off by default
(`RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_STATIC_GUARD=1 RUBBLE_BUDGETED_SHIFT=1` for the CPU tools). With
them no node enters the wall and the wall crash creates nothing on any of the five cars, with or
without the converter's switches; crush, timing and restitution do not move. So the converter's
switches no longer wait on the contact. Open: the kernels (see 12.ap, "The GPU"), the wheel
landing's 0.5 to 14 J after the rebound on the Rogue (the drive pass), and turning any of it on
by default (the owner's review).

**Why the Yaris and not the Taurus (the owner's question, rulebook 12.am).** One conversion
difference was found and its rule built (`FE_COVER_FACE=1`: a plastic part is a bumper cover only
if it reaches the car's face; the Taurus's radiator support, the Rogue's and the Silverado's
radiator housings were covers). It passes Y1 on the Rogue and B3 on the Silverado and is **off
by default**: the Rogue then creates up to 711 J in a step and its paint goes 102 mm into the
wall. Every traced case is one fault: a node squeezed across another part's skin at the wall,
put back 30-94 mm in one step by the self-contact position step. The owner's answer the same
day: **no solver change.** So no further converter change is expected to make all five clean;
each one moves the trapped node to another car.

Step 1 (the mount-node mass rule) is
not built: with step 2's fix the Yaris no longer needs it, and it stays a known gap. **Open for
the owner:** turn the skin fit on by default (Yaris clean; Taurus 0-22 J -> 0-151 J), or hold it
for the solver fix.

What was confirmed: the rules that fail are converter work; what blocks turning the built fixes
on is energy created in the wall crash, and that has **two** causes, one in the solver and one
in the conversion. Certainty is given with each step. Every step is judged the same way:
`fleet_accept.py` on all five (rules, park, paint in the wall) and `energy_probe` four runs a
car, the synchronised energy 0 J in every run at the crash suite's default contact.

1. **Converter: mount nodes that can carry their mounts** (no solver change; do first).
   A node may not hold a lump's mount, a bumper beam's bolt or a latch unless its mass can take
   them: a new rule (P17: the mounts' and latches' summed stiffness at a node against its mass,
   and the lump mass hung on it against its own) met by construction in `hardware`'s pick
   (prefer the heavier node within reach, or spread a mount over three nodes), failing the
   conversion otherwise. Target: the Yaris's `b8l` (0.29 kg, eight mounts and latches).
   *Certainty that this is a real fault: high (traced in four runs of four). That it brings
   the Yaris to 0 J at default contact: medium; 12.ae's part-wide mass floor moved energy to
   other nodes, and the position step is still there.*
2. **Find what took the Yaris from 15 J to 400 J** between 12.ae and now (12.af snap onto the
   paint, 12.ag paint at the wall, 12.ah): convert it with each switch off and probe. Cheap, and
   it may show step 1's fault was introduced by one of them. *Not yet done.*
3. **Turn the skin fit on** (`FE_SKIN_FIT`) once the Yaris is clean at defaults: it adds no
   energy of its own (369-485 J fitted against 370-419 J default) and gives the Yaris no failed
   rule. Measure the fitted Taurus (44 nodes) on the same build first: its 141 J in 12.ai was
   against a stale baseline too. *Certainty that the fit clears the Yaris's rules: high.*
4. **Solver: the contact position step** (the owner's go-ahead needed: this work's constraint
   was no solver or contact changes; behind a default-off switch, proven by the scenario matrix
   bit for bit when off). Two routes, in this order:
   a. Bound the existing position step by what the surfaces closed in that step (AGENTS.md:
      contact removes no more than the colliding surfaces' own closing), so a node is never
      thrown 70 mm with its beams storing the work. Smallest change; applies to every contact
      mode and every car.
   b. Velocity contact as the crash contact: it removes the Yaris's energy (0 J in eight runs
      of eight) but is not ready: 19.5 kJ in one run on the B3-fixed Taurus (a node through the
      wall, then a position step), late rises on the Rogue and the Silverado, about 1 s a frame
      on the GPU, no lab control. Each needs its own fix first; that is #163's open list.
   *Certainty that the position step is where the Yaris's energy enters: high (per-step ledger,
   and it goes to 0 when the step is exchanged). That route a alone suffices: unknown, untested.*
5. **Solver, small: the late rises** (Camry 7-8 J, Rogue 4-6 J at 427-484 ms). Candidate: the
   anti-roll bar switching on with its travel already apart when a wheel lands (12.ae mechanism
   2). Trace again on this build before any change. *Certainty of the cause: low to medium.*
6. **Taurus B3** (`FE_SNAP_B3`, `FE_SKIN_UNHELD`): turn on after step 4; on one build they take
   the Taurus from 0-22 J to 32-108 J at default contact. *High, like for like.*
7. **Rogue**: C1 and C9's edge band cannot both pass at any node count (12.ai); needs the extra
   nodes placed to keep the edges long, or evidence that corrects the band. N9, Y1 (one station
   at 1.37 of the real section) and P16 (engine sag 3.07 mm) not investigated. *Low.*
8. **Silverado**: finish body on frame (C1 0.281 m at any count, Y1 0.39-0.93, Y5 0.83, N6, B3
   `bs16r`, parks 22.7 mm). The largest piece of converter work left. *Low to medium.*

Steps 1 to 3 need no decision and may reach two clean models (Camry, Yaris). Steps 4 to 6 wait
on the owner's go-ahead for a solver change. Steps 7 and 8 are independent of both.

## State on 2026-12-01 (rulebook 12.aq): four cars with no failed rule, everything behind switches

With every built switch on, on the CPU reference, one build, four S11 runs a car:

| car | rules passed | failed | waived | park (mm) | paint in the wall (mm) | crush (m) | t max (ms) | restitution | created energy a step, 4 runs (J) | nodes in the wall |
|---|---|---|---|---|---|---|---|---|---|---|
| Camry | 100/100 | none | none | 1.34 | 45 | 0.62 | 53 | 0.25 | 0.0, 0.0, 0.0, 0.0 | none |
| Yaris | 112/112 | none | none | 1.82 | 53 | 0.69 | 74 | 0.28 | 0.0, 0.0, 0.0, 0.0 | none |
| Taurus | 108/108 | none | none | 4.66 | 64 | 0.83 | 79 | 0.18 | 0.0, 0.0, 0.0, 0.0 | none |
| Rogue | 107/108 | none | N9 | 2.70 | 37 | 0.76 | 55 | 0.24 | 0.0, 0.0, 0.0, 0.0 | none |
| Silverado | 98/99 | C1 | none | 19.11 | 89 | 0.70 | 73 | 0.12 | 0.0, 0.0, 0.0, 0.0 | none |

```text
# from engine/ (the summaries and outputs are under the gitignored out/fe-import/)
export FE_SKIN_FIT=1 FE_SNAP_B3=1 FE_SKIN_UNHELD=1 FE_COVER_FACE=1 FE_BOLT_SHARE=1           # the converter's
export RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_STATIC_GUARD=1 RUBBLE_BUDGETED_SHIFT=1 RUBBLE_SERIES_BAR=1  # the engine's (CPU)
for st in reduce visual convert check s11; do FE_ACCEPT_OUT=$PWD/out/fe-import/y1 python3 tools/fe-import/fleet_accept.py $st MODEL; done
FE_ACCEPT_OUT=$PWD/out/fe-import/y1 python3 tools/fe-import/fleet_accept.py table
```

A copy of these five cars, their reader summaries, videos and logs is kept beside the
downloads, in the main checkout's `inspiration/fe-models/converted/` (local, gitignored; its
README says how to use them and make them again): a session's worktree and its `out/` do not
outlive the session.

Pictures of the same cars (nothing committed; `OUT/MODEL/video/`): `FE_ACCEPT_OUT=$PWD/out/fe-import/y1
tools/fe-import/crash_video.sh [MODEL ...]` films each car's S11 from 20 ms before impact to
200 ms after (a frame every 4 ms, played 8 times slower than life), renders it from the front
left and the right side (`blender_fe_bind_stills.py --video --engine cycles`: on the CPU, no
GPU lock, about 3 s a frame; `ENGINE=eevee` on the GPU under the lock) and writes one video a
view, the two side by side, and every car in one grid. A stopped run resumes.

What is not done, in the order it blocks the goal:

1. **The kernels.** The contact's three switches (12.ap) and the anti-roll bar's series rule
   (12.aq) are in the kernels on `claude/fe-import-gpu` (2026-12-01), as runtime flags on the
   vehicle's flags word (bits 22 to 25), off by default; a GPU upload no longer refuses them
   (it refuses the crush law, the unloading rule, and the budgeted step without surface
   contact, whose records carry each node's stiffness). The unloading rule is not ported (its
   open items are in the strength section).
   - *Why flags and not a define* (the plan here said a define): a define doubles every
     module with a node update, the surface pass or the drive (the whole frame family, at
     four variants), which the fan-out ratchet and nvcc's minutes a module rule out.
   - *Where*: `surfUnits`/`surfInvMass`/`surfBudgeted` and one `budgetedDepth` call
     (`explicit_beams_surface.slang`); the guard as passes 1 to 3 of each node update's own
     loop over the box slots (`guardPass`, `explicit_beams_nodes.slang`,
     `explicit_beams_rigid_count.slang`), and `staticGuard` for the centred correction;
     `selfBudgeted` for self contact (`explicit_beams_beam_phase.slang`, called from
     `selfTwoBodyCore` and the local hits kernel); the bar in `drvBars`
     (`explicit_beams_drive_partners.slang`), one loop for both rules.
   - *The default path is bit for bit*: commit b922a56e4 (the last kernel change) against
     65a49efbb on Modal's T4 (`ENGINE_CUDA_FMAD=0 tools/scenario-matrix/run.sh --cuda --base
     65a49efbb --head b922a56e4`), 12 of 12 rows, verdict PASS; the head is 0.4 % faster to
     1.0 % slower a row, 0.5 % slower in the mean (three runs of three commits: up to
     1.9 %): the flags' branches. The matrix's rows have surface contact off, so the
     surface pass's default path is covered by the CUDA test below (switches off), not by it.
   - *Again after main's vehicle-architecture merge (#176)*, 2026-12-02: the merged head
     1bde7f869 against main 061d29a9e, the same matrix on Modal's T4: 12 of 12 rows bit for
     bit, verdict PASS. The head is 0.2 % faster to 2.3 % slower a row: the one-car rows
     0.8 to 1.3 % slower (noise 0.1 to 0.7 %), the piles and car-to-car rows within 0.5 %,
     the truss 2.3 % (0.024 ms). A small cost that is real on the one-car rows.
   - *The duplication ratchet was raised* (`tools/build-time/duplication-allowlist.txt`, each
     line with its reason; `--dup-check` and `--check` pass): 4 `_seg` modules by 85
     statements (the centred correction's guard is a third site of `shapeNormal`), 33 kernels
     by 47 (`selfBudgeted` in `selfTwoBodyCore`, inlined twice), 30 drive kernels by 147 to
     745, at most 1.1 % (`drvBars` is inlined at each site of the drive's parts). The lines
     are meant to come down only: this is for the owner's review. What would pay it back many
     times is one call site for `driveAheadPart` (5 copies of 3,047 statements).
   - *Against the CPU reference*: `engine-cuda` `tests/wall_contact.rs` (the pressed-node
     structure of `explicit_wall_contact_gpu`, a sedan's wall crash, the generated sedan
     landing one side first; each frame of two steps on the GPU from the CPU's state, switches
     off and on). Its modules are not CI's: `ENGINE_CUDA_FMAD=0
     ENGINE_CUDA_EXPLICIT_MODULES="explicit_beams_contact_big_wide,explicit_beams_contact_wide,explicit_beams_solo_wide,explicit_beams_wide,explicit_beams_vv_*,explicit_beams_wide_*,explicit_surface_*"
     engine/tools/modal/run_cuda_tests.sh --tests wall_contact --filter _` (`--filter`
     prints the passing tests' lines). On a T4, 2026-12-02, 11 of 11 passed:
     - the pressed node: every case bit for bit with the CPU at every frame (equal and
       weighted split, 4.98 against 0.29 m/s; no guard and guard, 16.91 against 0 mm inside;
       all three; the budgeted step, which changes nothing on this structure);
     - the procedural sedan into the wall, 60 frames, frame kernel and wide passes: bit for
       bit with the switches off (the default path with surface contact), with each switch
       and with all three. No switch changes this crash, so it shows the default path and
       that the switches' code does no harm, not that they act.
     - the generated sedan (the wide passes, the executor's default): its wall crash bit
       for bit at 60 of 60 frames with the switches off, with the budgeted step (which
       moves a node by 58 mm in those 60 ms) and with all three; its landing one side
       first bit for bit at 300 of 300 frames with the bar's default rule and with the
       series rule (which moves the car by 12 mm). In flight, on the ground, rolling and
       into the wall it is bit for bit at 1, 2 and 34 steps a frame
       (`diagnose_generated_sedan_parity`).
     - With `set_wide(false)` (one frame kernel a vehicle: the path a World takes with the
       rigid coupling on) the generated sedan parts from the CPU **on CUDA**, with every
       switch off, from the third step, in free flight too (4.4 mm on 103 nodes; 214 mm
       after a 0.12 s crash). It predates this work: commit 65a49efbb gives the same
       numbers to the last digit. On this Mac's GPU (wgpu) that path is bit for bit for the
       converted cars (below). A CUDA executor fault to look into on its own; the first
       version of these tests ran that path and read as a failure.
   - **The five converted cars match the CPU reference on the GPU, bit for bit**
     (2026-12-02, this Mac's GPU through wgpu with bit-exact results; the cars stay
     local, so not Modal): `RUBBLE_FE_CARS=$PWD/out/fe-import/y1 cargo test --release -p
     engine-webgpu --test fe_converted_gpu -- --nocapture` (100 s; it skips without the
     folder; `RUBBLE_FE_WIDE=0` runs one frame kernel a vehicle, `RUBBLE_FE_ONLY=camry` one
     model). Surface contact, the three switches and the series bar on; every node's
     position and velocity compared after every second step. Into a wall at 56 km/h for
     400 ms (800 steps, the crush and the rebound): Camry 400 of 400 frames (822 beams
     bent), Rogue 400 (1,031), Silverado 400 (1,063), Taurus 400 (1,049), Yaris 400 (737
     bent, 27 broken). Landing one side first from 0.25 m, 0.3 s (600 steps): 300 of 300
     each. The same on both paths, the wide passes and one frame kernel a vehicle. The
     unloading rule (`RUBBLE_YIELD_RELAX`) is not in the kernels and was off.
   - *A fault found on the way, and a latent bug behind it*: with the budgeted step on, the
     sedan ended in `CUDA_ERROR_ILLEGAL_ADDRESS`. NVIDIA's memory checker
     (`--sanitize memcheck --filter NAME`) named `triangleDead` from `surfTriangle`: surface
     contact (and `ccTriangle`) read a triangle's break record whatever its flag, the
     table's base is never 0, and without breakable triangles the table is empty, so they
     read what follows it as beam indices. It was harmless data until the stiffness records
     followed. The host now writes the table whenever surface or edge contact is on
     (`explicit_plan.rs`, `any_tri_break`). This changes the upload of every
     surface-contact fleet (16 bytes a triangle) and is the one change to the default path
     outside the kernels: the procedural sedan's crash stays bit for bit with the CPU.
   - *Also run on this Mac, 2026-12-02*: Chrome's validation of every module as the
     browser gets it (`kernels -- --browser-wgsl DIR`, then `EXPLICIT_WGSL_MODULES_ONLY=1
     EXPLICIT_WGSL_DIR=DIR node --experimental-websocket explicit-wgsl-check.mjs`): all 598
     modules compile, strict and fast. `engine-metal` `explicit_parity` (7),
     `explicit_drive_parity` (1), `explicit_centred_damping` (2), `vehicle_parity` (4) and
     `explicit_surface_proxy_parity` (3, 1 ignored as before) pass; the last needs Apple's
     compiler for minutes on its first run after a kernel change (0 % CPU in the test,
     the work is in MTLCompilerService: not a hang). `engine-webgpu`
     `explicit_wall_contact_gpu` passes bit for bit (its harness had the same flaw as the
     CUDA test's first version and is fixed the same way).
   - *Not done*: the Mac's switch matrix and `fast-check.sh` (rung 1.5; the two-build
     comparison ran on CUDA instead), Chrome's bit-for-bit A/B on the lab page (rung 3), a
     surface-contact row of the matrix (the goal rows `wall_s`, `pile8_s` have no portable
     fixtures), the lab's options on the page (`wallContact`, `seriesBar`: wired and
     compiled, not run), and a converted car's crash on the lab page.
2. **The switches off by default.** They go on together or not at all: the converter's create
   energy under the default contact (12.ak-12.am), so they wait for 1 and the owner's review.
3. **The Silverado** fails C1 by 2 mm (0.129 m against 0.127; 0.278 before) and is over two
   limits the table does not gate by rule: it parks 19.11 mm off (limit 5; the frame's rear,
   rulebook 12.ao) and its paint goes 89 mm into the wall (limit 70). Its skin does not
   reach the cab's rear window (cut off 13 cm above the back wall's steel by the envelope's
   concave corner, where no node may stand: N6), the cab's left side where the deck welds the
   rear door in, and 0.055 m2 of the bed, which is at the most nodes its mass allows. The fit's
   nodes cost it elsewhere: without them it parks 13.8 mm off and its paint goes 82 mm in.
4. **Restitution** (next section).
5. **The Rogue's paint with the converter's switches**: its worst stretch at 60 ms is 19 times
   (the other cars 1.7 to 4.0; the Rogue at defaults 2.1; 20 with the switches before this
   work, so it comes with one of them, not with the fit). A shard to the eye. Not traced.

## Strength at 2 kHz and what is left to remap (the owner's question, 2026-12-01)

"We accept that 2,000 Hz is different from real steel. Do we have to scale or remap the beams'
strengths to accommodate it?" Yes, and the converter does it; one quantity is still not
remapped, and it is the one the tests show.

**What is carried from the FE model as it is.** Mass (every FE node's mass on its nearest node
of its part: the total exact, the centre of mass within millimetres); geometry (nodes on the
real steel, the paint bound to them); and strength **as a force**: a crush member yields at its
real section's mean crush force, P_m = 13.06 σ₀ t² (C/t)^(1/3) from a cut through the FE
steel, shared among the beams that cross the cut (rulebook Y1, Y3); a cabin member holds at its
real collapse force (Y4); a joint at its hardware's strength.

**What cannot be carried, and what stands in.** Stiffness. An explicit step of 0.5 ms is stable
only while Σk/m ≤ 8.5e6 s⁻² at every node, so a beam's spring comes from its nodes' mass, never
from E·A: the lattice is 24 to 76 times softer than the steel it stands for (rulebook §3). A
beam therefore reaches its (real) yield force at 1-3 % strain where steel is at 0.1-0.3 %.
Nothing is scaled to hide that: forces and masses are real, deflections at yield are long.

**What follows, measured on the Camry at the tests' 1,663 kg** (NHTSA 8545 and 7520, 56 km/h
full wall; `fleet_accept.py s11test camry`, every switch on, 2026-12-01):

| | converted Camry | NHTSA 8545 / 7520 |
|---|---|---|
| crush (m) | 0.66 | 0.663 / 0.685 |
| time of maximum crush (ms) | 67-69 | 71 / 76 |
| restitution | 0.22-0.26 | 0.095 / 0.057 |

Crush and timing follow from mass and force, which are real, so they match without any factor.
Restitution does not: a beam at yield stores ½F²/k, and with k 24-76 times too small that is
the same factor too much. At maximum crush 40.6 kJ of the crash's 203 kJ sits in elastic beams
(every yieldable beam at its yield force would hold 27.3 kJ; the audit's estimate for the same
forces in steel is 1.7 kJ), and 10.7-11.4 kJ of it comes back as the rebound, against 0.7-1.9 kJ
in the tests. Where it sits: mounts 18.1 kJ (the hubs' links 4.0 with no yield at all, the
bumper beam's bolts 3.7, the engine's mounts 3.5 on springs that reach their yield at 60 mm of
stretch, the steering rack 2.4, the cover's clips 2.0, the subframe 1.7), the body's structure
12.7 (the cabin 7.2, the front 5.3), braces, panels, hinges, latches and stops 6.7.

**So the remap that is missing is the elastic return, not the strength.** Two ways, both measured
on the Camry at the tests' mass (one run each; every other switch on):

| | crush (m) | max crush (ms) | restitution (COM) | elastic at max crush (kJ) |
|---|---|---|---|---|
| NHTSA 8545 / 7520 | 0.663 / 0.685 | 71 / 76 | 0.095 / 0.057 | |
| as converted | 0.649 | 67 | 0.228 | 40.6 |
| A, bounded: every front mount's yield × 0.3 (`fe_crash_audit --part-yield`) | (not read) | 82 | 0.189 | 21.9 |
| B, r 0.5, α 0.5 | 0.649 | 68 | 0.211 | 39.2 |
| B, r 0.8, α 0.5 | 0.650 | 68.5 | 0.200 | 38.6 |
| B, r 0.8, α 0.8 | 0.651 | 71 | 0.172 | 33.3 |
| B, r 0.9, α 0.9 | 0.656 | 74 | 0.156 | 24.8 |
| B, r 1.0, α 0.9 | 0.657 | 73.5 | 0.147 | 24.6 |

**A, the converter's mounts as the real hardware, is a weak lever.** Its bound (mounts that hold
0.3 of their force, so about a third of their energy) takes restitution to 0.19 only, and the
front then stops 15 ms late. Done properly (the same force on a stiffer or shorter-travel mount)
it would keep the timing and gain about as little. Not pursued.

**B, a yielded beam's unloading** (`explicit_relax.rs`, `RUBBLE_YIELD_RELAX=r,alpha`; a
measurement on the CPU reference, off by default, a GPU upload with it on is refused). A beam
that has yielded and then unloads below α of its yield force turns the share r of its elastic
stretch into permanent set, once. It gives back (1 − r)² of what it held; a beam that never
yielded is never touched, and while a beam stays at its yield force nothing changes, so the
crush force is the section's. r stands for the softness: steel would return 1/s of the lattice's
energy (s 24-76), so (1 − r)² = 1/s gives r 0.80-0.89. At r 0.9, α 0.9 all three numbers move
toward the tests together: 0.656 m, 74 ms, 0.156. What is left of the rebound is in beams that
never yield (at maximum crush still 24.8 kJ: mounts 9.7, the body's structure 11.2), which the
rule does not touch by design: an elastic beam that took a set would ratchet under any load cycle.

The five cars at their own mass with r 0.9, α 0.9 (`crash_ref`, four runs, medians; without the
rule in brackets): Camry 0.62 m, 60 ms, 0.18 (53 ms, 0.25); Yaris 0.71, 76, 0.20 (0.69, 74, 0.28);
Taurus 0.84, 88, 0.13 (0.83, 79, 0.18); Rogue 0.77, 57, 0.19 (0.76, 55, 0.24); Silverado 0.71, 79,
0.09 (0.70, 73, 0.12). The Camry at the tests' mass by the table's measures: 0.67 m, 74 ms, 0.18.
No energy created on the Camry, Taurus, Rogue and Silverado (0 J, four runs each). The Yaris
shows 0.9-1.9 J in one step at 409-417 ms in the synchronised measure in three runs of four,
with the bar's switch on or off; the plain total, the crash metric and the 4 ms samples show
none. Traced on run 1 (`energy_probe ... --wheels --ledger --from 407 --to 411`): it is not a
wheel's landing (an earlier guess, wrong: all four wheels are on the ground throughout, loads
2.5-5.7 kN and steady). The car is rolling back from the wall and its structure rings: 4 to
10 J moves between the beams and the nodes' speed every step (elastic +4.5, +8.3, -10.7,
-7.6 J in four steps, kinetic the opposite), a mode near the step's limit that a beam's sudden
unloading excites. The synchronised measure pairs a mid-step speed with a whole-step position,
exact for slow motion and off by a share of the swing for such a mode: its reading goes up and
down (rises sum 15 J over 90 ms, never more than 1.9 J above its running low) where a created
joule would stay. So: read as the measure's error on ringing, not proven beyond the three
other measures agreeing; a ringing-free form of the rule (the set spread over a few steps)
would settle it and is not built. The rule now acts before the beam's force instead of after
it (2026-12-01: after, with a stretch one step old, a beam whose stretch more than halved in a
step could end past its new rest length holding more than before; before, at the positions it
acts on, the stored energy only falls; host test
`the_stored_energy_never_rises_however_fast_the_beam_unloads`). The five cars' numbers did not
move with the order (`out/fe-import/y3`), and neither did the Yaris's reading, so the order
was not its cause. With the rule on one existing host test reads
outside its bound (`box_of_known_mass_takes_the_momentum_exchange_physics_predicts`: a 3.8 t car
into a 4 t free box is still pushing when the test ends, box 5.64 m/s, car 6.00, common speed
5.82; the momentum balance holds); the other 210 pass.

Not options: lower yields (the forces are the real sections'), more damping (measured: × 0 and × 2
change restitution by 0.005; beam damping acts at the nodes' kHz, the rebound takes 30 ms), or
contact that absorbs (AGENTS.md). Adopting B (a profile, the kernels, every car's crash numbers)
is the owner's decision; until then it is a measurement.

## Hard constraints (owner's)

- Explicit 2 kHz only. No solver, contact or kernel changes in this work.
- **Nothing derived from the FE models is committed**: no decks, summaries, converted cars,
  meshes or renders. The models state no licence. They live in gitignored `inspiration/` and
  `engine/out/`. Tests use our own synthetic box car (`tests/data/fe_import/box_car*`, made by
  `engine/tools/fe-import/make_box_car.py`) and never read `inspiration/` or `engine/out/`.
- A rule has three honest outcomes: met by construction; its band corrected with evidence
  written in rulebook section 12; or a per-model waiver with a physical reason in
  `engine/tools/fe-import/models/<id>.json` (`"waive": [{rule, quantity, reason, at}]`).
  Never loosen a band to pass. Never scale a beam beyond its own steel. Crash numbers are the
  check, never the dial.
- Contact never stands in for metal; no padding or contact thickness.
- The generated cars' output stays byte for byte (`crash_fleet_digests` in
  `engine-softbody-lab`).

## Branches and pull requests

| Branch | Pull request | What it is |
|---|---|---|
| `claude/crash-reference-suite` | #168, merged into main 2026-11-30 (its description holds the risk assessment and the A/B) | The base: the crash reference suite and the generated sedan's strength change. 485 commits ahead of main. |
| `claude/fe-import` | #165, merged 2026-11-30 into the base | The converter as it stood then. |
| `claude/fe-import-next` | #166, merged into main 2026-11-30; two commits since (c305d6536, 85363f93a) have no pull request yet | Continuing work. This file lives here. |

Work in flight when this was last updated (2026-11-30), on a local branch of one machine (not
pushed; it lands on `claude/fe-import-next` when its agent reports):

- none. `fe/outerwall` (member nodes on their cell's outer wall, `FE_OUTER_WALL=1`) was measured
  and changes no rule on any model (rulebook 12.ah); it is pushed for the record, not merged.

## How to run it

From `engine/`. Local inputs are the five neutral summaries under
`out/fe-import/<id>/` (`model.json`, `nodes.f32`, `tris.u32`, `welds.f32`, `welds.u32`; format 2),
written by the reader from the decks in `inspiration/fe-models/<id>/`
(`engine/tools/fe-import/fetch_models.py` downloads them; `fe_model.py` reads one; the commands
are in `fe-import.md`, "The neutral summary").

```bash
cargo build --release -p engine-softbody-lab --example fe_convert --example fe_bind_check --example crash_ref --example fe_crash_audit
python3 -I tools/fe-import/fleet_accept.py reduce            # all five: node-beam car and reduce_report.json
python3 -I tools/fe-import/fleet_accept.py visual camry       # the painted mesh (Blender, 2-4 minutes)
python3 -I tools/fe-import/fleet_accept.py convert camry      # car folder with paint bound; exits non-zero if a rule fails
python3 -I tools/fe-import/fleet_accept.py check camry        # paint at rest and in the wall crash
python3 -I tools/fe-import/fleet_accept.py s11 camry          # 56 km/h wall, 4 runs
python3 -I tools/fe-import/fleet_accept.py s11test camry      # the same at the NHTSA tests' mass
python3 -I tools/fe-import/fleet_accept.py table              # one table and a verdict
```

Each model's failed rules are the `FAIL` lines of `out/fe-import/accept/<model>/reduce.log`.

Tests (all must pass before a merge):
`cargo test --release -p engine-softbody-authoring --test fe_import_reduce --test fe_import_emit --test fe_import_bind --test fe_import_rules --test fe_import_skin --test fe_import_front`,
`cargo test --release -p engine-softbody-lab --test fe_bind_wall`,
`python3 -I tools/fe-import/selftest.py`, `python3 -I tools/fe-import/selftest_visual.py`,
`python3 tools/build-time/check.py`.

Looking at a car:

- `python3 -I tools/fe-import/fe_skeleton.py DIR/coarse.json OUT.svg` draws its node-beam
  structure.
- `FE_FILM_EVERY_MS=5 fe_bind_check CAR_DIR --crash --film-front DIR`, then Blender with
  `tools/vehicle-gen/render_film.py`, makes a painted wall-crash film.
- `tools/fe-import/web_view.sh CAR_DIR NAME LABEL` links a converted car into the vehicle
  lab's Car menu (`vehicle-lab.html`, served over http from `crates/engine-webgpu`; a fast web
  build is `RUBBLE_WEB_PROFILE=fast RUBBLE_WEB_PARTS="kernels world" bash scripts/build-web.sh`).

## Where each model stands

Two tables. First, `claude/fe-import-next` itself, the branch to work on, measured
2026-11-30 (`fe_convert --park 1`; no crash runs yet on this branch; rulebook 12.aa):

| Model | Rules failing | Parked drift (worst node) |
|---|---|---|
| Camry | B2 (one skin node, `bs9c`) | 1.44 mm |
| Yaris | C1 0.178; C9 count 189 (band 191-335) | 1.78 mm |
| Taurus | B3 (`b7c`, `bprs4l`, `bprs4r`); C1 0.176; C9 count 203 (band 223-392); C9 edge 0.556 | 6.39 mm (`b51r`) |
| Rogue | N9 0.228; C1 0.192; C9 edge 0.544; Y1 0.88-1.37; P16 3.06 mm (engine) | 3.44 mm |
| Silverado | N6 (6 nodes); B2 (`b54r`); B3 (`bs16r`); C1 0.281; Y1 0.58-0.93 | 30.0 mm (`bds1l`, the bed's rear corner) |

The Camry's B2 failure in this table is fixed since (the B4 trim removed an edge of a node's
only tetrahedron; it now keeps it), and the Silverado's `b54r` with it: the Camry is back to
zero failed rules on this branch.

Measured again 2026-11-30 on `fe/budget2` with the defaults (byte for byte the same cars;
`fe_convert --park 1`; S11 crash_ref, Camry 4 runs, others 2, 0 J created in every run):

| Model | Rules failing | Parked | Crush (m) | t max (ms) | Restitution |
|---|---|---|---|---|---|
| Camry | none | 1.44 mm | 0.585-0.616 | 53.9-54.7 | 0.174-0.185 |
| Yaris | C1 C9 | 1.78 mm | 0.651-0.669 | 73.8-74.9 | 0.254-0.255 |
| Taurus | B3 C1 C9 C9 | 6.36 mm | 0.865-0.883 | 76.0-77.0 | 0.193-0.198 |
| Rogue | N9 C1 C9 Y1 P16 | 3.43 mm | 0.747-0.762 | 54.4-54.9 | 0.213-0.215 |
| Silverado | N6 B3 C1 Y1 Y5 | 22.8 mm | 0.765-0.782 | 71.2-71.5 | 0.218-0.227 |

Measured again 2026-11-30 on `fe/shellskin` with the defaults (byte for byte the same cars;
park 1 s 1.44, 1.78, 6.36, 3.43, 22.8 mm; S11 median crush 0.61, 0.66, 0.87, 0.75, 0.76 m,
restitution 0.19, 0.25, 0.20, 0.21, 0.23; energy created a step at a time, largest of four
runs: 0.0, 15.2, 21.7, 0.0, 7.6 J; rulebook 12.af).

After `fe/paintwall` (2026-11-30, rulebook 12.ag) the rules failing are the same on every
model and paint at the wall is 45, 36, 55, 54, 42 mm; the Camry's restitution rose to 0.25 and
the Yaris's and Silverado's time of maximum crush by 9 and 5 ms (item 7). The table above is
from before that merge.

The Camry at the tests' 1,663 kg after `fe/paintwall` (two runs, 2026-11-30): crush 0.652 /
0.663 m, maximum crush at 68 / 69 ms, restitution 0.26 / 0.26, against NHTSA 8545 / 7520:
0.663 / 0.685 m, 71 / 76 ms, 0.095 / 0.057. Crush and timing are nearer the tests than before
the merge (next line); restitution is further. All five ran the 56 km/h full wall on the lab
page at this head (first contact 55.9 km/h on each; beams yielded and broken as the page
counts them: Camry 810 and 0, Yaris 716 and 27, Taurus 1,050 and 9, Rogue 980 and 20,
Silverado 996 and 0).

Before that merge: The Camry at the tests' 1,663 kg: 0.589 / 0.609 m, 69.5 / 71.5 ms, 0.21 / 0.20. Every model's
lightest node is 0.20 kg (mass.rs's floor); the fit's worst ω·h 1.43-1.56 (bound 1.85).

Second, `claude/fe-import` as merged in #165, with its crash numbers (2026-11-29; S11 at the
model's own mass, one run; the limit for paint in the wall is 70 mm, for parked drift 5 mm):

| Model | Rules failing | Parked drift | Crush | Restitution | Paint in the wall at 60 ms |
|---|---|---|---|---|---|
| Camry | none | 2.3 mm | 0.68 m | 0.22 | 81 mm (bumper beam trim) |
| Yaris | B3, C1, C9 | 5.35 mm (a seat bracket lump) | 0.72 m | 0.27 | 29 mm |
| Taurus | C1, C9 (count and edge), Y1, P16 | 4.3 mm | 0.92 m | 0.15 | 48 mm |
| Rogue | B3, C1, C9 (count and edge) | 3.0 mm | 0.77 m | 0.23 | 84 mm (bumper beam) |
| Silverado | N6, B2, B3, C1 | 26.9 mm (frame rear) | 0.71 m | 0.15 | 50 mm |

No run creates energy as the crash report samples it (every 4 ms); a step at a time the defaults of this branch do (Yaris 15 J, Taurus 22 J, Silverado 8 J; the Camry none: rulebook 12.ae, item 8).

The Camry against NHTSA 8545 / 7520 at the tests' mass of 1,663 kg (two runs):
crush 0.730 / 0.748 m, maximum crush at 85.5 / 87.5 ms, restitution 0.21 / 0.20, against
0.663 / 0.685 m, 71 / 76 ms, 0.095 / 0.057. With the decks' crash-rate factor on
(`FE_CRASH_RATE=1`, measuring only): 0.656 / 0.684 m, 69 / 74 ms, 0.23 / 0.22.
The analysis is `engine/docs/fe-import-camry-nhtsa.md`.

## Open work, in order of value

1. **The cabin crumples.** The owner's observation: the passenger cell bends "like a can",
   not just the front. Diagnosed in `engine/docs/fe-import-cabin.md` (tools `fe_cabin.rs`,
   `fe_cabin*.py`, `fe_cabin_run.sh`): the accepted 2 kHz softness explains only 6-18 mm of
   the peak motion; the rest is conversion faults.
   - **Done (2026-11-30, section 8 of that doc, rulebook 12.ab):** members between the
     firewall and the rear bulkhead hold at their collapse force (Winter's effective width;
     2 M_p / depth where chords carry bending), the rest still crush at the mean crush force
     (`strength.rs`, `strength_cabin.rs`; `FE_CABIN_MEASURE=crush` gives the old measure for
     measuring). Rule Y5 is back to a real check: every cabin station's capacity at least
     1.25 x the front's peak force x the share of mass behind it (Camry 4.07, Yaris 2.62,
     Taurus 1.94, Rogue 2.65 pass; Silverado 0.83 fails). Residual door-opening shortening,
     before to after: Camry 29 to 8 mm, Yaris 96 to 64, Taurus 2 to 0, Rogue 151 to 52,
     Silverado 69 to 56. The generated sedan's is 39.
   - **Open, in order:**
     a. **Boxed side frames** (rulebook section 1 "The side frame", 12.ac, 12.ad). Built, OFF
        by default (`FE_SIDE_FRAME=1`). Measured 2026-11-30 (`fe/budget2`, rulebook 12.ad):
        - Where the body's nodes go (`reduce::node_use`, the report's `node_use`): on four
          models the structure is all seeds (no fill): hinges, latches and bumper bolts 34-39
          units, lump and subframe mounts 10-49, hub links 0-10, members 30-75 (cut by the
          count before their 0.6 share), the skin 29-33.
        - **Light lumps ride as mass** (rulebook P17, threshold 25 kg in the decks' lump-mass
          gap, by kind as written there): built and measured, OFF by default (hints
          `"light_lumps": true`, `FE_LIGHT_LUMPS=1`). Mass and centre of mass exact, P15 and
          P16 hold, the Yaris and Taurus park better, C9 passes on the Yaris and Rogue. Off
          because the Camry then creates 21-27 J in one of four S11 runs and its restitution
          rises 0.18 to 0.26 (the Silverado's time of maximum crush 71 to 85 ms); not the mass
          distribution (spread over six nodes it is the same); not traced (`energy_probe` on
          the Camry with its battery riding is next).
        - It frees only 1-8 units a body; the side frame placed after the other members wants
          28-62 and is short by 28 (Camry), 50 (Yaris), 50 (Taurus), 60 (Rogue), 20
          (Silverado). No allowance on top of N2: the study's shells fit about 34 side-frame
          nodes within 131, the generated sedan an 18-node sill a side within 139. The levers
          are what those shells do not spend: bumper bolts (8-23 units), lump mounts, the
          separate skin share (29-33). Each is its own decision.
        - The check (doors removed within 2 x doors on) fails on every model with the side
          frame on (Camry 59 / 14 to 423 / 350 mm), the Silverado then parks 481 mm off and a
          Taurus run created 57 J: it stays off.
        - **One node for structure and skin: measured, it frees no room** (2026-11-30,
          `fe/shellskin`, rulebook 12.af; `FE_NODE_USE=1` prints it). The patch already takes
          every structure node on the surface (64-69 of 132 on the Camry after the snap, all in
          its set, 58 on a triangle); the rest are members 10-20 cm inside the shell (35-59 a
          model: floor supports, tunnel, rear rails) and 12-30 mount nodes 3-10 cm off it. The
          skin's need on the placed structure is 92-120 units against shares of 29-33, so the
          share (what the skin needs, at most 0.2) stays. Giving the cut members the skin's
          units (`FE_SHELL_SKIN=1`) fails C1 on the Camry (0.110 to 0.138 m) and worsens it on
          every model (Rogue 0.573 m); the side frame's seeds lie behind the doors (within
          10 cm of the body's surface: 13, 11, 1, 13, 18 of 34, 27, 16, 34, 32), so its outer
          row is the door's place, not the body's skin. Bumper bolts: 17-20 sites (14-16 of
          them the covers' clips), within 0.15 m of a member seed on 0-5; sharing them
          (`FE_BOLT_SHARE=1`) raised the energy by step (Camry 0 to 8.2 J, Taurus 21.7 to
          147 J): off. All three switches off, every car byte for byte as before. Next lever,
          not built: member nodes moved onto the outer surface where their member has an outer
          wall (sill's lower edge, roof rail, A-pillar), and the covers' clip sites on the
          fenders' skin nodes.
        - Not done: the box car's welded 150 mm pillars and battery (`make_box_car.py`), and its
          tests (a riding lump's mass and centre exact on the car, the side frame's rows and
          gussets, doors removed within 2 x in the 30 km/h wall). `mass.rs` has a unit test of
          the riding weights (mass and centre exact, non-negative).
     b. **Tension yield** at yield stress x area, separate from compression. Blocked on a
        decision: a JBeam NORMAL beam has one `beamDeform` for both; a separate tension value
        is read only through the crush law, which the GPU upload refuses. It needs a JBeam
        key for tension that every backend reads, or the crush law on the GPU. Owner's call
        (it touches the loader and kernels).
     c. **Yaris dash and toe pan** (dash residual 230 mm): not traced; perhaps its firewall
        boundary, 0.23 m behind the axle, leaves dash members on the crush side.
     d. **Silverado**: the station behind its firewall carries 487 kN in the coarse car against
        1,088 kN of real sections: members there have no chords (placement). It fails Y5 and
        Y1 (floor 0.39) for that reason.
     e. The crash-rate factor (below) after a.
   With the stronger cabin the Camry at the tests' mass crushes 0.59 / 0.61 m with maximum
   crush at 69 / 70.5 ms and restitution 0.19 (NHTSA: 0.663 / 0.685 m, 71 / 76 ms,
   0.095 / 0.057): crush moved away from the tests, timing onto them. Nothing was tuned.
   The paint binding may show up to 3 x the nodes' relative motion on body and door meshes
   (amplification 2.7-3.0): measure it per vertex before changing it.
2. **Parts bolted to a lump are the lump's** (rulebook 12.aa). Built, off by default
   (`FE_LUMP_BOLTS=1` or `"lump_bolts": true` in a hints file): a welded component bolted to
   a lump's solid is that lump's; a component joined to the body only by springs or joints
   (an exhaust on its hangers) is trim; a lump hangs only on what its carrier holds fast.
   It removes false mounts (the Taurus engine on its own manifolds, the Taurus cradle on its
   anti-roll bar bushings, the Silverado engine on its drive shaft). It is off because with
   the false mounts gone the lump-sag rule P16 fails on three models: what really holds those
   lumps is not built. Needed before it can go on: a cradle built as a subframe with nodes at
   its control-arm pivots, so the hubs can link to it (Taurus); the engine-mount beam rate
   from the deck's rubber instead of the converter's 5e5 N/m (Silverado); the Yaris seat foam
   lump on more than two sites.
3. **Taurus.** Y1 and P16 pass on this branch (0.76-1.07; 1.17 mm). Open: B3 on three nodes
   (two are the rear cover's wrap-round ends: put both strip edges at the wrap end into the
   cover's placement), parked drift 6.4 mm at a strut-tower top, and the skin (item 5).
   `members::open_sections` (`FE_OPEN_MEMBERS=1`, off) stays unused while Y1 passes.
4. **Silverado.** The bed is its own part (rule W8, section 12.t) but has no count band of
   its own (`budget.rs`). It parks 30 mm off at the bed's rear corner. Hub links at the FE
   joins (leaf-spring hanger and shackle) are built, off (`FE_HUB_JOINS=1`): with them the
   rear rises more (42 mm), so the cause is the frame's and bed's own bending, not where the
   hub is held. N6, B2 (`b54r`), B3 (`bs16r`) on body nodes and Y1 (0.58-0.93, new since the
   bed became its own part) are not traced. The deck welds one rear door shut (noted in the
   report); a waiver by name is possible if a node's failure truly comes from that.
5. **Skin coverage on the Rogue and Taurus (C1, C9).** These come from the bodies, not the
   covers: too few body nodes on the outer surface behind the rear wheels and at the rear
   doors. Restricting the fill nodes to the outer surface changed nothing (they already sit
   there), so it needs member and mount nodes placed differently. Measured 2026-11-30
   (rulebook 12.af): body colliding nodes on a triangle 58, 46, 36, 44, 55 % (Camry, Yaris,
   Taurus, Rogue, Silverado; the census 88-97 %); structure nodes on the surface 69, 44, 34,
   42, 69, all already skin nodes; the skin's need on the placed structure 113, 95, 120, 105,
   92 units against its share of 33, 29, 33, 31, 31. The separate skin is under-provisioned,
   not spent twice: the gain has to come from structure nodes on the outer surface (members'
   outer walls) or a share above 0.2, which broke parking before (12.v).
6. **Glass** (done 2026-11-30; `fe-import.md` "Glass panes", `fe_import/glass.rs`,
   `blender_fe_visual_glass.py`). Every glazed opening is one smooth closed pane on the outer
   glass layer, visual only, bound to its opening's ring of nodes, with a deform group on the
   ring's beams at the generated cars' ratio (0.02): tempered panes drop and throw shards,
   the laminated windscreen stays and the page draws cracks. Left open: the cracked windscreen
   has not been looked at on the lab page (the native film cannot draw it); some small panes'
   rings have under the 12 beams the rule asks (Camry rear quarter lights 9, Yaris 5: too few
   nodes near the opening); the Camry's rear window breaks at 24 ms in a frontal crash on
   yielding roof beams, unchecked against real tests (it should improve with item 1).
7. **Paint at the wall** (done 2026-11-30, `fe/paintwall`, rulebook 12.ag). All five within
   70 mm at 60 ms: Camry 88 → 45 mm, Rogue 89 → 54, Yaris 33 → 36, Taurus 55, Silverado 40 → 42;
   rules failing unchanged on every model (the Camry none). The cause was the classification and
   placement, not the binding: trim joined only to a bumper beam (the Camry's foam absorber,
   4.42 kg; the Rogue's cover piece and foam, 2.22 kg) rode the beam's frame ahead of its nodes,
   and the beam's fill stood on its top and rear walls. Trim past the beam's outer wall now rides
   the end's cover (`FE_TRIM_FACE=0` as before); the front beam's fill stands on its front wall
   (`FE_BEAM_FRONT=0` as before, `=all` rear beams too: costs the Silverado C9). Open: the Camry's
   S11 restitution 0.18 → 0.25 with the foam's mass on the cover (crush and timing unchanged); the
   Yaris's and Silverado's time of maximum crush +9 / +5 ms (their beam groups hold their radiator
   supports); the Camry's beam end past its bolts (45 mm) has no node of its own (MIN_SEP); the
   V10 stretch on the Taurus (worst triangle 47 x) is still open.
8. **Energy created a step at a time; the parked features wait on the contact fix**
   (rulebook 12.ae, 2026-11-30, `fe/energy`). `energy_probe` now reports the energy
   synchronised over each step (the one that says energy was created) beside the crash
   metric's 4 ms value, and `fleet_accept.py s11` puts it in the table
   (`energy_step_j`, `energy_worst_step_j`, `metric_step_j`). Two mechanisms, neither the
   converter's to cure:
   - **The self-contact position step** moving a stiffly held skin node tens of mm in one
     step (its cap is first order; the ½Σk·δ² is not bounded): closures on face, Rogue hood
     `hd4r` (0.54 kg, 19 beams, Σk/m 8.7e6) 70 mm out of the front cover, +660 J; Yaris hood
     `hd6l` 64 mm, +22 J; and on the **defaults**: Yaris 15 J (a door's hinge node), Taurus
     22 J (front cover nodes), Silverado 8 J, in single steps the 4 ms samples read as 0.
     Only the Camry is clean in all four runs.
   - **The raycast wheels' anti-roll bar** switching on when a lifted rear wheel lands with
     its axle's travel 63 mm apart (½k_arΔl² ≈ 36 J at once; the drive pass applies the bar
     only with both wheels down): this is the light-lumps Camry's energy (21.6-24.7 J in every
     run, at 406-416 ms), not its masses or contact.
   N5's node-mass floor per part (`FE_NODE_FLOOR=n5`, built, off) moves the energy rather
   than removing it (Yaris 15 → 0, closures Rogue 660 → 20, default Rogue 0 → 131 J) and
   doubles the CG error: not adopted. Per-node stiffness holds the budget by construction;
   every node that gains energy is on the skin; no failing pair is in contact range at rest.
   **Closures on face, rigidifiers on covers, light lumps and the side frame stay off** until
   the contact's position step is fixed (and, for the light lumps, the anti-roll bar); the
   reproduction for that task is in 12.ae.
9. **Visual leftovers.** Cabin sheet metal reads as shards; lamps are missing where a deck
   has no named lamp parts (Camry headlamps, all Taurus lamps); the Rogue's rear door shows
   decimation facets.

## Decisions waiting on the owner

- **The body's skin nodes: decided 2026-11-30 (more nodes), built, and waiting on the solver.**
  `FE_SKIN_FIT=1` fits the fewest extra surface nodes that pass C1 and C9 (rulebook 12.ai): the
  Yaris then has no failed rule (8 nodes) and the Taurus only B3 (44). It is off by default
  because the wall crash then creates 260-350 J in one step on the Yaris and 141 J on the
  Taurus (the solver's self-contact position step, 12.ae). It turns on when that is fixed. The
  Rogue has no count that passes both C1 and C9's edge band, and the Silverado's coverage does
  not depend on the count: those two need other work.
- **The Taurus's B3: built, and waiting on the solver too.** `FE_SNAP_B3=1 FE_SKIN_UNHELD=1`
  clear its three flat nodes (rulebook 12.aj) and are off by default: the wall crash then
  creates 32-76 J in a step in every run (0-4 J without).
- **The decks' crash-rate factor** on steel strength (rule Y2, about 1.4 at crash speed) is off
  by default, following the generator. With it on the Camry's crush and timing land on the
  tests. Recommendation: turn it on for converted cars and put the rate into rule Y1's band.
- **Merging `claude/crash-reference-suite` to main.** #165 merged into it, not into main, and
  it has no pull request of its own. It changes the generated sedan's default crash character,
  which left sedan tests failing that are now listed in `engine/tests-expected-failures.txt`
  with their cause.
- **Whether converted cars may ever be shipped.** They are derivatives of models with no
  stated licence; the suggestion is to ask NHTSA and CCSA in writing. A converted Camry is
  about 117 MB, 106 MB of it the paint binding, which is stored uncompressed.

## Known faults outside this work

- **The solver's self-contact position step can create energy** on very light, stiffly held
  nodes (a 0.2 kg bumper node moved 11 cm in one step; +176 J in a single step). The crash
  report's 4 ms samples hide it. Evidence: `fe-import.md` and `energy_probe`. It needs a
  contact fix, which this work may not make. Measured on all five defaults and the parked
  features in rulebook 12.ae: it fires on nodes at their N5 floor too (hood nodes 0.55 kg).
- **The raycast wheels' anti-roll bar creates energy when a lifted wheel lands** (it switches
  on with the axle's travel apart, ½k_arΔl²; 21.6-24.7 J on the light-lumps Camry), and the
  crash metric's wheel sum counts a bar on a wheel hanging off the ground (+75-89 J in every
  default Silverado run a step at a time, no force behind it). Both are the solver's side
  (`explicit_drive`, `crash_reference::metrics::wheels`); rulebook 12.ae.
- **The generated sedan** fails `continuous_contact::continuous_ball_100` and three
  `sedan_parts_collide` tests since its default strength changed on the base branch; listed as
  expected failures with their measurements.
- **The SUV's fleets build slightly differently on Linux and macOS** (scenarios S02, S09):
  the digest test reads `crash_fleet_digests.linux.json` for those. Which calculation rounds
  differently is not found.

## Practical notes

- One conversion is 10-15 s; a visual mesh 2-4 minutes; S11 about 20 s a run.
- Several agents building at once in separate worktrees fill the disk: each `engine/target`
  is 1-5 GB. Sharing one target directory between worktrees of different branches made them
  overwrite each other's binaries; do not.
- Give each agent a short list. Long lists ran agents out of context mid-task more than once;
  the narrow briefs finished.
- Keep ownership of files disjoint between agents working at once, and merge their branches
  one at a time with the six test files run after each.
- CI: the host tests are split over six shards by measured times in
  `.github/scripts/host-test-shards.py`; add a line there when a test binary grows past about
  10 s.
