# FE import: where the work stands and how to pick it up

Written 2026-11-29 for whoever continues the converter from public finite-element (LS-DYNA)
vehicle models to Rubble node-beam cars. Read this first, then `engine/docs/fe-import.md`
(how it works) and `engine/docs/fe-import-rules.md` (the rulebook; section 12 records every
measurement, decision and rejected attempt, newest entries last by letter: 12.s to 12.z).

## The goal

Convert any public FE crash model automatically into a Rubble car that follows the BeamNG-style
rulebook by construction, with painted solid panels bound to its nodes, and report its 56 km/h
wall crash against the real NHTSA tests. The acceptance set is five models: 2012 Camry,
2010 Yaris, 2001 Taurus, 2020 Rogue, 2007 Silverado.

Done means: all five convert with zero failed rules (the converter exits non-zero naming any
rule that fails), no paint more than 70 mm into the wall at 60 ms, and the Camry's crush,
timing and restitution reported against NHTSA 8545 and 7520.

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
| `claude/crash-reference-suite` | none yet | The base: the crash reference suite and the generated sedan's strength change. 476 commits ahead of main. |
| `claude/fe-import` | #165, merged 2026-11-30 into the base | The converter as it stood then. |
| `claude/fe-import-next` | #166, open, targets the base | Continuing work. This file lives here. |

Work in flight when this was last updated (2026-11-30), on a local branch of one machine (not
pushed; it lands on `claude/fe-import-next` when its agent reports):

- none: every agent's branch is merged. Start from "Open work" below.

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

Second, `claude/fe-import` as merged in #165, with its crash numbers (2026-11-29; S11 at the
model's own mass, one run; the limit for paint in the wall is 70 mm, for parked drift 5 mm):

| Model | Rules failing | Parked drift | Crush | Restitution | Paint in the wall at 60 ms |
|---|---|---|---|---|---|
| Camry | none | 2.3 mm | 0.68 m | 0.22 | 81 mm (bumper beam trim) |
| Yaris | B3, C1, C9 | 5.35 mm (a seat bracket lump) | 0.72 m | 0.27 | 29 mm |
| Taurus | C1, C9 (count and edge), Y1, P16 | 4.3 mm | 0.92 m | 0.15 | 48 mm |
| Rogue | B3, C1, C9 (count and edge) | 3.0 mm | 0.77 m | 0.23 | 84 mm (bumper beam) |
| Silverado | N6, B2, B3, C1 | 26.9 mm (frame rear) | 0.71 m | 0.15 | 50 mm |

No run creates energy as the crash report samples it (every 4 ms).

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
     a. **Boxed side frames** (rulebook section 1 "The side frame" and 12.ac). Built, OFF by
        default (`FE_SIDE_FRAME=1`): `members::side_frame` finds sill, pillars and roof rail
        from the body's steel and gives each member at least 8 cm deep two node rows with
        diagonals and gusseted joints. It does not meet its check on any model (doors removed
        within 2 x doors on: e.g. Camry 52 to 107 mm peak with it off, Taurus 53 to 403), for
        one reason: the node budget. The body count sits at the top of N2 (165 nodes); mounts,
        the members' 0.6 share and the skin's 0.2 leave about 13 fill nodes, and the side
        frame wants about 30 a side. Placed before the other members it starves the front
        (Yaris and Taurus crush 4-11 cm more); placed after, it gets no room. Next: free the
        room inside N2 (light lumps such as battery, A/C, heater riding as mass with no mount
        nodes of their own: 31 of the Taurus body's units go to nine such lumps' mounts),
        then turn it on if the check passes and no other row gets worse. The box car's
        pillars are 80 x 60 mm tubes on rigid bodies and are not found as side-frame members:
        `make_box_car.py` needs real welded pillars about 150 mm deep for a doors-removed test.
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
   there), so it needs member and mount nodes placed differently.
6. **Glass** (done 2026-11-30; `fe-import.md` "Glass panes", `fe_import/glass.rs`,
   `blender_fe_visual_glass.py`). Every glazed opening is one smooth closed pane on the outer
   glass layer, visual only, bound to its opening's ring of nodes, with a deform group on the
   ring's beams at the generated cars' ratio (0.02): tempered panes drop and throw shards,
   the laminated windscreen stays and the page draws cracks. Left open: the cracked windscreen
   has not been looked at on the lab page (the native film cannot draw it); some small panes'
   rings have under the 12 beams the rule asks (Camry rear quarter lights 9, Yaris 5: too few
   nodes near the opening); the Camry's rear window breaks at 24 ms in a frontal crash on
   yielding roof beams, unchecked against real tests (it should improve with item 1).
7. **Paint at the wall.** The Camry (81 mm) and Rogue (84 mm) are over 70 mm at the bumper
   beam and its trim: the collision skin sits behind the paint there. The binding's per-vertex
   rule (V10, `bind.rs`) fixed the large case (358 mm) but added stretch on the Taurus (worst
   triangle 47 x); that is open.
8. **Closure nodes on the outer panel** (`FE_PANEL_FACE=closures`) are built and off: turned
   on, the wall crash created energy on the Rogue (8.3 J) and Yaris (390 J). Diagnose with
   `energy_probe` (a step-by-step energy ledger) before turning it on.
9. **Visual leftovers.** Cabin sheet metal reads as shards; lamps are missing where a deck
   has no named lamp parts (Camry headlamps, all Taurus lamps); the Rogue's rear door shows
   decimation facets.

## Decisions waiting on the owner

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
  contact fix, which this work may not make.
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
