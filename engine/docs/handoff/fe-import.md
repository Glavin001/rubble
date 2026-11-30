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
| `claude/fe-import` | #165 | The converter as it stands. The Camry converts with zero failed rules. |
| `claude/fe-import-next` | #166 | Continuing work, stacked on #165. This file lives here. |

Work in flight when this was written, on local branches of one machine (not pushed; each
lands on `claude/fe-import-next` when its agent reports):

- `fe/next2`: the Taurus and Silverado rules (items 2 to 4 of "Open work" below).
- `fe/glass`: one smooth pane per glazed opening that shatters (item 6).
- `fe/cabin`: a measuring-only diagnosis of the cabin crumpling (item 1); it writes
  `engine/docs/fe-import-cabin.md`.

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

Measured 2026-11-29 on `claude/fe-import` (S11 at the model's own mass, one run; the limit
for paint in the wall is 70 mm, for parked drift 5 mm). `claude/fe-import-next` has moved on
from this (covers, hubs, the bed): its first full measurement is `fe/next2`'s item 1.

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
   not just the front. Measured: 20-40 % of cabin beams take a permanent set and the cabin
   absorbs 8-41 kJ; the real Camry's cabin is nearly intact. Part is the accepted 2 kHz
   softness (elastic flex and spring-back). The suspect part: rule Y5 (cabin's weakest section
   over the front's peak) was changed from "at least 2" to each model's own measured ratio,
   which came out at 1.21 (Camry) and 0.28-0.59 (the other four). That contradicts how cars
   are built, so the cabin-strength estimate is probably too low: it counts closed sections
   over 30 kN only, counts no closed door across a door opening, and treats floor, tunnel,
   roof and cross members as separate strips. `fe/cabin` is measuring this; act on its doc.
2. **Taurus cradle sag (P16, 2.72 mm against 2.5).** Cause known: the engine's bolted
   accessories (intake and exhaust manifolds, alternator mount, a mount support) are classified
   as body, so the engine's links land on light body nodes. Fix: a part bolted to a lump's
   solids and not welded to the body belongs to that lump (`classify_parts.rs`). With that
   done by a hint the sag is 1.70 mm, but N6 then fails: find why.
3. **Taurus's last strength station (Y1, 0.74 at z -2.48).** The missing steel is open
   sections (roof side rails at the C pillars, the rear floor's middle). `members::open_sections`
   exists behind `FE_OPEN_MEMBERS=1`, off, because the body's structure share is used up by
   hardware sites (31 units are mounts of nine light lumps). Rejected: seeding light lumps'
   mounts after the members (the Yaris seat frames then sag 5.3 mm). Item 2 frees some of
   those nodes: re-measure first.
4. **Silverado.** The bed is its own part (rule W8 and section 12.t) but has no count band
   of its own (`budget.rs`). The frame's rear rises when parked: the rear hub links land near
   the axle instead of at the leaf springs' hanger and shackle; put each hub's links at the FE
   joins (`wheels.rs`). N6, B2 (`b54r`), B3 (`bs16r`) on body nodes are not traced. The deck
   welds one rear door shut (noted in the report); a waiver by name is possible if a node's
   failure truly comes from that.
5. **Skin coverage on the Rogue and Taurus (C1, C9).** These come from the bodies, not the
   covers: too few body nodes on the outer surface behind the rear wheels and at the rear
   doors. Restricting the fill nodes to the outer surface changed nothing (they already sit
   there), so it needs member and mount nodes placed differently.
6. **Glass.** Windscreens look chopped up and never shatter. `fe/glass` is making one smooth
   pane per opening, visual only, with a deform group like the generated sedan's glass.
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
- **Merging `claude/crash-reference-suite` to main.** #165 targets it, not main. It changes
  the generated sedan's default crash character, which left sedan tests failing that are now
  listed in `engine/tests-expected-failures.txt` with their cause.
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
