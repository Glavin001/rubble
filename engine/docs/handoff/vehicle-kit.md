# Vehicle kit: handoff (2026-12-03)

**2026-12-29 · A roof that stays a roof (on for the stock midsize).** The owner turned it on after seeing the four-car
film: the hint `sheet_shear` in `kit_car::hints`, 7 beams more (3,422) and 27 stronger, with the same nodes, mass and
drawing. `FE_SHEET_SHEAR=0` gives the car before it byte for byte, and `=1` turns the rule on for any other car.

The midsize's roof no longer crumples like foil in a crash that does not reach it. Its middle hung
on beams of 0.5 to 0.9 kN and slid on its own weight, and the windscreen's header had no beam from its corner to
its middle ([the rule](../fe-import-rules.md#experimental-hood-striker-and-lamp-housing)). How much more the drawn roof
of the stock car bends than as built, at the end (rad/m), and the same with the bonnet's two switches of the next
section, which stay off:

| | Stock | With the folding bonnet |
|---|---|---|
| Half head-on, 56 km/h | 14.6 → 5.9 | 14.7 → 5.5 |
| Wall, 56 km/h | 3.9 → 1.5 | 3.9 → 1.8 |
| Side pole, 32 km/h | 9.0 → 3.5 | 8.8 → 3.2 |
| First car of four, 80 km/h, at 0.5 s | 17.8 → 12.2 | 18.8 → 11.1 |
| Second car of four | 20.2 → 9.3 | |

At 80 km/h each the roofs of the first two cars are still rippled more than a real one. What is left there: the struck
side's rail kinks and racks the roof (8 % along a diagonal), and the drawn sheet makes many short waves of it.

`front_check.py`, 8 runs a crash, stock before and after: only the continuous offset crash fails, on the wall's depth as
before (7 of 8, then 6), no crash gains energy, and at the side pole the cabin gives 275 mm (300). What continuous contact
takes, at the median: wall 20 → 26 kJ, offset 39 → 30 kJ, both within the spread of the runs (13 to 53). One offset run of
eight took 76 kJ, as one did with the folding bonnet; the cause is not known. Next to test: that run by itself.

Every Kit test, those that are ignored too, ends as it did without the rule but one: `whole_car_mirror_scrape` asked for
0.40 m between the tip of a torn-off mirror and the door at 0.4 s, and got 0.35. The mirror was free: from its last
fastening on it fell at 9.4 m/s², 1.26 m off at 0.8 s. It tumbled, and its tip swung past the door. The bar did not tell
a loose mirror from a held one either, whose tip is 0.41 m off. The test now takes the housing's middle: 0.4 s after a
release over twice as far as built (4.4 times at least), and within 1.25 times while a mount holds.

**2026-12-28 · A bonnet that folds (trial, off by default).** `FE_CLOSURE_SECTION=1
FE_LOCAL_HOOD_LATCH=1` makes the midsize's bonnet fold along one line across it in place of
being pressed shorter all over. Measured over 8 wall crashes at 54.5 to 58 km/h: it keeps 0.93 of its
length (0.91), the nose gives 0.48 m (0.46), the car comes back at 3.73 m/s (3.80). `front_check.py`
fails where the stock car does (the continuous half wall, 6 of 8; the stock car 7) and nowhere else, and
no crash gains energy. Without the switches the export is byte for byte the stock one.
Tried and dropped: `FE_HOOD_BUCKLE=1 FE_HOOD_WEB=1` on top (2.3 kJ in the lone push, 2.1 without), and
weakening the one pair of sheet beams across the fold line (1.95). Next to test, in place of the layout: a sheet
loses its strength once it is bent, and a beam does not. What it
looks like and what is left: [creases and tears](../deformable-vehicles.md#creases-and-tears-engine-drape-a-trial-that-no-page-uses-yet).

**2026-12-19 · Product baseline.** Use [stock kit_midsize](../integration-baselines.md) for demos, acceptance and benchmarks. Keep the optional NHTSA variants below separate. Record all overrides with their results.

**2026-12-19 · Front lamp openings.** The stock midsize front cover now uses
the existing through-cut around each headlamp. A continuous panel behind the
lamp could fold over the lens during the V8 opening. The stock drawing test
checks both projector pairs and the closed rims. Replay identical poses and
look from both sides at 36 ms. Occlusion after further crush is still possible.
The change affects the GLB and packed weights only.

**2026-12-15 · Hood and grille controls for the midsize offset pair.**
The optional `FE_HOOD_LOCAL_FOLD=1` keeps each resolved hinge on the plate
nearest its authored point. `FE_HOOD_LATCH_TRAVEL=1` with
`FE_LOCAL_HOOD_LATCH=1` limits the four striker links using one bracket
length and a frame-grade elongation proxy. Neither is a measured release
load. The lateral pull checks the retention topology. In the paired offset
screen a hood can buckle while its latch and hinges remain connected.

`FE_GRILLE_CONTACT=1` with `FE_COVER_SITE=front` fills the upper centre
cover strip on existing edges before routing sheet failure. It leaves
the shoulders by the lamps unresolved. Use the grille probe, tear-path
test and paired controls in the crash validation skill. This addition
changes contact and can change which links follow a tearing edge.

With the optional `FE_COVER_TEAR=1`, use `FE_COVER_PATCH_RELEASE=1`
to stop a virtual brace riding a perimeter strip after loss of its last
face splits the cover into two patches with no shared node. Only braces
spanning the patches qualify. The original strip, clip and lamp ratings
stay unchanged. The native three-trigger limit remains. If the additional
triggers cannot all fit, the brace keeps its original route. This tests
one-edge cuts only. Replacing existing triggers in a broader trial caused
a distributed pull to release the opposite clip and was rejected. Run
`kit_cover` with the same switches to check both lamp shoulders after import.

The opt-in `FE_COVER_BACKING=1` experiment requires `FE_COVER_RELEASE=1`.
The nearest carrier at the inner grip sits just 80 mm away. B10 excludes
that span and the one remaining link initially compresses when the grip
pulls away from its seat. The experiment restores tension along that axis
by sharing the same site with a second station of the existing carrier
triangle. At this station, projecting the spring onto the grip-to-seat
axis with the carrier held fixed gives 0.68 kN/m on the original export
and 58 kN/m on the isolated two-link trial. The generator fit can further
limit stiffness. The regenerated trial with the lamp tip fit gave 54.8
kN/m along this axis, 94.4 kN/m in the stiffest direction. In a matched
2 kHz Chrome budget, inspect `cars[1].coverClips` from `offset_loads.py`
and compare rotation and extension before the first recorded link failure
against `KIT_COVER_LOADS=1` on the paired CPU launch. This models local
restraint. It does not establish the real release load or prove which
clip failed in the reference film.
Check both sides with `kit_cover` and `kit_bumper_sites` on the final
export, since moving the carrier can change the selected supports.

With `FE_LAMP_TIP=1`, fitting the lamp after assigning cover tab strokes
changed the two inner ties from the intended 20.46 mm to 15.86 and 24.27 mm.
The fit now rescales each affected tensile mount's fractional extension
to preserve its travel in metres. Discard earlier combined captures for
calibration. In a corrected trial using the layered hood, patch release
and backed grips, both single inner pulls at 2 m in 100 ms released the
clip and neighbouring lamp tie at the same 0.5 ms step (14 ms). This
failed two of 34 controls. Both distributed pulls passed. Increasing
duration to 200 ms resolved the two events nine steps apart on each side.
The same 100 ms pull with the original lamp geometry and the backed grips
resolved the tie at 13.5 ms and the clip at 14.5 ms. Keep the two options
separate pending calibration. Changing a strength to force a visible delay
would mask the sensitivity to fixture speed and grip placement.

Check `hood-stops.json` from `hood_hardware.py` against the matching
`KIT_HOOD_LOADS=1` output from `rail_setback`. On the struck car the
compression stops `hds0l-b7c` and `hds2l-b7c` run nearly horizontally
at rest. When the lip folds below the post they push down. In a paired
CPU trial, selecting more vertical hood supports eliminated those
downward loads but did not consistently
increase mid-hood lift on both cars. The rule was dropped. Compare
the post, rail, and latch motion before changing material strength.
Keep the current trials opt-in pending wall, powered withdrawal and
matched WebGPU controls.

**2026-12-14 · [Inspect a generated assembly](../vehicle-kit.md#inspect-a-generated-assembly).**
The optional audit retains the actual reduction decisions from the same build as
the exported car. Use it to trace ownership, mirrored mounts and visual carrier
disagreements before opening a crash film. A fresh audited midsize export and the
existing local build matched byte for byte across the vehicle manifest. The review
found shared release signals at both ends of the vehicle. Test one-sided loading
and whether the surviving hardware retains the cover, with a frontal control.
No solver, rig or rendering defaults changed. BeamNG sets a baseline for feasible
real-time behaviour. Physical tests guide where to go beyond it.

For the next worker on the vehicle kit. Read this, then `docs/vehicle-kit.md` (what a kit car
models), `docs/vehicle-part-table.md` (the reference ranges) and
`docs/generated-vehicles-lessons.md` section 30.13 (the measurements behind every statement
here). Branch: `claude/bold-snyder-bafa1d`, pushed. No pull request is open.

## The goal, in the owner's words (restated 2026-12-03)

"Our goal is to make vehicles that crash realistically, visually and physically, and to have a
vehicle kit as the foundation for enabling us to very efficiently and quickly develop these
vehicles so that you can use code to produce a vehicle model. That vehicle model will have
everything needed for the visuals and the node beams and all the material appropriate
strengths, etc. So it's visually and physically accurate following all the rules and best
practices. And you get that for free so that if someone tries to make a new vehicle, ideally
it's helping them guide towards the ideal state. So the goal is that if anyone wants to build
a vehicle like BeamNG, but for Rubble, we should be the most efficient and realistic /
high-quality / accurate way to do it programmatically."

What follows from it:

- **The kit is the product.** A vehicle written with it gets, from one definition: the drawn
  mesh, the collision skin, nodes, beams, strengths from real sections and materials, and
  fastening, with the rules applied without the writer asking, and a check that says what is
  still wrong and where.
- **The flagship is the Vehicle Kit midsize sedan.** Keep the earlier procedural and hand-authored cars for explicit historical comparisons.
- **Realism is judged against the reference cars** (the converted government cars and the
  ETK): by generator rules only, parts fastened and deforming as theirs do, the front
  crumpling and the cabin holding up to 80 km/h into a wall, offset block and side pole;
  crash contours by part, seam gaps, the connection census, crash-reference numbers and
  filmed frames; pitch, door-opening change, seam opening and fastening counts inside the
  references' range, no energy created. Explicit 2 kHz solver only.
- The twin (a reference car recreated in kit code) is the proof that the kit can do this: it
  has one right answer for every number and every shape.

## The score and the bar (owner asked for a fair, unambiguous one, 2026-12-04)

"N of 67 inside the references' range" is not a target: the reference cars fail it
themselves. Each reference against a range built from the other four passes 44, 37, 34, 47
and 26 of 60 rows, so "every row inside" is unattainable, and a row can pass while the twin
is far from its own reference (the range is wide). It also compared gauges at different
places on the two cars. Replaced by `tools/vehicle-kit/twin_score.py`
(`TWIN_DIRS REF_DIR OTHER_REF_DIRS...`), with the bars fixed here before further tuning:

- **The number to make smaller: the distance.** Per crash and measure (six crashes, ten
  measures): |twin median over its meshes - its own reference| divided by the widest spread
  of the five reference cars on that row (at least 2 g, 20 mm crush, 1°, 10 mm, 1
  fastening); a gap inside the twin's own spread across its meshes counts 0. Mean over rows;
  lower is better, 0 is equal. It is continuous, so a real gain shows and nothing flips at a
  margin.
- **The bar: nearer to its reference than any other real car, on every crash.** For each
  crash, the twin's distance must be below the nearest other reference car's distance to
  the same reference, measured the same way. Reachable for a twin, not for a different car.
  The overall mean against the nearest car is printed too (a milestone, not the bar: a good
  frontal crash can hide a bad pole).
- **Hard rules, never averaged:** energy created at most 0.1 % on every crash and mesh;
  gauges at the reference's places (`twin_gauges.py`, the 4-argument form for a converted
  car; say which gauges a number used).
- **Sanity, not the target:** rows inside the five cars' range at least the best
  reference's own leave-one-out count (47 of 60). The fastening count is not a row
  (sources count break groups differently).
- **Pictures still decide** what is adopted; the score says whether it is closer.

Starting point (`jrr`, four meshes, matched gauges): distance 0.409 against the nearest
other car's 0.428 overall, but the bar fails on five of six crashes (56 wall 0.54 / 0.28,
64 offset 0.33 / 0.27, 32 pole 0.61 / 0.39, 80 wall 0.41 / 0.28, 80 offset 0.32 / 0.27;
80 pole passes 0.25 / 0.34). Worst rows: 56 wall roof drop (2.3 widths too much), 32 pole
pitch (2.0 too much) and roof (1.7), 80 wall roof (1.6), 32 pole driver's door (1.3 too
little). With the twin's own gauges the distance read 0.352: unmatched gauges hid the
wall's roof drop. 50 of 60 rows inside the range (sanity passes); no energy created.

## The design requirement the kit does not meet yet (owner, 2026-12-03)

"It should be compositional and be able to make arbitrary shape and flexible because we want
to support essentially all kinds of vehicles and even things that are not vehicles, but right
now our focus is vehicles. So it shouldn't be that we take some generic sedan and then tweak
its parameters. It should be that we have something that could be parameterized, but it is
still functional code that can be changed and influenced to recreate any chosen vehicle
accurately."

Where the kit as committed falls short of that, each a thing to change:

- **A vehicle names a base design** (`Vehicle::design`, `params`): its outer surface,
  closures, mechanical parts and layout all come from one of the registry's designs, and the
  kit's parts are swapped into it (`PartOut::replaces`). A kit vehicle must instead be a
  whole: its own layout and every part, with no design underneath.
- **Parts read the design's sheets** (`Ctx::base`): a rail follows the design's rail line, a
  cowl the design's cowl box, the roof rail the design's roof edge. A part must take its
  geometry as its own input (a centre line and sections; boundary and section curves), from
  the vehicle's source or from a fitter.
- **`Resheet`** (the design's sheet at another gauge) is a stopgap and goes with the base.
- **Parts cannot see each other**: `Ctx` holds design sheets only, so a part that meets
  another kit part is handed a copy of that part's parameters, and a join to a kit sheet
  fails at build if that part is absent. Composition needs parts that refer to each other
  (named points and edges a neighbour can attach to) and joins resolved after all parts are
  built.
- **The part types are sedan nouns** (`FrontRail`, `Cowl`, `StrutTower`). Keep them as a
  thin vocabulary over general primitives that can make any shape: a closed or open section
  swept along a path with a section that may change along it; a panel from boundary and
  section curves; a solid block with mass; a join by kind and place. A truck frame, a
  motorcycle tube or a crane boom is then the same primitives under other names.
- **The layout is the sedan's** (`structure::Lines`): hard points must be the vehicle's own
  named points, not a fixed struct of one body style.
- **Left and right**: `both_sides` only renames an `_l` suffix.
- **Materials**: no grade between about 380 and 1000 MPa yield, which a B-pillar needs.

What to keep: one definition giving drawn mesh, collision skin, nodes, beams and strengths;
the back end (neutral summary, reduction, strength from the steel between nodes); the
measuring tools; the reference part table; the rules below.

## Where it stands

**The goal is not met.** Three cars exist:

| Car | What it is | Crash rows passed against the mid-size reference |
|---|---|---|
| `sedan` | the shipped zone-table sedan, unchanged | (not on this table) |
| `sedan_kit` | the sedan design with six kit parts in place of its own members (front rails, upper rails, rear cross member, rear wheel houses, lock pillars, rear rails) | 54 of 87 |
| `twin_midsize` | see below | 32 of 87 (42 before the last merge: see "Last merge") |

`sedan_kit`'s summary hash is `54c27f460e47`. It is the regression anchor: a change that is
not meant to alter it must leave that hash as it is. The plain `sedan` summary must stay byte
for byte equal to the one kept in `out/kit/anchor/sedan`.

### What `twin_midsize` is today, and why the owner rejected it

It is **the old sedan design stretched to a reference car's published dimensions**, with its
body steel replaced part by part: about ten parts drawn by the kit, the rest the design's own
sheets given the reference's gauge and grade (`Resheet`). Its outer surface, closures and
mechanical parts are all the old design's. It does not look like the reference, and no check
compares shape: `twin_parts.py` compares mass, gauge, yield, bounding extent and section
force, so a part can pass every row and be a different shape.

The owner's verdict (2026-12-03): **this is wrong.** The twin was asked for as a recreation of
the reference car whose volumes and shapes can be checked part by part, and that looks the
same (simplified parts are fine; missing or differently shaped ones are not).

## The plan the owner was given (not started)

The twin is built from the reference, with nothing taken from the old sedan.

1. **Layout measured from the reference.** A tool reads the reference's summary and extracts
   the hard points: axles, sill line, belt line, roof line, pillar positions, screen base and
   top, firewall, door cut lines, wheel arches. The twin stands on that, not on the design's
   `Lines`.
2. **A fitter, not hand values.** For each reference part the tool extracts what the kit part
   takes: for a member its centre line and the section's width and height along it, gauge and
   grade; for a panel its boundary curves and a grid of section curves. The kit part is built
   from those. Simplification (one closed section for a three-sheet pillar, a smooth panel
   without small stampings) is allowed; position and shape come from the reference.
3. **A shape check per part, before any crash**: distance from the twin's surface to the
   reference's (median and 95th percentile), beside the rows `twin_parts.py` has. Overlay
   drawings (side, top, cross sections, twin over reference) are looked at for every group.
   Neither `shape.py` nor the overlay drawing exists yet.
4. **A gate: no sheet from the old design.** The table prints how many of the twin's sheets
   still come from the design (today: most). It is not a twin until that is zero.
5. Crashes and filmed frames against the reference.
6. Rubble's own sedan last: the same parts on our own layout and styling, each parameter
   inside the references' range. Then the other seven registry designs.

**Open question left with the owner:** fitted values are derived from a reference model, so
by the standing rule they would live in a local, gitignored file (committed: part types, the
fitter, the checks), and the twin could then be built only where the reference data is. The
owner was asked whether to commit them instead and has not answered. Until they do, keep them
local.

The first thing to show the owner: a picture of the twin at rest over the reference, with
per-part distances. Not a crash.

## What is committed and usable

Code, `crates/engine-vehiclegen/src/kit/`:

- `part.rs`: `PartDef`, `PartOut`, `Sheet`, `Ctx { layout, base }`, `Resheet`. `base` is the
  design's body-in-white sheets only: closures, bumper beams and mechanical parts are not in
  it, and it is not updated by earlier kit parts.
- The catalog's parts (see "Last merge" for the files) and `vehicles.rs` (`sedan_kit`,
  `twin_midsize`).
- Back end: `gen2::fe_summary` writes the neutral summary; `fe_summary_kit::stage` puts the
  kit's parts in the place of the design's.

Tools, `tools/vehicle-kit/` (standard library Python, run with `python3 -I`):

| Tool | Use |
|---|---|
| `twin_parts.py TWIN_SUMMARY REF_SUMMARY [--out DIR] [--group NAME]` | each catalog part against the reference's own, worst first; seconds |
| `steel_table.py SUBJECT=DIR REF=DIR ...` | body steel by group, zone, station, height |
| `load_path.py NAME=DIR ...` | force a section can carry, along the car |
| `part_need.py`, `part_seen.py` | which parts carry load; which can be seen |
| `part_table.py`, `part_classify.py` | the reference part table and the classifier behind all of the above |
| `car.sh NAME ref=DIR` | reduce and crash, cached by summary hash under `out/kit/NAME/<hash>/`; one run per NAME at a time (shared temporary folder). `CRASHES="S11:56 S01:64 S13:32 S11:80 S13:56"` |
| `car_table.py`, `runs.py` | the crash table `car.sh` prints |
| `sheets.sh NAME [PREV] [REF]` | stills of each crash: previous, new, reference side by side |

Not built, though the approved plan names them: `shape.py`, `twin.sh`, `review.sh`,
`floors.sh` (noise floors; every crash bar is provisional until then), `part.sh`, `body.sh`,
the typed `Rules` in place of the `GEN_FE_*` switches, `twin_compact_exec`.

## What was learned (do not redo)

- **Strength comes from closed sections.** A beam's strength is cut at 1/4, 1/2 and 3/4 of
  its chord and the weakest governs; a closed cell counts by its crush force, a flat sheet for
  about a tenth of that (`fe_import/strength.rs`). Load must be carried by a closed section
  that spans the node pair. A turret and a flat apron added almost nothing; a box section
  along the car did.
- **The node budget is zero-sum.** About 132 structure nodes; sites (hinges, latches, mounts)
  first, then member seeds by strength rank. Making one member stronger takes nodes from
  another. Two attempts to steer placement (a "primary members" list; extending the upper
  rail into the pillar) each starved the sill or the roof and were removed. Placement order is
  not a lever.
- **The old design's faults mask correct parts**: a short strut tower, a flat inner panel, a
  roof rail whose own piece sits well inboard, a hinge pillar a few centimetres long at its
  foot, a cowl that stops short. A correct part added to it can lower the crash score (the
  box tower raised the upper load path and lowered the score by starving the sill). This is
  why patching the design was stopped.
- **The stretched twin's crashes**: its nodes fall where the reference's do, and through the
  cabin body and doors carry about what the reference's do. The gap is just in front of the
  door, where it carries a small part of the reference's force, most of all in the upper
  body. In pictures it folds at the cowl at 80 km/h and its rear lifts; the hood's rear edge
  pops up at 56 km/h; the trunk lid and rear bumper come loose in the offset crash.
- **Process faults to avoid**: chasing a row a few millimetres from a bar; adopting a part on
  numbers without looking at pictures (owner's rule: pictures are always inspected, old
  against new against reference); assuming a duration without timing it.

## Rules that bind this work

- No hand tuning: a value comes from the part table, a fitter or a stated physical source.
- Converted-car and BeamNG data stay local: nothing derived from them is committed beyond
  ranges and aggregates; per-car numbers, tables and pictures only under `out/` (gitignored).
  Committed code, comments, docs and commit messages name no maker or car.
- Contact never stands in for metal; no energy created; explicit 2 kHz only.
- Main's behaviour does not change on merge; the shipped sedan stays shipped.
- Tests and builds never read `inspiration/`.
- `python3 tools/build-time/check.py` must pass (files at most 1000 lines, functions 200).
- Kit tests: `cargo test --offline --release -p engine-vehiclegen kit`.

## How to run

```sh
cd engine
cargo build --offline --release -p engine-softbody-lab --example gen_summary --example fe_convert --example crash_ref --example fe_bind_check
# a summary (seconds), then the part table against a reference summary
python3 -I tools/vehicle-kit/twin_parts.py out/kit/twin_midsize/<hash>/summary REF_SUMMARY --out out/kit/twin_midsize
# reduce and crash (about 1.5 min a car; cached)
CRASHES="S11:56 S01:64 S13:32 S11:80 S13:56" sh tools/vehicle-kit/car.sh twin_midsize ref=REF_REDUCED_DIR
sh tools/vehicle-kit/sheets.sh twin_midsize out/kit/sedan_kit/54c27f460e47/stills REF_STILLS_DIR
```

Where the reference summaries, reduced cars, crash caches and stills are on the owner's
machine, with every per-car number: `out/kit/HANDOFF-local.md` in the worktree this was
written in (not committed).

## Last merge (2026-12-03): three part groups, and a worse crash

Three workers took the stretched twin's front, cabin and rear rows of `twin_parts.py` in
parallel, without crashing anything. Merged, the kit tests and `check.py` pass, `sedan_kit`
is still `54c27f460e47` and `sedan` still equals its anchor.

| | before | after |
|---|---|---|
| Part rows passing | 189 of 331 | 236 of 328 |
| Group mass: front, cabin, rear | fail, fail, pass | pass, pass, fail (+13 %, the rear bumper beam) |
| Sums passing | 6 of 11 | 6 of 11 |
| **Crash rows passing** | **42 of 87** | **32 of 87** |

**The parts moved toward the reference's numbers and the crashes got worse.** No energy is
created and the cabin's velocity curve passes in the wall and offset crashes, but the roof
now drops by more than 200 mm in every crash and the door openings change by 200 to 300 mm
in the wall crashes.

It was then attributed, by crashing the twin with each group's new parts alone (each
worker's branch, same five crashes):

| Twin with only this group's new parts | Crash rows | Roof drop, peak |
|---|---|---|
| none (before the merge) | 42 of 87 | |
| front | **45 of 87** | about 1 mm in the wall crashes |
| rear | 40 of 87 | 1 to 8 mm |
| cabin | **31 of 87** | 120 to 460 mm in every crash |
| all three | 32 of 87 | 160 to 360 mm |

**The cabin group's parts cause the roof drop; the front group's parts help.** My first
guess (a front now too strong for the cabin) was wrong: the front alone is the best twin so
far. What in the cabin group does it was not found. It replaced the sill, hinge pillar,
A-pillar, B-pillar, body side outer, floor pan, tunnel and heel kick at once; the door
frames parting from the roof in the stills point at the roof's side (A-pillar, B-pillar,
roof rail and their joins, and the body side outer drawn over them). Known open items there:
the B-pillar's section force is under half the reference's and there is no grade for it,
its foot flare and the A-pillar's lap into the hinge pillar are not built, and the hinge
pillar's weld to the firewall and cowl spans a 9 cm gap. Next step for whoever picks it up:
add the cabin parts to the front-only twin one at a time (seconds each to reduce and crash)
and find the one that opens the roof. The runs are `out/kit/try/only_{front,cabin,rear}`
(local).

In the stills of the all-three merge (wall at 56 km/h, offset at 64; side and front-left
views beside the previous twin and the reference): the front crushes less than before and
much less than the reference's (the front group's stiffer rail), the doors' window frames
part from the roof along the whole side, the rear door opens a wide gap at the quarter, and
the roof line kinks above the B-pillar (the cabin group's). The reference's cabin and door
lines stay closed while its front folds back to the wheel.

The larger point: this is a second, direct measurement that **passing part rows on the old design's layout does not buy crash behaviour**, which
is the case for the rebuild above rather than for more rows.

What each group added (all only in `twin_parts()`; `sedan_kit` uses none of it):

- **Front** (`kit/front.rs`, `kit/front/{root,upper,cross}.rs`, `kit/tower.rs`): `FrontRail`
  in a level form that runs to the bumper beam with its root split off; `RailRoot` (the
  kick-down, the member under the floor, two torque boxes); `Shotgun` (the upper rail as a
  channel on the hinge pillar's line, swept down to the rail); `RadiatorSupport`; `Firewall`;
  `Cowl` open at the front and reaching the upper rails; `StrutTower` widened to them.
  Not checked: the upper rail against the fender skin, the low cross member against the
  bumper cover. A torque box ahead of the sill's end came 18 mm from the tyre and sits beside
  the sill instead.
- **Cabin** (`kit/cabin.rs`, `cabin_side.rs`, `cabin_floor.rs`, `greenhouse.rs`):
  `HingePillar` (one closed box from the sill to the screen's lower corner, grown forward
  from the door line), `Sill`, `APillar`, `BPillar`, `BodySideOuter`, `FloorPan`, `Tunnel`,
  `HeelKick`, `FloorLongitudinal`. Planned and not built: the B-pillar's foot flare, the
  A-pillar's lap into the hinge pillar, seat cross members as hats, the headers.
- **Rear** (`kit/rear_body.rs`, `kit/rear.rs`): `CPillarLower` (in the place of
  `LockPillar`), `ParcelShelf` (deck and the folding seat back's frame, no bulkhead),
  `RearPanel`, `TrunkSide`; `RearRail::tail_deep`, `RearCrossMember::reach`,
  `RearWheelHouse::sill_leg` with the old behaviour as default.

Rows still failing, by cause (the per-part list is `twin_parts.md`, local):

- the old design's styling and layout: dash and screen stand further back than the
  reference's, the roof is shorter, the heel kick further back, the tail boxier, the strut
  mount and hood line elsewhere. No kit value fixes these; the rebuild does;
- nested sheets drawn as one section at a by-area gauge (rail root, cowl, B-pillar): section
  force under the reference's;
- untouched: headers, roof bows, roof panel, roof rail, subframe, bumper beams, closures
  (front door and hood sums fail), and about 200 kg of body steel the reference has in small
  parts the catalog does not name.

## Started since the handoff was written (2026-12-03, later)

- **The compositional core exists**: `kit::asm` (assembly, pieces, fastenings placed where
  pieces touch, the body checked as one welded whole) and `kit::prim` (sweep with a
  changing section, grid panel, blocks). `kit::wholes::kit_frame` (a ladder-frame cart)
  goes through the back end with no design under it. See `docs/vehicle-kit.md`, "The
  compositional core".
- **`kit_fit`** builds an assembly from a fit file; the fitter and the shape check landed
  (merged from `kit-fit`). See "The fit-built twin" below.

### The fit-built twin (2026-12-03, evening)

The twin is now built by tool, not by hand: `fit.py` fits every reference part (member,
panel, or panels: one panel per face of a bent part), `fit_lumps.py` fits the lumps, the
riding mass and the running gear, and `kit_fit` (`kit/fitted.rs`) assembles them with the
kit's rules (welds where pieces touch, closures hung by their own edges, blocks bolted at
their measured mounts). Nothing comes from the old generated sedan. Run (from `engine/`):

    python3 -I tools/vehicle-kit/fit.py REF_SUMMARY out/kit/fit/midsize/fit_panels.json
    python3 -I tools/vehicle-kit/fit_lumps.py REF_SUMMARY out/kit/fit/lumps.json
    # params: {"fit": ".../fit_panels.json", "lumps": ".../lumps.json"}
    PARAMS=$PWD/out/kit/fit/twin2_params.json sh tools/vehicle-kit/car.sh kit_fit REF=MODS_DIR
    python3 -I tools/vehicle-kit/shape.py out/kit/kit_fit/latest/summary REF_SUMMARY --out DIR

Where it stands against its reference (differences only):
- at rest: mass within 0.1 %, centre of mass 16 mm low and 3 mm rearward (bar 20), inertia
  0.94/0.94/0.97 (bar 5 %: just outside, from blocks clamped inside their extent); body
  steel by group, zone, station and height all within 10 %; shape 79 of 100 parts inside
  the bars (failing: rear door inner, rear wheel house and quarter, roof rail line, cowl
  sides, radiator support); same node count as the reduced reference (419).
- crashes (wall 56, offset 64, pole 32): 31 of 51 rows. The cabin's share of the work and
  the doors' opening in the wall crash are inside the bars.

What each fix found (keep these):
- Null shells carry mass (an engine's contact surface): counted with their group.
- Riding mass placed on one body piece moved to that piece's middle: it is a light box at
  its own mass centre.
- A rigid block sized to its group's extent reaches the furthest light part (a coolant
  line): the wall met a metre-long rigid 268 kg box at 16 ms (whole-car 106 g against the
  reference's 62 g at 34 ms). Blocks are the uniform box with the group's own second
  moments.
- A closure's pieces are welded pair by pair where they touch; with "first piece found"
  the door skins hung on the intrusion beams only.
- The reduction carries plastic as mass on the nodes round it whatever its fastenings.

### Noise floor, subframe and exhaust (2026-12-03, night)

`floors.sh SUMMARY OUT 0 3 6 9` reduces one summary four times with a few more body skin
nodes (`FE_BODY_SKIN_EXTRA`) and crashes each; `car_table.py --spread` prints each measure's
spread. (`fe_convert --nodes` does not move the mesh: the budget is per part.) Measured:
- The reference is robust to its mesh: most rows move by about a millimetre or a g; the
  largest spreads are the pole's cabin width (64 mm) and a door opening (13 mm).
- The twin was not: the same shift flipped its roof drop between 1 and 77 mm in the wall
  crash, the offset pulse between 42 and 70 g. A twin row is judged against the spread of
  both cars, and a row the twin's own mesh flips is a finding (an unstable structure), not
  noise to average.

Fixes (each committed with its numbers):
- The front subframe was fitted as welded body members: it took 11 body nodes 0.2 m off
  the ground (the reference reduction has 4 there) and its strength joined the floor's.
  It is a bolted block now, like the rear one (`fit.py` AS_BLOCK, `fit_lumps.py`). The wall
  pulse went from 38 to 54 g (reference 63) and the time to stop inside its bar; the
  crush, pulse and wheelbase rows no longer move with the mesh.
- Blocks fastened to each other become one rigid group in the reduction (powertrain,
  exhaust and both subframes made one 3.4 m lump and a 165 g pulse): a block is mounted on
  another (`on_blocks`) only when nothing of it is on the body (the steering rack).
- The exhaust was a rigid block 3.5 m long under the floor (a pipe's mass spread is its
  length): it rides now, as the reference's reduction carries it.

Open, in order:
1. The roof: the roof-height row is two-state with the mesh (2 to 20 mm or 66 to 128 mm in
   a frontal; the gauge's top node is a roof skin node, at z -1.34 or -1.68 depending on the
   mesh), and the films show the roof and header folding in the pole. Across the car at the
   B-pillar bows (z -1.5 to -1.8) the reference's beams carry 173 kN, the twin's 53 to 74:
   its roof nodes sit between the bows, joined by diagonals, and the reduction adds chords
   only along members that run fore and aft. Being tried: `cross_member_pitch` (named
   points along every member that runs across the car, so nodes lie on the bows).
2. The pole: the car bends round the pole (wheelbase loss 144 to 180 mm against 49; cabin
   width 367 to 400 against 262). The cabin floor's middle has 12 nodes against 17 and its
   cross members carry 0.6 of the reference's strength across the car (same cause as 1).
3. The front structure does 55 % of the wall crash's work against 72 % and the offset crash
   crushes 585 mm against 710: the lumps and their mounts take 35 % (reference 12 %).
4. Visual: the drawn skin tears apart at seams and throws spikes where the roof folds. The
   paint is grey on purpose (`fe_summary_asm::write_visual`): not a bug.
5. Shape: the remaining 21 parts (multi-sheet pillars as one outline; rear door inner).

### Doors, riding mass, walls and the body's bending (2026-12-03, morning)

What the door openings and the roof drop turned out to be (each fix committed with its
floors; local tools in `out/kit/fit/`: `hinge.py` plastic bending capacity of the reduced
body at every station, `plane.py` and `section.py` the summary's steel cut at a station by
part, `roofcmp.py` the roof's beams):
- Door windows were bonded to the pillars and roof rail they touch, strapping each door to
  the ring across its shut line. The measured car holds them on the door's window rails: a
  door's window is the door's now (`fitted::role`, `closure_of`).
- Riding mass went to body pieces only, so a door's trim hung on the pillars and sill round
  it (45 kg on the door ring). It now goes to the one metal piece nearest its mass centre,
  closures included, all four corners to that piece. Wall-crash door opening 122-138 mm to
  50-63 (measured 42-56).
- The roof drop is not the roof: after the wall crash the twin's whole body is bent like a
  banana (outlines, `crash_outlines` + `side.py`), and the gauge's top node sits on the
  panel ahead of the bow. The body's plastic bending capacity through the cabin was 65 to
  80 % of the measured car's with the same axial strength: its steel sits too near the
  neutral axis. Two causes found in the cuts:
  - one gauge per fitted part moved steel from where members are thick to where they are
    thin: members are now runs of the fit's measured wall (`kit::wall_runs`). Wall-crash
    wheelbase loss now inside the measured range; failing rows 30 to 27.
  - the hinge pillar (a foot along the sill and two upright walls) was swept fore and aft
    along its sheets' spread and lost its upright wall: `fit.py` `BY_LONGEST` pieces its
    sheets by the axis each runs along most. The section at the A-pillar foot now matches.
- The measured car's cross-car beam (the tubes behind the dash, bolted between the A- and
  hinge pillars, legs to the tunnel, the steering column hung on it: 15 kg of steel) was
  filed as interior and rode as mass. It is the catalog part `cross_car_beam` now, fitted
  like the rest; the steering column becomes a block on it. (Welded as body for now; it is
  bolted in the measured car.)
- Joint hard points (`member_joints`) cost 32 of the body's 132 structure nodes and leave a
  roof rail 2 member nodes against the measured car's 10; without them the cabin's bending
  capacity matches but the doors open twice as far (floors `twin_nj`): kept, open.
- The reduction turns the roof side's steel at the B-pillar into 40 % of its section's
  yield on the twin, 65 % on the measured car: the cell it finds round a beam takes only the
  walls connected to the nearest one, and the twin's rail tube and body side outer do not
  meet as the measured car's flanges do. Open.

## Where the offset crash's work goes (2026-12-03, midday)

- `fe_crash_audit` splits a crash's plastic work by beam role and part. In the offset crash
  the twin's front subframe mounts took 53 kJ against the measured car's 29, its lower
  front structure 16 against 29. Every lump mount beam yields at the same 12 kN, so a mount's
  strength is its site count: the twin had 8 sites (56 beams) where the measured car has 5
  (35). `fit_lumps.py` wrote the 8 most spread-out single join points; the reduction
  clusters a part's join points within 0.15 m (one bolt is many FE points) and takes the
  lump's side and the body's side from what each group hosts (bushings and brackets too).
- Now: `fe_convert --groups FILE` writes which summary parts each group hosts;
  `fit_lumps.py REF OUT GROUPS` clusters by the same rule, mounts a lump with no body join at
  its box's lower corners (as the reduction does), and marks mounts on steel the twin does
  not build (`snap`): the kit joins those at its nearest body point and lists them with the
  distance in the assembly notes. Open: the steering rack's corners land 180-310 mm away on
  the sills, the tank's and the engine's third mount 190-210 mm away; the engine rides on
  the subframe in the measured car, which the kit cannot express yet (blocks fastened to
  each other merge into one lump in the reduction).
- Result (four meshes each): subframe mounts 34 kJ on 28 beams; offset front share 46 %
  (was 38; measured 58); wall front share 68 % (measured 71-72), wall driver's door 101-110 mm
  (was 141-176; measured 42-47). The offset driver's door got worse, 291-359 mm (measured
  54-67), and the left wheelbase 389-415 mm (measured 302-315).
- Outlines at 40 and 60 ms: the measured car's A- and hinge pillars hold their shape and its
  front door slides back with them; the twin's A-pillar folds down at the windscreen base,
  the hinge pillar foot goes back and down, and the front door rotates. The reduced twin's
  plastic bending capacity from the hinge pillar to the B-pillar (z -0.7 to -1.7 m,
  `hinge.py`) is 74-90 % of the measured car's. Next: why (the roof-side cell above, the
  A-pillar's section at its foot).
- Why, measured: the summary steel crossing the cabin is 84-100 % of the measured car's by
  height band (the sill short at the hinge pillar foot and the B-pillar), but the reduced
  twin has no body node on the tunnel or the inner floor from the firewall to the rear seat
  (the measured car has three, on its tunnel reinforcement and floor rail): no beam carries
  the inner floor fore and aft. Not the welds: the twin's summary has no weld list, but the
  measured car reduced without its own (`FE_WELD_JOIN=0`) keeps its strength.
- The cause is the node budget: the body has 132 structure nodes; hardware sites take 60 and
  the joint hard points 58 (29 joints a side since the cross-car beam and the wall-run
  segments: every member pair welded gets one), and they are seeded before the members, so
  the members get 14 nodes against the measured car's 85. Two trials, neither adopted (four
  meshes each):
  - hard points after the members (all hard points then dropped, members 70 nodes): offset
    driver's door 191-228 mm (was 291-359), pole crash's work split near the measured car's;
    but the wall crash's front share 50-51 % (was 68; measured 71-72);
  - only the door ring's joints (pillars, sill, roof rail: 16 nodes, members 54): offset door
    233-304, wall door 84-95 (was 101-110); wall front share 51-55 %, wall roof drop worse.
  - the door ring's and the front load path's joints (front rail, crash box, rail root: 22
    nodes, members 50): wall front share back to 64 %, offset door 192-249; but the wall roof
    drop 135-160 mm (was 44-57; measured 1-3) and the wall wheelbase 248-278 (measured 207-217).
  Each family of joints holds up a different part of the car (front joints the wall crash's
  front share, the others the roof), and with members first the twin spreads its member nodes
  much as the measured car does. The 132-node budget is what is short: the measured car needs
  no joint nodes because its members' end stations fall on its joints. Next: put the members'
  end stations on the kit's joints (one node for both) rather than a hard point beside a
  station; a larger body budget changes the reduction for every car and is the owner's call.
- Tried (reduction switch, not kept): a member station within a least beam (0.12 m) of a kit
  joint moved onto it, and joints within a least beam of one already placed merged into it:
  members 40 nodes (14 on joints), 30 joints alone. Wall crash better (roof drop 29-43 mm,
  wheelbase 177-205, measured 207-217), offset and pole worse (offset door 325-379, pole roof
  drop 336-385). Every node arrangement tried scores 27-30 passing rows over four meshes, as
  the committed car does: node placement is not the lever.
- The lever found next: ahead of the firewall the reduced twin is far stronger than the
  measured car while its summary steel there is only 13 % more. At z -0.5 m the reduced cut
  is 1010 kN against 694 (floor band 1324 against 838 for the whole car, belt 367 against 138
  where the twin has less steel). One diagonal across the twin's rail root takes 327 kN (the
  measured car's strongest beam there 116): the reduction shares a station's steel among the
  chords crossing it, and fewer chords cross the twin's rail root, so one takes the whole
  cell. A front that strong crushes less (S01 642 mm against 710), decelerates harder (70-77 g
  against 61) and drives the load into the hinge pillar: the offset door. Next: the station
  sharing at the rail root (`strength_wire` partition, `FE_CHORD_DEBUG=2`), and why the
  measured car's rail root reads as several weaker chords.

### Why the rail root reads strong (2026-12-03, afternoon)

- Not the station sharing. Printing each chord's share at the rail root (a temporary print in
  `strength_wire::along_car`) shows the twin's cut there is read as 2,547 kN against the
  measured car's 1,646, from less steel: 15,066 mm² of body steel against 19,636 across the
  whole car at z -0.5 m. Force per mm²: 169 MPa against 84.
- The cause: a strip's strength in the reduction is Winter's effective width, which grows
  about as the gauge squared, and the kit stood one sheet at the summed gauge of the nested
  sheets (rail root: one 2.9 mm sheet for the measured car's 2.0 + 1.2 mm and a partial
  third). One thick sheet carries about twice what nested sheets of the same steel carry.
- Now: `fit.py` records each station's nested sheets (`layers_m`), and the kit builds a run
  of a member as those sheets 5 mm apart, welded, mass kept: fit parameter `layers`, off by
  default. `fit.py --wall area` takes a station's wall as its cut steel over the fitted
  outline (the ray mean overstated the rail root's 0.65 m outline: 3.75 mm against 2.33).
- One mesh each (four-mesh floors in `out/kit/floors/twin_layers`, `twin_al`):
  layers: offset driver's door 262 mm (was 359; measured 54), offset crush and pulse inside
  their bars, wall front share 63 % (was 68; measured 72), wall roof drop 74 mm (was 44),
  pole roof drop 411 (was 336). 27 of 51 rows (was 28). Area walls alone 31 of 51 but the
  front's share of the work falls to 38 and 49 %.
- Measured on the way, open: the twin's body has 321 kg of steel against the measured car's
  416 hosted on its body. 88 kg of the difference is parts the catalog does not take
  (exhaust 18 kg, steering column and its bracket 7, seat frames and rails about 10, sway
  bars 4, console, airbag housing): the measured car's reduction counts them as body steel,
  the twin carries them as riding mass. Along the car the twin's body steel is 0.55 to 0.9 of
  the measured car's at most stations (lowest at the B-pillar foot, z -1.2 to -1.3, and the
  hinge pillar foot, z -0.7).
- Four meshes each (`out/kit/floors/`): nested layers 24-27 rows pass (committed twin 28-30);
  offset door 262-302 mm (was 291-359), but the body is softer everywhere: wall wheelbase
  loss 309-342 (measured 207-217), wall roof drop 74-182. Layers and area walls together
  24-26. Neither adopted; `layers` stays off.
- The measured car with those 115 kg of uncatalogued parts made non-structural (yield 0, mass
  kept; `ref_nomisc`) still holds its cabin: offset door 39-49 mm, roofs 3-21 mm, offset
  wheelbase 373-390 (was 302-315), pole wheelbase 75-86 (was 32-39). They are not why its
  cabin holds; the twin's catalogued steel and how it is reduced are.
- So, with nested sheets read honestly the twin's catalogued body is too weak, and with one
  summed sheet its front is too strong for its steel: the single-sheet twin's balance is two
  errors. Next: which catalogued parts the twin has less steel in than the measured car's same
  parts at the hinge pillar and B-pillar feet (`out/kit/fit/cuts.py` by part).

### What the reduction reads, station by station (2026-12-03, evening)

- The reduction's report (`reduce_report.json` `strength.stations`: `real_cut_n`, what each
  station's steel is read as) shows where the twin differs, while its steel by catalog part
  matches the measured car's within a few percent at the hinge pillar and B-pillar feet
  (`out/kit/fit/cutparts.py`). The rail tip (z +0.6) read 155 kN against 403, the toe board
  and rail root (z -0.24, -0.52) 1,575 and 3,102 against 799 and 1,781; the cabin's stations
  agree. A front weak at its tip and strong at its root crushes into the cabin.
- The tip: the reduction gives a part one shape and leaves out a part lying across the car.
  The fitter built the bracket under the rail tip (walls along the car and a face across it)
  as one piece, read as its across face, and the whole part was dropped. Fit parameter
  `panel_pieces` (off by default): each face of a body part its own piece, welded at the
  bends. Tip 367 kN. Four meshes: 27-30 rows (committed 28-30); offset driver's door 266-275 mm
  (was 291-359), wall doors 88-96 and 60-70 (were 101-110 and 83-88), pole roof 237-254
  (was 237-336), offset roof 109-149 (was 44-134, measured 11-19). It is the twin's working
  configuration now (`out/kit/fit/twin_pp_params.json`, local); with `layers` too, 25-27.
- The root, by part (left side, kN read): rail-root torque box 629 against 361 (the twin's
  one thick sheet against nested thin ones), sill 205 as a closed cell against 137 as strips
  (the measured car's flanged rocker sheets do not close a cell there), cross-car beam 93
  against 0 (fitted pieces of it run along the car; the measured car's tubes run across).
  Each is a fitted shape read differently from the real sheets, not steel in the wrong place.
  Next: fit a member's nested sheets where they are nested only (the rail root), fit the
  cross-car beam's pieces along the tubes' own axes, and the sill's flanges.
- The cross-car beam: the measured car's reduction hosts it as "joined to the body by
  rigid_body" and gives it no body strength, as the real beam is bolted. The kit welded it as
  body. Fit parameter `bolted` (catalog parts bolted to the body, not welded; empty by
  default). With `bolted: ["cross_car_beam"]` on the face-split twin, four meshes, 26-27 rows:
  offset driver's door 106-129 mm (was 266-275; measured 54-67), offset crush 706-718 (709-713),
  offset pulse 60-75 g (61-63), wall doors 49-69 and 48-77 (42-56); worse: offset passenger's
  door 62-74 (40-44), pole roof drop 441-456 (18-24), pole driver's door 92-103 (56-69). The
  twin's roof and B-pillar were held up in the pole by a beam the measured car does not count:
  that is the pole's real gap. Working configuration now `out/kit/fit/twin_ppb_params.json`.
- The pole, measured on that twin: its B-pillar's steel cut level at 0.5, 0.8, 1.0 and 1.2 m
  is 1.12, 1.06, 0.76 and 0.97 of the measured car's (`out/kit/fit/cutlevel.py`), but the
  reduced body carries 91 kN across the car at belt height in the B-pillar zone against 181.
  The crash's work is about equal (cabin structure 13.9 kJ against 17.4, braces 3.8 against
  2.1); the door's latch takes 0.1 kJ against 1.2 and its hinges 1.2 against 0.1: the twin's
  door hangs on its hinges where the measured car's pushes on the B-pillar through its latch.
  Next: the latch's place and strength against the B-pillar, then outlines from the front in
  the pole (the roof drop is a shape difference, not an energy one).
- The hinges and latches: the kit hung a closure at a quarter and three quarters of its hinge
  edge and the middle of its latch edge. The measured car's front door hinges are 235 mm
  apart (0.61 and 0.84 m up), the kit's were 550 mm (0.43 and 0.99); its latch 100 mm higher
  and 31 mm inboard. The reduction puts a door's hardware at the mean of its joins to the
  body on each edge, so these were the twin's real hinges. Now `fit_lumps.py` (with GROUPS)
  writes `closures`: each closure's hinges and latch from the measured car's own closure-body
  joins, split as the reduction splits them; the kit hangs each closure there with the fit
  parameter `closure_places` (off by default). Four meshes, 28-30 rows (was 26-27): offset
  driver's door 61-72 mm (measured 54-67), offset wheelbase 321-335 (302-315), offset roof
  64-79 (11-19), wall roof 33-44 (1-3), pole roof 268-337 (18-24), pole wheelbase 159-167
  (32-39). Worse: offset pulse 82-90 g (61-63) and crush 613-631 mm (709-713); wall doors
  open 30 and 14-16 mm (42-56). Working configuration: `out/kit/fit/twin_ppbc_params.json`.

### The pole's roof, and the tunnel (2026-12-03, late)

- The pole's "roof drop" is the roof rising. Node positions through the crash
  (`crash_outlines --positions`, `out/kit/fit/outl/roofpos.py`): at 100 ms the twin's roof
  centre stands 240 mm above its sills (measured car 81) and its roof rails close 131 mm
  across (26). The gauge's foot was also on a different place: the twin's on a struck-side
  floor node (x 0.42), the measured car's near the centre (x 0.09).
- Not the roof: the summaries carry the same steel across the roof (`out/kit/fit/cutx.py`,
  planes x = const: cabin 2.1-2.5 thousand mm² in both, bow for bow). The twin's main bow
  was one chord broken at the roof's centre skin node (its bow ends are 1.18 m apart, past
  the connection's 1 m reach; the measured car's 0.98 m, so it has the straight beam). One
  straight beam added by hand as a test moved the roof only 292 to 283 mm: not the cause.
  (Across-car cuts in `members.rs` take only parts whose dominant direction is across, so a
  bow closed by the roof panel is never a member in either car; taking the panels too found
  the twin's bow, but its 35 kN falls past the members' node share. Reverted.)
- The cause: nothing tied the floor's two halves across the cabin. Beams across x = 0 below
  0.5 m inside the cabin (`out/kit/fit/beamx.py`): measured car 338 kN, twin 46, all at the
  rear. The measured car's tunnel and its reinforcement are a closed cell (a 42 kN member,
  two bays, nodes on the centre at z -1.1 to -0.7); `fit.py` fitted the twin's five tunnel
  sheets as one open panel, so the reduction found no member and put no node there.
- Fix at the source: `fit.py` `FORM` fixes the tunnel as a member (the rule already written
  for load-path members); `--form CAT=FORM` sets one for a run. Four meshes: 29-32 of 51 rows
  (was 28-30). Pole roof 136-143 mm (was 268-337; measured 18-24), cabin width 314-338
  (370-408; 213-277), wheelbase 77-83 (159-167; 32-39). Worse: the pole's driver's door
  opens 26-35 mm (56-69), the offset's 83-108 (54-67). The roof gauge now stands on the
  tunnel in both cars (rest 1.230 m against 1.186), and in the offset it shows the twin's
  roof moving forward over the floor: 212-230 mm (11-19; node paths: 70-120 mm against 19).
  That racking is the next finding. Working configuration: `out/kit/fit/twin_tm_params.json`.

### The greenhouse racks (2026-12-03, late)

- Each pillar's top against its foot, along the car (`out/kit/fit/outl/rack.py`): in the wall
  crash at maximum crush the twin's A, B and C pillars rack 47-83 mm on both sides, the
  measured car's 1-26; in the offset at peak 41-60 against -4 to +27. It was there before
  the tunnel (the old gauge did not show it), and in the wall it happens on a softer pulse
  than the measured car's, so the greenhouse is soft in shear, not overloaded. The shift is
  spread up each pillar (`pillar.py`): the B-pillar is already 16 mm forward 0.2 m above the
  sill. Equal: the hinge pillar's steel at level cuts, the mass above 1 m (133 kg against
  148), the doors' 43 hinge, latch and seal beams.
- The roots: bending stiffness of the beams crossing a level cut (Σ k d² fore and aft,
  `out/kit/fit/root.py`): B-pillar foot at 0.55 m 78 kNm/rad against 223, hinge pillar at
  0.8 m 177 against 599. Same steel, fewer and narrower-spread beams: the twin's member joints
  were one hard point at the middle of each weld run, so a pillar's wide foot on the sill was
  one node, a hinge.
- `joint_ends` (fit parameter, off by default; `fitted.rs` `JOINT_SPAN`, the reduction's
  least beam): a joint whose welds run longer than 0.12 m is held at both ends of the run.
  B-pillar root 155 kNm/rad, wall racking at maximum crush 12-56 mm (was 47-83), offset pulse
  68-81 g (83-87), offset roof 128-154 mm (212-230). But the pole breaks: roof 513-523,
  wheelbase 157-162; the floor's centre drops 272 mm and the roof's rises 252 (the measured
  car's floor moves with its sills). 30-32 rows, against 29-32. Not adopted.
- Measured, not adopted: the reduction's side frame (`FE_SIDE_FRAME=1`, rulebook 12.ac)
  moves the measured car itself far off its own crash (wall roof 311-342 mm, offset door
  158-175), so the comparison is not kept.
- The pole's remaining gap is the floor across its centre: beams across x = 0 below 0.55 m,
  148-173 kN against 338 (the measured car's at the dash, the front floor cross member at
  z -1.0 to -1.2 and the rear seat's; the twin's at z -1.0 to -1.6 and the rear only).

### The floor across the cabin is not the pole's cause (2026-12-03, night)

- `across_stations` (fit parameter, off by default; `kit/stations.rs`): every body member
  running across the car (box twice as wide as high or long) gets hard points at both ends
  and every 0.5 m between, on the nearest of its wall-run pieces (`name`, `name_s2`, ...;
  the first try snapped to the first piece only and bunched the heel kick's stations on one
  side). The twin's floor across x = 0 then carries 303 kN (measured car 338, twin 173).
- Four meshes: the pole is worse, not better: roof 263-364 mm (twin 136-143, measured
  18-24), cabin width 374-379 (314-338; 213-277), wheelbase 116-118 (77-83; 32-39); the
  offset's driver's door opens 261-284 (83-108; 54-67). One mesh, 28 rows (29). Not adopted.
- `whole_across` (off by default) fits those members as one piece, not wall runs: no effect
  on the floor's strength across. Not adopted.
- So the floor's strength across the centre is equal enough and the pole's gap is elsewhere.
  Two tries on this cause; next, measure before changing: where the pole's energy goes by
  part in both cars, and the struck side's sill and B-pillar section against the pole
  (beams crossing a plane through the pole, both cars), before any further fix. The
  stations also fall on fitted "members" that are panels (the rear upper body side, the
  trunk lid's ribs): `across` takes `form == member` from `fit.py` at its word.
- Pole measures, measured car against twin, run 0: the same work (28.9 against 28.7 kJ, the
  cabin's 22 against 25), but the struck side goes in 598 mm at peak against 477 (residual
  414 against 270) and the car wraps round the pole (struck side shortens 77 against 35).
  The struck side's own beams along the car, cut across at the pole (`out/kit/fit/sidecut.py`),
  match; the whole body's bending about a vertical axis at the floor is 75-80 % of the
  measured car's at the pole (its roof band 70 %), and with `across_stations` half (which is
  why it made the pole worse: its hard points took node share from the floor's spread).
  The same floor support (1.6 mm, along the car at x 0.40-0.51) reduces to beams a quarter
  to a third as stiff in the twin, at similar yields: the spring fit or the node masses
  there, not the steel. Next to measure.

### The skin's mass, and the aluminium rear beam (2026-12-03, night)

- Picture check at rest: the twin's bumper covers were missing from the drawing's colours.
  Three faults at the source, all in tools and the fit, none in the defaults:
  - `part_classify.steel`: body metal was density above 2,600 kg/m³, so the measured car's
    aluminium rear bumper beam (2,255 kg/m³, 70 GPa, 310 MPa, 3.5 kg) was not structure;
    `kit_geom.skin_class` then took it as the rear cover (cover 7.1 kg at 163 MPa, no
    beam). Now metal also means density above 2,000 with a yield of 100 MPa or more (glass
    has the same density and modulus but yields near 30 MPa).
  - `fit.py` writes each part's own density and modulus (`density_kg_m3`, `e_pa`); the kit
    makes a light metal a metal by its own numbers, and a cover or pane keeps its measured
    mass (the kit's generic plastic and glass left the front cover 2.6 kg of 5.1, the
    windshield 5.6 of 15.9, the rear window 3.5 of 9.7). Fits without the fields build as
    before (the working twin's hash is unchanged).
  - `fit_lumps.py` counted the outer skin that `fit.py` fits (door windows, laminate
    midlayers, covers: 25.7 kg) again as riding trim. Now left to `fit.py`.
- Result (`out/kit/fit/twin_skin_params.json`, fit `fit_mat.json`, lumps
  `*_lumps_skin.json`): 1,437.6 kg (measured 1,435.6; was 1,438.0 only because the
  double count hid the short glass). Four meshes, 31 rows each (was 29-32). Better: offset
  wheelbase 300-321 mm (302-315; was 231-234), wall wheelbase 171-181 (207-217; 121-146),
  pole driver's door 44-56 (56-69; 26-35). Worse: wall roof 72-208 (1-3; 56-77), pole cabin
  width 346-365 (213-277; 314-338). Adopted as the working twin: the mass by part is now
  the measured car's.
- Pictures (twin under the measured car, wall, offset, pole): the covers now draw; in the
  offset and the pole the twin's front cover, now at its measured mass, hangs down in two
  flaps where the measured car's sags in one piece. Next: the cover's clips and bolts
  against the measured car's (connection census for the cover).

### The pole folds the twin's floor; the front cover hangs on the beam (2026-12-03, night)

- Node paths at the pole's deepest moment (100 ms; `crash_outlines --positions`,
  `outl/roofpos.py`, relative to the sills' mean height): the measured car's floor centre at
  the pole moves across with its sills and roof (453 mm against the roof's 420) and stays
  level (+70). The twin's lags (273 mm, far sill 362, roof 442) and drops 143 mm while the
  roof centre rises 155: its cabin floor folds between the struck sill and the tunnel instead
  of carrying the cabin across. That is the pole's roof row. The floor's strength across
  x = 0 is not it (`across_stations`); nor the floor nodes' masses: riding mass in 0.25 m
  cells (`fit_lumps.py`, `RIDE_CELL=0.25`, 558 rides instead of 108) moves the floor nodes
  little (median 2.9 kg against 2.5; measured car 4.2) and the pole gets worse (roof
  341-359 mm). Not adopted. Next: the floor's own bending across the car (vertical, a fold
  line along the car) at the pole: beams crossing planes x = const between sill and tunnel,
  Σ k d² about their height, both cars.
- The front cover's census: the measured car holds it at the top centre, at the headlights
  and with three welds to each fender, never to the bumper beam (a foam block sits between
  them), and two small plastic brackets (15 welds, joined only to the cover) stiffen its
  lower corners. The kit fastens the twin's cover to the beam at eight points where the two
  touch, and has no brackets: as the beam crushes it drags the cover, which then hangs in
  two flaps. Next: fasten a cover where the measured car does (the fit carrying each skin
  part's measured join partners, as `closure_places` does for closures), and the corner
  brackets as part of the cover.

## TODO, in order

1. Decide with the owner where fitted values live (see the open question).
2. The compositional core is built (above). Still to add: named points and edges a piece
   exposes for a neighbour to attach to; hinges and latches placed by the closure's own
   geometry; mechanical blocks for a car (powertrain, tank, seats) with their mounts.
3. The fitter and the shape check (`shape.py`, overlay drawings), on the outer surface and
   layout first. Show the owner the twin at rest over the reference.
4. Rebuild the twin on it, group by group, each part fitted and shape-checked; the gate of
   no old-design sheets.
5. The cabin parts' roof drop (above): find the part only if the stretched twin is still
   wanted as a test bed; otherwise let the rebuilt twin answer it. Do not carry the cabin
   group's parts into the rebuild without that answer.
6. Noise floors (`floors.sh`), then the full crash table, stills and review.
7. `twin_compact_exec`, then Rubble's own sedan, then the other registry designs.

## Loose ends

- Three worktrees and local branches from the last merge can be removed:
  `kit-twin-front`, `kit-twin-cabin`, `kit-twin-rear` (all merged).
- The reference summaries the tools read, the local notes, the part table and the merged
  twin's run are copied to `~/Development/rubble-artifacts/vehicle-kit/` on the owner's
  machine (not in the repository); the originals are in worktrees' `out/` folders.
- `__pycache__/` is ignored (it was untracked).
- Done (`fit.py` writes `fastened_to` for bumper covers, the catalog parts the measured car
  joins them to; `kit/partners.rs` drops any other fastening of them; fits without the
  field build as before): the front cover is held by the fenders and the radiator support
  only, the rear by the body sides. Four meshes 35, 31, 33, 32 rows (was 31 each). Better:
  wall roof 42-93 mm (72-208; measured 1-3), wall cabin width 29-47 (54-70; 33-42), offset
  driver's door 73-76 (98-108; 54-67). Worse: offset wheelbase 356-376 (300-321; 302-315),
  pole wheelbase 90-125 (74-82; 32-39). Adopted (`out/kit/fit/twin_pt_params.json`, fit
  `fit_pt.json`). The pictures are unchanged: the front cover still hangs in two flaps in the
  offset and the pole, so the beam fastening was not their cause. Panes' measured partners
  are written by the same code once measured (`fit.py` takes bumper covers only for now).

### Against the four reference cars, and at 80 km/h (2026-12-03, night)

- `tools/vehicle-kit/ref_range.py`: a car's crashes against the least and most of several
  reference cars. The working twin (`twin_pt`) in wall, offset and pole at 56, 64 and 32 km/h
  and all three at 80, against the four converted cars: 43 of 54 measures inside their
  range, no energy created in any crash. Against the measured car alone, 68 of 105 rows.
- Outside, by crash: the right door opens too little at 56 wall (22 mm against 43-127), 64
  offset (23 against 30-59), 80 wall (39 against 77-275), 80 offset (23 against 33-61) and
  80 pole (32 against 66-153); the left door too at 80 wall (75 against 78-317) and 80
  offset (79 against 126-423); the roof at 80 wall (216 against 3-149) and 80 pole (285
  against 61-271); the pole's pitch at 80 (13.8° against 2.3-6.9); the pole's crush at 32
  (53 mm against 2-48). The doors are the pattern: the twin's door rings distort less than
  any reference's in almost every crash, while its crush is inside their range.
- Pictures at 80 km/h (twin under the measured car): the wall crush and the cabins look
  alike; in the offset the struck corner folds alike but the front cover comes apart in
  flaps; in the pole both wrap into a U, the twin slightly more, its front cover in three.
- Next: the door ring. Which beams carry the A-pillar's load past the door in the twin and
  in the measured car (the hinge pillar's and the sill's), and why the twin's opening
  changes less while its crush is the same.

### The engine's box is not why the doors open too little (2026-12-03, night)

- In the wall crash both cars tie the engine to one hinge pillar with a compression-only stop,
  but to opposite sides: the measured car's engine box spans x -0.48..0.36 (the reduction's
  frame of its engine lump: mass centre ± the larger of half the nodes' 2-98 % mass extent and
  their spread), the twin's -0.50..0.49, the uniform box of the whole powertrain group's second
  moments with the battery in it (the reduction makes the battery a lump of its own).
- `fit_lumps.py` `LUMP_FRAME=1` (off by default; the default output is byte for byte the same)
  writes each block's box as the reduction's frame of the group's parts in its heaviest
  measured lump, the group's mass and mounts kept. The twin's engine box is then -0.47..0.37.
  (Splitting the battery off as its own block left the engine on one mount: its others are on
  subframe brackets, and the kit fastens no block to another.)
- Measured (four reference cars, six crashes): 36 of 54 inside their range, against 43. The
  doors swapped sides instead of opening more (56 wall L 25 / R 30 mm against 42 / 22; the
  references 38-143 / 43-127), and the pitch left the range in four crashes (56 wall 6.7°,
  64 offset 12.4°, 80 wall 11.5°, 80 pole 12.2°). The 80 km/h roofs improved (wall 176 mm
  against 216; pole 127 against 285). Not adopted: the engine stop's place is not the doors'
  cause. Next: measure the door ring itself, the beams that carry the A-pillar's load past the
  door (hinge pillar, sill, roof rail) in both cars, stiffness and strength along the load path.
- How the engine is held (`out/kit/fit/engties.py`, every beam from an engine node outward):
  the measured car's on its subframe (21 beams, 630 kN), the right body (9, 270 kN) and 2 on
  the left; the twin's on the left body at the battery tray's welds (14 beams, 420 kN) and the
  right (7), none on the subframe. The measured engine's mounts: one on the right body high,
  three on the subframe's brackets (right, front, left, low); the battery is its own lump on
  two welds to the left body. The kit cannot bolt a block to another (the reduction merges
  lumps joined directly; the measured car's are joined through brackets), so the twin's
  engine took the battery's welds as its mounts.
- `fit_lumps.py` `LUMP_SPLIT=1` (off by default; byte for byte the same without it): the
  battery splits off as its own block on its own welds, and a block's joins to another lump's
  brackets become mounts joined at the body's nearest point (`snap`). The engine then has
  three mounts (right high on the body, right and left low at the subframe's places; the
  front one is lost: its tube is fitted as body). Measured: 40 of 54 inside the range (43
  before); the left door opens less (56 wall 17 mm against 42; measured car 38), the right
  little more (27 against 22; 43). Not adopted. The engine's tie to the left body had been
  opening the left door: the doors follow what loads the hinge pillars, not their own ring.
- The ring itself is not stiffer: planes across the front door opening (`doorring.py`) carry
  about the same strength in both cars (door 254 kN against 311 at mid-door; sill and roof
  rail alike), and in the 56 wall the ring's lengths change alike (`outl/ring.py`: sill -9/-7
  mm against -11/-16, belt -11/-10 against -7/-12). What differs is the racking already
  found (above): every pillar of the twin leans forward 40-60 mm over its foot.

### The pillar roots again, and what rides on the front cover (2026-12-03, night)

- `joint_ends` (a member joint whose welds run past 0.12 m held at both ends; above) measured
  again on the current twin (`twin_pt` + `joint_ends`), four meshes and six crashes: 32-35 of
  51 rows against the measured car (31-35 without), 44 of 54 inside the four cars' range (43).
  The pole no longer breaks as it did on the older twin. Closer: the pole's driver's door
  42-50 mm (26-39; measured 56-69), the wall's right door 26-30 (18-22; 48-56), the 80 km/h
  wall roof 96 mm (216; range 3-149), the 80 km/h offset's left door 134 (79; measured 126)
  and the wall's right 81 (39; 77). Worse: the 56 wall roof 90-117 (42-93; measured 1-3) and
  the 80 km/h pole's pitch 16.5° (13.8; range 2.3-6.9). Pictures alike apart from the front
  cover. Adopted (`out/kit/fit/twin_je_params.json`).
- The front cover's flaps: the measured car's reduction carries on the cover's 20 nodes 14.1
  kg (the cover 5.2, its foam absorber 3.75, both headlamps 4.1, brackets and a null 0.9);
  the twin's 17 nodes carried 5.2, the rest riding on the body's metal. The spring a beam may
  have at 2 kHz is set by its lighter node: the twin's cover beams were softer (median 170
  kN/m against 246) and the cover came apart in two or three flaps. `fit_lumps.py`
  `CARRIED=1` (off by default) writes each plastic skin part's riding parts as its `carried`
  mass; the kit (`kit/lumps.rs`) adds it to that part's pieces (lump files without the key
  build as before). The cover then carries 14.1 kg on 20 nodes (median 278 kN/m), and stays
  one piece in the pole at 32 and 80 km/h (it was two and three flaps); in the offset its
  struck corner still hangs down as a hook, now joined.
- `CARRIED` over four meshes (`twin_je` + `CARRIED`): 33-34 of 51 rows against the measured
  car (32-35 without), 64-65 of 105 (63-67), 37-41 of 54 inside the four cars' range (39-44);
  what it adds outside is the crush depth of the 80 km/h offset and the 32 km/h pole. Adopted
  for the front cover staying whole and its mass where the measured car carries it
  (working twin: `out/kit/fit/twin_jc_params.json`, lumps `*_lumps_car.json`).
- The right door: both cars' door rings are mirror-symmetric (`doorring.py --side r`), so the
  twin's right door opening half of the measured car's in every crash comes from what loads
  it. `LUMP_FRAME` + `LUMP_SPLIT` + `CARRIED` together: the 56 wall's doors match (left 37 /
  right 47 mm against 38 / 43), but the offset's pitch goes to 16.8° at 64 km/h and 23.9° at
  80 (range to 10.2 and 20.5) and 38 of 54 are inside. Not adopted. The engine block's place
  moves the doors and the pitch together: the next step is why the engine's box, shorter
  along the car by the reduction's frame (0.47 m against 0.55), pitches the car (its stop
  against the firewall, the measured car's 0.51 m).
- The engine's box from the whole measured lump: `LUMP_FRAME` now frames a block from every
  part of its heaviest measured lump, those the twin fits elsewhere included (an engine mount's
  tube fitted as body had left the box 40 mm short along the car); the twin's engine box is
  then the measured car's exactly (across -0.479..0.357, up 0.196..0.775, along -0.06..0.45).
  With `CARRIED` (`twin_fc`), four meshes, six crashes: 32-34 of 51 rows against the measured
  car (33-34), 65-69 of 105 (64-65), 35-43 of 54 inside the four cars' range (37-41). The
  pitch comes to the measured car in every crash: 64 offset 4.2-4.7° (7.2-7.6; measured 3.1),
  80 offset 6.3-8.3 (12.1-12.3; 4.0), 80 wall 5.4-6.3 (7.2-7.5; 4.3), 80 pole 9.5-10.7
  (16.0-16.6; 6.9). The 56 wall's doors 34 / 34 mm (measured 38 / 43). Worse: the pole's
  driver's door at 32 km/h (22 against 55), and two meshes of the 64 offset create 97 J
  (0.04 %; the measured car's own reduction creates 0.23 % in its pole). Pictures alike to
  `twin_jc`. Adopted: working twin `out/kit/fit/twin_fc_params.json` (lumps
  `*_lumps_fc.json`, `LUMP_FRAME=1 CARRIED=1`). Open: the 56 wall roof (90-120 mm against
  1-3), the right door in the offsets and the 80 pole, the pole's roof at 80, the offset's
  cover corner hanging as a hook, the energy gain, and the second twin (not started).

### The 56 wall's roof, and the engine on its subframe (2026-12-03, night)

- Where the roof gauge's drop comes from (`roofframe.py`, `pillarpath.py`, local: each
  node in the frame of the cabin's rear, from `crash_outlines --positions`; the positions
  are not in the coarse file's order after the body, map them by rest position). At the 56
  wall's peak the measured car's front rises against its rear: the floor ahead of the seats
  +50 to +88 mm, the A-pillar's foot +60 to +83, the roof rail's front +40 to +92, its
  front subframe's rear +80 to +115 and the engine's rear +60 to +90. The twin's front
  dives: the floor -12 to -40, the rails' fronts -50, the subframe's front -70 to -120, its
  rear flat, the roof rail -30, and the roof panel between the header and the first bow
  sags 90 mm. The gauge reads that sag (the twin's top node is a skin node 0.17 m off the
  centre line, on the panel). Same body steel by every catalog part (`steel_table.py`: the
  front's 27 kg short is the subframe, a block in the twin as intended).
- The skin's coverage is not the cause. The twin's C1 (0.136 against 0.127) fails at the
  front fenders' tops (trim standing in for the body, up to 0.64 m from the skin), while
  `FE_SKIN_FIT` adds its nodes where the gap is largest, the roof (24 of them, C1 flat after
  the first 12). Without the fit the roof read worse (164 mm). Noted for the skin fit: it
  could add where C1 fails rather than at the largest gap; not changed.
- The measured car's engine sits on its front subframe: 21 mount beams there and 14 on
  the body (its mount parts are spot-welded and share nodes with the subframe). The twin's
  had none there: `fit_lumps.py` counted only joins to body steel, and blocks bolted
  together become one rigid group in the reduction. `LUMP_ON_LUMP=1` (off by default)
  writes a block's places on a lighter block (`on`: the engine's five on the subframe),
  and the kit mounts it there through a 60 mm steel bracket welded to the subframe and
  bolted to the engine (mass taken from the engine's). The reduction keeps two groups
  joined by 28 mount beams, as the measured car's.
- Four meshes, six crashes (`twin_ol` against `twin_fc`): 36-40 of 54 inside the four
  cars' range (35-43), 67-71 of 105 rows (65-69). The 56 wall's roof 93-116 mm (92-138),
  the 80 wall's 101-189 (87-231), the 80 offset's 55-140 (90-203); the 80 wall's pitch
  4.6-5.4° (5.4-6.3; measured 4.3). Energy created in the 64 offset in one mesh of four,
  239 J (three, 97-290 J): spread over 447 steps, the nodes and beams 206 J of it, no beam
  standing out. The 64 offset's driver's door 129-140 mm (79-90; range 78-317), the 80
  offset's 258-276 (152-197). The front still dives: the mount was not the whole cause.
  Pictures (side, 56 wall and 64 offset) alike to `twin_fc`. Adopted, the measured car's
  construction: working twin `out/kit/fit/twin_ol_params.json` (lumps `*_lumps_ol.json`,
  `LUMP_ON_LUMP=1 LUMP_FRAME=1 CARRIED=1`).
- Energy (`energy_probe --ledger`, `twin_fc`'s 64 offset): of its 97-108 J, the nodes and
  beams make 41 J over 307 steps; the rest is the raycast wheels in one step at 1.06 s
  (109 J, wheels included; 0 without). The self-contact pass creates none. A wheel-model
  follow-up, outside the kit.
- Open: why the twin's front dives where the measured car's rises (next: the front wheels
  and hubs against the sills, and the subframe's rear mounts along the floor; the measured
  car's reach back to 0.83 m behind the axle, the twin's to 0.59), the 32 pole's driver's
  door (18-22 against 55), the right door in the offsets, the cover's hook, the second twin.

### The front's upper load path, and the pitch (2026-12-03, night)

- Where the two cars differ in the 56 wall, in the frame of the cabin's middle
  (`pillarpath.py`, `FRAME=-2.2,-1.2`): the measured car's floor buckles in a shallow V
  (the middle 30-48 mm down at the B-pillar, the toe-pan 60-68 up); the twin's stays
  straight and its rail fronts drop 40-70 mm. The front hubs rise with the measured car's
  front (+40 to +78 mm), not with the twin's.
- The reduced bodies' bending capacity (`hinge_front.py`, the beams cut at each station)
  ahead of the axle: the measured car's 1.4-2.6 times the twin's at z +0.3 to +0.6, its
  yield across z +0.5 93 kN against 61 (`zcut.py`). The summary's steel cut there
  (`planeparts.py`): the measured car's upper load path (an upper tie bar from the radiator
  support's top to the upper rail, 1 mm; a bridge from the upper rail down to the main
  rail; the left upper rail's rear piece) is classified `other_unnamed` by its spelling
  ("uppertail", "uppertaril", "tiebar") and rides as mass: the twin builds the right
  side's upper rail and bridge, not the left's, and neither tie bar.
- `UPPER_SPELLINGS=1` (`part_classify.py`, off by default; changes only the measured
  mid-size car's five parts, 1.2 kg, none of the other references'): the two misspelt
  members as upper rail, the tie bar as the radiator support's. With the tie bars as upper
  rail (first version), one mesh: the capacity at z +0.3 to +0.5 is the measured car's
  (ratio 1.00-1.03, yield across z +0.5 91 kN against 93) but stronger at +0.6 and +0.1
  (0.57-0.58: the tie bars merged into the rail's member). Four meshes: 38-41 of 54 inside
  the range (36-40), but 58-65 of 105 rows (67-71) and the pitch twice: 64 offset 7.5-9.7°
  (4.6-5.7; measured 3.1), 80 wall 10.1 (4.6-5.4; 4.3), 80 offset 12.9-16.6 (6.5-9.7; 4.0).
  The 56 wall's roof 81-113 mm (93-116), the 64 offset's driver's door 82-85 (129-140).
  Not adopted. The tie bar as the radiator support's (second version) does not build: the
  support's centre pieces lose their weld chain to the body. Two tries on this cause.
- The 56 wall's roof gauge reads the panel behind the header: its top node is the node
  nearest the roof's centre, and in the twin a panel skin node 0.17 m off the centre line
  (bs22l) beats the bow's centre node (bs13c, which barely moves) by 25 mm. That panel's
  nodes are lighter than the measured car's (3.6 kg against 6.7 at the header) and carry
  more of the converter's long cabin braces to the floor (six of 13.8-16.7 kN against
  5.0-11.7). The panel does sag (80 mm at the header against 31), so the gauge is not the
  whole story, but it is placement-sensitive. Next, measured before any change: why a
  stronger upper path pitches the car more (where the offset's pitching moment comes from,
  both cars, by part), and the tie bars fitted as members of their own.
- Why the upper path pitched the car: in the 64 offset the measured car crushes 508 mm
  ahead of the front axle and shortens its wheelbase 308; the working twin (`twin_ol`) 312
  and 498, with the upper path 273 and 542. The crush goes behind the wheel, into the hinge
  pillar, and the car noses down (pitch is + nose down). The stations the reduction reads
  (`reduce_report.json` `strength.stations`, kN, twin against measured): +0.6 367/403,
  +0.33 422/661, +0.05 569/853, -0.24 1507/799, -0.52 2939/1781, -0.80 2227/2244. Weak ahead
  of the axle, 1.7-1.9 times strong at the toe board and rail root: the single summed sheet
  (above, "Why the rail root reads strong") is still the twin's main fault.
- `layers` now also takes a list of catalog parts (nested sheets for those only; `true` as
  before). `layers: ["rail_root_torque_box"]` on `twin_ol`, one mesh: the rail root 2583 kN
  (2939; measured 1781), the toe board 1273 (1507; 799), the front unchanged; the body
  softer: the 64 offset's wheelbase 685 mm (498; 308), its pitch 3.3° (5.7; 3.1), the 80
  pole's wheelbase 1752 mm. Not adopted.
- The nested sheets the reduction reads as weaker than the summed one are 5 mm apart in the
  kit, welded; the measured car's rail root is two or three sheets flanged into one closed
  section (compared below).
- Where the strength at the toe board and rail root comes from, part by part (the station's
  strips and cells, both cars, by a local print in the strength module, since removed):
  besides the rail root's summed sheet, the twin's front door inner (24 measured sheets,
  13.8 kg, on one fitted panel of 0.95 m2: 1.87 mm, where the measured door's main inner is
  0.70 mm and its hinge face 1.50) reads 212-264 kN a side at -0.52; the measured door reads
  nothing there. At -0.24 the twin's hood hinges (two arms of 2.8 and 3.2 mm and a body plate
  of 1.8, fitted as one 2.6-2.8 mm panel) read 285 kN; the measured car's arms nothing.
- `FIT_APART=part,...` (`fit.py`, off by default): each large sheet of those parts its own
  piece at its own gauge, each small one (a bracket) joined to the large sheet nearest it.
  `closure_whole` (kit parameter, off by default): a closure part fitted as several pieces is
  judged whole when deciding what of it is body (without it the widest piece, a window
  frame, left the door's inner and outer as body, welded shut: 162 welds against 6). Given
  hinge and latch places now take the nearest piece of the lead's catalog part (one piece:
  as before). Stations with the rail root, front door inner and hood hinges apart, kN:
  -0.24 1150 (1507; measured 799), -0.52 2289 (2939; 1781).
- One mesh, against `twin_ol` (67 of 105 rows): the rail root apart, 63 rows; the wall's
  crush ahead of the axle comes to the measured car's (56: 395 mm, was 290, measured 419;
  80: 453, 360, 521), but the 56 wall's roof 147 mm (106) and 38-41 J created in two
  crashes. With the front door inner apart too (`closure_whole`), 56 rows: the 56 wall 482
  mm crush, roof 70, doors 43/69 (measured 38/43), but the 32 pole's roof 519 mm (168;
  measured 29), the 80 pole's 646 and wheelbase 2057 mm: split, the door no longer carries
  the pole. With the hood hinges apart as well, 55 rows, the same. Not adopted; two tries
  on this cause. Next, measured first: what in the split door gives way in the pole (its
  pieces' welds against the measured door's own, the beam's ends at the hinge and latch).
- The pole's "roof" row is the floor folding, again (`roof_height` grows: `shrink_frac`
  -0.30 against -0.02). Width lost along the car at the pole's deepest moment (z -1.4):
  measured car 404 mm, working twin 335, with the front door inner apart 460. The floor's
  bending across the car between sill and tunnel (`out/kit/fit/foldx.py`, beams crossing
  planes x = const, Σ k c² (z - z̄)²) is the twin's 126-152 kN m against 0-24: not weaker.
- Node paths at the pole's deepest moment (`out/kit/fit/outl/xsec.py`, relative to the car's
  median motion): the measured car's floor rolls whole (struck side down 80-100 mm, far side
  up about 50, the tunnel's nodes up 67-107); the twin's folds in a V (the tunnel's nodes down
  127-176, the floor beside them 53-74). The measured car's tunnel nodes stand 0.13-0.17 m
  above every floor node they are tied to, so squeezed across they rise like an arch; the
  twin's node at z -1.55 (b39, a hard point of the front floor cross member's joint with the
  tunnel, at the middle of its weld run on the tunnel's low side wall) stands 0.04-0.05 m
  above its neighbours: a flat chain across the car that snaps down.
- Measured, not a change: that joint's hard points removed from a copy of the summary
  (six, both sides). The pole is worse (roof 307 mm, cabin width 504, wheelbase 153 against
  168, 363, 90; measured 29, 262, 49); the 64 offset's pitch 3.1° (5.7; measured 3.1) and no
  energy created. The reduction re-places the floor's nodes and the fold moves: the flat node
  is one instance, not the cause. Two tries on the pole this round (the split door, this).
  Next, measured first: the floor's nodes and beams across the car at the pole in both cars
  as a truss (each node's height above the line through its neighbours across), so the rule
  that makes the measured car's floor an arch can be stated and checked in the reduction.

### The kit's joints take the members' nodes (2026-12-04)

- The floor across the cabin at the pole, node by node (`out/kit/fit/foldx.py` and the coarse
  cars): the measured car ties its floor nodes (x ±0.41, 0.18 m up) straight to tunnel nodes on
  the tunnel's crown (0.33 m), from the tunnel reinforcement's member (5 nodes). Both of the
  twin's tunnel nodes are kit joint hard points (the floor cross members' joints with the
  tunnel, mid weld run on the tunnel's low side wall, 0.23 and 0.28 m).
- The reduction finds the twin's tunnel as a member too (closed cells of 34-45 kN where the
  measured car's are 35-43, `FE_MEMBERS_DEBUG=2`; `whole: ["tunnel"]` keeps it one piece, new,
  off by default), and keeps its seeds, but the placement takes none: the body's structure
  count is spent first on the joints. The node-use table: the twin's 133 structure nodes are
  61 joint hard points and 14 member nodes; the measured car's 132 are 75 member nodes and no
  joints.
- `member_joints: false` (the kit's existing parameter): 74 member nodes, the tunnel's crown
  noded at 0.29-0.34 m, the roof gauge from the tunnel's crown to the roof's centre as in the
  measured car (before: from the low joint node to a panel node 0.17 m off the centre). No
  energy created in any crash. Four meshes: 33-35 of 54 inside the range, 66-69 of 105 rows
  (adopted: 36-40, 67-71). The roof row flips: 1-2 mm in five of the six crashes, below every
  reference (measured car 1-89); the cabin is stiff (the right door 20-57 mm against 30-77
  at least, cabin width short). `FE_HARD_AFTER=1` (new, off by default, `seed_takes.rs`: the
  hard points after the members and the side frame) leaves no count for the joints: the same
  car.
- With the sheets apart as well (`twin_rdw` + `member_joints: false`: rail root and front door
  inner apart, `closure_whole`), one mesh 74 of 105 rows and 39 of 54; four meshes 36-39 and
  66-74. The 32 pole's driver's door 67 mm (measured 55; adopted 22), the 64 offset's
  wheelbase 338 (308; 498), the 80 pole's 1969 (1965). But 264-287 J created in the 80 offset
  in every mesh, the wall's crush ahead of the axle short (56: 200 mm against 419), roofs
  1-3 mm. Not adopted (energy).
- Where that energy is created (`energy_probe S01 --set speed=80 --ledger`, mesh x0): no single
  step. Nodes and beams climb 239 J over 486 steps of under 1.4 J each, from 600 ms to 1027 ms,
  long after the crush. The beams that give it back are the hood's latch (`hood_latch`, a plain
  beam with a 12 kN deform limit, hd1c to b9l/b11l/b11r/b58r), the bumper cover's left corner
  (bpf3l) and the steering lump's mounts: loose parts rattling at the end. Contact adds
  nothing (cshift's positive steps sum under 1 J). The same solver creates as much in the
  references' own offsets (64 / 80 km/h: 14 / 0, 156 / 64, 400 / 296, 2 / 0 J; the third is
  0.15 %), so this is the solver's late rattle, not the kit's sheets: a solver follow-up
  (plain beams past their deform limit gaining energy as they cycle). The twin is still held
  to none created, so rdw+nj stays unadopted; without the split sheets (nj) none is created.
- The wall's short crush with the joints gone is the front's steel, not the nodes: the
  station cuts at -0.24 and -0.52 m read 1288 and 2289 kN (nj 1507 and 2939) against the
  measured car's 799 and 1781. With the joints gone the node layout no longer hides it.
- By part (the station's pieces summed by catalog part, a temporary print in the strength
  module, since removed; kN, twin against measured): at -0.24 the front rail 307 / 44, the
  hood's hinge arms (classed hood outer) 306 / 98, the strut tower 372 / 181, the rail root
  134 / 273; at -0.52 the A-pillar 413 / 190, the tunnel 195 / 98, the rail root 905 / 746;
  ahead of the axle the front rail 230 / 480 and 208 / 354. The front rail's strength ends
  further back in the twin, and the parts around the toe board read twice the measured
  car's.
- Tried (second on this cause, not kept): all of those parts' sheets apart
  (`FIT_APART=rail_root_torque_box,door_front_inner,hood_outer,front_rail,strut_tower,
  upper_rail,a_pillar,tunnel`, with `member_joints: false`). No energy created, but 70 of 105
  rows and 30 of 54: the stations read stronger, not weaker (tip 536 against 403, -0.24 1351
  against 798), the wall's crush ahead of the axle 138 mm (419), pitch 10.5° (4.8), the 32
  pole's roof row 320 (29). Every part apart (`*`) leaves a rear door's inner sheet more than
  20 mm from the rest of the door, and the kit refuses it. Splitting sheets is not what makes
  the measured car's toe board read lower.
- Piece by piece at -0.24 (one side, kN; the station's pieces as the reduction reads them):
  the measured car's strut tower is two sheets of 1.08 and 1.10 mm (56), the twin's one wall of
  1.93 (193; with the sheets apart 1.21 and 1.13, 51); its hood hinge counts as the latch plate,
  1.82 mm (77), the twin's 2.58 (195; apart 113); its front rail is a 2.04 mm flange there (22)
  with the rail root's 2.02 mm cell behind it (112), the twin's rail a closed cell of 2.59 mm
  (136; apart two strips of 3.06 and 2.26, 314) beside its rail root (67).
- The 3.06 mm is the kit's, not the measured car's: the fit measured those sheets at 2.42 mm, and
  the kit sets each wall's gauge as the part's mass over its fitted area, so an outline smaller
  than the sheets it stands for (no flanges) gets a thicker wall. Over the whole body the kit's
  gauge is 0.79-1.33 times the measured one (10th to 90th percentile), up to 2.9 (a rear door
  beam 5.25 mm against 1.82); a strip's strength goes as its gauge squared.
- `measured_gauge` (kit parameter, off by default; `fitted.rs`): each wall keeps its sheets'
  measured gauge and the steel its outline has no area for rides on the piece. One mesh, six
  crashes: on `twin_ol` 55 of 105 rows (67), 40 of 54 inside the range (39); the front ahead of
  the axle reads 338 and 423 kN (measured 661 and 854) and -0.24 still 1180 (798); the 32 pole's
  roof 430 mm (29). With the front parts apart and no joints 63 rows, pitch 19.7° in the 80
  wall; with the rail root and door apart and no joints 48. Not adopted: a third try on the
  front's strength. What is left is the shape: the twin's fitted outlines (a closed cell where
  the measured rail has opened to a flange, a member ending further back) differ from the
  sheets in where the steel's area is, which neither the gauge nor splitting sheets fixes.
- The cut steel area by part (`out/kit/fit/cutparts.py`, mm², one side, `twin_ol` against the
  measured car): at -0.24 the parts together carry the same (about 5,000 each), but the
  twin's strut tower 963 against 502 and front rail 900 against 518, its rail root 501 against
  1061 and firewall 202 against 617; at +0.05 the front rail and strut tower 0.74 of the
  measured car's. The fit's wall along the front rail is nearly flat (2.1-2.4 mm behind the
  axle, 2.9 at it) where the measured rail's cut at -0.24 is 40 % of its cut at +0.05: the
  steel of the front's members is spread along them evenly instead of following the sheets.
- Tried (fourth on the front's strength, not kept): area walls (`fit.py --wall area`) on
  `twin_ol`, one mesh, six crashes: 59 of 105 rows, 40 of 54; with no joints 58 and 32, and
  61 J created in the 80 offset. The stations read stronger still (-0.24 1703, -0.52 2994).
  Four tries on this cause (sheets apart, measured gauges, area walls, with and without the
  joints) each move rows elsewhere by more than they gain; rows on one mesh spread 66-74
  across four meshes, so changes of a few rows are inside the noise. Stopped here; what the
  front needs is a fitted outline that ends and opens where the measured sheets do (a member
  that is a closed cell only where the sheets close it), which is a change to how `fit.py`
  builds a member's sections, not to its gauges.
- `FIT_OPEN_AT=1` (`fit.py`, off by default) records, for a closed member, each station's open
  side (the arc of its outline no ray finds steel on, at least 20 % of it: `open_at`), and the
  kit builds the spans between two open stations open there (`wall_runs::open_runs`, data
  only: a fit without `open_at` builds byte for byte as before). Open stretches appear in 12
  members: the A-pillar's lower third, the hinge pillar's ends, the roof rail's ends; the
  front rail is closed at every station but its last, so it is not open at -0.24 (its outline
  there is wider than its sheets, not open). On `twin_ol`, one mesh: 59 of 105 rows, 35 of 54,
  the 32 pole's roof row 429 mm (168; measured 29), stations unchanged ahead of -0.52. Not
  adopted: the open pillar ends weaken the cabin. Five tries on the front's strength now.
- The front rail's fitted outline keeps a full 360-420 mm perimeter to its rear end (z -0.22),
  where the measured rail is one flange: that station is cut square to the path, which turns
  about 22° inward at its end, so its cut sweeps over sheets further forward (an end effect of
  the path's direction, not open sides).
- Pictures of the working twin (`twin_ol`, 45abf2bd9824) beside the shipped sedan and the
  measured car (`sheets.sh`, 56 and 80 wall, 64 offset, 56 pole; local, sent in chat): the
  twin's drawn panels tear at their seams and flap in every crash (roof sheets lift, the
  fender and front skin shred, the door seams gape) where the measured car's panels stay whole
  and bend; the pole throws roof pieces up; wheels are bare discs; the 64 offset's
  three-quarter view sits behind the wall. The visual conversion reports the drawn surface
  0.136 m from the skin at p99 (max 0.24; band 0.127), so part of the tearing is the drawing
  following the wrong nodes.
- What the drawn pieces are bound to (`vis/bind_report.json`): 256 of the twin's 323 meshes
  rigid (the measured car: 2 of 97; its body-in-white volume and frame). A kit assembly marks
  its structure "trim" in `looks.json`, and `gen_visual.py` binds trim rigid unless its name is
  on a short list; a roof rail 794 vertices long rode nodes 0.72 m away as one solid and swung
  out of the crushed roof. `GEN_VISUAL_BIW=1` (`gen_visual.py`, off by default; `sheets.sh`
  sets it for the kit's pictures): a kit assembly's steel binds as a volume and bends with its
  nodes, its lumps stay one frame (251 volume, 10 rigid). Drawing only, no physics. In the
  pictures the pole no longer throws roof pieces and the wall's roof stays whole. Still torn:
  the fender and front skin, and the A-pillar and door seams gape; those are the outer panels
  bound as sheets, many with vertices out of the skin's reach (fender 85 of 311, front door
  inner 34, rear door outer 34; V10 notes), which is next.
- Not the binding: the painted panels drawn as volumes instead of sheets (a copy with
  `looks.json` paint made trim, `out/kit/pv/`) look the same in the 56 wall and the pole. The
  first frame, before the impact, shows why: the twin's drawn front (grille, headlamps, bumper
  cover) and the door frames' tops are already jagged at rest. The drawing is the fitted
  panels themselves (a grid each, with the cells left out where a panel is narrower than a
  cell), so its edges are the fit's grid, where the measured car draws its own outer surface.
  The crash pictures' tearing is mostly this; the twin breaks no beams in the wall (`broken_frac`
  0 against 0.013). Next for the look: the drawn surface made apart from the physics pieces
  (the outer panels at the drawing's own resolution, trimmed to their outlines, bound to the
  same nodes), so the twin looks like its reference at rest before it is judged in a crash.
- Done: `FIT_DRAW_CELL=M` (`fit.py`, off by default) records each outer panel's surface on a
  grid of M as well (`draw_grid`; 0.015 used), and the kit draws a part from those
  (`kit/drawn.rs`; `Piece::drawn`, mirrored with the piece; `fe_summary_asm::write_visual`
  draws it in place of the mesh). Data only: a fit without `draw_grid` draws as before, and the
  physics is the same byte for byte (the twin with `fit_dc.json` hashes 45abf2bd9824, as with
  `fit_pt.json`). Pictures (sent): at rest the front reads like the measured car's (grille,
  lamp and fog-lamp openings, door handles), the side is clean in the 56 wall; still thin dark
  cracks where neighbouring panels meet and some raggedness at the grille. The twin's
  pictures use it from now on (`out/kit/fit/twin_dc_params.json`).
- At 8 mm (`FIT_DRAW_CELL=0.008`; the drawn grid's size cap is now 3 m over the cell, it was
  160 points and clipped long panels) the cracks are down to thin lines that mostly follow the
  real shut lines (hood to fender, fender to bumper cover, door edges). Same physics hash. The
  twin's pictures use it (`twin_dc8_params.json`; the fit file is 11 MB, local).

### The JBeam reference car joins the range; where the wall's crush goes (2026-12-04)

- The JBeam reference car runs in `crash_ref` as a local mod (`car=local:<folder>/<name>/<config>.pc`,
  `RUBBLE_LOCAL_MODS` at the folder's parent; 0.4 s a crash). It had no gauges (a local mod has
  no `crash.json`), so no door, roof or cabin rows. `tools/vehicle-kit/jbeam_gauges.py` (new)
  writes them from `jbeam_dump`'s output by the converted cars' rules (`refs_and_gauges`): put the
  `crash.json` in a local copy of the vehicle (symlinks to its files, the copy's `files.json`
  listing it), never in the third-party folder. Its crashes are cached with the others'
  (`out/kit/ref/<name>/`, local).
- Against the four converted cars it is inside their range on 24 of 54 measures: it crushes
  less (the 56 wall 467 mm against 604-810, the 80 offset 290 against 451-701), its doors and
  cabin width barely change, and it creates 0.1-0.2 % energy in our solver (the 32 pole fails
  `crash_ref`'s 0.1 % check). With it in the range the twin (`twin_ol`) is inside on 44 of 54
  (40 with the four).
- `tools/vehicle-kit/plane_strength.py` (new): the summed yield force of the beams crossing
  planes across the car (kN, each times its cosine to the car's axis), for a coarse car or a
  JBeam dump alike. The JBeam car is near the converted cars ahead of the front axle (450-1,500)
  and three times them behind it (5,400-8,200 against 1,200-3,300): its cabin is what keeps its
  crush short. The twin ahead of the axle is at or below the measured car (627-930 at 0.8-0.6 m,
  728 at 0.3 against 1,167), so the front's nominal strength is not what is wrong.
- The 56 wall's force against crush (the box's force at each cabin travel) puts the twin inside
  the converted cars' band (330 kN at 0.25-0.3 m, 0.71 m of travel against 0.68-0.76). What
  differs is where the crush goes: ahead of the axle 290 mm (306-419), but the roof's height
  changes 106 mm (1-83) and the car shortens 738 mm, 264 more than its front overhang and
  wheelbase together (the measured car: none). The twin's body folds through the cabin in the
  wall where the references crush the front: the cabin's bending, not the front's strength, is
  the next cause to measure (the earlier "200 mm against 419" was the unadopted `rdw` + no-joints
  car).
- `FIT_OWN_CUT=1` (`fit.py`, off by default; the default fit is unchanged byte for byte): each
  station's cut keeps only the steel nearest its own stretch of the path. It changes the front
  rail's middle (0.2-0.3 m: 3,199 to 1,665 mm² of fitted outline) but not its rear end: the cut
  there (888 mm² of sheet) and the fitted outline (995) already agree, so the rail's end is not an
  artefact of the cut. Not run in a crash; with the finding above it is not the front's cause.
- Correction, the same day: the gauges compare different points, not the same depth. The front
  overhang's nose is the body node furthest forward (`refs_and_gauges`): the twin's a low centre
  node 0.26 m up, the measured car's the radiator support's top 0.73 m up; the roof gauge's top
  is a panel skin node 0.17 m off the centre in the twin (above). `tools/vehicle-kit/zband.py`
  (new; `crash_outlines --positions`) bins the nodes by depth from the nose and gives each band's
  travel. 56 wall, deepest moment, against the measured car: the nose 653 mm (486), the band at
  0.8-1.0 m 215 (145), the cabin's bands 1.8-2.6 m 26-37 (51-65); at rest 474 at the nose (279).
  The twin's front crushes further than the measured car's ahead of the axle and keeps more of
  it; its cabin shortens less. The "short crush ahead of the axle" row and the "cabin folds"
  reading above are the gauges' placement, not the car. Next: the front's residual (474 against
  279 mm at rest: too little springs back) and a gauge rule that picks the same depth and height
  in every car (the references' gauges are fixed in their conversions, so it is a comparison
  tool, not a change to the rows).
- The front is too soft, not too strong: the 56 wall's force at 0.4-0.5 m of crush is 414-428 kN
  against the measured car's 588-693, and `plane_strength.py` reads the twin's beams 728 kN at
  0.3 m ahead of the axle (1,167) and 1,954 just behind it (3,304). By part and beam role (the
  coarse cars' `part` and `role`): the body's own structure is close (251 against 271 kN ahead,
  456 against 543 behind); the difference is what rides on it. Behind the axle the measured car's
  front hub links read 507 kN a side (5 of each hub's 12 links cross the plane) against the twin's
  139 (one), and the steering rack's stops 612 against 218. Both hang each hub on 12 links of
  155 kN by the same rule (`wheels::build`, the carriers inboard of the hub, spread; neither car
  made with `FE_HUB_JOINS`), so the links land on whatever body nodes are near: the measured
  car's reach the lower rail 0.26-0.40 m behind the axle (b28l, b65l: the lower arm's rear
  pickup), the twin's stop 0.08 m behind (b46l) bar one. When the wheel is driven back it pushes
  on the toe board through those links in the measured car and on almost nothing in the twin.
  Next: the twin's node layout under the front rail behind the axle (whether its lower arm's rear
  pickup gets a node, as a hard point of the arm's mount), measured before any change.
- `FE_HUB_SEED_LINKS=1` (`wheels::build`, off by default; the reduction's default output is
  unchanged): a hub with no FE joins lands its 12 links on the carrier nodes nearest its three
  fixed pickups (`wheels::seeds`, where the reduction seeds nodes for them), as the leaf-spring
  path does at its joins, not on whichever carrier nodes stand nearest the hub. The measured car's
  links already land on those pickups (its b28l is 4 mm from one) because no other body node is
  nearer its hubs; the twin's had a node 8 cm behind the axle that took them. With it the twin's
  beams across the car read the measured car's ahead of the axle (`plane_strength.py`: 1,207 kN at
  0.3 m against 1,167, was 728; 1,905 at 0.15 against 1,912, was 1,579; 2,546 just behind against
  3,304, was 1,954), the 56 wall's force at 0.4-0.5 m of crush 431-476 kN (414-428; measured
  588-693). Four meshes, six crashes (`out/kit/floors/twin_hs` against `twin_ol`): 39-44 of 54
  inside the four cars' range (36-40), 44-46 with the JBeam car (43-45), 65-68 of 105 rows
  (67-71), energy created at most 68 J (239). The pictures (56 wall, sent) are alike to before:
  the fender still tears behind the front wheel and the front door gapes at the A-pillar, where
  the measured car's fenders stay whole. Adopted for the working twin (its reduction runs with
  `FE_HUB_SEED_LINKS=1`; `twin_ol_params.json` unchanged): the physically faithful rule, less
  energy created, a wider range count, rows inside their spread.
- The fender's tear in the pictures is the drawing, not the steel: in the 56 wall 425 of the
  left fender's drawn triangles stretch past 1.6 times while the collision skin under it
  stretches at most 1.33 (`fe_bind_check` STRETCH). 1,903 of its 6,719 drawn vertices are out of
  the skin's reach (V10) and ride the body's nodes by the volume fit; half its drawn points
  stand more than 6 cm from the skin, behind the wheel arch (0.3-0.5 m behind the axle, every
  height) and along its top (`out/kit/fit/skindist.py`, local). The measured car's skin stands
  as far from the same fender at the median (6 cm; p90 10 against 16) but has a body skin node
  behind the arch (0.9, 0.44, -0.38) where the twin has none. Next for the look: the twin's body
  skin behind the front wheel arch (the skin's node placement, not the binding).
- The rows that fail most against the measured car (one mesh, `twin_hs`): roof height in all
  six crashes, wheelbase and cabin width in five, the door openings in 12 rows of 24.
  `tools/vehicle-kit/twin_gauges.py` (new) puts the twin's gauge ends on its nodes nearest the
  measured car's gauge nodes (a comparison: same places in both cars; the cabin width 45 mm off,
  the doors 24-76, the roof's top 149, the front overhang's rear end 315: the twin has no node at
  the cowl's centre top). Same rows, 66: the failing rows are not the gauges' placement alone.
  `tools/vehicle-kit/roofdrop.py` (new): over the cabin's middle (0.6 m of the centre line, 0.9
  m of the car's middle; roof the top tenth, floor the bottom fifth) the twin's roof drops 33 mm
  against the floor at the 56 wall's deepest moment (measured car 20) and runs 8 mm ahead of it
  (26 behind): alike. The roof gauge's 107 mm (1) is local to its two nodes.
- Why no skin node went behind the twin's front wheel arch: the surface placement counts the
  part's nodes on its surface as covering the samples round them (`skin_surface`,
  `SURFACE_GAP` 0.2 m), and the twin's hinge pillar foot (b5l, 0.89, 0.68, -0.43) stands there,
  but the skin leaves it out of its triangles (`skin_self_crossing`: it lies under the door's
  front edge). Tried (not kept, code removed): a second pass with the nodes the skin left out
  counted as covering nothing. The fender's drawn points past 6 cm of the skin fell from 778 to
  441 of 1,621 (p90 0.16 to 0.12 m) and C1 passed, but the body went to 168 nodes (N2's band
  130-166), one mesh 67 rows and 41 of 54, 40 J created in the 32 pole; and in the 56 wall the
  fender tears as before (586 drawn triangles past 1.6 times, 531 without). The drawing's
  distance from the skin at rest is not what tears it: the fender's paint follows body nodes
  that the wheel and the strut tower move apart in the crush, where the measured car's paint
  stretches at most 1.59 times. Next for the look: which nodes the fender's drawn vertices take
  their weight from, against the measured car's fender (`vis/bind_report.json` entries).

### The second twin: a node-beam reference car's outer panels, and how its structure is fitted (2026-12-04)

- The second reference is a two-door coupe built as a JBeam car: 457 nodes (124 in its body
  parts), 2,767 beams, and 89 drawn meshes bound to its nodes. It has no sheet metal, so the
  fitter cannot read its parts from sheets as it reads a converted car's.
- Its outer surfaces: `flex_export` (lab example, new) writes each drawn mesh in the car's
  frame; `tools/vehicle-kit/drawn_summary.py` (new) turns the meshes a local map names into
  catalog parts (a body shell drawn as one mesh is split by each triangle's facing and place:
  side, rear panel, roof), with the part table's middle gauges, for shape only. `kit_geom.Car`
  reads such a summary's parts by their catalog names (`source.named_by_catalog`). The map
  names the car's own meshes, so it stays beside the car (local, under `out/kit/`).
- First fit (`fit.py` on that summary, `shape.py --fit` against it): 8 of 16 parts inside the
  shape bars, every median under 5 mm. The misses are edges at the 95th percentile: the door
  outers 26-34 mm (their inward returns), the door glass 32-35, the body sides 28-30 (round the
  arches), the front cover 39, the rear panel 90 (the shell split takes the tail's lamp
  surrounds as rear panel).
- Its structure, the design (next): the car's body beams are its steel. A beam's `deform` is
  the axial force at which it yields; a kit member's axial yield is its section's area times its
  grade's yield. So each catalog member is placed along the chain of the reference's body nodes
  that carries that load path (the front rails run 1.72 to 0.67 m at |x| 0.4, the sills 0.61 to
  -0.83 m at |x| 0.71-0.74, the rear rails at |x| 0.36), its section's shape is the part table's
  for that member, and its wall is fitted so the member's yield across each plane equals the
  summed `deform` x |cos| of the reference's beams crossing that plane (`plane_strength.py`
  reads both). The node chain per member is identification (a local map, like the meshes'),
  the size comes from the tool. Panels between members (floor, wheel houses, firewall, roof)
  take the drawn surfaces where the car draws them and the part table's gauges elsewhere, and
  their share of each plane's strength is counted before the members' walls are fitted.
- The targets (`plane_strength.py` on its configuration): its body ends 0.55-0.75 m ahead of
  the front axle (the mid-size twin's 0.9 m); nominal yield across the planes 0.7 and 0.6 m
  ahead of the axle 0.19 and 0.45 MN, 1.4-1.5 MN from 0.45 m ahead to 0.15 m, 5.4-8.2 MN
  across the cabin (the axle to 0.45 m behind it; the mid-size twin 1.1-2.9 MN, so three to
  four times as strong there), 3.3 MN under the rear seat and 2.0-4.7 MN behind. A member's
  wall fitted to these is thick: where the fit asks a gauge past the part table's range, the
  member's section grows to the range's largest first, and what is left is reported, not
  clamped.
- Built (`tools/vehicle-kit/frame_fit.py`, new): each catalog member along the reference
  frame's node chain for its load path (a local map names the chains), each panel through a
  node grid (floor at the frame's floor nodes with the tunnel, firewall, rear floor, aprons,
  strut towers, torque boxes, quarter inners, rear wheel houses), the door beams on the doors'
  mid-height nodes; the part table's section, gauge and yield. Lumps, hubs and riding mass from
  the frame's node masses (mounts at the frame's nodes are joined at the kit body's nearest
  point, `snap`). The outer panels as above (`FIT_SKIN_SHEETS=1`: skin parts as panels only; a
  door's outer swept as a member left its inner outside the door). `drawn_summary.py` puts the
  front axle at z = 0: with it at 1.17 m the reduction read the doors as ahead of the axle.
- The reduction's classes: the twin's fenders reach 0.8 m behind its front axle and were read
  as doors, and its doors (31 kg with trim, glass and mirror) outweighed 0.12 of its 215 kg of
  welded steel and were read as lumps. `kit_hints.py` (new; `car.sh KIT_HINTS=1`, off by
  default) tells the reduction fenders are body and lets a closure weigh 0.2 of the welded steel
  (hints `closure_share`, new; the default 0.12 is unchanged). Hinting a cover "bumper" or a
  door "closure" left it without a group and lost its mass: the classifier places those.
- Where it stands (part table middle gauges): parks at 6 mm, every rulebook rule but the skin's
  coverage (C1) and triangle count (C9); 15 of 51 rows; no energy created. The front crushes
  further than the reference's (56 wall 566 against 430 mm) and the cabin shortens (wheelbase
  0.54-0.82 m against 0.07-0.11 in the two wall crashes; the pole inside the bar). By depth
  band in the 56 wall: the first 0.6 m crushes 400 mm (reference 255), the cabin 160 more
  (18), and behind the door's rear edge 160 more, where the sills ended with nothing carrying on.
- A bound (`FRAME_GAUGE_AT=1`, unset by default: every part at the references' greatest gauge,
  325 kg of members against 165): 20 of 51 rows, the 56 wall's cabin share inside the bar
  (16 % against 13), wheelbase 267 mm. What remains is the front's crush: the reference's nose
  is 0.55-0.75 m long, so past 0.6 m of crush the wall drives the front wheels back.
- Next: the collision skin along the sides (a door's skin is 0.29 m2 against its 1.3 m2 outer;
  C1 p99 0.39 m), then each part's gauge fitted inside the references' range to the
  references' strength across each plane (not the reference's beams: those are not steel).
- The side skin (2026-12-04): a door's outer nodes all stood on its beam's line (y 0.49-0.55),
  so its skin was a strip. A fitted part may now declare hard points (`"points"` in the fit
  file, absent by default; `kit::stations::declared`: each lands on the part's nearest sheet,
  one farther than `points_reach`, 5 cm, is left out). `frame_fit.py` with `FRAME_POINTS=1`
  (off by default) declares each closure's frame nodes (136 placed). C1 p99 0.386 -> 0.152 m,
  parked drift 6.2 -> 4.9 mm, rows 15 -> 13: the pole now meets the door instead of passing
  the strip, and pushes it 236 mm into the opening (reference 26 mm) with 0.11 % of the energy
  created (bar 0.1 %, the reference itself 0.18 %). The door's own strength and its hinge and
  latch holds are the next cause to measure. (The pole stands at the same place on both cars:
  their front axles are 0.77 m behind the nose; the outline views differ by perspective.)
- The pole's door row compared two different lines (the twin's latch end on the B-pillar at the
  belt, the reference's 0.27 m lower). `twin_gauges.py` now takes a node-beam reference (its
  dump and its own gauges, front axle moved to z = 0) and `car.sh TWIN_GAUGES=DUMP:CRASH_JSON`
  (unset by default) places the twin's gauges at the reference's points and reruns the crashes.
  Matched, the pole still shrank the twin's door opening 248 mm against 26.
- Why: across the car (`plane_strength.py --across`, new: planes along the car at depths in
  from the side, the beams between the axles) the twin's sides carried 0.6-0.9 MN at 0.3-0.5 m
  in, the four references 1.1-2.3 MN and the mid-size twin 1.4-1.7; by height the shortfall was
  the floor (0.40 MN against 0.53-1.94). Every reference has a heel kick or a second floor
  cross member and seats with steel frames (the part table's `other_seats`, 4 of 4); the twin
  had one cross member and its seats as riding mass. Added from the reference's own nodes: a
  second floor cross member at the seats' rear mounts (`frame_fit.py`: `"name#2"` in `across`
  is a second member of one catalog part) and the two front seats as lumps on their mounts.
  Across: 1.2-1.5 MN. Rows 13 -> 20 of 51 at the part table's middle gauges (the bound's
  count), no energy created in any crash, parked drift 4.2 mm, the 64 offset's wheelbase
  shortening 777 -> 198 mm (reference 114), the 56 wall's 346 -> 115 (73), the pole's door
  opening 248 -> 132 mm (26).
- Gauges inside the references' range (2026-12-04). `frame_fit.py` `FRAME_GAUGE_Q=FILE` (unset by
  default): a part's own place between the references' least and most gauge. The references'
  cabin planes are about twice their front's; the twin's were equal. Cabin parts (sills,
  pillars, roof rails, tunnel, floor, cross members, headers, door beams) at the most: 23 of 51,
  parked 3.4 mm, every rulebook rule but C9. Measured and not adopted: `FRAME_MASS_FIT=1`
  (each part's gauge toward the middle of the references' mass) lightened the front rails and
  parked at 26 mm (16 of 51); the front parts at the most as well (22 of 51, the 64 offset's
  wheelbase 302 mm).
- The zones: the reference has no zone list and is split by place (front 30 %, rear 25 % of its
  length); the twin was split by the reduction's classes. `twin_gauges.py` now gives the twin
  the reference's zones, so the work by zone compares the same regions.
- The engine block: the map's powertrain held the radiator and the gearbox, one rigid 202 kg
  body from 0.43 m ahead of the axle to 1.27 m behind it, a bar from the wall into the tunnel
  (the 56 wall's force: 60-290 kN for 28 ms, then 800 kN at 36 ms). Engine and gearbox apart
  (as the reference's parts are), the radiator riding: 28 of 51, the work by zone inside the
  bar in every crash, no spike. The front then holds 390 kN at the wall against the
  reference's 700 and crushes 600 mm against 430; with real steel the front cannot reach it
  (the most gauge: 440-530 kN). The reference's beams are 3-4 times steel's yield across its
  planes, and its 56 wall (430 mm, 53 g) is stiffer than the converted cars'.
- Open, an invariant: in that build the offset crash puts a node 0.12 m inside the block at 64
  km/h and 0.16 m at 80 (`all.box_depth_m`, bar 0.05; every earlier build and the reference
  under 0.015). `CRASH_BOX_WHO=1` (new, off by default) names the node each time the deepest
  grows: the struck front wheel's outer hub node (`hub_fl_ao`, no contact), from 0.17 s, once
  the front has crushed far enough for the wheel to reach the block. The kit's and the
  converted cars' tyres are virtual (raycast on hub nodes) and nothing stops a wheel against a
  static box, where a real tyre (and the reference's node tyre) is stopped. A tyre against
  static boxes is the solver's wheel model, for every car, not this one's.
- The pole (32 km/h): the struck side's inward travel at its deepest (`side_in.py`, local),
  2.0-2.4 m behind the nose: the twin 194 / 333 / 158 mm low / belt / upper, the reference
  126 / 188 / 256. The twin gives more at the door beam's height and less above it; the door
  opening's row (120 against 26 mm) magnifies that difference.
- 80 km/h (wall, offset, pole at 56 and 80): 51 of 117 rows with the 32-80 km/h crashes together.
- `FRAME_GAUGE_Q` now reaches the drawn skin's parts. The door inner (11 kg, references 23-35)
  at the most gauge: 23.7 kg, the pole's door opening 121 -> 105 mm (reference 26), 28 of 51
  rows, parked 2.8 mm. The belt-height give is not the door inner's alone: next, how the door
  beam's ends bear on the hinge pillar and B-pillar (seals and contact only today).
- Against the five references' range (`ref_range.py`, the five cars' 32-80 km/h crashes, 54
  measures): the twin with the cabin at the most gauge and the door inner in range, 39 inside.
  Its misses are mostly on the stiff side in the frontals (door openings below every
  reference's at 56-80 km/h, peak deceleration just under, pitch near zero or negative where
  every reference pitches forward) and on the soft side in the pole (door opening 105 mm
  against 21-55). Members along the car (sill, roof rail, A and hinge pillars, tunnel, floor)
  lower with those across at the most: at 0.25 of the range 42 inside but parked at 16.5 mm and
  the pole's door 137 mm; at 0.5, 36 inside. The sills carry the pole as well as the frontals,
  so the two pull against each other through them; not adopted. Next: the pitch (where the
  front's force line sits against the centre of mass) and what keeps the door beam's line from
  bowing in the pole, both measured before a change.
- The front against the converted cars (not only the node-beam reference): their 56 wall holds a
  median 290-590 kN over 10-50 ms (crush 497-643 mm); the twin with its front at the middle
  gauge 251 kN (664 mm), below the lightest. Its pitch is low because the soft front lets the
  rigid engine block, at the centre of mass's height, reach the wall. Front parts (rails, upper
  rails, bumper beam, radiator support, towers, wheel houses, torque boxes, cowl) at the most
  gauge with the cabin's: 41 of 54 inside the five references' range (was 39), parked 2.0 mm;
  the frontal door openings inside. Measured and not adopted: `FRAME_SKIN_MASS_FIT=1` (the drawn
  skin's parts toward the references' middle mass; the hood and fenders stop at the least gauge
  because their drawn meshes carry inner surfaces too): 37 of 54, the pitch unchanged.
  Outside still: the pole's door opening (108 mm at 32 km/h against 21-55; 492 at 80 against
  42-338), pitch just under in the 64 offset (1.6 against 2.5-10.2), roof drop small in the
  frontals, and the wheel in the offset block (solver).
- With the front at the most gauge the 56 wall holds a median 415 kN (crush 553 mm), inside the
  converted cars'. The pole: at the deepest the twin's struck side travels in less than the
  converted mid-size car's at every height (belt 282 against 359 mm), yet its door opening
  shrinks 108 mm where that car's stays inside 21-55. So the miss is the door ring's local flex
  between the hinge pillar's top and the B-pillar at the belt (the gauge's two ends), not the
  side's intrusion. In the pictures the twin's nose also swings further round the pole by rest.
  Next: the gauge ends' own motion (which member bends between them), before any change.
- The pole's door gauge, traced node by node (outline positions matched to the car's nodes by
  rest place): the gauge's rear end was an outer-panel node that moved 40 mm along the car on
  its own (its neighbours on the pillar 75-93 mm, it 123), about half the 88 mm the opening
  shrank. `frame_fit.py FRAME_BODY_POINTS=part,...` (unset by default) declares the reference's
  body nodes on those skin parts as hard points. With the side panel: the pole's door 108 ->
  66 mm (references 21-55), but the roof gauge's top end then lands on a skin node 112 mm from
  the reference's point and reads about 1 mm; 38 of 54. With the roof panel too: 35 of 54 and
  two rulebook rules failing. Not adopted (two tries). The best build stays the 41 of 54.
  What it shows: the gauges' ends decide these rows as much as the structure does where the
  twin has no node at the reference's point, so the next step is a node at each gauge point
  (one hard point each, on the member nearest it, not the panel's whole node set), then the
  roof's own drop (the cabin at the most gauge holds the roof up: 12 mm in the 64 offset
  against 14-176).
- The pole's door change is elastic (2026-12-05). `crash_ref` with `CRASH_GAUGE_TRACE=NAME` (off by
  default) prints one gauge's change at every sample: the door opening shrinks in one pulse from
  first contact, 108 mm at 50 ms, and is back to 0 by 90 ms (residual -0.3 mm). The references'
  doors keep a set (-26 to +12 mm), and their sides keep 120-382 mm of the crush against the
  twin's 110. The gauge's rear end is a body node on the B-pillar near the latch whose beams
  yield at 5-21 kN against 37-146 kN at the hinge end. `frame_fit.py FRAME_GAUGE_POINTS=CRASH_JSON`
  (unset by default) declares one hard point at each gauge end on the member holding it: the
  cabin width and roof ends land 31 and 42 mm from the reference's points (163 and 112 before), the
  score stays 41 of 54 and the door's peak 116 mm, so the gauge's ends do not explain it. Not adopted.
- The door's intrusion beam at the middle of the references' gauge range (q 0.5, 1.82 mm) instead
  of the most: the pole's residual side crush 110 -> 262 mm (inside), 43 of 54 inside the five
  cars' range (was 41), no energy created, parked 2.5 mm; the 80 offset's pitch drops just out
  (1.8 against 2.3). The door's peak stays 115 mm (q 0: 118), so the beam is not the tie that
  pulls the B-pillar forward. Pictures of the pole beside the reference: the same fold, a little
  more of the side gives behind the door. Adopted as the best build (local `best_q.json`).
  Next: the B-pillar's latch-end beams (5-21 kN) against the references' B-pillar section, and why
  the ring springs back.
- The pole bends the whole body in plan, elastically (2026-12-03). Traced together: the struck
  side's wheelbase shortens 124 mm and its door 112 mm while the far side's lengthen 70 and 74
  mm, the cabin's width changes 25 mm, and all are back by 90 ms. That is an 8 % strain
  difference across the car, which no steel holds elastically: the springs are soft against
  their strength. The strain at which a body beam starts to deform (deform / spring / length):
  the twin's median 1.9 % (upper quarter 6.2 %) against the four converted cars' 0.9-1.5 %
  (2.6-4.1 %). The cabin parts at the most of the references' gauge raise strength while the
  2 kHz budget holds the spring, so the ring springs back where the references' yield.
- Gauges by load path, measured on all six crashes: the cabin all at the middle, 46 of 54, but the
  roof drops 131 mm in the 56 wall (references to 83) and 167 at 80: the cabin no longer holds.
  The sill, B-pillar and hinge pillar alone at the middle: 41, the roof 134 mm. The door ring's
  lower parts and the floor (sill, B-pillar, hinge pillar, tunnel, floor cross members, floor
  pan, firewall) at the middle, the roof's carriers (A-pillar, roof rail, headers, C-pillar) at
  the most: 46 of 54, every miss but the pole's door one of too little, no energy created,
  parked 2.6 mm; the wall and pole pictures beside the reference show the cabin holding and
  the same fold. Adopted (local `best_q.json`). The pole's door is still 119 mm (references
  21-55): the elastic range is the next thing, in the fit's springs, not in gauges.
- Fastening census (2026-12-03). `crash_ref` now reports `car.fastenings` (the car's break groups:
  hinges, latches, bolts, mounts) and `car.fastenings_opened` (those with a broken beam at the
  end); `ref_range.py` scores both. The twin has 85 fastenings against the five references'
  75-110, and opens 0-2 of them per crash, inside the references' range in all six crashes
  (their most: 4, 5, 3, 6, 6, 8). Best build: 53 of 61 rows inside. Seam opening (the closures'
  gaps to the body after the crash) is the census's other half, not yet measured.
- The springs against the references: the body beams' median spring × length and strength sit
  inside the four converted cars' spread (twin k·L 4.7e5 N, Y 7.8 kN; the cars' 4.2-7.3e5, 4.0-8.7
  kN); the twin's extra elastic range is in its upper quarter of springs (k 1.38e6 N/m against
  1.54-2.41e6), so there is no one lossless lever in the fit.
- Seam opening (2026-12-03). `crash_ref` reports `car.seam.{pairs,open_median,open_p90,open_max}`
  (`metrics/seams.rs`): the parts held by fastenings found from the structure (the body's graph
  without break-group and support beams; the heaviest piece is the body), each part's skin node
  paired with the nearest body skin node within 0.25 m at rest, and how much farther apart each
  pair is at the end. Names are not needed, so the JBeam reference and the twin, which have no
  zone list, are measured like the converted cars. `ref_range.py` scores the 90th percentile.
  The twin's seams open 20-84 mm (90th percentile), inside the five references' range in the 56
  wall, both 64 offset and pole crashes and the 80 pole, just under it in the 80 wall (28 against
  35-191) and the 80 offset (41 against 45-159). Best build: 57 of 67 rows inside. Every miss but
  the pole's door is one of too little: the twin's front holds its fastened parts tighter at 80.
- The front's gauges below the most (2026-12-03), against the 57 of 67 build: the front parts (rails,
  upper rails, bumper beam, radiator support, towers, wheel houses, rail root, cowl) at 0.75 of
  the references' range 53 of 67, at 0.5 49 (parked 10.5 mm). A softer front takes more of the
  crash and the cabin, doors and seams deform less: the 80 wall's seams 18-17 mm (35-191), the
  64 offset's doors 34-52 (54-341). Not adopted (two tries); the front stays at the most.
- The first twin's two open items, looked at again: its energy created, at most 68 J, is 0.04 %
  of the crash's (the bar is 0.1 %). Its fender's tear is the drawing's binding: the fender is a
  mesh of its own, bound as a sheet over the body's 88 outer skin nodes at a kernel scale of
  1.76 (the measured car draws its fenders inside the body mesh, scale 1.41), so its vertices
  take weight from nodes farther apart, which the wheel and tower move apart in the crush. The
  cause is the missing skin node behind the arch (above); the binding is not the lever.
- The wheel crossing in the offset (2026-12-03): with the best build the deepest any node goes into
  the barrier is 1 mm in the 64 offset and 5 mm in the 80 (`all.box_depth_m`); the five references
  reach 0-10 and 0-88 mm (one of the converted cars 94 in the 80 wall). Every car's hub nodes carry
  no contact (raycast wheels), so a hub's few millimetres are the references' own behaviour.
- Pitch and roll in the offsets: the twin 1.8° and 1.9° in the 64 (the references 2.5-10.2 and
  2.5-12.9), 1.3° and 0.7° in the 80 (2.3-20.5, 1.4-17.6). Not its ride height: the second
  reference, as loaded here without the shared wheel parts its tyres come from, rides on its hubs'
  0.205 m radius, and the twin copies it (centre of mass 0.44 m in the car's frame against its
  0.43). Its tyres are about 0.32 m: the reference itself sits about 0.1 m low until those parts
  are loaded (the community-content skill), a gap in the reference, not the twin.
- The second reference rode on its rims (2026-12-03): its configuration slots a tyre part from
  shared content the local copy does not carry, so its wheels took the rim's hub radius and the
  car sat about 0.1 m low; the twin copied that. A local overlay folder (links to the copy plus a
  tyre part of our own written from the tyre's published size) loads it on its tyres; the copy
  is unchanged. On its tyres the reference pitches more in the frontals and crushes alike. The
  twin on the same tyre (layout `tyre_radius`, ground from the wheel centre less it) scores the
  same against it as the build on the rims (55 of 67), the 64 offset's pitch now inside. Its
  surface nodes reshuffle with the ride height and the roof and door gauges' ends land on other
  nodes, so the roof rows read 1-5 mm: the gauges' ends again, not the structure. Pictures of
  the 64 offset beside the reference: same ride height, the struck corner crumples, the cabin
  holds. Adopted: the reference on its tyres is the faithful one (local notes give the paths).
- The score is mostly mesh (2026-12-03). `floors.sh` now carries the twin's gauges
  (`TWIN_GAUGES`) and the parts' classes (`KIT_HINTS`) as `car.sh` does, and `ref_range.py` takes
  several meshes of one car (comma-joined) and scores each row on their median (energy created
  on their most). The second twin on its tyres, the same summary reduced four times with 0, 2, 4
  and 6 more body skin nodes, against the five references (the second on its tyres): 55, 43, 43
  and 45 of 67; the median 44. The mesh car.sh makes is the lucky one. The rows that swing are
  the door openings (the 64 offset's 46-65 mm on the base mesh, 19-24 on the others), the seams
  and the roof: the gauges' and the seams' ends move with the skin nodes. So the gains above that
  were three to five rows (the door beam's middle gauge, the cabin's gauges by load path) are
  inside this noise and need judging on the median of four meshes, not one. Next: the twin's
  standing on four meshes after each change (`floors.sh` + `ref_range.py x0,x2,x4,x6`, about two
  minutes), and the reduction's sensitivity itself (plan step 3: declared hard points as seeds,
  the 1 % gauge test), since a twin whose rows flip with two skin nodes cannot be judged closer.
- Gauge ends as node sets (2026-12-03). A gauge end may name several nodes joined by `+`; the
  crash metrics then measure from their centroid (one-node ends read as before, byte for byte).
  `twin_gauges.py` writes the K nearest twin nodes to the reference's point with
  `TWIN_GAUGE_SET=K` (off by default; hub ends stay one node). On the four meshes above, K = 3
  and 6 narrow the per-mesh scores (12 rows apart at K = 1, 10 at 3, 5 at 6) but move the end
  off the reference's point (a roof end's centroid 105 mm away against 9 mm for its nearest
  node), so the twin would measure a different place than the reference does: not adopted for
  scoring. The finding that matters: meshes 2, 4 and 6 agree with each other to a few
  millimetres at K = 1; the base mesh is the odd one. `FE_BODY_SKIN_EXTRA` set by hand skips the
  skin fit, and with it the fit's own nodes (24 on the body, 8 on each front door), so those
  three meshes were the unfitted car, not the fitted car plus a few nodes: the floor above
  compared two different layouts, and the 55 against 43-45 is the fit's eight door nodes, not
  noise. `floors.sh` with `FLOOR_FIT=1` now varies the fitted car: it fits once, takes the fit's
  own counts from its report (`FE_SKIN_EXTRA` for the parts, the body's as the base) and adds
  each EXTRA to the body (base + 0 reproduces car.sh's mesh byte for byte). On that fair floor
  the second twin scores 55, 52, 52 and 52 of 67 (median 54), and the door openings agree across
  meshes to 1-8 mm (the 80 km/h pole's struck door to 31 of 670 mm). So the twin's standing is
  54 of 67, not 44, and a change of three rows is now above the floor. Every change is judged on
  `FLOOR_FIT=1 floors.sh ... 0 2 4 6` and `ref_range.py` over the four meshes.
- The pole's door, traced on the fitted mesh (2026-12-03). Extra local gauges round the struck
  door's opening in the 32 km/h pole: the belt line from hinge pillar to B-pillar shortens 142
  mm, the sill under it 72, both diagonals 104 and 76, the pillars keep their length; the
  converted mid-size car's 55, 39, 59 and 38. So the whole side bows in and its chords shorten;
  the opening does not rack. A static solve of the fitted springs (far side held, 10 kN at the
  pole) shows the twin stiffer inward than that car (12.9 against 25.5 mm), so it is not soft
  springs. The door's strength along the car at the pole's plane was 2-4 times the converted
  cars' (639 kN against 143-330): its inner panel took the references' thickest sheet (a 5.5 mm
  hinge plate) over its whole area. `frame_fit.py FRAME_GAUGE_AREA=1` (off) gives a panel its
  gauge in the references' area-weighted range and lets the rest of the part's mass ride on it:
  the door inner 5.5 -> 1.54 mm, the score unchanged at 54 of 67 (four meshes), and the pole's
  door opening 161 -> 201 mm. The door props the opening; it does not pull it shut. Not adopted
  on its own.
- Parts over the references' mass (2026-12-03). The gauges at the most of the references'
  thinnest-to-thickest sheet put several parts far over the references' mass a car: the front
  rails 47 kg (references 10-23), upper rails 16 (3-6), front wheel houses 12 (1.3-4.7),
  headers 4-5 each (0.6-1.8), the door inners 47 (23-35). `frame_fit.py FRAME_MASS_CAP=1` (off)
  takes any part over the references' most down to it: a thinner gauge to their thinnest by
  area, then a member's own rings shrink about its path (at most to half). Drawn panels whose
  surfaces include their inner faces (fender, hood outer, wheel house) stop at the thinnest gauge
  still over. The fit's steel 472 -> 378 kg.
  On four fitted meshes it scores 44 of 67 (was 54): the lighter front crushes longer at lower
  deceleration (the 64 offset's 30 g against the references' 32-62), so less reaches the cabin
  and its door, roof and seam rows fall further below. Not adopted. The second twin's front
  matches its own reference's crush strength along the car at q = 1, with more steel than the
  converted cars carry, so the part table's mass bar and the twin's reference disagree there;
  the part table is from the converted cars only.
- The roof gauge on the references (2026-12-03): the node-beam reference's floor-to-roof gauge
  shortens 40-51 mm in the frontals, the converted cars' 1-203; the twin's 1-2 in every crash.
  The roof's carriers at the middle of the references' gauge dropped it 131 mm in the 56 wall
  (past every reference), at the most 1 mm: their place in the range is swept next.
  Swept (A-pillar, roof rail, headers, C-pillar together at q 0.6, 0.7, 0.8, 0.9; four fitted
  meshes each): medians 51, 51, 51 and 55 of 67 (q = 1: 54), the roof's frontal drop 2-7 mm in
  every one. The roof's carriers do not set it; the 131 mm drop measured before came with the
  sill, pillars and floor at the middle too. Nothing adopted: the frontal roof and door rows and
  the pole's door all follow how the lower cabin (sill, floor, hinge pillar) bends, which is the
  next thing to measure against the references (the side-bow gauges above, on every reference,
  in every crash) before another change.
- The lower cabin against every reference (2026-12-03, local gauges on copies: sill chord, belt
  line, the door ring's diagonals, roof rail, and in the pole the sill's halves, the width at the
  pole's station and the wheelbase split into front, sill and rear). Frontals: the twin's sill
  shortens 13, 29 and 40 mm in the 56 wall, 64 and 80 offsets; three of the four converted cars'
  30-192 (the offsets 116-192), so its lower cabin is too strong along the car, which is why
  the roof and the doors barely move. The 32 pole: the twin's struck wheelbase shortens 218 mm
  (converted cars 49-116, the node-beam reference 183): its sill 72 (reference 19, converted
  11-39), its rear (B-pillar foot to rear hub) 97 (reference 65), its width at the pole's station
  132 (reference 50, converted 34-313). The twin's sill keeps each half's length (4-5 mm) and
  folds at its middle; the converted mid-size car's dents 313 mm but stretches 24 mm and keeps
  its chord. Measured and ruled out: the door's own strength (above), the door's stops across to
  the console that the node-beam reference carries (added to a copy of the twin: the pole's door
  162 -> 134 mm, the belt line unchanged). What differs: strength across the car at depth. The
  node-beam reference is weaker than the twin in its outer 0.2 m and 1.2-1.6 times stronger at
  0.3-0.7 m in, so its side stops on its floor. The twin's rear structure is also light against
  the converted cars (rear wheel houses 3.4 kg against 11.5-23.6, rear floor 5.1 against
  12.8-19.9, no heel kick), though the node-beam reference has the same layout there. Next: the
  floor's strength across at depth (cross members and floor pan) on the twin against its
  reference, and whether the lower cabin's strength along the car (too strong in the frontals)
  and across it (too weak at the pole) can both come from the part table's ranges.
- The floor's cross members at the most of the references' gauge (2026-12-03, four fitted
  meshes): the pole's door 162 -> 84-91 mm at 32 km/h and 673 -> 447 at 80, as the measurement
  above predicts, but the frontals' door openings fall below every reference (the 56 wall's 57
  -> 31 mm) and the score to 46-47 of 67 (was 54). With the sill and tunnel lowered to 0.25-0.35
  of their range (inside the part table's mass) and the floor pan at its least as well: 45-47,
  the frontals' door rows unchanged. So the frontal door openings follow the floor's cross
  members too, not the sill along the car: a floor that holds the pole also holds the door ring
  square in a frontal. The references do both, so the twin's floor is missing a distinction the
  references have, not a gauge: the next step is where their floors are strong across (at the
  pole's station and the seat cross members) and where they yield in shear (the door ring's
  lower corners), measured on their meshes, before another change. Nothing adopted; the best
  build stays the 54 of 67.
- The hinge pillar in the references' area-weighted gauge (2026-12-03). At the middle of its
  thinnest-to-thickest sheet range it was 3.07 mm (a 5.35 mm hinge reinforcement sets the range's
  top) and over the references' mass; at 1.57 mm (the area range's most) it is 8.6 kg (references
  5.4-14.5). Four fitted meshes: 54, 54, 54, 55 (median 55; was 52-55, median 54), no energy
  created; the pictures of the 56 wall, 64 offset and 32 pole beside the node-beam reference look
  as before (the struck corner crumples, the cabin holds, the twin swings a little further round
  by rest). Adopted as the best build: inside the part table at no cost. With the door inner in
  its area range as well: also 55; with the floor's cross members at their most: 46 (as above).
- Where each floor is strong across (2026-12-03; a local table of yield across a plane in from
  the side, by station along the car and by height). The node-beam reference's strength across
  is spread along the whole door, low and at roof height (its roof bows). The twin's is lumped
  at its floor cross member and its rear cross member, with little between them, where the pole
  meets the door. So a stronger cross member helps the pole and squares the door ring in a
  frontal at once. Next: the floor and roof spread like the reference's (the floor pan's own
  strength across between the members, roof bows), within the part table's mass, measured with
  this table before any crash. (Figures in the local notes.)
- Roof bows (2026-12-03): one bow at the B-pillar station, then two (B-pillar and mid-roof), each
  a member across in the part table's gauge and inside its mass range, built on the best twin and
  scored on four fitted meshes. Neither raises the score (one bow: three rows lower; two: equal
  within noise). The pole door closes a little less, and the frontal cabin width at 80 km/h goes
  past the references'. Not kept. The roof rows that seemed to come inside the range with the bows
  were a gauge artifact. Adding the bows moved the nodes, so the roof gauge's floor end landed on
  another node, which drops in every crash. With each gauge end taken as the centroid of the three
  nearest nodes (`TWIN_GAUGE_SET=3`), the artifact goes and the two builds score the same. Lesson:
  a single-node gauge end can swing a row by tens of millimetres when a change reshuffles the
  nodes; before trusting a row that moved, check its ends with `CRASH_GAUGE_TRACE` and re-score
  with centroid ends. The spread across the roof is not what holds the pole door open; the
  floor's strength between the members is left to test.
- Gauge ends on the reference's own points (2026-12-03): `twin_gauges.py` takes
  `TWIN_GAUGE_FIT=K` (off). Each end becomes the subset of at most K of the twin's eight nearest
  nodes whose centroid lies nearest the reference's point. With K = 4 the ends land within
  25 mm of the reference's points; the nearest single node was up to 160 mm away on the door
  gauge, which then measured another chord. Measured this way, the best twin, the twin with two
  roof bows, and the twin with its floor cross members split into three at the same mass all
  score alike (within noise). The rows say the same of all three: in the frontals the door
  opening changes less than the references' least (the door ring is too stiff along the car), in
  the pole about twice their most (too weak across). Spreading the strength across, in the roof
  or the floor, does not change that.
- Where the struck side gives way in the pole (2026-12-03; local width gauges every 0.2 m along
  the car, sill and belt height, struck side to far side). At the pole's stations the reference's
  sill comes in about half as far as the twin's, and its belt and door come in further: the
  reference's door takes the pole and its sill holds, the twin's sill caves in between its two
  floor cross members. There the twin's floor carries almost nothing across: the floor's
  diagonals get their strength from their share of the cuts across the car (the frontal rule),
  which the straight chords take. A trial rule (each diagonal also cut normal to itself, its
  share of the open sheet there) raised them only to 1-2 kN, as a thin floor in compression
  should give (Winter's effective width), and pushed the along-car station force past its band;
  reverted. The reference's strength across there is beams set by hand, not a sheet's: in the
  converted cars it comes from members across the floor. Next: what the converted cars have
  across the floor under the front seat, against the twin's two members.
- Why the twin's sill caves in the pole (2026-12-03; a local table of each car's sill plastic
  moment in plan, from the beams crossing a plane across the car in the sill's zone, taken about
  their plastic neutral axis). Between the front wheel and the B-pillar the twin's sill holds a
  fraction of what every reference's does, while its sill section itself (a 95 x 145 mm box of
  1.6 mm steel) has a plastic moment in plan inside their range: the reduction loses it. Nodes
  stay at least 0.12 m apart (the solver's least beam, with margin), so a member narrower than
  that is one line of chords with no depth in plan. Hard points on both of the sill's walls
  cannot help (the second is dropped as too near the first; tried, reverted). The converted
  cars keep the moment because their sill zone (sill, body side, floor edge) is wider than the
  least beam and their nodes stagger across it. Next: the reduction gives a member narrower
  than the least beam its plastic moment in plan through the truss it forms with its nearest
  parallel chord (the collapse measure's 2 M_p / h, h that chord's distance), behind a switch,
  judged on the converted cars first (their rows must not move), then on the twin.
- The collapse measure bends a holding cell in one direction only (2026-12-03). A holding cell's
  bending couple is taken in the direction of its chords' largest separation. The twin's sill
  has two chords, its low and high nodes stacked one above the other, so it keeps its vertical
  bending and has none in plan. A trial that gave a one-chord holding cell a second chord
  (`FE_NARROW_TRUSS`, the nearest chord of its group within 0.25 m) changed nothing: only about
  60 of some 7,000 holding-cell shares had one chord, and the sill's had two. Reverted. The fix
  is a design change to the measure. Either each pair of a cell's chords carries the couple in
  its own direction, or a member whose chords lie on one line gets a chord off it, at the depth
  the least beam allows. Then the converted cars' rows must hold before the twin is judged.
- A holding cell's bending about its chords' line (`FE_PLAN_COUPLE=1`, off by default;
  `fe_import/strength_plan.rs`, 2026-12-03). When the chords sharing a holding cell lie on one
  line through the section, the cell's plastic moment about that line is carried as a couple
  by the nearest chord of its group off the line (within 0.25 m) and its own chords. On the
  twin it gives the sill its section's moment in plan at most stations between the wheel and
  the B-pillar (from about a fifth of it). The along-car station force stays in its band. The
  score is unchanged (51 of 67 with fitted gauge ends), and the pole door closes a little
  (117 to 104 mm at 32 km/h), so the sill's bending was one cause but not the main one. In
  the pole both cars do about the same plastic work, but the twin's side yields over about
  twice the intrusion: its side holds about half the reference's force. Before this switch
  could become a default, the converted cars' rows must be shown unmoved with it on.
- The pole's door row is a V-fold of the sill, not the door gauge (2026-12-03). A trace of the
  door gauge and of widths across the car (`CRASH_GAUGE_TRACE`) shows that the gauge's front
  end hardly moves in. Its rear end moves in as far as the middle of the sill, and the
  opening shortens by 0.13 m at 150 ms, then springs back to about 20 mm. The sill folds into
  a V at the pole and pulls the pillars together. The bounce itself is inside the references'
  range (kinetic energy kept after the pole, peak pole force, residual crush), and the
  collision skin is as coarse as theirs (triangle and open-edge counts): the crash pictures
  draw the collision skin, not the drawn body.
- Why the sill folds (a cut across the car at the pole line, along-car beams by height and
  lateral position). The reference's sill is carried on lines of nodes about 0.05 m apart
  across the car. Its door's bottom edge is strong along the car and tied to the sill by
  strong beams, so door and sill bend in plan together. The twin's door is one line of nodes
  deep, and its bottom edge holds almost nothing along the car (the force sits at the
  intrusion beam's height). The door reaches the sill only through compression-only stops,
  and the sill is one vertical line of chords. Both members are narrower than the least
  beam (0.12 m), so the reduction cannot give either of them two walls. Next: a member whose
  section is narrower than the least beam keeps its two walls as lines of nodes
  (default-off, judged on the converted cars first). The door's bottom edge gets its hem and
  inner flange as a chord, and the door bottom joins the sill where the two really touch.
- The twin's door inner took its references' thickest sheet over the whole panel (q = 1 of
  their thinnest-to-thickest range: a hinge plate's gauge), which puts more steel in it than
  any reference door inner carries. Held inside the part table, the twin gets worse, not
  better. With the inner at its area-weighted gauge (`FRAME_GAUGE_AREA=1`) the score is the
  same and the pole door moves more. With every part's mass capped at the references' most
  (`FRAME_MASS_CAP=1`, which also cuts the front rails, hood and fenders to about half) the
  score falls by 7. So the twin's door row is not a gauge question: the door has to carry the
  pole, and the twin's door cannot. Its outer bottom edge, a chord along the car, gets a
  brace's share (the partition gives the outer sheet's low steel to other chords), and the
  twin has about twice the converted cars' count of chords that get no steel (265 against
  93 to 158). Next: why the partition leaves the door's bottom chord without its steel.
- Three changes leave the twin's pole door row where it is (2026-12-03). A sill section
  widened past the least beam, so it reduces to two lines of nodes (a measured bound, not
  adopted), raises the score by two or three rows, but the door is unchanged. The door's thin
  skins hold what any thin panel holds before buckling, as on the converted cars, so the door
  bottom is not singled out either. On the converted cars the plan couple
  (`FE_PLAN_COUPLE=1`) moves the offset crash's rows past their bars (roof drop, door
  opening, wheelbase), with nothing moved in the side crashes, so it stays off. The sill is
  propped across the car at the pole's station by a floor cross member. The traces show the
  struck side swinging in as a whole behind the hinge pillar, its rear moving forward, rather
  than folding at the pole. Next: the side's motion relative to a rigid fit of the untouched
  structure, both cars, from the first touch.
- The references' pole door row is sound: reduced afresh as four meshes, the converted cars
  repeat their stored values within about 12 mm. Measured with gauges across the car at sill
  and belt height every 0.2 m: in every reference the belt line goes in at least as far as
  the sill. In the twin the sill goes in about twice as far as the belt, over a longer
  stretch behind the pole, and a side bent that way closes the door opening. A sill widened
  to two lines of nodes goes in just as far, so the low side's give is not in the sill's
  section. Next: what holds the twin's low side across the car between the floor cross
  members, against what holds a converted car's, and why the twin's belt is stiffer.
- Two more bounds leave the twin's low side as soft (2026-12-03). The door inner at its
  area-weighted gauge brings the twin's belt line into the references' range, but the sill
  goes in further. The floor's diagonals in the bay behind the pole, raised to the compact
  reference's strength, change nothing. The compact reference also carries the cabin's width
  with compression-only struts across the floor, seat to seat and door to floor. The converted
  cars have no such struts, and their sills still go in about two thirds as far as the
  twin's. Next: which beams yield, and where, in the pole crash, twin against a converted car
  (a per-beam plastic work map), before any further change.
- A floor member running along the car (frame map `"floor_cross_member#long"`, the second
  member of one catalog part, mirrored like every member) between the 1.3 m cross member
  and the rear seat cuts the pole's door row by about a seventh and moves two more rows
  inside the references' range. The row is still about twice the references' widest, so
  the floor is one cause, not the whole one.
- With the floor member along the car in place, the floor's cross members at the thinnest of the
  references' sheet range (still inside the part table) bring four more rows of the fast frontal
  and offset crashes inside the references' range; the same change without that member made the
  twin worse. The pictures match the previous best's; adopted as the best build. The pole's door
  row did not move: the side still folds between the hinge pillar and a B-pillar station that
  hardly goes in, where the references' goes in with the door. A door inner at the references'
  area gauge (a door a third as strong along the car) made the pole's door row worse and left the
  frontal doors as they were, so the door's strength is not the cause of either.
- A one-part gauge sweep from the best build (sill, B-pillar, roof rail, A-pillar and floor pan, each
  at the references' thinnest or thickest) moves the pole's door row by at most a few millimetres
  and never inside the references' range: the pole is not a gauge question. A sill narrower than the
  reduction's least beam length is one line of nodes across, so it carries no bending in plan (about
  a tenth of its section's plastic moment); the references' sides go in as a whole while the twin's
  bends between held ends. The reduction's plan couple (`FE_PLAN_COUPLE`, off) gives that bending
  back but also moves the converted cars' offset rows, so it is to be judged against real crash-test
  data on the converted cars before it is used for anything.
- At rest, the skin's coverage was lost at the panels' edges, not their shape. The fitter's panel
  grid has 5 cm cells capped at 40 points a side, so a 4 m body side got 10 cm cells, and the
  reference's surface within about a cell of each outline was not covered: medians 0-6 mm but
  95th percentiles of 32-82 mm on the body sides, rear panel, doors and door glass. `FIT_CELL=M`
  (off by default) sets the cell and raises the cap to keep it over 4 m: at 12.5 mm, 17 of the
  18 outer skin parts pass the shape check (the front bumper cover, which wraps the corners,
  is left at 37 mm). A reference summary must carry its real tyre: one with the rim's radius
  stood 0.1 m low on the ground and failed every part.
- The skin's grid resolution moves the physics: the whole skin refitted on 12.5 mm cells changed
  the reduction's nodes, and the twin lost five rows and gained two. The look at rest is therefore
  judged on the drawn grid (`FIT_DRAW_CELL`, which the kit draws from and the physics never reads):
  `shape.py --fit FIT --drawn` scores each panel's drawn grid. Drawn grids at 12.5 mm grafted onto
  an unchanged fit: 13 of 18 outer skin parts pass, the physics unchanged.
- The build's folder hash now covers the drawn mesh (`car.sh`): two fits with the same physics
  and different drawn grids shared one folder, and the drawn renders showed the first one's mesh.
- The sill's section held by declared nodes (`FRAME_SECTION_POINTS=sill`, off by default: nodes
  on the section's outline every 0.5 m; `FRAME_SECTION_CORNERS=1` all four corners) is the
  second try at the sill's bending in plan. Its two walls across the car cut the pole's door
  row by about a quarter and the side then goes in as a whole near the hinge pillar, as the
  references' do; but the frontal and offset crashes stiffen (less crush, pitch and door
  change) and twelve rows leave the references' range. Four corners change neither. Not
  adopted. Two tries, so the next step is the measurement named above: which beams yield, and
  where, in the pole crash, twin against a converted car.
- Where each car yields in the pole crash (`CRASH_BEAM_WORK=FILE`, off by default: every beam's
  ends, names and plastic work at the end of a `crash_ref` run). The twin's struck side does two
  thirds of its work in one 0.25 m station at the pole, low and mid height, and almost none above
  the belt; the converted cars' spreads over 1.25-1.5 m along the low side, and their roof rails
  and upper pillars yield over six stations. The twin's hardest-working beams are the floor's,
  from one sill node at the pole: the sill is one line of nodes, three segments through the
  cabin (the converted cars' 9-13, on two or three lines), so it pushes the floor across the car
  at that node instead of carrying the pole's load along to the pillars. The sill-to-floor
  strength matches in total but is held by a few strong beams (median 1.5 kN against 5-8).
  Node counts by region match the converted cars', so the cause is the sill's lines and how its
  strength is shared, not the count. The sill held on two lines (above) does not raise its
  capacity across a cut, so the stiffer frontal crashes it brings are not the sill's own
  strength: whether they are the node reshuffle (the robustness test of the plan's step 3) is
  the next check.
- The crash metrics' zones of the twin follow the compact reference's (none: front 30 % and rear
  25 % of the length by position), so the twin's door and other zones are always empty; compare
  the twin with a converted car by zone only after giving both the same zones.
- The sill on two lines, judged with the rest of the car's nodes held (`FRAME_PIN_NODES=COARSE_JSON`,
  off by default, a measurement: an earlier build's body nodes declared on the fitted parts nearest
  them; the two builds then differ only at the sill and two floor nodes): three to four more rows
  inside the references' range, the pole's door row down by about a third, the far door's by a
  quarter. Unpinned, the same sill points moved roof, B-pillar and front-structure nodes by 5-22 cm
  and the twin lost twelve rows. The node placement is global: the same physics with nodes placed
  differently scores anywhere in a band of about twelve rows (of 67), so the best build's count is
  partly a lucky placement, and a single switch judged by rows is judged inside that noise. The
  placement has to be made local (the plan's step 3: a change at one place leaves the nodes
  elsewhere where they were) before rows are compared again. Pinning is not that: snapped onto the
  fitted sheets, about a third of the earlier build's body nodes are not kept.
- Correction: the "sill on two lines" never had two lines. The placement keeps nodes at least
  0.12 m apart (`MIN_SEP`) and the sill is 95 mm wide, so of the two walls' points one is always
  skipped; what the section points added were nodes on the sill's outer wall halfway between its
  stations, bays of about 0.24 m under the door instead of 0.48 m. A 1 % gauge change on any of
  four parts moves no node and the rows by no more than the four meshes' own spread (55-59), so
  the gauges are robust; only added seeds reshuffle.
- Local hard points (`fe_import::local_points`): a kit hard point named `local_...` (a fitted
  part's `local_points`; `FRAME_SECTION_LOCAL=1` puts the section points there) is added without
  moving the car's other nodes. The nodes are placed once without them, then again with them
  first and the first placement's nodes after, and the group's count grows by the points taken.
  A car without local points is placed as before. The sill's stations added this way change
  only the sill (two nodes added under the door, its end nodes 9-11 cm onto its end stations).
  With the placement held, the finer sill shortens the pole's door row from about 100 to 75 mm
  and loses about five rows elsewhere: in the frontal and offset crashes the far door's
  opening, the pitch and the seams then change less than the references'. The finer sill is
  not adopted; the pole needs a cause that does not stiffen the cabin in a frontal crash.
- Energy created, best build, six crashes on four meshes (24 runs): at most 2.8 J, 0.001 % of the
  crash's plastic work; the references' own runs reach 0.26 %. The row passes everywhere.
- Two more pole measurements (beam work from `CRASH_BEAM_WORK`). Beams running across the car do
  little work in any car (at most about 1 kJ a 0.25 m station, twin and converted cars alike),
  so the difference is not the cross-car structure giving way: in the references the side
  itself yields along about 1.5 m and up to the roof rail, in the twin the side holds and the
  floor yields at one node. The door's ties differ: the converted cars' front doors reach within
  11-15 cm of the roof, with the upper hinge at about 1.1 m and the window frame held to the roof
  rail; the twin's door (fitted to the compact reference's, whose door is also low: 12 of 13
  nodes at 0.30-0.74 m) is a lower inner panel to the belt and a 0.9 mm outer skin above it, and
  the catalog has no door window frame. A window frame part (a closed section round the glass,
  joined to the door inner and resting on the roof rail and both pillars) is the next catalog
  part the mid-size twin needs; it is not a fix to try on the compact twin, whose reference has
  none.
- The offset crash at 64 km/h shows the pole's signature. Above 0.9 m (A-pillar, cowl top, roof
  rail) the twin yields almost nothing, where the converted cars yield 0.6-4 kJ a 0.25 m station
  from 0.5 to 2.25 m behind the front; low on the struck side the twin puts 56 kJ into two
  stations, the references spread it over three or four. Its yaw is inside the references'
  (31 degrees against 10-45). The twin's upper beams are two to four times as strong in sum as
  the converted cars' (its A-pillar, roof rail, headers and C-pillar at the thickest of the
  references' sheet range, the roof rail a 100 mm box), but all five at the middle of the range,
  or at its thinnest, lose three to eight rows and leave the pole's door row where it was: the
  upper structure is hardly loaded, so its strength is not the cause. Next: the joins and paths
  that carry load from the front structure and the door ring into the A-pillar and roof rail
  (where the upper rail, cowl and hinge pillar meet the A-pillar, and the door's ties above the
  belt), twin against a converted car.
- Through a cut across the car at the A-pillar's foot, the twin's structure below 0.6 m can carry
  two to four times the converted cars' force along the car (814-1582 kN against 265-748); the
  band from 0.6 to 0.9 m and the A-pillar above it carry about the same in all. The front rail
  makes most of it, and the earlier one-part sweep holds it there (a mid-range rail loses twelve
  rows). The twin's A-pillar foot is 1.41 m behind its front, the converted cars' 0.96-1.08 m:
  the twin keeps its reference's long front, so its crush stays ahead of the cabin.
- Twin against its own reference (the compact car) row by row: the decelerations match (peak
  49 g against 49 at 56 km/h, 70 against 65 at 80; mean and pulse length alike), and the mass,
  the centre of mass (0.48 against 0.50 m up, 0.10 m further back) and the pitch inertia match.
  The bumper beam sits below the centre of mass in both. Still the twin pitches 4-7 degrees less
  in every frontal crash (-0.8 against 5.6 at 56 km/h), crushes 30-40 % more, and its far door in
  the offset and its door in the pole move 4-5 times as far or as little as the reference's. The
  pitch is not the force or the mass; next is a trace of pitch over time beside the front
  wheels' path (whether the wheel is driven back into the sill and hinge pillar, the reference's
  "wheel at sill" moment).
- The pitch traced (`CRASH_PITCH_TRACE=1`: pitch and the centre of mass's height at every
  sample, to stderr; the compact reference on its real tyres). At 56 km/h into the wall both
  start with the centre of mass 0.507 m up. The reference dives to 5.6 degrees by 55 ms after
  contact, its rear lifting 47 mm on its suspension, and its centre of mass then rises 2 cm
  above where it started. The twin first pitches nose up (-0.8 degrees, 20 ms after contact),
  stays under 0.6 degrees, and its centre of mass sinks 6 cm and stays there. Two causes
  ruled out:
  - The height of the yield. Plastic work in the front 1.2 m, weighted by height, sits at
    0.511 m in the twin and 0.509 m in the reference. The twin's is bunched at the bumper
    beam's height (41 % between 0.3 and 0.4 m) and the reference's spread from 0.2 to 0.7 m,
    but the mean is the same.
  - The hubs. With contact on for the twin's front hub nodes, the crush, pitch and centre of
    mass were identical to three decimals: the crush does not reach them.
  The reference's crush stops at 0.47 m, about where its tyre begins; the twin's runs on to
  0.64 m. The tyre is not the difference here, though: both cars run raycast wheels in this
  harness.
  What differs is the suspension. The reference's hub rides on node-beam arms with travel,
  while the twin's hub is held to the body by stiff links and the raycast wheel owns all the
  travel, so a gauge from hub to body reads the reference's travel and nothing in the twin.
  Next: each raycast wheel's compression over time beside the reference's arm travel.
- The missing dive was the fit, not the suspension (2026-12-03). `CRASH_WHEEL_TRACE=1` showed
  both cars on raycast springs of the same rate. The reference's front springs compress 13 cm
  as it dives; the twin's first extend 3.5 cm (nose up). At the wall the reference meets the
  barrier with 19-25 nodes from 0.21 to 0.70 m up, the twin with 10-17 from 0.35 m. The
  twin's bumper beam was 0.14 m along the car and 0.045 m tall where the references' stand
  0.12-0.16 m tall. The sections table cuts a cross member across x, so its w is the vertical
  size, and its description said w ran along the car. `frame_fit.py` followed the description
  and turned every member across the car a quarter: both bumper beams, the radiator support,
  the headers, the cowl and the floor and rear cross members. Fixed in the tool and the table's
  text. Mass is unchanged.
  - With the sections right and every part's gauge at the middle of the references' range (no
    part chosen by hand), the twin dives in every frontal crash inside the references' range:
    4.2 degrees at the 56 wall (its reference 5.6), 4.4 in the 64 offset, 7.0 at the 80 wall,
    5.9 in the 80 offset (before: -0.8, 2.4, -1.1, 1.7). The wall crush is 0.75 m (was 0.64).
  - It scores 47-49 of 67 against the old build's 58: the roof hardly moves (2-5 mm against
    the references' 9-200), the pole's doors open 159 and 91 mm (21-55, 14-69), and the cabin
    widens 167 mm at the 80 wall (to 111).
  - The old build's gauges were found by a search on the turned sections, and on the corrected
    ones they score 43-47. A grid over the roof carriers and the side ring follows.
  - The grid (roof carriers at 0, 0.25 and 0.5 of the range; sill, B-pillar, hinge pillar and
    door at 0.5, 0.75 and 1.0): every build scores 44-50, inside the placement noise. The roof
    drops 1-3 mm in all of them, whatever the roof's gauge; the compact reference drops 40-64 mm
    in every frontal crash, the converted cars 1-203. The roof is not loaded, so its strength is
    not the lever.
  - Strength along the car (`plane_strength.py`): the corrected twin carries 744, 865 and 907 kN
    at 0.45, 0.30 and 0 m ahead of the front axle, and about 1,300-1,600 kN behind it. Its
    reference carries 1,511, 1,355 and 5,395 kN, and about 8,000 behind. The reference's sums
    are its beams' own deform values, not steel, so the ratio is a direction, not a target. The
    twin crushes 0.75 m into the wall against 0.47: its front takes the crash before the cabin
    and roof are loaded.
  - The corrected build with every gauge at the middle is the new baseline: no part is set by
    hand, pitch is inside in every crash, and no energy is created. The old best (58 of 67) was
    found on turned sections and is retired. Next: the load path from the front rails and
    cowl into the hinge pillar and A-pillar, the strength between the front axle and the
    firewall.
- Where the front is weak (strength across planes, body steel only, the same reduction rule for
  every car). From 0.15 to 0.45 m behind the front axle, in the front rails' band (0.25-0.50 m
  out from the centre line, 0.2-0.4 m up), the twin carries 113-151 kN, the converted cars
  463-998. The twin's rail beams each carry 10-30 kN, together about the rail's own
  Abramowicz-Jones crush force (about 70 kN at its section), which is right for that section.
  The converted cars' rails there are rail and torque box together: the references' torque
  boxes weigh 13-20 kg a pair, the twin's 1.7 kg (a small panel through four frame nodes). The
  twin's front rail weighs 30 kg (references 10-23) because its member runs on under the floor
  at the rail's own small section.
  - Nodes along the front rails (`FRAME_SECTION_POINTS=front_rail FRAME_SECTION_LOCAL=1`,
    every 0.5 m; the two walls are 6.5 cm apart, inside the 12 cm least spacing, so they merge
    into one line): 52-54 of 67 (47-49 without), no energy created. Pictures beside the
    reference: in the 64 offset the front folds up at the hood as the reference's does, and at
    the 80 wall it ends nose low as the reference's does. Adopted as the baseline (local).
    With all four corners (`FRAME_SECTION_CORNERS=1`) 48-50; as plain points (not local) 46-53.
  - Still out: the roof (3-24 mm against 14-341), the pole's doors (196 and 99 mm), the pole's
    side crush and seams, and the 64 offset's pitch (1.8 against 2.5). Next: the rail root and
    torque boxes as their own part at the references' mass, so the rail's load reaches the
    sills and floor.
  - The torque box as a member from the rail root out to the sill's front end, through the same
    frame nodes, with the parts table's section (3.6 kg a side, 7.3 a pair against 13-20; the
    plate it replaced 0.9 a side): 41-43 of 67. The cabin widens 155-257 mm in the frontal
    crashes (references to 142) and the decelerations fall just under range. Not adopted. It
    adds plain points (the whole car is placed again, a band of about twelve rows), so the next
    try places it as local points and checks the cabin width's trace first.
- Correction (gauge placement). `TWIN_GAUGE_FIT=4`, given as an argument to the variant script,
  went only to the frame fit and never reached the crash scoring, so the grid, the rail points
  and the torque box above were scored with one-node gauges, often on the collision skin's own
  nodes, which flap (a cabin-width end swung 50 mm between samples). Scored again with it set
  for scoring: every gauge at the middle 50-52 of 67; with rail points 55-57; with rail points
  and gauge ends on structure nodes only (`TWIN_GAUGE_FRAME=1`, new, off by default) 55-57; the
  torque box as a member, same ends, 49-52. Rail points with structure-only ends are the
  baseline. The 47-49 and 52-54 above were measured on the flapping ends.
  - Still out on the baseline (first mesh, 57 of 67): the pole's door openings (168 and 79 mm
    against 21-55 and 14-69), crush (76 mm, to 48) and seams (102, to 55); the cabin widens 146
    mm at the 80 wall (to 111); the 64 offset's pitch 1.8 (from 2.5); at 80 km/h the side's
    door opening 511 (to 338) and seams 184 (to 151).
- The pole's door opening (structure-only gauge ends). Along the car the baseline narrows at
  most 381 mm at sill height and 306 at the belt; the converted cars 125-450 and 297-563. The
  side is not too soft as a whole, yet its door opening changes 168 mm against 21-55: the sill
  and belt fold into a V between the pillars and pull them together.
  - Nodes on the sill's two walls as well (`FRAME_SECTION_POINTS=front_rail,sill`, local):
    52-56 of 67. In the pole the door opening falls to 74 mm (from 168), crush to 58 (from 76),
    seams to 80 (from 102), all still out; the 80 km/h side and the cabin width at 80 stay out.
    With the B-pillar's walls too: 49-52, the doors then open less than the references' in
    other crashes. With the sill's four corners: 49-54, and a 17 degree pitch in one crash.
  - Outlines behind the pole (baseline and sill points beside the compact reference) show no
    difference between the two twins that the eye can name; both tear the side's panels out
    where the reference's side stays whole. Not adopted: the score is inside the placement
    noise and the pictures do not decide it. Next: where the twin's side panels separate
    (seams and fastening at the door ring), against the reference's.
- Why the pole's door opening is large (traces: `CRASH_GAUGE_TRACE=door_left` now prints both
  ends, `CRASH_SEAM_TRACE=1` each seam pair, both off by default). The twin's opening closes
  164 mm at 160 ms and springs back to 20 mm by 224 ms: an elastic swing, not a fold that
  stays. The B-pillar's end slides 83 mm forward with the car while the pole holds it across;
  in the compact reference it moves 20 mm and the opening rings within 25 mm. No fastening
  opens in either car; the seam p90 is the struck door's lower rear corner pushed in (134 mm)
  and two collision-skin nodes (101, 117).
  - The door's own hinges and latch are the converted cars' in kind and within 60-70 % in
    spring. The aperture is not: across a plane at mid-door, struck side, the band 0-0.4 m above
    the ground (sill and floor edge) carries 4-5 MN of axial stiffness (spring times length) in
    the twin, 9-17 in the converted car and 20-29 in the compact reference; the door's band
    carries as much as theirs. The twin's sill is one node line (b29-b30-b31, 0.48 m apart, one
    beam of 3.6 MN/m across the plane) with an inboard line of light nodes (0.9-1.6 kg, 13 cm
    apart, 17-24 beams each, so the 2 kHz budget gives each beam 0.5-0.6 MN/m); the converted
    car's sill is about ten nodes of 2-6 kg in two or three lines, 22 beams across the plane at
    1.2-2 MN/m. Node mass in the band is alike in all three cars (39-51 kg).
  - Nodes on the sill's walls raise the band only to 5.1 MN; their gain in the pole came from
    bending across the car. The axial path along the low side is the open question: what the
    references' extra lines are (sill inner and outer, floor edge, seat cross-member feet) and
    whether the twin's sill and floor-edge parts give the reduction steel for them.
  - Where the low lines come from. The converted car's low side has four lines along the car,
    nodes every 0.35-0.4 m: the sill's two walls 13 cm apart (its box closed by the body side
    outer) and two floor lines. The twin's sill is 9.5 cm across its walls; its body side outer
    lies on the sill's outer wall (0.73-0.79 m out against the wall's 0.76-0.79), so the closed
    box is about 11 cm, under the reduction's 12 cm least spacing, and the walls merge into one
    line whether placed on the sill or on the body side (tried: walls on the body side's sheet,
    51-54 of 67, the band's stiffness unchanged; with the B-pillar and hinge pillar's walls too,
    44-49). The twin's side-ring steel is inside the references' range (101 kg against
    87-127). Not adopted; the option was removed. The narrower box follows the compact
    reference's sill, whose own stiffness along the low side comes from long hinge and floor
    beams spanning the door opening, which a reduction from steel does not make.
- The pole's swing is the whole side bending, not a local crush: along the struck side each
  sill and roof-rail segment changes 4-9 mm while the whole sill shortens 75 mm and the whole
  roof rail 88 mm. Bending stiffness across planes (sum of spring times length times the
  offset squared): the twin's cabin is like its compact reference's in plan (30-37 against
  35-40 MN m2), its front from 0.2 to 0.8 m behind the axle a third to a half (8-10 against
  21-25), its vertical bending a third to a half everywhere ahead of the B-pillar. Both are
  weak behind the B-pillar. The reference ties the strut tower to the hinge pillar's top and
  the cowl with stiff beams; the twin's upper rail (twice the references' steel) is one line
  with no node at the strut tower, and its beams yield at 8 kN.
  - Nodes on the upper rail's walls as well (local): 50-51 of 67; with the A-pillar and hinge
    pillar too, 51-54. The pole's door opening falls only to 102-119 mm, the cabin width at
    80 km/h comes inside (112 against 111), and the frontal crashes' doors now open less than
    the references'. Not adopted. The strut towers (2.1 kg against 4.9-7.7) and torque boxes
    (1.7 against 13-20) remain under the references' range.
- The front's steel by group is inside the references' range (rail with crash box and root
  31.7 kg against 29-37.5; wheel house with strut tower 10.7 against 6.1-11.6), but placed
  otherwise: the twin's rail runs on under the floor to 1.3 m behind the axle (30 kg against
  10-22) and its torque box is a plate (1.7 against 13-20), so the front's load turns inboard
  under the floor where the references' turns out into the sill.
  - Rail ended at its root, the run under the floor kept as the floor's longitudinal, the
    torque box as a member to the sill: 52-55 of 67 (rail 18.7 kg, torque box 7.3, but the
    floor members 28.6 against 8.7-16.8). Without the run under the floor: 49-51. With every
    part's mass fitted to the middle of the references' range as well: 42-43 (the doors then
    hardly move in any crash). The pole's door opening stays 107-127 mm in all of them, the
    roof is loaded in some (115-242 mm, past the references' most). Not adopted.
  - The door's gauge ends lie within a few cm of the compact reference's, and the door beam
    follows its nodes (0.83-1.85 m behind the axle at the outer skin). Every change to the
    front, sill or pillars tried so far leaves the pole's door opening at 70-170 mm against
    21-55. Next: the door's own compression path between the hinge pillar and the B-pillar
    (where the door beam's ends bear on the pillars), which the compact reference makes with
    hinge beams spanning the door.
- The mid-size twin refitted by the current `fit.py` and `fit_lumps.py` (its old fit no
  longer builds: the steering lump had no mounts): 52-53 of 67 on four meshes. Out of range:
  pitch in the frontals (10-15 degrees, past the references'); the 32 km/h pole too soft (roof
  drop, cabin width, side crush, crush); fastenings 66 against 75-110; the 80 km/h offset's
  right door.
  - Energy created, 127 J (0.23 % of the initial energy) in the 32 km/h pole on one mesh.
    `CRASH_ENERGY_TRACE=1` (off, a measurement) prints each new largest rise and when: 67 J
    at 0.348 s and 127 J at 0.352 s, the samples where the two right wheels land with their
    axle partners compressed 91-93 mm. That is the anti-roll bar switched on at a landing,
    its energy appearing in one step (`explicit_bar.rs`; the same mechanism measured on the
    converted car). With the series bar (`RUBBLE_SERIES_BAR=1`) no crash on any mesh gains
    energy except the 80 km/h offset, 57-67 J (0.02 %, under the bar; 250-300 J without the
    series bar). Not the twin's structure: the row passes with the series bar, which stays
    off by default here.
- The mid-size twin's fastenings, 66 against the references' 75-110 (the measured car's 75).
  Break groups compared one for one: the twin's bumper covers had 2 front and 5 rear bolt
  places (the measured car 7 and 8: its cover is held at the radiator support's middle, both
  lamps, both fenders), its engine 3 mounts (5), its steering 3 (4), no battery (2 mounts),
  and 4 more subframe mounts. The twin's cover was bolted only where it touches the body.
  - `fit_lumps.py` with GROUPS.json now also writes `covers`: each bumper cover's group's join
    points to the body clustered within 0.2 m, as the reduction makes a bumper's bolts. Fit
    parameter `cover_places` (off by default; `cover_reach`, 0.2 m, spans the lamps the
    measured car holds there) bolts the twin's cover at those places too (`kit::lumps::bolt_covers`).
    Alone: 5 front and 8 rear places, 72 fastenings, 50-51 of 67 (52-53). The roof rows moved
    most, but the roof over the cabin's middle measured without gauges (`roofdrop.py`) moved
    20-50 mm at most: the added places moved the reduction's nodes and the roof gauge's end
    with them (b42l to b45l).
  - With the lumps fitted from the reduction's own groups as well (GROUPS.json; one powertrain
    of 3 mounts, steering 2, each subframe 4): 53-54 of 67, the pitch now inside or at the edge
    in the frontals (56 wall 6.6 degrees against 10.3; range to 6.2; the 64 offset inside), and
    66 fastenings again (fewer lump mounts). After the 56 wall it sits nearly level, as the
    measured car does, where the previous build sat nose-down with its rear raised. Adopted
    as the working build. The front cover still parts in two flaps where the measured car's
    crumples whole.
  - Not adopted: closure places as well, 52-54 (the misses turn to too little: seams, doors);
    LUMP_SPLIT (the battery its own block, 68 fastenings), 48-49.
  - The engine on the subframe as the measured car's is (four low mounts and one to the body;
    the twin's hung from the body by three high ones): `LUMP_ON_LUMP=1 LUMP_FRAME=1` with the
    covers, 56-57 of 67, 70 fastenings; the 80 offset comes inside whole. Without the frame,
    52-53.
- The card is now scored with the anti-roll bar's series rule on for every car, the references
  included (`RUBBLE_SERIES_BAR=1`; the bar's default stays off elsewhere). With the bar off, a
  wheel landing with its axle's other wheel compressed switches the bar on with its energy
  in one step: 456-473 J (0.2 %) in this twin's 64 offset on every mesh, 0.07-0.09 % in two of
  the converted cars. With the rule the converted cars' rows move a few mm at most and their
  created energy is 0-0.01 %; the compact reference keeps 0.10-0.26 % (not the bar). The twin
  above, on the same four meshes: 56-57 of 67, no energy created in any crash (most 0.02 %).
  Out: fastenings 70 (75-110); pitch in the 56 and 80 walls (8.8 and 13.7 against 6.5 and
  11.2); the 32 pole too soft (crush 99 against 48, roof gauge 451 against 188, side crush 624
  against 609; the roof over the cabin's middle rises against the floor: the floor folds
  down); the 80 wall's side crush and the 80 pole's roof gauge. Pictures beside the measured
  car: alike in the wall, offset and pole, except the front cover, which parts in two and
  drops where the measured car's holds whole, and the front door, which leans in its opening
  after the pole.
- The 32 pole's floor fold, measured (`fold_x.py`, local: axial stiffness and bending, sum of
  k L cos^2 and of k L cos^2 (y - yc)^2, of the beams crossing planes x = const over the cabin
  below 0.55 m). Between the sill's walls (0.7-0.8 m out) the twin carried 6.0 and 3.9 MN
  against the measured car's 11.0 and 8.1, and bent a third to a half as stiffly. Both have the
  sill's steel there (the twin's sill 0.19-0.47 m up); the twin's nodes were not: the measured
  car has a node line along the sill's outer bottom (0.24 m up), the twin's outer line sat at
  mid height (0.32-0.46), and member joints seeded only the sill's inner wall.
  - `joint_ends` (both ends of each joint's weld run): 46-48 of 67. Not adopted.
  - Fit parameter `sill_corners` (off by default; `kit::sill_corners`): at each member joint on
    the sill, a hard point at the sill's outermost, lowest point at that station (19, at
    0.80 m out, 0.22-0.25 up). The planes now carry 12.0 and 7.7 MN and bend 0.078 and 0.044
    MN m2 (measured car 11.0 and 8.1; 0.049 and 0.060). The pole's crush comes inside (99 to
    inside 48 mm) and its side crush too; the floor's drop against the roof at the deepest
    moment, measured without gauges, 207 mm (243; measured car 72). 54-55 of 67 (56-57): what
    left the range sits at its edge (80 offset 80.3 g against 78.8, the pole's door 21.2 mm
    against 21.4, the 56 wall's side crush 15.8 against 19.6). Adopted: the floor's steel now
    has its nodes where the measured car's does. Pictures: alike to the eye at this scale; the
    front cover's two flaps remain the plainest difference in every crash.
- The front cover's "two flaps" are there at rest, before any crash: both cars' covers have
  20 nodes, but the measured car's include its lower front edge (0.27 m up, 0.51 m either side)
  and the twin's do not; it has a node at each lower side instead, far back (0.20 m up, 0.57
  m ahead of the axle), and the triangles between make a notch across the cover's front. So it
  is where the reduction puts the cover's nodes on the twin's fitted cover, not how the cover
  is fastened or crushes. Next: the fitted cover's lower edge against the measured cover's,
  station by station, then its skin nodes.
- Fastenings, 70 (75-110), counted by kind against the measured car: engine mounts 7 (5),
  front cover places 5 (7), front subframe mounts 4 (5), steering 2 (4), battery none (2).
  The steering is the reduction's own asymmetry: a rack with no join to the body gets the four
  corners of its box as mounts unclustered, while the twin's rack, bolted at the same four
  corners, has its joins clustered within 0.15 m, and the corners 0.13 m apart along the car
  become two. The kit holds every block, so it is not matched by leaving the rack loose.
- The front cover's flaps, found: the measured car's cover group holds its foam absorber,
  lamps and two corner brackets (8.9 kg), and the reduction places the cover's fill nodes by
  the group's shape (a candidate where two parts meet weighs 1.4 times one on the cover alone).
  The twin's `CARRIED=1` spread that mass evenly over its cover, so its group was the cover's
  shape alone and the fill went to the lower sides, far back. The fitted cover itself matches:
  1.18 m2 in both, by region within 0.03 m2. `fit_lumps.py CARRIED=parts` writes each carried
  part's box and mass (`cover_parts`). The kit (`lumps::cover_parts`) makes each a light
  plastic box over its measured extent, bonded to the cover at its four nearest corners. The
  cover's bolt places then take the nearest of the cover and its parts (a lamp is bolted where
  it is). Off unless a lumps file has `cover_parts`. Cover nodes: one at the foam's lower
  front corner (0.40 m out, 0.41 m up; measured car 0.51 and 0.39), none far back; 24 nodes
  (20), the lamp boxes' tops taking four. 54-58 of 67 (54-55). The 56 wall's side crush, the
  pole's door and the 80 km/h wall's side crush came inside. Fastenings 72 (75-110). The 80
  km/h offset's seams (57.5 against 64) left. Pictures: at rest the cover's front is closed as
  the measured car's, where the twin's was an open frame with two flaps; a smaller notch
  remains at its lower edge by the wheel arch. Adopted.
- Fastenings, 72 (75-110), by kind against the measured car: the covers' places now match;
  engine mounts 7 (5), front subframe 4 (5), steering 2 (4), battery none (2). Of these:
  - The steering is the measured reduction's fallback for a loose rack (four box corners).
  - The fifth subframe mount is a third rear cluster 7 cm from another.
  The twin carries the same physical mounts, so neither is mimicked. The physical difference
  is the battery: the twin's powertrain block holds it, and so is bolted to the body at the
  battery tray. `fit_lumps.py LUMP_SPLIT=alone` (off) splits off only a wholly separate
  lump: battery 2 mounts, powertrain 1 to the body, the engine's other mounts as without the
  split. 53-55 of 67 (54-58), fastenings still 72: the 64 offset's deceleration 65.5 g
  (31.7-62.3) and the 80 wall's side crush left. Not adopted.
- The pole's roof row, 350 mm (up to 188), measured:
  - Part is where the gauge lands. Its floor end is the body node nearest the cabin's
    centre: 1.55 m behind the axle in the twin, right at the pole's station, where the floor
    drops most. In the measured car it is 1.11 m behind, 0.36 m ahead of the pole.
  - At the pole's station the two cars' sections move alike at the deepest moment (by
    band against the far side: struck side in 383 mm against 358, struck roof in 148
    against 136, far roof up 67 against 54). The twin's floor centre drops 80 mm there,
    which the gauge's floor end reads. The roof centre's rise is the gauge trace's: up to
    200 mm at 160 ms, 0.21 m behind the pole.
  - Neither car is stiffer across: the roof band 17.7 against 12.8 MN, the floor band
    17-21 against 13-20.
  - Total plastic work is alike (29.7 against 29.9 kJ), and so is the floor's (10.7
    against 11.5). On the struck side the twin's belt-to-sill band yields 4.65 kJ (2.63) and
    its greenhouse 1.33 (2.83).
  - The twin's roof rail is one fitted member at the mass-weighted gauge (1.46 mm); the
    measured rail is six nested sheets (0.6-2.4 mm), the same mass. Its yield forces near the
    pole come out lower (217 and 357 kN up and along, 351 and 537), with fewer beams there.
  - Reading positions: `crash_outlines --positions` lists nodes in the solver's order, not
    `coarse.json`'s (body 132 of 165 in place, every other group shuffled). Map them by the
    index and name columns of a `CRASH_BEAM_WORK` file of the same car.
- The walls' pitch (56: 8.2 degrees, up to 6.5; 80: 11.8, up to 11.2; the measured car 4.8
  and 4.4), measured:
  - The twin's peak comes after the crush, as its rear rises: the rear wheels are 0.23-0.25 m
    off the ground at 350 ms (the measured car's 13 mm), so its end pitch (5.6 degrees) is
    mid-air, not set.
  - Over time, from the wheelbase gauge's ends (56 wall): during the crush the measured
    car's front rises 94 mm (nose up, 1.8 degrees), the twin's 35 mm. Then both rears rise:
    the twin's 276 mm, the measured car's 106.
  - At the deepest crush the measured car's front rises as a whole: subframe +74 mm, engine
    +39, the low structure at the axle +56 to +103, the cowl +110 to +190. The twin's
    subframe and engine go down (-14, -12) and the low structure 0.4-0.6 m ahead of the axle
    drops 40-60 mm.
  - Not the force line's height: the front's plastic work sits at 0.54 m in the twin, 0.52
    in the measured car (mass centres 0.56 and 0.58). Not the engine stopping late: the wall
    pushes it back 273 mm against the cabin, 187 in the measured car.
  - The lumps' boxes match. Their masses: the twin's engine 273.9 kg (the battery's 20.8
    in it), 250.7 measured; steering 18.8 against 9.6.
  Next: what lifts the measured car's subframe and lower front in the crush. Compare the
  subframe's mounts and the rails' fold direction, and how the front wheels are pushed (its
  front hubs +131 mm at the deepest crush, the twin's +57).
- No hard points at the radiator support's joints (`joint_skip`, a fit parameter: catalog
  prefixes whose member joints get no hard point; empty by default). Adopted for the
  mid-size twin: 57-59 of 67 inside on four meshes, against 54-58.
  - The pole's roof drop is 303 mm (350 before) and 477 at 80 km/h (619). The 56 wall's
    pitch is 7.8 degrees (8.2), and the 80 offset's deceleration comes inside.
  - Worse: the 80 offset's door opening on the struck side is 497 mm, outside the range (up
    to 423).
  - Still out: fastenings 72 (75-110); the 56 wall's side crush 13.2; the 64 offset's seam
    p90 32.4; the 80 wall's side crush 25.6; the 80 offset's seams 49.6.
  - The pictures (wall 56 and 80, offset 64 and 80, pole 32 and 80; previous, new and
    measured side by side) show the same folds as before. No part folds, tears or flicks
    differently.
  - Skipping the crash boxes' joints too scores 53-54 of 67, so they keep their hard points.
- The walls' pitch, followed every 10 ms (`crash_outlines --moments`, positions mapped to
  names; 56 km/h wall, the adopted twin):
  - During the crush (30-90 ms) the measured car's front lifts: subframe +62 mm, engine +49,
    front hubs +122 (off the ground), cabin front (firewall, toe pan, every height) +135 to
    +205, centre of mass +52. The twin's front sinks: engine -108, subframe -56, cabin front
    -60 to +30. Its rear then rises 250 mm against 110.
  - Not the wall: in both cars the face at the wall sticks from 30 to 70 ms. Not geometry:
    engine, bumper beam, subframe and hubs sit within a few cm of the measured car's.
  - The push into the cabin across the plane 0.1 m behind the front axle (springs times
    strain, capped at yield) peaks alike (373 and 390 kN). Its height does not: 0.57-0.60 m
    in the measured car, level with its mass centre; 0.38-0.41 m in the twin. The twin's
    subframe carries 215-281 kN at 0.23 m; the measured car's 104-133 kN, its height rising
    from 0.25 to 0.53 m as the subframe's rear lifts 180 mm and the cabin moves 114 mm past
    it. In the twin the cabin stops with the subframe's rear.
  - The subframe's springs are 1.8 times the measured car's (1175 against 640 kN/m): the kit
    builds the block as a box shell, so its mass sits on the top and bottom faces (sigma up
    0.073 m against 0.037) and the reduction's frame gives it 2.1 kg corners against 1.2.
  - Tried as measurements (local jbeam edits, not fixes): the subframe's springs at the
    measured car's, pitch 8.2 degrees (7.8; peak deceleration 43.7 g against 47.2, the
    measured car's 42.2); its two upward rear ties removed, 7.9. Splitting the battery from
    the engine block on the adopted twin: 54 of 67, pitch 8.3. None is the cause.
  Next: what lifts the measured car's subframe rear in the crush (the measured car's engine
  mounts to the subframe and their direction, the rails' fold under the floor), followed
  node by node with `out/kit/diag/pitch/` style traces.
- The adopted twin measured at the reference's own gauge points (`twin_gauges.py`,
  `TWIN_GAUGE_FIT=4`, every mesh; a comparison, not a new bar): 57-60 of 67 (58 on the
  median), against 57-59 with its own gauges. The 80 km/h offset's struck door comes inside
  (its own gauge's 497-525 mm was the gauge's end); the pole's roof reads 193 mm (up to 188)
  and 352 at 80 km/h (341). Still out at the same points: fastenings 72; the 56 wall's pitch
  7.8 degrees; the walls' side crush (left 12-16 mm against 20-112 at 56 km/h, 24-32 against
  47-285 at 80; right 26-29 against 19-64); the offsets' seams (p90 32 and 50 mm, from 35
  and 64); the 80 km/h pole's far door 60 (from 66).
- The walls' pitch, continued (56 km/h wall, forces from springs times strain, capped at
  yield):
  - The forces on the subframe from its mounts (body front, middle and rear; engine) are
    alike in both cars. The twin's subframe carries 281 kN across the plane behind the axle
    at 40 ms against about 126 kN through all its beams, so about 150 kN reach it by
    contact. Four of its front nodes touch the wall itself; the measured car's press on its
    crushed cover's lower lip (8-18 mm from the cover's triangles).
  - The fitted cover's lower lip matches the measured one station by station (down to 0.20
    m, the same crease at 0.28 m). The reduction puts a node on it in the measured car (0.27
    m up, 0.51 m out) and none in the twin (lowest 0.41 m: the carried foam box's corner).
    The plastic work ahead of the cabin is alike (92.0 against 91.6 kJ, by height band and
    group). Open: whether that lip node, the subframe's load and the pitch are one cause.
- Fastenings, 72 (75-110), counted again: the engine on its subframe at 4 places (the
  measured car 3) and the subframe on the body at 4 (5) come from the same clustering
  (0.15 m, greedy) fed with different join points: the measured reduction's are its own
  classes' joins, the twin's the summary's join list through `fit_lumps.py`. No physical
  fastener is missing; the row stays out by 3 and is not mimicked.
- `cover_lip` (fit parameter, off) tried on the adopted twin: each cover gets a hard point at
  its lower lip in line with the crash boxes. 56-58 of 67 (57-59 at the reference's gauge
  points), against 57-59. In: the 64 km/h offset's seams (p90 49 mm). Closer: the 56 wall's
  pitch 7.8 to 6.7 degrees (up to 6.5), the walls' left side crush 13 to 17 mm (56 km/h) and
  26 to 36 (80). Out: the 64 offset's crush gauge 153 mm (246-496; the centre of mass's
  crush unchanged, so the crush moved behind the gauge), the 80 offset's struck door 583
  (497 before). The pictures decide against it: in the 64 offset from 100 ms the lip node
  hangs below the crushed cover as a spike, where the measured car's cover lies flat on the
  barrier. Not adopted; the parameter stays off. The pitch's cause is the subframe's front
  reaching the wall (above), not yet a fix: a node on the lip alone moves load into the
  cabin.
- The walls' side crush is mostly the hood: the door band (0.25-0.95 m above the wheels'
  bottom, outer quarter of the width) takes in the hood's rear corners, and in the 56 km/h
  wall the measured car's pull in 56-75 mm as its hood folds (the twin's 21-24). The
  measured hood hangs on two hinge nodes along each outer edge (0.28 m apart); the kit hung
  it at a quarter and three quarters of its rear edge, 0.37 m inboard of each side.
  `closure_places` now takes a list (`["hood_c"]`: only the hood hangs at the measured
  car's hinges and latch).
  - Every closure at the measured places: 53-56 of 67. The walls' pitch (4.2 degrees) and
    side crush come inside, but the doors on the measured hinges lift the roofs and open the
    seams (pole roof 525 mm at 80 km/h).
  - The hood alone: 57-58 of 67 (57-59 before). In: the 56 wall's pitch (6.2), the
    offsets' seams. Out instead: the 64 offset's pitch (2.7, up to 2.3) and its side crush
    (647, up to 609). The walls' side crush stays low (11, 20 mm): it follows the doors'
    hinges, not the hood's.
  - Pictures (previous / hood at measured hinges / measured, wall 56 side and top, offset
    64 front quarter and top, 60-150 ms): in the offset the hood slides back nearly flat as
    the measured one does, where the previous twin's folded into a V; in the wall all three
    fold the same way. Adopted on the pictures with the score unchanged.
  - The doors at the measured places, a pair at a time with the hood: front doors 56-57 of
    67, rear doors 55-57. Each lifts the pole's roof (32 km/h 364 and 409 mm, 80 km/h 609
    and 625, against 323 and 492 with the hood alone) and neither brings the walls' side
    crush in (13-21 and 36 mm): only all four doors together do. Not adopted; the doors keep
    the kit's own hinges. Two tries on the doors' hinges: next is the pole's roof itself
    (the twin's roof rails close 131 mm across in the 32 km/h pole, the measured car's 26).
- The compact twin rebuilt on today's code (2026-12-04): its working build (the frame fit with
  hinge pillar, floor and rear cross member settings of the 1 % gauge test) scored 55-59 of 67
  when made; the same command now scores 44-46, and it pitches nose up (-3 degrees) in every
  frontal crash. Its own saved fit files built with today's Rust score 52-54 (pitch 1.7-2.4), so
  the drop is in the fit, not the kit: the frame fit's sections across the car are now the
  right way up (a front bumper beam had stood 0.14 m deep and 0.045 m tall). `FRAME_UV_OLD`
  (a measurement, off; a list of catalog parts or `all`) keeps the old quarter turn: all 47-51,
  bumper beams only 47-49, headers 44-47, cowl and radiator support 42. The rest of the gap is
  the long floor members, whose section the fix also looks up by direction now. The sections
  stay the right way up; the compact twin is refitted from them next, not turned back.
  - `side_hinges` (fit parameter, off): a hood or lid whose hinges stand apart across the car
    hangs at its sides (4 % and 96 % of its width), as the measured hoods do, instead of at a
    quarter and three quarters. On the compact twin's rebuilt baseline: 43 of 67 (44-46); the
    nose-up pitch stays. Not adopted.
  - Which turned sections carried the dive (`FRAME_UV_OLD` by group, pitch in the six
    crashes): the bumper beams and radiator support together restore it (47-51 of 67; 56 wall
    1.5 degrees, 64 offset 2.8, against -3.5 and -3.3 with all sections right); the bumper
    beams alone (-3.7, -4.1), the cowl and radiator support (-1.5, -3.0), the headers and the
    floor members do not. Right way up the bumper beam stands 0.14 m tall and 0.045 m deep and
    the radiator support's member 0.20 tall and 0.075 deep, as the sections table reads them;
    turned, both were deep along the car, so stiff in the bending a wall puts across their
    span. So the compact twin dived on a front wrongly stiff across; with a real beam the
    front gives and the load goes in low, under the centre of mass, the same lift the
    mid-size twin showed when its subframe's front met the wall. Next: the radiator support as
    the references build it (upper and lower tie bars and side posts, not one box at the upper
    bar's height carrying the whole part's cut), then the front's load path above the beam.
  - The radiator support with its side posts (a local frame map entry: a member through the
    reference's upper bar end, mid and lower front frame nodes, beside the bar across the
    car): 42-46 of 67; the 56 wall's pitch -1.4 degrees (from -3.5), the other frontals still
    nose up (-2.8 to -3.5 in the offsets). Not adopted. Next, measured before another change:
    the front's force by height band through the crash, twin against its reference (beam
    work and forces as for the mid-size twin), to find what carries the reference's load above
    the beam.
  - Where each car meets the 56 km/h wall (node positions every 5 ms, nodes within 3 cm of the
    farthest any node reaches, by height above the car's lowest node): to 30 ms the twin's
    contact centre is 0.29-0.31 m up, its reference's 0.36-0.38; the reference has 9-13 nodes
    on the wall 0.4-0.6 m up, the twin 2-7. At rest the twin's front above 0.4 m stands 65-71
    mm behind its nose (reference 31-51) with half the nodes within 0.15 m of it (2-3 against
    5-6). So the twin is pushed low first, under its centre of mass, and lifts. Next: the
    front above the bumper beam (the cover's upper half and what stands behind it: the
    reference's frame nodes at the beam's top and the cover's upper row), placed where the
    reference's are.
    At rest the two noses stand alike (frontmost nodes 0.23, 0.42, 0.50 m up in the twin,
    0.22, 0.39, 0.51 in the reference), so the lower contact is dynamic: the reference's upper
    front stays on the wall, carried by its heavy frame nodes at the beam's top and the upper
    bar (tied to the upper rails and the fenders' frame), where the twin's cover and beam top
    give. Heights compare only at the nose: the reference's nodes are its structure, not its
    paint (its roof nodes stand 0.1 m under the twin's fitted skin). Next: the force each
    car's upper front (0.4-0.7 m) carries into the upper rails through the first 40 ms.
  - How each car's front gives (nodes within 0.35 m of the nose, moved back relative to the
    cabin, 56 wall): the reference's upper band (0.45-0.75 m) holds 40 mm behind its lower
    (286 against 326 mm at 40 ms); the twin's move together and further (357 and 364). The
    twin's lower path is too strong for its upper: its front rails weigh 47 kg (references
    10-23) and its upper rail is one line with no node at the strut tower.
  - Masses into the references' range, sections right way up:
    - `FRAME_MASS_FIT=1 FRAME_SKIN_MASS_FIT=1` (each part to the middle of the references'
      mass): the dive comes back (56 wall 4.3, 80 wall 4.7, offsets 1.1 and 1.0 degrees), but
      38-41 of 67: the front too soft (peak deceleration under the references' in three
      frontals) and the frontal doors and seams open too little.
    - `FRAME_SKIN_MASS_FIT=1` alone (the panels): 45-46, the pitch as before.
    - `FRAME_MASS_CAP=1` (only parts over the references' most, down to it): dives in every
      frontal (1.0-1.9, the offsets just under 2.3-2.5), 37-39 of 67: the cabin hardly moves
      (doors, roofs and seams all under the references').
    Not adopted. The pitch follows the front rails' mass; the cabin rows then need the cabin's
    own parts at the references' range as well (the door inners stand at 47 kg against
    23-35, the upper rails 16 against 3-6), which the cap reaches only for parts over it.
  - `FRAME_MASS_CAP_ONLY` (a list, with `FRAME_MASS_CAP=1`): the cap on the listed parts only.
    - Front rails only (47.3 to 22.5 kg, the references' most): 48-52 of 67 (44-46). The
      walls still lift (56 -3.4, 80 -3.1 degrees), the 64 offset less (-1.8), the 80 pole
      dives 5.6. Pictures (baseline / capped / reference, 56 wall side at 80 and 120 ms, 64
      offset front quarter): the baseline's hood flicks up in the wall and stands upright at
      the barrier in the offset; the capped twin's hood lies lower and folds at the barrier,
      nearer the reference's ridge. Adopted as the compact twin's working build (local; a
      part brought inside the part table's range).
    - Front rails, upper rails and front wheel houses: 44-45, the dive back in five of six
      frontal measures (56 wall -1.1). Not adopted.
    - Front rails with the upper rails (16.2 to 6.0 kg): 47-50 of 67; the 80 wall and both
      offsets now dive (1.2-1.5 degrees; the offsets' range starts at 2.3-2.5), the 56 wall
      -1.9; the frontals' seams close up and the 32 pole's door opens 116 mm (57 capped rails
      only, range to 55). With the front wheel houses instead: 44-48, pitch as the rails alone.
      Not adopted. Both builds miss the same way as the mid-size twin: in the frontals the
      cabin hardly moves (doors, roofs and seams under the references'), in the pole the
      struck door opens too far.
  - A fitted sheet's gauge is its part's mass over its fitted area (one outline stands for
    nested sheets), capped at 6 mm. The compact twin's door inner is one flat panel carrying
    the whole inner's mass, so it was 6 mm steel whatever gauge the fit gave (5.5 or 4.1 mm:
    the same summary, the same car hash; earlier door inner trials on this twin did not reach
    the car). A real inner is about 1 mm (the references' area mean 1.04-1.54). `measured_gauge`
    now also takes a list of catalog parts: those keep the fit's gauge and what the outline
    lacks rides as mass.
    - Front rails capped, the door inner kept at 1.3 mm: 52-53 of 67 (48-52). The frontals'
      door rows come inside (56 wall, 64 offset, 80 wall); the 32 pole's pitch and the 56
      wall's side crush and seams go out. Pictures (offset front quarter at 120 ms, pole
      behind the pole at 80 ms, wall side): alike the capped build's. Adopted as the compact
      twin's working build (local). In the 32 pole both twins' struck side folds deep round
      the pole where the reference's side stays nearly flat: the next finding.
    - Every fitted panel's gauge by mass over area is worth the same check (a part drawn
      smaller than the references' carries their mass as thick steel).
- The mid-size twin's thick and thin rear door beams (5.3 mm on one side, 0.8 mm on the
  other, same mass) were the fitter's: `FORM` pins the part to one swept member, and its
  seven sheets (an upper and a lower stamped bar, four end brackets, an upright window bar)
  swept as one tube missed them by 108-147 mm p95, one side's outline 6 cm round, the other's
  56 cm. `FIT_APART=door_rear_beam` fits each bar at its own gauge (14 pieces, all within
  the bars, the two sides alike). The front rail of one side had the same cause: a sheet named
  for the rail it hangs under, whose mirror on the other side is named for the upper rail it
  belongs to, swept into the rail's tube (103 mm p95 against 17.5 on the other side).
  `kit_geom.py FIT_MIRROR=1` (off by default) gives a side sheet and its mirror (boxes within
  20 mm, masses within 25 %) one catalog part, the one whose other sheets lie nearest.
  - Not adopted: with both corrected the twin scores 51-52 of 67 against 57-58. In the
    walls the side crush comes inside (62 mm, it was 11), but the door openings double
    (208-220 mm at 56 km/h, the references' most 143), peak deceleration falls 42 -> 36 g,
    and the side view at 90 ms shows why: the front doors fold into a wedge, the A-pillar
    and the door's upper frame going back, where the reference's and the current build's
    stay square while the front crushes. The current build's door ring held on two wrong
    fits (a 5.3 mm closed tube between the pillars, a heavier sprawling rail); the measured
    parts show a cabin weaker than the reference's at the A-pillar and door frame. Next:
    the A-pillar's and hinge pillar's load path in the frontal with the corrected fit.
- Why the measured fit folds the mid-size twin's front doors: `tools/vehicle-kit/cut_strength.py`
  (new) sums the yield force of the body beams that cross cuts across a reduced car, by
  height, so a twin's load paths can be set beside its reference's. Every cabin part carries
  the reference's steel to the gram, but along the A-pillar and roof rail (cuts 0.7-1.3 m
  behind the front axle, above 1.0 m) the twin's beams carried 55-115 kN a side where the
  reference's carry 190-260: the reduction spent the body's nodes elsewhere (132 against 133,
  the same count) and left the A-pillar one beam from the cowl to the roof, where the
  reference keeps two nodes along it. (A cut at an axle reads the wheel mounts: the tool
  counts body beams only, unless `--all`.)
  - Two tries on the rails first, neither adopted: fitting the front rails' sheets apart
    (`FIT_APART=front_rail`) brings the rail root to the reference's strength but leaves
    the rails' and scores 53-54; with the rail roots apart too, 47-49.
  - `member_stations` (a fit parameter, off by default) gives the members it lists by catalog
    part the stations `across_stations` gives the cross members: both ends and every 0.5 m
    between, as hard points. With `["a_pillar", "roof_rail"]` on the measured fit
    (`FIT_MIRROR=1 FIT_APART=door_rear_beam,front_rail`) the A-pillar's upper path carries
    119 kN (reference 217, was 67), every frontal door opening is inside the references'
    range (the 80 km/h offset's 611 mm, past them for weeks, now inside), the 80 km/h
    pole's roof drop is 405 mm (was 492). 53-55 of 67: what is out is seams opening too
    little in the frontals, the pole (roof 327 mm at 32 km/h, small door openings),
    fastenings 72. Adding the hinge and B-pillars scores 54 with worse pitch and
    deceleration.
  - Pictures (56 km/h wall and 80 km/h offset at 90 ms, current against this against the
    reference): the front doors stay square as the reference's do, where the previous
    build's offset door folded to a diamond. Adopted as the mid-size working build. A new
    finding to follow: at 56 km/h the roof's rear corner over the C-pillar notches down,
    which the reference's does not.
- `cut_strength.py --across LO,HI` cuts along the car (a plane x = const between LO and HI
  behind the front axle): what carries a side impact across. On the working build, against
  the reference: the roof across 17 kN against 54, the floor near the sides 294 against 570.
  (`across_stations` was tried on that before and made the pole worse; not repeated.)
- The roof rail's nested sheets fitted apart (`FIT_APART=door_rear_beam,front_rail,roof_rail`,
  `FIT_MIRROR=1`, `member_stations` A-pillar and roof rail; four pieces a side at 1.3-1.6 mm
  where one tube took the mass-weighted gauge): 54-57 of 67 (53-55). Every wall row is now
  inside; the 80 km/h pole's roof drop 373 mm (405; the references' most 341). The 32 km/h
  pole's is unchanged (322, up to 188). Out: fastenings 72, the 64 offset's far door and
  seams, the pole's pitch and its small door openings, the frontals' seams at 80.
  Pictures (32 km/h pole at 100 ms, behind the pole and from above, against the previous
  build and the reference): the pole's station and the struck side's intrusion look the same
  as the previous build's. Adopted as the mid-size working build on the score and the
  measured parts.
- The roof across is not the pole's roof drop (two tries, neither adopted). Across the roof
  each car keeps one body beam: the reference's on its main roof bow over the B-pillars
  (54 kN, 3.5 MN/m), the twin's on a small bow 0.21 m behind it (13 kN, 0.84 MN/m). The
  twin's main bow has no node of its own: a joint at the B-pillar's top on the rail, 8 cm
  below the bow, is seeded first and the bow's joint and stations fall within the 0.12 m
  spacing (`reduce_report.json` `node_use` lists the hard points taken).
  - `member_stations` with `roof_bow`: the summary gains 16 points, the reduced car and every
    row are unchanged.
  - `stations_first` (fit parameter, off by default; stations seed before the joints): the
    roof across carries 100 kN (reference 54), and the pole is worse: roof 386 mm at 32 km/h
    (322), 534 at 80 (373); the 56 and 80 walls' roofs go out; 52-53 of 67.
  - Next: the floor's bending across the car between the struck sill and the tunnel (the
    fold measured on 2026-12-03), with `cut_strength.py --across` on floor bands at the
    pole's station, both cars.
  - Measured (working build, 1.3-1.9 m behind the axle, below 0.6 m): the twin's floor is
    stronger and stiffer across than the reference's between tunnel and sill (yield 133 kN
    against 54-69; 8-12 body beams, k·L 14-15 MN, against 0-1 beams and 0-2 MN; at 0.45 m
    out both about 15-16 MN). So the floor's own section across is not why the twin's floor
    centre drops at the pole. Left to check: the roof gauge itself, whose floor end is the
    body node nearest the cabin's centre (in the twin at the pole's station, in the
    reference 0.36 m ahead of it), measured on both cars at the same station.
- The pole's roof row is not the gauge (2026-12-04). The two cars' `roof_height` gauges are
  not at one station (the reference's floor end 1.11 m behind the axle, roof end 1.53; the
  twin's 1.55 and 1.34), so both were measured alike from `crash_outlines --positions`
  (local `out/kit/diag/roof_stations.py`: the centre floor node and the centre roof node at
  each station, largest change of their distance, 32 km/h pole). The reference's moves
  25-89 mm, the twin's 126-285, most at 2.5-2.6 m behind the front, at the pole. The distance
  grows: the roof's centre lifts and the floor's centre drops while the struck side goes in,
  a tent fold of the section, as the roof rails closing 131 mm across (reference 26) said.
  A roof stronger across did not stop it (`stations_first`, above). Next: the roof panel's
  and the bows' bending (up, about an axis along the car) at the pole's station, the
  roof's nodes against the reference's.
  - The roof's reduced layout (above 1.25 m, 1.0-2.9 m behind the axle): the reference's
    25 nodes and 56 beams (single centre skin nodes at 1.53, 2.25, 2.55 m); the twin's 41
    and 149, with skin nodes in pairs 6-17 cm either side of the centreline (1.34, 2.10 m):
    a line along the centre for the roof to fold on. Next to test: the twin's roof skin
    node count and placement against the reference's (the skin fit adds 12 body nodes).
  - The roof's extra nodes are not it (two tries). The centre pairs come from the shared
    snapping rule (`nodes::SNAP`, 6 cm: the twin's pair stands just past it), not a twin-only
    rule. The reference was converted without the skin fit, the twin with it (12 body skin
    nodes); the working build converted without it (`FLOOR_FIT=0`, meshes of 0-6 extra body
    skin nodes as the reference's): 55-56 of 67, the pole's roof worse (378 mm at 32 km/h,
    503 at 80). Next: the cabin section's own bending at the pole, the B-pillar's and roof
    rail's joint (the tent's corner), before another change.
- The B-pillar/roof-rail corner: the reference's corner node is on the main roof bow and ties
  across (54 kN to its mirror, 34 into the roof's centre); the twin's is on the rail 8 cm
  below the bow, its ties into the roof 0-3 kN. Declared `points` on the bow's ends (fit file
  `out/kit/fit/jbp`) put the node on the bow (ties 48 and 27 kN), and the pole is worse:
  roof 377 mm at 32 km/h, 666 at 80; 53-55 of 67. Not adopted. Third change that makes the
  roof stronger across and the pole's roof worse: the row does not reward what the
  reference's structure has.
- Is the score a fair target? Each reference scored against the other four with
  `ref_range.py`: 50, 44, 41, 54 and 31 of 67. No real car is inside every range. The twin
  against the same four (its own reference left out, as for the others): 49-52 of 67. And
  "inside the range" is not "like its reference": in the 56 km/h wall the twin decelerates
  at 34 g where its reference does at 53, its doors open 88-93 mm against 38-43. The row
  count is a loose sanity check, not an acceptance measure; the gauges are not at the same
  stations on two cars (`roof_height`, above). The plan's twin table (each row against its
  own reference, bars from measured noise floors, the reference's gauges on the twin via
  `floors.sh TWIN_GAUGES`) is the measure to adopt.
- The mid-size reference's own noise floor (`floors.sh` on its summary, four meshes, the six
  crashes, series bar; local `out/kit/floors/ref_camry.log`): peak deceleration spreads
  0.2-1.7 g, crush 1-14 mm, door openings 2-22 mm, roof drop 1.5-15 mm, cabin width 6-28 mm
  (64 mm in the 32 km/h pole). The twin differs from it by far more than that (56 km/h wall:
  34 g against 62-63, doors 88-93 mm against 42-56). Converted this way the reference
  reads 62-63 g in that wall where the cached reference the range score uses reads 53:
  the conversion moves a row more than the meshes do, so a twin and its reference are
  compared only when converted alike.
- The fair measure exists: `twin_score.py` (distance to the twin's own reference, each row
  scaled by the spread of the real cars; bar: nearer than the nearest other real car, on
  every crash; the range count beside each reference's own leave-one-out count). The
  mid-size working build against its reference converted alike (`floors/ref_camry/x0`):
  distance 0.340 against the nearest other car's 0.427 (PASS overall); per crash 2 of 6
  (S11-56 0.308/0.291, S01-64 0.325/0.264, S13-32 0.591/0.378, S11-80 0.303/0.294 fail;
  S01-80, S13-80 pass); range 49 of 60 against the best reference's own 48 (PASS); energy
  PASS. Worst rows: the 32 km/h pole's pitch, roof and struck door. This, not "N of 67",
  is the target; gauges are still at each car's own stations (`twin_gauges.py` not used).

- **The reference's gauges on the twin, and the bar checked against the reference itself**
  (2026-12-04). `twin_gauges.py` (summary form: twin coarse, reference coarse, crash.json)
  moved the twin's gauges onto the reference's own gauge points: the mid-size twin's distance
  dropped from 0.340 to 0.294 (bar 0.427). The 32 km/h pole's roof row went from 1.67 to 0.98
  of its scale. The range count went from 49 to 52 of 60. Per crash it still passes 2 of 6:
  S11-56 0.310/0.291, S01-64 0.276/0.264 and S11-80 0.309/0.294 are each about 5 % over;
  S13-32 0.430/0.378 is 14 % over. Gauges now sit at the reference's points for every twin
  score.
  The bar's fairness check: the reference re-meshed three times (x2, x4, x6 against x0)
  scores 0.000-0.020 on every crash against bars of 0.26-0.38 (0.026 before the noise
  allowance), so a car that is the reference passes with a wide margin. The bar is reachable
  and unambiguous. One rule fails that check: a re-meshed reference creates 0.25 % energy
  in the 32 km/h pole, past the 0.1 % hard rule. That rule is the solver's, not the twin's,
  and it stays a hard rule. Report it beside the reference's own figure.
- Matched gauges need `TWIN_GAUGE_FIT=4`: with single nearest nodes the same build reads 0.376
  (roof rows 1.7-2.1) where the fitted centroids read 0.276, because a single node sits off the
  reference's point. Use the three-argument (summary) form for a converted reference. The
  four-argument (JBeam) form moves the frame, so it is for JBeam references only.
- The battery as its own lump (`fit_lumps.py` LUMP_SPLIT, the reference's own layout: a block
  on its tray's welds ahead of the engine), scored with `twin_score` and matched gauges:
  distance 0.294 to 0.276. Per crash: 4 of 6 pass, up from 2 (64 offset 0.221/0.264,
  80 wall 0.276/0.294 now pass). 56 wall 0.304/0.291 is 4 % over and 32 pole 0.456/0.378 is
  21 % over (0.430 before). The range score had turned it down (48-49 of 67); that score is no
  longer the target. Pictures (56 wall, 30/60/90 ms side, against the working build and the
  reference): no visible change from the working build. Adopted as the mid-size working build.
  Finding in both twins: the hood buckles up into a peak by 60 ms, where the reference's
  folds low and flat. The wall force also differs: the twin's is 230 kN at 8 ms where the
  reference's is 124, and the twin has no 770 kN peak at 32 ms; the crush is the same
  (0.50 m) at the same mean deceleration.
- The pole's tent fold is the kit's joint nodes (2026-12-04). At the B-pillar station the
  twin's floor between the tunnel and the struck sill falls 225-272 mm while its roof's
  centre rises 187 (the reference's both rise together, 54 and 106: it rolls without
  folding). The floor folds at nodes 0.13-0.14 m from the centre line that the reference has
  none of: the kit's member-joint hard points (a floor cross member meeting the tunnel). The
  reference's reduction places no joint nodes at all. Scored with `twin_score`, matched gauges
  (`TWIN_GAUGE_FIT=4`):
  - `member_joints: false`: 0.216 (working build 0.276), 5 of 6 crashes; the 32 pole 0.160
    (0.456). Only the 64 offset fails (0.338/0.264): its front crushes 199 mm against 281,
    seams open 8 mm against 51. No energy created.
  - `joint_skip` + tunnel only: 0.320, 3 of 6. Skipping the cabin and rear members' joints
    while keeping the front's: 0.352, 2 of 6. Subsets are worse than either whole build.
  - Painted-body stills (`fe_bind_check --film`, `blender_fe_bind_stills.py`, the reference's
    surface from `fe_visual.py`; local `out/kit/diag/paint.sh`, `paint_sheet.sh`): in the
    32 pole the no-joint build's struck door and roof stay whole as the reference's do, where
    the working build's door crumples and tears. In the 56 wall and the 64 offset its front
    is stiffer than both (the hood flatter, the fender folding less), where the reference's
    hood tents up across its middle and its fender folds back to the wheel.
  - Adopted as the mid-size working build: the score and the pole, and the reference's own
    reduction rule. Open finding: the front in the frontals, too stiff.
- The twin at rest, measured against the reference in one frame (local `out/kit/diag/skin_dist.py`):
  collision skins are a median 14-15 mm apart. The hood is 6 mm apart (p90 13), the doors
  10-13 (p90 26-37), and the roof and upper body p90 8-24. The front bumper cover is
  60 mm apart. Only 9 of the reference's 289 skin triangles lie more than 12 cm from the
  twin's skin: the fender tops over the front wheels (21 cm), the rear and centre floor
  underside (15-23 cm) and the bumper cover's corners (15 cm). They are large triangles, so
  they dominate sampled percentiles near the wheels. Open skin edges: twin 157 (65.4 m),
  reference 163 (66.7 m), so the twin has no gaps the reference lacks. Body nodes number 238 against
  220, but lie a median 94 mm from the reference's (p90 208): one steel, reduced to a
  different layout. The drawn (painted) mesh is the kit's own drawing, not fitted to the
  reference's surface: blocks at the nose, ragged panel edges.
- The front in the 64 offset (no-joint build): measured, two tries, neither adopted.
  - Reduced cuts across the car (`cut_strength.py`, body beams, |x| > 0.15) carry twice the
    reference's yield ahead of the axle: 643 kN against 331 at 0.3 m, 669 against 353 at 0.1 m.
    Single beams carry 103 kN (a 0.6 m diagonal from the strut tower's top down to the rail root
    behind the axle) where the reference's strongest carries 23.
  - The station check (`reduce_report.json` `strength.stations`) matches the beams to `real_n`
    (ratio 0.94-0.98), but `real_n` sums the member force of the chords the layout has, so it
    follows the layout: twin 528 kN against 348 at 0.33 m. The layout-free cut of the whole
    section (`real_cut_n`) is 911 against 661 at 0.33 m, 809 against 853 at 0.05 m and 1967
    against 799 at 0.24 m behind the axle. The body steel crossing those planes by part
    (local `out/kit/diag/part_cut.py`, squash load) is near equal: front rails 969 against
    1074 kN, upper rails 363 against 173, hood and fenders equal. The reference's further
    steel there is its subframe, powertrain, wheels and suspension, which are lumps in both.
    So the twin's front beams are stronger because its chords catch closed cells (a 0.6 m
    diagonal reads 103 kN) where the reference's chords run along open walls.
  - `twin_parts.py --group front`: the section force is higher for the torque box (787 kN
    against 630; one merged wall of 2.79 mm against 1.72), radiator support (479 against 328),
    crash boxes (65 against 47), upper rails (83 against 69) and bumper beam (449 against 398).
    The front rails are lower (264 against 400). Gauges are thicker by area for the crash box,
    torque box, strut tower and firewall.
  - Try 1, joint subsets (above). Try 2, the rail roots fitted apart (`FIT_APART` +
    `rail_root_torque_box`, five sheets a side): 0.266 (0.216), 3 of 6, and the offset's crush
    is unchanged (196 mm against 281); its door opening doubles (195 mm against 127).
  - Next, before another change: each front beam's governing station and kind (closed, channel,
    panel; `strength::member_between`) printed for both cars (no tool prints it yet), to name the
    chords that read a closed cell in the twin. A closed Abramowicz-Jones tube and an open strip
    of Winter's width differ by up to 3x for the same steel.
- **The twin is judged at rest first (2026-12-04).** One change at a time scored by six crashes
  traded rows against each other for weeks: the twin was not its reference's node-beam car at
  rest (nodes a median 109 mm apart, 71 of 132 reference body nodes with no twin node within
  10 cm), so each chord crossed different steel and every crash row was an accident of
  placement. The ladder now, cheapest first, each rung in seconds on the two `coarse.json`:
  1. nodes (`tools/vehicle-kit/twin_nodes.py`): every reference node has a twin node near it;
  2. beams (`twin_graph.py`): the reference's beams between matched nodes, yield per beam;
  3. strength by plane (`twin_graph.py`): yield x |cos| summed across planes along and across;
  then mass, body stiffness, and only then the crashes as a confirmation. One picture of
  rungs 1-3: `twin_overlay.py` (reference grey, twin coloured by yield ratio; local SVG).
  - The twin's layout is its reference's: `fit_points.py` declares every reference body node
    on the fitted part nearest it (measured data in the local fit), and the reduction seeds
    them before its hardware sites with `FE_DECLARED_FIRST=1` (off by default; sites first,
    24 of 63 declared points lost their node to a hinge or mount at the kit's own place).
    Nodes a median 8 mm apart, 113 of 132 within 5 cm; 93 % of the reference's beams present
    (yield median x1.03, 175 of 528 within 20 %); 11 of 30 strength planes outside 0.8-1.25
    (19 before). Crashes on it, as a direction only: distance 0.276 (doors open too far);
    rung 3 has not passed, so no crash row is chased.
  - Rung 3's worst planes, named: behind the rear axle (z -2.6 to -3.4, 1.3-2.4x) the twin's
    rear rail piece is an open channel read as strips (205 kN at z -2.92) where the reference's
    piece there is a closed cell (46 kN): the kit summary had no spot welds, and the floor
    stops about 1 cm short of the rail's outer lip, so no weld joins them (an earlier note here
    said the rail sat 7 cm higher: a wrong measurement). With the welds written
    (`KIT_WELD_FILES=1`) and the gap padded 5 mm (`KIT_WELD_PAD`, measuring only) the rail
    closes (108 kN), yet the plane at z -2.8 stays 2.0x: matched beam by beam, the excess is in
    which nodes are joined (rung 2), not the steel. Ahead of the front axle (z +0.2, 1.9x) the
    rail is open, strips. The floor's overlap with the rail flange is a fit-shape finding.
  - Declared nodes that were not the reference's: `fit_points.py` put a reference node on the
    nearest body sheet up to 10 cm away, so a node on what the kit carries as a lump (a rear
    subframe mount) or the rear strut top (no kit part) became a twin node 5-9 cm off with beams
    the reference lacks. Reach now 5 cm (the matching distance); those are listed as missing
    steel: the rear strut top, the cowl centre (rung 5 loads them 22-27 cm away), the front
    fender apron and upper rail. Leaving out every node nearest a door, fender or bumper as well
    lost 12 matched nodes (`--lumps-claim`, off).
  - Rungs 4 and 5 (`kit_stiffness`, one command, a second a car; the same points on every car,
    picked on the reference): mass, centre of mass and inertia; torsion and bending stiffness
    with the springs as the solver builds them; the body's lowest modes free-free. The twin:
    mass, centre of mass (along) and inertia within 1 %, the centre of mass 21 mm low; torsion
    within 1 %, bending 8 % stiffer; the second to sixth modes 10-20 % lower (modes listed in
    order, not yet paired by shape). Three other reduced real cars span 5.1-8.0 kN·m/deg and
    970-1667 N/mm, so the twin is far nearer its reference than another car is.
  - Crash pulses are rated by ISO/TS 18571 (`iso18571.py`, printed by `twin_score.py`): the
    standard's corridor, phase, magnitude and slope scores of the cabin pulse, 0 to 1, the
    way crash models are validated against tests, beside the best other real car's rating as
    the bar. On the last crash run (declared nodes): mean 0.73 ("fair"), above the best other
    car on 3 of 6 crashes; the slope score is the weakest part (0.25-0.56).
  - Body modes paired by shape (`KIT_MODE_SHAPES`, `mode_pairs.py`, MAC on the nodes matched in
    the rest layout): the declared-node twin's lowest body modes are global (each moves 40-60 %
    of the nodes) yet none pairs with its reference's above MAC 0.47, so the twin's stiffness
    and mass were in different places though torsion and bending matched. Mass by region: the
    rear 28 kg light high and 20 kg heavy low.
  - The rear strut's top, cap, rod and tube as a body part (`STRUT_TOP=1`, part_classify, off
    by default: the measured model welds them into a group rigidly joined to the body, and its
    reduction makes them body) and the upper load path's spellings (`UPPER_SPELLINGS=1`, judged
    before only by crash rows, while the layout was not the reference's) at rest, each alone and
    together: together 119 of 132 nodes within 5 cm (113), the 90th percentile 49 mm (109),
    planes outside the band 11 (14), mass equal, the first body mode paired (MAC 0.83, was
    0.35), torsion -7 %, bending +16 %. Six crashes on it: distance 0.250 (0.276), 49 of 60
    rows in the range, energy created none, ISO 18571 mean 0.72; the offset crashes still fail
    the bar (the struck front door's opening closes 418 mm at 80, the reference 105).
  - The door opening's cause, measured: the gauge's nodes are the same places on both cars;
    the twin's hinge-pillar top is held by beams of about half the reference's (up the A-pillar
    39 kN against 80, down the hinge pillar 35 against 65). The parts' sections at their middle:
    the hinge pillar 5.2 cm2 against 7.6 (232 kN against 382), the A-pillar 5.5 against 6.4,
    the front rail 5.9 against 8.1, with the parts' masses equal: one fitted outline is smaller
    than the nested sheets' (153 mm deep against 189), and the steel it has no area for is
    spread along the member. Members built as nested layers (`layers`) do not change it; the
    fitter's area walls (`fit.py --wall area`) bring the A-pillar to 290 kN (319) and the hinge
    pillar to 280 (382). A refit of the front rail does not reproduce the working fit's rail.
    Six crashes with the two pillars refitted so (the working build now, local): distance
    0.245 (0.250), ISO 18571 mean 0.72, energy created none; the struck door's opening closes
    231-427 mm as before (244-423). The pillars' section is not what closes it: two tries on the
    door (pillar walls by layers, by area); next, the beams that yield round the A-pillar's base
    in the 80 offset, twin against reference, by millisecond.
    The trace (`crash_trace.py`: the beams crossing a cut or at a node, by part and height,
    their strength and shortening at each moment, from `crash_outlines --positions`) names
    the cause: not the pillars but the front door. Just behind the hinge pillar, 0.9-1.2 m up,
    the reference's door holds 105 kN along the car and does not shorten in the 80 offset; the
    twin's held 45 kN and shortened 368 mm. The door inner is 24 sheets of 0.7-2.0 mm (an
    inner front of 1.5 mm and a frame support of 1.9 at the hinge end); the fitter made them
    one panel at their mean, 1.13 mm. Fitted apart (`FIT_APART=door_front_inner`, each large
    sheet its own piece at its own gauge, 16 pieces) the door's upper front holds 111 kN.
    Two kit faults this exposed, both fixed or switched: the door's outline for "filed under
    a closure but outside it" is its widest piece, the window frame once split, so the lower
    pieces went to the body (46 kg; `closure_whole`, on for this build, takes the catalog
    part's pieces together); and hinges and latch were placed on the largest piece alone, 15
    cm behind the door's front (now on all the catalog part's pieces, `hang_closures`; one
    piece places as before, the working build's summary byte for byte). With both (local
    build `vdh`), six crashes on four meshes: distance 0.172 (0.245), every crash nearer than
    the nearest other car (4 of 6 before), 51 of 60 rows in range (49), ISO 18571 mean 0.76
    (0.72; above the best other car on 5 of 6), energy created none. The struck door's
    opening at 80 offset 261-290 mm (244-423; the reference 105), pitch 5.6-7.1 deg (10.7;
    4.7). The split without the hinge fix raised the 32 pole's pitch to 4.4-5.0 deg (the
    reference 1.5); with it 2.1-2.4. Open: the rear door inner split leaves one 0.67 kg piece
    20 mm from the rest of its door (not split yet); the 80 pole's pitch 11-14 deg (6.1).
  - Still open on the struck door (80 offset, 261-290 mm against 105): `crash_trace.py` shows
    the twin's door has no node along its belt line behind the hinge end (the reference's
    door has a chain at 1.0-1.1 m, and 62 kN along it at the door's rear; the twin 2 kN), so
    the band 0.6-1.2 m folds from the first 15 ms. Tried, rejected (two tries): the
    reference's door nodes declared on the twin's door (`fit_points.py --closures`, off):
    with both doors' nodes, the door's opening 194-213 mm but distance 0.190, 44 of 60 rows
    in range, ISO 0.73; with the front door's alone, distance 0.204, the 80 pole's pitch 13-16
    deg. The pole's late pitch (after 240 ms, the car folded round the pole and its front
    half drooping) is the row the door nodes worsen; vdh stays the working build. The rear
    door inner split: its 2 mm latch reinforcement fits 10 mm off its sheet (median), more
    than the 20 mm a closure's pieces must touch within; a fitting fault, left unsplit.
  - The struck door stepped back on (`steel_cut.py`, the steel crossing planes by height):
    the twin's door steel matches the reference's (at z -1.3, 0.9-1.2 m: 98 kN of yield
    against 106; at -0.7: 91 against 89); only at -1.0 the 0.6-0.9 m band is short (272
    against 434, the interior bracket). From the same steel the reference's reduction keeps
    62 kN of beams across the belt at -1.3, the twin's 2: neither door has a member seed
    (`FE_MEMBERS_DEBUG`: the body's 50 only), so a door's nodes are its hinge and latch sites
    and the farthest-point sample of its steel, and the reference's sample lands a node chain
    on the belt that the twin's does not. Not a fit fault: the next step is the reduction's
    door layout (a door's long sheets as member seeds, a measured change for every car), not
    the twin.
    Measured and rejected: a door's members as seeds (a one-line switch on `members::seeds`,
    reverted). Both cars then get 5 front-door member seeds and the twin's belt band at -1.3
    holds 42 kN (the reference so reduced 51), but six crashes on four meshes: distance 0.178
    against the usual reference (0.189 against the reference reduced the same way), 47 of 60
    rows in range, ISO 0.73; the 80 offset door 240 mm (that reference 93), the 80 pole's pitch
    15 deg. Three changes that strengthen the struck door (its nodes declared, all doors or the
    front; its members) each raised the 80 pole's late pitch: the pole and the door are one
    finding, and the door's own strength is not what holds the opening in the reference.
  - Rejected at rest: measured gauges (`measured_gauge`): beam yield median 0.85, the cabin
    0.6-0.8 across, 13 planes out. The rear plane's excess (z -2.8, 2.1x) is the rear rail's
    member holding 7 sheets as one 2.6 mm wall (the reference's rail 1.55 mm) and the parcel
    shelf's fitted edge crossing the cut over its width: fit shapes, three tries, left named.
  - Not the cause there: a member's wall averaged over at most three runs (`wall_runs_most`,
    a fit parameter, default 3; past three an exact split) moved no plane at the rear.
  - The reference's front-upper nodes (fender apron, upper rail) have no kit steel within
    10 cm: missing parts, also for the fitter.
  - Correction (2026-12-04): `crash_trace.py` read `crash_outlines --positions` in
    `coarse.json`'s order; the positions are in the spawned design's order (the body mostly in
    place, every other group shuffled, as noted above). `crash_outlines` now writes
    `node_names` with the positions and `crash_trace.py` maps by them (and refuses a file
    without). Yields were read right; the changes of length at doors and other non-body groups
    were not. Re-measured: the twin's struck front door does not fold in the 80 offset (every
    band at z -0.7, -1.0, -1.3 shortens 16 mm or less, as the reference's), so "the door's band
    folds from the first 15 ms" and "shortened 368 mm" above are withdrawn. The door rides; the
    opening closes because the hinge pillar is pushed back.
  - The struck door's cause, traced (80 offset, `vdh` against the reference, nodes in the
    frame of the floor and sills): the twin's hinge pillar moves back 130-170 mm by 45 ms (the
    reference's within 40) while both B-pillars move alike. In front of it the twin's strut
    tower top and cowl side go back 190-200 mm (the reference's 40 and then forward), and the
    front hub with them (at 45 ms 280 mm behind its place against 152), reaching the hinge
    pillar from 35-45 ms. The hub's own beams match the reference's one for one; it goes back
    with the body nodes it hangs on. What holds the tower top back in the reference is one
    diagonal from the tower top down and back to the rail behind the wheel house: 166 kN in
    the reference, 33 kN in the twin (55 with the reference's layout). The steel there is the
    same (the rail's closed cell, 117 kN against 149 at z -0.15): in the reference the cell
    goes to that one chord, in the twin it is shared with a chord from a node the reference
    does not have where the twin's is. The reference's nodes there (and one more at the fender
    apron) stand on its battery tray and its brackets, 0.07-0.42 kg sheets its reduction keeps
    as body and the fitter drops (under `SMALL_KG`, filed as powertrain), so the twin's node
    lands 4-5 cm away on the rail with a beam the reference lacks. Next: the tray and brackets
    as kit parts (fitted, not hand-made).
  - The crash builds' layout: `floors.sh` reduces without `FE_DECLARED_FIRST` (the rest ladder,
    `rest.sh`, with it), so `vdh`'s crashes ran on the reduction's own layout (reference body
    nodes within 20 mm of a twin node: 86 of 165, against 109 declared). With the reference's
    layout on the crash builds (local `vdhd`): distance 0.214 (0.172), 51 of 60 rows in range,
    ISO 18571 mean 0.75, energy created none; the 80 offset door 337-346 mm (261-290; reference
    105), the 32 pole's pitch 1.1-1.2 deg (2.1-2.4; reference 1.5), the 80 pole's 10.5-11.1
    (11-14; 6.1) and its door 293-301 mm (216-256; 317-333). The layout alone does not hold the
    hinge pillar; `vdh` stays the working build.
  - The battery tray as a kit part (`BATTERY_TRAY=1`, part_classify, off; fitted as one member,
    median 1.6 mm, local build `vtr`): the reference's node there is now 3 mm from the twin's,
    but the reduction joins the rail root to it (a beam the reference's reduction does not
    make; the rails have the same height and section at every station within 2-4 cm, so this is
    the beam rule's 3.5-8 cm surface tolerance on fitted steel), and that beam takes half the
    rail's cell: the tower diagonal 60 kN (166). Six crashes: distance 0.183 (0.172), 50 of 60
    rows in range, ISO 0.76, energy created none; the 80 offset door 228-240 mm (261-290), the
    64 offset door 178-192 (146-156; reference 54-69), the poles unchanged. Not adopted. Two
    tries on the diagonal (the layout, the tray): the remaining difference is which beams the
    reduction makes from the same steel round the rail root, a rung-2 finding (the twin has 34
    beams between matched nodes the reference lacks), not a part's shape.
    A third try, the reference's fender nodes declared (`fit_points.py`, fenders as body; both
    reductions make the fender body): the declared seed does not survive the reduction (the
    nearest twin node stays 128 mm away) and the diagonal is unchanged (60 kN); reverted.
  - The rear door's inner fitted as several pieces (`FIT_APART` on both doors, `FIT_BEST_FORM=1`,
    local build `vdb`) failed to build: "not fastened to the rest of it". The cause was not the
    touch test: `apart_from_closures` judged every closure piece against the widest piece (the
    outer skin) plus 3 cm, and the inner's sash (up to the roof rail) and its deep lower panel
    (5 cm inboard of the skin) lie past it, so four of the seven inner pieces were filed as
    body and the door was left as fragments. `closure_main` (param, off) makes a closure's
    extent the union of its pieces on that side at least half the lead's span; brackets are
    still judged against it. Off, the anchor build is byte-identical. Six crashes, first mesh
    (against `vdh`): the 80 offset door 151 mm (215), the 80 pole's pitch 8.1 deg (12.4; the
    references' range to 6.8), the 64 offset door 81 (122); but the 32 pole's door 129 mm (56;
    the references' range 21-56) and its pitch 3.0 deg (2.3); distance 0.248 (0.172), 50 of 60
    rows in range, energy created none. Not adopted: the 32 pole fails. A whole rear door moves
    the 80 crashes the right way, so its pole response is the next thing to trace.
    The two door changes apart (first mesh; `closure_main` on both): the front door's refit
    alone (`FIT_BEST_FORM=1`, 2.5 cm cells; local `vdf`) is what fails the pole: distance 0.204,
    44 of 60 rows in range, the 80 pole's pitch 15.5 deg, its door 277 mm. The rear door's split
    alone (`vdr`): distance 0.174 (0.172), 53 of 60 rows in range (51), the 80 offset door
    142 mm (215), the 80 pole's pitch 9.9 deg (12.4), the 32 pole's pitch 1.5 (2.3, in range);
    the 32 pole's door 81 mm (56; range 21-56) still out. `vdr` is the best build so far.
  - The doors at the measured hinges again, on `vdr` (`closure_places` with the doors; the kit's
    own hinges stand 16-30 cm higher and 5-14 cm inboard of the measured ones): all four doors
    (`vdrh`) distance 0.190, 48 of 60 rows, the 32 pole's door 105 mm, both 80 doors 337-342;
    the front pair alone (`vdrf`) 0.297, 47 of 60, the 32 pole's door 196. Third try on the
    hinges, rejected again; the kit's hinges stay.
  - The 32 pole's door gauge on `vdr` (upper hinge's body node to the latch's): both sides fold
    into a V round the pole, the reference's opening closes 56 mm by 86 ms and springs back to
    25; the twin's 82 mm by 100-110 ms, back only to 68. Neither gauge node's own beams change
    (under 10 mm). Across the pole's station the twin's front door has the reference's steel
    (`steel_cut.py`, 0.6-1.2 m: 320-380 kN of yield against 308-384) but half its beams
    (`crash_trace.py`, 48-56 kN against 103-121) and none in the belt band (1-2 kN against
    14-22): its reduced door has no node on the belt between the hinge and latch ends, 5 flat
    nodes (1) and no braces (9). This is the door layout finding above, now in the pole.
  - `tools/vehicle-kit/crash_viewer/` (committed; runs and data local): two reduced cars crashed
    side by side in 3D on one camera with a time slider; `crash_outlines --positions` now
    writes the static boxes and each body's collision triangles by group for it.
  - The 80 pole's pitch on `vdr` (positions to 450 ms, `crash_viewer/run.sh` with MOMENTS): it
    is the tail lifting as the body bends upward behind the pole, the cabin dropping. Tail
    +509 mm at 200 ms (reference +337), nose -112 (-96); the cabin-to-tail angle -19.6 deg
    (-11.5), the nose-to-cabin -2.4 (-1.0); both settle by 440 ms. Not the mass: mass 1406 kg
    (1404), centre of mass within 2 cm, pitch inertia 2581 kg m2 (2495), mass by zone within
    20 kg. On the struck side behind the pole (z -1.5) the roof band (above 1.2 m) is where the
    two differ: the twin's beams 107 kN along the car against 164, shortening 10 mm (1); at
    -2.0, 54 against 75. The steel there matches (`steel_cut.py`: roof rail 173 kN against
    181, side outer 38 against 47). In the reduction (`FE_SHARE_DEBUG=-1.55,-1.45`) the twin's
    roof steel goes to a cluster of chords at the B-pillar's top (110-138 kN each, between nodes
    0.26 m apart at z -1.31 and -1.57, mostly not along the car), where the reference's has a
    node on the rail at -1.49 between them. Both pole failures (the door's belt and this roof
    band) are the reduction's beams from matching steel, rung 2's finding.
  - Lamps as fitted parts (`LAMPS=1` in `kit_geom.py`, off): the head and tail lamps fitted like
    any skin part (head p95 8 mm, tail 21 mm); a cover's carried box that holds a fitted lamp is
    left out and the lamp takes its bond to the cover (the measured car joins its lamps to the
    cover). Bolted only where it touched the body, a lamp rode on body nodes far from it and the
    collision skin had a gap up to 1 m round it (outer surface to skin p99 0.97 m -> 0.26 m with
    the bond). On `vdr` (`vdrl2`): distance 0.196 against 0.177 without the roof row, and it fails
    the bar on the 80 offset (0.366 against the nearest other car's 0.306): the crash rows move
    by the nodes the lamps reshuffle, not by the lamps' 4 kg. Not adopted; the drawn front and
    the skin are better with it.
  - The roof row is not comparable on a build that loses the floor node under the reference's
    roof gauge: with `TWIN_GAUGE_FIT` its end became a centroid of nodes 0.2-0.45 m apart (one
    under the floor) and read 45-235 mm of roof drop where the cabin held. `TWIN_GAUGE_REACH`
    (off) bounds the centroid; a row whose end is still far is left out by `TWIN_SCORE_SKIP`
    (off), said in the output. `FE_DECLARED_FIRST=1` in the scored route keeps that node but
    worsens the crashes (`vdr` 0.166 -> 0.230, the 32 pole's door 81 -> 127 mm).
  - The reference's door nodes declared on the twin's doors (`fit_points.py --closures`, on the
    lamp build): 0.272, 47 of 60, the 32 pole's door 82 mm, the 80 pole's pitch 10.7. Third try,
    rejected again.
  - The collision skin against the reference's at rest (the viewer's panels; its sheets are
    within a few mm, `shape.py`): by region median 5-25 mm, 95th percentile 43-139 mm (rear low
    worst). The twin's closures get fewer skin triangles (front bumper 15 against 25, doors 12-13
    against 18-20): a door has 12 skin nodes (the flat, beltless door layout again) and its window
    frame's top has none; three upper bumper nodes are left out of the skin because a body
    surface lies 7 mm nearer than their own (`FE_SKIN_DEBUG`: `not skin`, `lost`).
  - What blocks the next step is the reduction's sensitivity: a 4 kg lamp or a declared node
    moves crash rows by more than the changes being judged. The plan's step 3 (hard points as
    seeds, the 1 % gauge test) comes before more part changes.
  - Two node layouts in the noise floor (`floors.sh` `FLOOR_LAYOUTS=1`, off: each mesh also with
    the declared nodes placed first, `x<N>d`). On the same steel the two layouts differ by 30 body
    nodes and the 32 pole's door reads 80-98 mm on one and 142-150 on the other; the skin counts
    alone (x0-x6) spread it 10 mm. Judged on both layouts (eight meshes, the roof row left out):
    `vdr` 0.141 (0.219 without the allowance), the lamp build `vdrl2` 0.121 (0.217), its 32 pole
    crash 0.062 against 0.265. The lamps are adopted for the twin (`vdrl2` the best build); the
    single-layout scores above (0.166, 0.196) were one layout's luck. Still out on every mesh: the
    32 pole's door (80-150 mm; range 21-56) and the fastening count (71; 75-110); the 80 pole's
    pitch spreads 7.7-10.0 on `vdrl2` (range to 6.8).
  - Correction to "the 32 pole's door gauge" above: the twin's front door is not beltless. Both
    doors have 19 nodes in the same rows (the bar's height, the belt at 0.8-1.1 m, the frame);
    the twin's belt beam crosses the pole's station at 0.896 m, just under the 0.9 m band edge
    the "1-2 kN against 14-22" was read in. Along the car at z -1.2 the door carries 315 kN on
    the twin against 304 (belt and the band below together 71 against 82), and the steel the
    reduction shares onto the door's beams there is comparable (`FE_SHARE_DEBUG`). The side's
    members at the pole's stations match too: sill 342-476 kN against 318-377 with the same
    spread across its section (88-139 mm against 96-130), roof rail 121-139 against 125-165.
    So the door gauge closing 80-150 mm (range 21-56) is not the door, the sill or the roof
    rail being weaker at the pole: what holds the gauge's ends (the A-pillar's hinge node and
    the B-pillar's latch node, and their joints to the sill and rail) is the next place to
    measure, at the same cuts, before any change.
  - The 32 pole's door gauge, traced at its ends (`vdrl2`, mesh x0, positions every 5 ms): the
    latch end moves alike on both cars (about 180 mm across, 45-65 along); the hinge end moves
    rearward 104-124 mm by 100-120 ms on the twin against 52 on the reference, as a rigid piece
    (the beams at the hinge node change under 10 mm). The roof rail at 100 ms: the reference's
    is pushed in most at the pole (429 mm; 356-418 either side), the twin's least at the pole
    (315) and most ahead of it (452): the twin's front turns about the pole where the
    reference's side is pushed in at it. Ruled out at the pole's stations: strength along the
    car of the door (315 kN against 304), sill and rail (above), and the whole section's bending
    in plan (sum of yield times lever squared: 477 kN m2 against 426 at z -1.2, 539/482 at -0.9,
    547/512 at -1.5); the contact by height (each car's nodes reach the pole's face alike at
    every height to 40 ms; door skin triangles span the station on both). A node at the
    twin's sill front (z -0.42) that swings 530 mm is a front suspension arm's mount moving with
    the wheel, not the sill. The side's springs (the emitted beamSpring times cos2 times
    length, along the car) are no softer either: sill 8.4 MN against 6.6 at z -1.2, roof 10.8
    against 8.3, mid 0.5 against 0.5. Left to measure: the A-pillar's joint to the cowl and front
    structure, the far side, and the front's yaw inertia about the pole (what lets the front turn
    as a piece).
  - Where the 32 pole's door gauge closes (`vdrl2` x0 against the reference, rearward move at
    100 ms on the struck side): the A-pillar at belt height (z -0.5) 82 mm against 34, the cowl
    side ahead of it (z -0.25 to 0) 61 against 12, while the sill and the roof rail at the same
    stations move alike: the A-pillar leans back about its foot. Ruled out besides the side's
    members: the front's yaw inertia about the pole (2321 kg m2 against 2315), the door's hinges
    and latch (the same yields, counts and breaks), the hinge pillar (vertical yield across
    belt height 144-177 kN against 78-116), breaks (none on either), plastic work (31.3 kJ
    against 28.9). What differs is one chord: the reference's strongest body beam the twin
    lacks in strength (`twin_graph.py --worst`) runs from the strut tower's top at the cowl
    side (0.53, 0.79, 0.04) to the dash's lower corner at the rail root (0.41, 0.35, -0.26),
    166 kN, and its twin 37 kN. The reduction puts the reference's front rail rear steel there
    (`FE_SHARE_DEBUG` at z -0.1: 442 kN of share from the rail's rear sheet onto that chord),
    a diagonal that braces the cowl against moving back; the twin's rail (fitted, p95 17.5 mm)
    spreads onto shorter beams along the rail. Matching steel, different chords: rung 2 again,
    now at one named place. (Seen in passing: the reference's own 32 pole run creates 0.3 % of
    its energy, 142 J, over the 0.1 % rule; the twin creates none.)
  - Why the twin's chord is weak, measured (`FE_SHARE_DEBUG` at z -0.1, the same rail cell in both,
    121 kN in the reference and 167 kN in the twin): the reference's cell holds one chord and
    gives it all (221 kN at that cut); the twin's holds three from the rail root, to the tower
    top, to the A-pillar's battery mount (0.47, 0.54, 0.38) and to a node at (0.53, 0.61, 0.22),
    70 kN each. That last node is the battery's second mount: the measured car hangs the battery
    from a hold-down rod up to the tie bar, which the twin does not build, so the kit joins the
    mount at the body's nearest point, 186 mm away on the rail. One try, data only (that mount
    moved to the rod's join to the tie bar, both layouts, `vdrlB`): the node is gone, but the
    chord falls to 27 kN, not up; the rail's steel goes to other beams at the root. The 32
    pole's door 91-101 mm on the first layout (80-89), 141-147 on the second (142-148); the 80
    pole's pitch 7.9-11.1 (7.7-10.0); distance 0.144 (0.121), 0.204 without the noise
    allowance (0.217). Not adopted; the share split is not the cause. Two tries at this
    finding are spent (the side's members and springs, then this), so it stops here. What
    stays measured: on the second node layout the door reads 142-148 mm in every build,
    so a fix has to move both layouts, and the twin's gauge end at the latch is 66 mm from the
    reference's.
- Fastenings, 71 against the range's floor of 75 (the reference itself). Against its own
  reference the twin has one front cover bolt fewer (6 of 7), two steering mounts fewer (the
  reduction's four-corner fallback for a loose rack, above) and one front subframe mount fewer
  (a third rear cluster 7 cm from another, above). The cover's: `fit_lumps.py` writes each
  cover's places clustered at 0.2 m and the reduction clusters a bumper's join points at
  0.2 m again. One try, data only: every raw join point written (11 front, 15 rear), so only
  the reduction clusters. Still 6 on every mesh (its greedy clusters take the group's other
  joins too), distance 0.138 (0.121). Not adopted; the row stays out by 4, 3 of them the
  reduction's own artifacts on the reference.
- Collision skin against the paint (the drawn panels of the measured car; the cars' fitted
  panels are within a few mm of each other), not against the reference's skin: the
  reference's skin is no better a yardstick (its front cover's skin nodes sit on the foam
  behind the cover, 14 cm behind the paint). Paint to nearest skin, median / p95 mm, twin
  against reference: hood 9 / 28 against 15 / 22, trunk 18 / 92 against 10 / 59, doors 21-27 /
  123-132 against 23-30 / 123-138, rear cover 28 / 252 against 32 / 153, side panel 47 / 154
  against 46 / 136, roof 9 / 27 against 12 / 30, front cover 64 / 247 against 44 / 288,
  front fender 103 / 254 against 62 / 130. Both cars spend the same body skin budget (165
  nodes, 33 added); over the whole body the twin's skin is as close (FE to skin 22 / 108
  against 22 / 118). The fender was the twin's own gap.
  - Cause: a part hinted body (`kit_hints.py`: the fenders) is classed body but hosted by no
    group: the welded components take only unclassed parts. Its steel, its 3.2 kg, its outer
    surface and its declared nodes were in no group (the reduction seeds a hard point only on
    a grouped part). Fixed with the hints' `body_host` (`fe_import::classify`, off by default:
    a hinted body part joins the heaviest welded component), which `kit_hints.py` now writes;
    a reduction without it is byte for byte as before (checked on the lamp build), and the
    measured cars' own hints do not set it.
  - Hosted (`vdrlO`, both node layouts): front fender 28 / 58, side panel 42 / 130 (both closer
    than the reference's), body 689.5 kg (683.0). Crashes: distance 0.142 (0.121), 0.224
    without the noise allowance (0.217), 54 of 60 rows in range (51). In now: both front
    crush peaks and the side crush; out now: the offset crashes' seam opening p90 (64: 100-174
    mm against up to 113; 80: 204-238 against up to 161; on the second layout 75 and 83
    before), the seams between hood, door and a fender that is now there to crumple. Pictures
    (80 offset at the peak, struck corner, before / hosted / reference): before, a hole
    between the front door and the block where the hood and cover float; hosted, a fender
    crumpled under the hood as the reference's is. Adopted.
  - Also tried: the reference's skin nodes declared as well (`fit_points.py`, its `bs` nodes,
    fenders included): with the fender unhosted they were dropped (distance 0.067, 49 of 60);
    with it hosted, 0.126, 51 of 60 and no closer skin than hosting alone. Not kept.

### The 80 offset's door is not the door (2026-12-04)

The hosted twin's front-door opening closes 250-272 mm at the 80 offset against the
reference's 104-106, and its top frame seams open 380-406 mm against 166. Two tries on the
door, both not kept:

- The reference's skin nodes declared (`--skin-nodes`, above): the upper A-pillar holds (+6 mm
  against -46 at 20 cm ahead of the door), and the weakness moves into the door's upper half
  (2.4 kN carried at mid-door against 61.5).
- The reference's own door nodes declared on the twin's front doors (`fit_points.py
  --closures`, with the fender hosted; `vdrlC`): 91 nodes on 40 parts, reference to twin node
  p90 47 mm (187 before), 94 % of the reference's beams. The seams come close (80 offset p90
  95-210 mm against 200-238; 64 offset 66-115 against 100-176; reference 48-100), but the
  door gauge gets worse (80 offset 326-423 mm, 64 offset 169-271, 32 pole 96-161) and so
  does the pitch at the 80 pole (5.8-11.0°). Distance 0.168 (0.142), 51 of 60 (54).
  Not adopted.

What was then measured, the reference's door against the twin's (left front, x > 0):

- Lengthwise strength through the door by height (the sum of each lengthwise beam's yield
  along the car): about 580 kN in both. The twin has more at the intrusion beam's height and
  about 40 % less at 0.8-0.9 m; nowhere is it missing.
- Its joins to the body: six hinge clusters at 16 / 40 kN and two latches at 20 / 50 kN in
  both, the same counts. One artifact with `--closures`: the twin's second latch takes the
  declared belt node at 1.07 m (the reference's is at 0.49 m), the latch's join snapping to
  the nearest declared node. The build without it had both latches low and the same 260 mm.

So the door's steel, its nodes and its joins are the reference's, and the opening still
closes 2.5 times as much: what closes it is the body around the door (hinge pillar, A-pillar
root, sill and B-pillar), which is where the pole's door finding pointed too (the front
turning about the pole as a piece, the A-pillar leaning back). Next: compare the opening's
four corners' paths (hinge pillar top and foot, B-pillar at the belt and the sill) through
the 80 offset, twin against reference (`crash_outlines --positions`), and the steel and
beams of whichever corner moves most.

The four corners of the opening through the 80 offset (hosted twin, first layout, against
the reference; `crash_outlines S01 --positions`, rearward travel relative to the rear body,
at 60 / 80 / 100 ms):

- The opening closes from the bottom. Hinge pillar to B-pillar at 0.5-0.8 m: 120-262 mm
  against 57-132; at 0.95-1.1 m: 66-98 against 87-157 (the twin's top closes less). The
  gauge's hinge node sits at the twin's upper hinge (1.00 m; the reference's at 0.85 m).
- The hinge pillar's middle and foot go back 1.5 times as far (0.85 m: 246-338 mm against
  126-222), and so does the floor beside the tunnel ahead of the seat cross member, which
  folds over 20 cm (z -1.0 to -1.2 at x 0.4-0.5: 289 to 85 mm against 162 to 110).
- Not the steel or the beams there: across that fold, the floor's and sill's steel
  (floor 0.75-0.77 mm, the rail's extension under the floor, the cross member; sill area
  about 830 mm² in both) and the beams crossing it (174 kN along the car against 189, same
  node pairs) match. The seats' steel is not it either: the reference's reduction carries
  all but 8.7 kg of its 68 kg of seats as trim (mass, no strength). One weak link: the
  floor-to-sill diagonal, 2 kN against 11-12.
- What pushes them: the struck front wheel goes back 768-1056 mm by 100 ms against
  532-766, and 370-590 mm inboard against 280-330. Its mounts are the reference's (12
  beams, 1860 kN). The body nodes it hangs from are not held: the strut tower's top goes
  back 301-462 mm against 145-273 and the cowl at the hinge pillar's top 287-326 against
  121-210. That is the front's upper load path, where the 32 pole's entries already found
  a cowl-to-rail-root chord the reduction gives the reference and not the twin.

Next: the strut tower and cowl at the struck corner, twin against reference (steel at cuts
through the tower and cowl, the beams between tower top, cowl and rail root, the chord).

That chain is the one traced before the fender was hosted (the tower diagonal, 166 kN against
33, three tries spent: the layout, the battery tray, the fender nodes). Hosted, the diagonal
is 37 kN. One more candidate found this time: the cut 25 cm behind the struck tower
(z -0.18) holds 1028 kN of body steel in the reference against 734 in the twin, the
difference the brake booster's shells (192 kN; bolted to the dash by a rigid link, so its
reduction makes them body; the classifier filed them as powertrain mass) and the cowl tray
(79). Fitted as a kit part (`part_classify` `brake_booster`, one member, 4 sheets, 1.53 kg,
median 1.6 mm), local `vdrlK`: the diagonal 58 kN, the 80 offset door 262-282 mm (250-272),
distance 0.147 (0.142), 54 of 60. Not adopted, switch removed. Four tries on the diagonal
now; it is the reduction's sharing of the rail root's steel between beams (the rung-2
finding above), not a missing part.

Why the twin's reduction halves the diagonal (both node layouts; `FE_SHARE_DEBUG=-0.25,0`):
the rail's closed cell behind the tower is the same box in both cars (x 0.43-0.51, y
0.42-0.58 at z -0.13; 149 kN in the twin, 117 in the reference). In the reference only the
tower diagonal crosses it; in the twin a second chord, rail root up the rail to a node at
its top (0.47, 0.54, 0.38), crosses it too, and the two tie for it (`partition`). The
reference has a node there (on its battery tray's brackets) and no beam from the rail root to
it. Not the beam rule's steel test: both segments pass it (samples 7-44 mm from steel against
an 80 mm tolerance). It is the sheet pass's nearest twelve: declared, the reference's node
snaps 4.6 cm onto the twin's rail (no tray steel there), and from it the rail root ranks 12th
in the twin and 14th in the reference. A rank at the edge of the twelve decides which of two
equally valid beams is made, and with it whether one chord or two share the cell. Both cars
have about 55 beams passing within 3 cm of another node, so no rule against beams through
nodes would tell the two apart. Options left, none tried: the tray's brackets as steel the
fitter keeps (they are under its least mass; the battery tray part brought the node within
3 mm and the beam still came, from a node nearby), or a reduction rule that does not depend
on a twelve-neighbour rank (it would change every converted car, the references included,
and their measured range with them).

A tighter reach for declared nodes (`fit_points.py --reach 0.04`, local `vdrlT`: a reference
node more than 4 cm from the twin's steel is left to the reduction): only the declared
layouts change; the diagonal stays (54 kN); their 80 offset door 200-215 mm (250-272) and 64
offset door 97-113 (129-173), distance 0.138 (0.142) but 51 of 60 rows (54): side crush and
the pole's peak deceleration fall just under the range and the 80 offset's crush with them.
Not adopted (it does not act through the diagonal, and rows went out). Pictures of the
adopted build beside the reference (wall and offset 80, pole 32; part outlines at 0, 60,
120 ms) show the offset finding by eye: the twin's struck corner goes deeper, its hood
folds behind the block and a front panel sweeps back under the front door, which is crushed
at its lower front by 120 ms; the reference's hood holds as a wedge and its door keeps its
shape. The wall is alike.

### The diagonal does not hold the reference's door (2026-12-04)

`FE_SHEET_NEAR=N` (`connect.rs`, measuring only, default 12): the sheet pass's neighbour count.
Re-reduced at 12 both cars come out byte for byte as stored; at 14:

| | diagonal kN | 80 offset door mm | 64 offset door | 32 pole door | 80 pole pitch ° | 80 offset seams p90 | 80 offset crush |
|---|---|---|---|---|---|---|---|
| reference, 12 | 166 | 105 | 66 | 56 | 6.1 | 75 | 447 |
| reference, 14 | 78 | 94 | 58 | 59 | 7.0 | 145 | 499 |
| twin, 12 (two layouts) | 37 / 56 | 265 / 261 | 142 / 145 | 88 / 163 | 7.4 / 7.3 | 216 / 223 | 295 / 329 |
| twin, 14 | 25 / 27 | 302 / 351 | 202 / 236 | 44 / 93 | 8.3 / 11.3 | 213 / 239 | 265 / 303 |

- The reference's own diagonal halves and its door does not move: the diagonal is not what
  holds the reference's door, and the four tries on it (layout, tray, fender nodes, booster)
  aimed at the wrong lever. The chain above (tower top, wheel, hinge pillar foot) is how the
  twin's door closes, not why the reference's does not.
- The reference's own reduction moves its seams p90 from 75 to 145 mm and its 80 pole pitch
  from 6.1 to 7.0 deg on one neighbour rank: rows at that size are inside the reduction's
  noise, for the reference as for the twin.
- What does differ: the 80 offset crushes the twin's front 265-330 mm against the reference's
  447-499. Station strengths across the car (`strength.stations`): the twin's front is 15-27 %
  stronger at z 0.33 and 0.05 (419-443 / 397-414 kN against 348 / 350) and 43 % at the dash
  (z -0.52: 2088-2120 against 1477), weaker only at the nose (z 0.63: 82-106 against 189).
  At z 0.33 the struck rail is one 2.88 mm sheet, 1140 mm² (the reference's inner and outer
  893 mm²): the kit cuts a member into at most three runs of one gauge and merges runs whose
  walls differ under 20 %, so the rail's 2.35-2.67 mm front is averaged into its 2.8-3.2 mm
  root (`wall_runs`).
- Tried: a smaller merge share (0.08) with six runs (a fit parameter, the default build byte
  for byte unchanged, checked): the rail's front run 2.62 mm, but its 0.3-0.49 run 2.93 (the
  reinforcement there). Own layout: the 80 offset door 228-241 mm (250-265), seams 154-189;
  declared layout: door 381-399 (261-272), crush 417-449 (the reference's 447). Distance 0.156,
  50 of 60. Not adopted, parameter removed.
- The two node layouts of the same steel now differ by 150 mm on the 80 offset door, more
  than any change tried moves it. Next is not another change to the door's load path: it is
  the twin's dash and cabin front (the 43 % at z -0.52), measured part by part against the
  reference, and the noise of both layouts as a bar on that row.
- Measured first (z -0.52, left, body steel only): 3555 kN in the twin against 3621 in the
  reference, so the dash's raw steel is equal; the reference's includes its steering column,
  instrument-panel beam and parking brake (about 1100 kN, classed body by its reduction), the
  twin's a heavier rail root (1919 mm² against about 1550) and its hinge pillar in five runs.
  The 43 % is in what each reduction makes chords of, not in the steel: the next measurement
  is the station's chords by part (`FE_SHARE_DEBUG` at z -0.52) in both cars.

### A wall run is judged as its member (2026-12-04)

- The station's chords by part (`FE_SHARE_DEBUG` at the dash, left, every piece): the
  reference's cut gives its chords 2367 kN, the twin's 3529. The twin's extra comes from its
  cross-car beam's end bracket (615 kN) and hinge pillar (532 kN); the reference's matching
  bracket and its instrument-panel beam give nothing.
- The cause is in how parts are judged, not in the steel. The reduction counts a part's steel
  at a cut across the car only when the part runs along the car: a member (elongated steel)
  whose axis is within 60 degrees of the car's, or a panel whose normal is not along the car
  (`strength_wire::PartShape`). The reference is judged by whole parts. The kit splits a
  member into up to three gauge runs (`NAME_s2`, `NAME_s3`, `kit::wall_runs`), and each run was
  judged alone. The bracket as a whole is a vertical member (axis 0.03, 0.96, 0.28; ratio
  5.9), like the reference's (0.06, 0.93, 0.36; ratio 4.5), and is not counted; its three runs
  are stubby plates facing across the car, and each was counted. Judged whole instead of by
  run, 24 of the twin's runs change: hinge pillars, B-pillars and the bracket become vertical
  members, and two front-rail runs and a radiator-support run become members along the car.
- Change: a summary part may name the part it is judged with (`shape_of`, data; the
  reduction's `CutMesh::part_shape_of`), and the kit's writer names each run's member under
  `KIT_RUN_SHAPE=1` (off by default). The reference's reduction is byte for byte unchanged
  (checked: `coarse.json` and every share line).
- Measured (six crashes, eight node layouts): not adopted. The twin moves nearer its
  reference on the score (0.127 to 0.080 with the noise allowance, 43 to 51 rows nearest), and
  the offset seams come into range (80 offset p90 212 to 45 mm, 64 offset 136 to 51). But the
  cabin gives way: the 80 offset's roof drops 470-500 mm on the twin's own layouts (the
  reference's 60) and its door opens 340-460 mm on the declared ones (105); without the noise
  allowance 0.266 against 0.220, and 49 of 60 rows in range against 54. The station strengths
  hardly move (the dash 1997-2088 kN against 2023-2120), so the change acts through the member
  chords (`members.rs` also reads `part_shapes`), not through the stations. The reference's
  own B-pillar and hinge-pillar parts are vertical members not counted along the car, so
  judging the runs whole is the faithful reading; the next step is to find which member
  chords the twin's cabin lost under it, against the reference's chords at the same places.

### The offset's wheel, and the fender the reduction counts as rail (2026-12-04)

- A review of every crash in pictures (drawn body and collision panels, twin beside
  reference) put the door rows second. The twin's drawn body is open at its seams, ragged at
  its edges and shows carried boxes through its bumper covers at rest. In the offsets its front
  engages the block differently. The door rows move 150 mm on the node layout alone.
- The offset's front, measured (80 offset, struck side, travel back relative to the cabin): in
  the reference the rail ahead of the axle crushes before the wheel moves (at 40 ms the rail's
  middle 264 mm, the hub 144); in the twin they go together (234 and 222), the wheel ends 50 to
  55 % further back (686-732 mm against 467) and drives the hinge pillar's foot back 90-145 mm
  (the reference's 12). The rail's tip crushes less (769 against 904 mm at 60 ms).
- At the cut ahead of the axle (z 0.33) the twin's upper outer steel (y 0.6-0.9) holds 109 kN
  of beam strength against 59 and barely shortens. The raw steel there is equal (304 against
  299 kN). By piece (`FE_SHARE_DEBUG`): the twin's fender gives the upper rail's chords 104-110
  kN; the reference's gives nothing at any cut. The reduction reads a reference fender as a
  welded group bolted to the body and keeps it out of the body's strength
  (`strength_wire::assign` masks out a group's `joined` parts). The kit hints its fender
  `body` and `body_host` puts it in the body's welded component, so its steel counts.
- Change: `Hints::body_joined` (`KIT_BODY_JOINED=1` in `kit_hints.py`, off by default): the
  hosted parts are the body's joined parts, as the reference's fender is.
- Measured (eight layouts re-reduced with the hint, six crashes; a control re-reduction
  without it reproduced the adopted car byte for byte): not adopted. The 80 offset's door
  232 mm (261; the reference's 105), the 64 offset's 123 (140; 66); crush unchanged (312
  against 308; 447); the 80 offset's seam p90 238 (212; 75), so that crash fails its bar
  (0.292 against the nearest other car's 0.282). Distance 0.095 (0.127), without the noise
  allowance 0.220 (equal), 53 of 60 in range (54). The struck wheel's travel did not move
  (750 mm against 732; the reference's 467); the upper beams ahead of the axle went from 109 to
  78 kN (the reference's 59) and still barely shorten. The fender is not what sends the block
  into the wheel. Two tries at the front's strength (this and the runs judged whole) have
  not moved the wheel: the next measurement is what the block touches first and what holds
  the wheel back in the reference (the beams at the hub nodes, `crash_trace.py node=`), not
  another strength change.

### The drawn body at rest: grooves measured, carried boxes not drawn (2026-12-04)

- What the pictures showed at rest (painted twin beside its reference, four views): white
  blocks standing out of both bumpers, dark cracks along the hood, fenders, roof edges and
  doors, and a jagged front. The bind is exact at rest, so all of it is the drawn mesh.
- The blocks are a cover's carried parts (`kit::lumps::cover_parts`, `{cover}_part_{k}`: a
  plastic box over a foam absorber's or a bracket's extent, carrying its mass). They are drawn
  no more (`fe_summary_asm::write_visual`, as the riding-mass boxes): drawing only, the summary's
  physics files are the same byte for byte.
- The cracks are the 5 cm physics grid's staircase edges: the build the crash films used was
  made from a fit without drawn grids (`FIT_DRAW_CELL`). The 8 mm drawn grids of an earlier fit
  grafted onto the adopted fit (27 outer parts; 26 have the same physics panels, one, the hood's
  right outer, was refitted as several sheets since and takes the old single drawn grid on its
  first): nodes, triangles and model the same byte for byte.
- `tools/vehicle-kit/seam_gaps.py` (new) measures it, the same way for any car: depth images
  from six views, a ray every 5 mm, and a crack is a pixel deeper than both pixels across it
  (row, column or diagonal, one to four pixels away) by over 15 mm. It reads no names, so the
  kit's open sheets and a converted car's closed panels are measured alike; shut lines and
  wheels are grooves too, so a car is judged against its reference, not zero. Seen from above
  (the view where the twin differed most): 2,134 cm² on the 5 cm grid, 1,611 with the drawn
  grids, the reference 913. What is left is along the hood's edges and the roof's sides.
- The six crash sheets redrawn with the grafted grids (same physics, same runs), viewed beside the
  earlier set: no cover blocks in any crash, fewer and shorter cracks along the doors and sills,
  the front reads like the reference's. Thin dark lines stay along the hood, bumper and door
  edges at rest. This is the drawing to film from; the physics fit is unchanged.

### What holds the offset's wheel: the strut tower's diagonal to the rail's rear (2026-12-04)

- Measured (80 offset, positions every 5 ms, `group_travel.py`, `crash_trace.py node=`): the two
  cars match to 30 ms; then the twin's struck hub runs back faster (373 mm against 237 at 50 ms).
  The suspension links do not change length: the hub follows the body nodes it hangs on, and the
  difference is the strut tower's top (51 mm back at 50 ms in the reference, 197 in the twin).
  The reference holds its tower top by one beam down and back to the rail's rear at the dash
  (166 kN, the yield cap; it shortens 7 mm); the twin's same beam is 37 kN in its eight layouts
  (56 with declared nodes first) and shortens 62 mm. Behind the tower the cowl, dash top and
  A-pillar base then give in the twin (110-210 mm at 50 ms against 32-48).
- The steel is there (the rail's rear at z -0.1: 1,201 mm² in the twin, 1,017 in the reference);
  the reduction shares it differently (`FE_SHARE_DEBUG`). In the reference every share of the
  rail's rear at those cuts goes to the tower diagonal (98 %); in the twin it was split three
  ways, 39 % to the diagonal, the rest to chords from the rail's rear to two other nodes, one of
  them a node the reference does not have: the battery's top mount, snapped 18 cm from its
  measured bracket onto the upper rail.
- Change: `fit_lumps.py` LUMP_VIA=1 (off by default) writes, for a mount on a bracket the twin
  does not build, where the bracket is fastened to the structure and its own steel (`via`: place,
  gauge, area; within 0.5 m); the kit builds that bracket (`kit::lumps::bracket`: body steel
  welded there, the block bolted to it, its mass taken off the block's). Three brackets: the
  battery's two and the engine's right mount.
- Measured (four layouts, six crashes): the battery's node now sits where the reference's does
  and the extra chord is gone, but the tower's diagonal only rose to 51 kN, and the offset did not
  improve (80 offset door 281 mm against 261; distance 0.218 against 0.127 on a different layout
  set, without the noise allowance 0.231 against 0.220). Not adopted.
- Next: the rail's rear. The twin's fitted rail section ends at z -0.19; the reference's rail rear
  runs to -0.26/-0.28 and the steel at -0.2 is 816 mm² against 1,008. Fit the rail's rear to its
  measured extent (`steel_cut.py front_rail L`, `shape.py` on the rail parts), then the tower's
  diagonal (`crash_trace.py node=` on the tower top) before any crash.

### The diagonal's rivals: a node the reference stands on its exhaust (2026-12-04)

- The rail's rear is not short of steel where the diagonal reads it. `FE_SHARE_DEBUG` from z
  -0.07 to -0.17: both cars' rail rear is one closed cell of the same force (reference 117-121 kN,
  twin 140-149). In the reference one chord crosses that cell, the tower's diagonal, and takes
  all of it; in the twin two more chords to the rail's rear node cross it (to the battery's
  mount, and to a node on the upper rail 10 mm from the reference's own), and the cell is
  shared three ways (two after LUMP_VIA moved the battery's node). The shortfall at z -0.2
  (816 mm² against 1,008) is ahead of the diagonal's governing cuts.
- Why the extra chord: `connect.rs` joins each node to its 12 nearest where steel runs between
  them. The line between the two nodes stays within 44 mm of steel in both cars (`linesteel`,
  BVH distance from seven samples to each summary's sheets), but in the reference the rail's
  rear is that node's 15th nearest and in the twin its 13th. The node the twin lacks is a body
  node on the reference's front exhaust pipe under the engine (497 mm from any twin node): the
  reference's reduction files its exhaust pipes as body (`--groups`: front, middle and end in
  the body group), the twin carried its exhaust as riding mass.
- Change: `part_classify.py` EXHAUST_BODY=1 (off by default): the exhaust's pipes (not the
  manifold) are a catalog body part, `exhaust_pipe`; `fit.py --part exhaust_pipe` fits them (two
  members: the front pipe inside the bars, the middle pipe and muffler 34.5 mm at the 95th
  percentile), and `fit_lumps.py` leaves them out of the riding mass (18 kg; its control
  reproduces the adopted lumps byte for byte). The rear subframe's fourth mount then bolts to
  the pipe where the reference's join is, not snapped.
- Measured (`vdrlX`: the adopted build with the exhaust as body; eight layouts, six crashes):
  the exhaust's node is there (37 mm from the reference's, was 171), the chord to the upper
  rail is gone, and the tower's diagonal reads 55 kN on the layouts without declared nodes
  first and 133 with them (adopted: 37 and 56; reference 166). The 80 offset's struck door
  closes less, 204 mm against 261 (reference 105); its crush is unchanged (293 against 307,
  reference 447). But the front now crushes less in the 64 offset (237 mm, below the
  references' least, 246: it LEFT the range) and the front's seams open more: the wall's p90
  75 mm against 50 in every layout (the fenders' top front corners 334 mm against 221, the
  front doors' upper seams 85 against 42), the 80 offset's 261 against 212. Distance 0.135
  against 0.127, without the noise allowance 0.260 against 0.220; 53 of 60 rows inside the
  range against 54. Not adopted: it helps the door and hurts the front's crush and seams.
- Two tries on the diagonal (the battery's bracket, the exhaust's nodes), each moved the
  diagonal and neither moved the offset as a whole toward the reference: with the diagonal
  stronger the twin's front crushes less where the reference's, holding its tower at 166 kN,
  crushes more (447 mm in the 80 offset against the twin's 293-307). So the twin's front is
  stronger than the reference's somewhere else along the crush path. Next, before a third
  change: the front's crush force by station in both cars over the first 40 ms of the 80
  offset (`crash_trace.py z=` at -0.24, 0.05, 0.3, 0.5 on the struck side), naming the members
  that hold in the twin and fold in the reference.

### The front's upper path reads two to three times the reference's (2026-12-04)

- Measured (80 offset, struck side, `crash_trace.py z=` at 0.5, 0.3, 0.05, -0.24 on the adopted
  build's x4 layout and the reference): the lower bands match within a fifth; the body's band at
  0.6-0.9 m above the ground (the upper rail and the apron above the strut tower) is 114 kN
  against 67 at z 0.3 and 139 against 86 at 0.05, and it holds (shortens 39 mm by 40 ms, the
  reference's folds 79-97). Beam by beam, between nodes that match within 6 cm: the apron's
  chords from the upper rail to the tower's rear top read 23.4 kN against 9.7, 21.9 against 7.7
  and 12.8 against 3.6, and the reference's fold by up to 284 mm where the twin's shorten 9-21.
  (The engine's beams across those cuts also read 87 kN against 22-27.)
- What feeds them (`FE_SHARE_DEBUG`): one strip of the strut tower's wall (98 kN at z -0.01;
  the reference's tower top 43). The twin's tower is the reference's seven sheets fitted as one
  piece at 1.54 mm (1.93 as built: the part's mass over its fitted area), where the reference's
  housing is 1.08 mm with a 2.88 mm cap and small plates; a strip's strength goes about as its
  gauge squared. The same over-read was measured before at -0.24 (193 kN against 56; apart 51),
  but only tried in a batch of eight parts apart.
- Change: the strut tower alone fitted apart (`FIT_APART=strut_tower fit.py --part
  strut_tower`, local `parts/st_apart.json`: ten panels, each at its own sheets' gauge, the
  housing 1.11 mm, all inside the shape bars) on the adopted build, local `vdrlA`.
- Measured (`vdrlA`, eight layouts, six crashes): the tower's cut steel now matches the
  reference's within 4-10 % (z -0.01: 1,395 mm² against 1,345; the adopted build 1,055), but the
  apron's chords did not weaken (24.6 → 29.2 kN, 24.4 → 20.4, 17.8 → 17.4) and the crash barely
  moved: 80 offset crush 281-341 mm (reference 447), struck door 254-277 (105). Distance 0.125
  against 0.127 (inside the noise), without the allowance 0.236 against 0.220; 52 of 60 rows
  inside the range (two LEFT: the 64 offset's roof, the 80 wall's side crush). Not adopted.
- Why the chords did not weaken (`FE_SHARE_DEBUG` re-reduction of x4, byte for byte the build's
  car): the tower's pieces at z -0.01 read 259 kN in the twin against 169 in the reference from
  the same area, the fitted cap (one smooth panel, 3.28 mm as built for the reference's 2.88)
  now feeding them (161 kN to one chord where the reference's cap gives 43). The reference's cap
  has the strut's hole and its bends: as strips it reads less than a smooth sheet of its area.
  And the shares go to two chords (101 and 84 kN) where the reference's spread over four.
- Two tries on the front's upper strength (the diagonal's rivals did not count: they were the
  diagonal), with the steel now matching cut by cut: what differs is how the reduction reads
  and shares it, which follows the fitted shape (a smooth panel where the sheet has holes and
  bends) and the beam graph between the layouts' nodes. Next, before another change: rung 2 of
  the ladder on the front (`twin_graph.py`: the reference's beams between matched nodes, yield
  per beam) to list every front chord the twin has that the reference lacks and the reverse,
  and whether the kit's panel fit keeps a sheet's holes (`shape.py` on the tower cap).

### Rung 3 on the front: the kit's gauges, not the layout (2026-12-04)

- The eight layouts `floors.sh` makes of a build with declared nodes are two: x4, x6, x8 and
  x10 reduce to the same body layout, and so do the four declared-first ones (`twin_nodes.py`
  prints the same numbers for each). A build's spread over "eight layouts" is the spread over
  two node layouts and their four skin budgets; the noise allowance is narrower than counted.
- `twin_graph.py` on the adopted build (declared first, 119 of 132 nodes matched, 94 % of the
  reference's beams present): along the car the front reads 1.31 at z +0.2, 1.25 at +0.4, 1.42
  at -0.6 of the reference's, and per beam only 166 of 580 are within 20 % of the reference's
  yield. Beam by beam the excess is where overlapping sheets were fitted as one wall at the
  part's mass over its fitted area: the rail root's lower chords 97 kN against 40 and 111
  against 61, the apron above the strut tower 2-3x. With the nodes matched, it is the gauges.
- `measured_gauge` (kit parameter, existing; each wall at its sheets' measured gauge, the steel
  its outline lacks riding on the piece), checked at rung 3 in a minute each (`rest.sh`):
  every part: -0.6 1.07, -0.4 0.99, -0.2 0.77, +0.2 1.15, +0.4 1.10, per-beam median 0.86;
  the front's parts only (strut tower, rail root, upper rail, front rail, radiator support,
  front wheel house, cowl, firewall; local `vdrlmgF`): 1.16, 1.01, 0.81, 1.22, 1.16, median
  0.99. It was measured before only on the old layout (nodes a median 109 mm from the
  reference's), where every row was an accident of placement. The front's parts only are
  being crashed.
- Measured (`vdrlmgF`, both layout families, six crashes): the front crushes more, toward the
  reference (80 offset 339 mm against 307, reference 447; 64 offset 272 against 256, reference
  281), but the 80 offset's struck door barely moves (249 against 261, reference 105) and the
  seams do not (209 against 212). Distance 0.183 against 0.127 (the 32 pole's door row is the
  largest gap, unchanged at 129 mm), without the allowance 0.235 against 0.220; 52 of 60 rows
  inside the range, the side crush of both wall crashes LEFT (18 and 44 mm, the references'
  least 20 and 47). Not adopted.
- What the front's tries show together (exhaust nodes, tower apart, measured gauges on the
  front): each moves the front's strength and crush where it was aimed, and none moves the
  struck door (249-277 mm in every build, reference 105, inside the references' range 105-423)
  or the seams (200-260, reference 75, range 64-161). The door and the seams do not follow the
  front's strength; next, trace what the door's gauge nodes are pushed by in the 80 offset
  (`crash_trace.py node=` on the door's hinge and latch nodes, `group_travel.py`) and which
  seam pairs open (`CRASH_SEAM_TRACE=1`), before another change to the front.
- Which seams open in the 80 offset (`CRASH_SEAM_TRACE=1`, adopted build x4 against the
  reference, struck side): the twin's largest are the front door's upper frame against the roof
  rail and pillars, three pairs from the A- to the B-pillar at 216-246 mm (the reference's same
  places 93 and 166, the rest near 75), the hood's rear corner at the cowl 236 mm (not among the
  reference's large ones) and the fender's rear foot 166 (22). The front's crush is not where
  the seam row comes from: the door's window frame peels off the body's opening. Next: the
  front door's frame (sash) and its hold to the opening, part by part against the reference's
  door (`twin_parts.py`, `part_shape.py` on the door's inner and frame, `crash_trace.py node=`
  on the door's top hinge and the frame's top nodes), and the hood's rear hold.

### The hood peaks where the reference's folds: the inner's ribs (2026-12-04)

- Seen (80 offset sheets, twin beside reference, 60 ms and the end): the twin's hood buckles
  into a peak and its rear corner lifts off the cowl (a sheet stands up by the A-pillar at the
  end; the seam there opens 236 mm); the reference's hood folds down across its middle and its
  rear stays down. Hinges and latch are the same in both reduced cars.
- Measured: the hood's own strength along the car (yield x |cos| of its beams across planes)
  is half the reference's at every plane (9-26 kN against 22-43) while its steel matches within
  3 % (cut areas 1,537 against 1,529 mm² at z 0.45). The inner is a near-full 0.65 mm sheet in
  both; what the fit lost is its stamped ribs: on the 5 cm grid the fitted inner is 12 mm off
  its sheet at the 95th percentile (about a rib's depth), and a smooth sheet reads as thin plate
  where a ribbed one reads as channels.
- Change (fit only, `FIT_CELL` is existing): the hood inner fitted on a finer grid (local
  `parts/hood_inner_c015.json`, 1.5 cm: 0.4 mm median, 1.8 at the 95th percentile). The hood's
  strength by plane at rest: 22, 27, 43, 44, 35, 35, 16 kN against the reference's 24, 32, 40,
  43, 42, 38, 22 (2.5 cm: 14, 24, 41, 45, 34, 34, 17). Local `vdrlI015`, being crashed.
- Measured (`vdrlI015`, both layout families, six crashes): distance 0.127 (the same), without
  the allowance 0.229 against 0.220; 54 of 60 rows inside the range, none left or entered; the
  64 offset nearer (0.040 against its earlier gap), the 80 wall farther (0.212). The hood's rear
  corner seam in the 80 offset closes from 236 to 194 mm (declared first 223 → 162); a hood side
  pair at the fender opens 387 mm on the declared-first layout. Judged by the pictures (below).
- Seen (`drawn_sheets.sh`, 80 offset and 56 wall, `vdrlI015` beside the reference; drawn on the
  5 cm grid, so the roof's cracks are the drawing's staircase): the hood still buckles into a
  peak at 60 ms, as in the adopted build; the dark sheet standing up by the struck A-pillar at
  the end is glass-coloured, the windshield's lower corner, in both builds. Not adopted: the
  numbers are neutral and the picture does not change.
- Open: the windshield's corner. Both cars bind the windshield to body nodes (twin 12, reference
  14), and the nodes rise about the same (twin +128 mm at 60 ms at the cowl's skin node,
  reference +80 to +180 at its own); the twin binds to a cowl skin node at x 0.32 that the
  hood's rear stops against, the reference to its A-pillar base. Next: the bound vertices'
  weights by node at that corner (`bind_report.json`, `fe_import/bind.rs`) beside the
  reference's, and a still of the windshield alone at 60 ms.
- The windshield's corner is physics, not drawing: the still at the end (`film_2_front_right`)
  shows the glass tented up from below at the struck A-pillar's base, and the dash top's node it
  is bound to there (twin b34l, reference b54l, 10 mm apart at rest) rises 256 mm by 60 ms
  against the reference's 166. It is the same mechanism as the offset's wheel: the strut tower's
  top runs back (197 mm at 50 ms against 51) and drives the cowl and the A-pillar's base back and
  up. The door's frame seams, the hood's peak and the windshield all sit on that one place.
  Four changes this session moved parts of it (the diagonal's rivals, the tower's gauges, the
  front's gauges, the hood's ribs) and none moved the tower top's travel as a whole. Next: the
  tower top's travel itself as the measure (`group_travel.py`, `crash_trace.py node=` on the
  twin's and the reference's tower top every 5 ms), with each candidate judged by it in the 80
  offset first, before the six crashes.

### The tower top's travel as the measure (80 offset, seconds a build)

- `out/kit/diag/tower_travel.sh BUILD...` (local; `crash_outlines S01 --speed 80 --positions
  --no-render` at 0 to 60 ms, cached a build): for four places named on the reference (the
  struck tower top, the cowl behind it, the dash top, the A-pillar base) it takes the twin's
  nearest body node and prints its travel back against the cabin's mean (mm). A candidate is
  judged by it first; only one that moves the tower top gets the six crashes.
- At 60 ms, tower top back, layouts x4 / x4d: reference 83; adopted twin 247 / 177; exhaust as
  body 161 / 117 (the least); battery bracket 215; tower apart 231 / 163; front measured gauge
  281 / 195; hood inner 1.5 cm 243 / 178. None reaches the reference; the two layouts differ by
  70 mm on the same parts, so the reduction's choice of nodes there matters as much as any part.
- The cabin side moves the other way: the reference's dash top and A-pillar base go back 40 mm
  with the cowl; the twins' stay put or come forward (exhaust as body, x4d: -50 and -57 mm), so
  the twin's tower top runs back into a cowl that does not yield with it and the A-pillar base is
  levered up instead.
- The joints there (reduced beams' yield): the reference's tower top joins the rail below
  (31 kN), the apron (17 kN) and the cowl (19 kN), and the cowl joins the dash top and A-pillar
  base only weakly (about 2 kN each). The twin's tower top is two nodes joined 26 to 29 kN to
  the rail and apron and 15 to 20 kN to a node behind and below; the cowl-to-dash link is as weak
  as the reference's. The difference is not one weak or strong beam at the tower; it is where the
  load goes after it. Next: the cowl's and the dash's own travel every 5 ms
  (`crash_trace.py node=`) on both cars, to find which member carries the reference's cowl back
  with the dash and which holds the twin's.
- Where the tower top's load goes (`crash_trace.py z=-0.6 --bands 0.9,1.2 --part body
  --beams 14`, exhaust-as-body build, declared-first layout, beside the reference): at the
  A-pillar's lower end, 0.9 to 1.2 m up, the reference's chords from the upper rail's rear to the
  A-pillar base and the dash top carry 18 to 28 kN each and shorten 3 to 11 mm by 60 ms; the
  twin's matching chords carry 12.6 to 13.7 kN and shorten 81 to 93 mm. The band's total is
  114 kN against 142. The reference's held chords push its A-pillar base back with the cowl; the
  twin's give way instead, so its tower top runs back alone.
- The steel there is close; the reduction's split is not. `steel_cut.py` (new: STEEL_CUT_BAND,
  STEEL_CUT_TOP pick the band and how many sheets to list) at z -0.45 to -0.75: in the 0.9-1.2 m
  band the twin has 712 / 1422 / 750 mm2 against 853 (without the steering column) / 1453 / 824;
  the reference's extra steel lower down is its steering column and pedal brackets, inboard
  (x 0.2-0.47), which feed none of these chords. FE_SHARE_DEBUG over z -0.75..-0.35 on both: the
  cuts feeding the chord are alike (twin 91-128 kN past the tower, reference 105-151), but the
  twin's A-pillar cell falls in the boxes of nine chords and each gets 13 to 17 % of it, the
  reference's in five or six and each gets 20 to 46 %. The twin's A-pillar lower is one merged
  sheet (`a_pillar_l_s2`, 0.67 m long) where the reference has four stacked (side panel, pillar
  outer, inner support, inner); the merged sheet's box spans more chords.
- So the tower top's travel is the reduction's partition of a merged sheet, not missing steel.
  Two candidates follow from it, each judged by `tower_travel.sh` first: fit the A-pillar's lower
  part apart (FIT_APART on the A-pillar catalog, as the tower was), so each sheet's cell spans the
  chords its own steel lies along; and, as a measurement only, the twin reduced on the
  reference's node positions (not available today: `--nodes` sets a count, not places), which
  would separate the parts' steel from the layout for every row.
- Measured, not adopted: the A-pillar fitted apart (FIT_APART=a_pillar: three members a side at
  their own gauges instead of one four-sheet member) on top of the exhaust as body. Tower top at
  60 ms 162 / 115 mm (layouts x4 / x4d) against 161 / 117 without it; the dash top and A-pillar
  base still come forward (-39, -48 on x4d). Score 0.131, raw 0.261, 53 of 60 in range; S01-80
  still the one crash past its bar. Splitting the sheet does not change which chords its cells
  fall among: the nodes there stay where they were. That leaves the layout itself (the twin
  reduced on the reference's node places, a measurement the reduction cannot make today).

### The reference's skin nodes declared (fit_points --skin-nodes)

- `fit_points.py --skin-nodes[=Z]` (new, off by default): the reference's body skin nodes
  (`bs...`) are declared on the twin's parts too (only those ahead of z = Z when given), so the
  twin's node layout is the reference's at the skin as well as at the frame.
- All of them, on the exhaust-as-body build (75 declared, 13 out of reach): distance 0.060 (the
  adopted build 0.127), raw 0.168, every crash inside its bar; the 80 offset's seam row enters
  the range (115 mm against 212) and on layout x4 the tower top runs back 127 mm (reference 83),
  the cowl 89 (65) and the dash top and A-pillar base go back with it, 35 and 15 mm (41, 40), the
  reference's direction for the first time. Layout x4d does not follow (252 mm). 50 of 60 rows
  in range: the roof rows leave.
- Seen (`drawn_sheets.sh`, 56 wall and 80 offset): the windshield's corner no longer stands up
  and the hood folds across as the reference's does; but the roof tears across in both crashes,
  more and longer than the earlier build's, where the reference's roof stays smooth. Not adopted.
- Only those ahead of the cabin (`--skin-nodes=-1.0`, 64 declared): distance 0.107, 50 of 60;
  the tower top 165 / 213 mm and the dash and A-pillar base come forward again. What helped is
  the skin nodes behind z -1.0 (the A-pillar's upper part, header, roof rails): the dash is held
  back or pushed back by what lies above it, not by the nodes at the tower.
- The roof row is a gauge artefact as much as a roof: the reduction picks its lower end as the
  body node nearest a point on the centre line at a fifth of the height, which lands on a tunnel
  node (x 0.10) on some layouts and on a floor-pan node (x 0.41) on others; vdrlX reads 1 to
  18 mm on the first and 84 to 257 mm on the second in the same crashes. The score skips it for
  this reason; the pictures judge the roof. Next: why the declared roof skin nodes tear the
  twin's roof (which beams break, and the roof's chords' strength against the reference's on
  the same nodes), then the skin nodes declared everywhere but the roof panel.
- Why the declared roof skin nodes tore the roof: they did not stand. A body's declared points
  are seeds in the order of their parts' names, and those past the body's node count are dropped
  (`FE_NODE_USE=1` lists the ones that took a node). The adopted twin keeps 39 of its 62 declared
  reference nodes on the layouts without FE_DECLARED_FIRST (front rails, strut tower, sill, roof
  are late in the alphabet); with the skin nodes declared too, the 13 extra (mostly on the body
  side) pushed the roof's past the count, the roof rails' three nodes were lost (the nearest twin
  node 98 to 124 mm away) and the roof kept 14 nodes of its own skin with chords of median 3.9 kN
  against the reference's 10 nodes at 17.9 kN. Declared first, all 62 stand; with the skin nodes,
  70 of 75.
- `FE_DECLARED_HOLD=1` (new, off by default, with FE_DECLARED_FIRST): the body's count grows so
  every declared node stands, as a frame's does for its seeds (rulebook 12.ao;
  `seed_takes::count_short`). With the skin nodes declared: 74 of 75 stand (one within the
  minimum spacing of another), the roof rails, tower top and cowl within 1 to 7 mm of the
  reference's, 177 body nodes (census band 130-166). Measured on the declared-first layouts,
  not adopted: distance 0.236 against 0.197 without it, the 80 offset's struck door further off
  (440 mm against 375; reference 105), the tower top unchanged (251 mm).
- So vdrlSk's good layout (x4: the dash back with the cowl) is one that lost its roof rails'
  nodes, and the layout that keeps every reference node is worse. The reference's node places
  alone do not make the twin crash like the reference; the chords' strengths on them differ
  (yield twin/reference on matched beams: median 1.06, but only 158 of 529 within 20 %). Next on
  this finding: the matched beams' strength by place (which of the twin's chords on the
  reference's own nodes are far from the reference's, and which parts feed them), with every
  declared node standing, so the layout is no longer a variable.
- What holds the reference's tower top (`twin_graph.py --near 0.02` on the held layout, then
  FE_SHARE_DEBUG over z -0.25..0.03 on both cars): the worst matched beam is the diagonal from the
  strut tower's top down and back to the front rail's root (0.55 m): 166 kN in the reference,
  35 kN in the twin. The reference's diagonal is fed by its front rail's rear part (2.65 mm; a
  cell of 215 to 234 kN that falls in no other chord's box) and its rail's own chord to the root
  carries 21 kN: the rail cells above y 0.45 lie outside that chord's box. The twin's rail
  (2.88 mm, the same cut strength) has its own chords there, a node 22 mm higher at the rail's
  front and one 47 mm from any reference node, and they share the cells: 50 to 83 % to the
  diagonal at a few cuts, 36 to 50 % at the rest.
- So the reference's tower top stands on its reduction's partition (a cell goes to the chords
  whose boxes hold it), and two centimetres of node place move 130 kN between the rail and the
  diagonal. The twin can only match it on the reference's own node set, every node and no other.
  Next: a measurement reduction that takes exactly the declared nodes (no structure seeds, sites
  or skin of its own), so the twin's chords are its steel on the reference's nodes; and a note for
  the reduction's rulebook that a chord's share should not hang on a node's place within its
  noise (a change to every reference car, so the owner's).
- `FE_DECLARED_ONLY=1` (new, off by default, with FE_DECLARED_FIRST; a measurement): the body's
  count is exactly its declared reference nodes' units and it takes no skin of its own
  (`seed_takes::declared_only`, `Budget::only`). With every reference node declared: 140
  structure nodes, none of its own, 103 of 132 within 2 cm of the reference's (the rest snapped
  onto the twin's own sheets); C1 fails (skin p99 0.19 m, band 0.127), so the skin stage loops 18
  times (5 minutes). The tower-top diagonal is still 0.21 of the reference's: on the reference's
  own nodes the twin's rail chords remain. Two reasons, both the twin's steel: its front rail
  runs about 4 cm from the reference's at its front, so the declared rail nodes snap 22 and 47 mm
  off; and `connect` joins two nodes where steel lies within 3.5 to 8 cm of the line between
  them, and the twin's fitted rail and apron put steel along two lines to the rail's root the
  reference has none along (one from a node 5 mm from the reference's, which the reference does
  not join there). Those chords take half the rail's cells.
- Crashed on the declared-only layout (one mesh, six crashes): distance 0.311, three crashes
  past their bars (S01-64, S11-80, S01-80), 54 of 67 rows in range; the tower top runs back
  284 mm at 60 ms. The reference's node set alone does not make the twin crash like it.
- Steel along the lines in question (summary sheets within `connect`'s tolerance of seven points
  on each line): both cars have steel along all three (the tower-top diagonal, and the two lines
  to the rail's root the twin joins and the reference does not), the rail's own sheets in both.
  So which chords exist, and how much of the rail each gets, is decided by the neighbour choice
  (12 nearest) and by which chord boxes hold each cell, both of which move with centimetres of
  node place and of sheet place.
- Where this leaves the 80 offset: the reference's tower top is held by a 166 kN diagonal that
  its reduction made from its rail's rear cells; the twin's steel there is the same within 10 %,
  but none of the layouts or node sets tried gives that diagonal more than 35 kN. Matching it
  through the twin's layout is closed (seven builds this session). A partition weighted by how
  well each chord runs along the member does not close it either: the cut is square to the
  member, so |cos| already says that; weighting by it would move the twin's rail cells further
  off the diagonal (|cos| 0.55 against the rail chords' 0.96), while the reference's diagonal,
  alone inside its cell, keeps all of it. The reference's held tower top is its own reduction's
  artefact (a rail's strength on a diagonal because no rail chord crosses that cell); the twin
  matches it only where its chords happen to cross where the reference's do. Left open, as the
  80 offset's one crash past its bar; the work moves to the second twin.

### The seam rows follow the same tower top (2026-12-04)

- The adopted twin's worst rows are now the seam opening's 90th percentile (offsets at 64 and 80
  and the 80 wall, the twin above). That row has 35 pairs on the twin and 42 on the reference,
  so about four pairs set it. `tools/vehicle-kit/seam_motion.py names` (new; the crash's
  `CRASH_SEAM_TRACE` pairs named by the nearest node) lists them: in all three crashes the same
  three pairs along the front door's upper frame against the roof rail lead (offset 80: 216-247
  mm, the reference's same edge 74-167; offset 64: 103-130 against 85; wall 80: 104-132 on both
  doors against 28-95), then the hood's rear corner and the bumper's struck end.
- `seam_motion.py motion` splits each opening into the door's and the body's travel
  (`crash_outlines --positions`; the outlines' car frame is x across, y up, z along). The door
  ends 120-270 mm further back along the roof rail than at rest, against 35-110 in the
  reference: the hinge pillar and the cowl push it back. Beside it the struck A-pillar's middle
  rises 310 mm in the offset against 141.
- The same tower top drives it in the wall too, measured with the 80 offset's tower-travel
  places: in the 80 wall the twin's tower top goes back 177 mm against the cabin at 60 ms (the
  reference 40), the cowl behind it 185 (41); in the 80 offset 247 (83). So the seam rows and the
  door rows are the tower-top cause above, not the doors' or the roof's own steel; no change was
  made for them. This corrects "the door's window frame peels off the body's opening" (the
  80 offset's seam note above): split into door and body travel, the frame does not peel, the
  door is pushed back along the rail. It extends the windshield note (door frame, hood peak and
  windshield on one place) from the offset to the 80 wall.

### The second twin's pole is struck where its reference is (2026-12-04)

- Checked because the hinge pillar and B-pillar move in opposite order in the two cars in the 32
  pole (the twin's hinge pillar goes in first, the reference's B-pillar): the pole stands 2.07 m
  behind the twin's front and 2.06 m behind its reference's (the scenario aims from each car's own
  front axle and side plane; the pole box in `crash_outlines` output). Placement is not the
  difference. Where each side goes in furthest (relative to the far side): the twin at sill and
  low-door height (0.37-0.58 m, 446 mm at 60 ms). Correction: the reference's deepest nodes at
  0.84-0.94 m (310 mm) are its side mirror (the outermost point, 0.91 m out), not its body; its
  door nodes go in 190-217 mm at 0.37-0.81 m and its sill 180-208. So at the same heights the
  twin's door goes in about twice as far as the reference's (375-446 mm). On the struck side
  (probes on the hinge pillar and B-pillar at 0.35, 0.7 and 1.1 m, relative to the far side, the
  two cars' frames aligned at their fronts: they differ by 1.17 m along the car) both pillars go
  in alike (B-pillar 59-152 mm at 60 ms in the twin, 71-118 in the reference; hinge pillar
  about 0 and -11 to -35). What differs is along the car: both hinge pillars go back 85-130 mm,
  the reference's B-pillar goes back with it (84-93) and the twin's barely (-11 to 35), so the
  twin's door opening shortens 94-104 mm against 25-28. The reference's door ring moves back as
  a piece; the twin's hinge pillar closes on a B-pillar that stays. The twin's door has
  compression-only stops to the B-pillar at 0.31, 0.53 and 0.72 m and carries 170-377 kN along
  the car, so the path exists on paper; the reference's opening is also spanned by long body
  beams (above: "long hinge and floor beams spanning the door opening"), which no sheet makes.
  (Earlier versions of this note read the far side and an unaligned reference.)
- The second twin's struck door against the converted mid-size car's (beams crossing the door's
  middle, yield x |cos| along the car, by height; joins to the body): the twin's door carries
  170 kN at 0.4 m and 377 at 0.6 m, 35 at 0.8 and none above; the converted car's 128, 36, 64,
  43, 40 from 0.4 to 1.2 m. Hinges and latch carry the same hardware strengths in both (144,
  144, 120 kN), the twin's at 0.47-0.76 m against 0.49-1.11. The twin follows its node-beam
  reference here (that car's door nodes stand at 0.30-0.74 m), so the door's height is not a
  fitting error. Not changed.
- Why the second twin's opening closes in the 32 pole (door-to-body beam lengths and door chords
  from `crash_outlines --positions`): the door's compression stops to the B-pillar at 0.53 and
  0.72 m stay at their rest length (engaged), the lowest one opens 161 mm as the door's lower
  rear edge swings in, and the hinge beams shorten 10-30 mm. The door's own chords between its
  hinge and latch edges shorten 64-80 mm at 60-80 ms, nearly the opening's 94-103: the pole bends
  the door into a V and the opening follows its chord. So the twin's door is softer in bending
  across the car than its reference's (which goes in 190-217 mm at the same heights against the
  twin's 375-446). Next: the door's bending resistance in plan, twin against reference (the
  beams crossing a cut through the door at the pole, their yield and lever arm about the door's
  middle plane), before any change.
- Confirmed on today's working build (`CRASH_BEAM_WORK`, 32 pole): equal plastic work in total
  (29.2 kJ against 27.2), but the twin's struck door band does 8.5 kJ of it against 2.5, and the
  twin puts 13 kJ into the 0.25 m stations at the pole (low and mid height) where the reference
  spreads its low side's work from 1.0 to 2.5 m behind the front and does more across the car's
  middle (6.5 kJ against 4.5). The door that bends into a V is the same local collapse the sill
  measurements found.
- Fable's design review of the pole (2026-12-04) ranked four rules: a staggered second node layer
  on a door shallower than the least spacing; the door bearing across the car on its opening's
  flanges; staggered sill walls (a Warren truss in plan, axial capacity held); `FE_PLAN_COUPLE`
  moving M_p/h onto the off-line chord instead of adding it (each cut's axial sum unchanged). Its
  first check, the door stops' directions: at the pole's stations no stop on the door's lower edge
  runs across the car (the nearest pairs run along the shut line or down).
- Tried (local switch, removed): each door node also gets a push-only stop to the nearest body
  node inboard of it, at least half across the car. Within the seals' 0.6 m reach these went to
  floor nodes 0.3-0.5 m in: the pole's door 113 -> 67 mm (reference 27), side crush 431 -> 395
  (345), but the walls' roof drop rose and 44 of 60 rows stayed inside (50). Held to 0.3 m (the
  flange just inside the door): the pole's door 13 mm, but the frontals' doors lock in their
  frames (56 wall 17 and 25 mm, range from 35), the pole pitch leaves, 38 of 60; the new stops
  also displace the door's ordinary seals under the support share's cap. Two tries, not adopted.
  A stop engages at its rest length, so a short stop across the car is a strut from the first
  millimetre; the real flange bears only once the door has closed its gap. Next of Fable's list:
  the staggered second layer on the door (geometry, no new beam kind), judged first by the plan
  moment at a cut through the door at the pole (no simulation).
- The door's plastic moment in plan at the pole's station (beams crossing z -1.43, yield x |cos|
  along the car, about their plastic neutral axis, by height): 2.9 kNm at 0.25-0.45 m, 40.9 at
  0.45-0.65 (417 kN over 0.36 m across), 2.6 at 0.65-0.85, none above. So the twin's door is not
  a one-layer mechanism at mid height (Fable's first rule, the staggered second layer, would add
  little there); it is weak below 0.45 m and above 0.65 m, where the pole also bears (deepest
  door nodes at 0.40 and 0.56 m). Fable's fourth rule (the plan couple moved, not added) can only
  be smaller than the adding version's 117 -> 104 mm; not built. Left: its third (staggered sill
  walls with the axial capacity held), which carries the low band.
- Fable's third rule on the second twin's pole (2026-12-04): the sill's two walls kept as a
  Warren truss in plan (local section points every 0.25 m, one wall each, alternating 9 cm
  across, so both lines survive the 12 cm least spacing), with and without a reduction switch
  holding a cell's axial collapse force when its chords lie apart in plan (so the couple's
  2 M_p / h does not raise the sill's strength along the car). Four meshes, six crashes, the
  same binary, against the working build (47-51 of 67, 17 rows out on the median):
  staggered 42-44 (25 out), staggered with the axial force held 43-46 (24 out), the axial
  hold alone 44-48 (19 out). The 32 km/h pole's door opening grows in each (60 -> 74, 81,
  89 mm against 21-55): the truss in plan does not stop the door ring closing, and holding
  the axial force weakens the cabin elsewhere. Not adopted; both switches removed (an off
  switch that cannot become the default is not kept). Fable's four rules are now tried or set
  aside; the pole's door opening stays the second twin's open finding.
- The second twin pitches the wrong way in its frontal crashes (2026-12-04). Pitch peak is the
  signed sample of largest size (+ nose down), so the trace was read instead
  (`CRASH_PITCH_TRACE=1`): in the 80 km/h wall and the 64 offset the compact reference dives
  4-6 degrees during the hit (front suspension compresses 0.23 -> 0.12 m, the rear lifts off);
  the twin lifts its nose 1.7-3 degrees and its rear corners sink 13-15 cm into the tyres (hub
  and body together), in every build tried. The first twin dives inside the range in every
  frontal, so the kit's back end is not wrong in general.
  - Same in both cars: centre of mass height (0.433 / 0.445 m frame), axle split (rear share
    0.527 / 0.522), suspension rates and lengths, nose height profile at rest (0.20-0.65 m).
  - Static crush line (each cut's axial yield sum, weighted by height): the converted cars
    and the compact reference run 40-200 mm below the centre of mass at every cut behind the
    bumper; the twin -57 to +34 mm. Its upper rails are outside the part table (16.2 kg a pair
    at 2.35 mm against 3.3-6.0 kg at 1.14-1.50).
  - Ruled out, each a measurement on the same reduced car (nodes unchanged): the front's
    beams above 0.6 m at 0.37 and 0.6 of their yield (lift -2.5 to -2.7, from -3.0); the
    powertrain block's links to body nodes above 0.6 m at 0.2 and 0.02 (lift -3.9); ground
    contact (four 0.3 kg bumper-beam nodes only). The plastic work does not reach behind the
    cabin (1.5 kJ of 230 behind the rear seat).
  - Capping the upper rails to the part table's most moves 16 body nodes over 3 cm (42 with
    the radiator support as well): the pitch then reads -0.6 to -6.6 across two near-identical
    builds, the placement noise, so a part change cannot be judged by pitch until the node
    placement is local.
  - The reference's engine differs in how it is held: two-way links only at its mounts (0.47 m,
    90 kN) and the transmission; its firewall and frame are reached through compression-only
    support beams that engage on contact. The twin's rigid block has stiff two-way links to
    body nodes from the cowl top (0.86 m) to the floor 1.2 m behind it.
  - Follow-up, Fable's diagnosis tested (80 km/h wall unless stated; the same reduced car):
    - The rear corner does not collapse: the rear hub stays with the body node above it
      (within 3 cm, axle tilt at most 5 degrees). The whole car pivots: front hubs rise 4-5 cm,
      off the ground; the rear tyres are squashed by up to 12 cm (hub centre 325 -> 190 mm).
    - Fitted on body nodes alone, the cabin turns nose up 2-4 degrees: rigid motion, not a fit
      artefact.
    - Wall friction is not it: friction 0 on the front's nodes lifts the nose more (-5.7), the
      reference's 0.5 on every node changes nothing (-3.8); the twin's nodes carry 0.7, the
      reference's 0.5. The powertrain block reaches the wall only at 60 ms (one node).
    - Strengthening the front's beams below the centre of mass (24 beams, x1.6 and x2.5) lifts
      the nose more (-3.6, -5.8): where the strength sits does not set the sign.
    - Angular momentum about the centre of mass, by group, from positions every 10 ms: the
      reference gains +3700 kg m2/s nose down in its first 40 ms (an outside moment of about
      90 kNm, the wall's force about 20 cm below the centre of mass), nearly all in its body;
      the twin gains -400 to -570 (nose up, the force at or just above it).
    - The two fronts fold opposite ways. Slope of the front end's height change against the
      cabin's over the first 60 ms (+ front up): reference front +17, cabin -6; twin front -6,
      cabin +2. The reference's crush zone folds up and its contacts slide up the wall
      (+0.3 to +0.9 m/s); the twin's folds down and its contacts slide down (-0.6 to -0.9).
    - The rail lines are close: both step down 22 cm at the firewall; ahead of it the
      reference's rail climbs going back (0.31 m at 0.2 m ahead of the axle, 0.43 m at
      0.5 m behind), the twin's runs nearly level (0.37-0.43 m). Next: why the twin's nose
      folds down, from the crush zone's node lines and diagonals side by side with the
      reference's (which way each bay's diagonal runs sets which way it folds).
    - The nose bay's diagonals, side by side in the rail's plane: the twin has strong
      diagonals (36.7 kN) from the low nose (0.35 m) rising back to the strut tower and
      upper rail (0.70-0.79 m); the reference's nose-bay diagonals are 5-13 kN and run both
      ways. Those 56 rising diagonals at 0.37 and 0.15 of their yield (same nodes): the lift
      falls (wall 80 -3.0 -> -2.7 / -2.3, offset 64 -1.7 -> -1.3 / -0.9, wall 56 -3.4 ->
      -2.9 / -2.2) but the twin still does not dive. A contributor, not the whole cause.
    - Where the reference's low load path comes from: its front subframe is a structural
      cradle (nodes at 0.18-0.23 m, tied by 156 kN beams to the nose and the rail roots),
      filed under running gear, so the frame fit made it a 32 kg rigid lump on mounts and the
      twin has no node below 0.28 m under its nose. Tried: the cradle as a kit member
      (nose -> two low cradle nodes -> rail root, the part table's middle gauge 2.21 mm, 15.3
      kg a pair inside its 10.4-26.6), its nodes' mass moved from the lump to the body so the
      car's mass is unchanged. The static crush line falls 15-35 mm at the cuts behind the
      axle; the crashes do not change their sign (walls -3.2 / -6.5, offsets -2.2 / -3.1) and
      the rows fall to 46-48 of 67 (47-51). Not adopted; the switch removed.
    - The rail along the reference's line (climbing going back ahead of the firewall instead of
      level, same members, gauges and sections): the crashes lift more (pitch -6.1 / -4.3 /
      +1.0 / -9.5 / -4.0 / -5.0 deg) and the rows fall to 43-46 of 67. Not adopted.
    - Every one of these tries moves 16-42 body nodes away from the changed part (the
      reduction's placement is global), and pitch swings by up to 7 deg across builds that
      differ by little. No part change can be judged on this twin until placement is local:
      the next step is the plan's step 3 (a node away from a changed part stays where it was).
    - Why placement is global (`FE_PLACE_DUMP`, `tools/vehicle-kit/place_takes.py`): the
      second twin's body is all seeds (184 sites, hinges, mounts, joints, members; the weighted
      sample never runs) and they overrun its count, which cuts them in list order with the
      members last: the front rails keep 1 of 6 stations, the sills and tunnel none. The
      front subframe build (also 24 more front points) moved the cut, and the rear rails lost 5
      stations: that, not the sample, moved nodes at the rear. Every seed held (the count grows
      as a frame's does, rulebook 12.ao; tried as `FE_BODY_SEEDS=1`): body placement becomes
      local (nothing behind z -1.5 moves for the front change), but the body takes 198 nodes
      (band 130-166, car 441 against the reference's 457), the rows are 48-51 (47-51), the
      nose lifts more (offset 64 -4.4 deg) and the pole door opens 126.6 mm (59.7). Not
      adopted; the switch removed. The skin fit is a second global step (12 against 42 skin
      nodes for the two builds). Next: a cut that keeps the count and is local (the seeds
      past the count dropped where the seeds are densest, not at the list's end), then the
      skin fit the same way.
    - A local cut that keeps the count (`FE_SEED_CUT=dense`, `seed_cut.rs`, off by default:
      the sites and joints in order, then every member station that stands apart, the densest
      dropped until the count holds). Byte for byte with it off; with it on the body keeps
      140 / 151 nodes and the front subframe build moves no node behind z -1.5 (before: to
      the rear bumper). The base twin under it keeps 3 front rail, 2 sill and 1 cowl station
      (none before) and loses the roof rail's 3 and 3 of the A-pillar's 5: it dives for the
      first time (pitch +1.9 / +1.6 / +0.8 / +2.9 / +1.1 / +0.9, walls in range, offsets
      under the references' +2.5 / +2.3), but the rows fall to 45-49, the pole door opens
      99.6 mm and the left side crushes 190-293 mm in the frontals. Under the same cut the
      front subframe as a member reads 52-53 of 67 (the best on this twin) with the nose
      lifting again (-0.6 / -0.7 in the offsets) and the pole door 107 mm. So pitch follows
      which stations stand (rail stations low ahead of the firewall make it dive; the
      greenhouse ring's hold the cabin), and the count cannot hold both. Not a default; kept
      as the instrument for judging a part change on one placement (both builds under it).
      Next: the body's count against the reference's own body nodes (the reference has 457
      nodes in all), so the rails and the ring both stand.
    - On the reference's own body nodes (its 162 body, roof and sill-skirt nodes pinned,
      `FRAME_PIN_NODES` with `FE_DECLARED_FIRST=1 FE_DECLARED_HOLD=1`, 160 standing): rows
      51-55 of 67 (the best median on this twin), and the nose still lifts (-3.3 / -1.8 /
      -4.1 / -2.2 deg in the frontals). So pitch is not where the nodes are.
    - Where the crush force runs, by height (each plane's beams' yield x |cos|, its
      strength-weighted height against the centre of mass; local script): with body beams only
      the two cars agree (133-406 kN ahead of the firewall on the reference, 154-610 on the
      twin, both lines at or above the centre of mass). The reference's low path is in its front
      suspension part: eight 156 kN beams from its subframe (0.13-0.17 m up at the axle) forward
      and up to the low front cross node (0.27 m, 0.52 m ahead of the axle) carry 927 kN about
      0.2 m below its centre of mass, and its subframe ties to the body across the axle with
      3110 kN. The twin carries that subframe as a rigid lump on mounts, so its low front node
      has no path back: the wall's force goes up the rails at the centre of mass's height.
      This is the nose-down lever the twin lacks.
    - The front subframe as a kit member on the reference's nodes (the member low front node
      -> two cradle nodes -> rail root, its nodes pinned at the reference's cradle nodes too, the
      part table's middle gauge 2.21 mm): rows 54-58 of 67 (median 56; 47-51 before), the pole
      rows in range; pitch -5.4 / +0.1 / +2.5 / -4.6 / -3.6 / +1.5 (wall 56, offset 64, pole 32,
      wall 80, offset 80, pole 80): the offsets still do not dive. Its low band carries 144 kN
      across the crush zone where the reference's arms carry 927. At the table's widest gauge
      (4.51 mm) the nose lifts more (walls -7.1 / -8.0, offsets -2.0 / -4.4) and the rows are
      52-56: a stronger low path alone does not make it dive. Two tries on the cradle's
      strength; stepping back. Outlines side by side (offset 64, wall 80): both hoods buckle
      up; the reference's front sinks toward the barrier's foot and its body stays flat; the
      twin's hood tents higher, its front crushes less and its rear tips down. Next: where the
      wall's contact force acts on each car over the first 40 ms (height of the contact
      nodes' summed force), since the moment is the contacts', not the paths'.
    - The pitch row reads the rebound, not the dive (`CRASH_PITCH_TRACE`, best build, wall 56
      and offset 64, 20 ms samples): both cars dive first, the twin to +2.0 / +2.2 deg, the
      reference to +5.6 / +4.2. The reference then eases back (+2.4 / +1.2 at 260 ms); the
      twin rocks through to nose up (-2.5 in the wall at 260 ms), and `pitch_peak_deg` (the
      signed sample of largest magnitude) takes that. Its centre of mass falls 10 cm and stays
      down (0.510 -> 0.406 m) where the reference's falls 5 cm and comes back. The suspension
      (`CRASH_WHEEL_TRACE`) shows it: the reference's fronts compress to 0.104 m while its
      rears extend, then both recover slowly; the twin's fronts compress to 0.14-0.15 with its
      rears extended to 0.28, then its rears slam to 0.098-0.103 while its fronts extend to
      0.28: a fast pitch rebound the reference does not make. Same springs and dampers on both
      (37.8 / 36.3 kN/m, 3.4 / 3.3 kN s/m). Where the cars meet the wall is the same height
      (0.44-0.51 m above ground both), so the wall's lever is not the difference: the twin's
      dive is half as deep and it springs back. Next: the crush pulse and the front's elastic
      return (how much of the front's crush the twin gives back after the peak against the
      reference), the rear's mass and its suspension's travel at the slam.
    - The twin's front is too soft, not too springy (best build, `crash_ref` JSON): in the
      56 km/h wall it crushes 0.785 m against its reference's 0.468 at a peak of 29 g against
      49 (mean 14 against 26); in the 64 km/h offset 0.412 against 0.246 at 35 g against 39.
      Same overhang (0.769 m). A longer crush at lower force: the dive is shallow because the
      front gives way, and the rebound follows the deeper stroke. Where the energy goes
      (`CRASH_BEAM_WORK`, wall 56): the twin's beams take 108.5 kJ and none breaks; the
      reference's 87.1 kJ and 21 break. The reference's largest takers are short members at
      the strut tower and rail (tower to rail, rail to the cradle's upper node, 1.5-2.1 kJ
      each); the twin's are long diagonals of its own layout: a 1.2 m chord from the tower's
      front down behind the axle (20.6 kN yield, 6.2 kJ each side), the cradle's nodes to
      the rail ahead of the axle (12 kN, 3.6 kJ), the engine's mounts to the apron (30 kN,
      3.3 kJ). So the twin's front path runs through weak long chords where its reference's
      runs through short strong members, which yield sooner and further. Doubling the
      cradle's gauge raised the low band's nominal plane strength 144 -> 534 kN (all beams
      across the crush zone 1,582 -> 2,290 kN) and left the peak at 27.4 g: the strength on
      paper is not what the wall meets. Next: which beams carry the wall's force at the peak
      (axial force per beam across a plane behind the bumper, both cars, at 20-40 ms), and
      whether the twin's long chords exist because its rail lost stations to the seed cut.
    - Why the cradle did nothing: the kit joins its front subframe to the body by a rigid join,
      so the classifier files it as a component joined on to the body (`Group::joined`), and a
      joined part gives its group geometry and mass but no section steel (rulebook §12 Y1, "a
      bolted part passes along the car at most what its joins hold", applied as nothing). Its
      front arm's chord took 0.3 kN; its gauge could not matter. Measured first: the reference's
      strength across 0.45 m ahead of the axle is 1,511 kN of beam deform, 930 of it eight
      subframe arms to the rail tips; its body there about 55. The twin's own steel across the
      cut 0.49 m ahead of the axle was 242 kN (`reduce_report.json`, strength stations), its
      coarse car's 156; the front rail's one 68.5 kN cell is shared six ways at 12.2 kN.
      `CRASH_AFTER_S` (new, a measurement: ends a run that long after impact) with
      `CRASH_BEAM_WORK`: by 20 ms the reference's beams took 23.0 kJ, the twin's 11.4.
    - `FE_JOINED_CELLS=1` (new, `fe_import/joined_cells.rs`, off by default; with it off the
      reduction is byte for byte): a joined part's closed cells count as its group's steel (a
      bolted member in compression bears on its mounts and the members either side); its strips
      and panels still do not. The subframe's cell now gives 103 kN a side; the cut 0.49 m
      ahead takes 448 kN of real steel (coarse 317). Second twin with it (rpinc's recipe):
      57-60 of 67 (54-58 without). The nose dives in every frontal crash now, as its
      reference's does (twin / without / reference, deg): wall 56 +2.9 / -5.5 / +5.6, offset 64
      +3.7 / +2.4 / +4.2, wall 80 +4.7 / -4.3 / +5.8, offset 80 +4.1 / -3.4 / +5.4. Wall 56:
      crush 0.545 m (0.636 without, reference 0.439), peak 36.7 g (30.5, 49.5), mean 25.7 g
      (20.3, 32.7). Still softer than the reference; out of range: pole door (152 mm at 32,
      358 at 80), seam opening at offset and pole 80, peak decel at wall 80 (43 g against at
      least 50), offset 80's pitch in the range table (0.2 deg on its run). Next: the subframe
      still rides as a 32 kg lump on 12 kN mounts beside the member, and the rail's one cell is
      shared over six chords; then the pole door.
    - The pole door (second twin with `FE_JOINED_CELLS`, 32 km/h; `CRASH_GAUGE_TRACE=door_left`):
      the struck door opening (A-pillar top to B-pillar foot) shortens 149 mm at 160 ms and
      recovers to about 40; the reference's peaks at 27. The B-pillar foot is what moves: 156 mm
      toward the A-pillar against the top's 39, as the sill and floor bow round the pole 0.42 m
      ahead of the B-pillar (the pole is placed from the front axle, the same on both). Not a
      weak side along the car: across planes through the door the twin's left side carries
      929-1,100 kN of yield x |cos|, the reference's 613-787. It is elastic: the twin crushes
      0.416 m at the pole and keeps 0.167, the reference 0.345 and keeps 0.246; the twin pushes
      the pole with 248 kN at its peak, the reference 429. Plastic work is alike (30.3 against
      27.2 kJ; the twin's in the floor beside the sill at the pole, the reference's at the
      B-pillar foot and rear cross member). Springs: the per-node budget is used alike (Σk/m
      median 7.2e6 against 8.8e6 s⁻²; body mass 570 against 515 kg), but the twin spreads it
      over more, lighter nodes and more beams (171 body nodes at a median 2.0 kg with 19 beams
      each, against 124 at 4.0 kg with 14), so its median beam spring is 661 kN/m against
      1,601 (body) and 1,001 (door). Next: the side's lateral stiffness itself (a static push at
      the pole's point, both cars), and whether the twin's floor-to-sill beams at the pole are
      long chords that bend the sill elastically.
    - The side's stiffness at the pole, from slow pole runs (force peak / side crush peak, both
      cars, `--set speed`): the twin is a near-linear spring, 711 kN/m at 8 km/h (69 kN, 0.097
      m, 19 mm kept), 679 at 16, 596 at 32; the reference is soft first and then stiff, 485
      kN/m at 8 km/h (91 kN, 0.188 m, 120 mm kept), 1,106 at 16 (263 kN, 0.238 m), 1,244 at 32.
      The reference's door ends at 9, 21 and 27 mm; the twin's at 13, 41 and 149. Across the car
      (beams crossing a plane at x = 0.2 and 0.45 m, 0.6-2.1 m behind the axle) the low floor
      band carries alike once the reference's subframe arms are left out (about 390 kN against
      443): the floor's cross members are not the gap. What stiffens the reference past 0.2 m is
      its compression-only struts from the door to the floor's centre (door to tunnel, rear
      cross diagonals: the largest plastic work at the pole). The twin's seats are touchable
      (their outboard face at x 0.63 m, 1.3-2.0 m behind the axle, on 112 mounts at 12 kN), but
      the struck corner that moves is the B-pillar foot at sill height, below them. Top-view
      outlines every 40 ms (local) show both cars yawing alike with a notch at the pole; at that
      scale they do not show the foot's 156 mm. Next: sill and belt gauges every 0.2 m on this
      twin and its reference (as done for the first twin), to see whether its low side swings
      in as a whole behind the hinge pillar.
    - The door's bottom edge is not the lever here either. The twin's outer bottom chords take
      no steel (0.3 kN; at the pole's station the outer's bottom is a curl of skin whose strips
      carry about nothing by Winter, and the inner panel ends 9 cm above it, 0.378 m against
      the outer's 0.286, so the door's bottom is not a closed hemmed edge); the reference's
      bottom row carries 25 kN and its front-bottom node is tied to the sill and floor by eight
      30 kN beams. A bound, the twin's two bottom chords at 25 kN in its JBeam (local copy):
      the pole door 151 mm at 32 km/h (149 without) and 359 at 80 (358). The sill's section
      and the door's bottom do not overlap (outer down to 0.286 m, sill top 0.287; the summary's
      `nodes.f32` holds four floats a node). Two tries on the door; stepping back: the twin
      pushes the pole with 248 kN at 0.416 m where the reference reaches 429 kN at 0.345, so the
      next measure is which of the reference's links carry its side's force at the peak (door
      to body ties, the door-to-tunnel strut, the sill) against the twin's hinges, latch and
      stops.
    - Which links carry the side's force at the pole's peak (32 km/h, struck-side outer nodes
      at t0, each link's force k(L−L0) capped at its yield, supports in compression only; a
      local script over the outlines): the reference's door is held inward by its door-to-body
      links, about 250 kN in all: two compression-only struts from the door to the tunnel
      (infinite deform) carry 116 kN, and the door's front and rear edge nodes' 30 kN beams to
      the floor and sill about 210. The twin's door-to-body links (hinges, latch, stops) carry
      about 9 kN. Its door stops are compression-only links of 0.13-0.21 m chosen as nearest
      pairs, and they point mostly up, down or along the car (the bottom three straight down);
      four at the rear face inward. A door that closes against its opening's flange is stopped
      going further in by that flange, so its stops should point across the car.
    - A bound on the seat: the twin's seat lumps given a box of triangles (local copy) bring the
      32 km/h pole door to 120 mm (crush 0.378 m, 253 kN), but at 80 km/h it is 385 mm and the
      run creates 210 J. Not adopted.
    - A bound on those links (local copy): five compression-only struts, 400 kN/m, from the
      struck door's inner nodes to the inboard face of its seat (which stands on the floor
      beside the tunnel), as the reference's door-to-tunnel struts. The pole door: 96 mm at 32
      km/h (149 without; range 21-55), 393 at 80 (368 without; the references reach 338); side
      crush 0.377 m (0.416), force 263 kN (248), no energy created at 32 (169 J at 80, 164
      without). It moves the row and does not bring it in, and at 80 it is worse. Not adopted.
    - The side's shape at the pole (each car's struck-side nodes, in the frame of its unstruck
      half; local script): at 100 ms the twin's side is a V around the pole, 345 mm in at belt
      height with 205 and 254 mm 0.2 m either side and nothing past 0.8 m; by 160 ms it has
      sprung back to 164. The reference's is a flat plateau, 202-274 mm over 0.6 m of the door,
      and it stays (244 at 160 ms). The reference's side moves in as a block and keeps its
      bend; the twin's wraps elastically round the pole and pulls the pillars toward it, which
      is what the door gauge (hinge-pillar to lock-pillar diagonal) reads.
    - The door's own bending is not it: cut across the door at eight stations (the door's
      beams' yields along the car times their lever across the door's depth), the twin's door
      is the stronger, a plastic moment of 34-48 kNm over its middle against the reference's
      16-17, and its stiffness alike or higher (EI 160-237 kNm² against 111-139). The
      reference's door is weak and held: struts to the tunnel and 30 kN beams to the floor at
      both ends. The twin's V spans 1.6 m, past the door's ends (the lock pillar goes in with
      it), so what is missing is what holds the side's middle across the car, at and around
      the lock pillar, not the door.
    - What crosses the roof at the lock pillar: the reference's roof is a grid of 24 kN beams
      across at every station (its roof edge moves in about 28 mm at the pole); the twin's roof
      panel's chords carry 0.1-1 kN across there, and its only bow stands 0.35 m ahead (58 kN;
      its roof edge moves in 111 mm). The frame map had front and rear headers but no bow,
      where three of the four converted cars have one at the lock pillar, so the map (local)
      now names one through the reference's roof row at its lock pillars' tops. The fit makes it
      at the part table's middle (0.76 mm, 1.4 kg), and the reduction gives it about 10 kN
      across. The card is 59 of 67 (58 without): offset 80 km/h's pitch comes in; wall 56's
      seam opening (15.6 mm, refs from 15.9) and offset 64's far door (24.6, refs from 29.7)
      go just out; the pole door is unchanged (150 mm at 32, 360 at 80). Kept, as a part the
      references have. A light roof bow is not what holds the side at the pole either.
    - The pinned nodes (`FRAME_PIN_NODES`, the measurement the second twin's best build uses:
      the reference's body nodes declared on the fitted parts) mostly do not land: 92 of 166
      are missing from the reduced car, every floor and tunnel pin among them, so the cabin's
      floor has no node inside the sills (4 nodes within 0.5 m of the centre line between the
      axles) and its floor is chords from sill to sill. The cause: each pin goes to the part
      whose box is nearest, and the body side's box reaches the centre line, so the floor's
      pins went to the side sheet, beyond its reach. Two fixes measured (the tightest box
      that holds the pin; every part whose box holds it, the kit keeping the nearest sheet):
      the floor gets 11 nodes and 70-73 pins are still missing (the sheets are more than 8 cm
      from the reference's nodes); pitch and crush come into range in every crash, and the pole
      door goes from 150 mm to 105 and 63 at 32 km/h. But the cabin holds too well in frontal
      crashes (door openings 14-52 mm against the references' 30-126 and up), the 80 km/h
      pole door goes to 358-482, and the gauges' ends move off the reference's points (now
      averages of four nodes 25-34 mm off, against 0-8 mm), so the card falls to 52 and 49 of
      67. Neither is kept. The pin option needs its gauge points kept as nodes before it can be
      judged.
      Re-measured with each gauge end on the twin's one node nearest the reference's point
      (and with averages only within 5 cm): the same 49 of 67, the frontal door openings 19-32
      mm. The stiff cabin is the car's, not the gauges'. The best build on one mesh, re-crashed
      the same way, is 61 of 67; out: the pole door (150 mm at 32 km/h, 360 at 80), the wall
      80's peak deceleration (43 g, refs from 50) and its struck side's crush (40 mm, refs from
      48), the offset 80's seam opening (220 mm, refs to 159), and the offset 64's far door
      (25 mm, refs from 30).
    - Filmed (the best build's 32 km/h pole, its drawn body bound to the crashed car's own
      nodes: the reduction again with the build's switches gives the same 433 nodes and 3,399
      beams; binding error at rest about 1 µm; local film, 8 ms a frame, top and front-left).
      By eye: the side bends round the pole in a V and comes back, as the outlines said. But
      the car does not look like a car before it moves, and that comes first. The kit's drawn
      body on its own (the summary's glb, rendered at rest) is broken: the C-pillar members
      stand up out of the roof as two slabs, the B-pillar and roof members are drawn as boxes
      outside the paint, a member crosses the screen's base above the hood, the doors' and
      body side's edges are saw-toothed with holes between panels, and the front bumper and
      fenders are ragged. (Hiding the body's own steel in the binding, `GEN_VISUAL_BIW=0`,
      changes nothing: the paint itself is ragged.) Next: the second twin's drawing, part by
      part against the reference's at rest, before any further crash work: members drawn
      inside the skin (the C-pillar's rungs run to the trunk's corner), and the panels' edges.
    - The drawing, part by part (rendered at rest from each build's own summary glb). Two
      causes, two fixes, both drawing-first:
      - The ragged panels were the drawing grid: a fit of the skin on the fine grid
        (`SKIN=` a finer skin fit) smooths the paint and the panels' edges and changes no
        number on the card (identical, 59 of 67: the skin is drawing-only).
      - The members outside the paint were their sections: every frame member was a square
        box centred on its path, which runs along the reference's surface nodes, so half of
        each pillar and rail stood outside the body. `FRAME_SECTION_TRUE=1` (off by default)
        draws each member as its true rectangle, a pillar's depth taken along its lean, and
        hangs the body side's ring (sill, pillars, roof rail) inboard of its path. The
        pillars and roof rail now sit inside the paint and the C-pillar slabs are gone: the
        car reads as a car for the first time. Left: a bar above the hood's front edge,
        thin cracks at the seams, and the door inners seen through the glass.
      - Its card: 57 of 67 (59 without), the 32 km/h pole door 104 mm (150 without). Out:
        pitch in four crashes (the offset 64 and 80 tip nose up, -2.5 and -5.2 degrees
        against the references' 2.3 and up), the offset 80's roof (26 mm, refs from 48), the
        wall 80's deceleration (45 g). Inboard only for rungs of one node (a rung that
        already spans the section keeps it centred) was tried: 58 of 67 but the pole door
        back to 152 and the B-pillar drawn outside the door again; not kept.
      - One conversion with the true sections failed: a small bolted beam whose rigidifiers
        took its share left its group too light to floor its own nodes. The floor now takes
        from the nearest node of any group that has mass (`fe_import/mass.rs`); that case
        ended the conversion before, so no car that converted changes.
      Next: why the true sections tip the offset crashes nose up (the ring's steel moved
      inboard changes the front's and cabin's load paths: pitch by cut strength along the
      car, against the centred build).
    - Why the true sections' offset pitch is out (64 km/h offset, pitch traced each 4 ms):
      the sign did not flip. Both builds dive nose down first and pitch back nose up on the
      rebound; the card takes the larger of the two. With the true sections the dive is
      smaller (2.1 degrees against 3.4) and the pitch back larger (2.5), so the pitch back
      is reported. The dive is smaller because the front's upper load path now works: the
      share of the front's crush work done above the rails goes from 5 % to 20 %, and the
      references do 15 % to 32 % (the centred build was below all of them). That part of the
      change is right. What is wrong in both builds is the rebound: the cabin comes back at
      21-24 % of its impact speed against the references' 6-16 %, and both twins end the
      crash nose up where the government cars end nose down. The true sections only made
      the excess visible in pitch. Next: where the twin stores the energy it gives back
      (elastic energy by zone at peak crush, against the reference), before any pitch work.
    - Where the twin keeps what it gives back (64 km/h offset; `CRASH_ELASTIC_TRACE=1`, off
      by default: each sample's elastic energy by zone; `CRASH_ELASTIC_DUMP=MS:FILE`: every
      beam's at one moment). At peak crush the twin's beams hold 53 kJ, the converted mid-size
      reference's 41, the compact one's 37, the node-beam reference's 32. The body's zones
      hold the same as the references' (front lower 9.6 kJ against 10.7); the excess is in the
      mechanical parts: the engine's links 9.3 kJ (mid-size reference 3.9), the subframe
      10 (7.4), the front hubs' links 7.1 (2.1). Their links are the converter's own and
      match the reference's one for one (89 engine links against 75, the same 0.5 MN/m
      median spring, the same yield forces), so they are not mounted differently: the crush
      drives into them harder (the twin's front crushes 0.43 m, the references' 0.25-0.50,
      and its subframe now carries section steel). Next: the moment the engine and wheel
      meet the barrier's load in the twin against the reference, by node travel, before any
      change.
    - When it is stored: the references' mechanical parts take their load early (the mid-size
      one's engine and subframe peak 30 ms after contact) and it fades before the car stops;
      the twin's peak 70 ms after contact, as the car comes to rest (hubs at 64 ms), so what
      they hold comes back as rebound. Not the engine's place: the twin's engine sits 0.82 to
      1.32 m behind the front, the node-beam reference's 0.84 to 1.32 (both behind the front
      axle). The mount differs: the node-beam reference holds its 160 kg engine with 127
      links, four times the twin's total spring (238 MN/m against 58), many of them yielding
      at 1 to 3 kN, so its engine stores 0.6 kJ; the converter's mounts (the twin's and the
      converted cars' alike: 0.5 MN/m links yielding at 30 kN) are soft springs that hold up
      to about 1 kJ each before they yield. A mount is a soft bushing with a travel stop
      behind it; the converter has the soft bushing and no stop. Next: a stop on the
      converter's mounts (stiff past the bushing's travel), behind a switch, applied to the
      twin and the converted references alike and judged on all of them.
    - Mounts without the stops (tried, not kept; the switch was commit d9a230450, reverted).
      The lumps fit took a block's mounts from the body ends of every beam from the block,
      the reference's push-only stops and its hoses to the radiator and intake (yielding at
      1.5-3 kN) among them, so the twin's engine was bolted at points ahead of the front axle.
      Taking only the beams that hold both ways and above 5 kN puts the engine's mounts where
      the reference's are (on the crossmember beside and behind the axle). The rebound barely
      moves (64 offset 21 % to 18-20 %) and the card falls: stops dropped, 57 of 67; hoses
      dropped too, 52. Two tries on the rebound; stepping back.
    - What is measured instead (frontal pitch, every crash): the twin's rebound in the wall
      crashes is inside the references' (15-25 %); what differs everywhere is the dive. In
      the 56 km/h wall the node-beam reference dives 5.6 degrees and comes back slowly; the
      twin dives 2.4 and swings back through level within 50 ms to 4-5 degrees nose up. The
      height of the crush work does not explain it (the reference's lies higher, 0.66 m
      against the twin's 0.55). The reference pitches on a real suspension (springs, dampers,
      bounded travel); the twin's and the converted cars' hubs are held by stiff links (1-4
      MN/m, the converter's), and the twin's hub links hold 7 kJ at peak against 0-2 kJ. Next:
      the twin's pitch support (the hub links' and the wheel springs' share of the dive's
      moment) against the converted cars', which dive with the same links.
    - The dive, measured further (56 km/h wall). Not the masses: the twin's mass, centre of
      mass (height and place between the axles) and pitch inertia match the node-beam
      reference's within 7 % (1,749 against 1,721 kg m2). Not the springs: the harness puts the
      same raycast suspension on every car (37 kN/m, 3.3 kN s/m, the same travel). What
      differs is the front wheel's travel after the dive: the reference's stays compressed
      (to 0.10 m) and comes back slowly; the twin's compresses less (0.13 m) and then extends
      past its rest to full droop between 170 and 280 ms, which is the nose rising. A bound
      (the twin's hub links yielding at 40 kN instead of 155) gives the same swing (peak -4.0
      degrees against -5.1), so the hub links are not what throws it. Open: what holds the
      reference's front down after the dive (its front structure set lower, or its wheels
      held back by the crushed front) and lets the twin's spring back.
    - Seen (`crash_outlines`, the best true-section build beside the node-beam reference,
      before / peak / rest; local stills). 64 offset: both struck corners crumple to a similar
      depth, both hoods fold up and both bumpers wrap round the block. The twin's collision
      surface is sparse where the reference's is closed: each door carries 12 triangles (19-20
      with the centred sections; all facing out), the front fender's place shows open from
      outside, and gaps stand between the doors' triangles and the pillars. (First read as
      "no door panels"; the triangles are there, few.) The converter's own skin checks pass
      (no holes, no winding faults). 32 pole from above: both swing round the pole alike, the
      twin a little further. Next: where the struck side's skin leaves a node-free gap a pole
      or block can reach through, against the reference's side.
    - The dive, narrowed (56 km/h wall, `CRASH_WHEEL_TRACE`, `CRASH_PITCH_TRACE`, the side
      frame of `crash_outlines`). Both cars end the same: about 3 degrees nose up at 500 ms
      (twin -3.4, reference -2.8) with the same wheel states (front extended, rear
      compressed); the rows differ only because the twin's dive (2.4 degrees) is smaller than
      that, where the reference's (5.6) is larger. The twin's front wheel is pushed back 19 cm
      by the crush (the reference's 10 cm). The nodes on the wall sit at the same mean height
      (0.45-0.50 m) in both, but from 136 ms, as the dive should grow, the twin's reach 0.84 m
      up the wall and the reference's 0.70: the twin's front rises as it crushes. At rest the
      front's high nodes are where the reference's are (within 1-4 cm). So the twin's front
      structure deforms upward (its hood peaks, as found before) and pushes on the wall high,
      against the dive. Next: which of the twin's upper front members rise and which beams
      give way to let them, against the reference's at the same moment.
    - The dive's cause found (56 km/h wall; node heights along the car at 20-80 ms after
      contact, `crash_outlines --moments --positions`). The front's rise up the wall is the
      same in both (both hoods buckle up 14-17 cm). What differs is the tail: by 80 ms the
      reference's last fifth rises 10 cm (a dive), the twin's falls 8 cm, its rear bumper
      13-21 cm and trunk 9 cm, while its rear hubs rise as the reference's do. The twin's
      tail folds down at the rear axle. Across the rear axle's plane (`out/kit/diag/rear_cuts.py`,
      local) the twin holds 336 kN of vertical shear and 52 kN m of bending, the reference
      1,038 and 349: a hinge. The reference carries that plane in its rear subframe (993 kN
      along the car, on bushings of 15-26 kN to the body) and its body's rear rails, wheel
      houses and sides (about 700 kN); the twin's rear subframe is a rigid lump (the frame map
      gives the front subframe members, the rear none) and its body carries 276 kN there,
      every crossing high (0.73 m against 0.49). Its rear rails are 9.7 kg a side against the
      part table's 14.6-24.0. Tried next: the rear subframe as members along the reference's
      own subframe nodes, as the front one is (`frame_map11`; the table has its gauge but no
      section, so the 80 x 120 mm default box, lighter than the reference's 0.21-0.23 m spread).
    - The rear subframe as members (`frame_map11`): 56 of 67. The dive grows but the tail still
      folds and the rear-axle cut is unchanged: not the cause, not kept.
    - The cause, at the source: the rear rail's own hard points (two a side across the rear
      wheel's span) were given to the body side's panel, whose box spans half the car and is
      listed first, so ties at distance 0 went to it, and the kit dropped them as too far from
      its sheet. The rail had no node across the axle. `FRAME_PIN_MEMBER_FIRST=1` (off by
      default) gives a point held by several boxes to the smallest member's box. In the 56 km/h
      wall the plastic work at the rear axle falls from 8.6 to 2.4 kJ (the reference 0.9), and
      the rows that came from the fold move: both walls' pitch and the 80 km/h deceleration
      come inside the range (54.9 g). 50 of 67: the door openings and roof drops fall below the
      range in the walls and offsets (22 against 35 at 56 km/h), so their earlier values were
      the fold's, not the cabin's. Node heights along the car still differ: the twin's front
      rises 5 cm and its tail falls 7 where the reference dives (front -14, tail +15). The
      front's plastic work differs in height: the twin's goes low (lower rails 45 kJ,
      subframe 11) where the reference's is half at mid height (upper frame, aprons, and its
      engine mounts, 8 kJ against the twin's 3). Next: the front's upper load path and engine
      mounts against the reference's, then the cabin's door ring.
    - Static stiffness (`kit_stiffness`, the twin's own reference): with the rear rail across
      the axle the twin's torsion is 6.16 kN m/deg against 5.48 (it was 2.62) and its bending
      841 N/mm against 912, both inside rung 5's 15 %. Its body's lowest modes rise from
      2.5 Hz to 9.6 (reference 5.6): no soft mode is left. Against its own reference
      in the crashes, the twin's roof drops 3-6 mm in the walls and offsets where the
      reference's drops 40-64, yet the reference's upper cabin yields almost nothing
      (0.2 kJ above 0.9 m): its roof drop is elastic bending, so the difference is in how
      the cabin is loaded, not its strength. As loaded for the crashes the twin weighs 1,496 kg
      against 1,437 (+4 %, rung 4's bar is 3 %; the stiffness rig's loader reads 1,539 against
      1,408, its totals are not the crash harness's), heavier between the hinge pillar and the
      B-pillar (+66 kg) and over the front axle (+39), lighter behind the rear axle (-44); its
      centre of mass is 15 mm higher in the shared frame (the rig's "above the lowest node"
      differs because the reference's lowest node is a tyre's). Mass is not what keeps the
      dive small. Next: the front's upper load path.
    - What makes the dive (56 km/h wall; `tools/vehicle-kit/wall_force.py`: the car's momentum
      and pitch momentum from its nodes' motion at 2 ms, less gravity and the raycast tyres'
      forces, leave the wall's push, its line of action and its vertical force). The wall's
      push acts at the same height in both, 0.23-0.33 m, a few centimetres under the centre
      of mass. What differs is the wall's vertical force, which on a 4 m wall can only be
      friction: on the reference it pulls the front down, 88-128 kN from 124 to 132 ms
      (its contact nodes, bumper and hood edge, slide up the wall), a nose-down moment four
      times the push's; on the twin it pushes up, 24-49 kN from 116 to 148 ms (its bumper
      beam's nodes stick at 0.40 m and the rest slide down). The reference's front
      suspension then compresses 12 cm while the twin's extends 8: the twin's nose is lifted.
      Both cars' nodes carry the same friction (0.5-1.0), and at rest their noses are alike
      (bumper peak 0.50 m against 0.45, hood edge 5 cm behind the nose against 3). So the
      dive is set by how the front deforms on the wall in its first 15 ms: the reference's
      bumper and hood edge ride up it. Next: the bumper's mount (crash boxes, rail tips)
      in both, and which way each rotates as the push builds.
    - The rebound (outline sheets, 56 km/h wall: at rest the twin stands half a metre off the
      wall, the reference against it). The twin's rebound ratio is 0.37 at the 56 km/h wall
      against the references' 0.15-0.26, and 0.24 in the 64 km/h offset against 0.06-0.16.
      At peak crush its links hold 51 kJ against the reference's 43, and the difference is in
      the mechanical parts: 21.5 kJ in the engine's, subframe's, seats' and hubs' links
      against 0.4. The engine's mounts alone hold 7.8 kJ: the converter gives each beam of a
      mount the whole mount's rating (0.5 MN/m, 30 kN yield), so a six-beam mount is six
      bushings, six times as strong and storing six times the energy. `FE_MOUNT_SHARED=1`
      (off by default; `fe_import/mount_share.rs`) shares a lump's or subframe's mount rating
      among its beams by direction, as the bumper beam's bolts already share theirs. The
      rebound comes inside the range (0.26 at 56 km/h, 0.17 at 80, 0.16 and 0.13 in the
      offsets) and nothing is created, but the card falls to 45 of 67: the 80 km/h wall's
      deceleration drops to 44.5 g again and seven fastenings open there (the engine's mounts
      tear). The converted references were made with the old mounts, so the rule changes them
      too: before it is adopted they are converted again with it and the range re-measured.
    - Outline sheets of the second twin beside its reference in all six crashes (local,
      `out/kit/diag/outl_sheets.sh`). What they show, with the wall's friction above: in the
      64 km/h offset the reference's hood buckles up into a peak across its middle and its
      fender folds with it, so its front rides up the barrier, while the twin's hood crumples
      only at its front edge and its bumper cover is pushed down and hangs under the car,
      sliding down the barrier. In the 56 km/h wall the reference noses down at maximum crush
      and the twin stays level. The parts that set the wall's friction (and so the dive) are
      the hood's fold and the bumper cover's hold: next, the hood's inner frame and the cover's
      clips against the reference's at the moment the cover lets go.
    - The pole's door, in both twins (first twin 118 mm, second 101-105, references 21-56).
      The second twin's struck front door against its reference's, at the door's middle plane
      (beams crossing it, yield x |cos| along the car, and their plastic moment about the
      plane's mean lateral place, by height): at 0.4-0.6 m the twin's door carries 203 kN along
      the car and 18.4 kN m in plan, the reference's 81 kN and 9.5 kN m; at 0.6-0.8 m 157 and
      2.6 against 46 and 1.3. So the door that folds into a V is not weaker than its
      reference's: more of the pole reaches it, because the side under and around it goes in
      twice as far (375-446 mm against 190-217 at the same heights). The next measure is the
      sill and floor in plan at the pole's station, the same way, before any change.
- The first twin (built by tool from the converted mid-size car, `vdrlO`) scores 62 of 67:
  out are the pole door (118 mm against 21-56), the offsets' seam opening (136 and 212 mm
  against at most 113 and 161), the 80 km/h pole's pitch (7.4 deg against at most 6.8) and
  its fastening count (71 against 75-110). Drawn beside its reference at rest and in each
  crash (local sheets, `out/kit/diag/fable/sheets/drawn6_*`): the shapes match at rest, the
  fronts crumple alike, and in the 32 km/h pole the twin's roof creases twice across and its
  hood tears where the reference's stay smooth.
    - What holds the struck side up against the pole (beams crossing a plane parallel to the
      car's side, at x = 0.3, 0.45 and 0.6 m, between 1.6 and 2.6 m behind the front: yield x
      |cos across|, by height; `out/kit/diag/across_pair.py`, local). The node-beam reference
      resists 331-371 kN across the car in its floor band (0-0.25 m), 40-71 above it to 0.5 m
      and 234 at the roof; the second twin 108-173, none, and 78-93. The first twin against its
      converted reference: 11 kN against 121 at x = 0.3, 179 against 244 at 0.45, 243 against
      340 at 0.6. The sill and floor's strength along the car in plan at the pole's station is
      not short (105-120 kN m against 67-74), nor the node layout (the same nodes within
      millimetres): what is missing is strength across the car between the sill and the tunnel.
      In the first twin the reference's two strongest crossings (40 and 16 kN) run from the side
      to a node on each side of the tunnel 0.19 m behind the twin's last tunnel node; the point
      is declared on the twin's tunnel but the reduction drops it.
    - Tried: the second twin's floor cross members at the middle and the top of the references'
      gauge range (the recipe has them at the bottom, 0.89 mm): the pole's door 101 and 115 mm
      (was 101), side crush 476-478 (484), 49 and 50 of 67. Not the cross members' gauge.
    - Tried: holding the declared tunnel node (`FE_DECLARED_FIRST=1 FE_DECLARED_HOLD=1` on the
      first twin, `vdrlOH`). The node stands (2 cm from the reference's) and the floor band's
      strength across the car rises (55 kN against 121 at x = 0.3, 209 against 244, 273 against
      340), yet the pole is worse (door 195 mm, side crush 734 against at most 609) and the card
      falls to 53 of 67. Strength summed across a plane does not predict the pole: not adopted.
    - Measured instead in the 32 km/h pole, both cars in one frame (`pole_grid.py`,
      `pole_width.py`, `floor_fold.py`, beam work by side and level; local): the struck sides go
      in alike (deepest 529 mm against 515), by part and height alike except the roof rail,
      but the sills close 386 mm on each other against 270. By rest position (an earlier split
      by the beam-work file's own positions, which are where the nodes end up, is withdrawn):
      both cars put most of the pole's plastic work in the struck side's floor and door (the
      twin 15.0 and 8.4 kJ, the reference 11.6 and 8.8); the twin's floor work is in a few long
      floor diagonals near the front seat cross member, each 0.9-1.5 kJ (the reference's
      largest floor beam 0.8). `out/kit/diag/work_regions.py` (local) splits it by rest position.
    - The cause: with the same nodes, the beams from the front seat cross member to the sill's
      inner wall read 1.2 kN against 26.8 (and their neighbours 1-3 against 11-22). The
      reference's cross member reaches the sill through a 1.5 mm rocker bracket; the fitter
      classifies the bracket by its name as sill and merges it into the sill's sweep, which
      keeps only steel along the car, so the twin's member stopped at x = 0.69 m, 12 cm short
      of the sill. `FIT_CROSS_BRACKETS=1` (fit.py, off by default) gives a bracket sheet named
      for the sill that touches a floor cross member to the cross member: the front seat cross
      member then runs to x = 0.81 m on each side (inside the fit bars, p95 21.5 mm), nothing
      else changes. Built as `vdrlX`; result below.
    - Result (`vdrlX`, the first twin with `FIT_CROSS_BRACKETS=1`): the beam from the front seat
      cross member to the sill reads 29.7 kN (was 1.2; the reference's 26.8), the floor band's
      strength across the car 315 kN at x = 0.6 (was 243; reference 340) and 223 at 0.45 (179;
      244). In the 32 km/h pole the door opening changes 69 mm (was 118; references 21-56) and,
      across the eight meshes, 71-87 mm where it was 88-169 (it swung with the node layout);
      side crush 500 mm (558), the 80 km/h pole's pitch 6.9 deg (7.4; at most 6.8). Card 58 of
      67 (was 62): four rows now sit at the references' least by a hair (the pole's front crush
      1.7 mm against 1.7, its pitch 1.2 against 1.2, the 80 km/h offset's door 125 against 126,
      the 80 km/h pole's 24.2 g against 25.2), against one row gained. Adopted in the first
      twin's recipe for its physics (the bracket is the reference's, and the pole's door stops
      depending on the mesh); the remaining gap at the pole is the tunnel side (10 kN across at
      x = 0.3 against 121), where the reference's tunnel node is still not placed.
    - Pipeline fault found on the way: `floors.sh` kept an OUT_DIR's meshes whenever they
      existed, so a name reused for a new build scored the old car (the first `vdrlX` card was
      a build from the morning). It now records the summary each folder was made from and starts
      the folder afresh when it changes.
- The second twin in the 32 km/h pole: its front door's lower rear corner goes 527 mm in, half
  a metre behind the pole and 330-430 mm further in than the body nodes beside it. The door's
  seals (push-only beams, which resist only along their own line) were picked nearest first,
  and at that corner none points inward: the best runs 0.51 inward (mostly up), the others
  along or across the opening, so once the corner has moved 10 cm in every seal stretches
  and goes slack. The door's whole lower edge has none better than 0.04. `FE_SEAL_INWARD=1`
  (hardware.rs, off by default) makes a closure's seals only along its inward direction (a
  door toward the centre line, a lid down), within 60 degrees: the closure bearing on its
  opening's flange. Before that, two tries on the floor did nothing for the door: the floor
  cross members' gauge, and running the floor's long member forward through the pole
  station (`frame_map11`, door 102.7 against 103.2 mm). Strength along the car at the pole
  station is not short either: 398 kN and a 26.9 kN m plan couple across the half floor,
  against the first twin's 379 and 21.8 (a cut that left out x < 0.35 had read 58 kN; withdrawn).
    - The rule moves the converted references too (the mid-size car's pole door 55.8 -> 68.1 mm,
      side crush 477 -> 447, its frontal doors up 10-25 %, the 80 km/h pole's door 323 -> 250),
      so it is judged with all four converted references reconverted under it
      (`out/kit/ref_si`, `ref_sisb`; the node-beam reference is not converted and is unchanged).
      The second twin with it (`rpsi`): pole door 78 mm against 25-68 (was 103 against 21-55),
      pole crush inside, frontal doors 27-53 mm (were 22-33; still short); 49 of 67 against the
      reconverted references, 50 before.
    - The first twin under it (`vdrlXS`) against the reconverted references: 54 of 67 (58 for
      `vdrlX` against the references as converted before); its pole door 72.9 mm against
      24.9-68.1, but seam openings (the 56 km/h wall 123 against at most 67) and the 80 km/h
      offset's roof (120 against at most 79) move out. Both twins lose a row each way: not
      adopted; the switch stays off. What it showed stands: the second twin's pole door is its
      seals' direction, not its floor.

### The second twin beside its node-beam reference, by eye (2026-12-04)

Collision surfaces at each crash's moments, twin (`rppm`) beside the reference, from
`crash_outlines` (local runs `out/kit/diag/outl6`, tiled by the local `outl_sheets.sh`; pictures
stay local). What differs, before any number:

- The twin's fenders are drawn grey with its body: the kit's hints host them in the body's
  group (`kit_hints.py`, `body_host`), where the reference's fenders are a group of their own
  (coloured). An earlier reading of these sheets as "no fenders" is withdrawn: the reduction's
  skin checks pass (the outer surface within 74 mm of the skin at p99, 138 mm at most; no holes
  under 2.5 m), and what shows through the side is the window openings (glass is drawn, not
  collision) and the front wheel arch. Its lower front fender is shorter around the arch than
  the reference's.
- The 64 km/h offset: the twin's bumper hangs off below the struck corner by the peak, and
  the car rebounds out of the camera's frame by rest; the reference's bumper stays with its
  front and its car stays in frame.
- The 32 km/h pole: both are struck at the same station (from above); the scenario's
  three-quarter camera frames the two cars differently (their positions differ), so that
  view compares shapes, not positions.

What these leave to fix is in the crashes, not the skin: the bumper's fastening in the offset
and the cabin's response (frontal doors and roof too small, pole door too large; the card).

### The second twin's frontal door rows are real, and where its front's load runs (2026-12-04)

- The door gauge is not what keeps the frontal door rows low. Its front end is the centroid of
  four twin nodes up to 0.4 m apart (`TWIN_GAUGE_FIT=4`); each of the four alone, as its own
  gauge end on a copy of the car (`rppm`, mesh x0): 20-25 mm in the 56 km/h wall (centroid 22,
  reference 35), 27-36 in the 64 offset (30; reference 75), 29-36 in the 80 wall (29;
  reference 65). The twin's door rings really do move less.
- Where the twin shortens (gauges from a rear node to stations along the left side, 56 km/h
  wall): 41 mm to the hinge pillar's foot (0.25 m behind the front axle), 136 to the cowl at
  the axle, 365 to the nose; the front hub moves 164 mm back. The wheelbase shortens 180 mm
  against the reference's 70 while the front overhang shortens 117 against 190: the twin's
  front wheels are driven back into a cabin that holds, the reference's front folds ahead of
  them and its cabin gives.
- Mass, centre of mass and pitch inertia are not the pitch: 1,456 kg against 1,357, the centre
  of mass 0.448 m up against 0.433, pitch inertia 1,728 against 1,721 kg m².
- The front's load path by height (`force_line.py`, local: strength along the car times
  height at planes ahead of the axle): the reference's lies 0.24-0.33 m up (71-86 % of it
  below 0.35 m), under its centre of mass, so the wall pitches it nose-down; the twin's lies
  0.37-0.47 m, level with its centre of mass. The reference's low path is its eight subframe
  arms (930 kN of beam deform, 0.13-0.17 m up, to the rail tips; above, under "Why the cradle
  did nothing"); the twin's subframe member, real steel with its cells counted
  (`FE_JOINED_CELLS`), carries 23-64 kN across the same planes in the reduced car, the rest of
  its low band being body steel at about 0.3 m. Nominal strength along the cabin is not the
  door rows either: behind the axle the twin carries less than the reference (1.8-2.3 MN
  against 3.3-8.2), and still its rings move less.
- So the frontal door, roof and pitch rows follow the front, not the cabin's gauge: the
  reference's subframe stops its front wheels early and low, and loads its cabin through the
  hinge pillar with the nose diving. Next, measured before a change: what the twin's subframe
  member's reduced beams carry against its section (about 260 kN a side as a box of 80 by 120
  mm at 2.21 mm, against 103 kN a side reported for its cell), and the 32.5 kg subframe lump
  riding beside it on 12 kN mounts.
- Measured (the same day): the subframe's arm keeps its whole cell. `FE_SHARE_DEBUG=0.2,0.45` on
  the twin's summary: at every cut 0.2-0.45 m ahead of the axle the arm's cell (86.6 kN a side
  in this reduction) goes to four or five chords, 18-23 kN each, summing to the cell; two of them
  leave the arm's line (to the rail root and the apron), so a count of the beams on the arm's
  path alone (52 kN, written here first) missed them, and is withdrawn. As a section 86.6 kN is
  not low: a box of 80 by 120 mm at 2.21 mm and 299 MPa folds at a mean of about 50 kN
  (Wierzbicki's square-tube mean crush force, 9.56 σ t^(5/3) C^(1/3),
  C the mean side), peaks near twice that, and squashes at 264. The reference's 465 kN an arm is past what that steel can hold, so its low path cannot be matched in real steel; the
  converted cars, in real steel, still pitch +2.5 to +10 in the 64 offset, so the twin's pitch is
  to be found in how its front folds, not in more strength there.
- `FE_SUBFRAME_LUMP_MOUNTS=1` (new, `fe_import/hardware.rs`, off by default; off, the reduction is
  unchanged): a lump named as a subframe (a kit's fitted cradle; a converted car's front subframe
  that the classifier files as a lump) takes the subframe slot's mounts, 157 kN to yield and 400
  to break, instead of a trim lump's 12 and 45. The converted mid-size reference's own front
  subframe was on those 12-30 kN mounts, its rear subframe (classed a subframe) on 157. It moves
  the converted references, so each twin is judged against them reconverted under it
  (`out/kit/ref_sm`, `ref_smsb`; local `ref_sub.sh`, `bh_XM.sh`, `sub_all.sh`).
  - The second twin (`rpsm`) dives as the cause above predicts: frontal pitch +2.0 / +1.0 /
    +3.1 / +2.2 deg (56 wall, 64 offset, 80 wall, 80 offset) against -1.1 / -0.3 / +2.2 /
    -0.4 without. But 49 of 67 against the reconverted references (50 without the switch
    against the references as they were; 48 with it against those).
  - The first twin (`vdrlXM`): 56 of 67 against the reconverted references with the series bar,
    59 for `vdrlX` against the references as they were. Its offset and wall crush, side crush
    and seams move out.
  - Not adopted; the switch stays off. What it showed: the subframe's mounts do set the nose
    dive, so the pitch rows are a fastening question, not a strength one; the rows it moved
    out are next to read before another change.
  - Row by row (second twin, without against with, each against its own references): the
    references dive more under the switch too (the 80 offset's least pitch 2.3 -> 4.1 deg), so
    the twin's pitch rows stay just below range (1.0 against 2.4 at 64, 2.1 against 4.1 at 80);
    its frontal door rows do not move (56 wall 20-22 mm against at least 35; 80 offset 38
    against at least 114). Three changes have now been aimed at those door rows (the cabin's
    gauges swept, the seals' direction, the subframe's mounts); by the two-tries rule the next
    step is a measurement of the door ring itself in the reference (which of its beams yield in
    the 56 wall, by `CRASH_BEAM_WORK` with rest positions), not another change.
- The door ring in the 56 km/h wall, measured (`CRASH_BEAM_WORK`, both cars; plastic work by
  station from the front axle at rest positions and by height, local `work_station.py`):
  - 0.9-1.3 m behind the axle the reference's low structure takes 2.8 kJ, the twin's 0.2. The
    reference's are its floor's long members 0.27 m either side of the centre (0.9 kJ each,
    32 kN beams) and the diagonals from the hinge pillar down to them (0.2-0.35 kJ each): its
    floor buckles under the front seats and the door ring shortens with it.
  - Along the car through the door's station (1.1 m behind the axle, one side): the twin's door
    carries 343 kN of beam yield x cos (238 at 0.3-0.5 m up, 105 above), its reference's door
    about 170 (door beams) and 200 more door-to-body. The twin's door inner is at its
    references' thickest gauge (set so for the pole); its sheets' strength already takes
    Winter's effective width, so this is gauge, not an unbuckled panel. The door is the strut
    that holds the opening in the frontals.
  - Measured next: the door inner at the middle of its range with the intrusion beam at the
    most (the pole's load is the beam's, across the car) or at the middle.
  - Measured (`rpdA`: door inner at 0.5, 13.0 kg a side against 23.7, intrusion beam at the
    most, 4.1 kg; `rpdB`: both at 0.5): 50 of 67 each, as `rppm`. The frontal door rows rise
    4-9 mm (80 wall 34-43 against at least 65), the pole door 107-110 (103). Halving the inner
    sheet does not free the opening, so the door's gauge is not what holds it: what is left is
    how the door bears on the pillars (its seals are push-only stops of unlimited strength, the
    reference's door-to-body beams yield) and the floor members under the seats that buckle in
    the reference. Not adopted.
  - Seals inward and the door inner at half its gauge together (`rpsdA`, intrusion beam at the
    most; `rpsdB`, at the middle), against the references reconverted under the seal rule
    (`ref_si`): 51 and 50 of 67 (seals alone, `rpsi`, 49). The 56 wall's door rows come inside
    for the first time; the 64 and 80 offsets' and the 80 wall's still fall short (80 wall
    49-57 against at least 65), and the pole's side crush moves out (293 against at least 345).
    The seal rule costs the first twin four rows (58 -> 54), and one row is within the
    meshes' noise: not adopted. What stands: the door's bearing (its seals' direction) and its
    inner's gauge each free the opening part of the way, and together most of it at 56 km/h.
- Fastenings, the mount radius (2026-12-04). `FE_MOUNT_CLUSTER_M=R` (new, `fe_import/hardware.rs`
  and `fit_lumps.py`'s `BOLT_R`; unset, 0.15 m as before): a lump's join points within R are one
  mount. At 0.08 m the converted references gain six fastenings each (mid-size 75 -> 81, the
  others 104-111), so the range's floor rises to 81. The first twin (`vdrlXC`) keeps 71: its
  rack's four places in the lumps file (13 cm apart a side) reach its summary as four join
  points snapped two a side onto the body at one station (0.416 m behind the axle), which any
  radius keeps as two mounts. 58 of 67 against the reconverted references. Not adopted; the
  rack's places snapping together is the kit's to look at if the fastenings row is taken up
  again, and it is worth two fastenings at most.
  - Why the rack's places land together: in the lumps file all four steering places are `snap`
    (the measured car's rack has no join to the body, so they are its box's corners, the
    reduction's fallback), and the kit joins each snapped place at the body's point nearest it
    (`kit/lumps.rs`), which is the same point for both corners of a side. The reference's four
    rack mounts and the twin's two are the same fallback seen twice; neither is a bolt. With the
    fifth front subframe mount (a cluster 7 cm from another) and one cover bolt, three of the
    four fastenings the twin lacks are the reference's conversion, not its steel.
- The door's bearing, compared (2026-12-04, front left door, three reduced cars): the seals
  are laid alike (push-only stops along the car 9 / 10 / 11, diagonal 7 / 7 / 7, across 3 / 2 / 1
  in the second twin, the first twin and the converted mid-size reference), so the door does
  not bear on its pillars otherwise in the second twin. Its strength along the car (beams of
  the door crossing planes at 30, 50 and 70 % of its length): 360-399 kN against the first
  twin's 217-251 and the converted reference's 304-337, whose opening still shortens 38 mm in
  the 56 wall against the second twin's 22. The second twin's door weighs 53 kg (steel 37, its
  inner at the thickest gauge, and 16 riding) against its node-beam reference's 39.8; at half
  the inner's gauge (`rpdA`, about 42 kg) the card stays at 50. Neither the bearing nor the
  door's strength or mass alone explains the frontal door rows.
- The floor's gauge and the door ring (2026-12-04, `rpft`): the second twin with its floor pan
  and tunnel at the thinnest of the references' range (`floor_pan=0,tunnel=0`, sills as they
  are; fit masses about 9 and 7 kg) stays at 50 of 67, and the 56 km/h wall's door openings
  hardly move (22.5 / 27.1 mm against at least 34.9 / 34.6). The floor's gauge under the seats
  is not what holds the second twin's door ring short of the references' shortening. Not
  adopted. Measured so far for the frontal door rows, none alone enough: the front load path's
  height (lump mounts), the door's bearing and inner gauge, and now the floor.
- Where the 56 km/h wall's work goes, by station (2026-12-04; `CRASH_BEAM_WORK`, local
  `work_station.py`, the second twin `rppm` mesh x4 beside the node-beam reference and the
  converted mid-size reference). Ahead of 0.3 m before the front axle the references absorb 38
  and 60 kJ, the twin 30; the twin's largest work is low at the axle and just behind it (its
  rail at the axle and the rail's kick-down under the toe pan, 0-0.7 m behind the axle: about
  50 kJ), and halfway along the front door (0.9-1.3 m behind the axle, inside the door gauge's
  span) it does 0.4 kJ against the references' 3-5 (the node-beam reference's floor members
  there buckle, 0.9 kJ each). The twin's front folds behind its crush zone, at its toe pan,
  ahead of the door gauge's front end; the references' cabins give in the middle of the floor.
  - The cause in nominal strength along the car: toe pan (0.3 m behind the axle) against
    mid-door (1.2 m): node-beam reference 8.0 against 4.7 MN, mid-size 2.8 against 1.8, the
    twin 1.8 against 4.1 (2.7 without the transmission lump's mounts, which reach the tunnel
    there; its doors carry 0.74 MN of it against the mid-size car's 0.38). In both references
    the mid-floor is the weaker place; in the twin it is the toe pan. Its toe-pan region
    (0.15-0.3 m behind the axle) is about 60 % of the mid-size car's.
  - Ahead of the frame (0.6-0.7 m before the axle) the node-beam reference carries 190-450 kN in
    hood and bumper-cover beams against the twin's 30-70; below 0.5 m all three carry 0.9-1.5
    MN, so the front's nominal strength is not short.
  - Two tries at a stronger toe pan within the references' gauge range, both 50 of 67 with the
    frontal door rows unchanged (56 wall 22-24 / 26-27 mm): the firewall at the thickest
    (`rpfw`) adds 2-10 kN along the car (it is a sheet across it), and the hinge pillar at the
    thickest too (`rpfh`) adds 0.35-0.43 MN only 0.6-0.8 m behind the axle, behind the toe pan
    (0.15-0.45 m), whose strength stays 1.8-2.1 MN. The gauges the fit exposes do not reach the
    toe pan's along-car strength. What carries it in the references is the front rail's
    kick-down under the toe pan: in the mid-size car chords of 52-78 kN from the rail's root
    back to the floor, in the twin 28-43 kN (its front rail is already at the thickest gauge).
    Next, measured before any change: the twin's rail kick-down section and its node stations
    against the references' (the section, not the gauge, is what is short).
- Why the second twin's kick-down is short: its frame map files the whole run from the bumper's
  mounts to 1.3 m behind the axle (eight node rungs, under the toe pan and on along the floor) as
  one front rail, a constant box of 59 by 140 mm. The references' front rail ends 0.06-0.24 of the
  wheelbase behind the axle, and their rail root (13-20 kg a car, 1.72-2.10 mm by area, 9-15 cm2)
  carries on to 0.37-0.46; the twin's rail root was a 2.4 kg panel. `FRAME_MASS_CAP` then holds
  the over-long rail to the references' most front-rail mass (47.3 -> 22.5 kg), thinning it to
  7.1 cm2 over its whole length, below the references' 8.1-9.7, and so the kick-down too.
  A map that ends the front rail at the rung 0.50 m behind the axle (0.21 of the wheelbase) and
  makes the rest a rail-root member (`rail_root_torque_box#member`, local `frame_map12`) is
  built as `rprr` (both parts under the cap) and `rprs` (the same, the front rail's gauge at
  q 0.40, about the references' 1.9 mm by area, so the rail ahead keeps its strength).
  - Result: `rprr` 51 of 67 (the 80 km/h offset's pitch and the 64 offset's right door come
    inside), but the 32 km/h pole creates 0.14 % energy (bar 0.1 %; 0.0 before), and the frontal
    door rows do not move (56 wall 25 / 26 mm). `rprs` (front rail at q 0.40): 48. The toe pan's
    strength rises to 2.5-2.7 MN (was 1.8-2.1); in the 56 wall the work behind the axle falls
    (10.5 -> 3.6 kJ low, 0.3 m back) and rises at it (30 -> 34 kJ, the subframe's and engine's
    mounts and the rail at the axle), and under the door it stays 0.4 kJ. Not adopted (the
    energy row); the split is closer to the references' parts and the map is kept locally.
  - So the twin's cabin is not loaded where the references' gives: its front stops on the
    engine and subframe at the axle before the floor under the door takes enough load to
    fold. Two tries on the toe pan (gauges; the split rail) leave the door rows where they
    were; the next thing to measure is the force through the hinge pillar and floor at the
    door's front end over time in both cars, not another change.
- Load through the cabin, measured (2026-12-04): `CRASH_ELASTIC_DUMP` at 10, 30 and 50 ms after
  impact in the 56 km/h wall (the dump's clock includes the run-up: impact is at about 104-112
  ms), each beam's force from its stored energy, |F| = sqrt(2 k e), summed times the cosine
  across planes behind the axle (local `plane_force.py`; unsigned, so where load runs, not the
  net force). At 1.0 m behind the axle, 30 ms in: the node-beam reference 459 kN low (floor),
  140 mid, 19 high; the mid-size reference 230 / 48 / 149; the second twin 164 / 168 / 53, and
  121 through lumps (transmission, seats, engine). The twin's body floor carries least and its
  doors most (138 against 77 kN).
  - The engine's ties to the floor are the reference's own: its engine pushes on the floor
    members 0.84 and 1.3 m behind the axle (f2, f3, f8) through compression-only supports, and
    the twin's lumps reach the same nodes. What differs is the member they push on: the
    reference's floor member from 0.84 to 1.3 m yields at 32 kN a chord (24 on its diagonals),
    the twin's chord there at 172 kN, the tail of its rail carried at full section to 1.3 m.
    The references' rail root ends 0.37-0.46 of the wheelbase behind the axle (0.9-1.1 m), so
    their mid-floor is pan, tunnel and sill, and folds. Built as `rprt`: the rail split at
    0.50 m and the rail root ending at the rung 0.84 m back (0.35 of the wheelbase).
  - Result (`rprt`): 51 of 67, no energy created, and every frontal door row moves as the cause
    predicts: the 56 wall 22 / 27 -> 34 / 35 mm (right inside; left 34 against 35), the 64 offset's
    left 30 -> 41 (right inside), the 80 wall 29 / 34 -> 36 / 46, the 80 offset's left 33 -> 42.
    The 80 wall's roof goes just out (2.4 against 3.2 mm). First change in this series that
    moves the door rows; still short in the offsets (references from 53, 65 and 126 mm).
  - With the door's inner panel at the thinnest of the references' gauge range (`rpt0`,
    `door_front_inner=0`; the second twin's door was 53 kg against its reference's 39.8): 56
    of 67, up from 50. The frontal door rows of the 56 wall, the 64 offset and the 80 wall come
    inside (the 80 offset's left 100 mm against at least 126); no energy created. Out: the
    pole's door (32 km/h 119 mm against at most 55; 80 km/h 428 against 338), the frontal roof
    and pitch rows, the 32 km/h pole's front crush. At half the inner's gauge (`rptd`) 51; with
    the intrusion beam at the thickest as well (`rpt0b`) 55 (the 80 km/h pole's door 403).
    Outline sheets beside the reference, by eye: both fronts fold ahead of the cabin in the 56
    wall, the twin's door creasing at its upper front corner at the most crush where the
    reference's door ring stays square; both wrap the 80 km/h pole at mid-cabin alike. `rpt0`
    is the second twin's best build (local recipe: `frame_map13`, the rail root under the cap,
    `door_front_inner=0`); the pole's door is next (the thinner inner gives in the pole).
  - The pole door after `rpt0`, two tries: the intrusion beam at the thickest (`rpt0b`, 55; the 32
    km/h pole's door 117 mm) and seals inward (`rpt0s`, 56 against the references reconverted
    under that rule, `ref_si`; the door 109; at half the inner `rpt5s` 53). Neither holds it.
    By eye (outline sheets, the 32 km/h pole): the twin's front door folds inward around the
    pole by the deepest moment, where the reference's side takes a local dent and holds; and
    in the 80 km/h offset the twin's front bumper cover hangs down off the struck corner by the
    peak and the car rebounds out of frame, where the reference's cover stays on and its car
    in frame. Next, measured before a change: what the reference's door bears on across the car
    in the pole (its intrusion beam's ends and the pillars' and sill's flanges) against the
    twin's, by the same force-across-plane measure (`plane_force.py`, planes along the car).
- The second twin's pole door, measured (2026-12-04, `rpt0`, 32 km/h): load across the car
  between the axles (`CRASH_ELASTIC_DUMP` 15-55 ms after impact, local `plane_force_x.py`, depths
  in from the struck side): the node-beam reference about 600 kN at 0.35-0.5 m in, 400 of it in
  its floor members and floor-to-sill beams; the twin 450-500, 240 in its body and 130 through
  the seats (lumps). Nominal strength across the car is alike (`plane_strength.py --across`:
  the twin 1.7-2.4 MN from 0.2 to 0.6 m in, the reference 0.8-3.6). The floor cross member at
  the middle or the thickest of its gauge range (`rpfx5` 55, `rpfx1` 56) leaves the door at
  118-121 mm.
  - What the door row is (`CRASH_GAUGE_TRACE=door_left`): in the twin the gauge's front end
    (hinge pillar at the belt) holds and its rear end (the B-pillar at the belt) moves 76 mm
    forward as the side wraps round the pole, and stays (53 mm at rest); in the reference both
    ends hold, the change swinging within +-27 mm and returning to 5 mm. So the twin's B-pillar
    is pulled forward round the pole: a plan bend of the side at the pole, not a lack of
    strength across the car. Next, measured before a change: what holds the reference's
    B-pillar from turning in plan (its roof rail and sill behind the pole, the B-pillar's foot)
    against the twin's.
  - Correction and what the row is (node positions through the crash, `crash_outlines
    --positions`; the gauge's rear end is b2l, the B-pillar's outer face at latch height, tied to
    the door's latch and the seat lump): the pole strikes both cars at the B-pillar, not
    mid-door (the B-pillar's nodes stop against it, the hinge pillar's travel on). Along the car
    the twin's B-pillar keeps moving forward after contact (b2l and b3l 76-110 mm), while its
    hinge pillar stops; in the reference both ends stop (the rear end 23 mm). The car travels
    at 75 degrees to its axis, so the twin's struck point slides forward along the pole and the
    reference's does not. Not friction (the twin's nodes 0.7, the reference's mostly 0.5), and not
    the struck side's strength: four tries leave the 32 km/h door at 115-121 mm (intrusion beam
    and floor cross member at the thickest, seals inward, the sill at the thickest: `rpsl` 56,
    `rpsq` 52). At the pole station the struck side carries along the car: the reference 313 kN
    in its sill, 179 at the belt, 15 at the roof; `rpt0` 264, 85 (its door), 208. Next, measured
    before a change: what holds the reference's struck point on the pole (which of its surfaces
    meet the pole's edges, and how deep the pole sits in its side) against the twin's.
  - The dent's shape (positions at 40 and 60 ms after impact, each node's inward move less the
    far side's travel, in 0.2 m bins along the struck side, 0.3-1.0 m up): the reference's is
    broad and shallow, 150-311 mm in over about 1.6 m; the twin's narrower and deeper, 350-400 mm
    over about 1 m round the pole, and one place half a metre behind it 511-567 mm in (the
    front door's lower rear corner, as found before). Both cars' fronts stop travelling forward
    while their rears carry on (the car turns about the pole), so the turn is not the
    difference; the twin's side spreads the pole's load over less length, which shortens the
    door's chord more. The side's strength along the car at the pole (above) is the
    reference's in its sill and less at its belt (the door), so the next thing to measure is the
    side's plan bending at the pole (sill, belt, roof rail as a beam across the door opening)
    in both cars, and whether the door's lower rear corner is held on the B-pillar.
  - The side's plan strength and the door (static: each normal beam crossing a plane across the
    car, its yield force along the car, and the moment of those forces about their centroid in
    plan; local `sill_plan.py`). The sill and floor edge are alike in both cars (200-375 kN,
    5-18 kN·m at every station round the pole), so the sill is not the difference. The door
    is: at and behind the pole the twin's side at door height carries 76-92 kN and 2-5 kN·m
    against the reference's 119-199 kN and 6-13 kN·m. In the crash the reference's sill moves
    in 150-190 mm evenly over 1.75 m (it translates, the floor behind it takes the work), the
    twin's folds at one station (533 mm at the door's lower rear corner, 42 mm a quarter metre
    aft), and the twin's floor cross beam and seat mounts there take 8 kJ. Along its own
    length the converted mid-size reference's front door carries 280-390 kN and 20-33 kN·m in
    its rear half; the twin's 84-144 kN and 3-13 kN·m, 3 kN·m near its rear edge. At 70 % of
    the door the reference has its intrusion beam (128 kN) and 10-22 kN members at the belt
    and window frame; the twin its beam (58 kN) and about 1 kN everywhere else.
  - The cause: `rpt0`'s door inner is 0.51 mm and 2.2 kg, below every reference's door inner
    (1.04-1.54 mm by area, 23-35 kg). A gauge quantile maps onto the references' thinnest to
    thickest single sheet (0.51-5.50 mm), so q 0 is the thinnest sheet of any reference door
    and q 0.5 (the earlier tries) about 3 mm; the by-area range is q 0.106-0.206. The frontal
    door rows that `rpt0` improved were won with a door outside the references' range. Its
    inner also stops at 59 % of the door's height (the references' at 92-95 %), so the belt
    and window frame carry no steel. (Correction: the outlines' positions follow their own
    `node_names`, not the car's node order; a listing that assumed the car's order named hood
    and trunk nodes. The door-corner finding above was made with the names and stands.)
  - Tries on the door (from `rpt0`, 56 of 67; 32 km/h pole door 119 mm against at most 55, 80
    km/h 428 against at most 338). The door inner at 1.29 mm, mid the references' by-area range
    (`rpdi`, and `rpga5` the same through `FRAME_GAUGE_AREA`): 119 and 382 mm, 52 of 67; the
    door's strength along the car rises only 20-30 kN (one flat sheet in one plane adds little
    plan bending). The reference's belt (its door's three belt nodes) as a door-inner member
    (`rpbl`): 91 and 387 mm, 52. Belt and window frame (`rpbf`): 80 and 370 mm, 54 of 67, the
    first change that has moved the 32 km/h door. Each side's door inner is then 15.5 kg,
    inside the references' (11.5-17.5 kg a side; it was 5.6 at 1.29 mm, 2.2 in `rpt0`). The
    belt and frame took the fit's default box (80 x 120 mm: the part table has no section for
    a door inner), so these two are bounds, not candidates. Three frontal door rows go under
    their range with them (the opening changes 51 mm against at least 53 at 64 km/h offset,
    55 against 65 at 80 km/h wall, 89 against 126 at 80 km/h offset): the door now carries the
    front's load into the B-pillar along its belt. The pole wants plan depth, the frontals the
    door's axial strength no higher; a thin-walled member's axial strength follows its steel
    and its plan bending its depth, so the section's shape is the next thing to take from the
    references (their door inner's belt and sash sections, measured), not to choose.
  - Gauge quantiles on drawn panels: q maps onto the references' thinnest to thickest single
    sheet, so a low q puts a panel under every reference's by-area gauge (door inner 0.51
    against 1.04-1.54, floor and rear cross members too), and `FRAME_GAUGE_AREA` only thins,
    never raises. By steel mass, 17 of `rpt0`'s parts are outside the references' range (door
    inner, rear floor, rear wheel house, roof panel, body side outer, strut tower, rear panel
    under; fender, hood outer, front wheel house, upper rail, headers, radiator support, roof
    rail, floor pan, door outer over). The twin follows its reference's geometry, which puts
    steel elsewhere than the converted cars do, so a part out of range is a finding to explain
    part by part, not by itself a fault; the door inner is the one shown to matter.
  - Where the door's strength goes (each car's front door cut across at its stations, from the
    neutral summary's own steel: local `door_cut.py`, force = length x gauge x flow stress).
    By source steel `rpt0`'s door is already the references' (640-730 kN, 38-45 kN·m against
    the mid-size reference's 740-840 and 28-33, another reference's 920-1280 and 56-66); after
    reduction the reference keeps its plan moment (30 to 28 kN·m) and the twin a tenth (41 to
    5). The reduction treats both alike (the shared cut, `FE_SHARE_DEBUG`: a 0.9 mm skin gives
    about 13 kN at a station in both cars); the difference is where the steel is. The twin's
    door has nearly all of it in the intrusion beam on the outer skin (325 kN at height 0.30,
    0 m in) and the reduction spreads that over a dozen chords along the same line, so the
    door keeps its strength along the car and loses its depth. Both references carry 120-200
    kN at 0.72-0.91 of the door's height, 0.07-0.14 m in from the skin (an upper rod or cross
    member, a mid bracket), and their inner panel 100-170 kN 0.11-0.14 m in; the twin has
    nothing above 0.31. With the belt and frame (`rpbf`) the twin's reduced door is the
    reference's or more (400-480 kN and 31-46 kN·m mid-door; the reference's 300-390, 25-33).
  - What the 32 km/h door gauge does (its ends in the car's own frame, from the far side):
    the reference's door turns in as one plate (its rear end 146 mm in, the gauge 14-26 mm
    shorter, both ends drifting rearward 16-29 mm); the twin's folds, its ends pulled together
    along the car (`rpt0` the front 55 mm back and the rear 51 mm forward, 117 mm shorter;
    `rpbf` 24 back and 55 forward, 69 shorter). The rear end goes in as far in both (135 and
    146 mm), so the difference is the side folding at the pole, not the pillar holding. The
    twin's B-pillar is not weaker along the car at latch height (139-284 kN, 2-10 kN·m against
    the reference's 27-143 and 1-8).
  - The door's upper reinforcement from the references' measurement (`FRAME_DOOR_UPPER=1`,
    `tools/vehicle-kit/door_upper.py`, off by default: one tube the door inner's length at 0.815
    of the door's height, 0.105 m in, 160 kN along the car), with the three parts under every
    reference's by-area gauge brought to its middle (door inner, floor and rear cross members;
    those alone, `rpin`: 116 mm). At the door inner's steel the tube came to 148 mm square
    (`rpup`, 53 of 67: the 32 km/h pole door 94 mm, the 80 km/h one inside its range for the
    first time); at the intrusion beam's steel (1.82 mm, 751 MPa) to 29 mm (`rpu2`, 52: 120 mm,
    and five frontal door rows under, the stiff rod carrying the front's load to the B-pillar).
    With the reference's window frame as well (`rpuf` 57 of 67, `rpf2` 55). The belt-and-frame
    bound with the parts brought into range (`rpbr`): 77 mm, 54. So the door's structure moves
    the 80 km/h pole door into range and the 32 km/h one to 77-94, not to 55, and every door
    strong enough for the pole takes frontal door rows under. Two tries on the measured rule;
    stepping back: the 32 km/h row is the side folding at the pole (the gauge's ends pulled
    together), and the next measure is what spreads the pole's load along the reference's side
    (its floor and sill moving in as one over 1.75 m) against the twin's.
  - What holds the sill across the car between pillars (beams crossing a plane along the car
    0.65 m and 0.50 m out, by station from the pole): the reference's floor is a grid whose rows
    are 0.2-0.5 m apart with 20-32 kN beams and diagonals between them, 112-184 kN a quarter
    metre bin behind the pole; the twin 42-96 kN there, its cross members at 0.54 and 0.77 of
    the wheelbase and its 0.87 mm floor pan between, so the pole (0.61 of a coupe's wheelbase)
    strikes between them. Three converted references put their floor cross members at 0.38-0.40,
    0.51-0.54 and 0.70-0.73 of the wheelbase; the twin lacks the first. Adding it on the
    reference's floor row there (`rpx3`): 105 mm, 48 of 67; with the door belt-and-frame bound
    (`rpx3f`): 68 mm (the closest yet; at most 55), the 80 km/h door inside, 54 of 67.
  - The trade every one of these meets: what holds the side in the pole also stiffens the cabin
    along the car, and the frontal rows that measure the cabin giving (door opening change at
    56, 64 and 80 km/h, roof drop, pitch) go under the references' least (`rpx3f`: the
    opening 33-93 mm against at least 35-126). The converted references have both: their cabins
    hold in the pole and give in the frontals. So the next measure is how the references' cabin
    takes the frontal load (which members carry it back past the hinge pillar, and how much
    each shortens) against the twin's, before any further side change.
  - Why the second twin does not pitch in the frontals (56 km/h wall: the reference's rear
    lifts 5.6 degrees, the twin's 1.1-1.4; masses, pitch inertia and centre-of-mass height
    alike, 1357/1413 kg, 1721 kg m2 each, 0.50 m). The height of the front's lengthwise
    strength through planes 0.23 and 0.43 m ahead of the front axle, against the centre of
    mass: the mid-size reference 0.11-0.13 m below it, the first twin 0.10-0.16, the second
    twin's reference 0.10-0.11, the second twin 0.06 below to 0.03 above. The reference carries
    about 1000 kN below 0.30 m (its low rail, 150 kN beams from the axle to the bumper); the
    twin 275-350 kN there, its front rail fitted between that rail's nodes and the ones above
    (0.32-0.38 m), and its subframe member on the low line reducing to about 65 kN a side,
    the rest through the bumper braces, the wheel uprights' mounts and the engine's. The rail
    on the low nodes alone (`rplr`, on `rpt0`): the 64 km/h offset pitch and the pole pitch
    inside, the 80 km/h wall pitch past the references' other end (-7.5 against at least -5.1)
    and the offset's peak deceleration under (28 g against at least 32), 54 of 67; on `rpx3f`
    (`rplrf`): 52. A trade, not a step; the measure stands (the twin's front path is the
    outlier against every reference) and the next is the low line's own strength, which the
    reference carries in one member and the twin splits between rail and subframe.
  - The second twin's low front line, beam by beam (planes 0.23 and 0.43 m ahead of the front
    axle): the reference carries about 930 kN at 0.25-0.31 m above the ground in four beams, its
    subframe's arms from the subframe's nodes to the bumper's lowest node (two of about 150 kN,
    two of about 85 kN a side); its rail at 0.33-0.37 m carries under 10 kN a beam. The twin's
    subframe member lies on those same nodes but is the only front member the gauge fit left
    out (the rails and torque box at the references' most, the subframe at the middle of their
    by-area gauge: 2.2 mm, 7.7 kg a side, about 60 kN a side after the reduction); above 0.55 m
    it carries about 430 kN where the reference carries about 240 (the wheel uprights' top
    mounts, 127 kN a side, and the engine's ties). The subframe through the same fit (q 1,
    capped at the references' heaviest subframe: 3.8 mm, 13.3 kg a side; `rpsf`): 56 of 67, the
    offset pitch rows move the wrong way (1.9 to -0.6 degrees against at least 2.3), the wall
    pitch goes from +1.4 to -3.5, and the 32 km/h pole creates 0.2 % (against at most 0.3 % in
    the references, marked out by the zero bar). With the rail on the low nodes as well
    (`rplrs`): offset pitch -5.6 and -4.7, 56. A stronger low line pitches the car's rear down,
    not up, so the height of the front's strength is not what holds the twin's pitch low (two
    tries on it, both the wrong sign); the next is where the pitch moment comes from in the
    reference's offset crash (the moment of the barrier's force and of the wheel's load about
    the centre of mass, sampled in time) before another structural change.
  - Where the 64 km/h offset's pitch comes from, sampled in time (`CRASH_PITCH_TRACE`,
    `CRASH_WHEEL_TRACE`; the second reference on its tyres, 4.15 degrees, centre of mass 0.507 m
    as the twin's 0.510). The references pitch two different ways and the twin neither. The
    second reference: from 130 ms the struck front wheel's suspension closes from 0.23 to 0.05 m,
    the other front wheel stays, the centre of mass drops 53 mm and up to seven body nodes touch
    the ground; the nose sinks onto the struck wheel. Its crushed bumper bears on that wheel
    through compression-only support beams to the hub (and a node tyre the block stops). The
    converted mid-size (3.2 degrees): the nose first climbs the block (-0.36 degrees, the centre
    of mass up 57 mm, both front wheels off the ground), then the rear rises as it comes down.
    The twin (`rpt0`, 1.9): both front wheels close evenly by about 55 mm (the deceleration's
    load transfer), the centre of mass drops 15 mm, nothing climbs or sinks. Its raycast tyres
    carry no contact and nothing in front bears on a hub, so the crushed front cannot load the
    struck wheel as the second reference's does; the stronger low line (`rplrs`) made it climb
    (centre of mass up 50 mm, -5.6 degrees) without the fall back. So the pitch row is set by
    what the crush does to the struck wheel and to the nose's height, not by the strength's
    height: the next is the wheel against the crushed front (the support the reference carries
    from bumper to hub, as a kit join), measured the same way.
- The tyre as a solid (`FE_TYRE_STOPS=1`, off by default; `fe_import/wheels.rs`): each carrier
  node within the tyre's width and 0.12 m of its tread at rest takes one push-only stop to the
  hub node nearest it, gapped by its clearance to the tread (precompression `1 - gap / L`), so
  the crushed front, the wheel house or the sill pushes the wheel only once it reaches the
  tyre's surface, as the reference's crushed bumper bears on its struck wheel. Elastic and
  unbroken; 32 stops on the second twin. The second twin (`rpts`, on `rpt0`): 58 of 67 (56),
  the 80 km/h offset's pitch inside, the 64's 2.0 against at least 2.5 (1.9); the struck
  wheel's suspension closes to 0.148 m (0.163), no energy created in any crash, parked 4.5 mm
  (2.0, bar 5). With the subframe fitted like the rails as well (`rptsf`): 53. The first twin
  (`vdrlXts`, its summary unchanged, the same eight meshes): 57 of 67 (58), rows at the range's
  ends trade (the 56 wall's crush 244 against at least 246, its deceleration 12.2 g at the
  least), the 80 pole's pitch unchanged (6.9) and the 32 pole's door 69 to 76 mm. (A first run on
  other meshes read the 80 pole's pitch 8.5: that row spreads 6.4-9.4 degrees between meshes of
  one car, more than the stops move it.)
  Pictures of the second twin beside the reference (all six crashes): the struck corner crumples
  at the block at the same moments; the hood folds up at the corner where the reference's
  buckles across its middle, as before the stops. Adopted for both twins' builds (a tyre is a
  solid the crushed structure meets; the first twin's losses are rows at the ends of the range);
  the switch stays off for every other car.
- The second twin's roof rows (out in five crashes: 1.5-7.5 mm against at least 9-61). The gauge
  is placed right (its ends within 1 cm of the reference's: the floor's centre under the B-pillar
  to the roof's centre line); what it reads is the cabin's shape, not the roof's drop. In the 64
  offset (`CRASH_GAUGE_TRACE=roof_height`): the second reference's roof moves 70 mm forward of
  its floor at 176 ms and back, and its floor's centre drops 22 mm for good, so the gauge
  lengthens 38 mm at its peak and keeps 22; the first twin's roof moves 120 mm forward of its
  floor and stays (inside the range); the second twin's 35 mm and springs back, its floor's
  centre never drops. Tried: the tunnel at the references' thinnest (`rptn`) and the floor pan
  as well (`rptnf`), 56 each; the greenhouse members (A-pillar, roof rail, C-pillar, headers)
  at the middle of the range instead of the fit's most (`rptg`, 57; the A-pillar alone `rptga`
  59 by rows at the range's ends, noise): the roof rows do not move. Measured beside it: the
  mid-cabin's along-car strength (push-only stops left out) is 2224 kN against 1688-1795 in
  the first twin and the converted mid-size, the excess in the tunnel's line (the floor's
  centre node held by 105-163 kN beams where the reference's are 24-32 kN), and the
  transmission block bears on that node through four gapped stops of 261 kN; the mass above
  1 m in the cabin is the reference's (45 against 47 kg; the first twin and the mid-size 120).
  The next is the floor's centre under the transmission: what holds it up against the
  reference's 22 mm sink (the block's stops or the tunnel's own section), measured by node.
  - The tunnel's section: the fit draws every member as a closed box, so the tunnel was a closed
    350 x 115 mm tube on the floor's centre line; a tunnel is an inverted U welded to the floor
    along its flanges and open below. `FRAME_TUNNEL_OPEN=1` (off by default, `frame_fit.py`): the
    tunnel an open U (its mass follows the three sides, 7.2 kg; the rest rides). With the tyre
    stops (`rpto`): 56 of 67; the 80 pole's roof row 7 to 54 mm (the references at least 61), the
    first roof row to move, and the pole's cabin width just past the references' most (115
    against 111); the frontal roof rows stay 2-7 mm and their racking springs back. Three tries
    on the roof rows (tunnel gauge, greenhouse gauge, tunnel section): the frontal cabin's
    racking is not held by any one of those parts. Kept off. Next: which beams carry the roof's
    forward shear in the 64 offset (the elastic work by part at the racking's peak,
    `CRASH_ELASTIC_DUMP`), against the first twin's, whose roof stays 120 mm forward.
  - What racks the reference's roof (64 offset). Plastic work by zone (`CRASH_BEAM_WORK`): the
    second reference's greenhouse (cabin span, above 0.95 m) yields 1.0 kJ, the second twin's 1.6,
    the first twin's 10.4 (its struck A-pillar foot, 0.6-0.7 m behind the axle, in 12-15 kN
    beams; the coupe's A-pillar foot stands 1.0 m back, and the second twin's is where its
    reference's is). Static racking (`kit_stiffness`, new case: the lowest 35 % of the body held,
    1 kN forward at two roof points mid-wheelbase): the second reference 1835 N/mm, the second
    twin 1770, the first twin 2951, the converted mid-size 2424. So the second twin's greenhouse
    is neither stronger nor stiffer than its reference's: its roof's own inertia (about 47 kg at
    30 g) racks either by about 8 mm, and the reference's 70 mm comes from below the greenhouse
    (the floor under the roof pushed back and its centre sinking 22 mm), not from the pillars.
    The next is the cabin floor's motion under the roof in both cars, node by node.
  - The cabin floor under the roof (64 offset; local copies of both cars with centreline floor
    gauges traced, the reference's through a link overlay): in neither car does the floor's
    centre line shorten by more than 10 mm or bow out of its line by more than 20 mm. What
    differs is the whole floor's motion: the reference's front floor drops 141 mm at 170 ms
    and its rear 49 mm (the cabin pitching nose down onto the struck wheel), the twin's front
    floor 40 mm. The reference's roof gauge (roof 70 mm forward of the floor at that moment)
    is the roof lagging that fast nose dive. So the roof rows in the frontals and the offset's
    pitch row are one finding: the twin's nose does not dive onto the struck wheel (the tyre
    stops carry part of it: the struck wheel's suspension closes to 0.148 m against the
    reference's 0.05). The next is the struck wheel's travel: what stops the twin's hub
    rising into the wheel house (its mounts, 155 kN links, against the reference's 128-168 kN
    arms that let the knuckle swing up).
  - The struck wheel's load, measured (64 offset, `CRASH_BEAM_WORK` and `CRASH_ELASTIC_DUMP`):
    the reference's two supports from its bumper corner to the struck hub yield 4.2 and 2.5 kJ
    (its crushed corner drives the wheel); the twin's hub mounts yield nothing and its tyre stops
    hold 7 J at the peak (they reach 0.12 m beyond the tread: the bumper cover's nodes, which
    move around the tyre, while the crushed structure arriving from farther ahead had none).
    `FE_TYRE_STOP_REACH=M` (new, with `FE_TYRE_STOPS`; default 0.12) gives every carrier node
    within M of the tread its gapped stop. 0.3 m (`rpts3`): 57 of 67; 0.5 m (`rpts5`): 58; the
    64 offset's pitch 1.8 and 1.7 (2.0 at 0.12), no energy created, parked 4.7 mm. More load
    into the hub does not dive the nose: a raycast wheel pushed back has no suspension geometry
    to turn that push into its travel up, where the reference's knuckle swings up on its arms
    (128-168 kN) and its nose comes down onto the wheel. Two tries; what remains is the wheel
    model's (the raycast suspension's travel driven only by the ground), for every car.
- Rebound, a new card row (2026-12-04). The second twin's offset sheets, with the rest frames
  left uncropped, show it ending metres back from the block where its reference ends against
  it. `ref_range.py` now scores rebound: the speed a car leaves at over the speed it arrived
  at, along its travel (its momentum along the travel, end over start), in every crash. The
  references' range: 15.6-26.0 % in the 56 km/h wall, 7.3-15.7 at the 64 offset, 6.9-16.4 at
  the 80 wall, 4.8-11.1 at the 80 offset. The first twin is inside in all six crashes (62 of
  73 with the new rows). The second twin (`rpts`) is out in five: 37.9 % at the 56 km/h wall,
  21.8 at the 64 offset, 27.6 at the 80 wall (60 of 73).
  - Energy at the 56 km/h wall: the second twin does as much plastic work as the references
    (100 kJ; its reference 87, the mid-size 103) but loses only 51 kJ any other way (the
    reference 80, the mid-size 62, the first twin 69) and keeps 25 kJ as rebound (the
    reference 6). The wall's impulse is 31.0 kN s against the reference's 26.6 for the same
    22.5 kN s arriving. It stores more at peak crush (54 kJ against 42), the excess in the
    cabin floor carrying the deceleration (17 against 11 kJ over about 1,260 beams) and the
    upper load path from the tower to the A-pillar base (6 against 1 kJ).
  - What decides it is the force still on the wall when the car stops: the second twin 538 kN,
    its reference 340, the first twin 298, the mid-size 168. Its front keeps its crush force to
    the stop, where every reference's falls away after its peak, and it springs back 166 mm
    (the reference 63) as that force unloads. The springback energy, roughly F^2/2k with the
    stack's stiffness, ranks the four cars as their rebound does.
  - The stack's stiffness is not the difference. `kit_stiffness` has a new case: every body
    node behind mid-wheelbase held, every body node ahead of the front axle moved 1 mm
    rearward together (a rigid plate, as a wall pushes the crushed front). The second twin
    10.0 kN/mm, the mid-size 9.7, the first twin 8.5, the second reference 18.0. (A version
    loading the nodes with equal forces read the travel of whatever nodes stand ahead of the
    axle, a different set in every car: withdrawn. `KIT_AXIAL_ENERGY=DIR` writes each
    spring's energy in the case.)
  - Not the cause, measured: the tyre stops (without them, `rpt0`, 37.1 %); the front rail's
    gauge and the rail-root torque box (variants with the earlier 1.79 mm rail rebound at
    36-39 % too); beam damping (the reference's median pair ratio 0.045, the kit's rule 0.04).
    Earlier builds rebounded at 19-30 % (`rpms` 26 %, `rpmns` 19 %); they broke 0.45 % of
    their beams and opened two fastenings at the 56 km/h wall, against `rpts`'s none. The
    reference breaks 0.7 %, opens four and sheds 3.4 kg, and the elastic energy held in what
    breaks is not handed back. The next measurement is which fastenings and beams break in
    the reference and in `rpms` at that wall, and whether `rpts` holds the same joints
    unbroken.
  - Which beams break at the 56 km/h wall (`CRASH_BROKEN_LIST=FILE`, new, off): the second
    reference breaks nine beams a side at its door pieces, a radiator mount, a differential
    mount and one coupler, nothing in the front's load path, so its force falls after its peak
    by how its front folds, not by what breaks. `rpms` tore its left front subframe lump off
    its rails: its mount beams then broke at 10 kN (an older per-beam share of the lump mount's
    strength; today's rule gives each beam 12 kN yield and 45 kN break, six a place), a weaker
    mount, not a construction to return to. Open: why the second twin's front keeps its force
    to the stop.
- The first twin's fastenings (71 against 75-110): against the mid-size reference's reduction
  (76 break groups to the twin's 72) it is short of two steering rack mounts, one front
  subframe mount and one front cover bolt. The rack's: the measured rack is bolted to the
  front subframe at two places (x = +/-0.245 m) and its column to the dash at three; the
  fitter (`LUMP_SPLIT=alone`) looked only at the rack's own lump, which meets no body steel, so
  it gave the rack its box's four lower corners, snapped to the twin's body nearest them: two
  a side 0.13 m apart along the car, on the sills 18-31 cm away, which the reduction bolts as
  one place a side. `fit_lumps.py LUMP_GROUP_JOINS=1` (off by default; byte for byte the same
  without it) fastens such a block where its whole group meets the body (`mounts`) and the
  other blocks (`on`); `LUMP_GROUP_JOINS=steering` for the named blocks only.
  - On the first twin (`vdrlXts`'s recipe, meshes x4, x4d, x6, x6d, against the five
    references with the rebound rows): 63 of 73 before; the steering on its measured places
    (`vdrlXst`) 64, fastenings 74, the 32 km/h pole door 49-50 mm on the two plain layouts
    (was 70-73; references 21-56) and 82-85 on the others (85-88), the 80 km/h pole pitch
    inside; the 32 km/h pole's rebound 28.8 % (at most 28.4) and the 80 wall's side crush
    44.9 mm (at least 47) move out. The fuel tank too (`vdrlXg`, `=1`; its straps' four
    places instead of its box corners): 65, but the 32 km/h pole door 176 mm on the two plain
    layouts. Adopted for the first twin: the steering alone. The tank's door is a finding to
    measure (its corners had been fastened at x = +/-0.5, near the sills behind the pole).
  - The front subframe at its measured places (`LUMP_GROUP_JOINS=steering,subframe_front`; a
    named block now takes its group's places even when its lump meets some body steel, and
    is then not carried by the blocks it holds): the measured subframe meets the body at
    eight bolt places, the fitted block had four (where its lump meets its trim brackets).
    `vdrlXsf`: fastenings inside (the row passes), but 63 of 73 against the steering alone's
    64: the 64 offset's deceleration 65.6 g (at most 62.3) and the 80 offset's 81.2 (78.8)
    rise, the 32 km/h pole door 200 mm on the plain layouts. Not adopted. Twice now a lump's
    places moved and the plain layouts' pole door doubled while the other layouts' stayed at
    78-85: that door depends on the node layout under the lumps, a finding to measure before
    another lump change.
  - Measured (the node-use table of `reduce_report.json`, body group): the first twin's body
    has 132 structure nodes, spent in order on hinges, latches, bumper bolts, lump mounts, then
    the declared reference nodes. The subframe's eight places take 28 mount units against the
    steering-only car's 24, so the last declared node to fit, `declared_sill_l_1` (the sill at
    the pole's station, where the rear seat cross member meets it), falls past the count on
    the plain layouts; the struck floor then takes 9.4 kJ instead of 14.8 and the door 11.5
    instead of 6.7. The declared-first layouts seed the declared nodes before the mounts, keep
    it, and their pole door does not move (83 / 78 mm in both). A hard point for that joint
    (the seat cross members' joints with the sill, six points, as a fit parameter) changed
    nothing: kit hard points are seeded after the declared nodes and fell past the count too,
    the car byte for byte the same. Removed. So the plain layouts' pole door is how many
    declared nodes the mounts leave, not the steel: a lump change is judged on the
    declared-first layouts, and the plain ones' spread is the layouts' noise until the count
    holds every declared node (`FE_DECLARED_HOLD` grows it, which adds nodes: not taken).
- The second twin's first 15 ms (56 km/h wall; `CRASH_AFTER_S=0.014` with `CRASH_BEAM_WORK`,
  and `CRASH_ELASTIC_DUMP`, whose clock starts 100 ms before contact). Its reference does 15.8 kJ
  of plastic work in the first 14 ms (the twin 5.5) and takes about 15 g from 4 ms (the twin
  6-10), so it reaches its stop 30 mm shorter at 31 g against the twin's 41. The early work is
  the reference's bumper part: its cover nodes stand 200 mm ahead of the bumper bar at the rail
  tips (the twin's cover 160 mm ahead of its beam, the same place) and are tied to the bar by
  about thirty beams of 1 MN/m that yield at 4 kN each, so the cover pushes on the frame from
  first touch (6 kJ in those ties alone). The frame map files that part as the twin's cover,
  and the kit makes it a cover. Not a lead: the four converted cars, whose covers are plastic,
  start as softly as the twin (0-9 g to 12 ms) and stop at 20-45 g. The reference's stiff cover
  is its own way of building a bumper; copying its ties would make the twin's cover carry
  crash load a real cover does not. The rebound stays open on the force the twin holds at its
  stop, not on its first 15 ms.
- A smooth share of each closed cell among the chords near it (`FE_SHARE_SMOOTH=SIGMA`, new,
  off by default and byte for byte without it; weight exp(-(d / SIGMA)^2), d the chord's
  crossing from the cell's box), the reduction-rule change the tower-top note left open. The
  mid-size reference barely moves under it (its rows within 1-8 %); the first twin's struck
  doors come toward it (64 offset 128-165 mm to 70-97, the reference 66-70; 80 offset 244-287 to
  140-192, 105-113; 80 wall 89-193 to 64-148, 69-71), and its distance to the references with
  only the mid-size one re-reduced falls from 0.153 to 0.133. Judged with every converted
  reference reduced under the same rule (`out/kit/ref_base` and `ref_s03`, six crashes each;
  note these plain reductions do not reproduce the stored reference runs, whose seam range is
  wider, so the comparison is between the two new sets only): today's rule 58 of 73 and
  distance 0.172, SIGMA 3 cm 56 and 0.192, 6 cm 56 and 0.259. The other references' seam
  openings narrow under the smooth share (the 64 offset's range 25-78 mm to 24-48), so the
  twin's seams sit further outside. Not adopted: the switch stays, a measurement. The doors'
  sensitivity to a node's place is real (the twin tracks its reference better without it), but
  the rule as a whole moves the references too.
- The first twin's last fastening: a front cover bolt on the headlamp (2026-12-04). The fit's
  seven measured cover places reached the summary as eight joins and the reduction's bumper
  sites as six: the place beside the headlamp (its top edge) fell onto the cover 15 cm off,
  within the reduction's 0.2 m bumper cluster of the fender's, and the two became one bolt
  (its mirror landed 7 cm off and stayed apart). In the measured car the lamp rides in the
  cover's group and that bolt is the lamp's. `cover_lamp_places` (fit parameter, off by
  default; the summary byte for byte without it) lets a cover's measured place land on a
  fitted lamp bonded to that cover. Adopted for the first twin (`vdrlXsl`, the steering on its
  measured places as before): 69 of 73 rows inside the references' range (64 before),
  fastenings 75, both offsets' seam openings, the 64 offset's and 80 wall's rebound and the 80
  wall's side crush come inside, none leaves; distance to the references 0.089 (0.153; 0.173
  and 0.199 without the noise allowance), every crash passing the twin bar. The recipe's skin
  fit now takes 8 body skin nodes, not 4, so its layouts are x8 and x10: the adopted car on the
  same layouts (`vdrlXst8`) scores 65 and 0.156, so the gain is the bolt's. Outline sheets of
  the two twins (offsets 64 and 80, local) match by eye except the cover held at the struck
  corner. Still out: the 64 offset's crush (205 mm against at least 246), the 32 km/h pole's
  crush (1.3 against 1.7) and door (61 against 56; the declared-first layouts 75-83), and the
  80 km/h pole's peak deceleration (24.6 g against 25.2).
  - The 64 offset's crush row on that twin (205 mm against at least 246) is its cover, not its
    steel. `crush_peak` is the shortening of the attached nodes' extent along the car; in the
    offset it is set by the unstruck side (the twin's struck side shortens 681-713 mm, its
    reference's 707; the unstruck side 220-226 against 281). The unstruck side's foremost node is
    a cover node in both cars (`crash_outlines --positions`): in the reference one near the cover's
    middle, which the struck side drags back; in the twin the cover's outboard corner over the
    fender, which stays forward. The reference also opens its struck-side cover bolt group (ten
    beams at the lamp and fender places break at 12 kN; `CRASH_BROKEN_LIST`); the twin opens none.
    Before the headlamp bolt the same corner left the row at 237-250 (inside). Not a structure
    change to make: the cover's node layout and its struck-side hold decide it.
  - Which bolt tears in the reference (`CRASH_ELASTIC_DUMP` every 4-5 ms, the cover bolt
    groups' largest elastic energy a beam): the struck-side headlamp place, its last group,
    loads from 12 ms and stores 278 J a beam at 25 ms, then breaks; the twin's same place (the
    bolt just adopted) peaks at 104 J and holds, every other cover bolt within a factor of two of
    the reference's. The twin's lamp moves with the body where the reference's is pulled off it:
    the next measurement is the lamp's own travel against the radiator support in both cars.
  - Why it tears (`crash_outlines --positions`, each bolt beam's length against rest): the
    reference's lamp group ties the cover's top front (z 0.66) to a body node 36 cm behind it
    (z 0.30), across the crush zone; the block drives the front back along that tie, 91 mm by 20
    ms and 324 mm by 40 ms, and the group breaks. The twin's group ties only outboard cover nodes
    to the body nodes beside them (no beam of it changes by more than 50 mm). Which nodes a bolt
    site's beams join is the reduction's choice near the site, and a tie spanning the crush zone
    is the reference's own; the row is left there (the struck structure shortens as the
    reference's). Closed as a finding, not a change.
- Where the second twin holds its energy at the stop (56 km/h wall, 40 ms after contact,
  `CRASH_ELASTIC_DUMP` by beam kind and end parts): 51.7 kJ elastic against its reference's 38.7.
  Body beams 25.1 kJ against the reference's frame 18.6 (`f`, `fx` and between); the engine's
  mount beams 4.5 against 2.2 (its supports and bounded links); the seats' lump mounts 3.1 (the
  reference has no seat lumps; its seat mass rides on body nodes); hood and bumper beam to body
  2.8. About 13 kJ more held, half the springback difference (25 kJ against 6). The seats' share
  is the riding mass the twin carries on mounts between the hinge pillar and the B-pillar (+66
  kg against the reference there, measured earlier); the engine's is its mounts' stiffness under
  the same deceleration. Next: the same split at the 80 wall, and whether the reference's body
  frame stores less because its front folds out of line (its frame's beams after the peak) or
  because it is softer along the line.
  - At the 80 wall the force at the stop is the same in both cars (37 g, the twin at 53 ms, its
    reference at 50); what differs is the unloading: the reference's force falls within about
    10 ms and 45 mm of springback, the twin's over about 100 mm, so the same force returns more
    energy through a softer stack (F^2/2k). That is the plate rig's ratio (the twin 10.0 kN/mm,
    its reference 18.0). Where the rig's 1 mm stores its energy (`ax_bins.py` over
    `KIT_AXIAL_ENERGY`): the reference's extra is in its high band at the windscreen base (0.94 J
    against 0.05), its mid band 1.25 m ahead of mid-wheelbase (1.24 against 0.37) and its floor at
    mid-wheelbase (1.55 against 0.44). The rig pushes the body nodes ahead of the axle, a
    different set in each car, so this names where the stacks differ, not yet what to change; the
    next is the same rig with the plate on the nodes the crash's wall touches at the stop.
- The second twin's front stack at a fixed depth, and the nodes' budget (2026-12-04).
  `kit_stiffness` now pushes the body nodes within `KIT_AXIAL_DEPTH=M` of the nose (the same
  depth on every car, what a wall reaches at that crush), and prints the plate nodes' mass,
  their Σk/m (median, largest) and the springs' ω·h. The reference's front is about twice as
  stiff at every depth from 0.15 to 0.8 m (0.8 m: 23.6 kN/mm against 12.4), with the same mass
  ahead of that depth (94 against 101 kg): its front nodes run at a median Σk/m of 1.25e7 s⁻²
  (largest 1.63e7), the twin's at 6.3e6 under the fit's budget of 8.5e6. Over its whole body
  the reference's median is 8.8e6, the twin's 5.5e6 (beams share a node's budget, so most
  nodes stay under it). The reference's springs run at ω·h 1.80, inside the step's bound.
  - Two switches, off: `FE_NODE_BUDGET=B` (every node's budget) and `FE_NODE_BUDGET_FRONT=B`
    (the body nodes ahead of the front axle only; `Car::node_budget_at`, empty by default,
    so every other car fits as before). Measured on the twin's summary with today's layouts
    (x8, x10) against the same with the default budget (the earlier x0/x2 layouts are not
    comparable: the default on x8/x10 is already 58 strict, 64 with noise):

    | budget | distance | strict / with noise | torsion | bending | racking | lint ω·h |
    |---|---|---|---|---|---|---|
    | default 8.5e6 | 0.547 | 58 / 64 | +5 % | -10 % | +75 % | 1.54 |
    | 1.1e7 everywhere | 0.457 | 63 / 66 | | | | 1.75 |
    | 1.25e7 everywhere | 0.413 | 62 / 64 | +51 % | +32 % | +157 % | 1.86 |
    | 1.25e7 ahead of the axle | 0.533 | 64 / 65 | +6 % | -9 % | | 1.54 |

    (static rows against the reference.) Everywhere at 1.25e7 the twin is nearer its reference
    than the nearest other car overall (0.413 against 0.436), closer in five crashes of six,
    with no new fold or tear in the outline sheets; but its static torsion, bending and racking,
    which matched at the default, overshoot by a third to two and a half times, and its
    rebound at the 56 wall moves 31.4 to 29.8 % only. The crash rows came nearer because a
    stiffer body covers a difference that lies elsewhere, not because the fit is truer: not
    adopted. The front alone (faithful to the statics) moves the stack 10.1 to 9.9 kN/mm: a
    beam takes the lesser of its two ends' shares, and the stack's beams reach behind the axle.
  - So the twin's front is soft because its front nodes sit at half the reference's Σk/m with
    the same mass, and a budget cannot fix it without stiffening the rest. Open: whether the
    reference's front frame nodes carry fewer beams each (less sharing) or heavier nodes on
    the rails (the same mass on fewer load-path nodes), measured per node along the rails.
  - Where the two stacks give, per node and per spring (`KIT_NODE_TABLE=DIR`, new: every body
    node's place, mass, spring count and Σk/m; `KIT_AXIAL_ENERGY` at `KIT_AXIAL_DEPTH=0.8`). The
    reference's 0.8 m push stores 11.8 J (23.6 kN/mm), the twin's 5.0 (10.1). In the reference a
    third of it sits in three diagonals from the strut tower's top (0.66 m up, 0.58 m ahead of
    the front axle's line): to the cowl at the A-pillar's foot (0.44 J a side), down and back to
    the floor rail at the axle line (0.36 J, a 0.93 m brace) and to the outer apron (0.34 J).
    The twin has the cowl diagonal (0.32 J) and a node where the reference's floor-rail node is,
    but no spring from its tower down to it: its tower's load goes to the cowl and into the
    rail below it, and the rest of its push runs low along the sill (sill front to the arch,
    0.18 J a side). The reference's tower-to-floor brace is drawn across the wheel house, not a
    sheet's edge; the converted mid-size car has none and is as soft as the twin (9.7 kN/mm).
    The kit draws springs only from steel between nodes, so this brace is not one to add: the
    twin's front is soft where its reference has an authored brace, and that is a difference
    in how the reference was built, not missing steel. The twin also carries four 0.5-1 kg
    nodes at the sill's front end (0.9 m behind the nose) that the reference has none of; they
    cap their beams (a beam takes its lighter end's share) but carry 0.02 J of the push.
  - So rebound is not to be closed through the stack's stiffness. The lever left is the force
    still on the wall at the stop (538 kN against 340, and the mid-size car's 168 with the same
    stiffness as the twin): why the twin's front keeps its crush force to the stop.
- The second twin's seats hold its cabin up (2026-12-04). The twin's unloading after the 56 km/h
  wall's stop is slow and long (cabin pulse: about 40 ms and 190 mm of springback, against the
  node-beam reference's 20 ms and 100 mm and the mid-size car's 15 ms and 76 mm, at the same
  deceleration at the stop), a quarter of its own static stack's stiffness: stored energy on
  soft paths, not a stiff front. The kit makes each seat a block (`lumps.json` `blocks`): a
  12 kg box 0.48 by 0.72 by 0.74 m bonded to the floor at eight corners, 0.74 m apart along the
  car; the reference carries its seats' mass on its body nodes. Built with the two seats as
  riding mass instead (`rides`, the same mass at the same place; local `rpns`), with the
  control's skin counts given by hand (body +8, doors 6, hood 4: the fit keeps no count when
  no count passes C1 and both C9 rows, and without them C1 failed), and the control rebuilt
  from the same parameters with today's code (`rpcc`: the same summary hash as `rpts`, the
  same card): rebound falls into or below the range (56 wall 31 -> 10 %, 80 wall 17 -> 2 %),
  and the cabin folds: roof 320-380 mm at every frontal (references 1-203), doors 200-730 mm,
  pitch negative, 47 of 73. The outline at the 56 wall's stop shows the body jack-knifing at
  mid-floor, the floor folding down under the front seats and the rear half rising; the
  control shows the start of the same fold (a peaked roof at the B-pillar).
  - So the seat blocks have been the twin's floor braces: stiff boxes bonded at both ends
    across the floor, storing the floor's load (3.1 kJ at the stop, measured earlier) and
    handing it back as rebound, and holding the floor from folding. A seat on its rails is not
    in that load path, and the reference's floor carries the load without one. The twin's
    floor and sills under the front seats buckle under the frontal load its reference's carry;
    that, not the front stack, is what the rebound, roof and door rows point at.
  - Next, measured before any change: the floor and sill section and strength between the
    hinge pillar and the B-pillar, twin against reference (cuts at each 0.1 m, axial strength
    and bending about the car's width), and the seats' mounting as the seat rails' own
    stiffness (a block bonded through a rail's spring, not a rigid box at its corners).
- Correction to the three entries above (2026-12-04): every rebuild in them (the budget variants
  `nb*` and `nbf`, the control `rpcc`, the seat build `rpns` and `rpns8`) was reduced without
  the flags the second twin is built with (`FE_JOINED_CELLS=1 FE_DECLARED_FIRST=1
  FE_DECLARED_HOLD=1`; local `seat_ab.sh` sets them). Without them the reduction drops
  declared reference nodes past the body's count, among them the tunnel's front node at the
  firewall: the inner floor 1.1 m behind the axle then carried 52 kN (two 6 kN chords) where
  the twin as built carries 315 (the tunnel's chord 163 kN), the references 297-366. Each
  variant was judged against a control reduced the same way, so the budget's effect stands as
  measured on that reduction; the seat build's cabin fold does not: it was the missing tunnel.
  - Reduced as built (`sbk`, the control: 59 of 73, distance 0.386; `snr`, the seats as riding
    mass): rebound comes in at the 56 and 80 km/h walls (38 -> in, 27 -> in) and falls at both
    offsets (22 -> 19, 17 -> 12 %); no cabin fold (roof 1.5-13 mm); but the 32 km/h pole's crush
    goes to 122 mm (references at most 48) and its struck door to 194 mm (117), pitch turns
    negative in both offsets, the fastening count falls to 71 (the seats' bolts), 56 of 73, and
    the distance to the reference doubles (0.386 -> 0.666, worse in every crash). Not adopted:
    the seat blocks carry the cabin across the car in the pole and set the frontal pitch as
    well as storing the floor's load.
  - The second twin as built is already nearer its reference than the nearest other real car
    over all crashes (0.386 against 0.436) and per crash in both 80 km/h offsets; it fails the
    per-crash bar at the 56 wall (0.315 against 0.256), the 64 offset (0.338 / 0.278), the 32
    pole (0.696 / 0.373) and the 80 wall (0.291 / 0.264).
  - Floor plastic moment about the car's width (local `plane_moment.py`, lumps out), as built:
    417 kN·m 1.1 m behind the axle, the reference 572, the mid-size car 700.
- The second twin's bumper covers at its reference's own bolt places (2026-12-04): the
  places read from the reference (its cover nodes with beams to body, fender or hood, clustered
  at 0.2 m) into the lumps file's `covers`, with `cover_places: true`; the new lumps switch
  `covers_skip_far` (off) leaves out, and says, a place the twin's body does not reach within a
  bracket's 0.2 m instead of failing the build (8 front places, where the reference's body stands
  forward of the twin's). Reduced with the twin's flags.
  - Distance to the reference 0.386 -> 0.341; the per-crash bar (nearer than the nearest other
    real car) now met in 4 of 6 crashes (the 64 offset and the 80 wall join the two 80 offsets);
    still failed at the 56 wall (0.295 against 0.256) and the 32 pole (0.658 / 0.373).
    Fastenings 75, inside. 56 of 73 strict: the offset's crush rows go out, the crush measured
    at the cover's corner.
  - The outline sheets (old | new | reference, every crash) show the two twins alike: nothing
    new folds or tears, and the front cover still swings down and off at the 64 offset's peak
    where the reference's stays on. The places moved the shape a little, not the cover's
    hold; the cover's hold is the next finding (its clips' strength against the reference's).
- Measured on the second twin (2026-12-04, local builds `rpcr`, `rphi`; none adopted):
  - Its cover places bolted at the reference's own tie reach (`cover_reach` 0.45 m, no place
    left out): distance 0.347 against 0.341, nothing visible. The cover does not come off in the
    64 offset (no detached part in either car); both covers fold down under the barrier. Two tries
    on the cover; closed.
  - A hood inner carried from the first twin's measured hood (`tools/vehicle-kit/closure_inner.py`:
    the donor inner's cut-outs and depth below its outer by place across the hood; 0.65 mm,
    6.7 kg out of the outer's riding mass): 54 of 73, the 64 offset fails its per-crash bar
    (0.314 / 0.278). Not adopted.
  - The 32 pole's largest seam (297 mm; the reference's 52) is the struck front door's lower rear
    corner and the sill at the B-pillar foot (`CRASH_SEAM_TRACE`); the reference's corner bears on
    its B-pillar through a push-only stop, as the twin's does.
  - At 1.0-1.7 m behind the axle the twin's front door carries 4-10 kN along the car above 0.55 m,
    the reference's 68-88 (below 0.55 m 81-172 against 90-118): the door with no belt or sash, as
    found above (`rpbf`, `rpup`, `rpx3f`), each of which traded the frontal door rows.
- An outside review of this log (2026-12-04) concluded that the second twin's per-crash bar asks
  for its reference's authored beams (tower brace, stiff cover ties, door-to-tunnel struts, long
  ties), which the kit may not copy, and proposed for the owner: the first twin met; the second
  judged by no energy created, overall distance under the nearest car (met), and every row inside
  the five cars' range or on a written exemption list naming the authored beam or the wheel model;
  a second finite-element car of another body style as the next twin. Pending the owner.
- The first twin's drawn sheets (`drawn6`, all six crashes) reviewed: front and cabin deform as its
  reference's in every crash. The 80 km/h pole's roof "tears" into spikes and the 80 km/h offset's
  windscreen stands up off the body, yet no beam breaks in that crash (`broken_frac` 0 in both
  builds): the drawn skin's affine weights extrapolate under a metre of crush (bind.rs: no bound is
  proved for affine weights; `FE_BIND_CONVEX=1` proves one and was measured worse). A drawing
  finding, not steel.
- The first twin's drawn structure in the 80 km/h crashes (2026-12-04; `fe_bind_check --crash` with
  `FE_FILM_SCENARIO`, the same reduced car, 419 nodes and 3,019 beams, rebound four ways). With
  `GEN_VISUAL_BIW=1` (the sheets') the kit's steel pieces bend with their part's nodes: drawn
  stretch at the end, worst triangle 5.8 (a roof bow) in the 80 pole and 6.8 (the radiator
  support) in the 80 offset, 376 and 538 triangles past 3, while the collision skin stretches at
  most 1.44: the spikes are the bows' volume fit extrapolating, not steel. Without it the pieces
  ride one frame each and swing out of the wreck whole (rendered: bows through the roof, the floor
  pan 105 mm into the pole), clearly worse. `FE_BIND_CONVEX=1`: worst 87 and 34. Fitting each
  piece over its part's nodes within 0.3 or 0.5 m of its box (a local switch, removed): 5.4-5.9
  worst, 172-341 past 3 in the pole, the same elsewhere. With 0.2-0.5 m node spacing no binding
  tried draws the bows without spikes under a metre of crush; `GEN_VISUAL_BIW=1` stays the
  sheets' setting. The windscreen that stands up in the 80 offset does so in every binding (its
  ring-node glass fit): a separate finding.

### The first twin's windscreen in the 80 km/h offset is its opening bending (2026-12-04)

- The drawn windscreen is fitted over the eleven nodes round its opening (cowl, A-pillars, roof
  header; `glass` binding). `fe_bind_check --crash` with `FE_TRACE_NODES` (off: those nodes
  every 4 ms) traced them in the 80 km/h offset, and the best rigid motion was removed (a
  quaternion fit), leaving how far the opening itself bends. It bends up to 266 mm by 88 ms;
  the reference's own opening, traced the same way (its fourteen ring nodes), bends up to
  497 mm. Both laminated units break at 24 ms. The pane follows a frame that really bends,
  so the binding is not the fault, and the reference's pane has more to follow.
- The way it bends differs. Largest bending on each axis (across, up, along the car): twin
  240, 238, 186 mm; reference 242, 180, 483 mm. The reference's cowl and A-pillar tops go
  back towards the roof (the opening shortens); the twin's opening shortens less than half as
  much and lifts more: its roof-header corners move up and sideways against the cowl. That
  is the "stands up" in the films: a greenhouse that racks and lifts where the reference's
  crushes along the car. A finding about the twin's A-pillar and cowl load path, for the
  structure, not the drawing; nothing changed.

## Designs by recipe; the first twin's recipe on the other references (2026-12-04)

`tools/vehicle-kit/twin_recipe.py` makes a kit design from a reference in one run: the
reference reduced once (its node layout and groups), the base fit and each part fit with its
own switches in parallel, the merge, the lumps, the declared nodes, and the design frozen.
`recipes/midsize.json` holds the first twin's steps, recovered from the session's commands:
every intermediate file (seven part fits, the merge, the lumps, the declared nodes, the
reference's coarse car and groups) and the committed `kit_midsize.json` come out byte for byte,
31 s from nothing. A change to any fitting tool reruns every step. The recipe gives each step its
own switches and `env` to all of them (the classifier's switches are read by every step).

The same recipe, unchanged, on the three other sedan-size references stops in the kit's own
checks, each a classifier or catalog gap of the kind the first twin needed:
- one reference names its bumper covers by a spelling the classifier does not know (no front or
  rear cover fitted; `cover_places` then names a piece that does not exist); the 2001 model's
  part names follow another scheme throughout;
- a newer reference's hood stop (a 59 g rubber bumper on the body) was filed under the hood
  by its name and could not be reached from the body. `HOOD_STOPS=1` (part_classify, off) files
  stops as riding brackets. Past it, its front rails and radiator support are not welded by any
  chain to the cabin: the welds between the fitted front structure and the hinge pillar are
  missing on that car (next: which joins the reference has there, `twin_parts.py`);
- the smallest reference, like the first, has no cover fitted (spelling).
Next: a recipe per reference (`recipes/<class>.json`), each gap fixed in the classifier or the
catalog behind a switch, the midsize recipe rerun after each to prove it unchanged.

### The other references by recipe: what each needed (2026-12-04, later)

- The newer crossover reference builds with the first twin's recipe and three classifier
  switches (`recipes/crossover.json`): `HOOD_STOPS`, `FRAME_SPELLINGS` (its front side members
  are named "engine frame", filed as powertrain they left the rails welded to nothing; its
  subframe's lower rail named "subframe rail under" was a loose rail piece) and nothing else.
  Crashed on eight meshes (`twin_car.sh`): distance 0.281 against the nearest other car's 0.387,
  the per-crash bar met in all four frontal crashes and failed in both poles (32 km/h 0.612 /
  0.131: the struck door opens 2.8 widths more than the reference's; the pulse 15-25 ms late),
  43 of 60 rows inside the range, no energy created. The poles are its next finding.
- The smallest reference (`recipes/subcompact.json`): `COVER_SPELLINGS` (its covers are named
  "bumper plastic"), `MECH_PREFIX`, `LUMP_SNAP_MIXED`, and `covers_skip_far` (one cover place
  203 mm from the body, the reach 200, left out and reported). Its powertrain stands on two
  blocks (subframe and battery): the kit named both blocks' brackets `mount0..` and refused the
  duplicate; brackets are now numbered across all the blocks a block stands on (a block on one
  block, as every block of the first design, keeps its names).
- The 2001 reference stops at its radiator support: a plastic module (density 2.4 t/m3, E 1
  GPa), not steel, so the kit builds none; its radiator's own brackets (prefixed "MC") were
  filed as support and came out loose (`MECH_PREFIX`: they are the radiator's). With them gone
  the hood's latch has no steel within 150 mm (358 mm): the kit needs a non-steel structural
  part (a moulded carrier with its own material) before this car can be built faithfully.
- The crossover twin's sheets (drawn, all six crashes; local `out/kit/sheets/t2020`), by eye:
  the front crushes and the hood folds as the reference's in the walls and the offset, and the
  pole strikes the same station. Not like it: at rest its drawing is broken (the front cover's
  grille area torn, hood seams cracked, a grey slab drawn over the cowl, no red tail lamps),
  where the first twin's drawing was clean: the drawing is this car's first finding, before
  any crash change. In the 56 km/h wall the reference's front doors swing ajar and the twin's
  stay shut, its roof creases across where the reference's does not.
- The subcompact twin (`recipes/subcompact.json`, eight meshes): distance 0.527 to a fresh run
  of its reference (the stored runs reproduce: 0.100 between them), the bar failed on every
  crash, 41 of 60 rows inside; doors and roof deform 2-3 widths more. Its steel matches its
  reference part by part (cabin 142.4 against 140.6 kg; every cabin part's mass, extent and
  section force inside the bars), yet across the cabin's front its reduced car carries less
  (cut 0.6 m behind the axle 854 against 1215 kN, 0.8 m 1135 against 1574): at the sill's mid
  height (0.3 m) half the reference's. The reference's sill-top nodes are declared at their
  places (0 mm on the twin's sheets, held in the summary at 0.32 m), and the reduction lays
  them 9 cm off (0.63, 0.24) in every layout, with `FE_DECLARED_FIRST`, `FE_DECLARED_HOLD` and
  `FE_JOINED_CELLS` alike: the seed lands on the member's candidate site, not where it was
  declared. Next: which candidate sites the closed sill member offers there (`seed_takes`).

### The kit car's paint on the page; declared nodes held; seat bases as body (2026-12-04)

- Drawing: every painted panel of a kit car was wound inward (the roof's 1,670 triangles, all),
  and a page draws one side of a sheet, so the paint was culled and the cars showed their bare
  inner sheets, dark grey, with colour only on the few pieces wound out (lamps, edges). Blender
  draws both sides, so the stills never showed it. `fe_summary_asm::write_visual` now winds each
  painted panel away from the car's middle (`KIT_PAINT_OUTWARD=0` draws them as wound): roof,
  hood and doors 100 % out, body sides 96 % (the rest flanges into openings). Drawing only: the
  summary's physics files and every JBeam of the shipped twin byte for byte the same.
- The crossover's broken drawing at rest was the 5 cm physics grid (the recipes did not ask for
  the 8 mm drawn grid) and the steering block's mass box (rack to wheel, 7 cm through the hood).
  `twin_recipe.py` `fit_env` gives drawing-only switches to the fits (`FIT_DRAW_CELL=0.008` on the
  crossover and subcompact recipes; fit, lumps and design otherwise identical); `KIT_HIDE_BLOCKS=1`
  (off) draws no block. At rest the hood, fenders and sides are now whole with thin shut lines;
  the lower front cover is still ragged at the grille and fog-lamp openings.
  The mid-size recipe now asks for it too (2026-12-05): the model and the sheets' reduced car
  byte for byte the control's; at rest the panels are smoother with thin shut lines, while the
  crash frames look the same (hood and fender edges still flecked, the wheels drawn as discs).
- The subcompact's sill-top nodes: placement put them 7 mm from their declared places; the snap
  onto the twin's own paint (`skin_snap`, up to 10 cm) then moved them 9 cm down onto its rocker.
  `FE_DECLARED_STAY=1` (off) holds a declared node as a mount's node is held: distance 0.600 ->
  0.505, 40 -> 44 rows in range, the 80 km/h wall passes. With the declared nodes also first
  (`FE_DECLARED_FIRST`) it is worse (0.592). On the crossover it changes nothing (0.281 -> 0.288).
- Seats: a cut along the crossover's cabin floor (plane 0.3 m from centre, 0.8-2.2 m behind the
  axle) carried 576 kN in the reference at 0.3-0.6 m height and nothing in the twin. The
  reference's reduction makes its seat bases body (rails, rods, feet, lower frames: 100 parts
  on the crossover, 75 on the subcompact; nodes on the inner rails at x 0.17), the kit made them
  riding mass. `part_classify` `SEAT_BODY_GROUPS=PATH` (the reference's reduction groups; a
  recipe writes `{groups}`) makes a seat part in the reference's body, under 0.8 m, the twin's
  `seat_frame` body part; a piece of it that touches nothing is welded within a bracket's length;
  `fit_points` declares reference nodes on it. Crossover (adopted in its recipe): distance 0.281
  -> 0.214, the bar on 5 of 6 crashes (only the 32 km/h pole fails: 0.232 against the nearest
  other car's 0.131), 47 of 60 rows in range, ISO mean 0.75 (twin above the best other car on 4
  of 6), no energy created. Subcompact (with `FE_DECLARED_STAY`): 0.505 -> 0.492, 44 of 60.
- What is left on the crossover's 32 km/h pole: the struck door's opening change (48 against
  21 mm) and the cabin's narrowing (161 against 79 mm). Its roof and pillar steel matches part by
  part, but along the car its roof rails carry less at the front and rear (cut 1.0 m behind the
  axle 533 against 769 kN, 1.8 m 140 against 258): the reference's rail nodes are skin nodes
  (`bs`), which the twin does not declare (declaring them tore the first twin's roof).
- What is left on the subcompact: its right door opens 2.2-2.5 widths more in the frontal
  crashes. In front of the cabin its nodes now stand within 1 cm of the reference's, and its
  beams join the same pairs, but each is weaker (floor rail chord 32 against 63 kN, floor to
  sill top 0 against 22, and the reference's two 72 kN diagonals across the tunnel are missing).
  A chord's strength is the cut's steel (`strength.rs`: a closed cell by Abramowicz-Jones, an
  open channel or panel by Winter): next, whether the twin's fitted sheets close into the
  reference's cells there (`steel_cut.py`, `crash_trace.py`).

### The subcompact's right door: flow stress, the exhaust, the A-pillar cell, the front (2026-12-04)

- Floor rail behind the toe pan: the reference's rail box reads 260-292 kN at the cut, the
  twin's 107. The reference's rail is two stacked sheets (2.0 and 2.3 mm) whose own curves flow
  at 510-523 MPa; the twin spread the part's mass over its fitted outline (1.38 mm behind 0.73 m)
  and took the nearest named grade by yield (flow 395 MPa). `FIT_FLOW=1` (off; `fit.py`,
  `fitted::material_flow`) records each part's mass-weighted flow stress and builds it with
  that when no named grade is within 5 %: distance 0.492 -> 0.524, the door unchanged; on the
  crossover 0.214 -> 0.225 (its 32 km/h pole better, 0.232 -> 0.188, the 80 km/h pole now
  failing). Not adopted on either.
- Left against right: the twin is lopsided in the full wall (right door 335 mm against the
  reference's 117, left 210 where the reference's are near equal), yet its steel matches the
  reference part by part on each side, but for the exhaust (10.6 kg the reference's reduction
  makes body). `EXHAUST_BODY=1` with the exhaust fitted: 0.509, the door unchanged. Not adopted.
- The named cause: 0.35 m behind the axle the twin's right A-pillar reinforcement reads as one
  closed cell of 480 kN, shared 77 kN each into six chords from the hinge pillar into the apron;
  the reference's pillar reads as strips (about 300 kN). That side totals 649 kN at the cut
  against 254. The pillar's sheets are open in the reference; the kit swept them closed.
  `FIT_OPEN_AT=1` (the fits open a member's run at its gaps) failed the build twice, fixed in
  the kit: a run opened round all but one point keeps its outline swept open (`member`), and
  seat-frame pieces welded only to each other get their bracket welds as one group
  (`seat_groups`). Subcompact: distance 0.492 -> 0.431, 44 -> 46 of 60 rows in range, the 32 km/h
  pole 0.467 -> 0.215, the full wall's door gap 2.35 -> 1.83; the 64 km/h offset worse (0.600 ->
  0.685, side crush 388 against 117 mm). Still failing every crash but the 80 km/h wall.
- Ahead of the axle (the offset crashes crush about half the reference's: 176-207 against 410
  mm at 64 km/h): in the rail band (0.45-0.8 m high) the twin carries 1.6-2.4 times the
  reference's (556 against 318 kN 0.1 m ahead), high and outboard through the strut tower,
  apron and fender skin chords (15-28 kN each), where the reference's runs low and inboard
  through its rails (20-36 kN); the twin's engine-mount bracket boxes are 720 mm² against the
  reference's 213. Five tries; stepped back, recorded as the front's finding.
- Drawing: every subcompact twin so far had no rear door outer (no skin drawn, no
  `door_rear_outer` for the door lines). `FIT_MIRROR` pairs a left sheet with its right mirror by
  boxes and mass, and a door's outer and inner sheets share one box to a few millimetres: the
  left outer paired with the right inner, the left inner with the right outer, and both pairs were
  classed the inner. `MIRROR_CENTROID=1` (off; `kit_geom.py`) also asks the centroids to mirror
  (3 cm each axis): on the subcompact only the two false door pairs go (each side keeps its named
  outer, a skin at 0.79 m from the centre line, its inner at 0.71); on the other three references
  nothing changes. (A first try, giving a crossed pair the outer when it lay outboard, labelled the
  right inner as outer: the pairs were never crossed, only mispaired.)
- Adopted in `recipes/subcompact.json` (seat bases as body, `FIT_OPEN_AT`, `MIRROR_CENTROID`; the
  crash with `FE_DECLARED_STAY=1`): distance 0.492 -> 0.407 (0.527 at the start of the day), the
  bar on the 56 and 80 km/h walls, 44 of 60 rows in range, no energy created; the rear doors are
  skinned. Pictures beside the reference: the side and rear now read as the car; still unlike
  it, the right front door ends hanging open off a buckled A-pillar in the full wall (the
  reference's stays shut), the roof creases across its bows in every crash (the reference's stays
  smooth), and the front crushes about half as far in the offset. Those three are next.
- The crossover with `FIT_OPEN_AT` (adopted in `recipes/crossover.json`): distance 0.214 -> 0.167,
  the bar on 5 of 6 crashes (the 32 km/h pole 0.232 -> 0.150 against the nearest other car's
  0.131), 49 of 60 rows in range: the range check passes for the first time (the best reference
  against the others: 48). ISO mean 0.74, the twin above the best other car on 4 of 6; no energy
  created. Pictures: the A-pillar no longer flicks a strip above the roofline in the full wall,
  the roof tears less at the pole; still unlike the reference, its front doors stay shut where the
  reference's swing ajar, and the roof creases across in the full wall.
- The subcompact's right front door, named: the door gauge's ends (the upper hinge on the A-pillar
  at the cowl, the latch on the B-pillar) closed 300 mm and kept closing to 100 ms, where the
  reference's closed 137 and sprang back. In the rear cabin's frame the door ring itself held on
  both cars (no cut between hinge and latch shortened more than 20 mm); the twin's floor and sill
  ahead of the door's middle (0.33 m high, 0.8-0.95 m behind the cowl) sank 140-220 mm and went
  back 160-240, the reference's 30-80 and came back. There the reference's floor node carries a
  138 kN support from its front subframe, a deformable part of its own bolted to the body (its
  reduction's `subframe_F`, 200 kN across the cut ahead of the hinge); the kit's subframe was a
  rigid block on mounts (26 kN). `SUBFRAME_PART=1` (off; `fit.py`, `fit_lumps.py`) fits it as its
  own steel, a bolted part (`fitted::role`). Subcompact (adopted in its recipe): distance 0.407 ->
  0.393, the full walls 0.425 -> 0.268 (56) and 0.339 -> 0.208 (80), the right door off the 56
  wall's worst rows; the 80 km/h offset worse (0.479 -> 0.655), 42 of 60 rows in range (44). In
  the pictures its right front door now stays shut in the full wall, as the reference's does,
  and the roof creases less there; the offset and the pole look as before.
- `SUBFRAME_PART` on the crossover: 0.167 -> 0.166, the 32 km/h pole worse (0.150 -> 0.287), 46 of
  60 rows in range (49), ISO mean 0.70 (0.74). Not adopted: the crossover's reference reduces its
  front subframe to a rigid lump (its support frame, 13 nodes), the subcompact's to a part of its
  own (`subframe_F`, 13 nodes, 120 beams). A twin follows its reference's reduction: a block where
  the reference's is a lump, a bolted part where it is a part.
- Bumper-cover parts follow the cover (`cover_parts_follow`, a lumps setting; adopted in the
  crossover's recipe). A cover piece split into parts got a box over its bounds; on a curved
  cover the box's front corners stand up to 85 mm ahead of the cover, so the collision skin sat
  ahead of the paint and in the side pole the corner swung forward as the car bent round the pole
  (it set the car's length, which grew 44 mm). Each part is now a row of 40 mm slabs, each trimmed
  to the cover's own depth there. Crossover: distance 0.167 -> 0.137, 50 of 60 rows in range (49),
  ISO mean 0.76 (0.74), no energy created; the pictures match the previous build in every view,
  one roof-rail trim strip no longer flicks in the full wall.
- The 32 km/h pole still fails (0.158 against 0.131) on one row: length crush 2 mm against 48.
  The twin's foremost and rearmost points are bumper-cover corners whose distance grows while the
  body between them shortens 34 mm (4356 -> 4322 mm): the covers' corners swing out as the car
  bends round the pole (front 278 mm across against 183) and it twists more (front up 93 mm
  against 16 or less). The reference's ends are its covers' centres. The cause to trace next is
  the bend and twist, not the covers.
- Why the crossover twin twists in the 32 km/h pole (2026-12-04). In the rear cabin's frame at
  160 ms its whole front half is rolled: the far side up 55-105 mm from the front to 2.4 m behind
  it, back to near 0 by 2.7 m, just behind the pole; the reference's far side stays within 28 mm.
  The front's mass is not the cause (ahead of the pole 858 kg against 874, the engine 458 against
  457). Static torsion between the axles (`kit_stiffness`) is: 5.28 kN m/deg against 7.45, 29 %
  soft, past rung 5's 15 % (bending 1396 against 1561, racking 1810 against 1948, inside).
  `KIT_TORSION_ENERGY=DIR` (new, beside `KIT_AXIAL_ENERGY`) writes each spring's energy in the
  torsion case. The twin's 0.48 J extra under the same couple sits at mid-height over the front
  axle (243 mJ against 128), in the upper cabin at mid-wheelbase (167 against 68), mid-height at
  the rear (177 against 110) and ahead of mid-wheelbase (68 against 14). In the upper cabin it is
  the roof's in-plane shear: the twin's roof diagonals from its centre run to nodes 0.23 m out
  (23 and 21 mJ), the reference's to nodes 0.5 m out (7 and 6); the twin's roof has no node
  between 0.23 m and its rails at 0.6 m. Next: why the reduction places the twin's roof nodes
  there (the fitted roof panel's own seams or bows), then the front towers at mid-height.
  - Measured further (same day). The roof's steel matches its reference part for part (panel,
    rails, headers, bows, C-pillar in `twin_parts.py`), and the twin's roof has more nodes than
    the reference's (24 against 19), so the roof's node count is not the cause. The crossover
    twin has been 4.5-5.5 kN m/deg in every build since its first (`t2020` 4.82): no recipe
    change lost it. The other twins are close to their references: mid-size 6.61 against 6.91
    (-4 %), subcompact 4.09 against 4.52 (-10 %). Roll per station under the torsion couple
    (each case's `_nodes.txt`, new) shows the crossover twin's extra twist spread along the
    whole cabin, 20-35 % more in every 0.3 m from the rear axle to the front towers, not at one
    joint. So it is the cabin's shear panels as reduced, not one part: next, the reduced
    diagonals' stiffness per panel (floor, roof, sides) against the reference's, panel by panel.
    The rig's front-centre hold falls 375 mm off the centre line on this twin (no body node
    there); a hold off the centre can only make it read stiffer, so the 29 % stands.
  - Under the 2 kHz budget a body beam's spring is set by its nodes' mass, not its steel (body
    beams 0.8-1.2 MN/m on both cars), so static torsion is the node layout's. The crossover twin
    carries more spring in its body than its reference (1651 MN/m against 1234; 192 nodes
    against 161, 769 kg against 622 with the seat bases as body) and is still softer. Its extra
    nodes are the skin fit's (`FE_SKIN_FIT`: 28 surface nodes past the count, the reference 4).
    Bound by reducing it with the reference's share (`FE_BODY_SKIN_EXTRA=4`, 169 body nodes):
    torsion 5.46 (12: 5.66), against 5.28 as built and 7.45. The node count is a small part.
    Left: where the nodes sit. The reduction finds its body's creases on 8.7 m of the twin's
    panels against 15.9 m on the reference's (`budget.parts[].crease_m`): the fitted panels
    have about half the character lines and flanges, so fewer nodes land on the sections'
    corners. Next: the crease lines per part, twin against reference, and whether the fit's
    panel grid drops them.
  - The crease lead is not one: `crease_m` counts the outer skin's character lines to size the
    skin's node count, it does not place structure nodes. Bounds by doubling one region's body
    springs on each car (kN m/deg; twin from 5.28, reference from 7.45): floor 5.46 / 8.01, sides
    5.35 / 7.47, roof 5.71 / 7.88, belt to roof 5.37 / 7.71, front 5.63 / 8.16, rear 5.81 / 8.15;
    the beams crossing between height bands 7.12 / 9.44 (floor to belt 5.95 / 8.36, belt to upper
    5.77 / 7.84, upper to roof 5.63 / 7.86, two bands or more 5.45 / 7.71); every body spring
    8.86 / 12.02. Each region gains the two cars about alike; the twin's floor gains less (3 %
    against 8 %) and its belt-line links more (9 % against 5 %). No region, joint or band holds
    the deficit: it is spread over the whole body's node layout (the reduction's placement on
    the fitted panels). Stepped back here: the next measure is the reduced body's cross-section
    rings station by station (the closed loops of beams around the cabin and their depth), and
    whether the 32 km/h pole's failing row follows the torsion at all, before any change.
- The 32 km/h pole's failing row does not follow the torsion: crashed with every body spring
  doubled (torsion 8.86, past the reference's 7.45; a bound, past the 2 kHz budget) the length
  crush is 1.5 mm (1.9 as built; the reference's 48). It is the ends: the robust length is end to
  end over the heaviest part, covers included, and the twin's ends are its covers' corners. Its
  front corner node (`bpfs1l`, 0.40 m out at the bumper's height) stands 30 mm ahead of its
  drawn cover there. Cutting the followed slabs into 40 mm rows up the car as well (each row
  stopped at the cover in it; tried, removed): the node did not move (still 9 mm short of the
  end), distance 0.137 -> 0.170, 46 of 60 rows in range (fails), the crush row unchanged. So the
  slabs do not place that node. Two tries on this row (the slabs across, then up): stepped
  back. Measured on the way: the reference's body alone lengthens in this crash (4257 -> 4279
  mm at 60 ms) and its 48 mm is its covers' centres trailing as the ends turn; the twin's body
  shortens 34 mm and its covers' corners lead. Next: which of the reduction's rules places the
  cover's skin nodes (`bpfs*`: skin samples of the group's union, the bumper bolts' hard
  points), measured on this node, before any change.
- What left the crossover's front corner node ahead of the paint (2026-12-05). Reading the
  neutral summary (four floats a node: x, y, z and one more; an earlier reading at three was
  wrong, and the "drawn cover at 0.927" above came from it): the twin's drawn front cover
  matches its reference's within a few mm at 0.4 and 0.5 m out (33-55 mm behind the nose
  against 33-53; 72-84 against 73-79). What stood ahead was cover part 9 (the foam absorber's
  box, x +-0.47 m): its outer slabs kept the box's full depth (0.957) where the cover is at
  0.928-0.892, because each slab chose which face meets the cover by the cover's mean depth
  against the box's middle, and where the cover curves back through the box at its end the test
  flipped and trimmed the back face. `cover_parts_follow_side` (lumps key, off) decides the side
  once for the whole part. With it the corner nodes sit 75 mm behind the nose at 0.4-0.5 m out
  (reference 30 and 112; before, 9). Crossover: distance 0.191 (0.137 without it), 50 of 60 rows
  in range, the 32 pole 0.157, its crush row 2.2 mm. Pictures (56 wall, 64 offset, 32 pole beside
  the adopted build): the same in every view, the grey cover pieces still drawn at the front.
  Not adopted: no visible gain and the numbers worse. Third try on
  the pole's crush row: the row is not set by the front corners either. Stopped on this row.

### The subcompact's 64 km/h offset: the front bumper beam's fastening (2026-12-05)

- The twin's front crushes as far as its reference's by its centre of mass (852 mm against 870)
  with the same plastic work (110.4 kJ against 111.0). The failing rows are the length crush
  (196 mm against 410), the struck-side crush (334 against 117), the far door (86 against 30),
  the seams (166 against 75) and the fastenings opened (0 against 3). The reference breaks 11 % of
  its front-lower-left beams; the twin none. The length gauge counts only nodes still in the
  heaviest unbroken part, so the reference's front that tears off stops counting.
- Elastically the twin's front is softer, not stronger (`kit_stiffness` axial 7068 N/mm against
  10897): the difference is what breaks. Body beams are unbreakable on both cars; what breaks
  is the fastening. The reference's front bumper beam is held by 8 bolt groups (four a side,
  24-33 kN), which open one by one; the twin's by 2 (one a side, 42 kN).
- In the twin's summary the beam is joined on the right to three crash-box pieces and on the
  left to one: the fitter split the right crash box into five pieces and the left into two
  (from the reference's own parts: a cap and a cap bracket on one side, one cap on the other),
  and a join is made per part pair. The reference joins its beam to a bracket and a frame cap
  on each side. Next: how the reduction turns joins into bolt groups (why six joins give two
  groups), and the joins' count against the reference's per side (rule: the connection
  census), before any change.
- What the bolt groups hold differs, not only how many. The reference's front bumper beam group
  is 17 parts and 21 kg: the beam, the radiator support's frame (its uprights, tie bar and lower
  member), the plastic brackets and what rides on them (the radiator, the lamps). They are welded
  to each other and bolted to the body, so the reduction makes them one bolted group, and its
  eight bolt sites are what opens in the offset. The twin's group is the beam alone (5 kg): its
  radiator support is welded to the crash boxes and the rails (`weld_touching` welds every two
  body pieces that touch), so the classifier files it, the crash boxes and the beam's end
  brackets as body ("a welded group joined to the body: part of it").
- `bolted_assembly` (a fit parameter, off; a list of catalog parts) makes the listed parts one
  module: their pieces are bolted pieces, welded to each other where they touch and bolted to
  the body, and they hold closures as body does (the hood's latch is on the radiator support).
  Tried on the subcompact with the beam, the crash boxes and the radiator support.
- Measured on the subcompact (both cars built and scored on one pinned build): the control
  (today's build of last night's design) 0.514, with the module 0.392. The 64 km/h offset passes
  (0.749 -> 0.401 against the nearest other car's 0.448): length crush 195 -> 402 mm (reference
  410), fastenings opened 0 -> 2 (3), struck-side crush 319 -> 198 mm (117), seams p90 178 -> 49
  mm (75). The 80 km/h offset 0.812 -> 0.446 (bar 0.347), the 80 km/h wall 0.252 -> 0.153, the
  56 km/h wall 0.345 -> 0.438 (still passing), the poles unchanged (0.463 -> 0.473, 0.461 ->
  0.444). The module's beam group weighs 24.6 kg (the reference's 21). The skin fit chose 12
  body skin nodes for it against 4 for the control. Not adopted until the pictures are seen.
- Last night's score of the same design (0.393, poles 0.257 and 0.286) does not reproduce:
  the summary is the same (same hash, same counts), but today's reduction of it places the
  body's nodes otherwise (CG error 28 mm against 19, 227 skin triangles against 198), and
  repeats exactly. The kit's default path has not changed since; the reduction ran then from
  a target directory another worktree's session also builds into, so that run's binary is not
  known. Scores are now run from binaries copied right after their build
  (`out/kit/bin_pinned`, `CARGO_TARGET_DIR` pointed there for the run), and an A/B is judged
  only against a control rebuilt on the same binary.
- Pictures (control, module, reference; offsets at 64 and 80, pole 32, wall 56): in the offsets
  the control's struck corner leaves its bumper cover's end and loose pieces standing ahead of
  the car, where the module's front folds back as one piece as the reference's does. The pole
  looks the same on both (both crease the struck side's fender and hood front, where the
  reference's front stays clean and its doors cave: a finding of its own). At the 56 km/h wall
  the module's front tears into more loose shards and its roof shows more crease lines than the
  control's (the reference's roof stays clean): the wall row's 0.345 -> 0.438 is seen. Adopted in
  the subcompact's recipe (the reference's own construction; both offsets better in numbers and
  pictures); the wall's shredding is the next finding.

### The subcompact's pole: the front seats carry the cabin across (2026-12-05)

- In the 32 km/h pole the twin's roof gauge grew 289 mm (reference 9): over the cabin's middle
  its roof rose 189 mm above its floor (15), because its floor's centre fell 224 mm (31) while
  the struck door was driven in about 390 mm (110). The belt line closed about as much in both.
- The roof is not the cause: across the roof, rails, headers and bows match their reference's
  part by part, and the beams crossing the roof carry as much. The tunnel is not either (the
  beams across the car's centre line low in the cabin: 417 kN against 427).
- `crash_trace.py` gained `x=` cuts (a plane along the car, crossings between `--span` along
  it): what carries a side impact across the cabin. At x = 0.5 m the reference carries a third
  of its 537 kN through its front seats (`lump_seat…`: the base and floor brackets, welded into
  one compact heavy group, a lump, and the cushion on them), from the floor to 1.2 m up; the
  twin's seats only ride as mass on the floor, so nothing stands between its door and its
  tunnel above the floor.
- `fit_lumps.py` `SEAT_LUMPS=1` (off unless set; needs the reference's groups): the seat parts
  the reference's own reduction holds in a lump become a block of the twin's, one per measured
  lump, its mounts on the twin's body points nearest the lump's own joins (snapped: the seat's
  brackets the reduction counts as body are too small for the twin's fit to build). The rest of
  the seat still rides. Not the rigid seat of lessons 30.10 (one tall block on 29 mounts up to
  the pillar): each keeps the measured lump's own box and joins.
- Measured (pinned build, with the bolted front module): distance 0.392 -> 0.266, under the
  bar (0.387) for the first time on this twin; per crash S11-56 0.438 -> 0.195, S01-64 0.401
  -> 0.379, S13-32 0.473 -> 0.245 (bar 0.131), S11-80 0.153 -> 0.225, S01-80 0.446 -> 0.372
  (0.347), S13-80 0.444 -> 0.179 (0.160). Pole 32: roof 289 -> 14 mm (9), cabin width 214 ->
  26 (62), side crush 456 -> 292 (337). No energy created. The cabin pulse's ISO rating fell
  (mean R 0.53 -> 0.46): a finding of its own.
- Pictures (pole 32, wall 56, offset 64, beside the module-only car): the pole's roof is clean
  (no shards standing up, no dome); the struck fender and hood front still crease where the
  reference's stay clean. Wall and offset look as before; the driver's door stands open in the
  front-low views in both cars (its door rows improved: wall 56 251 -> 152 mm, reference 140).
- The cost: the frontal pulse. Peak deceleration rose (wall 56 35 -> 47 g, reference 35; wall
  80 60 -> 76, 50; offset 64 39 -> 49, 32) and the length crush shortened (wall 56 736 -> 645
  mm, 680). The seat blocks are mounted where their measured lumps are joined (snapped up to
  200 mm to the twin's body) and on each other: the two cushion lumps are bolted together at
  eight places, as the reference's reduction groups them, one rigid seat bridge across the
  cabin. Adopted in the subcompact's recipe (the reference's own construction; distance 0.392
  -> 0.266); the frontal pulse is the next finding.
- On the crossover (its control rebuilt on the same pinned build: 0.137) `SEAT_LUMPS` is worse:
  0.203; pole 32 0.158 -> 0.268 (roof 85 -> 48 mm, reference 15; cabin width 136 -> 74, 79; but
  the driver's door 40 -> 67, 21), offset 80 0.150 -> 0.304, range 50 -> 45 of 60. Its seats'
  rails are body in its reference and its twin (`SEAT_BODY_GROUPS`) already; the lumps add three
  blocks of 19-86 kg on them. Not adopted there: the switch is the subcompact's.

### The subcompact's frontal pulse: the front module's ties to the body (2026-12-05)

- The cabin pulse at the 56 km/h wall, every 5 ms: the reference peaks early (31-41 g at 15-25
  ms, its front module and rails taking the wall) and then holds 20-24 g to 80 ms. The twin,
  with or without the seat lumps, carries 9-19 g for its first 30 ms and then too much late
  (33 g at 55-75 ms; 40-43 g at 45-65 ms with the seats) and stops sooner.
- Along the car (`plane_strength.py`) the twin is weak at its front tip and strong behind it:
  0.6 and 0.45 m ahead of the front axle 478 and 858 kN (reference 753 and 1236); 0.3 to 0 m
  2259 to 3430 (1487 to 2208), there its engine block (1104 kN against 762), battery block (354
  against 114) and hub links (646 a side against 137).
- At the tip nearly all of it is the bolted front module (`bumper_beam_F`), 393 kN against 639.
  Its steel matches part by part (beam, crash boxes, rails, radiator support: mass, yield and
  section force within 10 %), and both reduce it alike (13 nodes against 14, 52 beams against
  51, the strongest beams alike). The difference is the ties from the module's front corner
  nodes back to the body: 14 beams, 257 kN, against 24 beams, 453 kN.
- Those ties follow the fastening: the twin's module is bolted at 17 points to 4 body pieces
  (front rails, upper rails: `weld_touching` bolts what touches, at most 4 a pair); the
  reference's at 27 points to 14 body parts. Next: the module's bolts by the reference's own
  fastening (which body parts, how many places), not by what happens to touch.
- Tried: the module's pieces bolted to the body pieces within a bracket's length
  (`assembly_brackets`): 29 bolt points (reference 27), still on the same 4 pieces. The front
  tip's strength did not move (472 and 863 kN at 0.6 and 0.45 m) nor the early pulse: the
  reduction clusters a group's bolts into at most 8 sites whatever their count. Distance 0.266
  -> 0.252, mixed per crash (wall 56 worse, offsets better): noise-sized. Removed.
- What sets the ties: the body nodes near the module. The reference ties its rail-tip node to 12
  body nodes, the twin to 7; ahead of that station the reference has 16 body nodes, the twin 10.
  Seven of the 8 reference body nodes `fit_points.py` could not declare on the twin (no twin steel
  within 50 mm) are in the front bay, on parts the reference's reduction makes body and the twin
  builds otherwise: the battery tray and its brackets (welded in: body; the twin's are part of its
  14 kg battery block, mounted at points snapped up to 208 mm, which carries 354 kN across the bay
  against the reference battery's 114), a hood bracket and a fender bracket. Next: the battery
  tray built as body steel where the reference's is.
- Tried: the battery tray and its brackets as body (`BATTERY_TRAY=1` and `--part battery_tray`,
  median fit 3.6 mm): four of the eight unreachable reference nodes land on it (4 out of reach,
  was 8). The tip's ties did not change (the rail-tip node still ties to 6 body nodes) and the tip
  got weaker (454 and 746 kN at 0.6 and 0.45 m, from 504 and 884). Distance 0.266 -> 0.267, the
  80 km/h offset passes (0.372 -> 0.239), both walls worse (56: 0.195 -> 0.265; 80: 0.225 ->
  0.301), ISO R 0.46 -> 0.50. Pictures: at the 56 km/h wall its front tears into more loose
  shards than without the tray (the reference's panels stay whole). Not adopted (second try on
  this finding).
- Measured instead (the two-tries rule). The steel crossing the plane 0.6 m ahead of the axle
  is the same on both summaries (1659 kN of section against 1746, the same parts: radiator frame
  bottom, beam, rail tips, hood); the reduced cars carry 602 against 844 kN there, most of the
  gap at the rails' height (0.5 m: 270 against 651 kN). The cause is where the module ends.
  The reference's own reduction groups the beam, its brackets and the radiator frame as the
  bolted module, and its rail tips (the lower outer rails, the frame front pieces, their
  connectors and plates) as body: the module is welded to them (spot welds 15 and 13 points on the
  lower rail connectors, seam welds on the radiator brackets and inner rails; 102 points on 23
  parts). The twin's `crash_box` pieces are fitted on those rail tips (0.44-0.48 m off centre at
  that plane, where the reference's are), and the recipe put them in the bolted module.
- The module without the crash boxes (`bolted_assembly`: the beam and the radiator support;
  the crash boxes welded body, as the reference's reduction makes its rail tips), local build
  `t2010cb` against `t2010sl` on one pinned build: the front tip 873 and 1107 kN at 0.6 and 0.45
  m (reference 753 and 1236; was 504 and 884). The 56 km/h wall's peak 37.6 g (34.8; was 46.6),
  its pulse in phase (ISO shift 1 ms, was 18; R 0.50 -> 0.65), the right door 151 mm (117; was
  186), fastenings opened 4 (4). ISO R mean 0.46 -> 0.53; S11-56 0.195 -> 0.146, S01-64 0.379 ->
  0.334, S11-80 0.225 -> 0.276, S01-80 0.372 -> 0.480; distance 0.266 -> 0.276; range 43 -> 44 of
  60; energy created none. Pictures: the 56 km/h wall's front folds back as one piece with fewer
  loose shards; the 64 offset the same; at the 80 km/h offset the twin turns about 25 degrees off
  the barrier against the control's 45 and the reference's 90, and tears its struck fender into
  a flap (pitch 5.5 deg against 7.3; reference 11.5). Adopted in the subcompact recipe (the
  reference's construction; the frontal pulse found). Next: the 80 km/h offset's turn.

### The subcompact's side poles: the seat blocks' mounts (2026-12-05)

- Both poles were stiffer than the reference's (80 km/h: 61 g against 35, side crush 722 mm
  against 974; 32 km/h: 25 g against 21). Across the cabin (`cut_strength.py --across 0.4,2.2`;
  the span is jbeam y, positive behind the front axle) the body's own beams match (628 against
  632 kN at 0.55 m off centre); the extra is in the seat blocks' links: body to the foam-bottom
  block 17 beams, 363 kN, where the reference has one (12 kN); body to the floor brackets 938
  against 422 kN.
- Cause: the reduction's groups list the seat cover's massless null shell in both front seats'
  lumps. `fit_lumps.py` counted it as each seat's own, so both seats were mounted through its
  joins (tied to the rear seat's bars and foam and to both headrests): the same eight mounts on
  both, snapped up to 495 mm onto the B-pillars, and the right seat's block took the shell's box,
  the cabin's whole width.
- `SEAT_OWN=1` (fit_lumps, off unless set): a part the groups list in more than one lump is
  neither's: it rides, and no block is mounted through it. Local build `t2010so` against
  `t2010cb` on one pinned build: both seat blocks now mirror each other (45.3 kg, the seat's own
  side). Distance 0.276 -> 0.168; five of six crashes under their bars (S01-80 0.480 -> 0.177,
  S13-80 0.191 -> 0.135; S13-32 0.229 -> 0.173 still over 0.131); ISO R mean 0.53 -> 0.59, above
  the best other car on three crashes; the 80 km/h pole 61 -> 48 g (35); range 44 -> 41 of 60;
  energy created none. The 32 km/h pole's roof gauge 10 -> 43 mm (9). Pictures: the 80 km/h pole
  wraps the car round the pole in the reference's V; the 32 km/h pole as before (more crease lines
  on the roof at 60 ms; the struck fender still creases where the reference's stays clean); the
  80 km/h offset still turns less than the reference and tears its fender. Adopted in the
  subcompact recipe.
- Tried and removed on the way: leaving out a seat's mounts on its seat back's frame (the
  mount clusters held the shared shell's joins, so it removed the wrong ones) and on parts
  fastened only to the seat (the seat rails are welded to the seat alone and are real floor
  mounts). The seat back's upper frame and headrest tube are body in the reference, spot-welded
  to the seat's back frame; the twin builds seat steel only below 0.8 m, so those two mounts
  still snap 0.2-0.5 m onto the B-pillar. Next: the 32 km/h pole (crush 3 mm against 34, roof).
- The 32 km/h pole after `SEAT_OWN` (measured, no change made). Its failing row is the length
  crush (7 mm against 34, `crush_peak`: the robust length along the fitted forward). Mass, centre
  of mass and inertias match (1216 kg against 1220; yaw 1724 kg m2 against 1744; pitch 1526
  against 1539; roll 431 against 426). Both bend alike round the pole to 40 ms (the body's sideways travel at the front,
  middle and rear 0.31, 0.18, 0.28 m against 0.31, 0.17, 0.25); after it the twin's rear swings
  back (-0.12 m at 100 ms against +0.25) and it turns and rolls more (yaw peak 39 deg against 29,
  roll 13 against 6), which the fitted frame reads as less shortening. Across the cabin at floor
  height the twin carries twice its reference's (0.55 m off centre, 0.3 m up: 1731 kN against
  752), most of it the seat floor brackets' links to the body (938 against 422 at that plane;
  5001 against 3400 kN over the same 104 beams), with the same fastening in the summaries (10
  rigid and 8 spot-weld points against 20 and 8): the reduction links them to other body nodes.
  Next: which body nodes the brackets' links reach on each car.

## The fifteen-row table, first run on the three twins (2026-12-05)

`tools/vehicle-kit/twin_table.py TWIN_RUN[,..] REF_RUN [--ref-car DIR] [--md OUT]` prints the
plan's fifteen rows with their bars from the run folders `twin_car.sh` writes (a crash measure
is the median over the twin's meshes; a row passes only if it passes in every crash). It
measures rows 1, 2, 5, 7-11 and 14; rows 3, 4, 6, 12, 13 and 15 say which tool measures them
and are never counted as passed. A node-beam reference (no reduction report) gets its mass as
the crash weighs it and its fastening count; its centre of mass, inertia, counts and drift are
not measured. Tables are local (`out/kit/tables/`).

- Subcompact (`t2010so`): 3 of 15 (rows 1, 2, 5; 9 measured). Every crash fails the door
  openings and the roof height; the frontal pulse's RMS is 8.5-14 % of the impact speed, the
  poles' 30-35 %; parked drift 12.4 mm at a steering node.
- Mid-size (`vdrlXst`): 3 of 15 (rows 1, 5, 14; 9 measured). The pulse's RMS passes in all six
  crashes. Centre of mass 26 mm off (bar 20); residual crush, roof and seam p90 fail in five of
  six crashes, the front's share of the work in four.
- Second twin (`rpt0`, node-beam reference): 2 of 15 (rows 1, 9; 7 measured). Fastenings 87
  against 110, the fastenings-opened and parts-detached rows fail in nearly every crash (the
  reference's fastenings are not the kit's: what counts as one differs between the two kinds
  of car), residual crush and roof in five of six.
- The per-crash "nearer than the nearest other car" bar the twins were judged by is far looser
  than these rows: the mid-size twin met it, and fails six of the nine rows measured here.
  The rows the plan set are the bar; the work moves to the roof and door rows, failing on all
  three twins.

### The roof row measured in the cabin's frame (2026-12-05)

- The bars are above the noise: the mid-size reference's other meshes against its first pass the
  door and roof rows in 17 of 18 crashes (seam p90 is noisy: 4 of 6 on one mesh).
- The roof row is not: the mid-size twin's `roof_height` floor end (moved to the reference's
  place by `twin_gauges.py`) still lies 200 mm from it, on the floor pan, where the twin has no
  node near the reference's tunnel point. Roof to sill on nodes within 12 mm of each other
  reverses the verdict (the reference's changes more). Neither single pair measures the roof.
- `tools/vehicle-kit/cabin_frame.py`: the roof nodes' vertical movement in a frame fitted to the
  rear cabin floor, by station (front header, middle, rear), from `crash_outlines --positions`.
  Three reference meshes agree within 4 mm at rest, within 10 mm at the peak.
- Mid-size twin (`vdrlXst`, one mesh) against its reference, front header at rest (a rise):
  56 wall 38 against 33-36 mm (the same: the table's 42 against 1 mm was the gauge);
  64 offset 106 against 22; 80 wall 156 against 59-63. The middle and rear of the roof agree
  within about 20 mm, the twin's rear ending a little low where the reference's ends high.
  So the twin's A-pillars and header bend for good at 64 and 80 km/h, two to five times the
  reference's: the A-pillar and cowl load path noted above, now measured. Next: which A-pillar
  and header beams yield in the twin and not in the reference (`CRASH_BEAM_WORK`), then the
  row 10 roof measure in `twin_table.py` from this tool.
- Where the mid-size twin's front header bend comes from (`CRASH_BEAM_WORK`, one mesh each, the
  56 wall, 64 offset and 80 wall). By part and by coarse body station (fine grids by beam
  midpoint misled twice: two cars' layouts put the same tie in different cells): total plastic
  work equal (101 against 103 kJ at 56), but the body's beams ahead of the front axle take
  27 / 21 / 37 kJ against 39 / 34 / 64, and the cabin's body beams 11 / 18 / 35 against
  10 / 10 / 18. The subframe's ties to the body carry about the same (14-27 against 10-35), and
  the bumper beam's ties more (13 against 7 at 80; none break in either car). The twin's nominal
  strength ahead of the axle is not lower (`plane_strength.py`: 1,092 and 1,425 kN at 0.45 and
  0.3 m against 896 and 1,167; behind the axle 1.3-1.6 times the reference's). So the twin's
  front crushes as far at a lower force than its nominal strength says, and the cabin takes
  what the front does not: the same gap an earlier build showed ("the strength on paper is not
  what the wall meets"). Next, still: each beam's axial force across a plane behind the bumper
  at 20-40 ms in both cars, to name which members carry the wall's load in the reference and
  buckle or swing in the twin.
- The mid-size twin's frontal load path, named (80 km/h wall, one mesh, `CRASH_AFTER_S` with
  `CRASH_BEAM_WORK`). By 30 ms its front's body beams took 29 kJ against 48; from 30 to 60 ms
  its front adds 5 kJ (reference 13) while its cabin floor takes 18 (reference 6), in beams
  along the car at |x| 0.4-0.5 m from 0.8 to 2.3 m behind the axle. The front rail's chords on
  the same lines in both cars (0.54 m, 0.76 -> 0.22 m ahead of the axle) yield at 3.6 kN against
  11.3 (5.2 against 11.2; the tower diagonal 4.0 against 10.6). The reduction's own strength
  stations (`reduce_report.json` `strength.stations`, the real steel's crush strength, which the
  beams reproduce in both cars) give the profile, twin against reference: rail tip 0.61 m ahead
  111 against 189 kN (59 %); 0.33 m ahead to 0.24 m behind 112-125 %; the dash 0.52 m behind
  2,067 against 1,477 (140 %); the cabin floor 1.07-1.36 m behind 81-90 %. So the rail tip
  crushes early at low force, the stronger middle and dash pass the load on, and the weaker
  cabin floor yields: the header rise, the doors and the front's low share of the work follow.
  The cause is the fitted steel, not the reduction. (Ruled out on the way: the toe pan, the
  bumper beam's ties, which work more in the twin, and the strain-rate factor, reported 1.4
  for the reference but applied to neither, `crash_rate` off.) Next: which fitted parts make the
  rail tip's and the cabin floor's crush strength (the reference has a tunnel reinforcement in
  the cabin floor at 1.2 m that the twin's list lacks), through the fit tools, not by hand.
- The rail tip again, and the recovered recipe (2026-12-05). `FE_STATION_PIECES=1` (`fe_convert`,
  a measurement, off: `fe_import/strength_wire/station_pieces.rs`) prints each strength station's
  real cut by part, cells and strips apart, and the steel the window's part mask leaves out. On
  the mid-size twin the tip (0.61 m ahead) left out 551 kN of radiator support: its side pieces
  were fitted as one "panels" piece round three faces (the reference's cross-member support,
  a plate facing across the car, with its diagonal corner support), and the reduction judges a
  part's load path by its whole shape (`PartShape::through`), so the diagonal whole was dropped
  where the reference's plate counts. The same finding as `panel_pieces` above; the recovered
  `recipes/midsize.json` does not carry it, and `panel_pieces: true` no longer builds (the small
  `radiator_support_c_3` splits into faces welded to nothing). `panel_pieces` now also takes a
  list of fit keys or catalog parts. With `["radiator_support_l", "radiator_support_r"]` on the
  recipe (`mid_pp` against its control `mid_ctl`, same binary, eight meshes): tip 413 kN against
  225 (reference 403), every other station unchanged; the front's share of the work up 1-2
  points (the gap is 10), the 80 wall's residual crush 577 mm against 670 (476), the rest within
  noise; distance 0.095 against 0.086, 2 of 15 rows each. Not adopted (no pictures looked at);
  the tip was a small part of the front's missing work.
- The cabin floor is not short of steel: its stations' real cut is the reference's (2,284 against
  2,275 kN at 1.08 m behind the axle, 2,093 against 2,088 at 1.36). The 81-90 % above is what the
  twin's chords were given of it (`real_n`): its layout shares the same steel among fewer or
  worse-placed chords. The dash (0.52 m behind) is 3,145 against 1,781 kN real, the rail-root
  torque boxes 615 and 591 kN as strips of one thick fitted sheet where the reference's nested
  members read 140-185 each; fitting them apart was tried before and scored worse (47-49 against
  53-54). Open: the cabin floor's chord share, and a rail root read as nested sheets without
  the tip and toe board reading stronger.
- Where the cabin's chords fall short (2026-12-05). The reduced cars' beams that cross a cabin
  station, each beam's yield times its cosine to the car's axis, with the doors' beams (named
  by their nodes) apart from the body's: 1.36 m behind the axle the twin's doors carry 482 kN
  against 664, its floor 683 against 875, its sill 256 against 135 (1.08 m: 502/623, 604/828,
  432/305). (An earlier reading of this, by height bands alone, put the door's intrusion beam
  in the sill and was wrong.) The steel is there: a plane cut of each car's own sheets across the
  left front door gives 652 against 666 kN, and the floor's real cut is equal (above). So the
  shortfall is in what the reduction gives the beams of the same steel.
  - What the reduction reads of each door piece (`FE_SHARE_DEBUG=-1.38,-1.34`, the crush force
    of its steel at the cut before it is shared to beams): the twin's belt reinforcement 40 kN
    where the reference's pressed bracket reads 126, its window frame 42 against 57, its
    intrusion beam 400 against 289; 598 kN in all against 652. The twin's bracket was fitted as
    one flat panel 3.7 mm off its sheets at the median, so it is read as wide flat strips.
  - Fitting the front door's inner pieces as `panels` (`--form door_front_inner=panels`, `mid_dp`
    against `mid_ctl`, same binary, four meshes): every piece nearer its sheets (median 0.7-1.6 mm
    against 3-4.4), the belt reinforcement read 111 kN and the window frame 61, the door 682 in
    all; yet the door's beams carry 227 and 220 kN at the two stations (control 251 and 230,
    reference 312 and 315). The crashes went further from the reference (distance 0.162 against
    0.086, 38 rows nearest against 47; seam opening at 64 and 80 km/h and the 80 km/h offset doors
    worse). Not adopted. So the loss is after the reading: the door, the floor and the dash all
    read their steel at the cut and lose it on the way to the beams (the reference keeps 46 % of
    its door's reading in the beams that cross, the control 38 %, the variant 32 %). Next, with
    the fitted shape left alone: each door and floor beam's span, its share at the cut and the
    weakest section the span crosses (`strength_wire.rs`, the `along` factor), twin against
    reference, to name the station that caps the twin's beams.
  - Where a door's reading is lost on the way to its beams (`FE_CHORD_DEBUG=3`, off, measuring
    only: each chord along the car with its median share over its span, the weakest cut over
    the span and the braces' keep). Left front door at 1.36 m: the shares of the door chords
    crossing the cut add up to 289 kN of the 598 read (the reference 348 of 652), and after the
    weakest-cut cap and the cosine 192 (248). The median over a span loses most where several
    short chords overlap one member: the twin's intrusion beam has six nodes along it and each
    chord takes the bar's steel at some cuts only; the reference has one chord over its bar.
  - The reference's door nodes declared on the twin's doors (`fit_points.py --closures`, 30
    more nodes; `mid_cn` against `mid_ctl`): the door's beams carry 267 and 294 kN at the two
    stations (control 251 and 230, reference 312 and 315), and the crashes go further from the
    reference: distance 0.150 against 0.086, 41 rows nearest against 47, the door-opening rows
    the worst (80 offset +0.86, 80 wall +0.58-0.68, 64 offset +0.49 of their scale). Second try
    on this finding, both rejected, as `--closures` was three times on the subcompact. Stepping
    back: a door nearer its reference's strength opens more, not less, in the frontals, so the
    door-opening row is not set by the door's own beams; as on the subcompact, what closes the
    opening is the body round it (hinge pillar, A-pillar, sill and floor, whose beams also keep
    less of their steel: the floor 683 kN against 875 at 1.36 m with equal steel).
- The floor's beams against the reference's (`FE_CHORD_DEBUG=3`): the floor chords crossing
  1.08 and 1.36 m behind the axle take shares of 802 and 943 kN (reference 983 and 1,112), and
  the weakest-cut cap leaves 588 and 685 (797 and 860). The twin's caps are stricter (0.69-0.82
  against 0.85-0.97) because two of its stations read far more than the reference's and raise
  the medians: the dash (3,145 kN against 1,781) and the B-pillar's station at 1.65 m (2,840
  against 1,780), there its sill 524-530 kN a side against the rocker's 281-315 and its B-pillar
  271-330 against 80-85 (a cell on the right side only: a fitting asymmetry, open).
  - The sill is one fitted member whose wall at the B-pillar is the nested sheets' summed gauge
    (2.57 mm): a plane cut of its own sheet there 532 kN against the reference's three rocker
    sheets' 390. Fitted apart (`FIT_APART=sill` on the sill's fit, seven pieces a side, two
    loose: 95th percentile 33 and 58 mm; `mid_sa` against `mid_ctl`): the frontals within noise
    (56 wall 0.021 against 0.020, 64 offset 0.126 against 0.143, 80 wall 0.083 against 0.088),
    the 32 pole much worse (its distance 0.317 against 0.056, the struck door row +2.04 of its
    scale); distance 0.122 against 0.086, 46 rows nearest against 47. Not adopted: the sill's
    strength at the B-pillar holds the pole, and the frontals' door rows do not answer to it.
- Wall runs judged by their whole member (`KIT_RUN_SHAPE=1`, measured again on the current
  control, `mid_rs`): the stations' real cut comes toward the reference's (dash 2,626 kN against
  3,145, reference 1,781; 1.65 m 2,100 against 2,840, reference 1,780) but the cabin floor's
  falls below it (1.36 m 1,820 against 2,093, reference 2,088), and the beams' strength there
  hardly moves (`real_n` 1,507 against 1,545; reference 1,985). Distance 0.104 against 0.086, 44
  rows nearest against 47. Not adopted.
- The twin beside its reference in pictures (`drawn_sheets.sh`, control build, six crashes):
  the 56 wall's front crush and hood fold and the 80 pole's wrap match; in every crash the
  twin's drawn roof tears across in several cuts with slivers standing 10-30 cm above it, which
  the reference's never does; in the offsets and the 80 wall the header rises into a peak and
  the doors' shut lines open at both pillars; at rest the drawn body is ragged (bumper cover
  and lamp edges torn, wide shut lines, wheels drawn as plain discs). No roof beam breaks in
  either car (beam dumps of the 56 wall and the 64 and 80 offsets), so the roof's tears and
  slivers are the drawing's, not the structure's: a drawing fault, to be fixed in the binding
  and proven byte for byte on the physics.
  - The cause: `drawn_sheets.sh` set `GEN_VISUAL_BIW=1` on the film step, after the drawing was
    bound, so it did nothing there; the twin's own steel (177 meshes, the roof bows and rails
    among them) rode one frame each and stayed straight through the bending roof. Set where
    `gen_visual.py` writes the binding, 13 meshes stay rigid (the lumps) and the reduced car is
    byte for byte the same. The roof stays whole in the 56 wall and both offsets; the 80 pole
    keeps a few streaks where it crushes the roof (the bows' fit stretching, measured before).
    What the sheets then show as real: in the 80 offset the doors' shut lines open and the
    cabin's side buckles behind the front wheel, where the reference's holds.
- The 80 offset's cabin side, traced (`crash_outlines S01 --speed 80 --positions`, the control's
  x8 and x12d layouts and the reference; `group_travel.py`, `crash_trace.py`): the struck hub
  goes back faster than the reference's (306 mm at 45 ms against 184), and the hinge pillar's
  foot goes 87-195 mm back where the reference's moves 15. Across the A-pillar plane (0.6 m
  behind the axle) the twin's upper body band (0.9-1.5 m) shortens 36-48 mm (reference 3-7), on
  weaker beams (92 against 142 kN), while its rail tip crushes less (826-1003 mm against 1067).
  Ahead of the axle (0.3 m) the twin's apron and upper rail at 0.6-0.9 m carry twice the
  reference's (131 against 67 kN) and crush 25-58 mm against 85-97. One beam stands out: from
  the apron's outer edge (0.35 m ahead of the axle) to the hinge pillar at 0.85 m, 20.1 kN; the
  reference's like beam lands on the cowl side at 0.98 m with 8.6.
  - Its share is close to the reference's (`FE_CHORD_DEBUG=3`: 25.6 against 21.6 kN); the cap
    by the weakest cut over its span is looser (0.66 against 0.50) and so is the braces' (0.96
    against 0.85). The steel crossing the weakest cuts is near equal by area (971-999 mm2
    against 838-985); the twin's upper rail is one 1.2 mm piece over its whole length, where
    the reference's is a chain: 0.85-1.02 mm at the front, 1.45 mm behind the tower and 1.75 mm
    where it meets the A-pillar. A uniform gauge is too strong in the crush zone and too weak
    at the joint that holds the cabin: what the crash shows.
  - Not a missing part: the reference's front strut tube and spring plates (counted by a plane
    cut of every sheet) have no reduced node within 12 cm, so its reduction makes them no body.
  - Pitfall: a recipe's part step takes the recipe's `env` and its own, not `base.env`, so
    `FIT_APART` on `base` does not reach a part fitted in its own step. Put it on that step.
  - The same pitfall hides in the mid-size recipe itself: `front_rail` is fitted again in its own
    step, so the base's `FIT_APART=front_rail` never reached it and the control's front rail is
    one piece (the roof rails and rear door beams, fitted in the base step, are apart). Put on
    that step it gives seven pieces a side, and six fail the shape bar as members (an open
    channel swept as a closed cell, 25-65 mm at the 95th percentile): a rail's gauge changing
    along it wants one member with a gauge by station, not its sheets apart. Not scored.
  - Fitted apart (`FIT_APART=upper_rail` on its own step, seven pieces a side, every one inside
    the shape bar; `mid_ur`): worse, distance 0.107 against 0.086, the offsets 0.207 and 0.202
    against 0.143 and 0.129, 45 rows nearest against 47. The hinge foot goes further back (143
    mm at 100 ms against 87), the upper band at the A-pillar shortens as before (52 mm). Not
    adopted: the upper rail's gauge is not what moves the cabin.
  - Shares at the axle plane (`FE_SHARE_DEBUG=-0.05,0.05`): the apron chord takes about the
    same from both cars (the twin's from its upper rail's strips, about 2 kN each; the
    reference's from one closed cell of 17 kN). What differs is where the chord ends: on the
    twin the apron's edge node is joined to the hinge pillar's node at 0.85 m, 0.5 m behind the
    axle (the reference has a node within 1 cm of it and joins nothing from the apron to it);
    on the reference the apron goes to the cowl side's top at 0.98 m, 0.31 m behind the axle.
    So the twin's front pushes the hinge pillar at mid height, where the wheel's push bends it.
    Two tries on this finding; next is the reduction's choice of that chord's rear node (why
    the twin's upper rail end lands on the pillar and the reference's on the cowl side, from
    the two cars' sheets where the rail meets the pillar), not another fit switch.
  - Withdrawn as the cause: the apron-to-hinge-pillar beam is in the four plain layouts
    (x8-x14, 20.1 kN) and in none of the four declared-first ones, yet the declared-first x12d's
    hinge foot goes back furthest (195 mm at 100 ms against x8's 87; reference 15). It is a
    sheet beam (`FE_BEAM_ORIGIN=A-B,...`, new in `connect.rs`, measuring only: after each step
    of the sheet group's wiring, whether the named beams exist), made because the pillar node
    falls among the apron node's twelve nearest at that step; the reference's like pair ranks
    just past it.
  - At the hinge foot itself (`crash_trace.py node=`, 80 offset): the reference's steering rack
    (13 nodes, 9.6 kg) has push-only stops onto the rail and toe board (70-166 kN) and none onto
    the foot. The twin's steering block has the same 13 places and its stops go to whichever body
    nodes are nearest in that layout: in x12d one lands on the foot at 202 kN, and it shortens
    205 mm as the rack is driven back; in x8 the foot has only 12 kN mount beams to the rack. The
    twin's block weighs 17.8 kg: the column and the wheel ride in it at the rack's place. The
    twin's foot also has two subframe stops (233 kN each, x8) to the reference's one (116).
    Next, measured before a change: each layout's foot travel against which stops land on the
    foot (all eight layouts), and the column and wheel as their own block at the dash.
  - Measured on all eight layouts (80 offset, 100 ms, struck side): the four declared-first
    layouts, where a steering stop lands on the hinge foot, move it 191-200 mm and the hub
    702-707; the four plain ones, without, 87-104 and 592-599 (reference 15 and 538). The cause
    of the stop: the twin's steering block is the rack and the column together (17.8 kg), its
    nodes only the rack's, so the column's three dash mounts (`LUMP_GROUP_JOINS=steering`) are
    joined to the rack's outer end nodes: six 12 kN mounts tie each rack end to the dash and the
    hinge pillar, and they take the rail-rear node the measured rack bears on (a stop is not
    made where a beam already is), so the stop falls to the foot. The measured car's reduction
    lumps the rack alone (9.6 kg, no body mount, on the subframe) and carries the column and
    wheel bracket (8.7 kg) as mass at the dash.
  - `LUMP_LOOSE_RIDES=steering` (new, `fit_lumps.py`, off by default; the lumps file byte for byte
    the same without it): in the named rigid groups the parts the measured car's reduction
    leaves out of its lumps ride as mass at their places; the block is the lumped parts alone.
    The twin's steering block becomes the rack, 10.2 kg, no body mounts, on the subframe at its
    two bolt places (`mid_lr`).
  - Measured (`mid_lr`, six crashes, eight layouts): worse. Distance 0.117 against 0.086, 62 of
    73 rows inside the range against 69 (fastenings 74, one under; the 80 offset's door R and
    the 80 wall's deceleration out), the 80 offset 0.254 against 0.129. The hinge foot goes back
    111 mm (x8) and 313 (x8d), against 87 and 200. The rack is still tied to the foot: with no
    body mount of its own the reduction fastens a lump at its box's lower corners (its fallback),
    and the rack's corners at x = 0.76 m land on the hinge pillar's foot (12 kN mounts and a
    51-102 kN stop); the node layout around it changed as well. Not adopted; the switch stays off.
  - Two tries on the hinge foot (the apron beam, the steering block). What is known: the foot's
    travel follows what the rack and subframe are tied to at the foot, and the rack's width
    (0.71 m half, the tie-rod arms) puts its end nodes at the wheel. The measured car's
    reduction makes the same 13 rack nodes and ties them only by stops inboard. Next, measured
    before a change: why the reduction's stop and corner rules pick the inboard rail-rear node
    in the measured car and the foot in the twin (the nodes within 0.4 m of the rack's end in
    both, and which already carry beams to the rack).
  - Where the rack is tied, measured (left side, every body node the rack has a beam to): the
    measured car's rack is mounted to the body too (28 mounts of 12 kN, one on the hinge foot)
    and stops on four inboard nodes (70-166 kN), none on the foot. The twin's builds differ in
    which nodes take its stops, but the foot's travel does not follow them: `mid_lr` x8d has only
    a 51 kN stop on the foot and moves it most (313 mm). Across the ten twin runs it follows the
    wheel's travel instead: hub 592-599 mm, foot 87-104 (plain layouts); 702-707, 191-200
    (declared first); 475, 111 (`mid_lr` x8); 694, 313 (`mid_lr` x8d). The measured car's
    wheel goes back 538 mm and its foot 15. So the open question is what the struck wheel bears
    on at the foot (the wheel's stops and the hub's mounts against the foot's nodes, by layout),
    and the foot's travel is a layout-sensitive row: a change aimed at it is judged on all eight
    layouts, never one. Three tries on this finding; it is left measured, not changed.
  - What the wheel bears on, measured (each layout's struck hub, its 155 kN links to body nodes
    behind z -0.2): the measured car and the four plain layouts five (775 kN), one of them the
    upward link to the tower's rear top (0.76, 0.98, -0.3); the four declared-first layouts and
    `mid_lr` x8d four (620 kN), the upward link on the strut top over the axle instead (their
    nearest node to the rear-top place is 5.8 cm off, against 2.3). Their foot goes back 191-313
    mm against 87-111. The hub's links are picked by spread from every carrier node within
    0.9 m, the first the steepest upward (`wheels.rs`); the FE model's own join places
    (`FE_HUB_JOINS=1`) and fixed pickups (`FE_HUB_SEED_LINKS=1`) are off for every car. So the
    layout-sensitive part of the foot's travel is which node the hub's upward link lands on. A
    change there moves the references too (they are reduced by the same rule): judged with every
    reference re-reduced under it, on all eight layouts. Not tried here.
  - `FE_HUB_JOINS=1` is no lever on it: reduced under it, the measured car and the twin's x8
    and x8d layouts land the struck hub's links on the same nodes as without it (the measured
    car's wheel joins do not stand 0.3 m both ahead of and behind the wheel's centre, so the rule
    keeps its fixed pick). The declared-first layout does have a node 5.8 cm from the tower's
    rear-top place (b8l), inboard of the outer hub node, and the spread pick takes the strut top
    over the axle instead. Next, if taken up: the spread pick's choice between those two from the
    outer hub node (`spread_pick_from`, its reach and first direction), measured on all eight
    layouts and every reference.
  - Why the spread pick skips that node: it is a near tie. The outer hub node's first link takes
    the node most upward per unit length, `uy / (0.2 + l)`. The reference scores the tower's rear
    top 0.941 against the strut top over the axle 0.923 (2 % apart). The plain layout scores them
    0.950 against 0.927. The declared-first layout's rear-top node (b8l) sits 4 cm lower and 7 cm
    further back than the reference's, so it scores 0.904 and the strut top (0.927) wins. The
    other links from the struck hub match the reference node for node in both layouts. So the
    80 km/h offset's layout-sensitive hinge-foot travel comes from where one body node lands,
    tipping a 2 % tie in a reduction rule shared with the references. It is not missing or
    misplaced steel in the twin. Three tries on this finding have failed (upper rail apart, the
    steering rack alone, `FE_HUB_JOINS`), so per the two-tries rule nothing more is tried here.
    A fix belongs in the reduction rule (a first pick that does not flip on a few centimetres,
    for example the hub's links from the summary's own suspension pickups) and is judged with
    every reference re-reduced, on all eight layouts.
  - `FE_HUB_TIE=f` (new, `fe_import/wheels.rs`, off; without it the beams are made in the same
    calls and order): when another node scores within `f` of the first (strut) pick, the hub
    node's first link is shared between the two at half strength each. The idea: a strut top
    is bolted over a patch of its tower, so node placement should not decide where the whole
    strut load goes. Measured at 0.05, with the four converted references reduced under it and
    the twin built from the control's design (local `out/kit/diag/tie/run.sh`). The struck
    hub's outer node then holds both the tower's rear top and the strut top in the reference.
    The symmetry pass averages a mirrored pair's yields. Where one side's partner is trimmed,
    that side's first link is left at three quarters strength (seen on the inner hub node).
    Results:
    - Distance 0.084 (control 0.086). Every crash still passes its bar; the 80 km/h offset
      scores 0.121 (control 0.129).
    - Range check 62 of 73 (control 69). The 80 km/h offset's roof drops 127 mm against the
      references' 20-65; under the switch the references' own roof drop narrows. The 64 km/h
      offset's roof and seams, the 32 km/h pole's crush and the 80 km/h wall's rebound also
      go out.
    - Not adopted; the switch stays off. This is the fourth try on the hinge-foot finding, and
      it is closed here. What remains in the 80 km/h offset is the reduction's pick, not the
      twin's steel.
- The second twin's roof rows are the gauge, not the roof (2026-12-05). Its roof rows read 5-9 mm
  in four crashes against the five cars' least of 9-61. `cabin_frame.py` now takes
  `CABIN_ROOF_Y` (default 1.25 m, unchanged), because the coupe's roof stands at 1.16-1.20 m and
  the default found no roof nodes. Measured at 1.0 m on the cover build's first mesh: at the
  80 km/h offset the front header and the roof's middle rise 82 and 98 mm at 80 ms in the rear
  floor's frame. The mid-size reference's header rises 101 mm at the same moment. At the
  32 km/h pole the roof moves 15-29 mm. Its `roof_height` gauge (two nodes, 29 and 41 mm from
  the reference's points) reads 6 mm at that offset. So the roof row cannot judge this twin.
  Next: score the roof row in every car from this frame. The JBeam reference has no
  `coarse.json`, so its rest places would be taken from the run's first moment. Then rescore all
  six cars under it before reading the second twin's range count.
  - Tried and withdrawn (not committed): the same frame for any car without a reduced car file.
    It placed nodes by height and station from the run's first moment, took the floor as the
    lowest 0.3 m between stations 0.3 and 0.6 with no part names, and found the front from the
    first moment's travel. Its floor fits left 34-87 mm residuals (skin and door nodes moving in
    the "floor"). It read the mid-size reference's 80 km/h offset as a 122 mm drop where
    `cabin_frame.py` reads a 101 mm rise at the header. A side pole gives no front from the
    travel. A roof row from this frame needs the JBeam reference's body frame nodes named,
    as the reduced cars' are, not guessed from positions.
- Correction to "the second twin's roof rows are the gauge" (the same day). There the twin's
  roof was set beside the mid-size reference's, not its own. Its own reference, the JBeam car,
  measured the same way: `cabin_frame.py` read a rest file made from the run's first moment.
  Car-frame places came from its front wheel nodes (the `fw1` pair, z = 0); the body was its
  frame map's floor and roof nodes (names `f<n>…` and `rf<n>…`); `CABIN_ROOF_Y=1.0`. Only the
  front header station has such roof nodes, and the floor fit takes the floor's front half (to
  2.0 m behind the axle). At the 80 km/h offset its header rises 16 mm at most (30 ms), then
  5-10. At the 32 km/h pole it moves 6 mm at most. The twin's header rises 82 mm at the
  offset (its roof's middle 98), five times its reference's. So the twin's A-pillars and header
  bend where its reference's hold, as the mid-size twin's did before its front's load path was
  measured. The gauge's 6 mm hides that; it does not hide a roof that moves as the
  reference's. Next, if taken up: the same frame on the other crashes, then where the twin's
  A-pillar and header beams yield (`CRASH_BEAM_WORK`) against the reference's.
- Where the second twin's header rise comes from (80 km/h offset, `CRASH_BEAM_WORK`, the cover
  build's first mesh against its JBeam reference; the reference's beams placed by the rest file
  above). Plastic work 200 kJ against 166. Above 0.75 m from the cowl back through the cabin,
  the two cars do the same work (4.3 against 5.3 kJ), so the twin's A-pillars and header are not
  yielding more. The difference is below the belt, 0.4-2.2 m behind the axle: 37.5 against
  20.9 kJ. Most of it is on the struck side: the sill and floor 1.2 m behind the axle (4.7
  against 2.2 kJ), and the hinge pillar 0.6 m behind the axle at 0.5 and 0.75 m up (3.9 and 3.1
  against 1.2 and under 0.8). So the twin's hinge pillar and sill give way below the A-pillar,
  and the stiff pillar above swings up on them. The header's 82 mm rise against 16 is that
  rotation. It is the mid-size twin's hinge-foot finding again, on the second twin. Next, if
  taken up: what drives the hinge pillar back there (the struck wheel's travel and the hub's
  links, as on the mid-size twin) before any change.
  - What drives that hinge pillar back (the same runs; rearward travel relative to the rear
    floor's mean, the struck hub's two inner and outer nodes against the reference's front
    wheel pair; the hinge pillar node 0.6 m behind the axle on the struck side). The twin's
    hub goes back 107 / 183 / 256 mm at 30 / 45 / 80 ms and its pillar 64 / 108 / 167. The
    reference's hub goes back 118 / 116 / 111 mm with a peak of 185 at 60 ms, and its pillar
    45 / 63 / 72. Both hubs move alike until 30 ms. After that the reference's wheel stops at
    about 120-185 mm, and the twin's keeps going to 256 with the pillar following at two
    thirds of it. As on the mid-size twin, the pillar's travel follows the struck wheel's.
    Next, if taken up: what stops the reference's wheel after 30 ms (its suspension's and
    wheel's beams to the body: which take load then) against the twin's hub links.
  - What holds the reference's wheel (the same runs' `CRASH_BEAM_WORK`, every beam on the
    struck front wheel and its suspension nodes). The reference's 71 beams there do 27.4 kJ of
    plastic work and none breaks. Most of it is in two groups:
    - Its strut top's beams to the body (`fs1l` to the rail top 0.46 m ahead, the frame node
      below and the tower) do 17 kJ.
    - Two authored ties from its nose's frame nodes 0.61 m ahead (`fb1ll`, `fb2ll`) straight to
      the wheel node do 8.6 kJ.
    The twin's 28 hub beams do none: its links (155 kN to yield) stay elastic, and the load
    goes on into the body behind them. So the reference's wheel is stopped by its mounts
    yielding and by ties that carry the crushed nose's push onto the wheel. The second is
    the kind of authored beam the outside review listed, which the kit may not copy; a real
    car has no beam from its bumper to its wheel. The first, a strut mount that yields, is
    real: a measured car's strut top tears or crushes its tower at these speeds. Next, if
    taken up: the hub's upward links at a yield measured from a strut mount's tower (a
    fastening rule from data, judged on both twins with the references reduced the same
    way), not copied from the reference's 17 kJ.
  - The bound, measured: `FE_HUB_UP_YIELD=N` (new, `fe_import/wheels.rs`, off; without it every
    link keeps 155 kN) sets the strut links' yield. The second twin's first mesh was reduced
    three ways with the build's flags (`FE_SKIN_FIT=1 FE_TYRE_STOPS=1 FE_JOINED_CELLS=1
    FE_DECLARED_FIRST=1 FE_DECLARED_HOLD=1`, its kit hints): the control, 60 kN and 30 kN.
    The control reproduces the stored mesh byte for byte. At the 80 km/h offset the struck
    wheel's and hinge pillar's travel are the same to the millimetre in all three (256 / 167 mm
    at 80 ms). So the strut links are not what lets the twin's wheel go on back: they carry
    too little of that push to yield even at 30 kN. Their yield is no lever, and the reference's
    17 kJ at its strut top comes with its own layout of strut beams. What the twin's wheel
    pushes on after 30 ms (its tyre stops onto the hinge pillar and sill, or the lower links)
    is the next thing to measure.
  - What the twin's wheel goes back with (the same control build and run; each beam on the
    struck hub's length against rest, then the travel of the nodes it hangs from, relative to
    the rear floor):
    - The hub's twelve links change length by at most 24 mm, so the wheel goes back with the
      body nodes it hangs from. Its push-only stops close 20-150 mm on some nodes and open on
      others.
    - Those nodes, the rail and cradle at the axle's station, travel much further in the twin.
      At 0 and 0.13 m behind the axle, low on the rail: 288 and 333 mm at 80 ms, against the
      reference's 140 and 132 (`fx1l`, `fx4l`) at the same places.
    - 0.13-0.38 m ahead of the axle: 450-610 mm against 160-390.
    - At the hinge pillar foot, 0.56 m behind: 180 against 72-99.
    So the twin's front rail line keeps crushing back through the axle's station after 30 ms,
    and the wheel and hinge pillar ride on it. The reference's rail line stops at about 130 mm
    at the axle and then springs back about 50 mm. Neither the hub's links nor the stops set it:
    the rail line's strength at and just ahead of the axle does. Next, if taken up: the
    twin's crush strength by station there (`reduce_report.json`, `strength.stations`)
    against the forces the reference's rail beams carry at the same stations (its JBeam
    beams' yields across planes at 0 and 0.2 m ahead of the axle, `plane_strength.py`).
  - The rail line's nominal strength by station (`plane_strength.py`, the control build
    against the reference's loaded JBeam dump; kN, + ahead of the axle):

    | station (m)   | 0.45  | 0.30  | 0.15  | 0     | -0.15 | -0.30 | -0.45 | -0.60 |
    |---------------|-------|-------|-------|-------|-------|-------|-------|-------|
    | twin (kN)     | 1,317 | 1,463 | 2,216 | 2,230 | 2,843 | 2,701 | 2,867 | 2,764 |
    | reference (kN)| 1,511 | 1,355 | 1,516 | 5,395 | 8,021 | 8,015 | 8,158 | 3,272 |

    Ahead of the axle the two are alike, which is where both fronts crush to about 30 ms. From
    the axle to 0.45 m behind it the reference is 2.4-3.0 times the twin. Those are the
    stations its wheel and rail stop at, and the twin's go on through. The reference's extra
    there is its authored cradle and frame beams (its subframe arms at 465 kN each, measured
    above as past what that steel's section can hold). The kit builds the twin from real
    sections and may not copy those beams. So the 80 km/h offset's header rise, hinge pillar
    and wheel travel on the second twin sit with the authored strength the outside review
    named, not with a fastening or reduction rule. Closed for the second twin.
- The second twin's 32 km/h pole door (116 mm against 21-56): the side strength across the cabin
  (`plane_strength.py --across`, kN at depths in from the struck side, beams between the
  axles). The twin (control build) has 287 / 1,198 / 1,668 / 1,756 / 2,375 / 2,303 at 0.05 /
  0.15 / 0.3 / 0.4 / 0.5 / 0.6 m in. Its reference has 18 / 391 / 1,768 / 2,354 / 2,607 / 3,609.
  The measured mid-size car has 716 / 1,739 / 2,348 / 2,268 / 1,982 / 934. So the twin is
  stronger than its reference in the door and sill, and inside the measured car's range
  deeper in. The reference is stronger only from 0.4 m in. Its beams crossing 0.6 m in
  (read from its loaded dump):
  - 5.5 MN in beams that yield: 1.3 MN in the engine's mount beams to the frame, 0.64 MN in
    beams from its door straight to the floor's centre nodes, then floor members.
  - 28 more that never yield (deform past 1e9): door-to-floor-centre (4), the exhaust to the
    floor (12), the seats' frames across the car (9) and one more.
  The door-to-floor-centre beams are the "door-to-tunnel struts" the outside review listed:
  authored, with no counterpart in a real car's door. The seat frames that never yield are
  the same kind. So the pole door row on the second twin sits with authored strength too, as
  the 80 km/h offset's does (above). Closed for the second twin; it goes on the review's
  exemption list if the owner takes that bar.
- The second twin's rows outside the five cars' range, each with its measured cause (the cover
  build, two meshes; 55 of 73 inside, 57 counting the noise). The review's proposed bar needs
  this list; it is written here for the owner's decision.

  | crash | row | twin / range | cause, as measured |
  |---|---|---|---|
  | 56 wall | rebound % | 39.0 / 15.6-26.0 | open: force held at the stop, softer stack (10 against 18 kN/mm) |
  | 64 offset | crush mm | 194 / 246-496 | the cover corner sets the row (as on the first twin) |
  | 64 offset | pitch deg | 2.0 / 2.8-10.4 | the low path: the reference's cradle arms (465 kN each), authored |
  | 64 offset | roof mm | 6.2 / 14.1-176 | the two-node gauge (cabin frame above) |
  | 64 offset | fastenings | 3.5 / 0-3 | noise |
  | 64 offset | rebound % | 16.8 / 7.3-15.7 | open, as at the 56 wall |
  | 32 pole | door L mm | 116 / 21-56 | authored door-to-floor-centre beams and unyielding seat frames |
  | 32 pole | roof mm | 5.2 / 8.9-188 | the two-node gauge |
  | 32 pole | seam p90 mm | 9.9 / 10.0-53 | noise |
  | 80 wall | rebound % | 26.8 / 6.9-16.4 | open, as at the 56 wall |
  | 80 offset | crush mm | 260 / 280-701 | the cover corner, as at 64 |
  | 80 offset | pitch deg | 1.9 / 2.2-20.7 | the low path, authored |
  | 80 offset | door R mm | 28 / 32.6-60.5 | not measured |
  | 80 offset | roof mm | 6.0 / 50.8-203 | the gauge hides a header rise of 82 mm (reference 16): authored cradle strength |
  | 80 offset | rebound % | 16.2 / 4.8-11.1 | open, as at the 56 wall |
  | 80 pole | door L mm | 431 / 42-339 | authored door beams, as at the 32 pole |
  | 80 pole | roof mm | 8.9 / 60.6-341 | the two-node gauge |
  | 80 pole | rebound % | 11.6 / -8.7-8.9 | open, as at the 56 wall |

  The rebound rows (five) are the one class that is not the reference's authored beams, a
  gauge or noise: the twin returns more than every converted car does, not only more than its
  reference. They are the second twin's real remaining fault. Energy created passes on every
  crash and mesh. The fastening count is inside the range except the 64 offset's noise row.
- A lead on the second twin's rebound, measured and not acted on: the engine's mounts. The
  reference's engine hangs on 6 mount beams of 32 kN/m each, damped at 0.019 s (damp over
  spring; its body beams' median is 0.0001 s), a soft rubber mount that does not yield. The
  twin's engine hangs on 49 mount beams of 500 kN/m each (30 kN yield, 90 kN break; total
  about 24 MN/m) with the kit's ordinary beam damping. At the 56 km/h wall they store 4.5 kJ at
  the stop against the reference's 2.2 (above). A real mount is rubber: about 0.1-0.3 MN/m a
  mount and a loss factor of 0.1-0.3, so it gives up part of the energy it takes each cycle.
  Next, if taken up: engine mounts as rubber, with a stiffness and loss from a published
  mount's data (a physical rule, not the reference's numbers). Judge it on both twins and every
  converted reference reduced the same way; the rebound rows are the measure.
  - Measured (`FE_RUBBER_MOUNTS=K,ZETA`, new in `fe_import/fit.rs`, off; the car byte for byte
    the same without it). The second twin's first mesh, the control and two rubber settings,
    against the five cars, rebound % at the 56 wall / 64 offset / 80 wall / 80 offset
    (range 15.6-26 / 7.3-15.7 / 6.9-16.4 / 4.8-11.1):
    - control: 39.0 / 16.7 / 26.8 / 16.0
    - 16 kN/m a beam at ζ 0.1: 36.2 / 18.7 / 22.7 / 14.4
    - 50 kN/m at ζ 0.15: 41.0 / 19.6 / 18.9 / 18.1, with one more fastening opened at 64
    Energy created none in all. No setting brings any rebound row inside. The 16 kN/m one
    helps three rows by 2-4 points and worsens the 64 offset by 2, and the 50 kN/m one helps
    the 80 wall only. Not adopted. The engine's mounts are part of the springback, not its
    cause. With the earlier tries (tyre stops, rail gauge, torque box, damping, seats as riding
    mass) the rebound rows stay open on the force the front holds at the stop.
- The mid-size twin's drawn sheets re-read (2026-12-05, `out/kit/sheets/mid_ctl`, local). Two
  findings the card does not show:
  - At rest the twin's drawn front has cracks around the hood, headlamps and front fender.
    The reference's has none.
  - At the end of the 80 km/h offset the twin's doors and rear quarter are wrinkled and the
    roof has a spike; the reference's cabin side is smooth.
  The film log of that run (`fe_bind_check --film`) lists the drawn triangles stretched past
  1.6 at the end: floor cross members, radiator support, tunnel and front cover, no door,
  quarter or roof piece. The collision skin stretches at most 1.90. So the side's wrinkles are
  not the drawing extrapolating: they follow the nodes, and the cabin side does fold where
  the reference's holds, while its door, roof and seam rows stay inside the range. A finding
  for the 80 km/h offset's cabin (the hinge-foot chain above), and a sign those rows miss a
  fold the eye sees. Next, if taken up: a row for the cabin side's shape in the rear floor's
  frame (door ring and quarter nodes, as `cabin_frame.py` does for the roof).
  - Measured (scratch script, the roof's frame applied to the cabin sides: body nodes beyond
    0.6 m from the centre, 0.4-1.1 m up, 0.9-2.6 m behind the axle, five a side in both cars).
    Each node's movement in the rear floor's frame at the 80 km/h offset, twin (`mid_ctl` x10)
    against reference (x0), median / p90 mm:
    - The struck left side is alike: 64-67 / 66-75 against 55-67 / 68-84 from 60 ms.
    - The right side, the side the sheet shows wrinkled, moves twice the reference's at
      80 ms: 93 / 96 against 41 / 70. By the end it is 81 against 64.
    With five nodes a side, this says the twin's far side racks more at the peak. It cannot
    resolve the wrinkles between nodes. A cabin-side row would need the side's racking (the
    door ring's diagonals) rather than node movement.

- **The mid-size twin's drawing: cracks and the frame in the front (2026-12-06).** The owner saw
  "a lot of visual artifacts" and "a cuboid or something in the front".
  - Cracks: a bent fitted panel (front cover 8 patches, a fender 8, a body side 9, each hood
    half 7) was drawn one fine grid per patch, and each grid stopped short of the bend: dashed
    dark lines across the front cover, along the fender's crest and the rear cover's corners.
    `kit::drawn_stitch` moves each grid's open edge halfway to the next patch's within 2.5
    cells. Crack area seen from outside (`seam_gaps.py`) 9,345 -> 8,723 cm²; the dashes are
    gone in the stills, what is left is shut lines and wheel arches. Physics byte for byte.
  - The "cuboid" is the radiator support, drawn bare grey. At rest it stood in the cover's lower
    grille and fog-lamp openings, empty because the reference's slats are stacked behind the
    openings and a height-map patch keeps only the outermost. `kit::drawn_insert` closes each
    opening of the cover's front (or rear) view with a dark insert 2 cm back. Physics byte for
    byte. The upper grille stays open (the hood bounds it, not the cover).
  - In the 56 km/h wall at 60 ms the frame is still drawn standing ahead of the cover: 276
    drawn points up to 144 mm ahead of it. Cause: the reduction hosts the support on the body,
    and the body has no node along its lower cross member (its third-nearest node 0.37-0.56 m
    away), so the volume binding extrapolates (Σ|A| 2.8). Measured against the reference's own
    film: both cars draw points past the wall face at 60 ms (the twin 1,472 points, up to
    84 mm; the reference 634, up to 48 mm). Tried and dropped: the cover bolted to the fenders
    where the measured car welds it (`cover_places_partners`, kept off: the frame and the
    cover's loose left end look the same) and convex binding for unpainted steel (keeps the
    177 mm rest lead; 123 mm past the face, worse). The proper fix is a node where the
    support's lower cross member is (a declared hard point), which changes the physics and
    goes through the card.
    Not a node: the reference's reduced car has none on that cross member either (the twin's
    nodes there match its reference's). The difference is the drawing's binding: the reference
    draws its inner steel merged by class (one body-structure mesh bound whole), the twin piece
    by piece on the body's pool. Next: bind the kit's inner steel as the reference's is, merged
    by class, and compare the 60 ms frames.
    Identified by marker colours on the 60 ms film (2026-12-06): the "grey frame" is not a
    lump. Hiding the lump boxes (`KIT_HIDE_BLOCKS=1`) and painting the inner steel changed
    nothing in it. It is the bumper beam, the radiator support's posts and the crash boxes
    (bare steel, dark but reflecting grey), and the grille insert stretched over the lower
    opening, all drawn through the crushed cover: at the wall the cover's and the beam's nodes
    are pressed into one plane, and the beam's drawing, a few centimetres ahead of its own
    nodes, comes out through the cover's. The next step is the drawing's order in the crush
    zone (the cover drawn outside what it covers), measured against the paint guard (7 cm
    during a hit).
    Measured (2026-12-06), points of other parts drawn more than 5 mm ahead of the cover's
    front band at 60 ms in the 56 km/h wall: the twin 861 (worst 144 mm: radiator support's
    lower cross member 222, the beam's ends 338, its middle 76), the reference 72 (worst 51 mm).
    At that moment the cover's and the beam's nodes are both on the wall face, the 2 mm cover
    crushed onto the beam, so which surface shows is a few centimetres of drawing offset: the
    cover's drawing ends 17-27 mm short of the wall, the beam's reaches 14 mm past it. Tried, no
    gain, removed: binding a piece on the group with the nearest nodes (one piece moved, 828).
    The cover's own binding is the lead: 20 nodes, no fit within Σ|A| 3, the unbounded one at
    6.4 (the reference's cover 5.7).
    The crushed front drawn through its cover, fixed in the drawing (2026-12-06; physics files
    identical, summaries byte-identical with the switches off). Three causes, each measured
    in the 56 km/h wall at 60 ms by the points of other parts drawn more than 5 mm ahead of the
    cover (the reference 72, worst 51 mm):
    - the cover had no sheet over its 16 outer-skin nodes within Σ|A| 3 and took the unbounded
      volume fit over all 20 (6.4); a sheet within 4.05 exists (`FE_BIND_SHEET_AMP=8`): 861 → 610;
    - the radiator support's lower member had no body node within 0.36-0.53 m (third nearest),
      the beam's within 0.26-0.32; an affine field over far nodes put it 69-84 mm past the wall.
      Drawn on the nearest bumper group when its nodes are nearer than 0.9 of the body's
      (`FE_BIND_NEAREST=0.9`): none of it past the wall;
    - the beam's end pieces were drawn as paint (the kit marks bolted parts outer), so bound as a
      skin over the body's outer nodes 0.3 m away; a beam behind its cover is bare steel
      (`KIT_BEAM_BARE=1`), then on the beam's nodes by the rule above: 123, worst 86 mm.
    Tried, worse, not kept: convex (positive) weights (`FE_BIND_CONVEX=1`): 123 mm past the wall,
    a vertex keeps its whole rest offset. Left: the beam's middle 73 mm past the wall on its own
    15 nodes (the reference's beam 45), the fenders' front tips 65 mm. At 60 ms the beam now
    shows bare through the split cover where the reference's does. The radiator support shows
    grey through the crushed lower opening; the reference's structure shows there too, drawn in
    its paint colour. Loop: `out/kit/diag/bindloop/run.sh` (local; re-bind, one film, both
    counts, a few minutes).
- **The mid-size twin's drawing at rest: sawtooth shut lines and pinholes (2026-12-06).** Each
  fitted panel's drawn grid (8 mm cells) was trimmed to its outline cell by cell: the hood's
  shut line to the fender, the cover's top, the headlamps' and doors' edges were an 8 mm
  sawtooth, dark where the steel behind shows through the notches. And 149 single points of the
  grids were missing with all four neighbours drawn (71 and 65 along the body sides): rays of
  the fit that missed, drawn as dark specks. `KIT_DRAW_SMOOTH=1` (off by default) fills each
  pinhole with its neighbours' mean, then smooths each grid's open outline along itself
  (`kit::drawn_stitch::smooth_outline`, Taubin λ 0.5 / μ -0.53, six passes, so the outline
  neither shrinks nor moves off its line), before the patches are stitched. Summary
  byte-identical off, physics identical on. The stills (`out/kit/sheets/mid_sp`, local): the
  hood, cover, headlamp and door outlines are clean lines, as the reference's; nothing changed in
  the 56 km/h wall's frames. Left at rest: the light seen through the doors' shut gap, the
  cover's fog-lamp openings dark where the reference's have slats.
- **The mid-size twin's crash rows, the build drawn above** (physics 4d56d461a15f, `mid_ctl`, eight
  meshes): 69 of 73 rows inside the five reference cars' range, 72 counting three inside the
  meshes' own spread; every 80 km/h row inside (the 80 pole's deceleration 24.6 g against
  25.2-53.3, noise); energy created 0.0 % on every crash and mesh; nearer its reference than any
  other car on every crash (distance 0.086 against 0.427). The one strict miss: the 64 km/h
  offset's crush, 205 mm against 246-496 (the cover corner sets the row).
- **The mid-size twin's 64 km/h offset crush row: the foam absorber's box (2026-12-06).** The row
  is the car's whole length (`crush_peak`), which the unstruck corner holds in an offset. The
  struck side matched its reference (0.68-0.72 m against 0.70); the unstruck right side shortened
  220 mm against 274, and its foremost node was the cover's corner node `bpfs3r`, which went back
  215 mm while the rest of that corner went further than the reference's (beam 432 against 313,
  hood 467 against 284, medians). That node stood 113 mm ahead of the cover's surface: the cover's
  foam absorber is carried as a box over its measured extent (`cover_parts`), its front face flat
  at the cover's foremost depth (0.938) out to x ±0.61, where the cover has curved back to 0.817,
  and the reduction placed the cover's skin nodes on the box's face (three at 0.938, 43-121 mm
  ahead of the paint; the reference's matching nodes 10-12 mm from its cover). Contact standing
  ahead of the metal, so adopted without a switch of its own: the mid-size recipe now sets
  `cover_parts_follow` (40 mm slabs trimmed to the cover) and `cover_parts_follow_side` (which
  face meets the cover decided once for the part; per slab, the end slabs kept the box's depth:
  with `follow` alone a node stayed at 0.938, the row 207 mm). The corner nodes then sit on the
  cover (0.830 against 0.817; 0.892 against 0.889).
  Measured (`mid_cs` against `mid_ctl`, eight meshes, six crashes): range 71 of 73 strict (69),
  72 counting noise (72); the offset crush row 252 mm, inside (205; the reference 270); the 80
  pole's deceleration now strictly out (24.7 against 26.0; noise before); energy created none;
  distance to the reference 0.106 (0.086), still far inside the bar (0.427) on every crash, the
  rise from the seam opening rows (the 80 offset's p90 above its reference's, inside the range).
  Pictures (64 and 80 offsets, control, new and reference, 60 ms and the end): alike; the
  struck corner's cover folds forward at 60 ms in both, the 80 offset still turns more than the
  reference and keeps the A-pillar spike.
- The second twin beside its reference in four crashes, by eye (2026-12-06; the cover build's
  first mesh, `crash_outlines` frames tiled by `tools/vehicle-kit/tile_outlines.sh`, local
  `out/kit/diag/twin2pics`). What the pictures show that the rows do not:
  - 56 km/h wall: the reference's hood and fenders buckle upward at the stop; the twin's hood
    stays flat while the bumper cover and the structure under it shorten. Both end off the wall;
    the twin farther (the rebound row).
  - 80 km/h offset: the twin's hood folds into one tall tent across its middle; the reference's
    stays a slab that crumples at its front edge. At rest the twin lies far from the barrier,
    the reference against it.
  - 32 km/h pole: the twin's door is pushed into a V around the pole with the cabin side
    following; the reference's side dents and its rear quarter folds. A dark gap shows under
    the twin's doors along the sill (the skin does not run from the door's foot to the sill),
    which the reference's closed side has not.
  - Next: the hood (the reference's hood beams against the twin's hood inner, which sets where
    it folds), the sill gap in the collision skin (`collision_skin_open_edges`), and the
    rebound, which every picture shows as the clearest difference.
- The open band under the doors (2026-12-06), measured. `tools/vehicle-kit/side_rays.py` (new)
  shoots rays into a reduced car's left side and maps where the collision skin stops them.
  On the second twin a band 0.21-0.33 m up is open along the whole front door, and 16 cm
  wide gaps stand at the door's front and rear edges: the body's nodes along the sill sit at
  0.16-0.22 m (its lower edge), the door's foot row at 0.31-0.33 m, and no body node is on
  the sill face's top edge. The node-beam reference has its door's foot 4 cm above its sill's
  top row. Between the axles from 0.15 to 0.6 m the mid-size twin's skin covers 44 % of the
  side and its converted reference's 28 %, so the band is the reduction's, shared by every
  converted car, not the twins' steel.
  - Tried, no change to the map, removed: the bumpers' outline gap (0.13 m) on the body's and
    doors' outline (`FE_SKIN_STRIP_GAP`); and 8 or 16 more body skin nodes by hand
    (`FE_BODY_SKIN_EXTRA`, 151 and 159 body nodes, N2 passes). The placement counts the sill
    face as covered by the sill's lower nodes 8-10 cm away (`SURFACE_GAP` 0.2 m), and C1 does
    not see the band because the door's triangles lie within 10 cm of it, so the skin fit
    never grows the body for it. Two tries: closed here.
  - Next, if taken up: a shut-line rule in the reduction (a body node on its outer surface
    under each door's foot node, as the hinge and latch places are), judged on every converted
    car and both twins with `side_rays.py` beside C1, and the side-impact rows. A pole meets the
    skin's nodes, not its triangles (soft against rigid is node-only), so the pole rows do not
    change; car into car at a sill's height would.
- The second twin's hood, measured (2026-12-06; node positions from `crash_outlines
  --positions`, each hood's nodes binned by quarter of its length, highest rise in each):
  - 56 km/h wall: the twin's hood rises 160-196 mm over its middle half from 45 ms; the
    reference's 250 mm at one quarter and 180 at the other with 50-110 between (two folds).
    The earlier note read from the outline frames ("the twin's hood stays flat") was wrong: the
    rise is there and of the same size; it is one buckle where the reference has two.
  - 80 km/h offset, struck side: the twin's peaks at mid-length (334 mm at 60 ms, 95 and 199 at
    the quarters); the reference's is a broad lift of 190-300 mm peaking toward one end.
  - A fold across the hood's middle is what the converted references' hoods do (the plan's
    target for closures), so neither is outside the reference cars' range on its own. Not a
    fault to fix by itself; the shape row (row 12) would judge it against all the references
    once it exists.
- The open band under the doors, the shut-line rule tried (2026-12-06; code removed). The sill's
  face under the door (0.14-0.28 m on the second twin) is in the outer surface seen from below
  (`faces.under`), not in the side surface the placement reads, so no rule over the side set
  can see it. A body skin node under each door foot node taken from both sets (`FE_SKIN_SHUT`,
  off was byte for byte the control) found no free place: the strip is 8-10 cm tall and the
  sill's own nodes sit 0.16-0.22 m, nearer than a beam's least length (`MIN_BEAM` 0.12 m) to
  every sample of it. `FE_DECLARED_STAY=1` (the pillars' joints with the sill declared at
  0.28-0.31 m) leaves the map unchanged. Third and fourth tries: closed.
  - What it needs, stated for the owner: the sill's nodes moved up to the face's top edge
    under the door (the node-beam reference's row is 4 cm under its door, its skirt row 12 cm
    below that), a placement change of a member's nodes, not a skin node added; judged on
    every converted car. Contact with rigid obstacles is node-only, so the walls, offsets and
    poles do not see the band; another car's nodes at 0.2-0.3 m would.
  - Fifth try, removed (2026-12-06): the sill's nodes lifted onto the face's top under each
    door's foot (`FE_SKIN_LIFT`, placement only, the snap's checks). Not the paint snap's
    doing (`FE_SKIN_SNAP=0` leaves them where they are). The body nodes under the second
    twin's doors (b33l, b38l, b53l) are the seats' mount nodes, and a mount's node stays at its
    joint (the snap's rule); the one free node (b32l) found no place a beam's least length from
    the rest. The body does have nodes at the shut line's height, at the opening's two ends
    (0.31-0.32 m), 1.2 m apart with none between. So the band closes only if the sill carries
    a row of its own at the face's top, apart from the seat mounts: a member-placement change
    (the sill's section corners as candidates under the door), with every converted car
    re-reduced. Stopped here.
- The mid-size twin's adopted build drawn whole (2026-12-06; `out/kit/sheets/mid_fine`, local):
  the cover-follow build with the four drawing switches (`FE_BIND_SHEET_AMP=8`,
  `FE_BIND_NEAREST=0.9`, `KIT_BEAM_BARE=1`, `KIT_DRAW_SMOOTH=1`), physics 37c98ae75905 with and
  without them. A trap found on the way: the cover-follow design scored above (`mid_cs`) was
  made by patching the scoring control's design, which carries the 5 cm physics grid as its
  drawing, and its stills showed the hood cracked and the front torn at rest (the 4 MB drawing
  against 19 MB). The committed recipe asks for the 8 mm grid (`fit_env`), so a recipe run
  draws fine; a hand-patched design must take its `fit` from a recipe run with `fit_env`.
  By eye, at rest: the panels and shut lines are whole and the shape is the reference's; left
  are one hairline across the hood's front corner, the fog-lamp openings dark (no slats), the
  wheels drawn as plain discs. 56 km/h wall: the front crushes as the reference's; the twin's
  hood folds to one peak where the reference's stays rounded. 80 km/h offset: a strip of the
  hood's rear stands up at the screen's base at 60 ms and at the end, and the struck side's
  doors are creased at the end where the reference's are smooth (the cabin-side finding above).
- Wheels drawn with a rim (2026-12-06): a kit car's wheel was drawn as its closed tyre cylinder
  alone, a black disc beside the reference's steel wheel. `KIT_DRAW_RIMS=1` (off by default;
  `gen2::fe_summary_asm::rim_of`) draws on each tyre's outer face a metal disc of 0.62 of its
  radius and a hub cap of 0.2, named `rim_<corner>` so `gen_visual.py` turns it with its
  raycast wheel. Drawing only: off, the visual files byte for byte; on, physics 37c98ae75905
  unchanged. Stills (`out/kit/sheets/mid_rims`, local): the wheels read as wheels; plainer
  than the reference's slotted steel wheel.

### The kit's drawing fixes on by default (2026-12-06)

`KIT_BEAM_BARE`, `KIT_DRAW_SMOOTH` and `KIT_DRAW_RIMS` are now on by default (`=0` turns each
off). They touch only kit cars' drawing: the shipped sedan does not go through the kit
assembly. Proof on the mid-size twin's adopted design (fine drawing grid): physics hash
unchanged (`model.json`, `nodes.f32`, `tris.u32`); the default build equals the earlier
all-on build file for file; all three set to `0` equals the earlier default build file for
file. The binding switches (`FE_BIND_SHEET_AMP`, `FE_BIND_NEAREST`) stay off: they also
change the shipped sedan's drawing, the owner's call.

### The second twin's rebound: where its front keeps its force (2026-12-06)

The 56 km/h wall, the second twin's first mesh (`hubup/ctl`) against its node-beam reference,
both run 0 on the CPU (local `out/kit/diag/rebound2`, `twin2pics/pos-*`). `CRASH_ELASTIC_DUMP`
now writes each beam's stiffness, yield forces, spawn and current rest and length (a
measurement, unset by default; times count from the run's start, impact at 100 ms).
`kit_stiffness` takes `KIT_AXIAL_BACK=M` (hold only body nodes more than M behind the nose;
with `KIT_AXIAL_DEPTH`, the cabin between the two alone; unset, as before).

- Same peak: mass 1453 / 1437 kg, peak deceleration 49 g both, wall force peak 706 / 698 kN.
  What differs is after the peak: mean deceleration 30 against 26 g, wall impulse 31.3 against
  26.5 kN s, wheelbase shortened 200-210 mm against 66-70, pitch -0.9 against +5.6 degrees.
- Elastic energy in the beams at 45 ms: 57.1 kJ against 29.0. The front crush zone holds the
  same (front_lower 18.9 / 19.9 kJ). The twin's extra: lump mounts 14.5 kJ (seats 5.0, front
  subframe 4.6, engine 3.9, transmission and tank 1.0; the reference's lumps 0.4), cabin +6.6,
  wheel links +5.2 (hub to body beams of 155 kN that never yield, stretched or squeezed by the
  wheels driven back), doors +2.3.
- Along the car the twin's body from 1.2 to 3.6 m behind the nose shortens evenly, about 110
  mm at the peak, and gives back all of it; the reference's folds at 1.2-1.5 m and keeps it (91
  of 98 mm), its cabin shortening 30-45 mm. Statically the twin's cabin is not softer
  (`KIT_AXIAL_DEPTH=1.2 KIT_AXIAL_BACK=3.3`: 5.1 against 4.8 kN/mm; 1.5 to 2.7 m: 9.9
  against 7.2), so its give is the load: the plain beams crossing cuts at 0.9-1.8 m carry
  450-520 kN along the car at 45 ms, the reference's 230-260, through the same number of beams
  (150-230 a cut); twice the force stores four times the energy (cut 1.2 m: 8.1 against 2.1
  kJ). The twin's front still pushes on its cabin at 45 ms, where its reference's has folded
  and pitched out of line.
- The most loaded beams behind the front axle in the twin are the rails' rear legs under the
  toe pan (`b40-b43-b63`, `b51-b67` each side): 40-60 kN in compression, just below yields of
  54-115 kN whose yield strains are 4-15 %; the reference's same rails carry 15-19 kN.
- So the springback is held in three places the reference does not load: the cabin's floor
  path (it never folds out of line), the lumps' mounts (rigid blocks bonded across that floor)
  and the front wheels' links (driven back 200 mm into the body without yielding). Next,
  measured before any change: why the reference's front folds at the firewall and pitches (its
  frame there against the twin's rail roots: section, which beams yield first), and what a
  real lower control arm and its bushes take before they buckle or tear, against the kit's
  155 kN wheel links.
- The wheel links bounded (`FE_HUB_LINK_YIELD=N`, new in `fe_import/wheels.rs`, off; a
  measurement: every hub link yields at N instead of 155 kN). The second twin reduced with its
  build's flags three ways (the control reproduces `hubup/ctl` byte for byte; local
  `out/kit/diag/hublink`), rebound % / wheelbase shortening mm at the 56 wall, 64 offset, 80
  wall, 80 offset:
  - control: 39.0 / 209, 16.7 / 224, 26.8 / 250, 16.0 / 302
  - 40 kN: 38.9 / 210, 16.6 / 224, 26.6 / 265, 16.2 / 298
  - 20 kN: 35.4 / 259, 16.2 / 226, 25.2 / 305, 17.2 / 309
  Energy created none (2 J once). Even links far weaker than a real arm move the rebound a few
  points and let the wheels go further back: the wheel links are not the lever. What is left
  of the three stores above is the cabin's floor path and the lumps' mounts on it, which the
  seat tries (2026-12-04) already showed also carry the cabin in the pole and set the pitch:
  the floor path is the next to measure (the rails' rear legs under the toe pan against the
  reference's frame there, which yields and folds before its stop).
- Against the converted mid-size car at the 56 km/h wall (reduced the same route as the twin,
  9.7 kN/mm against the twin's 10.0; local `rebound2/mid_*`, `twin2pics/pos-mid-S11-56`). It
  shortens its wheelbase as much (213 mm against 209) and crushes deeper (604 against 560 mm),
  yet rebounds at 22.8 % (inside) against the twin's 39.0. At 45 ms it holds 42 kJ against 57:
  cabin 4.3 against 12.1, front_lower 12.6 against 18.9, lumps 10.6 against 14.7. Its mean
  deceleration is 17 g against the twin's 30, and it pitches +4.8 degrees (the node-beam
  reference +5.6, the twin -0.9). Both cars that rebound inside the range pitch; the twin does
  not.
  - Not the front load's height: at 0.3 and 0.6 m behind the nose the twin's load runs 0.20-0.23
    m above its lowest node with its centre of mass at 0.32, the mid-size car's 0.32-0.35 with
    0.43; about 0.1 m below the centre of mass in both. The twin's mass sits lower (about 0.48 m
    above the ground against 0.56; 827 kg in its lowest 0.3 m against 598) and each rear hub
    carries 79 kg against 39.
  - Next, measured before any change: why the twin's rear does not rise (its rear suspension's
    travel and stops and its hub masses against the mid-size car's, through the pulse), since the
    pitch is what takes the load off both references' cabins after the peak.
- No hidden non-yielding body beams: the twin's beams with no compressive yield are only its
  lumps' insides and its hubs' own frames (`lseat`, `lsubframe`, `eng`, `ltransmission`,
  `lfuel`, `hub_*`), carrying 5-69 kN across the floor's cuts.
  - Measured (the same runs' positions, the body's mean height change in mm by band behind the
    nose, nose 0-0.4 m / 0.6-1.2 / 1.6-2.4 / the last 0.6 m; the pitch row is the largest value
    over the whole run, + nose down, so it may come after the pulse):
    - node-beam reference, 60 / 80 ms: -9 / -122 / -74 / +79 and -18 / -142 / -104 / +131 (the
      nose dives, the rear lifts);
    - mid-size car, 72 ms: +20 / +97 / +66 / +24 (the front lifts more, the rear lifts too);
    - twin, 60 / 80 ms: +11 / +48 / +25 / -39 and +12 / +56 / +40 / -24 (the front lifts, the
      rear sinks onto its suspension while its rear hubs rise 23-31 mm).
    So within the pulse the twin's rear goes down where both references' go up. Next: the rear
    suspension's compression against the mid-size car's (which springs and stops the twin's rear
    sinks onto) and its 79 kg rear hubs, then whether the rear lifts when those match.
  - Not the rear hubs' mass: the twin's hubs (49 kg front, 69.3 rear, each plus a 20 kg wheel)
    are fitted from its own reference's node masses within reach of each wheel centre
    (`tools/vehicle-kit/frame_fit.py`, `hub_kg`), and that reference lifts its rear 131 mm with
    them. Nor the nose's direction alone: the mid-size car's front lifts as the twin's does and it
    rebounds inside the range. What is left is the twin's rear sinking 39 mm while the mid-size
    car's lifts 24: the rear suspension's springs, stops and travel through the pulse, measured
    on the two cars side by side.
  - The rear suspension, measured (hub height against the body nodes over it): the twin's rear
    compresses 11 mm at 45 ms and 29-30 at 60 ms, and its rear wheels' beams hold 2.0 kJ at 45
    ms; the mid-size car's rear does not compress (-2 to -3 mm) and holds 0.18 kJ. About 2 kJ of
    the 25 kJ springback difference: a contributor, not the cause. Closed for now under the
    two-tries rule: the springback sits in the cabin floor (12.1 against 4.3 kJ at 45 ms), the
    front structure (18.9 against 12.6) and the lumps' mounts (14.7 against 10.6), loaded by a
    deceleration the twin keeps after its peak (mean 30 against 17 g, the mid-size car crushing
    deeper). The next measurement, when taken up: the front structure's crush force against its
    travel in both cars (force across a cut 0.3 m behind the nose, every millisecond), to find
    the travel at which the mid-size car's force falls and the twin's does not.
- The crush force against travel (the runs' wall force series; travel of the centre of mass
  from its impulse), the 56 km/h wall:
  - twin / node-beam reference, kN at 250, 300, 350, 400, 450 mm: 586 / 591, 681 / 683, 700 /
    698, 706 / 607, 657 / stopped at 441. The two curves are the same to 350 mm; then the
    reference's force falls and the twin's holds.
  - The twin stops 48 ms after contact with 595 kN on the wall and hands back 8.8 kN s as it
    unloads; the reference stops at 52 ms with 340 kN (4.2 kN s), the mid-size car at 60 ms with
    168 kN (5.1 kN s; its force collapses from 604 to 266 kN in 5 ms while it is still moving).
  - So the rebound is set in the last 50-100 mm of travel: the reference's front gives way there
    (its frame folds at 1.2-1.5 m behind the nose and the nose dives), the twin's goes on carrying
    the full force into its cabin floor and lumps' mounts until the stop. Next, when taken up:
    which of the reference's frame beams at 1.2-1.5 m yield between 350 and 450 mm of travel
    (dumps at 40 and 50 ms), against the twin's rails' rear legs there (`b40-b43-b63`,
    `b51-b67`: 40-60 kN, just under yields of 54-115 kN), and whether the twin's rail roots'
    real section folds at that load (a strength from the part's section, not a tuned number).
  - What yields between 40 and 50 ms (350-450 mm of travel; `CRASH_ELASTIC_DUMP` at 140 and
    150 ms, each beam's rest change). The reference: a few beams by much, at the front: its four
    authored ties from the nose's frame to the wheel nodes (`fb-fw`, 185 mm together), the
    engine's beams to the shifter base behind it (`e-sh_b`, 93 mm), its front frame and fender
    beams (40-90 mm a group). The twin: many beams by a little, in its bumper cover (505 mm over
    75 beams), its front body (0.3 m, 169 mm over 26), and its rear floor and trunk lid (2.4-3.6 m,
    600 mm over 100), the rear's own mass decelerating. So the reference's force falls in the
    last 100 mm largely through the nose-to-wheel ties, which have no counterpart in a real car
    and which the kit may not copy (the review's list), and through its engine pushing into the
    tunnel's shifter base. Against its own reference the twin's remaining rebound difference is
    in good part authored. Against the five cars' range it stays out (the mid-size car unloads
    before its stop by another route, its front collapsing at 450-550 mm). Next, when taken up:
    the twin against the mid-size car's front at that travel (what collapses there: engine
    against dash, rails' roots), not against the node-beam reference's ties.
  - What collapses in the mid-size car at 450-550 mm (dumps at 48 and 56 ms after the run's
    start + 100; `CRASH_BROKEN_LIST`: nothing breaks): its hood yields (196 mm over 27 beams at
    0.6 m, mid height), its front body at 0.3-0.6 m mid height (217 mm over 29), and its front
    body, subframe and engine stack low at 0.3-0.6 m give up their elastic energy (about 3 kJ in
    8 ms) while the car still moves forward: the front bends out of line above the rails and
    unloads before the stop. The twin's front at that travel stays in line and carries the load
    into its cabin. Next, when taken up: the twin's front at mid height (hood, upper rails,
    fender rails) against the mid-size car's, the section and strength of what bends there.
  - Correction for cut sums from `CRASH_ELASTIC_DUMP`: the dump has no broken flag, and a broken
    beam's `rest - len` reads as a large force (the twin's bumper-cover fastenings `bpf-b64/b65`:
    65-101 kN on a 6 kN yield, 0 J stored). Summed over beams that store energy (or carry under
    1 N), the loads across cuts at 45 ms are, kN at 0.2 / 0.6 / 0.9 / 1.2 / 1.8 / 2.4 m behind
    the nose: twin 132 / 641 / 547 / 518 / 453 / 377, mid-size car 279 / 373 / 413 / 320 / 286 /
    239, node-beam reference 188 / 505 / 351 / 320 / 236 / 174. The cabin figures above stand; a
    load "below the hub centre at 0.2-0.4 m" in the twin seen first was those broken fastenings
    and is withdrawn. The mid-size car carries 692 kN on the wall at 45 ms and 320 kN into its
    cabin at 1.2 m: the rest stops its front's mass, its engine (251 kg against the twin's 171)
    taking the wall's push directly through the stack.
  - Who is still stopping at 45 ms (mass ahead of the 1.2 m cut from the reduced cars; the wall
    force minus the cabin cut's load stops it): the twin 482 kg ahead, 657 - 518 = 139 kN, 29 g on
    its front and about 56 g on its cabin; the mid-size car 571 kg ahead, 692 - 320 = 372 kN, 66 g
    on its front and about 38 g on its cabin. The mid-size car's front mass (its 251 kg engine on
    its mounts) is still arriving at the stack then (its force peak, 787 kN at 35-45 ms) and
    spares its cabin; the twin's front mass has stopped by then (its plateau from 25 ms) and the
    crushed front stops the cabin alone, at the force it springs back from. So the difference
    with the real-structure car is in the timing of the front mass: how the engine and its
    mounts deliver its momentum to the stack (the twin's engine 171 kg, fitted from its own
    reference, on mounts storing 3.9 kJ). Next, when taken up: the engine's travel relative to
    the body and its arrival at the stack, twin against the mid-size car, through the pulse.
  - The engine's place decides the comparison. The mid-size car's engine stands 0.41-0.49 m
    behind its nose; the crushed nose reaches it by 45 ms (8 mm left) and the wall stops its
    251 kg through the stack (its 787 kN peak). The twin's stands 0.73-0.81 m back, centre 1.07
    m, exactly where its reference's does (0.82 m, centre 1.07: a longitudinal engine set back);
    neither car's crush reaches its engine (closest 371 and 372 mm). So the mid-size car's way
    of unloading before its stop comes with its layout and is not one the twin can follow, and
    the fair comparison for the second twin's rebound is its own reference: the same curve to
    350 mm, then the reference's force falling through its authored nose-to-wheel ties and its
    engine-to-shifter beams. The twin's engine travels back against its rear 105 mm at 45 ms,
    the reference's 44 (its body ahead of the engine shortens less).
  - So the second twin's five rebound rows sit with the reference's authored beams like its
    other open rows: for the owner's decision on the review's exemption list, beside the door and
    pitch rows already there. Closed here under the two-tries rule; nothing in the car changed.

### The mid-size twin on all ten crashes (2026-12-06)

`ref_range.py` takes `RANGE_CRASHES` (unset: the six as before). The four crashes the card had
left out (wall 40, offset 40, pole 20 and 56 km/h) were run on the adopted build's eight meshes
(`out/kit/floors/mid_cs`) and on the five reference cars (local `out/kit/ref/*`), with the
anti-roll bar's series rule on as the card is scored (`RUBBLE_SERIES_BAR=1`). Over the ten
crashes: 113 of 121 rows inside the five cars' range, 118 counting the meshes' own spread; no
crash creates energy (the most 5.7 J, 0.03 %, the 20 km/h pole on one mesh). Out:
- 20 km/h pole: struck door 39.9 mm (references 13.3-27.9), cabin width 135 mm (1.3-114).
- 56 km/h pole: peak deceleration 18.1 g (19.6-39.2).
- Inside the meshes' spread: rebound in the 40 wall (26.4 against 28.2-36.3) and the 20 pole
  (41.0 against 19.2-39.9), seam opening in the 80 offset, door in the 32 pole, peak
  deceleration in the 80 pole.
- A first scoring of these four crashes ran without the series rule and showed energy created
  in both poles (0.2-0.4 %): the suspension's stored energy jumping as a wheel lands with its
  axle partner compressed (the twin's 56 pole: 2302 -> 2718 J at 280-288 ms), the bar switched
  on in one step (`explicit_bar.rs`), the mechanism the series rule removes. With the rule: 0 J
  on every mesh. Not a new wheel fault; a crash run for the card sets `RUBBLE_SERIES_BAR=1`.

### The mid-size twin's side in the poles (2026-12-06)

- Against its own reference the twin's pole rows are close at 32, 56 and 80 km/h (cabin width
  259 against 262, 634 against 775, 929 against 1026 mm; pole force the same curve, peaks
  135-156 kN against 136 at 20 km/h and 169-195 against 186 at 32). The rows out of the five
  cars' range sit where the reference itself is at the range's top. At 20 km/h the twin's cabin
  narrows 135 mm at its peak against the reference's 96, but its residual is the same (38
  against 41 mm): the excess springs back. The meshes' two layouts agree (125-139 mm); the
  "d" layout's door gauge reads 46-49 against 31-34.
- The gauges sit on the body node nearest the same place by one rule. On the plain layout the
  twin has no body node within 143 mm of the reference's cabin-width place (its node is inboard
  and forward), on the "d" layout one within 45 mm, and both read the same: not a gauge artefact.
- `kit_stiffness` gains a side case (`KIT_SIDE=DIR`, a measurement on stderr and files, the
  table unchanged; `KIT_SIDE_ENERGY=DIR` writes each spring's energy): the far side held, a
  254 mm plate on S13's pole line moves every left node it covers, door and body, 1 mm in. The
  twin's side is 18-30 % softer elastically (866 and 737 N/mm against 1053). The twin stores
  31 % of the energy in the front door's ties to the body (latch side), the reference 11 %; the
  reference stores more in long body members from the B-pillar's foot to the floor's middle and
  to the roof. With 3-4 nodes under the plate, this points at where to look, nothing more.
- Followed up, part by part; nothing names a cause:
  - The front door's ties to the body: the same count and strengths (hinges 40 kN, latch
    50 kN); the twin's latch is stiffer (9.6 against 6.6 MN/m), its upper hinge softer (5.1
    against 7.5), its contact supports 15.8 against 18.5 MN/m.
  - The body members leaving the B-pillar's region (left of 0.55 m, 0.35 m about it), each
    weighted by its sideways stiffness: inward to the floor and roof 34 and 27 MN/m on the two
    layouts against 30; fore and aft alike.
  - Masses: the doors 31.1 and 26.5 kg against 32.3 and 28.5, the left side within 0.5 m of
    the pole 79.5-81.3 kg against 80.4, body 688 against 702.
  So the 40 mm of extra springback at 20 km/h is in no single member or mass these measures
  see; the rigid plate's 18-30 % is over 3-4 nodes and layout-sensitive. Closed under the
  two-tries rule: the three pole rows stay open, recorded as the twin's at its reference's
  edge of the range (its residuals match), not chased further without a new measure (a
  distributed side load, or the 20 km/h pole's node displacements, twin against reference,
  through the peak).
- The new measure, taken (`crash_outlines --positions`, the 20 km/h pole, the plain layout
  against the reference; each left/right body node pair's narrowing at the gauge's peak, 65
  and 70 ms): the two sides give in different places. The twin's lower side behind the pole,
  sill to floor height, narrows 121-134 mm (the reference 55-94); the reference's roof rail
  behind the pole 116 mm (the twin 29). The members crossing a plane 0.3 m left of centre
  within 0.7 m of the pole, by their sideways stiffness: floor 16.9 and 22.0 MN/m on the two
  layouts against 25.2, roof 22.0 and 21.3 against 18.0. Across the car (`plane_strength.py
  --across`) the twin's strength is the reference's or more from 0.15 m in, 50-70 % of it in
  the outer 0.05-0.10 m. In the summaries at the pole's plane the sills match (815 against
  about 830 mm2), and so do the front door with its beam (964 against about 950); the reference
  cuts 2,400 mm2 more of seat frame below 0.6 m, which its reduction carries as trim (above,
  8.7 of 68 kg as steel), so not in the crashed car. Lead left: the floor's cross-car
  stiffness near the pole in the reduced car (the twin's fewer floor members across the plane,
  12 and 18 against 17), the reduction's node placement rather than the fit's steel.
- That lead, followed: the reference's tunnel node pair at z -1.11 (between the seat cross
  members, its floor diagonals' hub) is declared on the twin (`declared_tunnel_c_0`), but the
  plain layout drops 20 of its 61 declared points (no node within 2 cm), that one among them;
  the "d" layout (`FE_DECLARED_FIRST=1`) keeps all 61 and is the layout whose pole door is the
  softer (46-49 mm at 20 km/h). Holding them as well (`FE_DECLARED_HOLD=1`, four meshes, local
  `out/kit/diag/hold`): the tunnel node stands, and the poles move away from the references
  (20 km/h door 46-49 mm, width 145-158; 32 km/h width 284-300; 56 km/h peak deceleration
  16.5-16.9 g; no energy created). Not adopted. So the tunnel node is not what softens the
  side, and the plain layout, which drops it, is the stiffer of the two in the poles. The pole
  rows stay open; what is left untested is why a layout on the reference's own node sites
  ("d") is softer at the side than the reference on those sites: the twin's chords between
  them (its own steel), part by part at the B-pillar's foot and the front door's lower edge.
- On the "d" layout the twin's nodes sit on its reference's sites, so the beams between the
  same node pairs compare one for one (82 of the reference's 121 body beams within 0.6 m of the
  pole matched; summed yield 1614 kN against 1508). The floor's chords are the weak ones: the
  floor cross member to the tunnel 1 against 55 kN, the floor to the sill 1-5 against 14-22;
  the twin is stronger on the B-pillar's own chords (153 against 3 kN). The pattern of the
  reference's seat bases (body in its reduction, rails and feet tying floor, tunnel and sill),
  as the crossover's entry above found. `SEAT_BODY_GROUPS` on the mid-size recipe (local
  `out/kit/recipe_mid_sb.json`; a measurement: the fit's 0.1 kg centre seat bracket, which
  nothing comes within a bracket's length of, left out so the build passes; `kit_fit` stops on
  it otherwise), eight meshes, the ten crashes: 111 of 121 (117 with the meshes' spread)
  against the adopted build's 113 (118). 20 km/h pole: cabin width 127 against 135 mm, the door
  44 against 40; 56 km/h deceleration 18.7 against 18.1 g; the 32 km/h pole's rebound goes
  out (31.8 %, range 9.4-28.5). Not adopted. Two tries on the side (the held layout, the seat
  frame), both closed: the pole rows stay open for the owner, the twin at its reference's edge.
- Pictures of the two pole crashes the open rows come from (`drawn_sheets.sh`, the drawing
  with today's defaults, local `out/kit/sheets/mid_rims`; the folder `mid_cs` still holds the
  drawing cached before those defaults and shows tears at rest that the current one does not),
  looked at: both cars wrap the pole the same way and by about as much in the top views. What
  differs is the roof: the twin's creases across its middle at 20 km/h (60 ms and after) and at
  56 km/h tears behind the windscreen, with spikes standing up from its skin; the reference's
  roof stays smooth while its struck door and B-pillar fold. The 56 km/h twin's hood also opens
  at its front edge at the end. So the twin's roof skin buckles where the reference's carries
  the load whole (its roof rail moved 116 mm at the 20 km/h peak, the twin's 29): the next
  look is the roof's panel and bows, steel and chords, twin against reference.
- The roof, followed: along the car its steel matches at the pole's stations (panel 1093-1166
  against 1063-1142 mm2, the bow at the pole 943 against 849, the side rails 658-872 against
  687-861); across it, the reduced cars' body beams above 1.1 m crossing planes at 0, 0.3 and
  0.5 m from the centre are as strong or stronger on the twin (1.2-1.8 m behind the axle: 65,
  113-123, 63-89 kN against 54, 111, 53). So the creases are the twin's roof sagging, not a
  weak member: its roof drop in the 56 km/h pole is 131 mm against the reference's 58 (the five
  cars 50-275, inside). Where the reference holds its roof up and lets its rail come in, the
  twin's roof comes down: a load-path difference with no part this measures as different.
- One chord was far apart on the reference's own node sites: across the B-pillar at belt height
  (0.80, 0.77, -1.57 to 0.75, 0.74, -1.68), 153 kN on the twin against 3. The steel there is
  close (0.6-0.9 m band, left side: the twin's B-pillar 1587-1673 mm2 and side outer 307-380
  against the reference's three B-pillar sheets 1295-1495 and side panel 269-279), so the chord
  is how the reduction shares one section between the pillar's nodes (which of them a cell's
  steel goes to), not the fit. Every lead on the pole rows now ends in the reduction's chord
  sharing or is closed (door ties, B-pillar members, masses, floor members, the tunnel node, the
  seat frame, the roof); the rows wait on the owner with the twin at its reference's edge.
- The bound on that: the twin's body on its reference's node sites and no others
  (`FE_DECLARED_FIRST=1 FE_DECLARED_ONLY=1`, one mesh, local `out/kit/diag/donly`; 373 nodes
  against 429): the 20 km/h pole's cabin width comes in (113 mm) but its door goes to 60.6 mm
  (reference 27.9), the 32 km/h door 100.5, and the frontals' roofs fall (56 wall 191 mm, 64
  offset 257; reference 1 and 14). The twin's steel on the reference's layout alone is far from
  it: its own extra nodes carry it. Not the way to the pole rows.
- The 56 km/h pole's roof tear and spikes in the pictures: no beam breaks in that crash, the
  twin's or the reference's (`CRASH_BROKEN_LIST`, 0 and 0), and the two binding switches waiting
  on the owner (`FE_BIND_SHEET_AMP=8`, `FE_BIND_NEAREST=0.9`) leave its sheet byte for byte the
  same. So they are the roof's own skin nodes buckling as it sags (131 mm), drawn at the
  reduction's node spacing: the drawing follows the physics there, not a binding fault.
- An independent review of the weak floor chords (the expert model, given the code and the
  measures): the premise was wrong. Those chords are diagonals whose yields come from the
  along-car cuts (`strength_wire.rs` `along_car`, `partition`), so they carry tunnel and sill
  steel credited by which chord is nearest and whether a cut reads a cell or strips; the twin's
  same steel lands on neighbouring chords, and its truly lateral floor chords are the stronger
  (26.5 against 7.6 kN). And yields do not set the elastic response: springs come from the
  nodes' mass budget (`fit.rs`: Σk/m ≤ 8.5e6 s⁻², each beam at its fuller end's share).
- So the springs, measured (local `out/kit/diag/side/budget.py`, `pernode.py`; body nodes left
  of centre within 0.4 m of the pole line): the floor band (below 0.45 m) weighs the same, 39.6
  and 40.5 kg against 41.2, but holds 102 and 108 MN/m of springs against 124 (k/m 2.6 against
  3.0e6 s⁻²), sideways 28.3 and 32.8 against 38.5: 15-26 % less, the static side case's 18-30 %.
  The cause is one node: the floor node beside the tunnel at the front seat's feet weighs
  11.85 kg against the reference's 6.24 at the same place, and its beams are capped by their
  lighter ends, so its mass buys nothing (2.35e6 s⁻² against the 8.5e6 cap). Of its 11.85 kg,
  7.5 is one riding-mass box (`cellmass.py`): `fit_lumps.py` writes the riding mass (seats,
  trim, interior) per 0.5 m cell (`RIDE_CELL`) as one 10 cm box at the cell's mass centre,
  bonded to the nearest metal, so a whole cell's 7.8 kg sits on one node where the reference's
  seat parts spread it over the cell's nodes (on that node 0.4-0.9 kg each from seat rails,
  cross members and cushion). The mass is in the right cell and in the wrong node: the
  stiffness the reduction buys with mass goes where the mass is.
- Tried (local `out/kit/diag/ridecell`; the design's riding mass refitted per 0.25 and 0.15 m
  cell, everything else the adopted design's, whose 0.5 m refit reproduces the summary byte for
  byte; eight meshes, the ten crashes, the series rule): 111 and 107 of 121 against 113 (118,
  118, 115 with the meshes' spread), no energy created. The 20 km/h pole: door 36.8 and 41.5 mm,
  width 141 and 129 (adopted 39.9, 135). The floor's springs barely move (102 -> 103-104 MN/m):
  the node beside the tunnel still carries 10.5 kg, because with finer cells the seat's mass
  still lands on the nearest node and the twin has no tunnel node near the pole (the
  reference's, 9 kg, shares it). That is the node layout, which the held and declared-only
  layouts above already tried. Not adopted; `RIDE_CELL` stays 0.5. Two tries on the springs
  (the ride cell, the layouts): the pole rows stay at the reference's edge, for the owner.

- Two more tries at spreading that node's mass (2026-12-07; local `out/kit/diag/rideeven`,
  `ridehalf`; eight meshes, the ten crashes, the series rule):
  - `FE_RIDE_SPREAD=even` (riding lumps' weights nearest uniform instead of least moment) does
    nothing here: the twin has no riding lumps (`reduce_report.json` `mass.riding` is empty).
    Its seat and trim mass is plastic trim, and each of its nodes goes to the nearest coarse
    node. Both cars' crashes are byte for byte the same with it.
  - Each riding box up to its cell's half (0.25 m instead of 5 cm, about its mass centre;
    a cell lighter than the larger box's plastic keeps the small one, so the mass is exact):
    the 20 km/h pole improves (door 33.9 mm, width 116 against 41.3 and 139), but the 32 and
    56 km/h poles open the door much further (92.7 and 317 mm against 60.6 and 187; ranges to
    55.4 and 258), and the score falls to 109 of 121 from 114. The seat's mass held near the
    tunnel is part of what keeps the floor from folding in the faster poles. Not adopted;
    no switch kept.
  - Three tries on the one node (cell size, layouts, the spread): the pole rows are the
    owner's call, as above.

- All ten crashes drawn, twin beside reference (2026-12-07; local `out/kit/sheets/mid_all`, the
  drawing with inserts and wheels): the frontals crush alike and both cars wrap the pole alike.
  Three differences by eye. (1) The poles' roof, as above (at 80 km/h spikes stand from its
  skin). (2) The front cover in the walls and offsets breaks into many loose shards where the
  reference's cover breaks into a few. The twin's front opens no fastening, breaks no beam and
  loses no part in any frontal (the reference breaks 1.3 % of its front's beams and opens one
  fastening at the 64 km/h offset), and its front groups are the reference's (the beam its own
  bolted group, the radiator support body), so it is not the subcompact's module boundary. So
  it is the drawing, but not its patches binding apart: the cover's four drawn pieces are all
  over the skin and are bound as one sheet field (`bind_pieces`, scale 1.12; 16 vertices out of
  the skin's reach on the part's nodes). What tears is that field following the cover's
  crushing nodes. Measured (`fe_bind_check` film logs): not stretch (the 56 km/h wall's paint
  p99 1.12, max 1.53 against the reference's 1.18, 1.63). It is the drawing passing into the
  barrier while the nodes do not (deepest node 0 on both): at 60 ms the twin's drawn panels go
  89-129 mm into it at the 80 km/h wall and every offset (fenders and the radiator support:
  S11-80 129 fender_r, S01-40 89 radiator support, S01-64 100 and S01-80 105 fender_l; the walls
  at 40 and 56 km/h 57 and 66, the beam), against the reference's 5-58; both 0 at the end. Past
  the 7 cm bar during a crash. The drawn front corners reach ahead of what the collision skin's
  nodes hold: a paint-against-skin finding, for the generator (which skin triangles are missing
  or set back at the fender and radiator support's front corners), not yet fixed. (3) At the 80 km/h wall the twin's doors and
  rear quarter ripple; the reference's stay smooth.

### A mirrored pair fitted alike: the right fender (2026-12-06)

The at-rest sheet beside the reference, looked at close (local `out/kit/diag/drawn`, Blender
renders of the drawn mesh alone; the bound drawing equals it at rest to 0.0014 mm): the hood,
fenders and front cover are smooth with today's drawing defaults; their shut lines read 2.5-6
mm rough at the 90th percentile (`rough.py`). One fault was the fit's: the right fender was
fitted as one flat panel, 40 mm off its own sheets at the 95th percentile (failing the 25 mm
bar), the left as eight panels at 8.2 mm. A pressed part's patches are grouped by the car axis
their faces' normals are nearest; a band of faces near 45 degrees stays one patch on the left
(568 triangles) and splits in two on the right (381 and 287), each under `PATCH_SHARE` (2 %),
so both were left out and the panels form fell short.

- `fit.py` `FIT_MIRROR_FORM=1` (off by default): a left and right piece of one catalog part
  where one side passes the bars and the other does not: the failing side also tries the
  passing side's fit mirrored across the car (a grid's columns reversed so its cells keep their
  facing), kept when it lies nearer its own sheets. On the mid-size reference it changes only
  the right fender: eight panels, 9.4 mm at the 95th percentile on its own sheets.
- Measured (eight meshes, the ten crashes, the series rule; local `out/kit/diag/mirrorform`):
  114 of 121 inside the five cars' range against 113 (118 both counting the meshes' spread),
  the 80 km/h offset's seam row now inside; no energy created; the pole rows as before (20
  km/h door 41.3 mm, width 139). Adopted in the mid-size recipe (`recipes/midsize.json`, base
  fit), which rebuilds the measured design exactly. The committed `kit_midsize.json` is not
  refrozen here.
- The front cover's openings drawn empty: the insert rule (`kit::drawn_insert`) drew nothing on
  a cover whose openings exceed `MOST` of its view from outside, then a quarter; the mid-size
  twin's front cover is a third openings seen from ahead (grille, lower grille, fog lamps:
  4479 of 13825 cells), so none got an insert and the radiator support and the beam's post
  stood in them (the slats seen in the grille were the radiator support). `MOST` is now one
  half, the "mostly missing" cover it is there to reject. Drawing only: the summary's
  `model.json`, `nodes.f32` and `tris.u32` byte for byte the same; the rest sheet (local
  `out/kit/sheets/mid_ins`) shows the grille, lower grille and fog lamps dark as the
  reference's. Left: the fog lamps' rims are rough, the rims are plain discs, the hood's front
  edge waves a few millimetres.
- The wheels: a kit car's wheel was drawn as its closed cylinder with two flat discs on the
  face, a grey drum beside the reference's open wheel. Now (`KIT_DRAW_WHEELS`, on; `=0` draws
  the drum) each is the generated cars' own lathed tyre and five-spoke rim
  (`engine_vehiclegen::parts::tyre`, `rim_alloy`), sized from the wheel's box (rim 0.62 of the
  diameter, 0.85 of the width), named as before so they turn with the raycast wheels. Drawing
  only (the summary's physics files byte for byte the same); the sheets (local
  `out/kit/sheets/mid_wh`) show them riding with the car through the 20 km/h pole. The
  reference's are dark steel wheels: a style, left as is.

### Drawing clean-up: the openings' comb (2026-12-07)

The owner, looking at the crash sheets: the twin's drawing has jagged edges that make a
realistic crash look wrong; list and fix the obvious ones. First, a caution: the ten-crash
sheets first sent today reused a reduced car cached at 2026-12-06 05:59, before the drawing
fixes (`out/kit/sheets/mid_all`); re-rendered with today's drawing (`mid_now`) the sides,
doors and shut lines are clean. What remains, easiest first: the openings' comb edges at
rest, dark wavy shut lines, the headlamp drawn as paint, a member's drawing poking through the
cover in the offsets, inserts hanging loose in crashes, the cover and fender corners' slivers
(their drawing 9-13 cm into the barrier, above), and the hood's rear corner lifting.

- The comb along every grille and fog-lamp opening: the dark insert (`kit::drawn_insert`) is
  built on its own 8 mm projection grid, so its outline was a hard staircase, and its rim lay
  on the cover's surface where the cover curls in at the opening's lip; the two drew
  interleaved. Setting the rim back 4 mm alone did not change the picture. Now the insert's
  outline is smoothed along itself as the cover's is (`smooth_outline`, six passes) and its rim
  stands `RIM_BACK` (1 cm) behind the cover. The rest view's comb is gone (local
  `out/kit/sheets/vis2`, `out/kit/diag/visual_list`); a faint ripple stays on the cover's own
  top edge. Drawing only: the summary's `model.json`, `nodes.f32` and `tris.u32` byte for byte
  the same.
- The shut lines' dark bands: each fitted grid stops a cell or two short of its panel's edge, so
  the drawn gaps between parts were 2-6 times a real shut line's 3-5 mm (`gaps.py`, local
  `out/kit/diag/visual_list`; medians: hood to cover 28 mm, hood to headlamp 27, headlamp to
  fender 24, fender to cover 19, doors 8-9). `kit::drawn_stitch::shut_lines` (on by default,
  `KIT_DRAW_SHUT=0` turns it off) narrows them to `SHUT_GAP` (4 mm), three rounds, over the
  painted panels and the lamps (a lamp drawn as its physics mesh gets a copy to move). Tried in
  steps, each looked at: moving straight toward the other edge bent the hood's front edge down
  onto the cover (a pale frilled lip, a spike at the A-pillar's foot); within the panel's own
  surface it still frilled where one part laps over another; side by side only (the other
  edge's offset along the panel's normal at most half the way across) the hood's lip went, but
  the cover's narrow strip above the grille pulled its opening's edge across itself toward the
  hood; outward only (away from the panel's own triangles) that went too. Now hood to fender 4.5
  mm, hood to cover 7.4 (median), fender to door 6.8; the rest view's lines thin and continuous,
  no frills or spikes (local `out/kit/sheets/vis6`). Drawing only: the summary's `model.json`,
  `nodes.f32` and `tris.u32` byte for byte the same.
- The grey bar through the cover in the offsets: nine pieces of the radiator support and the
  bumper beam's ends had no body node within 0.27-0.53 m (third nearest); bound to the body's
  far nodes, their drawing was extrapolated 0.23-0.29 m past the crushed cover at 60 ms in the
  64 km/h offset (`poke.py`, local `out/kit/diag/visual_list`). A kit car's hints now carry
  `bind_nearest: 0.9` (`Hints::bind_nearest`, `kit_hints.py`, `kit_car::hints`): such a piece is
  drawn on the bumper group's nodes when they are nearer than 0.9 of the body's. The shipped
  sedan has no hints and is drawn as before (`FE_BIND_NEAREST` still overrides). Drawing only:
  the car folder differs from the one before only in which part's flexbody row names those
  nine meshes (local `out/kit/sheets/vis7`); the rest view as before.
- The lamps drawn in the body's paint: a fitted lamp is an outer piece, so it took the paint and
  the headlamps and tail lamps read as holes in the car. Now (`KIT_DRAW_LAMPS`, on; `=0` paints
  them) a lamp is drawn in the opaque lamp material, light grey in front and red behind (the
  generated cars' lens tints), and still bound as a painted panel; the page's loader reads a
  `tail_lamp_*` mesh as a rear lamp. Drawing only: the summary's `model.json`, `nodes.f32` and
  `tris.u32` byte for byte the same (local `out/kit/sheets/vis8`).
- Tried and not kept: the grille insert drawn in its cover's own mesh, so one field binds both
  (the cover and the insert are each a volume fit over the bumper's 20 nodes, with kernels grown
  for their own vertices). No visible change: the sawtooth along the grille's top in the 64 km/h
  offset's end is the cover's own narrow strip folding (cover and insert coloured apart, local
  `out/kit/diag/visual_list/inscol`), the insert only follows it.
- Looked at and left: the light-grey plate in the lower opening after the offsets is the bumper
  beam showing through the crushed cover, as the reference's does; the hood's rear corner
  lifting is the hood's own fold drawn by its 26 nodes, its edge 15-22 cm from the nearest
  (`out/kit/diag/visual_list/hoodcol`); the windscreen's edge standing proud of a bent A-pillar
  at the offset's end is the pane bound to its ring within the glass bound (V3), which keeps it
  flat.
- The windscreen lifting off its frame (the owner, from the 64 km/h offset's top view: it looks
  like a sheet resting on the car, where the reference's warps with its metal; a bonded
  laminated screen is held at every edge and bends and cracks inside it). Bound on its ring
  alone within the glass bound, the twin's screen is fitted over 9 frame nodes (the reference's
  12, with cowl nodes under its middle) and stays nearly flat: at 60 ms its edge moves from the
  drawn frame round it by 42 mm (median; 95th percentile 91), the reference's 23 (88). A kit car's
  hints now carry `screen_sheet` (`Hints::screen_sheet`, `bind::DrawOpts`; `FE_SCREEN_SHEET=1`
  for any car): the laminated windscreen is bound as the painted body is, a sheet over its
  part's skin nodes, and keeps its ring's deform group (it still cracks when its frame
  deforms). Its edge now moves 0.7 mm (16) at 60 ms in the 64 km/h offset and 0.7 (10) at the
  56 km/h wall; the top view warps with the frame and the wedge above the A-pillar at the end
  is gone; the rest view the same. Drawing only: the car folder differs from the one before
  only in its `.rskin` and bind report (local `out/kit/sheets/scr1`). The tempered side and rear
  panes keep the ring rule.
- The fenders' front corners in the barrier (10-12 cm at 60 ms in the offsets and the 80 km/h
  wall, the nodes 0-3 mm): the fender's front 12 cm is drawn by body nodes a median 27 cm away.
  The reference holds its fender there by three clips to the front cover, a bolt to the headlamp
  and two top-flange bolts to apron brackets; the twin by its rear and one low front bracket
  (the kit bolts a bolted piece only to body). Two tries, neither kept: (1) the fender bolted to
  every bolted piece it touches (four to the cover, four to the lamp): the corner 103 -> 58 mm
  in the 64 offset but 121 -> 112 at the 80 wall, and the card 111 of 121 (the 40 wall's
  rebound, two offsets' seam opening and the fastening count out); (2) one bolt to the lamp at
  the corner, as the reference's: the card unchanged (114) and the corner unchanged (102 mm).
  Neither places a node at the corner. Left open: the left radiator-support arm is fitted 2.6
  cm below the right and misses the fender by 36 mm, so the left fender has no top-front hold at
  all (the right has one at the reference's place); a fit matter (local `out/kit/diag/boltf`,
  `boltl`).

### The page's mid-size twin refrozen from its recipe (2026-12-07)

The committed `data/kit_midsize.json` (2026-12-04) predated two recipe changes adopted since:
the 8 mm drawn grid (`fit_env` `FIT_DRAW_CELL`) and the right fender fitted as its mirror's
form. The page's twin (`vehicle_gen_rig kit_midsize`) was built from it, so it showed the
coarser drawing (cracks along panels at rest) and the older fit, not the car measured at 114 of
121. Refrozen with `twin_recipe.py recipes/midsize.json REF OUT --ref-coarse ... --groups ...
--freeze`: `fit0.json`, `fit.json` and the lumps SAME as the measured run's, the design byte
for byte. `gen_summary kit_midsize` against the measured summary: `nodes.f32`, `tris.u32`, the
drawing's `.glb` and `looks.json` byte for byte, `model.json` equal apart from the name. The
design is 11.5 MB, most of it the drawn grids, past CI's 5 MB limit for a raw file: the freeze
now writes the design without its grids (1.9 MB) and the grids in `kit_midsize_draw<k>.json`
(at most 4 MB each, keyed by the JSON pointer of the object that held each), and
`kit/wholes.rs` puts them back; `gen_summary kit_midsize` from the split files is byte for byte
the one from the single file. The wasm crates do not reach the kit, so the page's download does
not grow. `bind.rs` passed the 1000-line limit with the
drawing hints, so `DrawOpts` and the bumper rebinding moved to `bind_draw.rs`.

### The left radiator-support arm: a mirrored bracket classed alike (2026-12-07)

The left arm was fitted 2.6 cm below the right and missed the fender by 36 mm, so the left
fender had no top-front bolt. Cause: the two fender-top brackets of the tie bar are one mirrored
pressing (centroids mirrored within 1 cm, both 0.018 kg) named for different parts in the
reference, so the left went to the upper rail; the right arm had 3 sheets and the left 2, the
left upper rail 9 and the right 7. The base fit pairs mirrored sheets (`FIT_MIRROR`,
`kit_geom.mirror_classes`), but a part fit's env does not include the base's, so the upper rail
and radiator support's own fit never did. The recipe now gives that fit `FIT_MIRROR=1` with
`MIRROR_CENTROID=1`: both arms 3 sheets, their tops 0.828 and 0.829 m, both upper rails 8, and
the left fender bolted to its arm as the right is. Card: 114 of 121 (118 counting the meshes'
spread), the same rows in and out, rows moved by under 2 %; no energy created; the sheets the
same by eye (local `out/kit/diag/armmirror`, `out/kit/sheets/arm`). Frozen again; `gen_summary
kit_midsize` equals the trial's summary byte for byte (`model.json` apart from the name).

### The front cover's sawtooth in the offsets: bound as a sheet, not kept (2026-12-07)

Second try on the sawtooth along the cover's grille strip (the first, the insert drawn in the
cover's own mesh, changed nothing). `FE_BIND_SHEET_AMP=8`, so the cover is drawn on its skin's
sheet rather than as a volume fit over the bumper's nodes: in the 64 and 80 km/h offsets it tears
dashed seams across the cover and makes its corner jagged, where the volume fit stays smooth
(local `out/kit/sheets/amp8b` against `out/kit/sheets/arm`). Not kept. By the two-tries rule
this stops here: the strip's fold is drawn by the bumper's 20 nodes, so a smoother fold needs
nodes or a binding that follows the cover's own surface between them, a design question
rather than a switch.

### The roof's front edge over the windscreen: not the outline smoothing (2026-12-07)

The roof-front "dots" seen from above are a staircase along the line where the windscreen
meets the roof (8 mm steps, at rest, the same before and after the windscreen was bound as a
sheet). A panel's trimmed outline is smoothed with 6 λ/μ passes, and a shallow line's flat runs
are 8-12 cells long, so the passes were the first suspect. With 24 passes (a measuring knob,
not kept) the drawing changed elsewhere (about 920 pixels of the top view) but that edge not
at all: the windscreen's outline is smoothed the same way, so the steps are most likely where
the windscreen's and the roof's faceted surfaces cross at a shallow angle (local
`out/kit/sheets/outline24`, `out/kit/diag/outline`). The physics is unchanged either way.
Next, if it is taken up: measure the windscreen's top outline against the roof's front edge
(gap or overlap per point), and either trim the screen to end under the roof's edge or lay its
top edge on the roof's surface, as the insert's rim was set behind the cover.
- Measured (the drawing's `.glb` of the frozen design; local `out/kit/diag/outline/screen_roof.py`):
  every one of the windscreen's 82 top-edge outline points lies outside the roof's surface, 2.2
  to 8.7 mm above it along the roof's normal (median 5.0, 95th percentile 7.9), jumping between
  about 2.5 and 8 mm from point to point: that uneven edge standing proud of the paint is the
  staircase seen from above. A bonded screen's top edge sits under the roof's front flange (a
  moulding covers it). The fix this points to, drawing only: a pane's outline points lying over
  a painted outer panel within a few millimetres are laid just under that panel's surface (and
  the row inside them eased to meet), as the insert's rim was set behind the cover; then the
  same measurement must read every point below the roof.
- Tried and not kept (second try): every glass piece's outline points lying over a painted outer
  piece within 12 mm laid 1.5 mm under its drawn surface, the ring inside them following by half
  (a kit drawing pass). Measured, 93 of the windscreen's 107 top-edge points went under the roof
  (14 in three clusters stayed up to 7.6 mm proud), physics byte for byte the same; but from
  above the edge stays stepped and the glass's bend down under the roof draws dark notches
  along it (local `out/kit/sheets/tuck`). So the staircase seen is the roof panel's own front
  outline over the glass, which 24 smoothing passes did not move either: its points there are
  likely not plain outline points (where patches or outlines touch, `smooth_outline` leaves a
  point with other than two outline neighbours). By the two-tries rule this stops here; next,
  count the roof's front-edge points by their outline neighbours before any change.
- Counted (local `out/kit/diag/outline/roof_edge.py`): 744 of the roof panel's 752 front-edge
  outline points have exactly two outline neighbours (8 have four), so `smooth_outline` does
  reach them; the steps that 24 passes leave are then not the outline's but most likely the
  shading of the grid rows where the roof's front flange bends down under the glass (each row a
  flat strip at its own angle). Next, if taken up: render the roof alone with flat and smooth
  normals to tell shading from outline, before any change.


### The fender's front tip drawn into the barrier: reach measured to the skin's surface (2026-12-07)

The paint finding left open in the ten crashes (drawn front corners 89-129 mm into the barrier at
60 ms, past the 7 cm bar, while every node stays out). `fe_bind_check` gains `FE_PROBE_AT="x,y,z;..."`
(also probe the vertex nearest each rest point, deep or not), so one place is compared between the
two cars. The 80 km/h offset, the left fender's front corner (0.76, 0.80, 0.49):
- Both cars have the same nodes there (a body node 8-9 cm away, a hood node, a bumper node), and the
  reference binds its body paint with weights as large (Σ|A| 2.5 against the twin's 2.3). What
  differs is where the skin is: the twin's body skin has one outer triangle over the fender's wheel
  arch (its rear corner 0.57 m back) and none at the fender's front; the reference's body skin has
  none on the fender at all. So the twin's corner was drawn by the sheet from that triangle (its
  node 9 cm away weighted 0.05, a node 0.57 m back −0.61): as the crush shortens the fender, the
  extrapolation carries the tip forward, 102 mm into the barrier. The reference's corner is out of
  its skin's reach and drawn from its own near nodes (largest negative −0.06).
- The sheet's reach (V10) is measured against the hull of all the part's skin nodes, which for the
  body spans the car, so the corner counted as within reach. `Hints::reach_surface` (a kit car's
  hints set it; `FE_BIND_REACH_SURFACE=1`) also measures it to the part's skin surface (its nearest
  outer triangle): past `SURFACE_REACH_M` (5 cm) beyond the part's nodes, blended over 10 cm, the
  vertex takes the part's volume fit. The left fender's front: 365 vertices on the part's nodes
  where the hull's reach put 108. Seconds of the twin's bind, no new nodes.
- Measured (60 ms, deepest painted vertex, local `out/kit/sheets/arm`, `reach`, `reach5`): with the
  sheet's own reach constants (10 cm, full at 25) the 80 km/h offset 102 → 94 mm, the wall 108 →
  103; at 5 cm 69 and 82, the 64 km/h offset's fender out of the top piece (87 mm, the radiator
  support's). The 40 and 56 km/h walls, the 40 offset and the 32 km/h pole unchanged. Paint stretch
  p99 within 0.03 everywhere (1.22 → 1.25 at 56 km/h), the 80 km/h wall's worst triangle 1.74 → 2.35.
  Looked at, old beside new: the flap of fender paint that crossed the left headlamp at 80 km/h is
  gone, the hood's torn edge by the windscreen curls less, no new tear; the offset the same by eye.
  Adopted. Drawing only: every JBeam file of the twin byte for byte the same (the page's
  `kit_midsize` differs only in its `.rskin`), the default build equal to the measured one file for
  file, the shipped sedan's folder byte for byte the same (it has no hints).
- Left over the bar: the 80 km/h wall's right fender (82 mm) and the 40 km/h offset's left radiator
  support (103 mm; structure, not paint: `bind_nearest` leaves it on the body, whose nodes are
  nearer than the bumper's). The fender's front has no skin of its own on either car, so a skin
  triangle there is the generator's lever if the tip is taken further; the twin's hood also has its
  two rear corner nodes on the body's skin (its own skin 0.29 m from its panel's rear corners at p99,
  the reference's 0.02; covered for contact by the body's).
- The 40 km/h offset's left radiator support (103 mm), probed at its lower corner (0.28, 0.22,
  0.73) on both cars: neither has a body node within 0.30 m, both draw it by the volume fit with
  Σ|A| 2.4-2.5. The reference's field leans on a centreline node low at the front (0, 0.33, 0.39),
  which stands on its exhaust manifold's mount (the twin has no steel within 8 cm there, and the
  kit does not copy nodes the reference puts on its exhaust, as above); the twin's leans on the
  left rail node that swings 0.2 m outward and on the right side's 0.84 m away. So it stays a
  drawing of a member with no node near it on either car: the lever is a node on the radiator
  support's lower member (the generator's, a physics change for the card), not the binding;
  convex weights were measured worse before. Not taken further here.
- The generator's lever for the fender tip, tried (2026-12-07): a declared hard point at the left
  fender's front tip (mirrored by the reduction), so a skin node stands where the paint ends.
  Card (8 meshes): 111 of 121 inside the references' range against the adopted 114 (118 against
  118 counting rows out by less than the meshes' spread). The 80 km/h wall's rows moved toward the
  references' middle (doors 106 and 112 → 80 mm, roof 143 → 106, cabin width 100 → 64), but the
  pole's door intrusion more than doubled: 32 km/h 59.7 → 126 mm (references 21..55), 20 km/h
  41.8 → 70.3 (13..28), with the pole's crush and side crush out too. The added point moves where
  the reduction places the nodes around the front door's hinge pillar, which the pole loads. Not
  adopted; the fender tip stays drawn by the surface reach above. A tip node that leaves the
  hinge pillar's nodes where they are (a seed that does not reshuffle its neighbours) is what
  would be needed; the trial's films were stopped unread once the card ruled it out.

### The fifteen-row table on the adopted mid-size build (2026-12-07)

`twin_table.py` on the adopted card's eight meshes against the reference's first mesh: 2 of 15
rows (rows 1 and 5; 9 measured). Row 14 had compared the card's first mesh (x16: the skin fit's
8 body nodes plus the noise floor's 8) with the reference's x0; it now takes the twin's smallest
mesh. Measured on the base build (`floors.sh`'s `fit/` mesh, no noise-floor extra): beams 3,087
against 3,116 (pass), nodes 427 against 419: the body's 165 as the reference's, plus 8 skin
nodes the skin fit adds so the collision skin reaches the paint (rulebook 12.ai). Dropping them
trades paint against node count: the owner's call, not taken. The other failing rows (residual
crush, the front's and cabin's shares of the work, door openings, roof, seams in the frontals;
centre of mass 21.8 mm against 20) are the frontal load path the sections above trace to the
reduction's chord share and the hub's link pick, each closed after its tries.

### The right front rail rode the wheel: its fit mirrored (2026-12-07)

Tracing the centre-of-mass row, the reduction's report showed one of the right front rail's
fitted pieces (`front_rail_r_s2`, 5.61 kg) classed running gear and hosted by the front right
wheel ("inside wheel FR's cylinder, reaching 0.67 of the tyre radius"): its steel was mass on
the wheel, not body, in every mid-size build since the rail was fitted in its own recipe step
(the four wheels weighed 9.79, 12.59, 9.79 and 9.79 kg in the reduction; the reference's are even).
The cause is the step that fits hinge pillar, A-pillar and front rail: like the radiator
support's step before it (above), it did not pair mirrored sheets, so the right rail was fitted
as six pieces and the left as four, and the right's second piece lay inside the wheel's box.
The recipe now gives that step `FIT_MIRROR=1` and `MIRROR_CENTROID=1`: both rails four
pieces (8.14 and 7.99 kg), every piece body, the wheels even; the pillars unchanged.

- Card (eight meshes, ten crashes, local `out/kit/diag/railmirror`): 113 of 121 inside the five
  cars' range against 114 (119 counting the meshes' spread, against 118); out by more than the
  spread only the 20 km/h pole's door and cabin width, as before; the 56 km/h pole's
  deceleration now inside the spread. No energy created.
- Fifteen-row table: 33 failing measures of 105 against 37 (rows passed 2 of 15 both). Better:
  residual crush in four crashes (80 wall 666 -> 614 mm, reference 476; 80 pole 467 -> 431,
  364; the 32 pole now passes), the 56 wall's time to stop (passes), the front's share of the
  work up 1-1.5 points in every frontal, door openings in the 80 offset (left, passes) and the
  poles (right, both pass), seams in four crashes. Worse: the 80 wall's seam p90 163 -> 182 mm,
  the 80 offset's residual crush now under its reference's (229 against 283 mm), the centre of
  mass 21.8 -> 24.3 mm (the rail's steel moved from the wheel to the body).
- Pictures (local `out/kit/sheets/railmirror`, the 80 wall and offset, 64 offset, 32 pole beside
  `out/kit/sheets/arm`): the same folds; at the 80 km/h wall the right corner's paint hangs a
  little less at 60 ms. Nothing new by eye. Adopted (a fit fault fixed: a mirrored part fitted
  alike); frozen, and `gen_summary kit_midsize` equals the trial's summary byte for byte.
- The centre of mass, still open (24.3 mm against the 20 mm bar; the twin's 19 mm behind and
  9 mm below its reference's). It is in the summary already, not the reduction. Split by kind,
  the twin carries 386 kg of riding mass (added mass: sealer, trim, fluids) against 308 and
  1,071 kg of its own against 1,128, and its riding mass sits further back (moment about the
  reference's centre -145 against -39 kg m). One part is named: the rear floor is one fitted
  part carrying the three pans' 47 kg riding mass spread over its whole shape (centroid 2.73 m
  back), where the reference carries it on each pan (15, 16, 16 kg at 3.28, 2.47 and 2.00 m:
  their centre 2.57 m), about 5 mm of the offset. A fitted part keeping where its sheets'
  riding mass sits (each sheet's added mass at its own centre, as the lumps' rides are placed)
  is the lever; not built yet.

### A fitted part's riding mass where its sheets carry it (2026-12-07)

The centre of mass (24.3 mm off, bar 20; the twin's 19 mm behind and 9 mm below its
reference's in the summaries already) traced to the riding mass (sealer, trim, fluids: the
sheets' added mass). A fitted part standing for several sheets spread their riding mass evenly
over its fitted shape: the rear floor's three pans carry 15, 16 and 16 kg at 3.28, 2.47 and
2.00 m behind the axle (centre 2.57 m), the fitted floor put the 47 kg at its centre, 2.73 m.

- `fit.py` `FIT_ADDED_AT=1` (off by default; on in the mid-size recipe's `fit_env`): a part
  records `added_at`, each sheet's riding mass at the sheet's centre. `kit::fitted_rides`: a
  part whose riding-mass centre lies more than 5 cm from where its pieces would carry it evenly
  gives each place's kg to its nearest own piece and records it (`Assembly::riding_at`); the
  summary writer (`fe_summary_kit::files`) spreads that share over the piece's nodes by area
  times a Gaussian of the distance to the place (σ 0.15 m). The mass stays on the part's own
  steel. A part edited after the fit (an inner split off its outer) no longer sums to its
  places and keeps the even spread. Without places every part is written as before: the
  previous design builds byte for byte.
- Tried first and withdrawn: small plastic boxes at the places, bonded to the part, as the
  lumps' rides. The reduction puts each box's corners on one coarse node, and the reduced car's
  centre moved 10.7 mm from its summary's (4.9 before): 23.6 mm, little gain.
- Measured (eight meshes, ten crashes; local `out/kit/diag/addedat`): the summary's centre
  6 mm forward; the reduced car's 19.8 mm from the reference's (row 2 passes, at the bar's
  edge; the reduction itself still moves it 7.0 mm from the summary's). 19 parts placed (the
  rear floor, the front rails, the pillars, the parcel shelf, the upper rails, the rear struts
  and wheel houses). Card: 113 of 121 inside the five cars' range (118 counting the meshes'
  spread, against 119), no energy created. Fifteen-row table: 3 of 15 rows (2 before), 34
  failing measures against 33: the 80 km/h offset's left door (123.8 against 113.5 mm,
  reference 105) and the 64 km/h offset's pitch (4.7 degrees, at its bar) now fail, both inside
  the meshes' spread. The 80 km/h offset filmed beside its reference (local
  `out/kit/sheets/addedat`) looks as before. Adopted (the riding mass where the measured car
  carries it); frozen, `gen_summary kit_midsize` equals the trial's summary byte for byte.
- Left on the centre of mass: 9 mm low in the summary (the twin's own steel and riding mass by
  height against the reference's), and the reduction's own 7 mm.

### Running gear on the hubs ridden by the body: tried, not adopted (2026-12-07)

The summary's 9 mm low centre of mass: the reference's running gear that its hubs carry (knuckles,
brakes, half shafts) is grouped with the hubs, the twin's lumps put all of it on the hubs as
unsprung mass. A trial (`fe_convert --groups` also listing the parts each hub hosts;
`fit_lumps.py` putting running-gear parts that are neither tyre nor hub-hosted on the body as
rides) brought the summary's height gap from 8.6 to 4.0 mm, the hubs 32.6 and 27.0 kg.
- Card (eight meshes, ten crashes, local `out/kit/diag/hubhost`): 110 of 121 inside the five
  cars' range against the adopted 113 (117 counting the meshes' spread, against 118), no energy
  created. In: the 80 km/h offset's left door. Out, all within a few per cent of their bars: the
  40 km/h wall's rebound (28.0 against 28.2), the 80 km/h pole's pitch (7.0 against 6.9), the
  80 km/h offset's seam opening (160.7 against 159.0) and the 20 km/h pole's rebound (now outside
  the meshes' spread too); the 32 km/h pole's rebound at its edge.
- Not adopted: the reduced car's centre of mass already passes its row, and the card loses
  three. The patch is kept locally (`out/kit/diag/hubhost/hubhost.patch`); nothing committed
  changes.

### The fender's front tip as a local hard point: tried, not adopted (2026-12-07)

The tip node tried above moved the hinge pillar's nodes and doubled the pole's door intrusion. The
same point as a local hard point (the left fender's `local_points`, which the reduction adds
without moving the car's other nodes; on the adopted design, local `out/kit/diag/tiplocal`):
- The poles are as before (20 km/h door 42.9 mm, width 152.9; 56 km/h peak deceleration 18.3 g),
  so the placement stayed local.
- The walls' roofs drop further: 56 km/h 74.9 -> 93.0 mm, 80 km/h 134.4 -> 154.4 (the five cars
  to 83.2 and 148.9). The 80 km/h offset's left door comes inside the meshes' spread.
- Card: 111 of 121 against 113 (118 both counting the meshes' spread), no energy created. Not
  adopted: a node at the tip carries the crushing fender's load into the hood line and the roof
  takes it. The tip stays drawn by the surface reach.

### Optional fitted visual details (2026-12-14)

`KIT_DRAW_DETAIL=1` on `gen_summary kit_midsize` or `vehicle_gen_rig kit_midsize`
draws additional closed meshes. The stock mid-size drawing now includes trim by default. `kit::detail::trim` locates
the finger recesses for the handles, the front window corners for mirrors, the rear
quarter opening for the fuel flap, and the fitted bumper and light surfaces for louvres
and projector assemblies. The front seats, bench, dash and steering wheel use the
windshield, floor, roof and door positions. The trim uses the existing host bindings.
These are visual approximations. They add no mass, independent material failure,
contact or mechanical constraints. In particular a seat follows the body and cannot
detach independently. If promoting a piece to an assembly, reconcile its mass with the
existing riding mass and provide the connections, material and contact geometry.

- `cargo test --release -p engine-vehiclegen --test kit_detail` checks the fitted car,
  a translated assembly, a pre-existing dashboard and the frame with no passenger trim.
  Each added solid must have paired, oppositely wound edges before the exporter splits
  vertices for shading.
- Compared the option off and on with the grille binding experiment disabled. The
  summary's `model.json`, `nodes.f32` and `tris.u32` and all 23 JBeam files excluding
  their flexbody lists were byte-identical. Meshes 273 → 294, vertices 446,610 → 483,831,
  triangles 669,842 → 702,714. The loader reported zero unbound or unweighted vertices,
  zero weights outside the host and a maximum rest error of 0.0015 mm.
- The side-pole and wall films showed local stretch in the front seat meshes.
  Inspect their weights and compare the seat to the floor and door at impact before
  inferring cabin intrusion from the upholstery. Grille motion also depends on the
  insert's host binding. Check the louvres and insert together against the bumper cover.

### Studying the fitted kit in motion (2026-12-14)

Use the [impact workflow](../../tools/vehicle-kit/impact/README.md) to capture
`kit_midsize`, with an offline overlay, a 3D cutaway, and a per-assembly audit.
This is an authoring experiment on the 2 kHz CPU reference. Retain the separate
Chrome WebGPU peak gate for real-time claims.

- `KIT_IMPACT_BIND=1` makes the front grille and its louvres share the bumper cover's
  binding field. The option defaults off. With the visual detail option on for both
  variants, 20 paired crashes returned identical solver metrics. At +400 ms in the
  nominal 72 km/h full-width wall impact, the 95th percentile distance of 2,755
  grille vertices to their original nearest cover vertices fell from 304.20 to
  16.19 mm (19.46 mm at rest). The deepest remaining drawn overlap was the front
  steel beam at +52 ms, 74.86 mm, above the 70 mm guard. No solver node entered
  the wall. Contact removed 29.140 J. Synchronized energy rise measured 0 J.
- At 32 km/h in the S13 post impact the greatest drawn overlap was 22.37 mm.
  Contact removed 0.619 J. The recorder's 4 ms energy samples missed an 80.37 J
  rise at +85.5 ms on the synchronized per-step diagnostic. Inspect the incident
  beams of b66l before changing any contact setting.
- Each test bent hundreds of length beams. Neither detached a part or broke a beam.
  The generated JBeam contains 2,280 within-group beams without finite break force,
  525 finite-strength links between groups and 282 inter-group supports. Four more
  hub length records appear in the solver. A support can have a separate travel
  limit. Audit joint groups and the load paths they represent before adjusting
  any strength. Visual separation and glass triggers alone cannot establish failure.


### Mid-size exterior and cabin (2026-12-14)

The stock `kit_midsize` now draws panels in `kit::coachwork`. Measurements for this
frozen fit are in mm from the front axle, positive aft. The profile function uses
slope-limited Hermite sections. Adjacent panels evaluate the same stations, arch
radii, roof rails and glass edges. A new panel has a continuous outer skin, an
offset inner skin and returned edges. Tests check index topology, nonzero triangle
area, winding, and the front-to-rear shut line on both sides. These checks apply to
the newly generated shells. Existing structural pressings have their original
topology. The subframe, fuel tank and drivetrain drawings still ride the same lump
groups. Their visual detail does not imply independently simulated parts.

The new drawing is specific to the stock frozen fit. With parameter overrides
the generator uses the supplied drawing instead. `KIT_COACHWORK=0 KIT_DRAW_DETAIL=1`
replays the earlier trimmed drawing. `KIT_DRAW_DETAIL=0` draws the underlying fit.
Stock coachwork attaches grille trim to the bumper cover by default. Use
`KIT_IMPACT_BIND=0` for a comparison, or `KIT_IMPACT_BIND=1` to opt in on other
fits. See `tools/vehicle-kit/impact/README.md` for the studio cameras.

Preserve glass triggers when changing a drawing. The binder assigns trigger beams
from sampled pane coordinates. Even a change in tessellation can move a trigger to
another beam. In the rig path, `write_assembly` passes the original fitted pane
samples separately to `convert_over_openings` so the new pane binds over the same
frame. Compare JBeam content including deform groups, excluding only flexbody rows.
Check the solver streams again after a drawing change. Keep lower window seals
on the doors that carry them, and measure the exposed rocker against the sill.
A single lower strip stretched across two doors followed the body during side crush.

The GLB parser expands a shared position accessor for each material. Packing only
the referenced vertices in each primitive before binding avoids weighting the other
materials' copies of those vertices. The packing test checks every indexed corner
including normals, UVs and colours.

Check both attachment and spin on a wheel. A tyre carried by the body can rotate
correctly around the wrong centre during crush. The stock drawing carries each tyre
and rim on the same hub. Run `tools/vehicle-kit/impact/attachments.py` on both
recordings to measure every vertex relative to its moving axle. This measures
binding errors on the raycast wheels. It cannot validate tyre deformation.

Use `tools/vehicle-kit/impact/sweep.py` to exercise the eight standard variations
of each impact after changing a binding. The front reinforcement now uses local
convex weights with its moving frame. Inspect the steel beam as well as the
bumper cover against the wall. A visual vertex can cross the wall with all
sampled physical nodes outside. Also check the step-level energy probe on the
side strike, where the 4 ms samples can miss a rise. Check finite break forces
separately for internal links and joints before interpreting visible gaps as
fracture. Glass damage triggers can fire with all structural links intact.

### Independent front-corner parts on the stock midsize

The shipped midsize keeps a physical owner for each front fender and headlamp.
Use `KIT_FENDERS=0 KIT_HEADLAMPS=0` for the earlier grouped vehicle. Set either
switch to `1` to try that pair on another layout with the same component names.
`FE_LOCAL_BUMPER_GROUPS=0` separately restores the older shared left/right
release signal for comparison. Leave it on for normal use. The optional
`FE_COVER_SITE=1` experiment changes bumper clip capacity and is independent.

From `engine/`, build and inspect the actual exported car with these commands.

```sh
cargo run --profile fast -p engine-softbody-lab --example vehicle_gen_rig -- kit_midsize --out "$PWD/out/corner" --audit
python3 -I tools/vehicle-kit/audit.py out/corner
cargo build --profile fast -p engine-softbody-lab --example kit_pull
python3 -I tools/vehicle-kit/pull_check.py out/corner --out out/corner-pulls --panels
cargo test --profile fast -p engine-softbody-authoring --test kit_panels -- --ignored
cargo test --profile fast -p engine-softbody-authoring --test kit_bumper --test kit_designs -- --nocapture
```

Fit the original carrier first. Reuse its fitted node counts so adding a lamp
cannot cancel a skin refinement on an unrelated door. Then resolve the carriers
of the panels' source joins, transfer their mass, fit their own contact faces
and run the normal rule gate. A lamp's bolt on the radiator support must not
also create a direct bolt from the bumper cover to that support. The lamp has
a closed contact hull including its rear faces. Only the lens-facing side
takes air load. A fender is a sheet with depth bracing and an open lower edge.

Inspect `fender_L`, `fender_R`, `headlamp_l` and `headlamp_r` in the audit. Each
should have its own nodes, yielding beams, contact triangles and several
separate release groups with no permanent path into the body. Source samples
are clustered by mechanism and carrier within 120 mm. Each panel site's
triangulated links share a directional strength and stiffness budget. The
12 kN bolt and 6 kN tied-interface ratings are provisional. A source tied
contact can stand for clips or glue. The input does not identify which.
Connections can release progressively while the component itself remains
internally connected. Local tearing needs separate material failure work.

For the optional stock `FE_LAMP_TAB=1` experiment, also set `FE_COVER_RELEASE=1`
and `FE_COVER_SEAMS=1`. Each sampled lamp-to-cover joint gets a single local
tensile path. Both ends must lie within a hardware patch diameter of its
source sample and the link cannot exceed that diameter. The grip can rotate
and its capacity is limited by one cover strip. This assumes a tab at each
sample. The source does not establish attachment type or pull-through load.

Fit the original assembly before removing the other directions. Otherwise,
lower node degree assigns stiffer springs to surviving links across the
cover and lamp. The first trial changed 95 cover links and lost a clip on
the opposite side during the distributed peel. Keep the original spring
ceilings, recheck the assembled vehicle and compare the emitted JBeam files.
Use `pull_check.py` with `--front-peel --panels` on both exports. Review
cover release, housing bolts and lamp-to-cover ties separately. A free
housing can move far from the cover even if its direct clips still hold.

Vehicle Lab's optional `sheetFracture=1&rimTear=1` handles local front
cover tears while the rest of the panel remains connected. It requires a
fracturing front cover. The grille and louvres are drawn inserts carried by
the cover. A single live path around a failed edge can leave them spanning
the crack under whole-patch skinning. The remedy uses the broken primary
tensile edge and the live neighbouring support triangles on its two sides.
The median toward the opposite vertex is an estimated crack path. Each
lip follows its own adjacent edge and rotating face with its original
material offset, tapering to the unmodified binding along intact edges.
Triangle cuts persist until reset. If a support fails later, motion returns
to patch binding. No extra separation force or visual gap is applied.

This is a drawing experiment. It does not model grille clips, separate
trim fragments or exposed cut walls. The opening still follows visual
tessellation and folded lips may overlap. Use the paired grille diagnostic
and matched Chrome controls in the vehicle crash validation skill. Inspect
both the newly exposed seam and the surrounding unchanged bumper. A
reactive grille alone cannot validate the timing or extent of cover peel.

The optional `FE_FENDER_TAB=1` treats the bolt and the fender's mounting
flange as parts in series. The proof load is capped by the tensile section of
one or two Y13 strips according to the spacing between sheet pickups. The
number of carrier links does not add load paths through the sheet. Keep the
P3 proof-to-break ratio. This estimates pull-through on the reduced steel
panel. It does not model fracture around a resolved bolt hole. Run the
`kit_fender_tab` import test with `KIT_CORNER_RIG` and `--ignored` on the
stock trial, then `pull_check.py --front-peel --panels` on both exports.
Retain both small-pull and progressive-release controls. The rear site
may survive a pull on the front edge even if it releases under direct load.

Check the low-speed control, frontal, offset and glancing pole runs together.
Compare cabin and front plastic work, physical penetration, energy lost to
contact, opening order and detached mass. Check peak and late flexbody
penetration separately. On this fit the custom inner lens extends past the
underlying housing. Moving a housing node straight to the visible tip failed
the N6 source-surface rule. Change the housing section itself if revisiting
that corner, then repeat the mass, initial equilibrium and crash checks.

### Diagnosing a broken lamp or window

Read the mount state, damage group and drawing separately. A bolt can release
with the lamp still lit. A lens can break with every bolt still holding. A
failed mount changes structural connectivity. The optical trigger only changes
what is drawn. The lamp housing stays on its own nodes when its lens is gone.

* `fe_import/optics.rs` assigns each lens and its emitters to yielding or
  breakable members near that lens on the same carrier. A broken member or
  a permanent rest length change above 3% triggers the lamp. Glazing uses
  2% on its opening's frame. These are visual proxies. A physical test is
  still needed to calibrate either threshold against measured lens or pane
  failure. The rear lamps still share the main structure.
* Check the export log for excluded remote beams and short V5 rings. The
  two rear door panes and two quarter lights on this fit have six local
  members each against a target of twelve. Recruiting distant braces can
  make unrelated panes shatter in the same frame. Review the opening's
  supports before changing the threshold.
* In a recorded Vehicle Lab session, call `await window.__damageSnapshot()`
  after `await window.__rec.frame(60)`. Compare current `active` triggers
  with latched `broken` state, then check `discarded` and `dark` vertex counts.
  A trigger can unload. The damage persists until restart. An event occurring
  and unloading entirely between samples can be missed. The windscreen
  remains attached and its crack pattern is procedural, weighted by local
  frame strain. The counter measures vertices eligible for shading.
* The housing, bezel, projector and lens use one outward frame direction
  with smooth local volume weights. Their rest offsets still follow the
  changing orientation of each local patch. A switch of tangent at a
  collision triangle boundary once put a spike through the narrow bezel
  despite passing the wall-depth check. `kit_bumper` now checks every lamp
  edge against V9 at 4 ms intervals as well as checking node ownership,
  amplification and depth. Recheck the physical files byte for byte after
  a binding edit. Only the `.rskin` should change.

### Spikes on a released or crushed headlamp

The local frames above can still flip when a thin housing folds. In the
90 km/h glancing post recording at 400 ms, adjacent bezel vertices had
oppositely directed normals after their two frame tangents nearly aligned.
An edge measuring 6.42 mm at rest grew to 113.72 mm. The projector had a
different edge stretching by a factor of 24.9. Inspect these separately
from the failed lens, which the renderer can already have discarded.

`front-trial.sh` enables `FE_LAMP_FRAME=1` when generating its rig. The
position weights still follow local housing deformation. Only the orientation
of the small offsets and shading basis is shared, fitted by least squares
across the width and height of each housing. Set `FE_LAMP_FRAME=0` for the
previous trial. Ordinary builds keep the previous binding. An existing rig
passed to the script retains the binding it was built with.

Replaying the same poses, that edge measured 7.65 mm. All 26,790 front
lamp vertices kept their convex position weights. Only the `.rskin`
changed among the exported vehicle files. Across the five standard runs,
the worst sampled length ratio was 1.295 in the 108 km/h half wall.
Some smaller distortions increased. For example, the 50 km/h post's peak
left projector extension for edges over 2 mm rose from 14.5% to 17.2%.
These measurements test drawing stability. Lamp strength needs separate calibration.

From `engine/`, use the V9 limit of 1.6 times rest for edges at least
0.1 mm long. The command checks both lamps before visual discard, including
every material of the housing and bezel. It covers the recorded poses only.
The physical files and pose order must match when comparing two bindings.

```sh
python3 -I tools/vehicle-kit/lamp_strain.py out/front/rig out/review/corner90.nodes.json --v9
```

### Hood rupture sensitivity

[Hood calibration](../hood-calibration.md) compares the experimental
export, thickness-specific elongation minima and a gauge-length sensitivity
on the same isolated tensile pull. It can fit two measured series and
produce separate CPU-control rigs. The first study found substantial changes
in separation time without improving collision coverage on the smaller
piece. No generator default changed. Next measure the two physical sheets
at more than one gauge length, then check the result on independent layouts.

### Rear hood hem experiment

From `engine/`, compare two fresh runs of `bash tools/vehicle-kit/hood-trial.sh out/hood`
and `FE_HOOD_HEM=1 bash tools/vehicle-kit/hood-trial.sh out/hem`. The trial
already sets `FE_HOOD_BUCKLE=1`, which enables the underlying load transfer.
Both generator switches default off.

A transverse tie from the centre to a rear corner can bypass the hinge-side
node. Find chords that span two consecutive boundary edges on the rear
half of the hood and run farther across the car than along it in plan
view. Assume that the folded return carries
half the load directly and the face carries half. Keep the usual brace share
of the face on the chord. Each end passes its remaining share to adjacent
triangle edges pointing toward the opposite end of the chord. This
conserves summed yield force times rest length before export rounding.
Unequal strains during a crash can still change the work done.

Review the rear arch as well as the peak. In the upper cabin frame, measure
the centre of the rear edge against both hinge-side nodes, then measure the
crown against that rear edge and against its own rest position. The fold
can steepen because the rear centre moves down. The equal split is an
assumption pending section and load measurements. Check the surviving
collision faces on both fragments in the pull test before adopting a change.
In the first hem trial the [gauge-length sensitivity](../hood-calibration.md)
halved the smaller fragment’s surviving interior face count compared to the
export and minimum cases. The coverage is sensitive to the rupture law.

### Fender fit and wheel clearance

From `engine/`, compare `bash tools/vehicle-kit/hood-trial.sh out/original`
with `FE_FENDER_FIT=1 bash tools/vehicle-kit/hood-trial.sh out/arch`.
Keep `FE_HOOD_HEM` identical for both. The fender change defaults off
and requires the stock midsize with its finished coachwork.

The original leading node lies about 77 mm from the finished fender.
Its chord to the wheel arch cuts inside the panel where the bumper
loads it. Moving the binding alone would pull paint toward that chord.
The experimental fit changes the collision geometry before binding.

* Move the leading node to the closest sample of the finished pressing
  that preserves minimum beam spans, including the body mounts. Split
  the upper triangle through the existing shoulder node. This adds one
  face per fender. Keep the node count, mass, fasteners and beam properties.
  Beam lengths, directions and load transfer can change.
* The original lower leg ended well above the sill. Extend it toward the
  pressed hem. Moving only the leading node shortened the perimeter
  around each wing to 2.47 m and failed the collision skin check.
* Check the whole chord across the rear of the front wheel opening.
  Extending the leg alone put the chord 14 mm inside the nominal tyre
  cylinder at rest, even with both endpoints clear. Move the existing
  unbolted arch node to the nearest compatible panel sample preserving
  the original clearances at both adjacent edges. Check the rounded
  coordinates and reject inverted faces. This test looks down the axle
  at rest. Steering and suspension travel still need checking.

`audit/reduce_report.json` keeps the original reduction and its rule
rows. Its substitutions list the moves, radial clearances and collision
face count after fitting. Check the actual emitted files and the separate
assembly audit for the final layout. Compare `kit_corner_contact` profiles
against both wall cases and the side pole in the trial. A closer edge
can still leave paint unsupported elsewhere. Check the entire contact
pass and penetration as well as CCD energy loss before considering a
change of default.

### One export for the front assembly trial

From `engine/`, the following commands build the opt-in midsize, check
the ordinary and guarded contact settings, and record an offline replay
from the current web build. Supply an existing matching export as the
second argument of `front-trial.sh` to repeat the checks without generation.
Use fresh output directories. The shell and browser runs are separate.

```sh
bash tools/vehicle-kit/front-trial.sh out/front
KIT_NODE_TRACE=1 KIT_WALL_CONTACT=1 KIT_SHEET_FRACTURE=1 KIT_PANEL_DETAIL=folds \
  LIMIT=250 bash tools/vehicle-lab/kit-review.sh out/front/rig out/front/review angles
python3 -I tools/vehicle-lab/kit-review.py out/front/review --rig out/front/rig --pair fender_L door_FL
python3 -I tools/vehicle-kit/panel_crossings.py out/front/rig out/front/review/corner130.nodes.json \
  --pair fender_L door_FL --pair fender_L body --json
python3 -I tools/vehicle-kit/lamp_strain.py out/front/rig out/front/review/frontal56.nodes.json
python3 tools/vehicle-kit/impact/play.py out/front/rig --front-trial
```

* **Hood.** The optional transverse web aligns a free center sample with
  the shoulders on the sheet. A support from below changes length and
  leverage as well. Recomputing shortest paths in these new coordinates
  switched which sheet edges released ten long braces and left only one
  of eight faces on the smaller piece in the pull test. Use the material
  coordinates from the section fit for routing, then check every site
  against the final surface. The revised pull retained four of eight
  faces, about 59% of that side's original area. The previous hood kept
  six of eight and about 85%. Keep this experimental. Measure support
  placement, retained area and hinge motion as well as peak lift.
* **Fender and cover.** Fit the heel at the trailing corner of the painted
  sill. Count close pairs after fitting and check clearance during travel.
  The vertical rubber return meets the bumper tray at twelve points and
  moves with the cover. `loaded_return_seams` checks packed support at
  every pair. A perfect seam can still pass through the wheel. Check the
  cover and liner against the deformed wheel region separately.
* **Wall contact.** Both sets of CPU controls use the same exported car.
  Inspect `controls/index.html`, `guarded/index.html` and `corner.json`.
  The latter checks the guarded continuous offset test at every 0.5 ms
  step. Contact between moving panels can redirect a node into a box
  after its node pass. Both CPU CCD responses now check that path from
  the original start and revisit moving constraints after a reaction.
  An already inside node gets no guessed side. A budget exhaustion
  counts as unresolved. This change applies to guarded boxes in CPU
  continuous contact. The browser command above uses the ordinary
  self-collision and rigid surface contact paths. For a matched run add
  `KIT_CONTINUOUS=1`, use another folder and allow enough time for cold
  shader compilation. This schedules continuous moving-panel contact in
  a group of one. Check `continuousSchedule` and run the
  [whole-surface inspection](../../tools/vehicle-kit/impact/README.md#check-every-live-collision-face).
  The GPU does not yet repeat the CPU's guarded-box check after the moving
  response. The raycast wheels still need side contact against the post.
* **Energy.** Wall loss inside CCD is included in CCD loss, which is part
  of the continuous pass. Earlier static forces and position shifts are
  outside these readings. The edge path has no equivalent energy counter.
  Inspect the signed mechanical change and the separate whole-run energy
  check. A positive pass change can include elastic energy held by loaded
  beams. Passing controls alone cannot establish physical calibration.
* **Separation.** In the offline review choose a run with detached mass
  and select First separation. The highlighted nodes come directly from
  the tensile connectivity graph. The two views use the same pose and
  scale, with a millimetre display copy. A detached component can remain
  in contact. A projected overlap needs a further 3D contact check.
* **Panel crossings.** The recorder saves surviving triangle node IDs.
  The monitor follows the shader's break and pending words. Only sides
  of surviving faces are candidates. Inspect `First crossing` in the
  offline review, orbit the physical panels, then compare to the video
  and the release times. A dot marks an edge piercing the interior of
  a triangle in 3D. The check excludes coplanar and boundary touches.
  It does not establish a cause, report solver contact pairs or detect
  events that resolve between samples. `--export-only` in the command
  line tool is for older traces and includes faces that may be gone.
  The command counts rest as sample zero, while the video starts one
  World step later.
* **Lamps.** Compare measured rest-length changes to instantaneous
  extension and packed lens stretch. The renderer watches the first of
  these and beam failures. A broken mount alone leaves the optics intact.
  Bezels can remain bright after the lens is gone. Review the housing,
  attachment loads and finish before changing a material threshold.

These options do not change the vehicle supplied by the ordinary web
build. The Chrome recorder uses frame-locked simulation for inspection.
Use a separate real-time run to evaluate the GPU budget.

### Folding mirror trial and isolated impacts

As of 2026-12-19 the finished stock midsize includes physical mirrors
in the ordinary web export and in [V3-5](../v1-acceptance.md#cover-release).
Use `FE_MIRRORS=0` only to reproduce the previous door-bound drawing.
The stock verifier rejects this control and stale exports. Rebuild the
rig, drawing, packed skin and saved poses together. Custom fits without
the finished coachwork keep their existing geometry.
On existing exports the test driver looks for the generated mirror parts.
The conversion keeps the base pad on the door, assigns the arm and housing
to a closed six-point shell and transfers 1.2 kg from each door before
serialization. Printed node weights can change total mass by a few grams.
The new groups are added after reduction. Check emitted parts and bindings
as well as the original source report.

Each end of the vertical pivot has its own break group. The off-axis catch
resists opening. A yielding link attached to the lower pin resists further
rotation after the catch releases. A compression stop limits forward
travel. Both release with the lower pin. Without this
link the mirror can swing through the door after a clean clip. Losing
both pins and the catch removes every pulling connection to the door.
Only mount failure is represented. There is no independent fracture of the
mirror glass or cap. Mass, stiffness, yield and failure forces are provisional.
Do not infer a measured torque from the force limit of one link.

Use the `mirrors` selection in `tools/vehicle-lab/kit-review.sh` with
continuous contact, node recording and the front trial flags above.
The five standard crashes are accompanied by left and right clips clear
of the body and a near miss. `tools/vehicle-kit/impact/detail/mirror_assembly.py`
checks release, fold, retained mounts and sampled post clearance independently.
Use `mirror_review.py` for the synchronized before and after comparison.
Inspect the opposite side and the full wall control even when paint overlap
is zero. An over-sensitive joint can fall off before the post arrives.
The half wall is a severe load case. Report broken pins and local door fit
alongside relative swing. Vehicle Lab uses a faceted post. The CPU isolated
test uses a cylinder and the vehicle's existing surface contact range.

The independent `FE_TYRE_SKIN_STOPS=1` experiment adds push-only links
for late collision skin nodes within nominal tread width. It leaves
suspension placement unchanged. Compare hub files, contact energy and
the packed liner check separately. The liner still rides the body and
can pass through the painted fender even when every surviving collision
face passes the crossing check. Keep the extra links opt-in.

### Front arch experiments

Keep the corrected mirrors in the front trial. Leave both arch switches off
for the comparison car. `FE_TYRE_CARRIER_STOPS=1` adds compressive supports
from the wheel house and bumper to the axle. `FE_LINERS=1` splits each
front liner from the rear well, transfers mass from the adjacent body and
attaches it at the tray, fender lip and wheel house. Each liner tread support
releases with its local clip. The front trial checks that a lateral pull
releases those connections progressively and leaves the opposite side intact.
Mass, stiffness and clip ratings are trial values.

The combination cleared the selected near-side view but still let the
drawn liner cross the fender at other times and worsened the opposite arch.
The supports cannot provide finite-width tire contact for loose material.
Keep the full two-sided corner50 sequence as a regression case. Run
`tools/vehicle-kit/impact/detail/arch_review.py` on both exports as described
in the contact debugging workflow. The collision face test alone misses this.

### Front reinforcement support trial

Set `FE_RAIL_CRUSH=1` on the front assembly trial with `FE_COVER_SITE=front`.
Inspect the front bolt groups after import with both switches set and
`KIT_CORNER_RIG` pointing at the export. Run `kit_bumper_sites` with
`--ignored`. The old spread pick could tie both ends to the radiator centre
post, with one link nearly 0.6 m long. Such a tie bypasses the short rail
supports in tension. The trial limits the candidate carrier points to one
cluster diameter around each joint before picking directions. This is a
reduction assumption. It retains the old search on sparse layouts without
enough legal pairs. The midsize must preserve all nine normal links per
side, the projected proof and ultimate ratings, and the separate compression
stops.

Keep this opt-in. More steel setback at 300 ms in a moving pair is neither
settled crush nor evidence of greater beam dissipation. Check `rail_setback`
and the eight-run wall controls after every attachment change. In particular,
compare `all.dat_wall_limit` to `all.ccd_unresolved` in the same run. The
local attachment trial exhausted the CPU wall recheck budget in frontal
controls despite zero box depth and passing solver assertions. Restricting
the carrier to one cluster radius in the transverse plane avoided that
failure in the full wall but made it worse in the offset wall. Do not use
that tighter variant. Confirm powered withdrawal and WebGPU contact
independently before any promotion.

### Parts under the bonnet (2026-12-28)

In a hard crash the parts under the bonnet are seen, and the steering rack and seven mounts were bare
boxes. Loose in the road they read as grey cubes. `KIT_BAY=1` (off by default, until the owner has chosen from pictures) on
`vehicle_gen_rig kit_midsize` draws an engine with its manifolds, belt and gearbox, a battery with clamps and cables, a
rack with bellows, and rubber mounts instead (`coachwork/bay.rs`).

- Drawing only. With the switch the car's `.glb` and `.rskin` differ and every other file is byte for byte the same;
  without it all are.
- Draw such a thing inside what a crash can touch (`inside_its_block`). The assembly's block for the rack is 1.4 m
  long and 13 cm thick, but the crash solver keeps a core of 62 by 4.5 cm. Drawn as big as the block, its ends
  were tied to other metal and torn off; the old box was pulled out into a spike for the same reason.
- It costs 35,000 triangles more in the `.glb`, before the replay page's paint is slimmed.
