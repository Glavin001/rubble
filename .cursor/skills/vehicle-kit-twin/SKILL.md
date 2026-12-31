---
name: vehicle-kit-twin
description: Recreate a reference car as a kit twin (engine-vehiclegen kit, fitted from the reference by tools, never hand-tuned) and judge it beside its reference at rest and in crashes - the build/reduce/crash/score loop, the noise floor over several node layouts, diagnosing where a crash differs (cuts, node traces, group travel), drawing-only fixes proven byte for byte, and the twin-beside-reference picture sheets. Use when working on a kit twin or any kit vehicle against a reference car, when a twin's crash row or picture differs from its reference, before adopting a kit or reduction change, and when making the milestone pictures.
---

# Kit twins: recreate a reference car and prove it

Use the stock `kit_midsize` export for benchmarks and integrated demos. From `engine/` run
`python3 -B tools/acceptance/stock_vehicle.py out/gen/kit_midsize_new` to check the exported inventory.
Keep experimental overrides in separate directories. Matching names alone cannot prove stock
parameters. The [CPU runner](../../../engine/docs/v1-acceptance.md) generates a fresh shared export.

A twin is a vehicle written with the kit (`engine-vehiclegen/src/kit/`) whose every part is
fitted from a reference car by `tools/vehicle-kit/fit.py`, then reduced by the same route the
reference takes (`fe_import`) and crashed beside it. Read first: `engine/docs/handoff/vehicle-kit.md`
(what was tried, measured and adopted; add to it), `engine/docs/generated-vehicles-lessons.md`,
the `deciding-tradeoffs` and `physics-evidence-first` skills.

Rules that are easy to break here:
- Reference data and per-car numbers stay local (`engine/out/`, gitignored): the reference's
  model, its crash numbers, its pictures. A finished twin's own design (its fit, lumps and
  parameters: our part definitions) is committed and shipped (owner, 2026-12-04; "Shipping a
  twin" below). Committed code, docs, designs and commit messages name no maker or car. Before every commit,
  `git diff --cached | grep "^+" | grep -icE "<the reference makers and models>"` must print 0.
- Every change is behind a default-off switch (env or hint) or is data; the shipped sedan does
  not change until the owner confirms from pictures.
- Pictures are inspected (by you, and a subagent if useful) before anything is adopted; never
  commit pictures, send them in chat: what they show first, numbers second.
- Two tries at one finding, then stop and measure the mechanism (see "Diagnose" below).
- Never wait idle: long runs in the background with `perl -e 'alarm N; exec @ARGV' ...` and
  `</dev/null`; you are notified when they end.

## The loop, cheapest rung first

BeamNG is the real-time feasibility baseline. Judge realism against physical
evidence, including failures the surveyed cars cannot express. Keep engine
support, generated ownership, observed simulation and rendered damage separate.

For a shipped kit design, run `python3 -I tools/vehicle-kit/audit.py out/check --build kit_midsize`
from `engine/`. Query `--part NAME` on that directory without rebuilding. Inspect
`out/check/audit/index.html` or consume `audit.json`. Use `--separate PART CARRIER`
for explicit ownership intent and `--baseline BEFORE/audit/audit.json` to catch
new findings. [Interpret the checks](../../../engine/docs/vehicle-kit.md#inspect-a-generated-assembly)
before changing physics. A static release group alone cannot prove separation.

| Rung | Question | Tool | Cost |
|---|---|---|---|
| Summary | Is the steel where the reference's is? | `steel_table.py`, `steel_cut.py PART`, `twin_parts.py`, `shape.py` (surface distance per part), `part_shape.py SUMMARY REGEX` (how the reduction will judge a part: member or panel) | seconds, no reduction |
| Layout | Same nodes, beams, strength? | `twin_nodes.py`, `twin_graph.py`, `twin_overlay.py`, `cut_strength.py`, `plane_strength.py` | seconds on a reduced car |
| Car | Does it crash like it? | `car.sh` (one build, three crashes), then `floors.sh` (several layouts) and `twin_score.py` | minutes, background |
| Verdict | Does it look like it? | `drawn_sheets.sh`, `sheets.sh`, `seam_gaps.py`, `crash_viewer/` | 15 min renders, background |

Build once per change: `gen_summary kit_fit --params P` → summary (`model.json`, `nodes.f32`,
`tris.u32`, `visual/`). Build the lab examples into one shared target dir and point every script
at it (`CARGO_TARGET_DIR=...; cargo build --release -p engine-softbody-lab --example gen_summary
--example fe_convert --example crash_ref --example crash_outlines --example fe_bind_check`).

## Judge against noise, not one run

- One reduction's node placement moves crash rows by more than many changes do. A build is
  judged as the median over several layouts (`floors.sh`: x4..x10 skin-node budgets, and the
  `d` variants with declared nodes first); a gap no larger than the twin's own spread over its
  layouts counts as noise (`twin_score.py`).
- `twin_score.py TWIN_DIRS REF OTHERS...` gives the distance (mean gap in row scales; the number
  to make smaller), the bar (nearer its reference than any other reference car is) and the range
  check (rows inside all references' least and most). Energy created is a hard rule per crash.
- `rowcmp.py A_DIRS B_DIRS REF OTHERS...` names the rows a change moved and which LEFT or ENTERED
  the range: a change that helps one crash and hurts another is not adopted.
- A change to the reduction only (hints, `FE_*` env) is tested with `relayouts.sh BUILD OUT REF
  OTHERS...` (`HINTS_SET='{...}'`): every layout re-reduced from the same summary, plus a control
  that must reproduce the old car byte for byte, or the comparison is meaningless.

## Diagnose where a crash differs

Get positions first: `crash_outlines SCENARIO --positions --moments 0,5,10,...,80 --out DIR
--set car=local:PC --set speed=S` (with `RUBBLE_LOCAL_MODS` at the car's folder) for the twin
and the reference. Then:
- `crash_trace.py z=-0.7 LABEL:CAR:OUTLINES,...` – the beams crossing a cut by part and height:
  strength at rest and how much each group shortened at each moment. A group the reference holds
  and the twin gives up names the weak place; `--part P --beams N` lists its beams.
- `crash_trace.py node=NAME ...` – every beam at one node (a hub, a hinge foot): what holds it.
- `group_travel.py [--side l|r] LABEL:CAR:OUTLINES ...` – the struck corner's groups (bumper
  beam, rail tip and middle, hub, fender/tower, hinge foot) travelling back against the cabin.
  It found the offset's bypass: the twin's wheel rides back with the rail into the hinge foot.
- `zband.py`, `roofdrop.py`, `load_path.py` – crush along the car, the roof, the force paths.
- `FE_SHARE_DEBUG=Z0,Z1` on `fe_convert` – how the reduction shares a cut's steel among beams.

Two tries on one finding without moving it (for example two front-strength changes that did
not move the wheel) means the model of the cause is wrong: measure what the reference does at
that place (first contact, the beams at the node) before a third change.

## Drawing-only fixes, proven lossless

What the owner sees is the drawn body, bound to the nodes (exact at rest). Many "it looks
broken" findings are drawing, not physics:
- The drawn surface must come from the fit's drawn grid (`FIT_DRAW_CELL=0.008`, `draw_grid`),
  not the 5 cm physics grid, whose staircase edges look like cracks. Drawn grids of another fit
  can be grafted onto a fit whose physics panels are the same (compare each part's panels
  without `draw_grid`).
- Boxes that only carry mass (`rides_*`, a cover's `*_part_k`) are not drawn
  (`fe_summary_asm::write_visual`).
- Prove a drawing change lossless: the new summary's `nodes.f32`, `tris.u32` and `model.json`
  (ignoring the format field and null new fields) equal the old, and the reduced
  `coarse.json` is byte for byte the same.
- Measure it: `seam_gaps.py` (run in Blender's Python: `blender -b --factory-startup --python
  tools/vehicle-kit/seam_gaps.py -- GLB --png DIR`) counts grooves through the drawn body from
  six views without reading names, so a kit car's open sheets and a converted car's closed
  panels compare. Judge against the reference's own number (shut lines are grooves too); the
  top view separates them best.

## Pictures

`drawn_sheets.sh OUT TWIN_SUMMARY REF_CAR`: one sheet per crash, rows the views
(`front_right front_low top right_side`: the struck front from its side and low, the roof from
above), columns twin and reference at 60 ms and at the end, plus a rest sheet. The twin is
tinted (`--paint` in `blender_fe_bind_stills.py`) so it stands out from the grey ground and the
reference. Collision panels: `crash_outlines` stills, cropped per view. Look at every sheet
before reading the score; write what folds, tears or holds differently from the reference.

## Shipping a twin as a design

The deliverable is not the twin's score but a vehicle in our code: built in CI from committed
source alone and listed on the pages beside the generated designs (owner, 2026-12-04). The
reference is only the yardstick it was fitted and judged against.

1. Freeze the adopted build's inputs into one file: its parameters with the fit and lumps
   inline, `engine/crates/engine-vehiclegen/data/kit_<name>.json` (compact JSON; no absolute
   paths: `fitted::from_fit` takes `"fit"` and `"lumps"` as a path or the value itself).
   Make it with a recipe, never by hand: `tools/vehicle-kit/twin_recipe.py RECIPE REF OUT
   --freeze data/kit_<name>.json` runs every fitting step (the reference's reduction and groups,
   the base fit, each part fit with its switches, the merge, the lumps, the declared nodes) and
   writes the design. The recipe (`tools/vehicle-kit/recipes/<name>.json`: switches and part
   names, no reference data) is committed beside the design. `recipes/midsize.json` rebuilds
   `kit_midsize.json` byte for byte from its reference in 31 s. Fit files do not record their
   switches, so a step tried in a local script goes into the recipe the moment it is adopted.
2. Register it in `kit/wholes.rs` (a `Whole` that `include_str!`s the file, as `midsize`) and
   add its name to `SHIPPED`.
3. Prove the frozen design is the adopted car: `gen_summary kit_<name> --out S` against the
   adopted summary (`nodes.f32`, `tris.u32`, the drawing's `.glb` byte for byte; `model.json`
   equal apart from the design's name), then `vehicle_gen_rig kit_<name> --out DIR` against
   the adopted reduction's `.jbeam` files (equal apart from the name, the drawing's
   `flexbodies` and the panes' `deformGroup`s).
4. Anything the build read from the environment (`FE_*`, `KIT_*` switches in the local
   scripts) becomes a hint or a typed option in `fe_import::kit_car` (as `tyre_stops`), never
   an environment variable of the shipped build.
5. `cargo test --release -p engine-softbody-authoring --test kit_designs` (builds each shipped
   design and parks it) and `tools/build-time/check.py`. The web build then makes
   `__mods/kit_<name>_new` and lists it (`vehicle_gen_rig --list-json`).

## Recording a result

Each experiment gets a handoff section: what was seen, the change and its switch, what was
measured (layouts, crashes, the control), adopted or not and why, and the next measurement.
"Measured, not adopted" is a result. Commit and push the source (tools, switches, doc) at every
verified step; the switch stays off unless adopted.
