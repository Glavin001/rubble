# The vehicle kit

Anything that crashes, written as source code and turned into a node-beam body by one back
end (`engine-vehiclegen/src/kit/`). The pieces are written as a neutral finite-element
summary and reduced like a converted model. The reducer derives member strengths from
material and section geometry where it can. It also uses hardware rules and fallback
values. This page is the rulebook for writers of vehicles.
`generated-vehicles-lessons.md` is the log behind it.

## Start with the physical question

BeamNG is a real-time feasibility baseline. Aim for the observed behaviour of the
physical assembly, including failure modes beyond that baseline. For example, the
fraction of unbreakable beams in a surveyed vehicle describes an authoring choice.
It cannot tell us whether a pillar should buckle or rupture. The current Y10 rule
in [the converter](fe-import-rules.md) limits shell fracture. Changes to it need
material evidence, ordinary-impact controls and a test of the separated pieces.
Performance acceptance still requires Chrome WebGPU at 60 Hz with self-collision
enabled and at most 8 ms peak GPU physics per step.

### Inspect a generated assembly

From `engine/`, use the existing Cargo toolchain and Python 3.9+. The build is local
and runs the usual rig lint. Later queries read the export without building,
rendering or simulating. Keep outputs under `out/`.

```sh
python3 -I tools/vehicle-kit/audit.py out/check --build kit_midsize
python3 -I tools/vehicle-kit/audit.py out/check --part fender_l
python3 -I tools/vehicle-kit/audit.py out/check --separate hood_outer_c fender_l
```

Open `out/check/audit/index.html` to search the source parts, inspect physical
groups and plot release links. For automation read `audit.json`. Each part
records its material, joined neighbours, reduction decision and any exact-name
visual groups. Each populated group records its own collision triangles, nodes,
internal yield settings and breaking thresholds by count. The raw source summary
and reduction report are saved alongside it by `vehicle_gen_rig --audit --out DIR`.
Use that command directly with `--params FILE` for variants, then run the Python
command on DIR without `--build`. Normal exports don't include these side files.

| Observation | What to inspect next |
|---|---|
| `shared_host` | Both sides of a mechanical join reduced to one assembly. Check the classification reason and whether the part should move independently. |
| `opposite_sides` | One release group contains separate left and right links with none at or across the centerline. Compare the source site and mirrored links. Pull one corner in isolation. |
| `visual_owner` | A same-name mesh lists different groups from its physical host. Overlay binding weights and compare the part after release. |
| `node_contact` | A mounted assembly has collidable nodes and no triangles of its own. Check its actual collision representation and try a second impact after release. |
| `missing_site`, `fixed_link`, `shared_triangle` | Check the exported links against the reducer's mounting sites, links left in tension after release, and which triangles retire. |

These are review prompts. A deliberate assembly can share a host. A compression
stop can still push without keeping a part attached. The audit reads the kit's
explicit JBeam rows and declared mesh groups. It cannot infer runtime constraints,
per-vertex skin weights, stress histories or whether two pieces actually come free.
Wheel and hub assignments have special runtime representations.

Use `--separate PART CARRIER` for an explicit requirement that two named source
parts map to distinct populated groups. Repeat it for additional requirements.
Compare two exports with
`python3 -I tools/vehicle-kit/audit.py out/after --baseline out/before/audit/audit.json`.
The comparison flags new (code, subject) pairs. It does not detect severity
changes under an existing pair. Exit 1 means a requested check failed, exit 2
means the audit could not run. Exit 0 can still include review prompts.
Test the tool with `python3 -m unittest tools/vehicle-kit/test_audit.py`.

After a change, separate evidence for the source design, the exported rig, the
GPU simulation and the rendered result. Keep a matched control and one focused
failure case. Capture real-world evidence under comparable conditions and record
what remains unmeasured. Turn each reproducible fault into a small test at the
earliest stage that can observe it.

## The compositional core (`kit::asm`, `kit::prim`)

A thing is an **assembly**: pieces and how they are fastened, with nothing underneath it. It
is ordinary code, so a vehicle is a function that adds pieces, a part type is a function or
a struct that returns pieces, and any of it can be changed, parameterised or replaced.

- **Pieces** are made from general shapes (`kit::prim`), none of which knows what a vehicle
  is:
  - `sweep`: a section swept along a path; the outline (`rect`, `hat`, any polygon) may
    change from station to station, closed (a cell) or open (a channel). Rails, pillars, sills,
    frame members, tubes, booms;
  - `grid`: a panel over a grid of points with holes. Floors, skins, bulkheads, hulls;
  - `cuboid`, `wheel_solid`: blocks with a stated mass (engines, loads, wheels).
- Each piece has a **role** (welded body, hinged closure, bolted part, block), a material (a
  named steel grade, or any metal by its own density, stiffness, yield and flow), a gauge,
  what rides on it, and whether it is painted outer surface.
- **Fastenings** name two pieces and a kind (weld, hinge, latch, bolt, bond) and a place:
  given points, or `Touch`, wherever the two pieces' sheets really come within a weld's reach.
  The assembly places them itself.
- **Axles** are data; each gives its wheels and hubs.
- `mirror_left` makes the right side from every `_l` piece, fastening and point.

What the writer gets for free (`Assembly::resolve`), each failure named with the piece and
what to do:
- every sheet finite, named once, at a real gauge; every block with a mass;
- **no fastening across a gap**: two pieces told to weld that do not touch is an error that
  says how far apart they are;
- the body is one welded whole (a piece welded to nothing in the chain is named);
- nothing rides on nothing (a piece fastened to nothing is named);
- then the back end's own gates: the reduction's lint and stability checks and the
  rulebook's bands.

Whole assemblies are registered in `kit::wholes` (`gen_summary NAME --params FILE` writes one):

- `kit_frame` is a ladder-frame cart: the core's proof that an assembly needs no car design.
  It reduces to 69 nodes and 422 beams with its mass exact and lint clean. It misses only
  bands calibrated for passenger cars (node count, skin coverage).
- `kit_fit` is any measured object from its fit file (`tools/vehicle-kit/fit.py`, local
  data). Members are swept and panels gridded, each at its own gauge and material. Body
  pieces are welded where they touch, and closures and bolted pieces are held where they
  touch.

The older `kit::Vehicle` / `PartDef` layer, where kit parts stand in for a registry design's
members (`sedan_kit`, `twin_midsize`), is kept until the assemblies replace it. New work
goes on assemblies.

## A new vehicle from one list

`python3 tools/vehicle-kit/list_car.py LIST.json OUT` makes a node-beam car from the parts list
that the beam-free solver also takes ([format](crash-solver.md), "A car that the Kit does not
have"), in half a minute and with no other input. So one file can be crashed in both solvers, and
the slow one shows what the fast one should do.

The list must be a real design: every part with its place, metal and gauge, and what holds it.
That is the work in a new vehicle. The tool does what used to need knowing:

- **Nodes for what crosses the cabin.** The converter shares nodes by the outer surface, and its
  check of strength (Y1) looks along the car only. `kit_midsize` gets round this with 61 hard
  points fitted by hand. A first car from a list had none and passed: its floor had one beam
  across the middle, and its roll cage did nothing. `ask` now takes the points from the members.
- **The check across the car**, which the converter does not make: the beams' strength as a share
  of the steel's.

One rally car with a roll cage (131 listed parts, 1,231 kg with two people), discrete contact, mean
of eight crashes a row; the beam-free solver's is one crash at 25 cm:

| | Steel carried across | Pole, 32 km/h: dent | stops in | Wall, 56 km/h: crush | springs back |
|---|---|---|---|---|---|
| Without the points | 0.08 to 0.10 | 0.63 m | 165 ms | 0.63 m | 0.20 |
| With them | 0.34 to 0.36 | 0.44 m | 101 ms | 0.65 m | 0.30 |
| Beam-free solver | | 0.42 m | 107 ms | 0.61 m | 0.13 |

With the points, taking the cage out lets the pole 6 cm deeper. Without them it made no difference.
They cost 34 nodes and about a tenth more time: 0.68 s of one 2.1 GHz core for a second of the wall
crash, 2.8 s for two such cars half head-on.

Not solved: it springs back from the wall more than before and twice what the beam-free solver
says; one of the eight pole crashes gained 0.4 % of energy; the body has 180 nodes where the rulebook
wants 130 to 166; and the collision skin leaves gaps at the hatch and roof (C1). It has not been
driven, or run on a GPU.

## A vehicle written from nothing: `kit_rally`

`kit::rally` is a three-door rally car of 4.0 by 1.86 by 1.37 m whose shape, structure, cage,
running gear and livery are all source code, with no reference model behind it. It ships beside
`kit_midsize`. About 2,900 lines in files of under 400:

| File | What it says |
|---|---|
| `shape` | The outside, as one surface. Panels, liners, glass and shut lines are cut from it |
| `skin` | Which piece of that surface is which panel, its metal and its hem |
| `frame` | Rails, sills, pillars, subframes and the cage, as paths with a section |
| `gear` | Engine, drive, suspension, wing, seats: masses on their mounts |
| `draw` | What is seen and carries nothing: wheels, lamps, engine bay, cabin, crew, paint |

What any written car needs (smooth curves, members, patches, hems, lamps, pipes, paint) is in `kit::written`.

From `engine/` it builds in about a minute and a half:

```sh
cargo run --locked --release -p engine-softbody-lab --example vehicle_gen_rig -- kit_rally --out "$PWD/out/gen/kit_rally_new"
```

It reduces to 484 nodes and 3,222 beams at 1,230 kg with two people, no rulebook band failed or
waived, and draws 504,000 vertices.

What writing it taught:

- **Loose masses become bodies of their own.** Seats, crew and wiring as riding blocks took the
  nodes that the shell needed, and its skin was too coarse (C1). `Tools::carry` lays such a mass
  evenly on the members that hold it.
- **A thin thing that stands clear needs to be a closed solid.** The wing as open sheets had no
  inside for the beam-free solver and no skin for this one.
- **Name the places that need a node** where the section is low and dull: sills, rail roots,
  tunnel, tail. Without them the converter spent its nodes on the cage, and the cabin had 57 % of
  its steel's strength (Y1).
- **A rail needs a node at every bend, and must run into the next one.** The front rail dropped 20 cm
  to the floor between two nodes, and the rear rail rose at the back seat the same way. Each was
  there one slanting bar holding a tenth of its steel, while the cage above held all of its own. So the
  car was weakest where the front meets the cabin (210 kN, under the 293 kN ahead of it), and at 100 km/h
  into a wall the floor by the back seat went 29 % shorter by the tail's own momentum under a roof that
  lost 2 %: the tail folded down by up to 47 degrees (now 11) with nothing touching it. Now the rear rail runs on
  under the seat, the floor and roof carry their sheet's shear (`sheet_shear`), the strength rises
  from the nose to the cabin, and `kit_breakaway` fails if the tail turns 20 degrees against it.

## A family sedan written from nothing: `kit_sedan`

`kit::sedan` is an ordinary four-door of 4.73 by 1.84 by 1.45 m and 1,450 kg, written like the rally car: no
reference model, no fitted data file. `kit_midsize`, whose four fitted files are 11.5 MB, stays the default and the
yardstick. The sedan's own source is about 1,950 lines, with the same files as above less the livery. It builds with:

```sh
cargo run --locked --release -p engine-softbody-lab --example vehicle_gen_rig -- kit_sedan --out "$PWD/out/gen/kit_sedan_new"
```

It reduces to 539 nodes and 3,618 beams with every rule met and none waived, and draws 331,000 vertices.

| Crash | | `kit_sedan` | `kit_midsize` |
|---|---|---|---|
| Wall, 56 km/h | door openings shorten by, left and right | 5 %, 6 % | 7 %, 7 % |
| Wall, 100 km/h | the same | 17 %, 21 % | 28 %, 38 % |
| Wall at 56, 100 and 190 km/h | crushed by | 0.68, 1.00, 1.65 m | 0.58, 0.94, 1.57 m |
| | peak | 54, 108, 205 g | 50, 123, 242 g |
| | leaves the wall with, of its speed | 28, 8, 4 % | 16, 10, 6 % |
| | parts that come off | 7, 8, 10 | 0, 1, 2 |
| | deepest point in the wall | 0, 0, 0 cm | 0, 0, 15 cm |
| Pole in its side, 32 km/h | cabin narrower by, at most | 8.8 cm | 1.6 cm |
| Struck in its side at 56 km/h | the same | 6.0 cm | 2.3 cm |
| Slow press, from above, nose, side | takes at most | 1.2, 0.2, 0.9 MN | 1.9, 0.2, 1.3 MN |
| Pole at windscreen height, 160 km/h | links of sheet torn | 102 | 12 |

What writing it taught:

- **Find what pushes before making anything stronger.** At 56 km/h the door openings closed by up to 31 %. A hot-pressed
  hinge pillar, a hot-pressed roof rail and a second upper rail were each tried first, and none was needed. Taking parts off one
  by one settled it: without the engine they closed by 8 %, without the bonnet, the wings or the tyres by as much as before.
  The block stood 0.22 m from the firewall and arrived there with the car's speed still on it. It now sits over the axle.
- **What is bolted to a block is one body with it.** The front subframe's torque rod ran to the engine. So the converter made
  them one lump, whose box is drawn round all the mass it carries, and it could not fold. The rod now holds on the bar across the
  firewall, and the subframe is a body of its own.
- **Check each length against what the stop puts through it.** The stop peaks at 43 g, 305 kN a side. The rail behind the front axle
  held 260 (now 590). The rear rail climbs over its axle, where the 300 kg behind push it at 17 cm of lever: 12 kN m at 50 g. Of
  the rails' steel it folded at 9, and at 112 km/h the floor before the axle went 26 % shorter. Hot pressed, climbing evenly and
  running into a longeron as strong, it goes 12 % shorter (15 allowed).
- **The strut pushes on its tower, so the tower needs a node**, and one inboard enough that the converter's links to the hub reach it.

What it does not do: in the side pole at 32 km/h and the side struck at 56 its cabin gives way more than `kit_midsize`'s. Its tail and seats
have `kit_midsize`'s limits. With the velocity form of contact, off by default, the pole run reads 41 to 94 J of gain in
57 kJ: a lifted tyre meets the road in one step, while the body and its contact gain nothing. No GPU has run it.

### No part is a block, and every member can bend

Everything on a car has to give, so a slow press must be able to flatten it. `engine_softbody::press` closes a plate
on a parked car at 2 m/s, down or against its nose or side; the `vehicle_press` example says what each 5 cm took.
Before this, `kit_rally` stopped the plate dead: 36 MN from above, 34 MN from the side.

- **The converter made blocks.** An engine, a tank, a wheel and every part that comes off was a frame of links that could
  neither yield nor break. Each now gives at what its own section holds, from its material (`Breakaway::solids`,
  `Loose::gives_n`, `fe_import::kit_car::loose::gives`). Rule B16 fails the build if any body is held by links that never give.
- **Every member has a node to bend at.** Rule N9 now follows the steel of each part. It allows a run of 0.50 m on a bumper bar
  and 0.70 m on anything else, and a longer one fails the build. The old finder mixed up members that
  passed close by, so its twelve finds could not be judged. The cage's 20 nodes for this (`Breakaway::bend_nodes`) are paid for beside the skin's.
- **A part that comes off is drawn round by its frame.** `loose::hull` follows the drawing in rings, up to four bays long. The
  side skirt was a straight box through the sill and the door; torn loose by a pole it passed through the cabin. Now it does so in 0 of 175 sampled moments.
- **A ring needs all its links.** The converter makes no link under 0.12 m, so a lamp's narrow rings lost eight of 27, could fold for
  nothing, and the lamp sagged 12 mm by its own weight. Rings are now wide enough, and a missing link is an error. `kit_designs` had caught it.
- **A point with no face still has to meet walls.** The points behind a part's skin, and those that give the bonnet its depth, met
  nothing: up to 0.44 m in the wall at 190 km/h. They meet walls and other cars now, and still not their own.

- **A block has no strength of its own.** An engine's links together held what solid metal of its weight holds, 17 MN. They
  now hold what a gearbox case that wide does before it crushes, 0.88 MN whichever way it is pressed (`kit::loose::squash`).
  Rule B16's second row bounds the strongest single body at 1.87 MN, the 210 tons of a press that cracks bare engines.
- **Bending points leave the car's own nodes alone.** `local_points` take the last numbers and move no other node. Links
  and stops near them are chosen afresh, so the bumper bar's bolts now reach the new one in the radiator support.
- **The radiator support's drawing hung on a 23 cm arm.** It was fitted over the support's whole height, so when the nose
  turned round a half wall the arm swung 97 mm into it. Fitted over one node spacing it is 11 cm, and at most 41 mm in eight starts.

Every shipped design is judged, `kit_midsize` with the rest, from `kit::midsize` (`kit_sedan` in its own section above). Most force on the way, at 2 m/s, with
nothing past a plate and no crossing:

| Pressed | To | `kit_midsize` | before | `kit_rally` |
|---|---|---|---|---|
| From above | 33 % of its height | 1.9 MN | 6.9 MN | 1.3 MN |
| On the nose | 25 % of its length | 0.8 MN | 0.3 MN | 0.3 MN |
| From the side | 35 % of its width | 1.8 MN | 9.5 MN | 0.9 MN |

`kit_press` allows 2.94 MN, what the strongest car balers have. Most have 1.5 to 1.6 MN, but take stripped bodies. A crusher closes
on whole cars to 0.61 m with 1.41 MN; the sedan takes 1.2 to 1.4 MN there. The test's control makes the sedan's engine and tank blocks again: 5.1 MN.

What the press does not say:

- **A packed car is about twice as strong as a real one.** Links of 0.25 to 0.6 m that stop shortening at 0.1 m
  (`MIN_REST`) cannot fold as fine as sheet. So the test stops at a third, and a real baler goes on.
- **The force varies by a third or more** between runs that differ in nothing but the solver's iterations.
- **The press finishes contact that a crash gives up on.** A stack caught between the plate and the ground does not settle in 32
  iterations, and the solver then holds all that touches rigid for that step: the plate stopped at over 1,000 MN, whatever the
  car's strength. The press solves the groups left over directly (`Dat::solve_stalled_exactly`). Crashes do not, so one that
  squeezes a car between something heavy and the ground can still freeze it for a step.

The sedan pays for it in time: 1.07 s of the 100 km/h wall crash, loading included, takes 1.51 s of one CPU core with the everyday contact
(1.21 before) and 4.2 s with the velocity form (2.9). It has 534 nodes for 481. No GPU has timed it.

What is still wrong with `kit_midsize`, each a test that fails:

- **Its sheet and plastic never tear**, on either car: only joints let go. In the half wall at 108 km/h two points of the bumper
  cover end 2.4 times as far apart as they were, and its drawing stretches 1.66 times against 1.6 (`kit_bumper`). The
  sedan before did so in four of eight starts, though not in the one that the test runs.
- **A boot-lid brace is too stiff for the little it holds**: 58 N at 0.12 mm. On its wheels at 50 km/h it yields by 0.001 mm
  (`kit_unstruck`). Before, it stood at 99.9 % of that load.
- **Contact adds 0.6 J in one step of the pile-up's third car** (`sedan_crush`, `pressed_hit`), by the freeze above. The sedan before does too, with 24 or
  28 iterations.

The machines' figures are their sellers': [crusher](https://recyclingproductnews.com/product/5356/model-10-hs),
[baler](https://surplusrecord.com/listing/enerpat-amb-sce-6000-mobile-car-logger-baler-34-x-26-bale-hardox-500-new-1105606/),
[the range of balers](https://pdf.directindustry.com/pdf/enerpat-america/car-baler/62589-1139300.html).


### Every sheet tears, and paint slides

A low bar across the road at windscreen height (`tests/kit_low_bar.rs`) showed two faults. A roof, a pillar or a door skin
could be drawn to any length and still hold, so nothing but bolts and clips ever let go. And the bodywork's friction, 0.7
on the solver's concrete curve, dragged at 0.72 at 100 km/h and took half of the energy the bar took.

- **A link tears at what its steel can stretch.** `fe_import::kit_car::tear` gives every yielding link in sheet, bar and
  moulding the elongation at fracture of the sheet beside it, scaled from the 80 mm coupon to its own length by Barba's law:
  `A80 (0.6 + 0.4 x 80 mm / L)`. A80 runs from 32 % at 320 MPa of tensile strength to 5 % at 1,300 MPa, the standards' minima.
  Rule B17 fails the build if a link in sheet can stretch for ever.
- **Bodywork's friction is 0.35.** On the same curve that is 0.42 at rest, 0.26 sliding and 0.36 at 100 km/h. Crash models
  checked against full-scale barrier tests use 0.2 to 0.25 for painted steel on steel. One number serves walls, the road and other
  panels, so a car on its roof now slides at 0.21 to 0.3, which is low for metal on asphalt.

What the steel says, from the posts' own sections and before any run: to bend every post flat and draw it apart under a pole
1.10 m up takes 174 kJ on the sedan and 159 kJ on the rally car. At 56 km/h they have 176 and 149 kJ, so a car that stops
under the pole is what physics says, and a test of a sedan into a trailer's side at that speed ended the same way.
At 100 km/h they have three times that. The posts lean back about 30 degrees from flat, though, so a pole also slides up them and pushes the
roof down and the car under it. That there is energy enough to take a roof off does not say that it comes off.

| Pole 1.10 m up | `kit_midsize` before | now | `kit_rally` before | now |
|---|---|---|---|---|
| 56 km/h | stops under it | stops under it | thrown back at 4 | stops under it |
| 100 km/h | leaves at 42 | 61 | 31 | 57 |
| 160 km/h | leaves at 93 | 106 | 94 | 105 |
| Front posts at 160 | stretched, whole | up to 26 % stretch, one parts in one run of two | stretched, whole | 8 of 16 links parted, the roof peels back |

In eleven other crashes (walls at 56 to 190 km/h, half wall, pole, car against car) no colliding node enters an obstacle and at
most 0.03 % of the energy is gained. Crush moves by 0.1 m or less, except where two rally cars meet at 100 km/h each: 0.76 to
0.61 m on one of them. At 190 km/h points of the rally car that do
not collide reached 66 mm into the wall (50 allowed). Since its engine is closed on every side (rule C11) none does.

Strict contact may not fall back on moving a pinched patch rigidly, so it stops where it cannot settle a step. Over five crashes
(walls at 100, 112 and 190 km/h, half wall at 56, pole at 84), two cars and eight starts it stops in 14 of 80, 9 with the sedan and 5
with the rally car. `kit_breakaway` has one start of each and passes them. Its pole at 84 km/h stands 70 cm beside the middle, in line with the front
wheel. At 25 cm, where it stood before, the closed engine now takes the pole and the wheel keeps its joints.
Neither more iterations nor the direct solve cures it. Ordinary contact finishes them all.

`whole_car_mirror_scrape` drives the car's side past a post. At 50 km/h a mirror used to tear off, and since the sedan's body can
be crushed none does; at 80 km/h both do. Mirror and mounts are the same as before. The post used to sink 6 to 12 cm into the body and drag the mirror with
it; now it stays within 1 cm of the surface, and at 50 km/h the mirror folds back 66 degrees with only its detent released.

A tear also exposed a gap in strict contact between two cars. A link between two skin points is not guarded, so another car's panel
may already lie across it when the skin on one end tears away. It was then guarded while crossed, which nothing can prevent. Now it
is guarded from the first step that starts clear of it (`dat_surface::surfaces_at`).

The slow press closes on both cars as before. Its most force from above, the side and the nose is 1.7, 1.7 and 1.0 MN on the sedan
(1.8, 1.7 and 0.3 without tears) and 1.3, 0.5 and 0.4 MN on the rally car (1.3, 0.7 and 0.3).

The Vehicle Lab page draws a tear only with `sheetFracture=1`, and only in the sedan's hood and front cover. Elsewhere it still
stretches the paint across the gap, up to 3.3x on the hood before any cut. `kit_bumper` holds the paint on metal that is whole to 1.6x
(1.35x is the most, on the cover) and lets 6 % of a sheet lie stretched over a tear (5.3 % of the cover, 0.1 % of the hood).
The replays of `tools/crash-replay` cut every tear.

### Kit cars on the website

The web build generates every car in `SHIPPED`, and the Vehicle Lab, One World and Brick Ring Drive offer them under Car (`?car=kit_rally`).
The pages' list is `KITS` in `engine-webgpu/vehicle-default.mjs`; `tests/kit_cars.test.mjs` fails when it differs from `SHIPPED`. A model whose
paint has vertex colours has a livery: the pages draw it as it is instead of in one paint colour.

What it does not say: no pillar was cut in a test to compare with; a link has no notch, so a thin pole does not cut into a
post's edge; the limits are the standards' minima, not coupons; and it ran on the CPU solver only.

### What comes off, and solid wheels

A design lists what is bolted on (`kit::loose::Breakaway`, given in `kit::wholes`; `kit_midsize`
lists nothing yet, only its solids, wheels and joints). `kit_rally` lists its splitter, lamps, skirts,
wing, mirrors, radiator, intercooler, battery and airbox. The converter
(`fe_import::kit_car::loose`) then does three things:

- **Each is a body of its own**: four to fifteen nodes round its drawing, with the mass that the
  design gave it, on the fastenings that the design's joins list. A fastening holds what its
  hardware does (a bolt tearing out of its sheet is `loose::tears_out`, 2.5 f d t from EN 1993-1-8).
- **A joint lets go once drawn out by 20 mm**, whatever its force: these and every hinge, latch and
  mount. Before, a joint only yielded. Its beams stretched 14 to 32 cm and nothing parted.
- **Wheels are solid**: a raycast wheel meets the ground along one line and nothing else, so walls
  and other cars went through it. Twelve points round each tread meet them now, without friction
  (they do not turn), and push-only stops hold the sill, pillar and door off the axle by the tyre's
  radius.

What finding that out taught:

- Hulls packed among the car's own panels are pressed on from all sides, and there contact made
  0.26 % of energy. Without faces they made none. A part has faces only where it stands clear.
- Without faces on the tyres two cars' wheels ran through each other head-on. With faces all round
  they made 0.12 %. Faces on the side that looks out of the car do neither.
- `detached_parts` counts a stop as a bond, so it read 0 with parts lying on the floor. `free_parts`
  leaves the stops out.

The replay (`tools/crash-replay`, `debris.js`) draws the glass, splinters and flakes that such a crash
scatters. They are worked out from the finished recording and nothing of them goes back into it.

### What it does in a crash

One run a crash, continuous contact, `DAT_RESPONSE=vel`, on the CPU. Crush and spring-back are
those of a point in the cabin (`ref.dyn_crush`, `ref.restitution`), as real tests measure them:

| | Crush | Springs back | Parts off | Of 104 joints, opened | Energy created |
|---|---|---|---|---|---|
| Wall, 40 km/h | 0.45 m | 0.44 | 4 (27 kg) | 25 | 0.00 % |
| Wall, 56 km/h | 0.59 m | 0.28 | 4 (27 kg) | 28 | 0.00 % |
| Wall, 100 km/h | 1.13 m | 0.15 | 7 (31 kg) | 41 | 0.00 % |
| Wall, 190 km/h | 1.69 m | 0.08 | 10 (37 kg) | 62 | 0.00 % |
| Head-on, 56 km/h each | 0.60 m | 0.26 | 7 and 6 | 33 and 31 | 0.00 % |
| Half head-on, 56 km/h each | 0.80 m | 0.09 | 3 and 4 | 23 and 23 | 0.00 % |
| Head-on, 100 km/h each | 0.96 m | 0.17 | 8 and 8 | 43 and 41 | 0.00 % |
| Offset block, 64 km/h | 0.99 m | 0.05 | 7 (32 kg) | 34 | 0.00 % |
| Pole, 32 km/h | 0.09 m | 0.34 | 1 (1 kg) | 2 | 0.00 % |

In the offset crash the struck footwell goes back 4 to 5 cm over four starts a few millimetres apart. It was 24 to 29 before every
body could give and every member had a node to bend at.

The nose is cut out where the block of the offset crash hits it. Two faults had made it a straight slant, and the build
fails for either now:

- The bar between the front rails had no node on it for 0.62 m, so it could not fold. It has one in the middle; rule
  N9 allows a bumper bar 0.50 m (`fe_import::member_gaps`).
- The plastic cover held on by 1,032 kN. The converter gave each of a clip's nine links or so the whole of its
  strength, and only `kit_midsize`'s front shared it out. A cover's bolt now holds what tears it out of 2.6 mm of
  plastic, 2.9 kN (`Breakaway::covers`), and rule P3 allows one fastening 12 kN. The cover comes off the body at 64 km/h
  into the block, and stays on at 5 km/h into a wall.

The steel behind it still slants more than a block's edge would leave it: the struck rail's tip ends 44 to 84 cm back and the far rail's 11 to 26.

Real sedans at 56 km/h crush 0.67 m and spring back 0.13 to 0.20. This is a lighter car with a
welded cage, for which there is no test to hold it to. Nothing is more than 0.05 m in a wall at any
sampled moment of these runs, and no colliding node is in one at all.

At high speed it was held against film of real cars hitting walls and poles at 84 to 200 km/h. Three faults came out:

- **The tail folded against the cabin behind the seats.** The converter takes the biggest panel across the car for the
  wall between cabin and tail, and it took the roll hoop: a tube, but as wide and as tall as a wall. All behind it was then given
  the strength of a crumple zone, a third of the cabin's. A boundary panel must now fill 0.3 of its outline
  (`strength_cabin::ACROSS_FILL`).
- **A wheel could not come off.** 3,600 kN of links held each knuckle. A joint now holds what shears its bolt, 57.5 kN
  (`Breakaway::knuckle_n`), and rule P11 fails a knuckle joint of over 168 kN. A pole at 84 km/h tears two of the four
  joints of the wheel it meets (one in one of eight runs); at walking pace none lets go.
- The replay drew the wheels sinking into the road by their suspension's travel. `drape` keeps them on it.

Medians over four starts a few millimetres apart (single runs scatter: at 200 km/h the dive runs from 25 to 157°):

| Wall at | Tail bent against the cabin | Floor from the cabin to the rear axle (1.3 m) shorter by | Nose-down dive |
|---|---|---|---|
| 84 km/h | 1 → 2° | 5 → 3 % | 16 → 4° |
| 112 km/h | 6 → 5° | 22 → 8 % | 42 → 4° (film about 65) |
| 160 km/h | 18 → 21° | 59 → 28 % | 60 → 68° |
| 200 km/h | 30 → 27° | 76 → 51 % | 88 → 79° |

(Left: before every body could give; right: now.) `kit_breakaway` fails if that floor goes 15 % shorter at 112 km/h (over four starts it goes 7 to 8 %; 18.6 with the hoop fault put back). Measured over a shorter stretch, the answer hangs on which
nodes are in it (19 to 41 % for one car), so older figures for it are not to be compared with these.

Not right yet:

- **At 160 and 200 km/h the tail still bends 21 and 27°.** The nose is used up after 25 ms. The caged cabin then stops at up to 160 g, and the
  floor behind the seats has to stop the 290 kg behind it. It holds about 305 kN, which is 105 g, so it folds, while roof and cage
  shorten by under 2 %. Two changes to the parts were tried, a lower cage tube run to the hoop's foot and one more tube
  beside it: 22 to 24° at 160 km/h, no gain, neither kept.
- At 112 km/h the car no longer dives: 4° where film of a real car shows about 65. Which of the changes did it is not known.
- Pressed below 26 % of its height (0.42 m) the plate stops for some steps. The solver's last resort for a tangle it cannot resolve moves all of it
  and the plate as one rigid piece (`rigid_zone`), so this is no property of the car.
- The replay draws the wheels and the crew as fixed shapes. They do not flatten, though the solver's wheels do.
- The wheel that a pole hits hangs on by the joints it has left. In the film it flies off.
- **It springs back too far at 40 and 56 km/h.** Its whole mass leaves the wall at 0.28 of the speed it
  came with at 56 (0.19 before the front was rebuilt; measured before the tail was put right), and the cabin point at 0.35, because the car
  pitches. Thinner front rails, and engine stops that yield, did not change it. The cause is not known.
- What contact removes is UNVERIFIED: between two cars its meter reads more than the crash's whole
  energy, and at 190 km/h into a wall 1,266 of 1,714 kJ.
- The exhaust, mudflaps, skid plate and wings (fenders) do not come off yet.
- What holds each part is worked out from its hardware. No pull test has checked it.
- It costs more: 484 nodes and 3,222 beams, from 299 and 2,144 before parts came off. A second of the
  100 km/h wall crash takes 0.94 s of one CPU core with discrete contact, from 0.58, and its worst
  sixtieth of a second 23 ms, from 16. With continuous contact it takes about 4 s (measured at 420 nodes).
- The solver leaves nodes in the wheels: up to 16 of a car at the worst moment of the head-on crash at 100 km/h, 3 to 6 at
  the end, sill and door nodes above all, as deep as 0.24 m from an axle. A tyre's collision faces look outwards only. The replay
  drew whole panels and sills through the spokes for it. `drape` now lays them against the wheel
  ([what it does](deformable-vehicles.md#creases-and-tears-engine-drape-a-trial-that-no-page-uses-yet)), so
  the drawing stands up to a wheel's width from those nodes.
- It has not been driven, or run on a GPU.

## What a kit car models, and what it leaves out

A government crash model draws 600 to 1,000 steel sheets. A node-beam car of a few hundred
nodes cannot carry them, and does not need to: a sheet matters to a crash by the force it
can carry across a section of the car, and by its mass. Measured on four reference cars
(`tools/vehicle-kit/part_need.py`: the car cut by planes along it, across it and
horizontally; each catalog part's share of the body's steel force on each plane):

1. **About 40 parts carry the load.** Each is in the catalog and is written as a kit part.
   Between 320 and 500 of a reference's sheets fold into them: a part is one closed
   section or one panel, at the gauge its sheets have by area and the grade they have by
   mass. Reinforcements, patches and doublers are not drawn; they are in that gauge.
2. **What must match for a part** is what the reduction reads: its mass, its gauge and
   grade, where it starts and ends (its extent in the layout), the force its section
   carries along its axis, and what it is fastened to and how. Its exact stamped shape is
   not matched (beads, holes, flanges): a closed section is a box of the right size, a
   panel a surface in the right place.
3. **No part is left out of the drawing.** Load decides how a part is carried, sight
   decides whether it is drawn, and they are measured apart (`part_seen.py`: every surface
   looked at from ten directions as the car stands, through the glass, from below, and
   again with the closures off). Nearly every catalog part is seen at rest or from below,
   and the rest are revealed once a door, hood or fender is torn away (second table
   below). Six small parts never carry 5 % of any section in most cars (first table):
   they are still drawn, and structurally they are their host's steel (a roof bow in the
   roof, a header in the screen's frame), not members with nodes of their own.
4. **Everything else is blocks, and drawn.** The steel that is not body (35 to 40 % of a
   reference's sheet steel: wheels, brakes, suspension arms, powertrain covers, seat
   frames, exhaust, steering) is carried as rigid blocks on their real bolts (`kit::mech`),
   never as sheet. Wheels, exhaust, suspension, the powertrain and the seats are seen (from
   below, through the glass, with the hood off), so each block has its drawn solid.
5. **Closures count.** Door inners and beams, the hood and the trunk lid each carry 9 to
   45 % of some section: they are parts with their own steel, hinges and latches, not skin.

The bars a part is held to (`tools/vehicle-kit/twin_parts.py`, a twin against the car it
recreates): mass 15 %, gauge 0.2 mm, yield 20 %, each bound of its extent 0.05 of the
layout (wheelbase, roof height, half width), section force 20 %; a group's mass 10 %.

### The parts, by the load they carry (ranges over four reference cars)

| part | group | in cars | mass kg | % of body steel | largest share along % | across % | up % | |
|---|---|---:|---:|---:|---:|---:|---:|---|
| bumper_beam_front | Front structure | 4 | 4.5 to 6.7 | 0.8 to 1.5 | 2 to 100 | 8 to 16 | 11 to 21 | NEEDED |
| b_pillar | Cabin | 4 | 11.7 to 17.9 | 2.6 to 5.0 | 34 to 58 | 0 to 1 | 12 to 36 | NEEDED |
| front_rail | Front structure | 4 | 9.8 to 22.5 | 2.6 to 4.9 | 37 to 45 | 0 to 9 | 5 to 14 | NEEDED |
| door_rear_beam | Closures | 4 | 1.8 to 5.5 | 0.4 to 1.3 | 9 to 25 | 0 to 0 | 2 to 44 | NEEDED |
| trunk_outer | Closures | 4 | 4.8 to 31.8 | 1.3 to 6.0 | 17 to 44 | 4 to 10 | 4 to 15 | NEEDED |
| rear_panel | Rear structure | 4 | 4.8 to 8.6 | 1.0 to 1.6 | 9 to 43 | 2 to 3 | 1 to 3 | NEEDED |
| radiator_support | Front structure | 4 | 2.4 to 7.7 | 0.5 to 1.7 | 0 to 42 | 1 to 6 | 1 to 10 | NEEDED |
| heel_kick | Cabin | 4 | 2.4 to 13.0 | 0.5 to 2.4 | 0 to 36 | 2 to 4 | 0 to 10 | NEEDED |
| rear_wheel_house | Rear structure | 4 | 11.5 to 23.6 | 2.2 to 5.2 | 11 to 34 | 0 to 0 | 5 to 8 | NEEDED |
| subframe_front | Front structure | 4 | 10.4 to 26.6 | 2.9 to 5.8 | 24 to 34 | 7 to 18 | 0 to 0 | NEEDED |
| rear_rail | Rear structure | 4 | 14.6 to 24.0 | 3.2 to 4.5 | 29 to 33 | 0 to 10 | 9 to 21 | NEEDED |
| bumper_beam_rear | Rear structure | 4 | 0.6 to 9.3 | 0.1 to 2.0 | 0 to 32 | 0 to 13 | 0 to 12 | NEEDED |
| trunk_inner | Closures | 4 | 0.1 to 9.0 | 0.0 to 2.0 | 0 to 32 | 0 to 2 | 0 to 20 | NEEDED |
| crash_box | Front structure | 3 | 0.1 to 4.0 | 0.0 to 1.1 | 7 to 31 | 0 to 0 | 1 to 5 | NEEDED |
| hinge_pillar | Cabin | 4 | 5.4 to 14.5 | 1.5 to 3.2 | 7 to 30 | 0 to 0 | 4 to 11 | NEEDED |
| sill | Cabin | 4 | 12.1 to 29.0 | 2.7 to 6.3 | 12 to 28 | 0 to 0 | 1 to 4 | NEEDED |
| door_rear_inner | Closures | 4 | 14.5 to 26.6 | 4.0 to 5.8 | 16 to 27 | 0 to 0 | 7 to 16 | NEEDED |
| rear_floor | Rear structure | 4 | 12.8 to 19.9 | 3.2 to 4.3 | 14 to 27 | 7 to 8 | 3 to 5 | NEEDED |
| door_front_inner | Closures | 4 | 23.1 to 35.1 | 4.4 to 7.7 | 11 to 27 | 0 to 0 | 9 to 20 | NEEDED |
| c_pillar | Rear structure | 4 | 2.3 to 18.7 | 0.5 to 3.5 | 10 to 26 | 0 to 3 | 3 to 24 | NEEDED |
| rail_root_torque_box | Front structure | 4 | 13.0 to 19.9 | 2.8 to 4.3 | 19 to 24 | 6 to 26 | 0 to 9 | NEEDED |
| a_pillar | Cabin | 4 | 4.7 to 8.6 | 1.3 to 1.6 | 8 to 12 | 0 to 1 | 14 to 25 | NEEDED |
| floor_cross_member | Cabin | 4 | 8.7 to 16.8 | 1.9 to 3.9 | 11 to 21 | 2 to 24 | 0 to 0 | NEEDED |
| strut_tower | Front structure | 4 | 4.9 to 7.7 | 0.9 to 1.8 | 17 to 23 | 0 to 0 | 3 to 3 | NEEDED |
| hood_outer | Closures | 4 | 4.7 to 11.6 | 1.3 to 2.5 | 14 to 22 | 3 to 4 | 0 to 1 | NEEDED |
| firewall | Front structure | 4 | 6.6 to 17.4 | 1.8 to 3.8 | 10 to 20 | 3 to 10 | 2 to 5 | NEEDED |
| fender | Closures | 4 | 4.7 to 7.1 | 1.3 to 1.6 | 6 to 19 | 0 to 0 | 2 to 4 | NEEDED |
| tunnel | Cabin | 3 | 7.3 to 16.1 | 1.6 to 3.0 | 8 to 16 | 14 to 19 | 0 to 1 | NEEDED |
| parcel_shelf | Rear structure | 3 | 7.2 to 12.9 | 2.0 to 2.8 | 18 to 19 | 3 to 6 | 8 to 18 | NEEDED |
| cowl | Front structure | 4 | 5.2 to 11.1 | 1.4 to 2.1 | 9 to 19 | 4 to 4 | 0 to 0 | NEEDED |
| body_side_outer | Cabin | 4 | 28.3 to 34.1 | 5.7 to 7.9 | 14 to 18 | 0 to 1 | 10 to 17 | NEEDED |
| roof_rail | Cabin | 4 | 7.0 to 8.6 | 1.5 to 2.0 | 6 to 10 | 0 to 1 | 1 to 18 | NEEDED |
| door_front_outer | Closures | 4 | 11.2 to 14.6 | 2.7 to 3.1 | 9 to 17 | 0 to 0 | 4 to 8 | NEEDED |
| hood_inner | Closures | 4 | 3.4 to 12.0 | 0.9 to 2.6 | 9 to 17 | 2 to 7 | 0 to 3 | NEEDED |
| floor_pan | Cabin | 4 | 7.2 to 14.0 | 2.0 to 3.1 | 6 to 16 | 3 to 7 | 0 to 0 | NEEDED |
| header_rear | Cabin | 4 | 0.6 to 1.8 | 0.1 to 0.4 | 0 to 15 | 0 to 2 | 0 to 0 | NEEDED |
| door_front_beam | Closures | 4 | 3.2 to 6.8 | 0.7 to 1.3 | 12 to 15 | 0 to 0 | 0 to 11 | NEEDED |
| door_rear_outer | Closures | 4 | 9.0 to 11.2 | 2.1 to 2.5 | 9 to 14 | 0 to 0 | 3 to 11 | NEEDED |
| upper_rail | Front structure | 4 | 3.3 to 6.0 | 0.8 to 1.1 | 5 to 12 | 0 to 0 | 1 to 9 | NEEDED |
| roof_panel | Cabin | 4 | 11.0 to 16.8 | 2.5 to 3.2 | 7 to 11 | 5 to 8 | 0 to 0 | NEEDED |
| front_wheel_house | Front structure | 3 | 1.3 to 4.7 | 0.2 to 1.0 | 4 to 12 | 0 to 0 | 0 to 7 | DROP |
| roof_bow | Cabin | 3 | 0.5 to 3.8 | 0.1 to 0.8 | 0 to 12 | 0 to 4 | 0 to 0 | DROP |
| rear_cross_member | Rear structure | 3 | 1.6 to 7.6 | 0.3 to 1.4 | 0 to 10 | 1 to 5 | 0 to 1 | DROP |
| header_front | Cabin | 4 | 0.9 to 1.8 | 0.2 to 0.4 | 0 to 10 | 1 to 2 | 0 to 0 | DROP |
| quarter_inner | Rear structure | 1 | 1.7 | 0.4 | 7 | 0 | 2 | DROP |
| rear_bulkhead | Rear structure | 1 | 2.9 | 0.6 | 6 | 3 | 1 | DROP |

40 parts needed, 0 folded into a host or carried as mass, 6 dropped (needed: at least 5 % of some plane's force in most cars; folded: under that and at least 1 % of the body's steel)

### The parts, by what can be seen (ranges over four reference cars)

| part | in cars | surface m2 | seen at rest | more with closures off | seen from below | |
|---|---:|---:|---:|---:|---:|---|
| not steel (trim, plastics, rubber) | 4 | 37.46 to 254.15 | 11.40 to 34.60 | 5.43 to 9.11 | 2.13 to 3.66 | DRAWN |
| body_side_outer | 4 | 4.38 to 4.91 | 2.45 to 3.03 | 1.58 to 2.09 | 0.22 to 0.75 | DRAWN |
| roof_panel | 4 | 1.66 to 2.45 | 1.66 to 2.36 | 0.00 to 0.02 | 0.00 to 0.01 | DRAWN |
| door_front_outer | 4 | 1.62 to 2.27 | 1.59 to 2.13 | 0.00 to 0.00 | 0.10 to 0.34 | DRAWN |
| door_rear_outer | 4 | 1.33 to 1.89 | 1.33 to 1.68 | 0.00 to 0.00 | 0.08 to 0.25 | DRAWN |
| floor_pan | 4 | 1.40 to 2.06 | 0.98 to 1.57 | 0.00 to 0.01 | 0.98 to 1.57 | DRAWN |
| hood_outer | 4 | 0.76 to 1.56 | 0.76 to 1.56 | 0.00 to 0.00 | 0.01 to 0.04 | DRAWN |
| trunk_outer | 4 | 0.80 to 1.64 | 0.80 to 1.40 | 0.00 to 0.00 | 0.00 to 0.00 | DRAWN |
| rear_floor | 4 | 2.16 to 3.14 | 0.53 to 1.21 | 0.07 to 0.45 | 0.45 to 1.18 | DRAWN |
| other_wheels_brakes | 4 | 2.31 to 2.96 | 1.00 to 1.11 | 0.00 to 0.04 | 0.00 to 0.11 | DRAWN |
| other_exhaust | 4 | 1.02 to 1.92 | 0.44 to 1.01 | 0.02 to 0.19 | 0.42 to 0.82 | DRAWN |
| door_rear_inner | 4 | 1.99 to 2.80 | 0.60 to 1.00 | 0.00 to 0.00 | 0.00 to 0.12 | DRAWN |
| hood_inner | 4 | 0.67 to 1.72 | 0.42 to 0.98 | 0.00 to 0.00 | 0.03 to 0.07 | DRAWN |
| fender | 4 | 0.73 to 1.07 | 0.66 to 0.95 | 0.00 to 0.00 | 0.05 to 0.09 | DRAWN |
| sill | 4 | 1.17 to 2.53 | 0.35 to 0.94 | 0.15 to 0.35 | 0.20 to 0.88 | DRAWN |
| door_front_inner | 4 | 2.73 to 3.12 | 0.59 to 0.92 | 0.00 to 0.00 | 0.00 to 0.19 | DRAWN |
| parcel_shelf | 3 | 1.17 to 1.93 | 0.08 to 0.87 | 0.27 to 0.36 | 0.00 to 0.01 | DRAWN |
| rear_wheel_house | 4 | 1.66 to 3.11 | 0.32 to 0.83 | 0.10 to 0.62 | 0.13 to 0.32 | DRAWN |
| tunnel | 3 | 0.69 to 1.65 | 0.31 to 0.82 | 0.00 to 0.00 | 0.31 to 0.82 | DRAWN |
| other_suspension | 4 | 1.66 to 2.16 | 0.48 to 0.69 | 0.07 to 0.12 | 0.47 to 0.56 | DRAWN |
| other_fuel | 3 | 0.07 to 1.72 | 0.05 to 0.67 | 0.00 to 0.00 | 0.05 to 0.64 | DRAWN |
| subframe_front | 4 | 0.72 to 1.50 | 0.41 to 0.67 | 0.03 to 0.12 | 0.40 to 0.66 | DRAWN |
| rail_root_torque_box | 4 | 0.78 to 1.46 | 0.34 to 0.60 | 0.01 to 0.02 | 0.29 to 0.54 | DRAWN |
| rear_rail | 4 | 1.07 to 1.71 | 0.27 to 0.59 | 0.01 to 0.15 | 0.25 to 0.46 | DRAWN |
| firewall | 4 | 1.01 to 1.97 | 0.16 to 0.58 | 0.06 to 0.22 | 0.09 to 0.55 | DRAWN |
| other_powertrain | 4 | 1.13 to 2.51 | 0.28 to 0.54 | 0.24 to 0.63 | 0.06 to 0.48 | DRAWN |
| trunk_inner | 4 | 0.01 to 1.22 | 0.00 to 0.53 | 0.00 to 0.00 | 0.00 to 0.00 | DRAWN |
| floor_cross_member | 4 | 0.74 to 1.47 | 0.26 to 0.51 | 0.00 to 0.01 | 0.25 to 0.51 | DRAWN |
| roof_rail | 4 | 0.64 to 0.93 | 0.17 to 0.51 | 0.10 to 0.16 | 0.00 to 0.00 | DRAWN |
| bumper_beam_rear | 4 | 0.06 to 0.77 | 0.01 to 0.49 | 0.01 to 0.32 | 0.01 to 0.18 | DRAWN |
| cowl | 4 | 0.80 to 1.12 | 0.21 to 0.48 | 0.12 to 0.41 | 0.01 to 0.03 | DRAWN |
| roof_bow | 3 | 0.11 to 0.50 | 0.11 to 0.47 | 0.00 to 0.00 | 0.00 to 0.00 | DRAWN |
| c_pillar | 4 | 0.31 to 2.54 | 0.07 to 0.43 | 0.00 to 0.28 | 0.00 to 0.01 | DRAWN |
| other_subframe_rear | 3 | 0.61 to 0.91 | 0.23 to 0.40 | 0.00 to 0.00 | 0.20 to 0.39 | DRAWN |
| rear_panel | 4 | 0.89 to 1.06 | 0.11 to 0.37 | 0.16 to 0.73 | 0.10 to 0.19 | DRAWN |
| radiator_support | 4 | 0.19 to 0.71 | 0.07 to 0.33 | 0.05 to 0.39 | 0.06 to 0.22 | DRAWN |
| front_rail | 4 | 0.70 to 1.46 | 0.12 to 0.32 | 0.07 to 0.41 | 0.10 to 0.20 | DRAWN |
| a_pillar | 4 | 0.42 to 0.73 | 0.10 to 0.29 | 0.04 to 0.23 | 0.00 to 0.00 | DRAWN |
| hinge_pillar | 4 | 0.60 to 1.57 | 0.03 to 0.26 | 0.24 to 0.71 | 0.01 to 0.15 | DRAWN |
| heel_kick | 4 | 0.25 to 1.04 | 0.01 to 0.25 | 0.00 to 0.00 | 0.01 to 0.24 | DRAWN |
| door_rear_beam | 4 | 0.16 to 0.39 | 0.07 to 0.23 | 0.00 to 0.00 | 0.00 to 0.00 | DRAWN |
| b_pillar | 4 | 1.25 to 1.71 | 0.06 to 0.19 | 0.64 to 1.00 | 0.02 to 0.06 | DRAWN |
| front_wheel_house | 3 | 0.14 to 0.54 | 0.01 to 0.17 | 0.07 to 0.22 | 0.01 to 0.12 | DRAWN |
| door_front_beam | 4 | 0.25 to 0.44 | 0.11 to 0.14 | 0.00 to 0.00 | 0.00 to 0.00 | DRAWN |
| other_seats | 4 | 1.49 to 3.95 | 0.01 to 0.13 | 0.01 to 0.28 | 0.00 to 0.02 | DRAWN |
| header_rear | 4 | 0.12 to 0.29 | 0.08 to 0.12 | 0.00 to 0.00 | 0.00 to 0.00 | DRAWN |
| bumper_beam_front | 4 | 0.35 to 0.68 | 0.03 to 0.11 | 0.23 to 0.45 | 0.00 to 0.10 | DRAWN |
| strut_tower | 4 | 0.40 to 0.63 | 0.05 to 0.11 | 0.16 to 0.34 | 0.03 to 0.08 | DRAWN |
| rear_bulkhead | 1 | 0.24 | 0.09 | 0.04 | 0.09 | DRAWN |
| header_front | 4 | 0.11 to 0.17 | 0.06 to 0.09 | 0.00 to 0.00 | 0.00 to 0.00 | DRAWN |
| other_unnamed | 4 | 0.16 to 0.59 | 0.02 to 0.17 | 0.03 to 0.21 | 0.01 to 0.05 | REVEALED |
| crash_box | 3 | 0.01 to 0.25 | 0.00 to 0.08 | 0.01 to 0.11 | 0.00 to 0.01 | REVEALED |
| upper_rail | 4 | 0.29 to 0.62 | 0.01 to 0.08 | 0.21 to 0.49 | 0.00 to 0.06 | REVEALED |
| other_test_equipment | 1 | 0.39 | 0.03 | 0.31 | 0.03 | REVEALED |
| quarter_inner | 1 | 0.29 | 0.01 | 0.12 | 0.00 | REVEALED |
| rear_cross_member | 3 | 0.15 to 0.53 | 0.01 to 0.10 | 0.00 to 0.03 | 0.01 to 0.10 | HIDDEN |
| other_steering | 4 | 0.20 to 0.97 | 0.01 to 0.08 | 0.00 to 0.03 | 0.01 to 0.04 | HIDDEN |
| other_interior | 4 | 0.55 to 1.59 | 0.00 to 0.06 | 0.00 to 0.04 | 0.00 to 0.06 | HIDDEN |
| other_brackets | 4 | 0.10 to 0.20 | 0.01 to 0.04 | 0.00 to 0.09 | 0.00 to 0.03 | HIDDEN |
