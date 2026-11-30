# FE import: finite-element car models as a vehicle input

Rubble loads BeamNG JBeam and Rigs of Rods `.truck` vehicles. This is the third input: public
finite-element crash models (LS-DYNA keyword decks), converted by a program into a downscaled
node-beam car for the explicit 2 kHz solver. The bar (owner, 2026-11-28): not high precision;
programmatic, repeatable and scored, so every change to the conversion can be tested.
The plan and its stages (read, reduce, emit, scorecard) are in the branch's first commits;
stage 1 of the earlier spike is `fe-import-spike.md`.

**State (2026-11-28): the models are downloaded and the reader reads all of them. The back
end (the coarse car, its fit, the emitter and the lint gate) exists and is tested on a
hand-built car. The reduction (summary to coarse car, "The reduction" below) converts the
box car and five real models with no hard lint failure; four of the five park within 5 mm.**

## The models

Every vehicle model linked from NHTSA's page (https://www.nhtsa.gov/crash-simulation-vehicle-models)
and from the CCSA's (https://www.ccsa.gmu.edu/models/), vehicle models only (no dummies, seats,
sled bucks or MADYMO occupant models). The list, with every URL, is data:
`engine/tools/fe-import/models.json`.

```
python3 -I engine/tools/fe-import/fetch_models.py inspiration/fe-models [ID ...] [--list]
python3 -I engine/tools/fe-import/fe_census.py inspiration/fe-models --out engine/out/fe-import
```

`fetch_models.py` is resumable and writes each model's `SOURCE.md` (URL, date, bytes, SHA-256,
extracted files). **The models are local only**: `inspiration/` is gitignored, nothing in a
test or build reads it, and neither a model nor a car converted from one is committed or
shared (the decks state no licence; the earlier ruling for the Camry holds for all of them).

Not fetched:

- **2011 Honda Accord (baseline)** (EDAG for NHTSA): HTTP 403 on 2026-11-28 (the page still links the retired www-nrd host); not fetched.
- **2014 Chevrolet Silverado 1500 (mass-reduction study, original development files)** (EDAG for NHTSA): HTTP 403 to a scripted request on 2026-11-28; not worked around (open the link in a browser to fetch it by hand).
- **2015 Toyota Camry (baseline v1)**: the page also links countermeasure variants cm1, cm2, cm3: HTTP 404 on 2026-11-28.

## The census: what the reader makes of each

`fe_census.py` runs the deck reader (`lsdyna_deck.py`) on every run deck and records what it
finds (`engine/out/fe-import/census.json`, `.md`). All read. Units are tonne, mm, s, N in every
one. "Materials not understood" are material models whose first card is read as density,
modulus and Poisson's ratio only: the converter must handle each or state what it does with it.

| Model | Run deck | Nodes | Shells | Solids | Beams | Parts | Spot welds | Rigid bodies | Joints | Materials not understood |
|---|---|---|---|---|---|---|---|---|---|---|
| 2014 Honda Accord (interior and restraints, updated passenger airbag) (EDAG / VTTI for NHTSA) | `accord-2014-edag-updated` | 1,343,047 | 1,183,343 | 53,846 | 0 | 737 | 0 | 613 | 0 | (material not read) |
| 2015 Toyota Camry (baseline v1) (CCSA, George Mason University) | `camry-2015-ccsa` | 2,273,769 | 2,052,570 | 218,795 | 5,886 | 1,105 | 7,655 | 1,174 | 5 | none |
| 1997 Dodge Caravan (GWU NCAC) | `caravan-1997-ncac` | 344,774 | 327,199 | 6,253 | 35 | 510 | 5,015 | 470 | 18 | honeycomb |
| 1999 Ford Econoline (GWU NCAC) | `econoline-1999-ncac` | 295,547 | 278,559 | 15,952 | 2 | 400 | 4,628 | 817 | 60 | none |
| 2003 Ford Explorer (GWU NCAC) | `explorer-2003-ncac` | 724,746 | 680,334 | 33,697 | 185 | 924 | 6,842 | 2,109 | 2 | honeycomb |
| 2006 Ford F-250 (GWU NCAC) | `f250-2006-ncac` | 734,613 | 694,722 | 25,903 | 2,306 | 740 | 2,491 | 720 | 45 | viscoelastic |
| 2019 generic automated-driving vehicles (small, mid-size, large, tractor) (CCSA, George Mason University) | `generic-ads-2019-ccsa` 2019-generic-large-ads-vehicle-v1 | 312,049 | 301,802 | 4,899 | 1,515 | 411 | 3,224 | 287 | 5 | damper nonlinear viscous, plastic kinematic, viscoelastic |
| 2019 generic automated-driving vehicles (small, mid-size, large, tractor) (CCSA, George Mason University) | `generic-ads-2019-ccsa` 2019-generic-mid-size-ads-vehicle-v1 | 456,512 | 281,510 | 155,703 | 2,157 | 350 | 969 | 221 | 3 | none |
| 2019 generic automated-driving vehicles (small, mid-size, large, tractor) (CCSA, George Mason University) | `generic-ads-2019-ccsa` 2019-generic-small-ads-vehicle-v1 | 220,540 | 179,851 | 31,458 | 1,231 | 305 | 758 | 186 | 3 | none |
| 2019 generic automated-driving vehicles (small, mid-size, large, tractor) (CCSA, George Mason University) | `generic-ads-2019-ccsa` 2019-generic-tractor-ads-vehicle-v1 | 192,111 | 177,135 | 4,899 | 1,515 | 399 | 3,239 | 290 | 5 | damper nonlinear viscous, plastic kinematic, viscoelastic |
| 1996 Dodge Neon (GWU NCAC) | `neon-1996-ncac` | 283,909 | 267,822 | 2,852 | 122 | 336 | 4,195 | 311 | 12 | crushable foam, honeycomb |
| 2018 Dodge Ram 1500 (detailed v3a, coarse v3d) (CCSA, George Mason University) | `ram-2018-ccsa` 2018-dodge-ram-coarse-v3d | 854,273 | 768,328 | 50,968 | 15,562 | 910 | 6,856 | 732 | 54 | damper nonlinear viscous |
| 2018 Dodge Ram 1500 (detailed v3a, coarse v3d) (CCSA, George Mason University) | `ram-2018-ccsa` 2018-dodge-ram-detailed-v3a | 2,691,783 | 2,606,579 | 57,954 | 15,600 | 972 | 12,013 | 874 | 56 | damper nonlinear viscous |
| 1997 Toyota RAV4 (GWU NCAC) | `rav4-1997-ncac` | 458,024 | 440,578 | 15,737 | 6 | 482 | 3,753 | 390 | 15 | honeycomb |
| 2020 Nissan Rogue (v3) (CCSA, George Mason University) | `rogue-2020-ccsa` | 2,066,203 | 1,716,808 | 1,514,394 | 9,562 | 1,284 | 5,754 | 4,190 | 30 | none |
| 2007 Chevrolet Silverado (detailed v3e, coarse v3a) (CCSA, George Mason University) | `silverado-2007-ccsa` 2007-chevrolet-silverado-coarse-v3a | 262,123 | 236,398 | 12,517 | 2,531 | 603 | 4,497 | 472 | 40 | damper nonlinear viscous, plastic kinematic, viscoelastic |
| 2007 Chevrolet Silverado (detailed v3e, coarse v3a) (CCSA, George Mason University) | `silverado-2007-ccsa` 2007-chevrolet-silverado-detailed-v3e | 979,660 | 907,113 | 53,294 | 3,113 | 721 | 7,136 | 709 | 40 | damper nonlinear viscous, plastic kinematic, viscoelastic |
| 2007 Chevrolet Silverado (GWU NCAC) | `silverado-2007-ncac` | 979,412 | 906,877 | 53,299 | 3,087 | 722 | 7,126 | 707 | 3 | damper nonlinear viscous, viscoelastic |
| 2014 Chevrolet Silverado (detailed v3a, coarse v3a) (CCSA, George Mason University) | `silverado-2014-ccsa` 2014-chevy-silverado-coarse-v3a | 958,917 | 821,483 | 256,085 | 22,403 | 1,503 | 6,371 | 476 | 60 | add erosion, damper nonlinear viscous, spring general nonlinear |
| 2014 Chevrolet Silverado (detailed v3a, coarse v3a) (CCSA, George Mason University) | `silverado-2014-ccsa` 2014-chevy-silverado-detailed-v3a | 2,809,849 | 2,654,099 | 284,286 | 22,403 | 1,498 | 11,583 | 494 | 54 | add erosion, damper nonlinear viscous, spring general nonlinear, viscoelastic |
| 2014 Honda Accord and 2014 Silverado 1500 (structural countermeasure study) (EDAG for NHTSA) | `structural-countermeasure-edag` | 1,351,365 | 1,190,624 | 54,342 | 0 | 617 | 0 | 737 | 0 | (material not read) |
| 2001 Ford Taurus (GWU NCAC) | `taurus-2001-ncac` | 922,007 | 838,926 | 134,468 | 10 | 802 | 5,557 | 1,949 | 38 | none |
| Toyota Venza (baseline) (Lotus Engineering for CARB) | `venza-baseline-lotus` | 1,374,956 | 1,292,761 | 97,094 | 0 | 1,148 | 2,948 | 816 | 66 | orthotropic elastic, simplified johnson cook, spring general nonlinear |
| Toyota Venza (low-mass, high option) (Lotus Engineering for CARB) | `venza-high-lotus` | 1,147,475 | 1,021,826 | 133,619 | 721 | 757 | 0 | 337 | 59 | blatz-ko foam, damper nonlinear viscous, elastic fluid, laminated glass, plastic kinematic, simplified johnson cook orthotropic damage, spring elastoplastic |
| Toyota Venza (low-mass, low option) (Lotus Engineering for CARB) | `venza-low-lotus` | 1,390,023 | 1,282,480 | 100,724 | 0 | 1,174 | 2,948 | 816 | 66 | orthotropic elastic, simplified johnson cook, spring general nonlinear |
| 2010 Toyota Yaris (detailed v2j, coarse v1l) (CCSA, George Mason University) | `yaris-2010-ccsa` 2010-toyota-yaris-coarse-v1l | 393,317 | 358,503 | 15,245 | 4,685 | 921 | 2,828 | 770 | 44 | none |
| 2010 Toyota Yaris (detailed v2j, coarse v1l) (CCSA, George Mason University) | `yaris-2010-ccsa` 2010-toyota-yaris-detailed-v2j | 1,488,733 | 1,255,039 | 259,803 | 4,802 | 942 | 3,110 | 864 | 44 | none |
| 2010 Toyota Yaris (GWU NCAC) | `yaris-2010-ncac` | 1,480,578 | 1,250,470 | 258,898 | 4,738 | 919 | 4,107 | 742 | 44 | none |

The 2012 Camry (`inspiration/ccsa-camry-2012`, the spike's) reads as before: 2,032,640 shells
(the vehicle and its run deck, wall included), 218,794 solids, 5,886 beams, 1,088 parts, 7,209 spot welds, 1,166 rigid bodies.

What the reader needed for the fleet (2026-11-28; it read 19 of the 28 decks unchanged):
two-line `*ELEMENT_SOLID` cards and 10-node tetrahedra (the EDAG Accords, the Venzas);
several parameters on one `*PARAMETER` line and functions in `*PARAMETER_EXPRESSION` (the
low-mass Venza); a nodal-rigid-body card with no node set (Caravan, Neon, RAV4).

Open for the reader, from the census:
- **The two EDAG 2014 Accord decks**: materials are not read (0 of 737 and 617 parts), and
  they show no spot welds or beams: they name materials and join parts in a way the reader
  does not interpret yet.
- Material models to handle or state: honeycomb and crushable foam (the old barriers'
  faces and some bumper foam), viscoelastic, plastic kinematic, simplified Johnson-Cook,
  orthotropic elastic, laminated glass, nonlinear springs and dampers.
- Joint geometry (which nodes, which axis) is still only counted.

## The neutral summary (stage 1 of the converter, 2026-11-28)

One command turns any of the decks into a format-independent summary that a later Rust stage
reduces to about 550 nodes:

```
python3 -I engine/tools/fe-import/fe_model.py RUN_DECK OUT_DIR [--hints FILE] [--name NAME]
python3 -I engine/tools/fe-import/fe_fleet.py inspiration/fe-models --out engine/out/fe-import --extra camry-2012-ccsa=inspiration/ccsa-camry-2012/model/2012-toyota-camry-detailed-v5a/combine.key
python3 -I engine/tools/fe-import/selftest.py
```

**Output (format 2; format 1 had no weld files).** SI units and Rubble's axes (+X left, +Y up, +Z forward; ground at y = 0,
the centre plane at x = 0, the front axle at z = 0). `model.json`: source (files, units, how the
axes were decided), mass (total, CG, inertia about the CG with I_xy = -sum m x y, layers
`elements` / `part_added` / `point` / `excluded`, `mass_scaling` when estimated, excluded mass by
reason, the deck's total), axles (z, track, wheel centres, tyre radius, how found), wheelbase and
extents, parts (id, name, kind, material with density, E, yield, flow stress over plastic strain
0-0.2, Cowper-Symonds C and p; thickness, element mass, added mass, centroid, box, counts, area or
volume, node and triangle ranges, exclusion reason, defining file), joins (part pair, kind,
count, up to 16 points, a joint's type and n1 -> n3 axis) and notes (every assumption and every
keyword or material not read, with what was done). `nodes.f32`: x, y, z, mass per node, float32,
contiguous per part (a deck node used by several parts appears once in each, with the mass that
part's elements lump on it). `tris.u32`: 3 global node indices per triangle (shells 1 or 2,
solids their part's boundary faces). `welds.f32` (x, y, z, the gap it spans, m) and `welds.u32`
(the two parts' indices in `parts` order, the kind: 0 spot weld, 1 nodal rigid body, 2 weld beam
or hex, 3 tied contact), one record per weld: the gap is a spot weld's node pair apart, a weld
set's or rigid body's nearest pair of the two parts' nodes, a weld element end to end, a tied
node to its master node; each weld join in `model.json` adds `gap_m` (p10, p50, p90, max). The
cuts join two parts' walls within their own welds' gap there (rulebook 12.u). Node masses plus the excluded mass equal the deck's total;
`fe_model.py` stops if they do not.

**What decides what** (each is stated in the output): units from the commonest steel's density;
up from `*LOAD_BODY_*`, else the smallest extent; forward from the `*INITIAL_VELOCITY*` whose
target is mostly the car (a moving barrier's velocity is not used), else a hint, else it stops;
the axles from the tyres (parts 0.25-1.3 m across, round about a lateral axis in 16 sectors,
clustered into wheels, near the ground, two per axle; names are only reported); the ground at
the lowest tyre point; the centre plane where the lateral mass quantiles are symmetric. Excluded:
parts of a transformed include or of a barrier-named file (barrier), of a dummy-named file
(dummy), of a set file (instrumentation, or dummy by name), accelerometer parts, parts with no
node 5 mm above the lowest tyre point (ground), and whatever the hints name. Joins cover the whole
car: shared nodes, `*CONSTRAINED_SPOTWELD` and generalized weld spots, nodal rigid bodies and
merged rigid bodies, extra nodes, joints (nodes mapped through elements, extra nodes, then nodal
rigid bodies), discrete springs and dampers, spot-weld beams and hexes and other tied contacts
(nearest master-part node within 8 mm, one grid pass).

**Hints** (`engine/tools/fe-import/models/<id>.json`, every key optional): `exclude_part_ids`,
`exclude_element_id_ranges`, `exclude_part_name_patterns`, `exclude_mass_parameters` (an added
mass given by that `*PARAMETER` is excluded with the stated reason), `fuel_part_ids`,
`forward_axis`, `up_axis`, `axles`, `dt2ms`, `note`. Four models need one: the 2012 Camry
(its dummies, cargo and fuel, to compare as delivered without fuel), the 2015 Camry (no initial
velocity), and the two EDAG sets (only the barrier moves; forward is -x).

**Self-test.** `make_box_car.py` writes our own deck (committed with its expected values and the
reader's output in `engine/crates/engine-softbody-authoring/tests/data/fe_import/`): 7,000 shells,
1,536 hexes, 36 weld beams, every connection kind above, a wall through `*INCLUDE_TRANSFORM`.
The self-test passes: mass to 1e-8, CG exact, inertia within 0.24 %, all 44 joins, byte-identical
on a second run.

**The 2012 Camry against the spike** (as delivered without fuel): 1435.6 kg (spike 1436.2: the
0.6 kg accelerometer block is now excluded), CG 1074 mm behind the front axle (1075), 568 mm high
(568), roll / pitch / yaw 569.2 / 2525.6 / 2808.8 kg m2 (569 / 2526 / 2810), I_xz 77.2 (77), axle
to axle 2789.9 mm (2790). With the deck's DT2MS as a hint the mass-scaling estimate is 7.80 kg,
as before. 27 s.

**The fleet** (every run deck; the EDAG sets run from their full-model decks, not the census's
BIW file; each 2-60 s). Every deck reads; the totals are the decks' own (no fuel or occupants
removed except where named). Connections are counts of node pairs, nodes or elements by kind
(shared nodes, spot welds, rigid bodies, weld beams, tied nodes, extra nodes, joints, discrete).

| Model (run deck) | Mass (kg) | Wheelbase (m) | CG aft of front axle / height (m) | Hints | Connections by kind | Excluded parts | Time (s) |
|---|---|---|---|---|---|---|---|
| accord-2014-edag-updated: 01_LEFT_SIDE_IMPACT/25_50_NHTSA_OBLIQUE_L-ACCORD_Full_model.key | 1569.6 | 2.797 | 1.139 / 0.540 | forward | shared 129,947, wb 58,937, tied 37,424, rb 5,225, xn 1,437, sw 538, joint 94, disc 8 | 189 barrier, 1 instrumentation | 59 |
| accord-2014-edag-updated: 02_RIGHT_SIDE_IMPACT/25_50_NHTSA_OBLIQUE_R-ACCORD_Full_model.key | 1569.6 | 2.797 | 1.139 / 0.540 | forward | shared 129,947, wb 58,937, tied 37,424, rb 5,199, xn 1,437, sw 538, joint 94, disc 8 | 189 barrier, 1 instrumentation | 59 |
| camry-2015-ccsa | 1752.7 | 2.790 | 1.226 / 0.536 | forward | shared 125,792, sw 9,260, wb 5,102, rb 1,687, xn 307, joint 33, disc 15 | 1 dummy, 1 instrumentation | 30 |
| caravan-1997-ncac | 2027.4 | 3.039 | 1.345 / 0.638 | none | shared 9,237, sw 5,052, rb 1,343, xn 560, joint 16 | 36 barrier, 8 instrumentation | 4 |
| econoline-1999-ncac | 2197.2 | 3.523 | 1.606 / 0.729 | none | shared 18,825, sw 4,704, rb 2,193, xn 128, joint 58, disc 6 | 36 barrier, 12 instrumentation | 3 |
| explorer-2003-ncac | 2243.4 | 2.887 | 1.419 / 0.634 | none | shared 34,791, sw 7,349, rb 4,468, tied 2,066, xn 481, joint 54, disc 22 | 1 barrier, 1 instrumentation | 9 |
| f250-2006-ncac | 2997.3 | 3.602 | 1.502 / 0.737 | none | shared 30,645, sw 2,627, wb 1,862, rb 1,160, xn 234, joint 43, disc 23 | 128 barrier, 4 instrumentation | 9 |
| generic-ads-2019-ccsa: 2019-generic-large-ads-vehicle-v1 | 4171.2 | 3.644 | 1.999 / 0.911 | none | shared 15,868, sw 3,288, rb 310, xn 214, wb 37, joint 28, disc 12 | 1 barrier, 1 instrumentation | 4 |
| generic-ads-2019-ccsa: 2019-generic-mid-size-ads-vehicle-v1 | 1443.9 | 2.539 | 1.248 / 0.592 | none | shared 28,072, tied 1,473, wb 1,343, sw 1,094, rb 287, xn 248, joint 36, disc 14 | 1 barrier, 1 instrumentation | 8 |
| generic-ads-2019-ccsa: 2019-generic-small-ads-vehicle-v1 | 772.4 | 1.325 | 0.614 / 0.620 | none | shared 20,226, tied 1,119, sw 893, wb 724, rb 267, xn 248, joint 36, disc 14 | 1 barrier, 1 instrumentation | 3 |
| generic-ads-2019-ccsa: 2019-generic-tractor-ads-vehicle-v1 | 3372.7 | 3.644 | 1.969 / 0.647 | none | shared 8,718, sw 3,303, rb 311, xn 214, wb 37, joint 28, disc 12 | 1 barrier, 1 instrumentation | 2 |
| neon-1996-ncac | 1316.5 | 2.644 | 0.994 / 0.509 | none | sw 4,249, shared 4,227, rb 994, xn 294, wb 28, joint 12 | 36 barrier, 7 instrumentation | 3 |
| ram-2018-ccsa: 2018-dodge-ram-coarse-v3d | 2307.9 | 3.561 | 1.499 / 0.734 | none | shared 57,934, sw 7,454, wb 3,526, rb 1,275, xn 204, joint 54, disc 12 | 1 barrier, 1 dummy, 1 ground, 6 instrumentation | 10 |
| ram-2018-ccsa: 2018-dodge-ram-detailed-v3a | 2473.2 | 3.561 | 1.615 / 0.742 | none | shared 112,370, sw 12,611, wb 3,754, rb 1,513, xn 228, joint 56, disc 12 | 1 barrier, 1 dummy, 1 ground, 6 instrumentation | 31 |
| rav4-1997-ncac | 1462.4 | 2.411 | 0.434 / 0.687 | none | shared 17,641, sw 3,938, rb 1,226, xn 507, joint 15 | none | 5 |
| rogue-2020-ccsa | 1806.0 | 2.702 | 0.993 / 0.649 | none | shared 80,111, wb 6,090, sw 5,755, rb 5,267, tied 1,808, xn 63, joint 30, disc 12 | 2 barrier, 1 instrumentation | 58 |
| silverado-2007-ccsa: 2007-chevrolet-silverado-coarse-v3a/2007-chevrolet-silverado-course-v3a | 2270.3 | 3.644 | 1.522 / 0.731 | none | shared 17,522, sw 4,827, rb 861, xn 394, wb 69, joint 40, disc 12 | 1 barrier, 2 instrumentation | 3 |
| silverado-2007-ccsa: 2007-chevrolet-silverado-detailed-v3e | 2270.3 | 3.644 | 1.522 / 0.729 | none | shared 42,122, sw 7,477, wb 2,807, rb 1,184, xn 687, joint 40, disc 21 | 1 barrier, 2 instrumentation | 13 |
| silverado-2007-ncac | 2565.5 | 3.644 | 1.642 / 0.733 | none | shared 42,122, sw 7,467, wb 2,780, rb 1,184, xn 687, joint 40, disc 33 | 2 instrumentation | 13 |
| silverado-2014-ccsa: 2014-chevy-silverado-coarse-v3a | 1977.9 | 3.649 | 1.674 / 0.736 | none | shared 95,198, wb 31,552, tied 8,444, sw 6,327, rb 909, xn 909, joint 52, disc 28 | 1 barrier, 7 instrumentation | 18 |
| silverado-2014-ccsa: 2014-chevy-silverado-detailed-v3a | 1993.5 | 3.649 | 1.675 / 0.735 | none | shared 124,440, wb 32,692, sw 11,467, tied 8,906, xn 979, rb 953, joint 46, disc 28 | 1 barrier, 4 instrumentation | 39 |
| structural-countermeasure-edag: Accord/OBLIQUE/BASELINE/25_50_NHTSA_OBLIQUE_L-ACCORD.key | 1722.4 | 2.797 | 1.139 / 0.518 | forward | wb 58,985, shared 43,850, rb 4,255, xn 1,442, tied 1,423, sw 538, joint 56, disc 4 | 142 barrier, 1 instrumentation | 40 |
| structural-countermeasure-edag: Accord/OBLIQUE/COUNTERMEASURE/25_50_CM13_NHTSA_OBLIQUE_L-ACCORD.key | 1726.6 | 2.797 | 1.137 / 0.517 | forward | wb 59,193, shared 43,971, rb 4,255, xn 1,442, tied 1,423, sw 538, joint 56, disc 4 | 142 barrier, 1 instrumentation | 40 |
| structural-countermeasure-edag: Silverado/OBLIQUE/BASELINE/OBLIQUE_56MPH.key | 2347.2 | 3.649 | 1.714 / 0.719 | forward | shared 100,550, wb 32,403, rb 10,312, tied 5,652, sw 2,083, xn 526, joint 39, disc 28 | 142 barrier, 3 dummy, 26 instrumentation | 45 |
| structural-countermeasure-edag: Silverado/OBLIQUE/COUNTERMEASURE/OBLIQUE_56MPH.key | 2354.7 | 3.649 | 1.708 / 0.718 | forward | shared 100,550, wb 32,403, rb 10,700, tied 5,652, sw 2,083, xn 526, joint 39, disc 28 | 142 barrier, 3 dummy, 26 instrumentation | 45 |
| taurus-2001-ncac | 1734.1 | 2.760 | 1.054 / 0.542 | none | shared 64,720, sw 5,706, rb 4,590, xn 676, joint 38, disc 12, wb 1 | 1 barrier, 1 instrumentation | 13 |
| venza-baseline-lotus | 1759.1 | 2.772 | 1.248 / 0.583 | none | shared 31,446, wb 7,368, tied 3,880, sw 2,989, xn 2,266, rb 1,104, joint 66, disc 4 | 1 barrier | 19 |
| venza-high-lotus | 1127.5 | 2.930 | 1.285 / 0.583 | none | shared 100,768, tied 88,479, wb 3,459, rb 627, xn 500, joint 47, disc 17 | 1 barrier | 21 |
| venza-low-lotus | 1452.5 | 2.772 | 1.163 / 0.567 | none | shared 32,720, wb 10,969, tied 3,880, sw 3,064, xn 2,246, rb 1,106, joint 66, disc 4 | 1 barrier | 19 |
| yaris-2010-ccsa: 2010-toyota-yaris-coarse-v1l | 1251.5 | 2.539 | 1.069 / 0.547 | none | shared 22,709, sw 3,016, wb 2,944, rb 1,236, xn 248, joint 44, disc 19 | 1 barrier, 1 dummy, 1 instrumentation | 5 |
| yaris-2010-ccsa: 2010-toyota-yaris-detailed-v2j | 1252.1 | 2.539 | 1.066 / 0.546 | none | shared 127,601, wb 4,477, sw 3,323, rb 1,568, xn 269, joint 44, disc 19 | 1 barrier, 1 dummy, 1 instrumentation | 21 |
| yaris-2010-ncac | 1251.8 | 2.539 | 1.066 / 0.548 | none | shared 126,781, sw 5,393, wb 4,413, rb 1,206, xn 269, joint 44, disc 19 | 1 barrier, 1 instrumentation | 21 |
| camry-2012-ccsa | 1435.6 | 2.790 | 1.074 / 0.568 | none | shared 118,056, sw 8,687, wb 5,102, rb 1,656, xn 307, joint 32, disc 15 | 1 barrier, 1 dummy, 1 instrumentation | 28 |

Read with care: the RAV4's radiator is a 393 kg honeycomb block (hence its CG 0.43 m behind the
front axle); the large ADS and the tractor each carry one part of 741-882 kg; the Silverado NCAC and
CCSA decks differ by 295 kg. These are the decks' contents, not the reader's. Open: tied ties are
by nearest node (no projection on the master surface); `*ELEMENT_MASS_NODE_SET` is read as a total
shared by the set's nodes (unverified against the manual); set forms other than lists, ADD,
COLLECT, GENERATE and GENERAL with ALL/NODE/PART stay empty (named in the notes).

## The coarse car

The format between the reduction (a finite-element summary reduced to a node–beam car) and
the emitter: everything a converter decides, and nothing the emitter derives. Code:
`engine-softbody-authoring` `authoring::fe_import` (`coarse.rs` the format, `validate.rs` its
checks, `fit.rs`, `emit.rs`, `gate.rs`; `fe_import::convert` runs them all); CLI `fe_emit`;
tests `tests/fe_import_emit.rs` on `tests/data/fe_import/box_coarse.json` (a 67-node box car,
ours, written by `tests/fe_import_box`).

```bash
cargo run --release -p engine-softbody-lab --example fe_emit -- COARSE.json --out DIR [--allow-lint-failures]
RUBBLE_LOCAL_MODS=<parent of DIR> cargo run --release -p engine-softbody-lab --example crash_ref -- S11 --set car=local:<DIR name>/<name>/<name>.pc
```

### The format (`"format": 1`)

JSON; SI units (m, kg, N, N/m); Rubble's axes: +X left, +Y up, +Z forward, the ground at
y = 0, the front axle at z = 0. Unknown keys are errors; references are by name.

| Key | What |
|---|---|
| `format` | 1 |
| `name` | the folder and JBeam name: lowercase letters, digits, `_`, a letter first, no `gen2` |
| `source` | where it came from (model, converter, version); written into the main part's `authors` |
| `parts[]` | `name` (letters, digits, `_`; one of the generator's part names `body`, `engine`, `door_FL` ... `bumper_R` is written into that standard part), `class` (`body`, `closure`, `lump`, `bumper`, `wheel`, `other`), `zone` (`front_lower`, `front_upper`, `cabin`, `door`, `rear`, `wheel`, `other`: `engine_vehiclegen::crash::Zone`), `self_group` (optional: parts in one group do not collide with each other; default the part's own) |
| `nodes[]` | `name` (unique), `part`, `pos` [x, y, z], `mass` (kg, the real mass it stands for, > 0), `contact` (it collides: JBeam `collision` and `selfCollision`), `zone` (optional: its own crash zone) |
| `beams[]` | `a`, `b` (node names), `part`, `kind` (`"normal"`, `"support"` push only, or `{"bounded": {"travel": share of its length, "limit_k": N/m, optional}}`), `role` (`structure`, `brace`, `panel`, `mount`, `hinge`, `latch`, `stop`: a tag), `yield_n` (optional, N; absent: never yields), `break_n` (optional, N; absent: never breaks on its own), `k` (optional: the spring asked for, N/m; the fit gives the lower of it and what the step allows), `deform_limit`, `deform_limit_expansion` (optional: JBeam `deformLimit` / `deformLimitExpansion`, shares of its length), `break_group` (optional), `deform_group` (optional: `{"name", "trigger_ratio"}`) |
| `triangles[]` | `nodes` [3 names], wound so a→b × a→c faces out; `part`; `inner` (default false; true: inside the car, it collides and has no air); `break_group` (optional) |
| `wheels[]` | `name` (unique; a name starting with `R` has the parking brake), `center` (the hub nodes' midpoint, within 1 cm), `radius`, `width`, `mass` (rim and tyre: on the raycast wheel, half on each hub node, not on any node), `hub` [inner, outer node], `arm` (optional, default the inner hub node), `driven`, `steered` (only the front axle: within 0.3 m of the foremost wheels) |
| `refs` | `ref`, `back`, `left`, `up`: the JBeam reference nodes |
| `gauges[]` | `name`, `a`, `b`: node pairs the crash suite measures (`wheelbase_left`, `wheelbase_right`, `door_left`, `door_right`, `cabin_width`, `roof_height`, `front_overhang`, or any) |
| `expect` | `total_mass`: every node and every wheel (kg); the lint's mass rule |
| `tri_aero` | optional [dragCoef, liftCoef] of every outer triangle (default the JBeam defaults, 100 / 100) |
| `visual` | optional `{"glb", "meshes": [{"mesh", "part"}]}`: carried for the paint binding, not read here |

Validation, each with a test (`each_validation_error`): unknown keys; the format; names (the
car's, parts', nodes', groups'); unique part, node, wheel and gauge names; every reference
resolves (part, node, hub, arm, refs, gauges, visual meshes' parts); masses, forces, springs,
radii and widths positive; no zero-length beam (under 1 mm) and no pair twice (either order);
deform limits and bounded travel in range; triangles with area and not repeated; a wheel's
centre at its hub nodes' midpoint; steered wheels on the front axle only.

### The fit (`fit.rs`)

The generator's own fit for defined beams, as the parts-only rigger (`gen2::parts_rig`) uses
it, not a copy: the coarse car becomes a `gen2::build::Car` of `Fixed` beams (each node's
mass, each beam's yield, strength, kind and groups as given; a raycast wheel's mass on its hub
nodes, as the solver adds it); `Car::assign_springs` gives each beam with no spring of its own
its nodes' budget (Σk/m ≤ 8.5e6 s⁻² shared by the NORMAL beams at its fuller end), applies the
Gershgorin row cap, and softens the beams that carry the highest mode until ω·h ≤ 1.85
(centred damping); a beam that asked for less gets its request (lowering a spring never raises
ω); every damper at ζ = 0.04 of its pair (`build::defined_damping`; the push-only and bounded
beams too); a bounded beam's limit spring, when not given, is never below its own spring (a
softer one is a force drop at the bound); `parts_rig::mirror_springs` gives mirrored pairs the
lower spring. The report: ω·h, the largest Σk/m, the stiffest and softest beams, the beams
softened, and every beam whose yield in compression comes only after its length reaches the
solver's least rest length (L − F_y/k ≤ `MIN_REST`, 0.1 m: its rest length locks first).

### The files (`emit.rs`) and the gate (`gate.rs`)

Written by the generator's exporter (`gen2::export::jbeam_files` on the fitted car, renamed
from `gen2` to the car's name as the vehicle-gen designs are): `<name>/<name>.jbeam` (slots,
reference nodes), one `<name>_<part>.jbeam` per part (the twelve standard parts always, empty
when unused, as every generated car has them), `<name>/<name>.pc`, `<name>/crash.json` (each
node's zone as the fewest name prefixes, `crash_zones::prefixes`, and the gauges) and
`files.json`. Two things the exporter cannot say are added to the body part: each wheel's own
`raycastWheelMass` as a row option, and a `powertrain` section (an engine and a shaft per
driven wheel: what the loader reads to mark them driven; with no driven wheel the solver drives
the rear axle). Deterministic: the same coarse car gives the same bytes. Why this path and not
a writer from `SoftVehicleDesc`: there is no JBeam writer for a desc, and this exporter is what
every generated car ships through, so a converted car is the same kind of file as theirs.

The gate reloads the files with `jbeam::load_jbeam` and runs `lint::lint` with no render mesh
(its hard rules, the energy bombs, rest penetration and the collision skin's rules). Not
judged without a render mesh or the art's markers: `skin_coverage` and `hardware`. `fe_emit`
prints the fit, the lint table and the counts, mass and ω·h against the coarse car; a hard
failure writes nothing and exits non-zero (`--allow-lint-failures`: written, still non-zero).
`crash_templates::local_template` reads the folder's `crash.json` (zone metrics and gauges in
the crash suite); a folder without one loads as before.

### The box car (2026-11-28, CPU reference)

67 nodes, 303 beams, 56 triangles, 4 wheels, 1,172 kg (1,100 on nodes, 72 on wheels). Fit:
ω·h 1.575 (the node budget binds before the step's bound), largest Σk/m 8.5e6 s⁻² over the
NORMAL beams; the loaded springs at ω·h 1.847 by `lint::omega_h`, which leaves the wheels'
mass off the hubs. Lint: 0 hard failures; the warnings are the census bands (a coarse car's
nodes are 4-25 kg against BeamNG's 1-4) and 52 contacter-triangle pairs inside the 20 mm
contact range at rest (the doors' 10 mm shut gaps: such pairs never collide). Parked 1 s:
1.75 mm worst drift (the engine on its rubber mounts), nothing broken. 30 km/h wall: 26 J of
energy created (0.065 % of the start), the engine mounts' group broken, nothing outside a break
group. S11 (`--set car=local:...`, 56.3 km/h full width): runs to the end and the law criteria
pass (finite, no energy created, nothing into the box); crush peak 0.116 m, residual 0.085 m,
rebound 0.065, peak 92 g (a stiff box), zone and gauge metrics present.

## The reduction

A neutral summary (about a million shells) to a coarse car (about 400-500 nodes), in Rust:
`engine-softbody-authoring` `authoring::fe_import::reduce` and its step modules; CLI
`fe_convert`; tests `tests/fe_import_reduce.rs` on the committed box car summary.

```bash
cargo run --release -p engine-softbody-lab --example fe_convert -- SUMMARY_DIR --out DIR [--nodes 550] [--hints FILE] [--name NAME] [--coarse-only] [--park SECONDS]
RUBBLE_LOCAL_MODS=<parent of DIR> cargo run --release -p engine-softbody-lab --example crash_ref -- S11 --set car=local:<DIR name>/<name>/<name>.pc --json
```

It writes `DIR/coarse.json`, `DIR/reduce_report.json` and (unless `--coarse-only`) the
vehicle folder through `fe_import::convert` (fit, emit, gate). Deterministic: the same
summary and options give the same bytes (tested). The Camry (2.35 M summary nodes, 4.3 M
triangles) reduces in under a second.

### The steps

| step | module | what it does |
|---|---|---|
| load | `summary.rs` | the three files, validated (ranges, finite values, the node mass total against `mass.total_kg`, two axles of two wheels); a uniform grid for neighbour queries; `Summary::cut_mesh` gives the strength module's mesh arrays (`CutMeshData`: the fields of its `CutMesh`) |
| classify | `classify.rs`, `classify_gear.rs`, `classify_parts.rs` | running gear (parts inside each wheel's cylinder: reaching past 0.55 of the tyre radius the wheel, else the hub; light parts joined to them within 0.9 m: suspension); welded components of metal sheets (spot welds, weld beams, shared nodes, tied contacts), the heaviest the body; the others by position against the car's extents and lighter than 0.12 of the body: doors, hood, trunk (lid or tailgate), bumpers (plastic covers included), subframes (joined to the running gear, near an axle), a frame (a second long heavy component under the body); compact heavy groups (8 kg, 1.3 m) and solids or rigid parts of 8 kg are lumps (joined lumps are one; the heaviest in the front half is `engine`); other components joined to the body are the body's; everything else is trim, carried as mass by the group fewest joins away. Each part's decision and reason is in the report; a hints file (`{"class": {"<id>": "trim"}}`) overrides by id |
| sites | `hardware.rs` | every join between parts carried by two groups is a hold point. Closures: split at the hinge edge (door front, hood rear, lid front, tailgate top) into two hinges and a latch; with no join, the rulebook's layout on the closure's own geometry (reported). Bumpers and lumps: join points clustered (0.2 m, 0.15 m), four lower corners when none. A body on a frame: its joins to the frame clustered |
| nodes | `members.rs`, `nodes.rs` | body and frame: members first, with depth (every closed cell of 30 kN or more a Warren truss of stations at N9's 0.50 m, stretched to N5's node mass only where the count is at N5's floor or on a frame, and split where a member bends, before the surface; rulebook 12.z; rulebook §1 "Placement"); sheet groups: voxel candidates of the group's FE surface (3 cm body, 2 cm others) weighted by crease (normal spread), sheet junction and gauge × flow stress; a weighted farthest-point sample with the sites (and the suspension's strut and arm points) as seeds, at least 0.12 m apart, none under 5 cm above the ground; symmetric groups sampled on the left and mirrored exactly (centre-plane candidates within 6 cm put on it), a right door the mirror of the left. Budget: the group's mass at the rulebook's node mass (body 3.5 kg, door 1.6, hood 1.0, lid 1.1, bumper 0.6, frame 6) within the node bands (the body at most 0.36 of `--nodes`). Lumps: 8 nodes at the centroid ± the mass-weighted standard deviation per axis (their own second moments). Closures and bumpers: rigidifiers 0.22 m behind the skin (rulebook B15) |
| mass | `mass.rs` | every summary node's mass to the nearest coarse node of the group that carries its part; tyres and rims on the raycast wheel, half of them on the hub's two axle nodes; a hub under 20 kg takes the rest from its wheel; rigidifiers take 4 % of their group each; nodes under 0.2 kg topped up from their group. The total is exact; CG and inertia against the summary are reported |
| beams | `connect.rs` | between neighbouring nodes of a group (12 nearest within 1 m) where its own steel runs between them (seven samples each within max(3.5 cm, min(8 cm, 0.22 L)) of its surface), so none crosses a door aperture, glass or the cabin; rigidifiers to all their group's nodes; braces (within 1 m, 1.6 m when nothing nearer lies off the node's plane; never through another group's surface or glass) until each node's direction spread is 0.03 and it is a corner of a beamed tetrahedron over 0.2 % of its longest edge cubed; loose pieces tied by 8 braces; symmetric groups' beams mirrored. Yield: one placeholder function, `connect::yield_for`, by group and zone (body 80 kN front lower, 50 front upper, 150 cabin, 100 rear; braces half; a frame twice; closures 15; bumpers 30), for the strength module to replace. No body beam breaks |
| hardware | `hardware.rs` | per site the held group's 2-3 nearest nodes, each beamed to three carrier nodes spanning three directions (within 0.6 m, at least 0.12 m), in the site's named break group at the rulebook's strengths (door hinge 40 kN, latch 50; hood 40 and 30; lid 25 and 45; bumper bolt 20; engine mounts 90 kN asking 5e5 N/m; other lumps 45; subframes 400; body mounts 200). SUPPORT seals: each closure's 12 nearest pairs to the body within 0.3 m; stops: 5 per engine node, 2 per other lump node. A lump's site also ties its centre node (most of its mass) to the carrier node most above or below it, and a lump on fewer than three mount points also hangs on the lump it is joined to that stands on its own (a cradle): rulebook P16, its parked sag by static solve at the fitted springs (`lump_sag.rs`, at most 2.5 mm, every stop open at rest) |
| wheels | `wheels.rs` | the v1 substitution: raycast wheels at the summary's axles (centres symmetric per axle) with its tyre radius and the FE wheel parts' width; a 4-node hub per wheel (axle nodes 0.25 m apart, knuckle top and bottom) held by 12 links (3 per hub node; the first the steepest upward, a strut, except the knuckle bottom's, inboard, an arm) at 155 kN yield and 300 kN break; front steered; rear driven when a heavy non-body part sits on the rear axle's line, else the engine's end |
| skin | `skin.rs`, `skin_surface.rs`, `skin_voxels.rs`, `skin_nodes.rs`, `skin_mesh.rs`, `skin_front.rs` | The surface skin: one patch per part on the FE outer surface (seen from outside along lines that do not point down, inside the closing by a 0.5 m ball; the ground at y = 0 is solid, so nothing under the floor is outer). Skin nodes: a part's colliding nodes within 3 cm of its own outer surface, decided on the left half and mirrored (a right door its left twin's mirror). Surface nodes where the outer surface lies over 0.2 m (bumper 0.13) from every skin node facing its way (normals within 60 degrees), farthest first, up to the part's N5 cap; each held by five beams and one out of their plane. Patch: restricted Delaunay triangles of the skin nodes on the samples, a greedy manifold, then the front closed with the part's own nodes (each open edge's best on-surface, outward, non-sliver triangle, edges up to 1 m), holes under 2.5 m filled, and pieces whose open edges all lie on loops under 2.5 m dropped (loops joined at shared nodes, as the lint joins them). Measured on the five FE models: C1 p99 Camry 0.084, Yaris 0.159, Taurus 0.165, Rogue 0.200, Silverado 0.772 m (its bed floor's outer strip is a 2.2 m round island the hole rule drops). `FE_SKIN=hull` keeps the v1 hull: the convex hull of the outer groups' colliding nodes (closures and bumpers first, nodes 3 cm apart), wound outward; a node within 4 mm of a triangle or edge it is not on is dropped and the hull made again. Closed, outward and uncrossed by construction; the concave places (windscreen base, notchback, wheel arches, a pickup's bed) are spanned flat. A bridging triangle is owned by the moving part and goes with its latch or first bolt group. Since `fe/skin3`: existing nodes within 10 cm of their part's outer surface move onto it (`skin_snap`), the allowance goes to the end panels' leading paint first (`skin_ends`), then the farthest gaps within `Budget::room`; slivers are flipped, split or left out (C8); measured and the allowance's shortfall: rulebook §12. Since `fe/skin4`: the patches also lie on the underside (the FE surface seen only from below, `skin_voxels::under_grid`), on the nodes the parts have (none added; nodes within 10 cm snap onto it), the ends pass covers the front end only, and surface nodes brace flat nodes of their part (B3); the underside is still mostly open for want of floor nodes: rulebook §12 |
| report | `report.rs` | `reduce_report.json`: classes (parts, kg), groups (nodes, kg, node mass p50, min, max), every part's decision, the sites (FE or rulebook layout), mass, CG and inertia, beams per node, the topology per group, every rulebook row it can evaluate (N1-N9, B2-B12, M1-M3, W1, W6, C9, C12, P2-P8, Y10: value, band, pass), the substitutions and anything dropped; `fe_convert` adds the lint's hard failures, ω·h and `--park` |

**The node budget, the rules by construction and the gate (2026-11-28, `fe/rules`).** One
node count per sheet part is decided before any node is placed (`budget.rs`: from the part's
outer area, character lines and the paint binding's need, inside its N2/N3 band and the counts
its real mass allows at N5), the collision skin's surface nodes inside it (`skin_nodes::add`
takes at most `Budget::room`; the skin may take 0.2 of the count, the structure is placed
first with candidates on the outer surface weighted 2 ×). The body is braced by the generated
shell's own rule (`gen2::shell_brace`, moved out of `gen2::shell` unchanged: the sedan's
fleet digests are byte for byte), with no brace through an opening; then beams per node to
5.3 (B4), every flat sheet node a brace along its weak axis (B3), seals and stops until
SUPPORT is 9 % (B12, P6, P8); the yields from the real sections are set after all of it (the
skin's holds included) and the station table is made last. `rule_gate.rs`: every band row of
the report is met, or `fe_convert` writes the folder and exits non-zero naming each rule,
value and band; a model's hints file may waive a named rule with a stated reason
(`"waive"`). What is enforced, what is reported and every band changed, with its evidence:
`fe-import-rules.md` §12. Tests: `tests/fe_import_rules.rs`.

The generator's rigging (`gen2::rig::rig_with` through `RigInput`) was read for reuse and not
used for placement: it lays its own members on an analytic or tube surface from the art
spec's markers and one sedan's topology (sills from the section rays, pillars between the door
apertures, rails at offsets from the track), takes its masses from the builder's Accord
constants, and would discard the FE model's own members, sections and masses (rulebook N6,
N8, M4, Y1). Its rules are ported instead: nodes on the outer surface and feature lines (the
candidates' crease, junction and outer weights), panels with depth (rigidifiers 0.22-0.40 m
behind the skin, leaning 30° to their farthest node; rulebook §12.w). `gen2::shell`'s bracing applies as is and
is reused (above); its chains and rows are named for the sedan's 131 nodes and cannot.

Deviations from the rulebook, each measured: the engine mounts are NORMAL beams asking a
rubber mount's 5e5 N/m, not BOUNDED (on the box car a bounded mount's limit spring broke the
mounts in a 30 km/h wall and created 58 J, 0.21 % of the start; plain mounts created none);
12 hub links, not 6 (with 2 per hub node the box car's rail node moved 18 mm parked; the
first link of each a strut brought it to 2.5 mm).

### Results (2026-11-28, CPU reference)

The box car summary (`tests/data/fe_import/box_car`): classes as the deck says (body 20
parts, 201 kg; two doors; the hood; the 389 kg engine; four tyres); 119 nodes, 612 beams, 106
triangles; mass exact (800.527 kg), CG 17 mm off, inertia within 1 %; the hinge and latch
groups within 21 and 32 mm of the deck's joins; the hood's hinges and latch from the
rulebook's layout (the deck does not join it); 0 hard lint failures, ω·h 1.35; parked 1 s:
2.5 mm worst, nothing broken; 30 km/h wall: 0 J created, nothing broken.

Real models (local, not committed; the 550-node target, no hints):

| model | nodes / beams / triangles | mass error; CG; inertia xx/yy/zz | hard lint | ω·h | parked 1 s | S11 crush peak / residual (m) | restitution | stop (ms) | energy created |
|---|---|---|---|---|---|---|---|---|---|
| 2012 Camry | 407 / 2666 / 180 | 0; 17 mm; +0.4/+2.1/+6.8 % | 0 | 1.51 | 2.8 mm | 0.444 / 0.073 | 0.49 | 33 | 0 J |
| 2010 Yaris (CCSA detailed) | 393 / 2649 / 174 | 0; 22 mm; -1.3/+0.7/+3.3 % | 0 | 1.44 | 2.4 mm | 0.416 / 0.062 | 0.62 | 33 | 0 J |
| 2001 Taurus | 454 / 3099 / 180 | 0; 14 mm; -0.7/+0.5/+2.9 % | 0 | 1.41 | 4.8 mm | 0.606 / 0.116 | 0.43 | 58 | 0 J |
| 2020 Rogue | 413 / 2929 / 204 | 0; 17 mm; -0.4/+0.4/+1.2 % | 0 | 1.41 | 3.4 mm | 0.494 / 0.128 | 0.48 | 47 | 0 J |
| 2007 Silverado (CCSA detailed) | 490 / 3328 / 164 | 0; 5 mm; +0.3/+0.9/+3.6 % | 0 | 1.46 | 42 mm (fails) | 0.524 / 0.088 | 0.46 | 47 | 0 J |

**Energy created in S11: the contact's position steps, not the conversion (2026-11-29,
`fe/rules2`).** The crash report samples every 4 ms; `energy_probe` (lab example: S11 a step at
a time with the solver's `EnergyLedger`) shows the 2012 Camry creating energy in single steps
both at the tip (skin share 0.2: worst step +176 J at 149.5 ms) and at share 0.5 (+767 J at
166 ms), where the 4 ms samples read 0 J. Every such step is the BeamNG profile's self-contact
position step (jbeam-semantics-spec §37, `dissipative_contact`): `w_contact_shift` +419 J and
+834 J in those steps against the self-contact force's −375 and −289, over the run +2.7 kJ at
0.2 and +27.9 kJ at 0.5. The step moves a front-bumper node of 0.2 kg (`bpf12r`, 23 beams)
11 cm in one step against its beams; the cap δ ≤ dissipation/|fn| is first order and per hit,
so the ½Σk·δ² a light, stiffly held node stores is not bounded. The share changed only which
4 ms windows show it. A contact fault: reported, not patched in the converter. Measured again
on all five models and the parked features a step at a time (rulebook 12.ae): it also fires
on hood nodes at their N5 floor (0.55 kg), N5's floor per part moves it rather than removing
it, and the light-lumps Camry's energy is a second, unrelated fault, the raycast wheels'
anti-roll bar switching on when a lifted wheel lands.

Restitution is the COM's (`car.com.restitution`). The cars are stiff and springy against a
real car: the yields are placeholders, and the lattice stores ½F²/k at yield (rulebook §3).
Known: the Silverado's frame (the bed bolted to it) sags 42 mm between the axles parked (a
ladder frame's rails give a lattice little depth); its left rear door is welded into the
body in the deck, so three doors are closures; its rear axle assembly is a 152 kg lump. The
skin's 164-204 triangles are under the census band (519-611), and N1 (460-680 nodes) is short
on four models: seats, exhaust and suspension members are mass only.

## Viewing a converted car in the browser

`engine/tools/fe-import/web_view.sh CAR_DIR [NAME] [LABEL]` shows a converted car (the
`fe_convert --out` folder) on the web pages. It links the folder (never copies it: the cars
stay in the gitignored `engine/out/`) into the gitignored `engine/crates/engine-webgpu/__mods/`
(and `engine/web-dist/__mods/` when there is a site build) and lists it in `__mods/index.json`,
the local-vehicles list both pages read, then prints the URLs.

```bash
# once (or after a Rust change): the kernels and the world wasm, a fast build
RUBBLE_WEB_PROFILE=fast RUBBLE_WEB_PARTS="kernels world" bash engine/scripts/build-web.sh
engine/tools/fe-import/web_view.sh engine/out/fe-import/merged/camry
python3 -m http.server 8080 -d engine/crates/engine-webgpu   # never file://
```

- Vehicle lab: the Car menu's "FE ... (converted) · ... (local)" entry, or
  `vehicle-lab.html?mode=drive&car=local:camry/fe_camry_2012_ccsa/fe_camry_2012_ccsa.pc`
  (URL-encoded). Drive (parked until driven: arrows/WASD, or Scenario `drive-wall`), Crash test
  (`&mode=crash&crashKind=wall&kmh=56`: the full wall at 56 km/h), and the other modes.
- Crash reference: `crash-lab.html?crashRef=S11&f.car=local:camry/fe_camry_2012_ccsa/fe_camry_2012_ccsa.pc`,
  the car parameter's "(imported, local)" group; headless:
  `node crash-ref-record.mjs --crashRef S11 --query "f.car=local:camry/..."` (under the GPU lock).

The car is named `local:<folder>/<pc>` on both pages, as `crash_ref --set car=` names it. With
no painted mesh (no flexbody or prop) the vehicle lab draws the car's collision skin, the
solver's own triangles in the paint colour (`flexmesh::jbeam_visual_skin`'s fallback, Rust),
so its gaps are the skin's gaps; the crash lab draws its skeleton and ghost body. Measured
2026-11-28 on the 2012 Camry (552 nodes, 4060 beams; fast build, Apple GPU): parked 6 s with
0 broken and 4 mm deformation in real time; the lab's full wall at 56 km/h: first contact
55.9 km/h, 0 broken, 500 yielded, 0.60 m peak deformation, 57.7 g peak, rebound 13 km/h; driven
by `drive-wall` to 63.6 km/h into the wall; S11 on the crash lab ran to the end with no console
error. Stills: `engine/out/fe-import/web/` (gitignored).

## The visual mesh

A neutral summary (0.5-8 M triangles of mid-surfaces, arbitrary winding, no looks) to a render
mesh of about 300 k triangles, one or more meshes per physics part, ready to bind:

```bash
python3 -I engine/tools/fe-import/fe_visual.py SUMMARY_DIR OUT_DIR [--groups REDUCE_REPORT.json] [--tris 300000] [--paint r,g,b] [--stills] [--name NAME]
python3 -I engine/tools/fe-import/selftest_visual.py
```

It writes `OUT_DIR/<name>.glb` (Rubble's axes, metres), `visual.json`, `groups.json` (FE part ->
physics part, and how it was decided) and with `--stills` `stills/*.png`. `fe_visual.py` is
standard library; the geometry runs in Blender (`blender_fe_visual.py` with `_vis`, `_mesh`,
`_mat`, `_check`, `_sheet`, `_solid`, `_close`, `_budget`; stills `blender_fe_visual_stills.py` and `_stills_solid`);
classification and naming are
`fe_visual_classify.py` and `fe_visual_groups.py`, used by both sides.

### The method

1. **Material class from data** (`material_class`): never drawn (excluded parts, beams, NULL
   contact shells, springs, dampers, welds); wheel pieces by position in the summary's wheel
   cylinders (round, reaching past 0.5 of the tyre radius: the tyre if rubber-like or reaching
   the tyre radius, else the rim; inside 0.5 a brake); glass (a 1.5-8 mm sheet at 2050-2660
   kg/m3 with a yield under 150 MPa, or at 2000-3600 kg/m3 with E 60-80 GPa; the decks model
   tempered panes at E 7 GPa and laminates as two 1.7-2.5 mm sheets); a laminate's interlayer
   (a thin sheet at 700-1400 kg/m3 lying on a glass part: drawn as the pane); rubber, foam,
   plastic, steel, aluminium, cast solids.
2. **Visibility**: each triangle sampled (centroid, or an n x n subdivision so samples are at
   most 0.8 of a cell apart; the cell 1.5 x the median edge, 6-30 mm) and depth-buffered
   orthographically from 26 directions with everything drawn (split into from above and the
   sides, and from below), 17 with the glass removed (what is seen through it), 17 with the
   glass and the closures removed (jambs, bays), and 14 per physics group alone (what shows
   when a part comes off). A sample is seen within 1.5 mm plus half a cell times its slope to
   the view. A part's share per pass is its seen area over its area; the side each triangle
   was seen from votes on its outward normal.
3. **Look** (`final_look`) from the class and the shares (threshold 0.12, through glass
   0.05): outside: metal is paint, a bumper cover or a large plastic panel paint, a plastic
   lens near an end at lamp height a lamp (names only break the tie; a part there named for a
   lamp, not a mount, connector, bracket or back plate, is a lamp at a metal's density too: the
   decks lump lens and housing into one part, the Camry's, Yaris's and Rogue's head and tail
   lights at aluminium's or steel's), the rest black trim;
   through the glass interior (foam soft), but steel and aluminium seen through the glass
   (floor, firewall, door inner panels, window regulators) `cabin_metal` (painted, its own
   meshes `body_cabin`, `door_cabin_FL`: the Camry's door cards were 21 FE parts, 14 of them
   the regulator's steel, decimated as one soup); from below underbody (bare steel); closures off
   painted jambs, black plastic, cast lumps; alone structure (bare steel, lowest budget);
   seen in no pass, not drawn. Every part's class, look, shares and reason are in
   `visual.json`.
4. **Groups**: with `--groups` the reduction's (`decisions`: each FE part's host; "nearest body
   or closure node" trim goes with the body). Without, wheel pieces by wheel, welded
   components (spot welds, weld beams, shared nodes, tied contacts) of the rest, the largest
   the body, the others by position (doors, hood, trunk, bumpers over 0.4 m2; heavy compact
   lumps; the rest the body's).
5. **Render meshes** per (physics part, look); glass one smooth pane per opening (below,
   "Glass panes"); lamps per side. Names as the generated cars' (`body`, `door_FL`,
   `door_trim_FL`, `glass_door_FL`, `glass_windscreen`, `hood`, `trunk_lid`, `bumper_front`,
   `tyre_FL`, `rim_FL`, `brake_disc_FL`, `headlight_L`, ...; a side token last). No vertex is
   shared between meshes. Hidden triangles are dropped from the exterior and interior looks
   (paint, glass, trim, lamps, interior; kept whole, the Camry's door cards spent their
   triangles on their hidden backs and ribs and decimated into shards); the low-detail looks
   (tyres, rims, brakes, jambs, underbody, structure, cast) keep whole parts, and so do FE
   solids (their boundary is a closed surface). The cut along the hidden
   triangles is smoothed: grown by two rings of hidden triangles and its notches filled (a cut
   by visibility alone is a sawtooth of triangles touching at a corner, and closed into solids
   each tooth would be a solid of its own). Pieces under 6 triangles and 2 cm2 are not drawn
   (what the doubled and hidden cuts leave of a flange; 74-1,800 FE triangles, under 0.04 m2,
   a car).
6. **Doubled sheets**: per physics part, triangles within 1.8 mm of another part's parallel
   triangle (weld flanges, laminate layers) lose to the more visible part's.
7. **Per mesh**: weld (0.2 mm), consistent winding (bmesh) and each island turned so the side
   the passes saw faces out; collapse decimation to its budget with the vertices it shares with
   another mesh locked (vertex-group weight 0), so no gap opens at a seam; where collapse stalls,
   FE solids (the Rogue's seat foam) are voxel-remeshed and decimated (closed by construction);
   a sheet that stalls at under 4x its target stays as collapse left it (the next attempt's
   budget counts it), and only past that falls back to vertex clustering (shards: the Camry's
   door cards before); then the borders are simplified: a border vertex
   merges into its neighbour where the border, with every point merged into it before, moves
   less than the look's tolerance (paint, glass, lamps, rims 0.8 mm; trim and tyres 1 mm;
   interior and jambs 1.5 mm; underbody 2, structure 3; **4x that on a border no pass saw with
   the car whole**, the smoothed cut along hidden triangles and edges inside the body: its outer
   face is hidden there and it closes with no rim), the merged vertex stays within it of
   every face it reshapes and no face turns by more than 20 degrees (the decimation keeps
   borders a hundred times stiffer than the surface, so a border keeps vertices far under the
   surface's own error); smooth shading, sharp above 38 degrees; vertices and faces in an
   order fixed by the geometry (deterministic bytes).
8. **Closed solids, spent by what is seen** (rules §8 V6; `blender_fe_visual_close.py`, its
   primitives in `blender_fe_visual_solid.py`). A closed solid costs its outer face plus an
   inner face and a rim, and the inner face cannot have fewer triangles than the outer face
   has border edges (each border edge needs a second face): about three triangles per border
   vertex, so the closing is spent only where it shows.
   - **Sheets.** Each mesh is split into sheets that are manifolds of their own: at an edge
     of three or more faces (a flange or bracket on a panel by shared nodes) the panel's two
     most coplanar faces wound against each other stay joined and the others split off; sheets
     that touch only at a point are parted; a small piece wound against its neighbour is turned
     back. A piece seen in no pass is not drawn (the never-drawn rule per piece: the low-detail
     looks keep hidden triangles), nor one the fragment rule drops after decimation (under 6
     faces and 2 cm2), nor two faces folded back to back.
   - **Closed pieces are solids as they are**: an FE solid's surface (cast lumps, foam blocks,
     remeshed seats) and a sheet part that closes on itself (the Camry's spindles and door
     foam), turned out by their signed volume (the visibility vote turned some: those were
     the inside-out solids). An inner face inside them would be a cavity, counted as an
     inside-out solid.
   - **Outer face**: the decimated FE mid-surface, untouched, so paint stays on the FE surface.
   - **Pinched borders.** A border vertex whose edge cannot be seen has no thickness: the inner
     face meets the outer face there and no rim is spent. It cannot be seen when it is
     *buried* (within 1.8 mm, the doubled-sheet distance, of another sheet's outer face: a
     flange welded on a panel, a sheet ending on another, a T-junction split above, a seam
     between looks, or its own sheet folded back beyond two rings of faces: a hem) or
     *hidden* (the FE triangles there were seen in no pass with the car whole: outside, below,
     through the glass, closures open; a part alone keeps its faces, not its rims). This is the
     union of welded sheets for drawing: where sheets meet, their borders cost one inner
     triangle per edge and nothing else. Where an outer face would have all three corners
     pinched, or an edge inside the sheet would join two pinched vertices, one end keeps its
     thickness (the inner copy would repeat the outer). 40-46 % of the border vertices are
     pinched on the five models.
   - **Inner face** behind the outer by the drawn thickness: the FE part's gauge from the
     summary, at least **2 mm** (glass at least 3 mm; a laminate the sum of its layers and
     interlayer), even at creases (at most 2x); never more than 0.45 of the gap to another
     face of the mesh behind it (a hem's flange behind the outer skin, a reinforcement behind a
     panel), and never more than 0.6 of the radius of a bend that curves away from the inner
     side (a hem's fold, a rolled edge: the offset would fold through itself). 2 mm is what a
     real panel shows edge-on at a shut line (its hem: the outer folded over the inner, three
     gauges of 0.65-0.95 mm) and, at arm's length (0.6 m, 60 degrees across 1920 pixels:
     0.36 mm a pixel), 5-6 pixels, a lit edge; the FE gauges (0.65-0.95 mm) are 2 pixels and
     shimmer. The inner face is the sheet decimated further with its borders locked: where
     the sheet's back was seen in no pass on 95 % of its vertices (the back of a door skin in
     its cavity, of a floor under the carpet) 0.03 of the outer's triangles is tried first,
     then 0.3 (paint; glass 0.5, underbody and structure 0.2), then 2.5x that, then the
     outer's own topology (always for pieces under 24 triangles). A try is kept only if no
     face lies on the outer face or repeats it, no edge joins two pinched vertices inside the
     sheet, no more of it lies in front of the outer face than of the full copy, and nothing
     of it lies further in front than the full copy's worst or 0.5 mm. An inner vertex left in
     front of its sheet's outer face is moved back to 0.2 mm behind it.
   - **Rim**: two triangles per border edge with both ends thick, one where one end is pinched,
     none where both are.
   - **Drawn thinner where it pokes**: an inner or rim face whose centroid lies more than
     0.5 mm in front of its sheet's outer face (a seen border bent tighter than the drawn
     thickness: window sashes, pillar trim, the Silverado's frame trim) halves the drawn
     thickness of the outer vertices behind it, at most three times (`poke_thinned_vertices`).
   A door, hood or trunk lid is thus its outer skin and its inner panel, each a solid of its
   own gauge, the cavity between them, meeting at the hem with no rim there (the skin's hem
   flange is buried in the inner panel); the inner panel's access holes keep their rims where
   they are seen.
9. **Budget**: the total split by kept area times a weight per look (paint 1, rim 2, lamps 1.6,
   tyre 0.9, interior 0.9, soft 0.6, trim 0.6, glass 0.25, underbody 0.22, painted jambs 0.2,
   cast 0.08, cabin metal 0.06, structure 0.015; an FE solid's area at most its box's surface,
   since its kept faces include those between its elements: the Rogue's seat foam was 19-21
   m2 a seat), capped at each mesh's own count. A look's weight buys drawn triangles,
   closing included: a mesh that costs more to close gets fewer outer triangles for the same
   weight, except paint, whose weight buys outer triangles. **The cabin's sheets have a floor:
   3,000 outer triangles a square metre seen (soft 1,500)**. Collapse decimation of a trim
   soup has a cliff: the Camry's front door card (7 parts, 26 k FE triangles, 0.78 m2 seen)
   is 1.2 mm p99 at 2,500 triangles and 14 mm, shards, at 900; its dash 3 mm at 12,000 and
   17 mm at 6,500 (border simplification first does not move the cliff; decimating each FE
   part alone was worse at 2,500: 5.8 mm). After each attempt (decimate and close every mesh,
   count the real total) the weights are evened by measured surface error in three pools,
   the paint, the cabin (interior, soft) and the rest, each among itself: each mesh scaled by
   its outer face's p99 distance to the FE surface over its look's tolerance (`LOOK_P99`:
   paint, glass, lamps, rims 0.8 mm, trim and tyres 1.2, the cabin 2, cast, underbody, cabin
   metal 4, structure 10) against the pool's budget-weighted mean of that ratio, or 1 when
   the pool is within tolerance (the rest goes to the other pools); 3x up and 0.75x down a
   step (down gently: past the cliff the error jumps), 8x in all; remeshed and clustered
   meshes are not evened (their error is the voxel's). The next targets come from a model of
   each mesh's total (its outer and inner faces in proportion, its rim as the square root of
   its outer) solved for 97 % of the budget. At least three attempts, at most five; the
   first at 60 % of the budget in outer triangles; a mesh whose target moved under 5 % keeps
   its decimation.
10. **Wheels**: tyre, rim and brake meshes moved so the tyre's box centre is the summary's
   wheel centre (the shift, under 0.3 mm on the five models, is reported) and their origin
   put there.
11. **Materials** (glTF PBR): `paint` (`--paint`), `glass` (alpha 0.22), `rubber`, `rim_metal`,
    `trim_black`, `chrome`, `lamp_lens` (white), `lamp_lens_red`, `interior_plastic`,
    `interior_fabric`, `metal_bare`, `metal_cast`; names as `engine-vehiclegen`'s where it has one.

### Glass panes (2026-11-29, `blender_fe_visual_glass.py`)

The decks' glass drawn like sheet metal read as dark, chopped-up material: laminates are two
glass layers (and an interlayer) drawn as coincident meshes (the Camry's on one set of nodes,
the deck's shell offsets), each decimated with facets to a few hundred triangles, their inner
faces and rims showing through. Now, by rule, on every model:

- **One pane per opening.** Glass parts of one physics part are one pane when over half the
  nodes of either lie within 3 cm of the other's (laminate layers, however far apart; a door's
  quarter light beside its window shares only an edge and stays apart). Glass by its material
  that is seen from outside on under half its area is not a pane: black trim (the Rogue's
  air-flow channels behind its grille, 0.01-0.15 seen), or not drawn when unseen.
- **Its surface the outer layer's, resampled.** The layers' mean offset along the pane's
  normal (off one quadratic through all of them) parts them: the outer half are the outer
  layer (layers on one set of nodes are one surface). Its outline is the outer layer's FE
  boundary (the opening's edge, its corners kept), resampled every 1.5 cm; inside it an even
  grid every 4 cm in the pane's plane, triangulated (constrained Delaunay); each vertex put on
  the outer layer's own FE surface (a ray along a polynomial height field's normal, degree 2-6;
  at the very edge its nearest point). Nothing is decimated or welded: smooth by construction.
  The grid coarsens only where the panes would take over 8 % of the budget (the 6,000-12,000
  triangle box cars); the panes' triangles come off the budget before the rest is split.
- **One closed solid, one material**: the inner face is the outer face moved back along its
  vertex normals by the layers' and interlayers' summed thickness (at least 3 mm), a rim of two
  triangles an outline edge; smooth shaded (the rim sharp). `glass` material as before.
- **Names**: the laminated screen `glass_windshield` (the loader's laminated unit, which
  cracks in its frame, and the renderer's screen glass, which draws the cracks), `glass_rear`,
  `glass_door_FL`, `glass_door2_RL` (a door's second pane), `glass_quarter_L`, `glass_roof`
  (a body pane facing within 11 degrees of up), `glass_tailgate`.
- `visual.json`: each mesh's `glass` (true on every pane) and `pane`: its FE parts by layer,
  the layers' offsets, the field's degree and fit, the grid, the share of vertices on the FE
  surface, the largest angle between neighbouring outer faces, the thickness, and `poking`
  (other meshes' vertices inside its slab).

### Checks (`visual.json`)

Per mesh: triangles, vertices, FE triangles, open border edges before and after (of the
outer face), border vertices merged, locked seam vertices, rim triangles
(`edge_wall_triangles`), surface distance both ways (outer face to FE and FE to outer face:
mean, p99, max over vertices and face centroids), its seen area and outer triangles per square
metre seen (`seen_area_m2`, `outer_per_m2_seen`), the share of the seen area facing the way it
was seen (`outward_share`) and the share the decimation keeps facing the FE surface's way; and
`solid`: outer, inner and rim triangles, drawn thickness (min, median, max before the gap
clamp), vertices clamped (by the gap and by the bend), edges split, faces turned, pieces kept
as closed solids and turned out, unseen pieces dropped, border vertices and those pinched,
sheets whose back is unseen, inner faces made finer or copied, inner vertices pulled behind,
pieces drawn thinner, **open edges (in one triangle), non-manifold edges (in three or more),
misoriented edges (two triangles wound alike), islands and closed islands, signed volume and
islands of negative volume (inward), each named by its FE part (`negative_islands`)**, and
`inner_poking` (its worst samples named by FE part): samples of the inner and rim faces
lying in front of the nearest outer face of their own sheet (and, apart, of another sheet:
where one sheet ends on another its inner face lies in front of that one by construction).
Whole model: triangles (summary, drawable, kept, final, outer, inner, rim as `edge_walls`,
doubled and fragments dropped), the split by look (outer, inner, rim), bounding box against the
drawn FE nodes and the summary's length, width and height, remaining coincident pairs of outer
faces per group, times.

### For the binding

Each mesh carries its physics part (`part`, also glTF node extras), look, material, `rigid`
(lamps, tyres, rims, brakes: one frame), `glass` (a deform group: bind with the glass
amplification bound) and its FE parts. Wheel meshes have their origin at the wheel centre.
Every mesh is closed solids (rules §8 V6): the renderer may treat them as closed (`_SURFACE`,
Lessons §17: a back face in view is a solid turned through itself), though the materials stay
double-sided. Paint lies on the FE mid-surface and the inner face behind it, so the collision
skin (rules §6) must be checked against the paint, not against an offset. The binding fields
are unchanged; an inner vertex binds like the outer vertex it was offset from.

### Box car (self-test)

`selftest_visual.py` runs the box car twice at a 6,000-triangle budget: default groups are the
reduction's (body, two doors, hood, engine, four wheels; the reduction's report gives the
same); 17,248 -> 5,832 triangles (4,654 outer, 828 inner, 350 rim); bounding box exact;
doors, hood and tyres face out (0.990-1.000 of their seen area); the box car's planes decimate
with 0.000 mm surface error both ways (paint within 1 mm); every mesh closed (0 open,
non-manifold and misoriented edges), every solid of positive volume, no inner face in front of
its own outer face (none past 2 mm either), paint at least 2 mm, no mesh clustered into shards,
the body's closing spent by what is seen (67 of 209 border vertices pinched, inner faces and
rims 965 against 2,307 outer: at most 0.6), the door's and hood's volume over area within their
drawn thickness and their inner faces under half their outer faces' triangles; 0 coincident
pairs; byte-identical geometry on the second run. Then the box car with a cabin
(`fe_visual_boxtrim.py`: its roof and openings glass, on the front left door's inboard side
a moulded plastic card with an armrest and a pocket ridge, the window regulator's steel
between it and the door skin) at 12,000 triangles: the card is an interior mesh of its own
(no steel in it), at the floor's density (2,920 outer triangles a m2 seen) and within 2 mm of
its FE surface; every mesh closed. PASS, 7 s. Its glass (2026-11-29): a laminated windscreen
of two 2.1 mm layers 2.86 mm apart and an interlayer, bowed 40 mm, and a bowed rear window:
each opening one closed pane, every vertex on its outer FE layer, neighbouring faces within 3
degrees, faces within 1.2 mm of the layer at the box's 162 mm grid; the windscreen one pane of
both layers.

### Real models (2026-11-29, local, not committed; 300 k budget, the reduction's groups)

Paint distance is the outer face's p99 to the FE surface; pokes are inner and rim samples in
front of their own outer face, on the exterior looks (paint, glass, trim, chrome, lamps);
time is the whole mesh step, one model at a time on the Mac. Before (2026-11-28) in brackets.

| model | final triangles | outer / inner / rim | closed solids | open / non-manifold / misoriented edges | inside-out solids | paint p99 by part (mm) | exterior pokes (samples, max mm) | time |
|---|---|---|---|---|---|---|---|---|
| 2012 Camry | 295,204 | 133,981 / 103,331 / 57,892 | 2,357 of 2,357 | 0 / 0 / 0 | 0 | 0.62-0.96 | 340 of 51,256, 2.8 (359, 3.1) | 169 s |
| 2010 Yaris (CCSA detailed) | 289,730 | 139,835 / 98,057 / 51,838 | 2,190 of 2,190 | 0 / 0 / 0 | 0 | 0.79-0.89 | 109 of 50,029, 2.4 (219, 3.3) | 154 s |
| 2001 Taurus (NCAC) | 296,056 | 153,910 / 96,412 / 45,734 | 1,346 of 1,346 | 0 / 0 / 0 | 0 | 0.34-0.80 | 177 of 63,646, 2.2 (315, 4.0) | 88 s |
| 2020 Rogue | 290,102 | 130,620 / 101,098 / 58,384 | 2,184 of 2,184 | 0 / 0 / 0 | 0 | 1.00-1.27 | 233 of 54,207, 3.3 (243, 3.2) | 202 s |
| 2007 Silverado (CCSA detailed) | 295,234 | 149,784 / 97,816 / 47,634 | 1,141 of 1,141 | 0 / 0 / 0 | 0 | 0.39-0.67 | 140 of 55,688, 9.3 (322, 10.8) | 94 s |

Paint p99 by part (mm): Camry body 0.88, front doors 0.88, 0.91, rear 0.95, 0.96, hood 0.93,
trunk lid 0.87, bumpers 0.83, 0.62; Yaris 0.83, 0.85, 0.83, 0.81, 0.89, trunk lid 0.79,
bumpers 0.83, 0.84; Taurus 0.70, 0.66, 0.68, 0.65, 0.80, hood 0.34, trunk lid 0.39, bumpers
0.65, 0.37; Rogue 1.19, 1.00, 1.14, 1.06, 1.09, hood 1.19, tailgate 1.15, bumpers 1.27, 1.15;
Silverado 0.66, 0.63, 0.67, rear 0.66, hood 0.63, tailgate 0.39, bumpers 0.43, 0.66.

The cabin (interior and soft meshes over 0.3 m2 seen): door cards at 2,500-2,850 outer
triangles a square metre seen, p99 1.6-2.0 mm on the Camry (17-19 mm before), 1.8-2.1 on the
Taurus, 2.2-2.9 on the Rogue, 0.8-10 on the Yaris (its rear cards 9-10 mm); the dash
(`body_interior`) 2.8-4.2 mm (Camry 17 mm before). Cabin sheet metal (`body_cabin`) stays
15-29 mm p99: low weight, its collapse stalls. Lamps: tail lamps on the Camry, Yaris and
Rogue and headlamps on the Silverado now drawn as lenses (`lamp_lens`, `lamp_lens_red`),
their FE parts found by name and position (the decks lump them as metal); the Camry's
headlamps (named, in the front bumper's group) and the Taurus's (none named) are still paint.

Stills (`~/Development/rubble-artifacts/fe-import/visual-solid3/<model>/`, now at 256 samples):
`door_inside` the cards read as moulded panels (armrest, pull, pocket) on the Camry, Taurus,
Rogue and the Yaris's front; `cabin` (new: the front left door removed) the dash, seats,
console and far door card as surfaces; `front_34`, `rear_34` as before plus red tail lamps
and white headlamps where found; `section_door` panels as bands of their thickness.

What is wrong, plainly:
- **Cabin sheet metal is shards** where it shows in `cabin`: the footwell floor, firewall,
  steering column and the steering wheel's steel armature (blue, no rim drawn: the decks
  model the wheel as steel), and the door inner panels around the cards' edges.
- **The Rogue's paint is 1.0-1.27 mm** (front doors 1.00, 1.14): over the 1 mm aim; its cabin
  (77 m2 kept, its seat foams' faces between elements) and paint compete for one budget. The
  dents in its rear door and quarter in `rear_34` are decimation facets (the FE skin is smooth
  there; the door handle recess is coarse), so they follow the paint error.
- The light patches on the ground beside the Rogue in `rear_34` are not pieces: no island of
  any mesh lies under 0.2 m; they are light through openings in its floor and sills into
  the shadow.
- The Yaris's rear door cards (9-10 mm) still fold in places; the Rogue's dash 4.2 mm.
- Pokes over 2 mm remain on window frames (2.1-2.8 mm) and the Silverado's frame trim (9.3 mm:
  three halvings do not reach it).
- Seat foam (FE solids, voxel remeshed) is lumpy on the Taurus and Rogue.
- The white specks on the Silverado bumper and dark specks on the Camry windscreen were the
  stills' sampling noise (32 samples), gone at 256.

## Binding the visual mesh

The visual mesh (`fe_visual.py`'s `.glb` and `visual.json`) bound to the converted car's nodes
in the generated cars' format: a weighted skin per render vertex (`flexskin`, the `.rskin`
sidecar) and one flexbody row per mesh naming it (`rubbleSkin`). The loader, the lab page and
the native tools then draw the converted car exactly as they draw the generated sedan; with
no visual the folder is as before (the collision skin is drawn).

```bash
# with the conversion
cargo run --release -p engine-softbody-lab --example fe_convert -- SUMMARY_DIR --out DIR --visual VISUAL_DIR
# or afterwards, on its coarse car
cargo run --release -p engine-softbody-lab --example fe_emit -- DIR/coarse.json --out DIR --visual VISUAL_DIR
# checked as the loader draws it; S11 on the CPU reference; stills
cargo run --release -p engine-softbody-lab --example fe_bind_check -- DIR --crash --film FILM [--skin-film SKIN_FILM] [--json FILE]
python3 engine/scripts/with-gpu-lock.py --limit 280 -- Blender -b --factory-startup --python engine/tools/fe-import/blender_fe_bind_stills.py -- FILM OUT_DIR
```

`VISUAL_DIR` is `fe_visual.py`'s `OUT_DIR`. Written: `<name>/<name>.glb` (the meshes in world
space, Rubble's axes), `<name>/<name>.rskin`, the flexbody rows in each part's JBeam file,
`files.json` listing both, and `DIR/bind_report.json`. Code: `authoring::fe_import::bind`
(`fe_import::convert_with`); test `tests/fe_import_bind.rs`.

### The rules

Each mesh binds to the nodes of its own physics part only (rulebook V1): the part its
`visual.json` `part` names (exactly, else the one coarse part of that name in any case:
the visual tool's `hub_FL` is the reduction's `hub_fl`; `wheel_X` is raycast wheel `X`, whose
pieces ride its hub's part). A mesh with no such part is an error naming it. By the mesh:

| mesh | fit |
|---|---|
| `rigid` (tyres, rims, brakes, lamps), a hub's meshes (four nodes), a lump whose own beams never yield | one frame (V4): `flexskin::bind_rigid`, or on four nodes the affine field of their tetrahedron (`bind::frame_bind`, anchored at the piece's centroid, or at the tetrahedron's when the piece is centred well outside it) |
| glass | the volume fit over its opening's frame nodes (its ring, below) within the glass bound, Σ\|A\| ≤ 3.0 (V3); its row names its deform group (V5) |
| outer paint (look `paint`) | a sheet over the part's outer-skin nodes (V2) within Σ\|A\| ≤ 3.0; where none exists, the volume fit below |
| everything else | the volume fit over the part's nodes within Σ\|A\| ≤ 3.0; where none exists, a lump's meshes ride one frame and the others take the unbounded fit; one frame where no fit is well posed |

**Glass (2026-11-29, `fe_import::glass`).** Glass is visual only: no structure, no collision of
its own (the skin already spans the opening; unchanged). As the generated cars' panes:

- **Ring**: the pane's part's nodes within 8 cm of the pane, grown 2 cm at a time to 30 cm until
  12 beams that can yield or break join two of them (V5's count). A beam two panes want goes to
  the pane nearer its middle; a pane left short grows on. Where a part has no nodes near an
  opening's edge the ring stays short and the report says so (no node is added for glass).
- **Deform group**: every ring beam carries the pane's group (its mesh's name) at trigger ratio
  0.02 (the builder's screens; V5 0.005-0.05), through the coarse car's `deform_group` and the
  generated cars' exporter; the pane's flexbody row names it. The loader's rule
  (`skin::unit_states`, the solver's deform groups' rule) breaks the unit when a ring beam
  breaks or its rest length moves past 2 %: a tempered pane is dropped and throws shards on the
  page, the windscreen (`windshield`) is laminated and cracks in its frame (the page draws spider
  cracks; it stays drawn).
- **Binding**: the volume fit over the ring's nodes within the glass bound, so the pane
  interpolates its frame (rigid motion exact) instead of the part's nodes across the body; where
  the ring alone gives no fit (a door's window frame lies in one plane) the pool grows 10 cm at
  a time along the part's nodes.
- `fe_bind_check` judges the units every step (`UNIT name (kind): broken at T ms (the beam)`)
  and drops a shattered pane from its film as the page does; the native film cannot draw the
  laminated screen's cracks (its colours are fixed), so there the windscreen stays whole.

Five models (2026-11-29, local, not committed; S11 at 56 km/h on the CPU reference; panes
at a 4 cm grid; distance: the pane's outer face to its FE outer layer, p99 / max; every pane
closed, every vertex on the FE layer; unit broken: ms after impact, tempered dropped, the
windscreen laminated):

| model | panes (triangles) | to FE glass (mm) | ring beams (V5 12) | broken in S11 |
|---|---|---|---|---|
| 2012 Camry | windshield 4,024, rear 3,456, door FL/FR 1,408, RL/RR 1,116-1,128, RL/RR quarters 344-352 (13,236) | 0.23-0.36 / 0.29-0.41 | 14-27; rear quarters 9 | windshield 24 (bs12c-bs9c 2.0 %), rear 24, rear doors 32-36; front doors and quarters intact |
| 2010 Yaris | windshield 3,500, rear 2,456, doors 980-1,392, rear quarters 352-364 (11,404) | 0.23-0.46 / 0.27-0.72 | 14-21; rear quarters 5 | windshield 16, front doors 20, rear doors 44-52; rear window and quarters intact |
| 2001 Taurus | windshield 4,276, rear 3,012, doors 1,404-1,440 (12,980) | 0.26-0.68 / 0.34-1.47 | 12-18 | windshield 56, front doors 48-52, RR 72; rear, RL intact |
| 2020 Rogue | windshield 4,072, tailgate 2,092, doors 1,388-1,508 (11,964) | 0.17-0.80 / 0.22-1.18 | 13-17 | FR 36, windshield and FL 44, rear doors 60, tailgate 68 |
| 2007 Silverado | windshield 4,140, rear cab 2,356, doors 1,632-1,664, quarter L 1,668 (13,104) | 0.14-0.40 / 0.23-0.48 | 12-86 | FR 32, windshield and quarter 40, FL 64, RR 88, rear 100 |

Largest angle between neighbouring outer faces 1.3-3.2 degrees, the Taurus's front doors 5-6,
the Rogue's windscreen 5.8 and tailgate 8.6 (their FE layers' own facets at the corners,
sampled). The Rogue's two "Air_flow_channel" glass parts (0.01-0.15 seen from outside) are trim
and hidden now, not panes on its front bumper. The Silverado's rear left door glass is in the
body's group (the reduction's), so it is `glass_quarter_L` on body nodes. Other meshes'
vertices inside a pane's slab: 0-46 a pane, 85 on the Rogue's windscreen and 850 on the
Yaris's (its cowl and dash trim against the glass's inner face, at most 4.5 mm). Stills and
films: `~/Development/rubble-artifacts/fe-import/glass/` (`<model>_windscreen_front_34.png`,
`_inside.png`, `<model>_wall56.mp4` and `_stills.jpg`, `all_five_windscreens.jpg` with the
Camry before at the bottom right).

Every fit reproduces the rest pose exactly (offsets measured with the quantised weights from
the node positions the JBeam file holds, 0.1 mm) and any rigid motion of the nodes. Every
fallback is in the report's note per mesh.

Two faults found on the way, fixed: a sheet fit's tangents from the vertex's own normal
gave the paint's edge walls (normals along the sheet) a frame of zero area: NaN at rest and
6x spikes in a crash; the sheet's tangents now come from the part's nearest outer skin
triangle and the vertex's normal is put back after. And the loader mapped a desc node to the
first solver node in its 2 mm key cell: the Camry's body node `b0l` lies 3.6 mm from the door
node `dfl0`, so body paint followed the door; `flexmesh_map::sim_of` now takes the same index
when that node is at the position.

**The extrapolation bound (decided, measured).** The rulebook's V2 binds body paint to the
outer collision skin. On the 2012 Camry the body has 56 of its 243 nodes on the skin; a sheet
over them reaches Σ\|A\| 7.4 and in S11 stretched paint triangles 6.2x at 60 ms (568 past 3x),
against 1.45x for the collision skin itself. No sheet over them exists within Σ\|A\| 3, the glass
bound, so the body's paint takes the volume fit over all 243 nodes (Σ\|A\| 2.9): paint stretch at
most 1.47x, none past 1.6. Doors, hood, trunk lid and bumpers stay sheets (V2 holds for them).
The same holds on the Yaris, Rogue and Silverado: their bodies' skins carry 52-78 nodes.

**Paint pieces off their part's skin (2026-11-29, measured).** After the latest node
placement the Camry's body paint bound as a sheet again (59 skin nodes, kernels grown 3.11x)
and went 358 mm into the wall in S11 at 60 ms with no node in it. `fe_bind_check --probe N`
showed why: the leading vertex, the radiator support's middle bracket, is in the body's paint
mesh but lies 0.6 m ahead of the body's skin, under the hood; it took weights on skin nodes
0.98-2.5 m behind it (`bs13`, `bs8`, `bs5`) that the crush never reaches, Σ|A| 2.07, offset 0,
frame turned 1°: it went on at the cabin's speed while the front stopped. Not a missing node
(one added 1 cm from it did not help: the sheet never weighed it). The rule now
(`bind::bind_pieces`, `over_skin`): a paint mesh is cut into its pieces (connected triangles,
vertices at one position joined); a piece whose median vertex has its third-nearest skin node
past V8's 0.60 m, while its part has nearer nodes, is off the skin. The pieces over the skin
bind as one sheet over the skin's nodes (V2, as before), the others as one volume fit over all
the part's nodes, each set with its own kernel scale; every other mesh binds whole, as before.
`FE_BIND_WHOLE=1` binds as before (a measurement).

Measured and not kept (Camry, S11 at 60 ms): a local fit per vertex on its 8 nearest nodes with
its weights held convex (an anchor inside its nodes, the vertex at its rest offset in the
anchor's frame): 81 mm deep, but offsets up to 0.48 m and paint stretched 33x (148 triangles
past 3x). Each piece with its own kernel scale (not two sets): 77 mm, 433 paint triangles past
1.6. A piece off the skin by its distance to the part's skin triangles (0.15 m) instead of V8's
reach: the Taurus bumper cover went off the skin and 106 mm deep (a volume fit over its nearly
flat nodes: a 173 mm offset that turned 41°). Σ|A| bounds of 2.0 and 1.5: 114 mm, and up to 230
triangles past 3x. Small off-skin pieces (under 0.3 or 0.6 m across) on one frame: no gain, or
68 mm.

| model | deepest paint / node at 60 ms, before → after (mm) | leading piece after | rest error | stretch at 60 ms p99 / max / past 1.6 / past 3 (after) | at the end |
|---|---|---|---|---|---|
| 2012 Camry | 358 → 77 / 0 | bumper cover's upper corner 77 (body 358 → 40) | 0.0014 mm | 1.20 / 1.80 / 2 / 0 | 1.16 / 1.71 / 2 / 0 |
| 2010 Yaris | 181 → 143 / 0 | `tyre_FR` 143, on its hub's frame (body 181 → 23) | 0.0012 mm | 1.19 / 3.20 / 142 / 6 (unchanged) | 1.17 / 2.73 / 150 / 0 |
| 2001 Taurus | 75 → 75 / 0 | bumper cover's under trim 75 | 0.0019 mm | 1.34 / 6.69 / 559 / 2 (was 1.20 / 89: the body's 32 off-skin pieces follow their nodes, the skin itself 1.67x) | 1.25 / 6.56 / 163 / 2 |
| 2020 Rogue | 193 → 193 / 2 | `hub_FR`'s meshes 0.68 m ahead of the hub's nodes (body 108 → 55 or less) | 0.0015 mm | 1.16 / 4.00 / 126 / 11 (unchanged) | 1.11 / 2.88 / 94 / 0 |
| 2007 Silverado | 53 → 53 / 0 | hood 53 | 0.0029 mm | 1.25 / 2.57 / 161 / 0 (unchanged) | 1.24 / 2.33 / 106 / 0 |

**Per vertex: paint the skin does not reach (V10, 2026-11-29, measured).** The box car showed
the fault at the lowest rung: its nodes pushed forward and stopped at a plane, the body's lower
front corner went 80, 280 and 480 mm past it at pushes of 0.1, 0.3 and 0.5 m. Its body paint is
one piece over the skin (so the piece rule kept it a sheet), but the fascia lies 0.65 m ahead of
the body's front-most skin node: it rode skin nodes the plane never reaches. The rule now, per
vertex (`bind::bind_mesh`): a sheet vertex whose distance from the convex hull of its skin
nodes is more than `REACH_M` (10 cm) beyond its distance from the hull of all its part's nodes
(`bind::lme` finds the hull's nearest point) takes the volume fit over all its part's nodes,
blended over `REACH_BAND` (15 cm) so the seam does not tear: the volume fit's own affine
weights and frame. The frame's first tangent is turned to the vertex's offset (the offset then
rides the material line it lies along). `FE_BIND_REACH=0` binds as before.

The bound: none is proved for affine weights (a negative weight on a node behind the plane
carries a vertex past it); it is measured. Convex position weights (local maximum entropy,
`FE_BIND_CONVEX=1`) prove one: past any plane its nodes stay behind, a vertex goes at most its
offset (its rest distance from its nodes' hull). Measured and not kept: on the 2012 Camry its
deepest panel went 117 mm into the wall (97 with convex weights only out of reach) against 77,
stretch p99 1.72 against 1.20, 531 triangles past 3x: a vertex 0.18 m outside its part's hull
(the body's lower front, no body node within 0.5 m) keeps its whole lead where the affine fit
compresses it with its nodes. A reach of 5 cm took panels' own curvature (a door's bulge off
its skin nodes' chords, 1,500 vertices a door on the Taurus) and its seams stretched 45x; at
20 cm the box car's body paint went 45 mm past its lead.

Tests: `fe_import_bind::paint_ahead_of_its_nodes_stops_where_its_nodes_stop` (no longer
ignored): the body's paint, pushed front, at most 20 mm further past the plane than its rest
lead over its part's nodes (57, 38, 7 mm past with leads of 54-71 mm); vertices on convex
weights within their offset. Printed, open: the hood's front edge (an affine sheet within the
skin's reach) 31 mm past its lead at a 0.1 m push; pushed from the side, the body's rear lower
corner (no node outboard of it) 108 mm past. `engine-softbody-lab/tests/fe_bind_wall.rs`: the
box car in S11 through `fe_bind_check`'s path: panels 0 mm in the wall at 60 ms and the end,
nodes 0 (74 mm before V10, which fails its bound of 65 mm). The box car's test visual was remade
from the current box car (`fe_visual.py`, 6,000 triangles, 166 kB).

`fe_bind_check` now reports depth by class: `panels` (painted panels and trim: the paint
limit is judged on these, the JSON's `paint_m`), `glass`, `frames` (one frame for the piece:
lamps, a lump's or hub's meshes) and `wheels` (tyres, rims, brakes on their hub's frame:
Rubble's raycast wheels have no wall contact, so a tyre at the wall plane is the wheel model's
substitution, not a pass). `FRAMES` lists one-frame pieces reaching past 0.3 m from their
nodes with their FE parts. `--film-front DIR` films from the front-left three-quarter, the
wall drawn as its footprint.

Five models (2026-11-29, this branch's cars, S11, CPU reference; depth at 60 ms in mm;
stretch p99 / max / past 1.6 / past 3; nodes in the wall 0 except the Rogue's 1.5 mm):

| model | panels (leading piece) | glass | frames | wheels | rest error | stretch at 60 ms | at the end | skin at 60 ms p99 / max |
|---|---|---|---|---|---|---|---|---|
| 2012 Camry | 77 (bumper cover) | 0 | 0 | 0 | 0.0014 mm | 1.20 / 4.76 / 86 / 22 | 1.16 / 3.41 / 56 / 8 | 1.17 / 1.21 |
| 2010 Yaris | 25 (bumper cover) | 0 | 0 | 143 (`tyre_FR`) | 0.0012 mm | 1.27 / 3.20 / 1086 / 10 | 1.24 / 2.77 / 931 / 0 | 1.39 / 1.43 |
| 2001 Taurus | 75 (bumper under-trim) | 0 | 0 | 0 | 0.0019 mm | 1.34 / 47.5 / 837 / 239 | 1.24 / 29.0 / 584 / 205 | 1.51 / 1.67 |
| 2020 Rogue | 54 (bumper cover) | 30 | 193 (`hub_FR`) | 0 | 0.0015 mm | 1.16 / 3.95 / 130 / 10 | 1.11 / 2.88 / 78 / 0 | 1.17 / 1.18 |
| 2007 Silverado | 53 (hood) | 0 | 9 (headlamp) | 0 | 0.0029 mm | 1.25 / 2.22 / 95 / 0 | 1.24 / 1.96 / 60 / 0 | 1.17 / 1.18 |

Before V10 on the same cars (`FE_BIND_REACH=0`): Camry 77 mm, stretch 1.20 / 1.80 / 2 / 0;
Taurus 75 mm, 1.34 / 6.69 / 559 / 2; Yaris 25 mm, 1.19 / 3.20 / 142 / 6. So on the real models
V10 changes no depth and costs stretch: the Taurus body's out-of-reach vertices on its volume
fit stretch up to 47x (a 30 cm band: 28x; not the tangent turn), open.

What the binding cannot fix, by owner:
- **Wheels** (the wheel model): the Yaris's `tyre_FR` 143 mm, its hub's frame carrying it into
  the wall plane; reported as `wheels`, not judged as paint.
- **Hub groups** (structure): every model's hub parts carry panels, trim and underbody FE parts
  that reach 0.3-2.0 m from the hub's four nodes and ride its frame. Worst, by FE part ids
  (`visual.json` `fe_parts`): Rogue `hub_FR` 0.82 m (2000632 2000639 2001367 2001368 2001380
  2001382; 193 mm into the wall), `hub_FL` 0.82 m (2000609 2000611 2001361 2001365 2001377
  2001379), `hub_under_FL` 1.18 m; Camry `hub_trim_RL` 1.38 m (2000390 2000391 2000503 2000504
  2000528), `hub2_RL` 1.27 m (2000497 2000498 2000499 2000501 2000589 2000643 2000644), `hub_under_FL` 1.25 m;
  Taurus `hub_under_RL` 1.24 m (2000683-2000686 2000710 2000714 2000715 2000721 2000753);
  Yaris `hub_under_FL` 1.17 m; Silverado `lump_breakdrums_cabin` 2.03 m (2000340), `hub2_FL`
  1.38 m (2000283 2000338 2000360 2000621). The full lists are in each check's JSON (`frames`).
- **Trim and the beam at the front (fixed 2026-11-30, rulebook 12.af).** The Camry's 88 mm (its
  foam absorber, trim joined only to the bumper beam, riding the beam's frame 5-15 cm ahead of its
  nodes) and the Rogue's 89 mm (a cover piece and brackets on the beam) were the classification's
  and the placement's, not the binding's: trim on a bumper beam lying past the beam's outer wall
  (its mass-weighted mean lead past the beam's front-most steel per 5 cm strip) rides the end's
  cover, and the front beam's fill stands on its front wall (`bumper::front_seeds`). Now Camry
  45 mm (the beam's end past its bolt), Rogue 54 (body underside), Yaris 36, Taurus 55,
  Silverado 42; the binding (V10) is unchanged.
- **Covers off their skin** (skin): the leading panels are bumper covers (Camry 77, Taurus 75,
  Rogue 54 mm), riding their skin at their rest height; the Camry's is unchanged at 77 mm.
- **Parts with no node under their paint** (structure): the Camry body's lower front (body FE
  parts 0.18 m outside the body's node hull, 50 mm into the wall) and the box car's rear lower
  corner.

Renders (`fe_bind_check --film-front`, `render_film.py`, 2.5 ms a frame, 56 frames to about
120 ms after impact): `~/Development/rubble-artifacts/fe-import/paint3/camry_front.mp4` and
stills at rest, 60 ms and the end. They show the front crushed against the wall's footprint,
the hood lifted and buckled, the grille and headlamps torn open onto the engine bay; the
windscreen reads as dark shards already at rest (its glass mesh), and in the crash it breaks
up over the cowl; light fragments hang under the front bumper at rest.

### Results (2026-11-28, CPU reference, S11 at 56.3 km/h, edge contact)

Local, not committed. The Camry is the merged conversion (`merged/camry/coarse.json`, 552
nodes); Yaris, Rogue and Silverado were converted from their summaries on this branch. Stretch:
each triangle's longest edge over that edge at rest. Far: vertices whose third-nearest node of
their part is past 0.6 m (V8). Depth: the deepest point inside the wall at 60 ms.

| model | meshes / vertices | `.rskin` | rest error max (as loaded) | far | paint stretch at 60 ms: p99 / max / past 1.6 | all triangles: max / past 1.6 / past 3 | paint at the end: max | collision skin at 60 ms: max | paint / nodes in the wall |
|---|---|---|---|---|---|---|---|---|---|
| 2012 Camry | 99 / 299,853 | 97 MB | 0.0014 mm | 10,839 | 1.17 / 1.47 / 0 | 1.85 (body trim) / 12 / 0 | 1.32 | 1.45 | 72 mm (body) / 0 |
| 2010 Yaris | 110 / 282,818 | | 0.0012 mm | 8,868 | 1.11 / 3.78 / 37 (front bumper) | 3.78 / 60 / 2 | 1.33 | 1.23 | 211 mm (body), engine 132 mm / 0 |
| 2020 Rogue | 109 / 470,154 | | 0.0012 mm | 39,156 | 1.11 / 1.85 / 3 (front bumper) | 1.85 / 3 / 0 | 1.26 | 1.17 | 237 mm (`hub_FR`'s meshes) / 12 mm |
| 2007 Silverado | 88 / 270,780 | | 0.0025 mm | 2,853 | 1.12 / 1.30 / 0 | 3.00 (hood underside) / 30 / 0 | 1.29 | 1.31 | 33 mm (frame) / 0 |

Every vertex has weights, no entry is on another part's node, the loader leaves none unbound,
and the four wheels are drawn by the skin (the page adds no stand-in wheels). A bind takes
about 3 s on the Camry. No beam breaks in S11 on the Camry, Yaris or Silverado (9 front
bumper mount beams on the Rogue).

What the far vertices are: meshes the reduction's groups give to a hub (the Camry's rear
seats and rear axle beam are in `hub_RL` and `hub_RR`; the Rogue's front crossmember in
`hub_FR`) and the front subframe's trim. They ride their part's frame, so they cannot spike,
but they move with the wrong part: a rear seat with a wheel's knuckle. The fix is in the
groups (`groups.json` / the reduction's trim hosts), not the binding.

What the stills show (`engine/out/fe-import/bind/stills/`, `blender_fe_bind_stills.py`;
`camry_film_<frame>_<camera>.png`, frames 0 rest, 1 at 60 ms, 2 the end): the Camry reads as the
car at rest (paint, shut lines, glass, steel wheels); at 60 ms its front is crushed against
the wall and the right front door's rear edge stands proud of the rear door (no beam is
broken: the lattice's own deformation); at the end the hood is buckled and lifted, the
fender-to-hood seam is open onto the engine bay, the doors carry creases along the sills.

Open, in the order they matter:
- **Paint ahead of the collision skin goes into the wall**: 72 mm on the Camry, 211 mm on the
  Yaris (its body's front), while no node enters. The paint keeps its rest offset from its part's
  nodes, and where the skin's front lies behind the paint's, the paint goes where contact
  never reaches (the guard is 7 cm during a hit). The fix is the skin's coverage of the paint
  (rules §6 C1), not the binding.
- **Groups**: seats, an axle beam and a crossmember assigned to hubs (above).
- ~~**Glass breaks**~~: done 2026-11-29 (each pane a deform group on its ring beams, above).
- **Wheels do not spin**: tyres and rims ride the hub's frame (they steer and travel with it).
  Spinning needs the loader's raycast-wheel path (`skin::bind_raycast_wheels`) for skinned
  meshes, which the skinned visual skips today.
- The Neon has a visual mesh but no summary here, so it was not converted.
- **Not yet seen on the lab page.** The folder loads through the same path as the generated sedan's
  (`beamng-mod.mjs` picks up the `.glb` and `.rskin`; `web_view.sh` links it), and the fast web build
  of this branch succeeds, but no page screenshot of the painted Camry exists yet.
