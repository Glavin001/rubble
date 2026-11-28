# FE import: finite-element car models as a vehicle input

Rubble loads BeamNG JBeam and Rigs of Rods `.truck` vehicles. This is the third input: public
finite-element crash models (LS-DYNA keyword decks), converted by a program into a downscaled
node-beam car for the explicit 2 kHz solver. The bar (owner, 2026-11-28): not high precision;
programmatic, repeatable and scored, so every change to the conversion can be tested.
The plan and its stages (read, reduce, emit, scorecard) are in the branch's first commits;
stage 1 of the earlier spike is `fe-import-spike.md`.

**State (2026-11-28): the models are downloaded and the reader reads all of them. No
converter yet.**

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

The 2012 Camry (`inspiration/ccsa-camry-2012`, the spike's) reads as before: 2,032,594 vehicle
shells, 218,794 solids, 5,886 beams, 1,088 parts, 7,209 spot welds, 1,166 rigid bodies.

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
