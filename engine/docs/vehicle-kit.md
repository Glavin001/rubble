# The vehicle kit

A vehicle written as source code: a list of typed parts on a layout
(`engine-vehiclegen/src/kit/`), turned into a node-beam car by one back end (the parts
are written as a neutral finite-element summary and reduced like a converted model, so
every beam's strength is the steel between its nodes). This page is the rulebook for
writers of vehicles; `generated-vehicles-lessons.md` is the log behind it.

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
3. **Six small parts are optional** (never 5 % of any section in most cars: table below).
   A vehicle may write them; none is required, and a twin leaves out one its reference
   does not have.
4. **Everything else is blocks.** The steel that is not body (35 to 40 % of a reference's
   sheet steel: wheels, brakes, suspension arms, powertrain covers, seat frames, exhaust,
   steering) is carried as rigid blocks on their real bolts (`kit::mech`), never as sheet.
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
