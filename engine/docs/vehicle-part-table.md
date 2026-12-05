# Vehicle part table: what each body part is in the reference cars

The range of each catalog part across 4 reference cars (four government sedan/crossover/compact
crash models, read as neutral finite-element summaries), and our generated sedan beside it. Made by
`engine/tools/vehicle-kit/part_table.py` (`--ranges`); the per-car tables and the audit of which sheet
went into which part stay local (`engine/out/kit/part-table/`). Do not edit by hand.

How to read it:

- A part is every steel sheet classified to it, left and right together (inner, outer, reinforcements).
  Models draw boundaries differently (a floor with or without its tunnel, a door frame in the inner or
  apart), so the sums at the end of each table compare more fairly than their members.
- z is a fraction of the wheelbase from the front axle (rear axle -1, nose positive); h a fraction of
  the roof height above the ground; x a fraction of the half width.
- inside / under / over: our sedan against the references' least and most. A part in fewer than three
  cars has no verdict.
- Our sedan's doors, hood and lid are one sheet each (skin and frame together), counted as the outer.

Steel sheet classified to a catalog part or a named other group: 98.8 to 99.5 % of each
reference car's steel-sheet mass (59.6 to 65.3 % to catalog parts alone). Our sedan: 100.0 %.

## Front structure: mass, sheets, gauge, yield

| part | cars | mass kg | sedan | sheets | sedan | gauge mm (by area) | sedan | gauge least to most | yield MPa (by mass) | sedan | yield least to most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bumper_beam_front | 4 of 4 | 4.49 to 6.71 | 8.00 over | 1 to 6 | 1 | 1.22 to 2.01 | 2.41 over | 0.89 to 2.34 | 736 to 1300 | 380 under | 270 to 1300 |
| crash_box | 3 of 4 | 0.11 to 4.02 | 1.89 inside | 2 to 16 | 2 | 2.00 to 2.21 | 1.50 under | 0.72 to 4.23 | 326 to 360 | 340 inside | 270 to 380 |
| front_rail | 4 of 4 | 9.81 to 22.5 | 5.77 under | 14 to 21 | 2 | 1.79 to 1.96 | 1.80 inside | 0.91 to 3.40 | 346 to 365 | 340 under | 250 to 400 |
| rail_root_torque_box | 4 of 4 | 13.0 to 19.9 | 15.4 inside | 8 to 17 | 2 | 1.72 to 2.10 | 2.52 over | 1.07 to 2.55 | 354 to 508 | 340 under | 270 to 800 |
| upper_rail | 4 of 4 | 3.31 to 5.97 | 4.70 inside | 2 to 14 | 2 | 1.14 to 1.50 | 1.50 inside | 0.80 to 2.35 | 262 to 370 | 340 inside | 250 to 370 |
| radiator_support | 4 of 4 | 2.39 to 7.68 | 4.44 inside | 10 to 23 | 4 | 0.99 to 1.64 | 1.00 inside | 0.77 to 2.35 | 248 to 300 | 180 under | 140 to 300 |
| front_wheel_house | 3 of 4 | 1.26 to 4.67 | 5.70 over | 2 to 4 | 2 | 1.06 to 1.18 | 0.90 under | 0.76 to 1.90 | 250 to 344 | 180 under | 240 to 370 |
| strut_tower | 4 of 4 | 4.88 to 7.69 | 3.52 under | 4 to 14 | 2 | 1.53 to 1.71 | 2.00 over | 0.70 to 2.91 | 249 to 302 | 380 over | 210 to 360 |
| cowl | 4 of 4 | 5.18 to 11.1 | 5.55 inside | 6 to 19 | 2 | 0.80 to 1.44 | 0.89 inside | 0.65 to 1.99 | 210 to 281 | 180 under | 180 to 300 |
| firewall | 4 of 4 | 6.61 to 17.4 | 10.2 inside | 3 to 7 | 1 | 0.83 to 1.23 | 0.90 inside | 0.50 to 2.07 | 231 to 301 | 180 under | 180 to 360 |
| subframe_front | 4 of 4 | 10.4 to 26.6 | 19.1 inside | 13 to 40 | 1 | 1.82 to 2.60 | 4.00 over | 1.00 to 4.51 | 185 to 413 | 340 inside | 180 to 500 |

## Cabin: mass, sheets, gauge, yield

| part | cars | mass kg | sedan | sheets | sedan | gauge mm (by area) | sedan | gauge least to most | yield MPa (by mass) | sedan | yield least to most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sill | 4 of 4 | 12.1 to 29.0 | 38.9 over | 8 to 26 | 2 | 1.31 to 1.46 | 1.40 inside | 0.76 to 2.51 | 337 to 432 | 340 inside | 250 to 675 |
| floor_pan | 4 of 4 | 7.19 to 14.0 | 21.6 over | 1 to 2 | 1 | 0.65 to 1.14 | 0.80 inside | 0.54 to 1.20 | 250 to 340 | 180 under | 250 to 340 |
| tunnel | 3 of 4 | 7.30 to 16.1 | 15.1 inside | 5 to 6 | 1 | 1.08 to 1.35 | 1.00 under | 0.81 to 2.00 | 306 to 405 | 340 inside | 250 to 420 |
| floor_cross_member | 4 of 4 | 8.67 to 16.8 | 22.5 over | 6 to 19 | 8 | 1.39 to 1.66 | 1.50 inside | 0.89 to 2.00 | 316 to 524 | 340 inside | 270 to 800 |
| heel_kick | 4 of 4 | 2.36 to 13.0 | 6.40 inside | 1 to 7 | 1 | 1.15 to 1.38 | 1.20 inside | 0.85 to 2.36 | 270 to 443 | 340 inside | 250 to 450 |
| hinge_pillar | 4 of 4 | 5.38 to 14.5 | 10.5 inside | 6 to 18 | 2 | 1.06 to 1.57 | 1.60 over | 0.79 to 5.35 | 309 to 431 | 380 inside | 270 to 500 |
| a_pillar | 4 of 4 | 4.68 to 8.63 | 16.9 over | 4 to 14 | 6 | 1.32 to 1.74 | 1.60 inside | 0.77 to 2.20 | 300 to 432 | 380 inside | 250 to 450 |
| b_pillar | 4 of 4 | 11.7 to 17.9 | 23.4 over | 12 to 19 | 6 | 1.19 to 1.58 | 1.60 over | 0.70 to 2.12 | 319 to 633 | 1000 over | 270 to 800 |
| roof_rail | 4 of 4 | 7.05 to 8.60 | 4.15 under | 4 to 12 | 2 | 1.17 to 1.46 | 1.20 inside | 0.65 to 2.38 | 328 to 415 | 380 inside | 270 to 450 |
| header_front | 4 of 4 | 0.88 to 1.78 | 1.46 inside | 1 to 2 | 1 | 0.90 to 1.32 | 1.00 inside | 0.63 to 1.54 | 240 to 450 | 380 inside | 220 to 450 |
| header_rear | 4 of 4 | 0.61 to 1.80 | 1.53 inside | 1 to 2 | 1 | 0.63 to 1.00 | 1.00 inside | 0.63 to 1.00 | 240 to 380 | 380 over | 240 to 400 |
| roof_bow | 3 of 4 | 0.46 to 3.84 | 2.10 inside | 2 to 5 | 1 | 0.55 to 0.97 | 0.90 inside | 0.55 to 1.20 | 270 to 360 | 380 over | 270 to 360 |
| roof_panel | 4 of 4 | 11.0 to 16.8 | 7.19 under | 1 to 1 | 1 | 0.80 to 1.00 | 0.75 under | 0.80 to 1.00 | 210 to 300 | 180 under | 210 to 300 |
| body_side_outer | 4 of 4 | 28.3 to 34.1 | 11.1 under | 2 to 8 | 2 | 0.81 to 0.90 | 0.75 under | 0.74 to 3.33 | 180 to 275 | 180 inside | 180 to 300 |

## Rear structure: mass, sheets, gauge, yield

| part | cars | mass kg | sedan | sheets | sedan | gauge mm (by area) | sedan | gauge least to most | yield MPa (by mass) | sedan | yield least to most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c_pillar | 4 of 4 | 2.28 to 18.7 | 8.29 inside | 4 to 25 | 2 | 0.75 to 0.94 | 1.20 over | 0.60 to 1.79 | 180 to 353 | 380 over | 140 to 400 |
| quarter_inner | 1 of 4 | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - | - | fewer than 3 cars | - | - |
| rear_wheel_house | 4 of 4 | 11.5 to 23.6 | 2.96 under | 6 to 11 | 2 | 0.79 to 0.96 | 1.80 over | 0.48 to 2.54 | 239 to 286 | 380 over | 180 to 360 |
| rear_floor | 4 of 4 | 12.8 to 19.9 | 20.6 over | 1 to 10 | 1 | 0.75 to 0.90 | 0.80 inside | 0.57 to 1.28 | 180 to 334 | 180 inside | 180 to 360 |
| rear_rail | 4 of 4 | 14.6 to 24.0 | 10.2 under | 8 to 33 | 2 | 1.58 to 1.79 | 1.60 inside | 1.18 to 4.98 | 345 to 431 | 340 under | 250 to 450 |
| rear_cross_member | 3 of 4 | 1.55 to 7.65 | - missing | 1 to 5 | - | 1.30 to 1.64 | - | 1.23 to 1.90 | 238 to 360 | - | 220 to 360 |
| rear_bulkhead | 1 of 4 | fewer than 3 cars | 7.08 | fewer than 3 cars | 1 | fewer than 3 cars | 0.80 | - | fewer than 3 cars | 180 | - |
| parcel_shelf | 3 of 4 | 7.25 to 12.9 | 4.65 under | 6 to 14 | 2 | 0.78 to 1.07 | 0.80 inside | 0.69 to 1.49 | 195 to 254 | 180 under | 140 to 345 |
| rear_panel | 4 of 4 | 4.85 to 8.56 | 4.67 under | 4 to 7 | 1 | 0.67 to 1.03 | 0.80 inside | 0.49 to 1.80 | 250 to 327 | 180 under | 240 to 360 |
| bumper_beam_rear | 4 of 4 | 0.58 to 9.27 | 6.00 inside | 4 to 12 | 1 | 1.30 to 1.59 | 2.07 over | 0.81 to 5.66 | 300 to 1099 | 380 inside | 250 to 1300 |

## Closures: mass, sheets, gauge, yield

| part | cars | mass kg | sedan | sheets | sedan | gauge mm (by area) | sedan | gauge least to most | yield MPa (by mass) | sedan | yield least to most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| door_front_outer | 4 of 4 | 11.2 to 14.6 | 36.0 over | 4 to 9 | 2 | 0.76 to 1.10 | 0.80 inside | 0.58 to 1.98 | 271 to 286 | 240 under | 240 to 675 |
| door_front_inner | 4 of 4 | 23.1 to 35.1 | - in the outer | 33 to 48 | - | 1.04 to 1.54 | - | 0.51 to 5.50 | 265 to 322 | - | 250 to 360 |
| door_front_beam | 4 of 4 | 3.20 to 6.78 | 3.44 inside | 2 to 12 | 2 | 1.56 to 2.25 | 2.00 inside | 0.94 to 2.70 | 703 to 800 | 1000 over | 250 to 800 |
| door_rear_outer | 4 of 4 | 9.03 to 11.2 | 32.6 over | 2 to 9 | 2 | 0.75 to 0.94 | 0.80 inside | 0.61 to 1.02 | 210 to 322 | 240 inside | 210 to 800 |
| door_rear_inner | 4 of 4 | 14.5 to 26.6 | - in the outer | 35 to 53 | - | 0.93 to 1.21 | - | 0.50 to 4.95 | 246 to 294 | - | 180 to 800 |
| door_rear_beam | 4 of 4 | 1.80 to 5.47 | 3.12 inside | 2 to 14 | 2 | 1.40 to 1.82 | 2.00 over | 0.67 to 2.35 | 507 to 800 | 1000 over | 250 to 800 |
| hood_outer | 4 of 4 | 4.71 to 11.6 | 23.6 over | 2 to 10 | 1 | 0.72 to 0.97 | 0.70 under | 0.70 to 3.21 | 192 to 271 | 240 inside | 191 to 300 |
| hood_inner | 4 of 4 | 3.41 to 12.0 | - in the outer | 1 to 9 | - | 0.64 to 0.89 | - | 0.57 to 5.00 | 213 to 257 | - | 191 to 400 |
| trunk_outer | 4 of 4 | 4.79 to 31.8 | 14.3 inside | 1 to 6 | 1 | 0.76 to 2.47 | 0.70 under | 0.72 to 2.55 | 250 to 403 | 240 under | 250 to 410 |
| trunk_inner | 4 of 4 | 0.11 to 8.99 | - in the outer | 1 to 7 | - | 0.58 to 2.35 | - | 0.58 to 2.35 | 250 to 345 | - | 240 to 345 |
| fender | 4 of 4 | 4.71 to 7.13 | 6.68 inside | 4 to 12 | 2 | 0.81 to 1.00 | 0.90 inside | 0.75 to 5.00 | 212 to 256 | 240 inside | 210 to 400 |

## Sums: mass, sheets, gauge, yield

| part | cars | mass kg | sedan | sheets | sedan | gauge mm (by area) | sedan | gauge least to most | yield MPa (by mass) | sedan | yield least to most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| door_front (outer + inner + beam) | 4 of 4 | 38.1 to 52.4 | 39.5 inside | 44 to 66 | 4 | - | - | - | - | - | - |
| door_rear (outer + inner + beam) | 4 of 4 | 28.2 to 41.0 | 35.7 inside | 50 to 72 | 4 | - | - | - | - | - | - |
| hood (outer + inner) | 4 of 4 | 8.12 to 20.9 | 23.6 over | 8 to 11 | 1 | - | - | - | - | - | - |
| trunk (outer + inner) | 4 of 4 | 7.71 to 31.9 | 14.3 inside | 2 to 9 | 1 | - | - | - | - | - | - |
| floor_pan + tunnel | 4 of 4 | 14.0 to 28.9 | 36.6 over | 1 to 8 | 2 | - | - | - | - | - | - |
| front_rail + crash_box + rail_root | 4 of 4 | 29.1 to 37.5 | 23.1 under | 22 to 53 | 6 | - | - | - | - | - | - |
| side ring (sill + pillars + roof_rail + body_side_outer + quarter_inner) | 4 of 4 | 87.0 to 127 | 113 inside | 58 to 110 | 22 | - | - | - | - | - | - |
| rear_floor + rear_rail + rear_cross_member | 4 of 4 | 30.4 to 48.5 | 30.8 inside | 9 to 45 | 3 | - | - | - | - | - | - |
| front_wheel_house + strut_tower | 4 of 4 | 6.14 to 11.6 | 9.22 inside | 6 to 14 | 4 | - | - | - | - | - | - |
| firewall + cowl | 4 of 4 | 11.8 to 24.4 | 15.7 inside | 11 to 22 | 3 | - | - | - | - | - | - |
| parcel_shelf + rear_bulkhead | 3 of 4 | 7.25 to 14.8 | 11.7 inside | 6 to 17 | 3 | - | - | - | - | - | - |

## Other steel: mass, sheets, gauge, yield

| part | cars | mass kg | sedan | sheets | sedan | gauge mm (by area) | sedan | gauge least to most | yield MPa (by mass) | sedan | yield least to most |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| other_brackets | 4 of 4 | 1.45 to 4.55 | - | 6 to 24 | - | 1.83 to 2.83 | - | 0.69 to 4.97 | 263 to 449 | - | 180 to 675 |
| other_exhaust | 4 of 4 | 10.6 to 34.4 | 10.0 under | 12 to 43 | 1 | 1.32 to 1.84 | 1.60 inside | 0.90 to 7.88 | 234 to 295 | 180 under | 140 to 360 |
| other_fuel | 3 of 4 | 1.46 to 19.2 | - | 2 to 5 | - | 1.27 to 2.67 | - | 1.10 to 4.10 | 223 to 300 | - | 220 to 300 |
| other_interior | 4 of 4 | 8.06 to 23.2 | - | 36 to 65 | - | 1.63 to 1.85 | - | 0.57 to 6.19 | 270 to 395 | - | 140 to 500 |
| other_powertrain | 4 of 4 | 20.3 to 39.4 | 2.40 under | 32 to 44 | 1 | 1.53 to 2.87 | 1.00 under | 0.55 to 7.25 | 266 to 372 | 180 under | 140 to 675 |
| other_seats | 4 of 4 | 23.4 to 62.4 | - | 37 to 177 | - | 1.46 to 2.00 | - | 0.75 to 7.75 | 271 to 496 | - | 210 to 800 |
| other_steering | 4 of 4 | 6.48 to 25.5 | 1.16 under | 3 to 28 | 1 | 2.65 to 4.21 | 1.60 under | 1.00 to 6.00 | 270 to 389 | 180 under | 250 to 450 |
| other_subframe_rear | 3 of 4 | 6.89 to 15.5 | 14.8 inside | 6 to 15 | 1 | 1.43 to 2.31 | 4.00 over | 1.13 to 4.00 | 320 to 360 | 340 inside | 300 to 410 |
| other_suspension | 4 of 4 | 33.3 to 49.1 | - | 58 to 114 | - | 2.54 to 3.25 | - | 1.00 to 8.94 | 316 to 550 | - | 250 to 1300 |
| other_test_equipment | 1 of 4 | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - | - | - | - | - |
| other_unnamed | 4 of 4 | 1.25 to 6.88 | - | 5 to 23 | - | 0.98 to 1.61 | - | 0.59 to 5.00 | 269 to 298 | - | 140 to 450 |
| other_wheels_brakes | 4 of 4 | 65.1 to 93.3 | - | 21 to 37 | - | 2.73 to 3.36 | - | 1.00 to 8.94 | 270 to 362 | - | 210 to 450 |

## Extent (layout fractions; the range of each bound across the cars, then our sedan's)

| part | z front | sedan | z rear | sedan | h low | sedan | h high | sedan | h low m | sedan | h high m | sedan | x in | sedan | x out | sedan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bumper_beam_front | 0.29 to 0.35 | 0.30 | 0.23 to 0.29 | 0.27 | 0.22 to 0.28 | 0.27 | 0.35 to 0.42 | 0.35 | 0.33 to 0.48 | 0.40 | 0.53 to 0.62 | 0.51 | 0.00 to 0.00 | 0.00 | 0.64 to 0.72 | 0.69 |
| crash_box | 0.23 to 0.28 | 0.28 | 0.17 to 0.20 | 0.21 | 0.13 to 0.28 | 0.27 | 0.32 to 0.39 | 0.34 | 0.23 to 0.41 | 0.39 | 0.46 to 0.67 | 0.49 | 0.20 to 0.59 | 0.42 | 0.60 to 0.64 | 0.49 |
| front_rail | 0.17 to 0.30 | 0.21 | -0.24 to -0.06 | 0.01 | 0.12 to 0.21 | 0.27 | 0.40 to 0.55 | 0.34 | 0.18 to 0.30 | 0.39 | 0.61 to 0.80 | 0.49 | 0.20 to 0.44 | 0.42 | 0.61 to 0.83 | 0.49 |
| rail_root_torque_box | -0.05 to 0.03 | 0.02 | -0.46 to -0.37 | -0.27 | 0.10 to 0.14 | 0.14 | 0.28 to 0.41 | 0.34 | 0.15 to 0.25 | 0.20 | 0.41 to 0.70 | 0.49 | 0.10 to 0.34 | 0.41 | 0.77 to 0.81 | 0.79 |
| upper_rail | 0.13 to 0.22 | 0.19 | -0.15 to -0.11 | -0.16 | 0.30 to 0.44 | 0.49 | 0.60 to 0.66 | 0.58 | 0.43 to 0.70 | 0.71 | 0.88 to 1.06 | 0.84 | 0.53 to 0.73 | 0.65 | 0.88 to 0.91 | 0.81 |
| radiator_support | 0.23 to 0.31 | 0.21 | 0.17 to 0.22 | 0.19 | 0.12 to 0.16 | 0.24 | 0.49 to 0.56 | 0.54 | 0.21 to 0.24 | 0.34 | 0.72 to 0.91 | 0.78 | 0.00 to 0.00 | 0.00 | 0.53 to 0.65 | 0.70 |
| front_wheel_house | 0.13 to 0.21 | 0.19 | -0.13 to 0.03 | -0.11 | 0.35 to 0.37 | 0.34 | 0.49 to 0.59 | 0.50 | 0.51 to 0.65 | 0.50 | 0.84 to 0.87 | 0.73 | 0.52 to 0.55 | 0.50 | 0.78 to 0.88 | 0.56 |
| strut_tower | 0.04 to 0.14 | 0.01 | -0.12 to -0.07 | -0.06 | 0.26 to 0.39 | 0.51 | 0.56 to 0.62 | 0.56 | 0.38 to 0.65 | 0.73 | 0.86 to 0.96 | 0.82 | 0.48 to 0.53 | 0.52 | 0.79 to 0.91 | 0.71 |
| cowl | -0.03 to 0.03 | -0.16 | -0.18 to -0.10 | -0.25 | 0.41 to 0.51 | 0.54 | 0.64 to 0.69 | 0.69 | 0.59 to 0.85 | 0.78 | 0.94 to 1.14 | 1.00 | 0.00 to 0.00 | 0.00 | 0.78 to 0.84 | 0.72 |
| firewall | -0.08 to -0.06 | -0.16 | -0.25 to -0.15 | -0.20 | 0.14 to 0.19 | 0.15 | 0.55 to 0.62 | 0.54 | 0.20 to 0.33 | 0.22 | 0.82 to 0.96 | 0.78 | 0.00 to 0.00 | 0.00 | 0.79 to 0.83 | 0.72 |
| subframe_front | 0.01 to 0.24 | 0.09 | -0.21 to -0.13 | -0.09 | 0.10 to 0.12 | 0.15 | 0.21 to 0.24 | 0.19 | 0.14 to 0.21 | 0.23 | 0.30 to 0.37 | 0.28 | 0.00 to 0.00 | 0.00 | 0.54 to 0.65 | 0.41 |
| sill | -0.21 to -0.14 | -0.16 | -0.88 to -0.79 | -0.85 | 0.12 to 0.16 | 0.13 | 0.33 to 0.90 | 0.26 | 0.17 to 0.27 | 0.19 | 0.47 to 1.32 | 0.37 | 0.64 to 0.73 | 0.73 | 0.88 to 0.94 | 0.93 |
| floor_pan | -0.23 to -0.10 | -0.19 | -0.69 to -0.65 | -0.86 | 0.11 to 0.16 | 0.13 | 0.21 to 0.24 | 0.69 | 0.16 to 0.28 | 0.19 | 0.34 to 0.36 | 1.00 | 0.00 to 0.17 | 0.00 | 0.73 to 0.77 | 0.95 |
| tunnel | -0.17 to -0.08 | -0.20 | -0.71 to -0.68 | -0.85 | 0.11 to 0.15 | 0.15 | 0.26 to 0.39 | 0.27 | 0.16 to 0.27 | 0.22 | 0.37 to 0.61 | 0.39 | 0.00 to 0.00 | 0.00 | 0.27 to 0.31 | 0.12 |
| floor_cross_member | -0.37 to -0.12 | -0.20 | -0.87 to -0.71 | -0.82 | 0.10 to 0.15 | 0.15 | 0.21 to 0.31 | 0.20 | 0.15 to 0.26 | 0.22 | 0.31 to 0.45 | 0.28 | 0.00 to 0.12 | 0.13 | 0.76 to 0.82 | 0.72 |
| heel_kick | -0.71 to -0.67 | -0.82 | -0.85 to -0.73 | -0.85 | 0.14 to 0.17 | 0.15 | 0.28 to 0.34 | 0.27 | 0.20 to 0.30 | 0.22 | 0.41 to 0.59 | 0.39 | 0.00 to 0.00 | 0.00 | 0.55 to 0.79 | 0.73 |
| hinge_pillar | -0.12 to -0.01 | -0.16 | -0.34 to -0.27 | -0.19 | 0.12 to 0.21 | 0.13 | 0.62 to 0.75 | 0.60 | 0.18 to 0.36 | 0.19 | 0.91 to 1.29 | 0.87 | 0.69 to 0.77 | 0.73 | 0.88 to 0.91 | 0.93 |
| a_pillar | -0.15 to -0.07 | -0.16 | -0.55 to -0.31 | -0.56 | 0.40 to 0.59 | 0.51 | 0.87 to 0.95 | 0.97 | 0.59 to 1.02 | 0.74 | 1.28 to 1.63 | 1.41 | 0.36 to 0.65 | 0.00 | 0.81 to 0.89 | 0.85 |
| b_pillar | -0.49 to -0.45 | -0.43 | -0.66 to -0.64 | -0.71 | 0.13 to 0.17 | 0.13 | 0.91 to 0.99 | 0.96 | 0.20 to 0.30 | 0.19 | 1.34 to 1.61 | 1.39 | 0.00 to 0.60 | 0.53 | 0.89 to 0.91 | 0.95 |
| roof_rail | -0.39 to -0.27 | -0.55 | -0.96 to -0.84 | -0.72 | 0.81 to 0.84 | 0.76 | 0.96 to 0.97 | 0.97 | 1.18 to 1.45 | 1.10 | 1.41 to 1.67 | 1.41 | 0.38 to 0.44 | 0.31 | 0.71 to 0.72 | 0.72 |
| header_front | -0.37 to -0.34 | -0.53 | -0.46 to -0.40 | -0.62 | 0.88 to 0.92 | 0.95 | 0.93 to 0.97 | 0.98 | 1.32 to 1.53 | 1.38 | 1.38 to 1.60 | 1.42 | 0.00 to 0.00 | 0.00 | 0.42 to 0.49 | 0.36 |
| header_rear | -1.07 to -0.85 | -0.76 | -1.15 to -0.92 | -0.85 | 0.89 to 0.94 | 0.94 | 0.95 to 0.99 | 0.97 | 1.31 to 1.60 | 1.36 | 1.39 to 1.70 | 1.41 | 0.00 to 0.00 | 0.00 | 0.46 to 0.57 | 0.36 |
| roof_bow | -0.70 to -0.47 | -0.62 | -1.02 to -0.82 | -0.77 | 0.93 to 0.96 | 0.96 | 0.99 to 1.00 | 0.98 | 1.40 to 1.60 | 1.39 | 1.44 to 1.72 | 1.42 | 0.00 to 0.00 | 0.00 | 0.57 to 0.61 | 0.46 |
| roof_panel | -0.37 to -0.34 | -0.44 | -1.15 to -0.92 | -0.91 | 0.88 to 0.92 | 0.90 | 1.00 to 1.00 | 1.00 | 1.30 to 1.51 | 1.30 | 1.45 to 1.73 | 1.45 | 0.00 to 0.00 | 0.00 | 0.62 to 0.66 | 0.72 |
| body_side_outer | -0.12 to -0.07 | -0.70 | -1.32 to -1.30 | -1.38 | 0.12 to 0.16 | 0.14 | 0.96 to 0.99 | 0.81 | 0.17 to 0.27 | 0.20 | 1.42 to 1.68 | 1.17 | 0.00 to 0.55 | 0.00 | 0.99 to 1.00 | 1.00 |
| c_pillar | -0.93 to -0.81 | -0.71 | -1.30 to -1.08 | -1.12 | 0.39 to 0.54 | 0.69 | 0.87 to 0.97 | 0.96 | 0.68 to 0.79 | 0.99 | 1.28 to 1.67 | 1.40 | 0.35 to 0.61 | 0.34 | 0.83 to 0.98 | 0.88 |
| quarter_inner | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - | fewer than 3 cars | - |
| rear_wheel_house | -0.80 to -0.76 | -0.97 | -1.22 to -1.15 | -1.03 | 0.13 to 0.20 | 0.51 | 0.67 to 0.96 | 0.56 | 0.19 to 0.34 | 0.73 | 0.97 to 1.41 | 0.81 | 0.45 to 0.60 | 0.55 | 0.98 to 1.00 | 0.75 |
| rear_floor | -0.72 to -0.64 | -0.85 | -1.34 to -1.27 | -1.35 | 0.12 to 0.27 | 0.17 | 0.34 to 0.39 | 0.32 | 0.18 to 0.46 | 0.24 | 0.49 to 0.67 | 0.47 | 0.00 to 0.00 | 0.00 | 0.78 to 0.84 | 0.56 |
| rear_rail | -0.76 to -0.69 | -0.86 | -1.34 to -1.25 | -1.32 | 0.15 to 0.23 | 0.17 | 0.33 to 0.45 | 0.31 | 0.22 to 0.38 | 0.24 | 0.48 to 0.78 | 0.45 | 0.00 to 0.47 | 0.49 | 0.76 to 0.80 | 0.55 |
| rear_cross_member | -0.93 to -0.86 | - | -0.98 to -0.96 | - | 0.28 to 0.30 | - | 0.32 to 0.39 | - | 0.40 to 0.53 | - | 0.47 to 0.67 | - | 0.00 to 0.00 | - | 0.59 to 0.63 | - |
| rear_bulkhead | fewer than 3 cars | -0.99 | fewer than 3 cars | -1.03 | fewer than 3 cars | 0.33 | fewer than 3 cars | 0.70 | fewer than 3 cars | 0.47 | fewer than 3 cars | 1.02 | fewer than 3 cars | 0.00 | fewer than 3 cars | 0.53 |
| parcel_shelf | -0.98 to -0.90 | -1.03 | -1.22 to -1.21 | -1.10 | 0.34 to 0.47 | 0.70 | 0.73 to 0.76 | 0.75 | 0.49 to 0.68 | 1.02 | 1.07 to 1.11 | 1.09 | 0.00 to 0.00 | 0.00 | 0.78 to 0.80 | 0.71 |
| rear_panel | -1.26 to -1.18 | -1.35 | -1.39 to -1.31 | -1.36 | 0.17 to 0.29 | 0.33 | 0.66 to 0.78 | 0.55 | 0.25 to 0.51 | 0.47 | 0.96 to 1.35 | 0.80 | 0.00 to 0.00 | 0.00 | 0.84 to 0.89 | 0.60 |
| bumper_beam_rear | -1.32 to -1.10 | -1.32 | -1.40 to -1.34 | -1.35 | 0.24 to 0.31 | 0.25 | 0.35 to 0.44 | 0.32 | 0.35 to 0.53 | 0.37 | 0.50 to 0.77 | 0.46 | 0.00 to 0.47 | 0.00 | 0.59 to 0.96 | 0.69 |
| door_front_outer | -0.17 to -0.15 | -0.17 | -0.61 to -0.58 | -0.59 | 0.18 to 0.21 | 0.17 | 0.63 to 0.95 | 0.94 | 0.26 to 0.37 | 0.24 | 0.93 to 1.59 | 1.36 | 0.66 to 0.87 | 0.59 | 1.00 to 1.00 | 0.99 |
| door_front_inner | -0.17 to -0.15 | - | -0.61 to -0.59 | - | 0.18 to 0.21 | - | 0.92 to 0.95 | - | 0.26 to 0.37 | - | 1.36 to 1.59 | - | 0.63 to 0.65 | - | 1.00 to 1.00 | - |
| door_front_beam | -0.20 to -0.16 | -0.19 | -0.56 to -0.55 | -0.58 | 0.24 to 0.30 | 0.43 | 0.34 to 0.64 | 0.52 | 0.35 to 0.51 | 0.63 | 0.50 to 1.08 | 0.76 | 0.80 to 0.91 | 0.60 | 0.97 to 0.99 | 0.64 |
| door_rear_outer | -0.57 to -0.56 | -0.56 | -0.99 to -0.94 | -0.95 | 0.18 to 0.23 | 0.17 | 0.67 to 0.95 | 0.95 | 0.26 to 0.40 | 0.25 | 0.98 to 1.58 | 1.38 | 0.66 to 0.86 | 0.59 | 1.00 to 1.00 | 1.00 |
| door_rear_inner | -0.58 to -0.56 | - | -0.99 to -0.94 | - | 0.18 to 0.23 | - | 0.92 to 0.95 | - | 0.26 to 0.40 | - | 1.36 to 1.60 | - | 0.63 to 0.65 | - | 0.99 to 1.00 | - |
| door_rear_beam | -0.61 to -0.58 | -0.57 | -0.91 to -0.85 | -0.93 | 0.26 to 0.34 | 0.44 | 0.35 to 0.90 | 0.53 | 0.38 to 0.58 | 0.64 | 0.51 to 1.32 | 0.77 | 0.67 to 0.95 | 0.60 | 0.98 to 1.00 | 0.64 |
| hood_outer | 0.25 to 0.33 | 0.31 | -0.12 to -0.07 | -0.19 | 0.44 to 0.55 | 0.54 | 0.66 to 0.70 | 0.67 | 0.65 to 0.91 | 0.79 | 0.96 to 1.14 | 0.98 | 0.00 to 0.00 | 0.00 | 0.82 to 0.91 | 0.84 |
| hood_inner | 0.25 to 0.33 | - | -0.12 to -0.07 | - | 0.44 to 0.54 | - | 0.65 to 0.70 | - | 0.66 to 0.80 | - | 0.96 to 1.14 | - | 0.00 to 0.00 | - | 0.83 to 0.88 | - |
| trunk_outer | -1.15 to -1.03 | -1.10 | -1.39 to -1.33 | -1.37 | 0.26 to 0.46 | 0.67 | 0.73 to 0.99 | 0.75 | 0.38 to 0.72 | 0.97 | 1.08 to 1.70 | 1.08 | 0.00 to 0.00 | 0.00 | 0.72 to 0.75 | 0.87 |
| trunk_inner | -1.17 to -1.07 | - | -1.39 to -1.17 | - | 0.37 to 0.47 | - | 0.38 to 0.75 | - | 0.63 to 0.68 | - | 0.66 to 1.10 | - | 0.00 to 0.45 | - | 0.58 to 0.74 | - |
| fender | 0.13 to 0.26 | 0.29 | -0.20 to -0.17 | -0.19 | 0.12 to 0.18 | 0.14 | 0.63 to 0.71 | 0.65 | 0.17 to 0.31 | 0.21 | 0.93 to 1.20 | 0.94 | 0.00 to 0.74 | 0.70 | 0.98 to 1.00 | 1.00 |

## Sections of the long members

One side's sheets of the member, cut at its middle across its long axis (a member across the car: a
quarter of its span off the centre). w and h are the cut's outer size: across z, w is lateral and h
vertical; across x (a member across the car), w is vertical and h along the car; across y (pillars, a level cut, so a leaning pillar reads
larger than its true section), w is lateral and h along the car. "With body side" adds the one-piece
body side's sheet inside the section's box (the references' sills, pillars and roof rails are closed by it).

| member | w m | sedan | h m | sedan | wall m | sedan | area cm2 | sedan | area x flow kN | sedan | with body side cm2 | sedan | with body side kN | sedan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bumper_beam_front | 0.12 to 0.16 | 0.11 | 0.02 to 0.07 | 0.05 | 0.19 to 0.52 | 0.32 | 2.84 to 6.29 | 7.71 over | 309 to 736 | 378 inside | - | - | - | - |
| crash_box | 0.01 to 0.08 | 0.07 | 0.04 to 0.10 | 0.11 | 0.04 to 0.35 | 0.36 | 0.95 to 5.88 | 5.40 inside | 47.4 to 300 | 213 inside | - | - | - | - |
| front_rail | 0.05 to 0.08 | 0.07 | 0.14 to 0.17 | 0.11 | 0.41 to 0.52 | 0.36 | 8.14 to 9.73 | 6.48 under | 400 to 512 | 256 under | - | - | - | - |
| rail_root_torque_box | 0.06 to 0.42 | 0.09 | 0.08 to 0.23 | 0.14 | 0.44 to 0.89 | 0.71 | 9.09 to 14.7 | 17.9 over | 401 to 888 | 706 inside | - | - | - | - |
| upper_rail | 0.02 to 0.11 | 0.04 | 0.07 to 0.16 | 0.06 | 0.13 to 0.45 | 0.20 | 1.66 to 5.59 | 3.01 inside | 55.6 to 279 | 119 inside | - | - | - | - |
| radiator_support | 0.07 to 0.33 | 0.18 | 0.02 to 0.13 | 0.06 | 0.09 to 0.97 | 0.47 | 1.46 to 9.30 | 4.75 inside | 32.5 to 328 | 114 inside | - | - | - | - |
| cowl | 0.06 to 0.15 | 0.10 | 0.06 to 0.17 | 0.15 | 0.18 to 0.48 | 0.50 | 1.79 to 4.79 | 4.50 inside | 51.8 to 157 | 108 inside | - | - | - | - |
| sill | 0.07 to 0.12 | 0.18 | 0.13 to 0.16 | 0.18 | 0.23 to 0.68 | 0.90 | 3.29 to 10.8 | 12.6 over | 120 to 722 | 498 inside | 4.78 to 12.1 | 12.6 | 159 to 764 | 498 |
| tunnel | 0.23 to 0.47 | 0.22 | 0.06 to 0.17 | 0.16 | 0.31 to 1.24 | 1.05 | 4.84 to 15.8 | 10.5 inside | 242 to 809 | 414 inside | - | - | - | - |
| floor_cross_member (across x) | 0.05 to 0.10 | 0.06 | 0.10 to 0.16 | 0.09 | 0.24 to 0.30 | 0.39 | 2.83 to 4.90 | 4.66 inside | 103 to 245 | 184 inside | - | - | - | - |
| floor_cross_member (across z) | 0.07 to 0.11 | 0.10 | 0.03 to 0.18 | 0.05 | 0.13 to 0.29 | 0.35 | 2.04 to 4.67 | 5.93 over | 102 to 404 | 234 inside | - | - | - | - |
| heel_kick | 0.08 to 0.17 | 0.16 | 0.06 to 0.14 | 0.09 | 0.18 to 0.41 | 0.50 | 2.12 to 5.63 | 5.97 over | 80.0 to 231 | 236 over | - | - | - | - |
| hinge_pillar | 0.08 to 0.11 | 0.19 | 0.16 to 0.22 | 0.09 | 0.37 to 0.99 | 0.55 | 4.28 to 12.9 | 8.81 inside | 198 to 770 | 432 inside | 6.54 to 16.0 | 8.81 | 262 to 872 | 432 |
| a_pillar | 0.04 to 0.06 | 0.09 | 0.10 to 0.20 | 0.19 | 0.15 to 0.66 | 0.74 | 2.71 to 9.86 | 11.8 over | 102 to 569 | 580 over | 3.33 to 12.2 | 11.8 | 118 to 648 | 580 |
| b_pillar | 0.07 to 0.30 | 0.07 | 0.13 to 0.18 | 0.15 | 0.46 to 1.01 | 0.68 | 5.18 to 16.0 | 10.9 inside | 192 to 932 | 1307 over | 7.38 to 17.5 | 10.9 | 249 to 1005 | 1307 |
| roof_rail | 0.06 to 0.14 | 0.34 | 0.07 to 0.13 | 0.04 | 0.20 to 0.40 | 0.38 | 3.22 to 4.64 | 4.60 inside | 168 to 214 | 225 over | 4.57 to 6.42 | 4.60 | 206 to 262 | 225 |
| header_front | 0.05 to 0.06 | 0.03 | 0.11 to 0.13 | 0.24 | 0.14 to 0.16 | 0.30 | 1.26 to 2.27 | 3.01 over | 51.8 to 123 | 148 over | - | - | - | - |
| header_rear | 0.04 to 0.08 | 0.04 | 0.10 to 0.22 | 0.25 | 0.12 to 0.32 | 0.30 | 0.74 to 2.40 | 3.02 over | 22.3 to 137 | 148 over | - | - | - | - |
| roof_bow | 0.01 to 0.02 | 0.01 | 0.04 to 0.14 | 0.39 | 0.06 to 0.33 | 0.39 | 0.32 to 3.46 | 3.55 over | 10.8 to 173 | 174 over | - | - | - | - |
| c_pillar | 0.03 to 0.07 | 0.10 | 0.31 to 0.66 | 0.17 | 0.35 to 0.80 | 0.53 | 2.78 to 5.22 | 6.38 over | 78.3 to 183 | 313 over | 3.49 to 6.46 | 6.38 | 98.0 to 224 | 313 |
| rear_rail | 0.10 to 0.43 | 0.06 | 0.05 to 0.12 | 0.09 | 0.30 to 0.61 | 0.30 | 5.20 to 10.5 | 4.80 under | 221 to 523 | 190 under | - | - | - | - |
| rear_cross_member | 0.03 to 0.07 | - | 0.10 to 0.14 | - | 0.14 to 0.23 | - | 1.79 to 4.01 | - | 81.7 to 200 | - | - | - | - | - |
| bumper_beam_rear | 0.14 to 0.17 | 0.09 | 0.05 to 0.11 | 0.05 | 0.23 to 0.51 | 0.28 | 2.62 to 6.80 | 5.81 inside | 178 to 682 | 284 inside | - | - | - | - |
| door_front_beam | 0.03 to 0.05 | 0.03 | 0.03 to 0.08 | 0.03 | 0.09 to 0.15 | 0.10 | 2.26 to 2.53 | 1.96 under | 255 to 334 | 236 under | - | - | - | - |
| door_rear_beam | 0.02 to 0.04 | 0.03 | 0.03 to 0.07 | 0.03 | 0.08 to 0.13 | 0.10 | 1.38 to 2.22 | 1.96 inside | 147 to 281 | 236 inside | - | - | - | - |

## Fastening between parts

Connections between two catalog parts in at least three reference cars: fasteners (spot welds, weld
beams, rigid links, tied nodes; both sides together), a side, the spacing along the seam (median
distance between neighbouring welds; an estimate where a seam has more than 16), and merged mesh
nodes (sheets modelled as one mesh). Our sedan's count beside it.

| pair | cars | fasteners | sedan | a side | sedan | spacing mm | merged nodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| subframe_front to subframe_front | 4 of 4 | 142 to 1676 | - | 64 to 798 | - | 6.10 to 16.4 | 0 to 646 |
| sill to sill | 4 of 4 | 64 to 362 | - | 32 to 181 | - | 29.6 to 32.6 | 0 to 0 |
| door_front_inner to door_front_inner | 4 of 4 | 172 to 369 | - | 86 to 184 | - | 6.90 to 71.7 | 0 to 170 |
| front_rail to front_rail | 4 of 4 | 136 to 288 | - | 68 to 144 | - | 6.60 to 36.2 | 0 to 166 |
| door_rear_inner to door_rear_inner | 4 of 4 | 108 to 338 | - | 54 to 169 | - | 11.0 to 55.6 | 0 to 442 |
| crash_box to crash_box | 2 of 4 | fewer than 3 cars | 20 | - | 20 | - | - |
| b_pillar to body_side_outer | 4 of 4 | 178 to 268 | - | 89 to 134 | - | 21.3 to 58.3 | 0 to 0 |
| body_side_outer to sill | 4 of 4 | 141 to 244 | - | 70 to 122 | - | 22.3 to 43.5 | 0 to 0 |
| b_pillar to b_pillar | 4 of 4 | 161 to 218 | - | 80 to 109 | - | 22.7 to 41.0 | 0 to 138 |
| rail_root_torque_box to rail_root_torque_box | 4 of 4 | 64 to 233 | - | 32 to 116 | - | 24.1 to 32.1 | 0 to 0 |
| hinge_pillar to hinge_pillar | 4 of 4 | 23 to 185 | - | 12 to 92 | - | 24.6 to 55.8 | 0 to 0 |
| rear_floor to rear_rail | 4 of 4 | 97 to 169 | - | 48 to 84 | - | 24.2 to 55.1 | 0 to 0 |
| rear_rail to rear_rail | 4 of 4 | 84 to 478 | - | 42 to 239 | - | 13.4 to 69.2 | 0 to 0 |
| parcel_shelf to parcel_shelf | 3 of 4 | 83 to 161 | - | 39 to 76 | - | 38.8 to 48.5 | 0 to 10 |
| body_side_outer to hinge_pillar | 4 of 4 | 80 to 184 | - | 40 to 92 | - | 28.9 to 53.0 | 0 to 0 |
| floor_pan to rail_root_torque_box | 4 of 4 | 17 to 161 | - | 8 to 80 | - | 19.1 to 52.4 | 0 to 115 |
| floor_cross_member to floor_pan | 4 of 4 | 89 to 175 | - | 44 to 88 | - | 31.6 to 43.8 | 0 to 0 |
| body_side_outer to roof_rail | 4 of 4 | 113 to 146 | - | 56 to 73 | - | 29.1 to 47.5 | 0 to 0 |
| radiator_support to radiator_support | 4 of 4 | 23 to 120 | - | 12 to 53 | - | 10.3 to 44.6 | 0 to 12 |
| cowl to cowl | 4 of 4 | 33 to 137 | - | 16 to 60 | - | 44.4 to 53.4 | 0 to 0 |
| firewall to rail_root_torque_box | 4 of 4 | 20 to 130 | - | 10 to 65 | - | 19.0 to 37.8 | 0 to 0 |
| a_pillar to body_side_outer | 4 of 4 | 73 to 99 | - | 36 to 50 | - | 39.0 to 42.3 | 0 to 0 |
| firewall to firewall | 4 of 4 | 29 to 163 | - | 13 to 82 | - | 29.4 to 66.3 | 0 to 0 |
| rear_wheel_house to rear_wheel_house | 4 of 4 | 72 to 178 | - | 36 to 89 | - | 35.7 to 52.2 | 0 to 0 |
| door_rear_inner to door_rear_outer | 4 of 4 | 30 to 174 | - | 15 to 87 | - | 20.4 to 94.7 | 0 to 630 |
| floor_pan to tunnel | 3 of 4 | 64 to 99 | - | 32 to 50 | - | 25.7 to 44.7 | 0 to 0 |
| strut_tower to strut_tower | 4 of 4 | 27 to 95 | - | 14 to 48 | - | 20.3 to 37.9 | 0 to 0 |
| c_pillar to rear_wheel_house | 4 of 4 | 31 to 72 | - | 16 to 36 | - | 35.3 to 46.0 | 0 to 0 |
| body_side_outer to c_pillar | 4 of 4 | 30 to 104 | - | 15 to 52 | - | 23.7 to 58.2 | 0 to 0 |
| b_pillar to sill | 4 of 4 | 25 to 78 | - | 12 to 39 | - | 28.9 to 56.7 | 0 to 0 |
| body_side_outer to rear_wheel_house | 4 of 4 | 31 to 212 | - | 16 to 106 | - | 24.7 to 43.6 | 0 to 226 |
| front_rail to rail_root_torque_box | 4 of 4 | 9 to 90 | - | 4 to 45 | - | 18.8 to 30.9 | 0 to 127 |
| floor_cross_member to sill | 4 of 4 | 11 to 87 | - | 6 to 44 | - | 23.5 to 38.2 | 0 to 0 |
| parcel_shelf to rear_wheel_house | 3 of 4 | 17 to 130 | - | 8 to 65 | - | 34.9 to 83.6 | 0 to 0 |
| roof_rail to roof_rail | 4 of 4 | 39 to 74 | - | 20 to 37 | - | 37.0 to 71.9 | 0 to 0 |
| floor_cross_member to floor_cross_member | 4 of 4 | 9 to 174 | - | 4 to 87 | - | 22.1 to 42.8 | 0 to 0 |
| tunnel to tunnel | 3 of 4 | 18 to 105 | - | 6 to 35 | - | 18.5 to 65.9 | 0 to 0 |
| rear_panel to rear_panel | 4 of 4 | 50 to 94 | - | 24 to 46 | - | 35.5 to 59.7 | 0 to 0 |
| heel_kick to rear_floor | 4 of 4 | 27 to 58 | - | 12 to 28 | - | 41.0 to 82.4 | 0 to 0 |
| upper_rail to upper_rail | 3 of 4 | 26 to 61 | - | 13 to 30 | - | 25.8 to 36.1 | 0 to 0 |
| door_rear_beam to door_rear_beam | 3 of 4 | 28 to 55 | - | 14 to 28 | - | 7.30 to 8.20 | 0 to 0 |
| a_pillar to a_pillar | 4 of 4 | 25 to 101 | - | 12 to 50 | - | 32.3 to 43.8 | 0 to 0 |
| door_front_beam to door_front_beam | 3 of 4 | 8 to 68 | - | 4 to 34 | - | 7.70 to 8.00 | 0 to 0 |
| hinge_pillar to sill | 4 of 4 | 17 to 68 | - | 8 to 34 | - | 24.2 to 52.2 | 0 to 0 |
| a_pillar to roof_rail | 4 of 4 | 7 to 80 | - | 4 to 40 | - | 27.8 to 54.3 | 0 to 0 |
| body_side_outer to roof_panel | 4 of 4 | 31 to 52 | - | 16 to 26 | - | 20.4 to 65.3 | 0 to 0 |
| rear_cross_member to rear_rail | 3 of 4 | 13 to 43 | - | 6 to 22 | - | 23.0 to 35.6 | 0 to 0 |
| strut_tower to upper_rail | 4 of 4 | 24 to 62 | - | 12 to 31 | - | 24.3 to 37.9 | 0 to 0 |
| roof_panel to roof_rail | 4 of 4 | 14 to 52 | - | 7 to 26 | - | 37.8 to 70.4 | 0 to 0 |
| firewall to floor_pan | 3 of 4 | 25 to 48 | - | 12 to 23 | - | 32.1 to 36.5 | 0 to 0 |
| floor_pan to sill | 4 of 4 | 28 to 44 | - | 14 to 22 | - | 31.3 to 55.1 | 0 to 0 |
| door_front_inner to door_front_outer | 4 of 4 | 29 to 203 | - | 14 to 102 | - | 6.70 to 48.8 | 0 to 960 |
| door_rear_beam to door_rear_inner | 4 of 4 | 16 to 40 | - | 8 to 20 | - | 24.7 to 30.2 | 0 to 0 |
| door_front_beam to door_front_inner | 4 of 4 | 16 to 46 | - | 8 to 23 | - | 7.50 to 25.6 | 0 to 0 |
| cowl to firewall | 4 of 4 | 19 to 39 | - | 9 to 19 | - | 30.4 to 53.5 | 0 to 0 |
| rear_rail to rear_wheel_house | 4 of 4 | 23 to 51 | - | 12 to 26 | - | 28.4 to 50.3 | 0 to 0 |
| rear_floor to rear_floor | 3 of 4 | 28 to 111 | - | 12 to 48 | - | 27.4 to 43.3 | 0 to 0 |
| firewall to hinge_pillar | 4 of 4 | 9 to 41 | - | 4 to 20 | - | 27.2 to 51.0 | 0 to 0 |
| a_pillar to hinge_pillar | 4 of 4 | 25 to 68 | - | 12 to 34 | - | 25.6 to 42.6 | 0 to 0 |
| rear_cross_member to rear_floor | 3 of 4 | 36 to 96 | - | 15 to 44 | - | 15.7 to 104 | 0 to 0 |
| rear_floor to rear_wheel_house | 4 of 4 | 4 to 53 | - | 2 to 26 | - | 28.5 to 32.5 | 0 to 0 |
| floor_pan to rear_floor | 3 of 4 | 21 to 59 | - | 10 to 26 | - | 18.7 to 33.8 | 0 to 0 |
| body_side_outer to rear_panel | 4 of 4 | 20 to 35 | - | 10 to 18 | - | 7.80 to 50.3 | 0 to 0 |
| rear_floor to rear_panel | 4 of 4 | 13 to 32 | - | 6 to 14 | - | 35.5 to 56.7 | 0 to 0 |
| rear_wheel_house to sill | 4 of 4 | 5 to 34 | - | 2 to 17 | - | 29.5 to 45.7 | 0 to 0 |
| front_rail to strut_tower | 4 of 4 | 15 to 45 | - | 8 to 22 | - | 21.6 to 42.7 | 0 to 0 |
| firewall to strut_tower | 3 of 4 | 22 to 29 | - | 11 to 14 | - | 28.8 to 34.4 | 0 to 0 |
| bumper_beam_rear to bumper_beam_rear | 4 of 4 | 7 to 276 | - | 4 to 123 | - | 4.10 to 11.3 | 0 to 56 |
| floor_cross_member to rear_floor | 3 of 4 | 14 to 82 | - | 7 to 41 | - | 22.2 to 36.7 | 0 to 0 |
| front_rail to radiator_support | 4 of 4 | 1 to 28 | - | 0 to 14 | - | 19.1 to 43.0 | 0 to 0 |
| b_pillar to roof_rail | 4 of 4 | 12 to 47 | - | 6 to 24 | - | 25.3 to 45.7 | 0 to 0 |
| front_wheel_house to strut_tower | 3 of 4 | 16 to 65 | - | 8 to 32 | - | 29.6 to 37.4 | 0 to 0 |
| rail_root_torque_box to sill | 3 of 4 | 12 to 33 | - | 6 to 16 | - | 22.7 to 28.8 | 0 to 0 |
| c_pillar to c_pillar | 4 of 4 | 6 to 295 | - | 3 to 148 | - | 26.2 to 54.4 | 0 to 0 |
| rear_rail to sill | 3 of 4 | 14 to 28 | - | 7 to 14 | - | 20.7 to 56.9 | 0 to 0 |
| rear_floor to sill | 4 of 4 | 3 to 22 | - | 2 to 11 | - | 24.1 to 48.2 | 0 to 0 |
| heel_kick to heel_kick | 3 of 4 | 8 to 114 | - | 4 to 56 | - | 33.6 to 51.6 | 0 to 0 |
| floor_cross_member to rail_root_torque_box | 4 of 4 | 12 to 58 | - | 6 to 29 | - | 25.9 to 31.8 | 0 to 0 |
| front_rail to front_wheel_house | 3 of 4 | 10 to 37 | - | 5 to 18 | - | 21.2 to 40.7 | 0 to 0 |
| firewall to tunnel | 3 of 4 | 6 to 22 | - | 6 to 8 | - | 34.2 to 73.9 | 0 to 0 |
| bumper_beam_rear to rear_panel | 4 of 4 | 8 to 27 | - | 4 to 10 | - | 33.4 to 53.0 | 0 to 0 |
| body_side_outer to parcel_shelf | 3 of 4 | 14 to 63 | - | 7 to 30 | - | 35.1 to 37.6 | 0 to 0 |
| floor_cross_member to tunnel | 3 of 4 | 9 to 27 | - | 4 to 14 | - | 23.3 to 26.4 | 0 to 0 |
| header_rear to roof_panel | 4 of 4 | 2 to 38 | - | 1 to 17 | - | 17.2 to 54.1 | 0 to 0 |
| crash_box to radiator_support | 2 of 4 | fewer than 3 cars | 80 | - | 30 | - | - |
| header_front to roof_panel | 4 of 4 | 10 to 24 | - | 4 to 10 | - | 24.0 to 79.6 | 0 to 0 |
| body_side_outer to rear_floor | 3 of 4 | 8 to 24 | - | 4 to 12 | - | 32.1 to 147 | 0 to 0 |
| body_side_outer to door_rear_inner | 4 of 4 | 2 to 18 | - | 1 to 9 | - | - | 0 to 0 |
| a_pillar to cowl | 3 of 4 | 4 to 23 | - | 2 to 12 | - | 16.3 to 29.9 | 0 to 0 |
| cowl to hinge_pillar | 3 of 4 | 1 to 25 | - | 0 to 12 | - | 25.4 to 36.5 | 0 to 0 |
| front_wheel_house to upper_rail | 3 of 4 | 1 to 115 | - | 0 to 58 | - | 37.8 to 43.5 | 0 to 0 |
| crash_box to front_rail | 3 of 4 | 2 to 25 | 40 | 1 to 12 | 40 | 25.7 to 26.5 | 0 to 0 |
| firewall to front_rail | 3 of 4 | 10 to 74 | - | 5 to 37 | - | 22.0 to 35.5 | 0 to 0 |
| body_side_outer to cowl | 3 of 4 | 4 to 13 | - | 2 to 6 | - | 13.2 to 44.9 | 0 to 0 |
| c_pillar to parcel_shelf | 3 of 4 | 11 to 23 | - | 6 to 12 | - | 18.1 to 48.5 | 0 to 0 |
| cowl to strut_tower | 4 of 4 | 1 to 15 | - | 0 to 8 | - | 26.9 to 26.9 | 0 to 0 |
| header_front to roof_rail | 3 of 4 | 1 to 11 | - | 0 to 6 | - | 29.7 to 35.6 | 0 to 0 |
| cowl to upper_rail | 4 of 4 | 3 to 11 | - | 2 to 6 | - | 6.40 to 37.2 | 0 to 0 |
| body_side_outer to door_front_inner | 4 of 4 | 2 to 14 | - | 1 to 7 | - | - | 0 to 0 |
| door_front_outer to door_front_outer | 3 of 4 | 0 to 65 | - | 0 to 32 | - | 23.8 to 37.7 | 0 to 216 |
| fender to upper_rail | 4 of 4 | 4 to 16 | - | 2 to 8 | - | 24.2 to 24.2 | 0 to 0 |
| rail_root_torque_box to subframe_front | 4 of 4 | 2 to 38 | - | 1 to 19 | - | 31.3 to 31.3 | 0 to 0 |
| c_pillar to roof_rail | 3 of 4 | 4 to 31 | - | 2 to 16 | - | 22.0 to 54.4 | 0 to 0 |
| body_side_outer to upper_rail | 3 of 4 | 8 to 17 | - | 4 to 8 | - | 28.1 to 142 | 0 to 0 |
| hinge_pillar to upper_rail | 3 of 4 | 6 to 40 | - | 3 to 20 | - | 25.0 to 55.0 | 0 to 0 |
| front_rail to subframe_front | 4 of 4 | 2 to 289 | - | 1 to 144 | - | 3.70 to 3.70 | 0 to 79 |
| roof_bow to roof_rail | 3 of 4 | 4 to 8 | - | 2 to 4 | - | - | 0 to 0 |
| fender to fender | 4 of 4 | 4 to 16 | - | 2 to 8 | - | 63.0 to 63.0 | 0 to 0 |
| bumper_beam_front to bumper_beam_front | 3 of 4 | 4 to 14 | - | 2 to 4 | - | 14.2 to 14.2 | 0 to 0 |
| body_side_outer to fender | 4 of 4 | 2 to 14 | - | 1 to 7 | - | - | 0 to 0 |
| heel_kick to rear_rail | 4 of 4 | 1 to 24 | - | 0 to 12 | - | 31.3 to 41.5 | 0 to 0 |
| bumper_beam_front to crash_box | 2 of 4 | fewer than 3 cars | 4 | - | 2 | - | - |
| c_pillar to roof_panel | 3 of 4 | 3 to 26 | - | 2 to 13 | - | 29.7 to 29.7 | 0 to 0 |
| hood_inner to hood_outer | 4 of 4 | 0 to 57 | - | 0 to 27 | - | 59.6 to 59.6 | 0 to 489 |
| firewall to sill | 3 of 4 | 4 to 9 | - | 2 to 4 | - | 43.7 to 43.7 | 0 to 0 |
| hood_inner to upper_rail | 3 of 4 | 4 to 6 | - | 2 to 3 | - | - | 0 to 0 |
| hood_inner to hood_inner | 3 of 4 | 2 to 70 | - | 2 to 31 | - | 43.7 to 43.7 | 0 to 0 |
| a_pillar to roof_panel | 3 of 4 | 3 to 14 | - | 2 to 7 | - | 27.1 to 27.1 | 0 to 0 |
| crash_box to subframe_front | 1 of 4 | fewer than 3 cars | 16 | - | 7 | - | - |
| hinge_pillar to rail_root_torque_box | 4 of 4 | 1 to 10 | - | 0 to 5 | - | 28.1 to 28.1 | 0 to 0 |
| parcel_shelf to trunk_inner | 3 of 4 | 2 to 8 | - | 1 to 4 | - | - | 0 to 0 |
| hood_inner to radiator_support | 3 of 4 | 1 to 2 | - | 1 to 1 | - | - | 0 to 0 |
| rear_panel to trunk_inner | 3 of 4 | 1 to 1 | - | 1 to 1 | - | - | 0 to 0 |
| trunk_inner to trunk_outer | 3 of 4 | 0 to 67 | - | 0 to 34 | - | 48.3 to 48.3 | 0 to 539 |

Our sedan's summary also joins 35 pairs that no reference fastens directly (1190 fasteners; the local table lists them).
