# Whole cars in the new crash solver (2026-12-28)

The Kit's midsize sedan (`kit_midsize`) in every standard crash test that needs no other vehicle, and
head-on against itself, in the [crash solver](../crash-solver.md). Its metal is cut into 25 cm cells and
stepped 16,000 times a second. It weighs what the tests' cars did, about 1,660 kg, with riders and
luggage. Nothing in the solver or the car was adjusted to any number on this page.

**In short**

- **The laws hold.** In 88 crashes of eleven kinds nothing passed through anything, the energy is
  accounted for to 0.07 % at the worst moment, and contact made 0.02 kJ at most. The same goes for 33 crashes of the finer
  car, to 0.10 %.
- **Half the numbers are near real cars.** Of the 26 that real tests have too, 13 are within 10 % and 16 within 15 %.
  The average distance is 16 %, and 17 % when the car is solved finer: some of what is right is so by luck
  ([Two errors, apart](#two-errors-apart)).
- **The 56 km/h wall was right by luck and is not any more.** The Kit's steering was a solid block 1.4 m long that propped
  the dash against the engine, and our coarser mesh hid it. The steering is a rack now, and both meshes give nearly the same
  crash. It is a little too long and too soft, because our front pushes too little when the engine has stopped
  ([Two errors, apart](#two-errors-apart)).
- **Windows break and metal tears** at the loads and stretches measured on real glass and steel. In slow crashes the default
  mesh tears more than it should, where it cannot be seen ([What breaks](#what-breaks)).
- **Dents from the side are 6 to 7 % too deep** at the hip and the door, 20 % at the window sill and 34 % at the sill.
- **A pole is too abrupt.** It slows the car nearly twice as hard as it should at its worst moment.
- **It is far too slow** for the goal, which is faster than real time with two to four cars
  ([Speed](#speed)).

## The tests

Ours is the mean of eight crashes and their scatter, the car a little askew in all but the first, as
no two real tests are alike. One crash can look right by luck. *Solved finer* is the same car in 15 cm
cells at 48,000 steps a second, three crashes of each kind. The real cars are the
[US road safety agency's tests](../crash-reference/nhtsa) of midsize sedans, read at the same places on
the car and filtered the same way.

| | Ours | Solved finer | Real cars | Ours, of real |
|---|---|---|---|---|
| **Wall, 40 km/h** | | | | |
| Crush (m) | 0.476 ± 0.013 | 0.429 ± 0.013 | 0.475 to 0.489 | 0.99 |
| Stops after (ms) | 79.5 ± 3.2 | 72.0 ± 4.4 | 69.3 to 74.7 | 1.10 |
| Comes back at (share) | 0.105 ± 0.010 | 0.074 ± 0.007 | 0.107 to 0.149 | 0.82 |
| Hardest slowing (g) | 36.2 ± 0.4 | 29.1 ± 0.3 | 31.5 to 34.1 | 1.10 |
| **Wall, 56 km/h** | | | | |
| Crush (m) | 0.709 ± 0.015 | 0.682 ± 0.003 | 0.625 to 0.715 | 1.06 |
| Stops after (ms) | 81.3 ± 1.2 | 81.0 ± 1.3 | 65.6 to 74.6 | 1.16 |
| Comes back at (share) | 0.123 ± 0.007 | 0.090 ± 0.010 | 0.099 to 0.185 | 0.87 |
| Hardest slowing (g) | 34.2 ± 1.6 | 31.3 ± 0.9 | 39.9 to 47.3 | 0.78 |
| Hardest push (kN) | 1137 ± 40 | 828 ± 45 | 829 to 921 | 1.30 |
| **Wall, 190 km/h** | | | | |
| Crush (m) | 2.098 ± 0.022 | 2.003 ± 0.033 |  |  |
| Stops after (ms) | 62.2 ± 2.7 | 61.2 ± 2.8 |  |  |
| Comes back at (share) | 0.090 ± 0.012 | 0.084 ± 0.006 |  |  |
| Hardest slowing (g) | 245 ± 31 | 368 ± 48 |  |  |
| **Crushable block, 40 % overlap, 64 km/h** | | | | |
| Crush (m) | 1.309 ± 0.016 | 1.274 ± 0.013 |  |  |
| Stops after (ms) | 138 ± 4 | 135 ± 6 |  |  |
| Comes back at (share) | 0.043 ± 0.009 | 0.020 ± 0.007 |  |  |
| Hardest slowing (g) | 41.4 ± 2.6 | 29.6 ± 0.7 |  |  |
| **Rigid block, 40 % overlap, 64 km/h** | | | | |
| Crush (m) | 1.110 ± 0.032 | 1.029 ± 0.004 |  |  |
| Stops after (ms) | 127 ± 4 | 119 ± 3 |  |  |
| Comes back at (share) | 0.057 ± 0.004 | 0.030 ± 0.009 |  |  |
| Hardest slowing (g) | 35.9 ± 3.0 | 36.4 ± 0.2 |  |  |
| **Narrow rigid block, 200 km/h** | | | | |
| Crush (m) | 3.4 ± 0.2 | 3.5 ± 0.1 |  |  |
| Stops after (ms) | 119 ± 0 | 120 ± 0 |  |  |
| Comes back at (share) | 0.000 ± 0.000 | 0.000 ± 0.000 |  |  |
| Hardest slowing (g) | 161 ± 31 | 190 ± 38 |  |  |
| **Half-overlap head-on, 55 km/h each** | | | | |
| Crush (m) | 1.004 ± 0.026 | 1.001 ± 0.016 |  |  |
| Stops after (ms) | 146 ± 34 | 152 ± 41 |  |  |
| Comes back at (share) | 0.024 ± 0.013 | 0.011 ± 0.010 |  |  |
| Hardest slowing (g) | 32.5 ± 1.8 | 25.9 ± 3.3 |  |  |
| **Angled cart into the front corner, 90 km/h** | | | | |
| Car gains by 100 ms (m/s) | 14.2 ± 0.3 | 14.3 ± 0.3 | 14.3 to 15.4 | 0.95 |
| Cart loses by 100 ms (m/s) | 10.2 ± 0.2 | 10.0 ± 0.1 | 10.1 to 10.7 | 0.98 |
| Hardest push on the car (g) | 65.2 ± 7.8 | 87.7 ± 8.4 | 55.3 to 61.5 | 1.12 |
| Cart's face pressed in (m) | 0.304 ± 0.030 | 0.239 ± 0.003 | 0.277 to 0.309 | 1.04 |
| **Cart into the side, crabbed, 62 km/h** | | | | |
| Car gains by 50 ms (m/s) | 6.3 ± 0.0 | 6.4 ± 0.0 | 6.3 to 6.4 | 0.99 |
| Car gains by 100 ms (m/s) | 7.0 ± 0.0 | 7.0 ± 0.0 | 6.6 to 6.7 | 1.05 |
| Hardest push on the car (g) | 44.2 ± 0.4 | 38.9 ± 0.3 | 31.8 to 35.6 | 1.31 |
| Dent, sill (m) | 0.164 ± 0.003 | 0.144 ± 0.005 | 0.122 | 1.34 |
| Dent, hip (m) | 0.256 ± 0.003 | 0.267 ± 0.009 | 0.238 to 0.247 | 1.06 |
| Dent, mid door (m) | 0.285 ± 0.002 | 0.278 ± 0.006 | 0.258 to 0.275 | 1.07 |
| Dent, window sill (m) | 0.188 ± 0.004 | 0.145 ± 0.018 | 0.154 to 0.159 | 1.20 |
| Cart's face pressed in (m) | 0.226 ± 0.001 | 0.232 ± 0.001 | 0.179 | 1.26 |
| **Cart into the side, square on, 50 km/h** | | | | |
| Car gains by 100 ms (m/s) | 6.7 ± 0.0 | 6.8 ± 0.0 |  |  |
| Dent, mid door (m) | 0.215 ± 0.001 | 0.238 ± 0.001 |  |  |
| **Sideways into a pole, 32 km/h** | | | | |
| Crush (m) | 0.425 ± 0.008 | 0.429 ± 0.002 | 0.455 to 0.511 | 0.88 |
| Stops after (ms) | 103 ± 2 | 100 ± 0 | 97.5 to 112 | 0.98 |
| Comes back at (share) | 0.127 ± 0.012 | 0.112 ± 0.002 | 0.195 to 0.248 | 0.57 |
| Hardest slowing (g) | 30.8 ± 1.8 | 24.6 ± 1.2 | 15.9 to 17.9 | 1.82 |
| Hardest push (kN) | 203 ± 5 | 218 ± 2 | 191 to 197 | 1.05 |

What a number stands for: *crush* is how far the car's seat still went after the bumper touched; *gains*
and *loses* are changes of speed; the dents are measured at the heights and in the way the laboratories do.

![How hard a wall slows the car, against real tests](crash-solver-pulse.svg)

Real cars are slowed most when the engine stops, at 40 to 45 ms, by 40 to 47 g. Ours has its first blow too hard, 33 g at
12 ms against about 20, and is then slowed too evenly: 22 g at 40 ms and 33 g at 52. So it takes about 10 ms longer to stop.

### Two errors, apart

**Solving error** is our mesh and step against the finer one. **Model error** is the finer one against real
cars. They are given as shares, so 1 is right, and the two multiply to what is seen together. The finer one is not
proven to be fine enough itself; it is the finest that could be run on every test.

| | Solving error | Model error | Together |
|---|---|---|---|
| **Wall, 40 km/h** | | | |
| Crush | 1.11 | 0.89 | 0.99 |
| Stops after | 1.10 | 1.00 | 1.10 |
| Comes back at | 1.42 | 0.58 | 0.82 |
| Hardest slowing | 1.24 | 0.89 | 1.10 |
| **Wall, 56 km/h** | | | |
| Crush | 1.04 | 1.02 | 1.06 |
| Stops after | 1.00 | 1.16 | 1.16 |
| Comes back at | 1.37 | 0.63 | 0.87 |
| Hardest slowing | 1.09 | 0.72 | 0.78 |
| Hardest push | 1.37 | 0.95 | 1.30 |
| **Angled cart into the front corner, 90 km/h** | | | |
| Car gains by 100 ms | 0.99 | 0.96 | 0.96 |
| Cart loses by 100 ms | 1.02 | 0.96 | 0.98 |
| Hardest push on the car | 0.74 | 1.50 | 1.12 |
| Cart's face pressed in | 1.27 | 0.82 | 1.04 |
| **Cart into the side, crabbed, 62 km/h** | | | |
| Car gains by 50 ms | 0.98 | 1.01 | 0.99 |
| Car gains by 100 ms | 1.00 | 1.05 | 1.05 |
| Hardest push on the car | 1.14 | 1.15 | 1.31 |
| Dent, sill | 1.14 | 1.18 | 1.34 |
| Dent, hip | 0.96 | 1.10 | 1.06 |
| Dent, mid door | 1.03 | 1.04 | 1.07 |
| Dent, window sill | 1.30 | 0.93 | 1.20 |
| Cart's face pressed in | 0.97 | 1.30 | 1.26 |
| **Sideways into a pole, 32 km/h** | | | |
| Crush | 0.99 | 0.89 | 0.88 |
| Stops after | 1.03 | 0.95 | 0.98 |
| Comes back at | 1.13 | 0.51 | 0.57 |
| Hardest slowing | 1.25 | 1.46 | 1.82 |
| Hardest push | 0.93 | 1.12 | 1.05 |

- **Right for the right reason**, both near 1: how far and how long the wall at 40 km/h takes, how far the one at 56 does,
  the speeds that carts give the car, the dents at the hip and the door, and how long a pole takes, how hard it is pushed
  and how far it goes in.
- **Right by luck**: how far the car springs back from a wall, which the finer car does by little more than half of what it
  should, and the hardest push of the angled cart, which is 1.5 times too hard when solved finer.
- **Wrong by the car**: how far it springs back from a pole, how long and how softly it is slowed at 56 km/h, and the
  face of the cart that strikes the side. The dent at the sill is half car, half mesh.
- **Wrong by the mesh**: the dent at the window sill, the face of the angled cart, and how hard the wall is pushed. The pole's
  first blow is a third mesh, two thirds car.

The solving error is itself two that can cancel. At the 56 km/h wall the same 25 cm cells at 48,000 steps crush 7 % more
(0.76 m for 0.71, four crashes each), and 15 cm cells then 10 % less. At 8,000 steps it is 9 % more.

Until this version the wall at 56 km/h stood under *right by luck*. Our mesh had 0.66 m, 75 ms and 44 g like a real car, and
the finer one 0.58 m, 59 ms and 71 g: errors of 1.6 and of 0.6 that cancelled. The finer one was right to stop so hard, for what
it was given ([the steering](../crash-solver.md#the-car-from-the-kit)).

## What breaks

A windscreen cracks and stays in its frame, held by the film in it. Other panes fall to dice. Metal tears where it is
stretched past what its steel can bear ([how](../crash-solver.md#the-parts)). In eight crashes of each kind, and three
solved finer, whose mesh has more places along the same crack:

| | Windscreen cracked | Panes that fell to dice, and when the first did | Places torn | Solved finer |
|---|---|---|---|---|
| Wall, 40 km/h | 66 % | none | 10 to 14 | none |
| Wall, 56 km/h | 89 % | right front door, 54 ms, and in five the driver's, as it came back | 11 to 21 | 3 to 5 |
| Wall, 190 km/h | 98 % | all, 22 ms (in some a quarter light held) | 122 to 182 | 169 to 223 |
| Crushable block, 64 km/h | 94 % | driver's door, 75 ms, in one the rear window | 15 to 25 | 12 to 30 |
| Rigid block, 64 km/h | 94 % | driver's door, 57 ms, in one the rear window | 16 to 25 | 11 to 23 |
| Narrow rigid block, 200 km/h | 99 % | all, 21 ms (in half a quarter light held) | 160 to 242 | 282 to 341 |
| Half-overlap head-on, 55 km/h each | 90 % | driver's door, 62 ms | 27 to 42 in both | 14 to 32 |
| Angled cart into the front corner, 90 km/h | 95 % | driver's door, 53 ms | 71 to 107, most in the cart's face | 15 to 20 |
| Cart into the side, 62 km/h | 67 % | both doors struck, 6 ms | none | 3 |
| Cart into the side, 50 km/h | 74 % | both doors struck, 8 ms | none | 3 |
| Pole, 32 km/h | 92 % | driver's door, 4 ms | none | none |

**Since the tables here were made, metal tears that was drawn on without end before** ([shreds and folds](../crash-solver.md#the-parts)).
The places torn above are with that, where they changed. Two to three crashes of each kind with the solver before and after: at 40 km/h
into a wall, both carts into the side and the pole came out the same to the last figure read, and nothing crossed in any. The angled
cart was crashed 32 times with each. Its face is pressed in as far as before in most (median 0.314 m for 0.306), **but past 0.39 m in
11 of the 32, where it was 2**, so the mean went from 0.317 to 0.355 m where real ones had 0.277 to 0.309. Before, shreds of the torn face
that should have parted held it together. The car gains 14.0 m/s for 14.1, and is pushed by 68 g for 66. That face was wrong
by the mesh already, and still is: the finer solution of it has not been made again.

**In slow crashes metal tears where it should not.** At a wall the default mesh tears the left upper rail under the wing, the
strut's tower and what holds the radiator. The finer one leaves them whole, and tears five places at
most: in the firewall, the floor and the door behind them. It is the step. An earlier version of this car at 48,000 steps a second tore five places instead of 14, and none in that rail. At
16,000 steps small triangles are made up to 500 times as stretchy as steel, or the step could not carry them, and next to a
weld they are drawn too far. To judge such triangles only by the sheet round them was tried and is no cure: at 190 km/h it
left 5 tears of 96. Cells of 35 cm, which are meant for real time, come nearer to the finer solution in the upper rail, but
tear the cowl instead: up to 4 places at a wall at 40 km/h, up to 7 at 56, 12 to 22 under the angled cart.

In the Kit the left rail is thinner than the right, 1.2 mm to 1.4, and cut into more triangles. That is likely why only the left
one tears. The reports of the real tests do not say which windows broke or what tore, so this is not checked against them.

## Head-on, from 20 to 200 km/h

Two of the car, each at the speed given. They crash, lie until they are still, and are then pulled
apart with their own weight.

| Each at | Crush | Stops after | Comes back at | Hardest slowing | Came off each | Still after | Contact made |
|---|---|---|---|---|---|---|---|
| 20 km/h | 0.21 m | 63 ms | 0.25 | 33 g | nothing | 5.9 s | 0.00 kJ |
| 40 km/h | 0.46 m | 74 ms | 0.10 | 37 g | 35 and 35 kg | 3.3 s | 0.00 kJ |
| 60 km/h | 0.87 m | 89 ms | 0.14 | 38 g | 45 and 45 kg | 3.8 s | 0.00 kJ |
| 80 km/h | 1.03 m | 75 ms | 0.13 | 66 g | 46 and 54 kg | 2.9 s | 0.00 kJ |
| 100 km/h | 1.28 m | 83 ms | 0.11 | 76 g | 94 and 94 kg | 2.7 s | 0.00 kJ |
| 130 km/h | 1.70 m | 102 ms | 0.07 | 90 g | 383 and 115 kg | 5.5 s | 0.00 kJ |
| 160 km/h | 1.96 m | 97 ms | 0.08 | 108 g | 412 and 464 kg | 4.6 s | 0.00 kJ |
| 200 km/h | 2.16 m | 65 ms | 0.08 | 263 g | 558 and 552 kg | 5.7 s | 0.01 kJ |

Every pair came to rest and came apart, and nothing was through anything at any look. The energy is accounted for within
0.07 % at the worst moment.

The faster they go the more they crush, but each step up adds less: from 160 km/h on there is little left to crush in front of
the seat that it is measured at. That is when the hardest slowing jumps. At 130 km/h one engine comes off, from 160 km/h on both.

"Contact made" is all that contact added from the first touch until the wrecks were apart. Until 2026-12-27 wrecks that lay
still gained up to 160 W at 200 km/h, 1.1 kJ in all: two long edges that turned together were let sink into each other a little
every step, and were then pushed out with more than they had gone in with
([the cure](../crash-solver.md#the-parts)). Now contact makes 0.01 kJ at most, and no more while they lie.

**Four cars at 80 km/h**, two against two and half a car's width out of line: they lay still after 10.6 s, lost 63, 82, 45
and 36 kg, and came apart. Nothing crossed, contact made nothing, and the energy is accounted for within 0.02 %. From about
4 s on, nearly all that moved was one car rocking on its springs by some 2 mm. Of what they came with, 49 % went into bent metal,
43 % into rubbing (much of it tyres that slide on the road), 3 % into metal struck flat, and 5 % rang away.

## Where the energy goes

Share of what the cars came with, once the crash is over. (The slowest add up to a little more: 2.6 kJ are in
their springs from the start, because they carry the cars.)

| | Came with | Bent metal | Rubbing | Struck flat | Rang away | Still moving or sprung |
|---|---|---|---|---|---|---|
| Wall, 40 km/h | 106 kJ | 75 % | 14 % | 5 % | 4 % | 4 % |
| Wall, 56 km/h | 207 kJ | 71 % | 15 % | 8 % | 3 % | 3 % |
| Wall, 190 km/h | 2383 kJ | 50 % | 21 % | 22 % | 4 % | 3 % |
| Crushable block, 64 km/h | 268 kJ | 65 % | 18 % | 1 % | 3 % | 12 % |
| Pole, 32 km/h | 62 kJ | 73 % | 15 % | 1 % | 2 % | 9 % |
| Cart into the side, 62 km/h | 211 kJ | 32 % | 19 % | 0 % | 1 % | 48 % |
| Head-on, 20 km/h each | 52 kJ | 64 % | 12 % | 5 % | 15 % | 10 % |
| Head-on, 40 km/h each | 209 kJ | 72 % | 16 % | 4 % | 6 % | 3 % |
| Head-on, 60 km/h each | 471 kJ | 68 % | 21 % | 6 % | 4 % | 2 % |
| Head-on, 80 km/h each | 838 kJ | 65 % | 21 % | 10 % | 4 % | 1 % |
| Head-on, 100 km/h each | 1309 kJ | 60 % | 22 % | 13 % | 5 % | 1 % |
| Head-on, 130 km/h each | 2212 kJ | 55 % | 22 % | 17 % | 5 % | 1 % |
| Head-on, 160 km/h each | 3351 kJ | 53 % | 22 % | 19 % | 5 % | 1 % |
| Head-on, 200 km/h each | 5236 kJ | 50 % | 22 % | 22 % | 5 % | 1 % |

**Metal struck flat** is what two surfaces cannot spring back from when they meet hard. In a real car
it is an engine bay's housings being squashed. Here an engine is rigid, so that energy is taken
where they touch, up to what the metal there can hold. It is booked openly, and at high speed it is
too much of a stand-in for what should bend.

**Rubbing** looks too high. A detailed finite-element model of a midsize sedan at a wall puts sliding
at [about 3 % of 150 kJ](https://webthesis.biblio.polito.it/15776/1/tesi.pdf) (figure 4.8). The coefficient has been
left at 0.3, because changing it to fit would hide the cause. There is no single one. Of 32 kJ in one crash at the
wall at 56 km/h:

| What rubs | kJ |
|---|---|
| The front subframe, on the radiator's frame, the firewall and the engine | 4.5 |
| The bumper beam, on the ends of the rails that it is folded over | 2.8 |
| Anything on the wall | 2.7 |
| The engine, on the radiator's frame and the rails' roots | 2.7 |
| Wheels in their housings | 2.3 |
| Tyres on the road | 2.2 |
| The steering rack, on the engine above all | 1.6 |
| All other pairs of parts, none of them over 1.3 | 13 |

The steering used to rub with 5.9 kJ, as a block 1.4 m long ([it is a rack now](../crash-solver.md#the-car-from-the-kit)). What it had
in its way rubs on other things instead, and the sum is only 1 kJ less.

## What is wrong

| What you see | Why |
|---|---|
| The first blow at a wall is 33 g, real cars about 20 | Both rails start to fold at once, at their full peak |
| 45 to 60 ms into a wall at 56 km/h our front pushes with about half the force of a real one, so it crushes on for longer and more softly | [Our subframe's nose is too stiff, breaks its rear bolts early and is not there to be pushed later. And what is behind the firewall gives way too easily: the Kit has no brake booster, heater or air conditioner there](../crash-solver.md#what-the-wall-feels-and-when) |
| The pole slows the car by 31 g at 14 ms; real cars about 16 g | The force on the pole climbs too fast, though its peak is right |
| The dent at the window sill is 1.2 times too deep | The mesh: solved finer it is right (0.14 m) |
| Rails and pillars bend, fold and come off, but never tear, however hard they are pulled | Not modelled |
| Glass is all equally strong, and a cracked windscreen cannot be pierced | Not modelled |
| Hinges in rails up to 1.7 times too strong once formed | [Model error](../crash-solver.md#the-parts) |

## Against the node-beam solver

The older solver (points joined by beams, 2,000 steps a second) on the same car and in the same tests, measured 2026-12-27.
It was loaded to the same 1,696 kg, with the riders fixed to the floor, and run on the CPU.

**Which version.** All 450 branches and 210 pull requests were searched. This branch has the newest node-beam solver and Kit, those
of pull request 210 (2026-12-22). What is newer elsewhere, or never merged, is for the GPU, the browser or older cars.

**Which contact.** The older solver can keep things apart in several ways. The game's default is *discrete*. *Edge* also looks at
edges against edges. *Continuous* looks ahead and moves what would cross, and *velocity* changes its speed instead. *Strict laws*
(`DAT_STRICT_LAWS=1` with velocity contact, pull request 210) also holds each push to the laws of motion. A sixth, *strict*, is the
same without its last resort, moving whole parts rigidly: in all three head-ons it stopped with an error while the cars backed apart.

**Strict laws is the older solver at its best**, and what it should be judged by: nothing goes through, the cars come apart, the
dent in a door is right, and more of the energy goes into metal than in any other way. It is also the slowest, and switched off
by default. Velocity contact alone also keeps cars apart, but its doors dent half as deep as they should and its fronts spring
back out.

Eight crashes each, shares of what the real cars did:

| | Discrete | Edge | Continuous | Velocity | Strict laws | New |
|---|---|---|---|---|---|---|
| **Wall, 40 km/h** | | | | | | |
| Crush | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 0.99 |
| Stops after | 0.91 | 0.91 | 0.91 | 0.92 | 0.93 | 1.10 |
| Comes back at | 2.88 | 2.88 | 2.89 | 2.82 | 2.91 | 0.82 |
| Hardest slowing | 0.91 | 0.91 | 0.92 | 0.88 | 0.89 | 1.10 |
| **Wall, 56 km/h** | | | | | | |
| Crush | 0.98 | 0.98 | 0.98 | 0.99 | 1.00 | 1.06 |
| Stops after | 0.97 | 0.97 | 0.97 | 0.98 | 1.00 | 1.16 |
| Comes back at | 2.06 | 2.06 | 2.04 | 2.00 | 2.11 | 0.87 |
| Hardest slowing | 0.99 | 0.99 | 0.98 | 0.98 | 1.00 | 0.78 |
| Hardest push | 0.90 | 0.90 | 0.87 | 0.83 | 0.92 | 1.30 |
| **Cart into the side, crabbed, 62 km/h** | | | | | | |
| Car gains by 50 ms | 0.65 | 0.59 | 0.61 | 0.86 | 0.70 | 0.99 |
| Car gains by 100 ms | 1.11 | 1.04 | 1.04 | 1.15 | 1.14 | 1.05 |
| Hardest push on the car | 0.38 | 0.35 | 0.40 | 0.46 | 0.39 | 1.31 |
| Dent, mid door | 1.06 | 1.13 | 1.18 | 0.50 | 1.01 | 1.07 |
| Energy made, at worst | 0 | 2.87 % | 25.81 % | 0 | 0 | 0.0 % |
| **Sideways into a pole, 32 km/h** | | | | | | |
| Crush | 0.90 | 0.90 | 0.90 | 0.93 | 0.90 | 0.88 |
| Stops after | 0.88 | 0.88 | 0.88 | 0.90 | 0.88 | 0.98 |
| Comes back at | 1.75 | 1.75 | 1.75 | 1.57 | 1.77 | 0.57 |
| Hardest slowing | 0.90 | 0.90 | 0.90 | 0.80 | 0.91 | 1.82 |
| Hardest push | 1.28 | 1.28 | 1.28 | 1.17 | 1.32 | 1.05 |
| **Off, on average** | 32 % | 33 % | 33 % | 32 % | 32 % | 17 % |
| In the middle | 10 % | 10 % | 11 % | 15 % | 10 % | 11 % |
| Within 10 % | 7 of 18 | 7 of 18 | 7 of 18 | 7 of 18 | 8 of 18 | 7 of 18 |

- **Typical numbers are equally good.** At a wall the older one is the closer of the two, but for how it springs back. What the
  new one is better at is being far off less often.
- **Springing back is the older one's worst error**, whatever its contact: two to three times too fast from a wall. With edge
  contact it stays 0.31 m shorter after 56 km/h, where real cars stayed 0.55 and 0.58 m shorter.

Two such cars head-on at 100 km/h each, three times, a few millimetres to the side the second and third, then both back away under their own power
(the new ones are drawn apart):

| | Discrete | Edge | Continuous | Velocity | Strict laws | New |
|---|---|---|---|---|---|---|
| Edges of one car through the other, at worst | 134 | 54 | 0 | 0 | 0 | 0 |
| How far apart their middles get (m) | 2.8 to 3.0 | 2.9 to 3.2 | 3.4 to 4.0 | 10 to 15 | 9 to 12 | they part |
| Goes into bent metal | 50 % | 51 % | 52 % | 52 % | 57 % | 60 % |
| Energy made, at worst (kJ, of 1,308) | 0.2 | 0.05 | 0.03 | 0 | 0.1 | 0.85 |
| Core-seconds for a second of the blow | 9 | 11 | 21 | 24 | 98 | 169 |

(`vehicle_c2c_overlap kit_midsize 100 0.6` with `REVERSE=2`, and `crash_ref S08`. Cars that get no further than some 4 m are still hooked. For ours the
energy is all that its books are off by in 3.6 s, for the older one the most it has gained at any time.
The times are over 1.1 s, ours over 0.6 s, with other work on the machine.) So at its best the older solver costs over half of what
the new one does in a head-on. At a wall a single car takes it 1.3 core-seconds a second by default, about five times that with strict
laws, and ours 45.

What is not in numbers: in the older one the windscreen cracks and side windows go, but no parts come off after a wall crash, and its
panels keep smooth where ours crease, tear and hang. It drives, sleeps, has terrain, runs on the GPU and takes other vehicles, and
ours does none of that yet.

`python3 tools/crash-study/nodebeam.py CAR OUT new=SUITE contact=discrete,edge,continuous,velocity,strictlaws,strict` makes the
first table.

## Speed

`cargo run --release -p engine-crash-lab --example live` measures how far any computer is from real time. On the four cores
of the machine this was written on (virtual, at 2.1 GHz, and up to twice as fast or slow from hour to hour), with 35 cm cells
and 16,000 steps a second, a second of each crash takes:

| | Hardest 10 ms | First 150 ms | Once quiet |
|---|---|---|---|
| One car, wall at 56 km/h | 36 s | 25 s | 18 s |
| Two cars, head-on at 100 km/h each | 152 s | 77 s | 35 s |
| Four cars at 80 km/h each | 99 s | 74 s | 62 s, still colliding |

Real time is one second. A wreck takes three to seven seconds to come to rest, and the blow is over in a fifth of one, so most
of the wait is for things that hardly move.

**35 cm cells at 16,000 steps a second is the setting to make real time with.** All eleven tests, eight crashes each (three at
the finest). The distances are averages: from real cars over the 26 numbers which those have too, and from the finest
setting over all 47. In none of these 209 crashes did anything cross, and energy was off by 0.10 % at most. The cost is that of one core over the first 120 ms, as a share of the 35 cm car's:

| Cells and steps | From real cars | From the finest | Cost, wall at 56 km/h | Cost, head-on at 100 km/h each |
|---|---|---|---|---|
| 15 cm, 48,000 a second | 17 % | | 4.2 | 5.0 |
| 25 cm, 16,000 | 16 % | 18 % | 1.5 | 1.9 |
| **35 cm, 16,000** | **19 %** | **21 %** | **1** | **1** |

Before riders had bodies, glass broke and metal tore, more settings were tried, four crashes each:

| Cells and steps | From real cars | From the finest | Cost, wall at 56 km/h | Cost, head-on at 100 km/h each |
|---|---|---|---|---|
| 35 cm, 16,000 a second | 17 % | 16 % | 1 | 1 |
| 50 cm, 16,000 | 24 % | 19 % | 0.6 | 0.6 |
| 25 cm, 8,000 | 26 % | 28 % | 1.0 | 1.6 |
| 35 cm, 8,000 | 32 % | 25 % | 0.7 | 0.7 |
| 50 cm, 8,000 | 29 % | 21 % | 0.4 | 0.4 |
| 35 cm, 4,000 | 45 % | 40 % | 0.6 | 0.8 |
| 50 cm, 4,000 | 44 % | 34 % | 0.3 | 0.4 |

- **The laws hold at every setting.** Nothing crosses and no energy appears, however coarse it is.
- **8,000 steps are too few.** Doors of a car in 50 cm cells then dent half as deep again as real ones (1.5 times), and a pole
  slows it 3.5 times as hard. It is the step, not the mesh: at 16,000 steps that car dents 1.2 times as deep and the pole's
  blow is 2.1 times as hard. A step can only carry metal up to some stiffness, and what is stiffer is
  softened. With 16,000 steps but every part only as stiff as 8,000 can carry, the wrong answers come back.
  Beams, the webs in them and mounts all have a share in that, so there is no one part to repair.
- **Coarser still is not worth it.** Cars in 60 and 70 cm cells keep all their parts, crush as far
  (1.2 m each at 100 km/h, 0.6 m at the wall), and are only 3 to 10 % quicker.
- **Fewer steps save less than one would think**, in a head-on above all. Contact takes about three quarters of one, and
  that goes by how far surfaces move past each other, not by how many steps it takes.
- **No single fix will do.** Finding what is near what is a third of a head-on, stopping what would cross a sixth, and no
  single function stands out.

**Longer steps once it is quiet are no way out** (`calm=2000`, off unless asked for; [how it
works](../crash-solver.md)). They saved two thirds of the time after the blow. But they tear wrecks that lie still. Two cars
at 70 km/h each, 35 cm cells, places torn in 1.5 s:

| | In the first 0.1 s | From then on |
|---|---|---|
| 16,000 steps a second throughout | 20 | 0 |
| 2,000 while it is quiet | 20 | 65 |

The tears are only where it shows. A step can carry only so much stiffness, and what is stiffer is softened. Metal
that has to be drawn a third longer before it even yields holds next to nothing. So much of a car's sheet metal is as
weak as that:

| Steps a second | 48,000 | 16,000 | 8,000 | 4,000 | 2,000 |
|---|---|---|---|---|---|
| 35 cm cells | 0 % | 1 % | 7 % | 28 % | 84 % |
| 25 cm cells | 0 % | 2 % | 9 % | 43 % | 95 % |

**Making quiet parts rigid would not help much.** It is how other programs save time after a blow. But a
wreck does not move as solid pieces while it settles. Two seconds after a head-on (50 cm cells, long steps) only
a fifth of each car's metal had moved as one piece, to within 2 mm, over the last tenth of a second. After three
seconds it was about two thirds.

## Doing it again

From `engine/`:

```bash
python3 tools/crash-study/suite.py run /tmp/suite runs=8
```

```bash
python3 tools/crash-study/suite.py run /tmp/finer cell=0.15 rate=48000 runs=3
```

```bash
python3 tools/crash-study/suite.py show /tmp/suite fine=/tmp/finer
```

```bash
cargo run --release -p engine-crash-lab --example crash -- /tmp/suite/car/kit.model.json headon speed=200 ms=9000 rest=1 tow=1 check=320 out=/tmp/rec
```

```bash
cargo run --release -p engine-crash-lab --example crash -- /tmp/suite/car/kit.model.json pile4 speed=80 ms=16000 rest=1 tow=1 check=320 out=/tmp/rec
```
