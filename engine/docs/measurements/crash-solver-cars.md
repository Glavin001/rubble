# Whole cars in the new crash solver (2026-12-26)

The Kit's midsize sedan (`kit_midsize`) in every standard crash test that needs no other vehicle, and
head-on against itself, in the [crash solver](../crash-solver.md). Its metal is cut into 25 cm cells and
stepped 16,000 times a second. It weighs what the tests' cars did, about 1,660 kg, with riders and
luggage. Nothing in the solver or the car was adjusted to any number on this page.

**In short**

- **The laws hold.** In 88 crashes of eleven kinds nothing passed through anything, the energy is
  accounted for to 0.07 % at the worst moment, and contact made 0.03 kJ at most.
- **Most numbers are near real cars.** Of the 26 that real tests have too, half are within 10 %, and the
  average distance is 16 %.
- **The 56 km/h wall is right partly by luck.** Solved finer, the same car stops shorter and at twice
  the g, because its cabin runs into the stopped engine too hard. Our coarser mesh softens that
  ([Two errors, apart](#two-errors-apart)).
- **A side is too soft and a pole too abrupt.** Dents from the side are 16 to 48 % too deep, and a pole
  slows the car twice as hard as it should at its worst moment.
- **It is far too slow** for the goal, which is faster than real time with two to four cars
  ([Speed](#speed)).

## The tests

Ours is the mean of eight crashes and their scatter, the car a little askew in all but the first, as
no two real tests are alike. One crash can look right by luck. *Solved finer* is the same car in 15 cm
cells at 48,000 steps a second, three crashes of each kind (from some repairs earlier). The real cars are the
[US road safety agency's tests](../crash-reference/nhtsa) of midsize sedans, read at the same places on
the car and filtered the same way.

| | Ours | Solved finer | Real cars | Ours, of real |
|---|---|---|---|---|
| **Wall, 40 km/h** | | | | |
| Crush (m) | 0.460 ± 0.008 | 0.438 ± 0.006 | 0.475 to 0.489 | 0.95 |
| Stops after (ms) | 71.5 ± 0.9 | 73.6 ± 1.4 | 69.3 to 74.7 | 0.99 |
| Comes back at (share) | 0.135 ± 0.007 | 0.110 ± 0.005 | 0.107 to 0.149 | 1.05 |
| Hardest slowing (g) | 35.9 ± 0.4 | 29.3 ± 1.6 | 31.5 to 34.1 | 1.10 |
| **Wall, 56 km/h** | | | | |
| Crush (m) | 0.678 ± 0.013 | 0.581 ± 0.003 | 0.625 to 0.715 | 1.01 |
| Stops after (ms) | 74.7 ± 5.4 | 56.4 ± 1.7 | 65.6 to 74.6 | 1.07 |
| Comes back at (share) | 0.124 ± 0.005 | 0.068 ± 0.001 | 0.099 to 0.185 | 0.87 |
| Hardest slowing (g) | 44.4 ± 7.3 | 83.1 ± 8.3 | 39.9 to 47.3 | 1.02 |
| Hardest push (kN) | 978 ± 40 | 929 ± 8 | 829 to 921 | 1.12 |
| **Wall, 190 km/h** | | | | |
| Crush (m) | 2.380 ± 0.016 | 2.123 ± 0.021 |  |  |
| Stops after (ms) | 67.9 ± 0.8 | 71.1 ± 2.4 |  |  |
| Comes back at (share) | 0.123 ± 0.008 | 0.103 ± 0.006 |  |  |
| Hardest slowing (g) | 259 ± 28 | 218 ± 31 |  |  |
| **Crushable block, 40 % overlap, 64 km/h** | | | | |
| Crush (m) | 1.191 ± 0.018 | 1.126 ± 0.020 |  |  |
| Stops after (ms) | 126 ± 9 | 108 ± 5 |  |  |
| Comes back at (share) | 0.036 ± 0.004 | 0.046 ± 0.008 |  |  |
| Hardest slowing (g) | 50.5 ± 3.3 | 43.0 ± 9.7 |  |  |
| **Rigid block, 40 % overlap, 64 km/h** | | | | |
| Crush (m) | 0.970 ± 0.046 | 0.839 ± 0.018 |  |  |
| Stops after (ms) | 132 ± 7 | 92.7 ± 13.7 |  |  |
| Comes back at (share) | 0.046 ± 0.012 | 0.045 ± 0.007 |  |  |
| Hardest slowing (g) | 44.1 ± 3.8 | 43.3 ± 4.0 |  |  |
| **Narrow rigid block, 200 km/h** | | | | |
| Crush (m) | 3.7 ± 0.1 | 3.7 ± 0.1 |  |  |
| Stops after (ms) | 119 ± 0 | 120 ± 0 |  |  |
| Comes back at (share) | 0.000 ± 0.000 | 0.000 ± 0.000 |  |  |
| Hardest slowing (g) | 154 ± 38 | 164 ± 74 |  |  |
| **Half-overlap head-on, 55 km/h each** | | | | |
| Crush (m) | 0.929 ± 0.022 | 0.894 ± 0.036 |  |  |
| Stops after (ms) | 119 ± 7 | 117 ± 9 |  |  |
| Comes back at (share) | 0.064 ± 0.014 | 0.058 ± 0.011 |  |  |
| Hardest slowing (g) | 33.0 ± 4.6 | 38.7 ± 2.8 |  |  |
| **Angled cart into the front corner, 90 km/h** | | | | |
| Car gains by 100 ms (m/s) | 14.3 ± 0.1 | 14.5 ± 0.1 | 14.3 to 15.4 | 0.97 |
| Cart loses by 100 ms (m/s) | 10.6 ± 0.1 | 10.8 ± 0.1 | 10.1 to 10.7 | 1.02 |
| Hardest push on the car (g) | 64.8 ± 17.4 | 42.3 ± 1.6 | 55.3 to 61.5 | 1.11 |
| Cart's face pressed in (m) | 0.251 ± 0.003 | 0.282 ± 0.006 | 0.277 to 0.309 | 0.86 |
| **Cart into the side, crabbed, 62 km/h** | | | | |
| Car gains by 50 ms (m/s) | 6.0 ± 0.0 | 6.2 ± 0.0 | 6.3 to 6.4 | 0.94 |
| Car gains by 100 ms (m/s) | 6.9 ± 0.1 | 6.9 ± 0.0 | 6.6 to 6.7 | 1.04 |
| Hardest push on the car (g) | 43.0 ± 0.3 | 37.0 ± 0.3 | 31.8 to 35.6 | 1.28 |
| Dent, sill (m) | 0.146 ± 0.002 | 0.165 ± 0.001 | 0.122 | 1.20 |
| Dent, hip (m) | 0.282 ± 0.000 | 0.303 ± 0.010 | 0.238 to 0.247 | 1.16 |
| Dent, mid door (m) | 0.321 ± 0.001 | 0.310 ± 0.005 | 0.258 to 0.275 | 1.20 |
| Dent, window sill (m) | 0.231 ± 0.002 | 0.164 ± 0.003 | 0.154 to 0.159 | 1.48 |
| Cart's face pressed in (m) | 0.227 ± 0.001 | 0.222 ± 0.002 | 0.179 | 1.27 |
| **Cart into the side, square on, 50 km/h** | | | | |
| Car gains by 100 ms (m/s) | 6.6 ± 0.0 | 6.7 ± 0.0 |  |  |
| Dent, mid door (m) | 0.210 ± 0.005 | 0.248 ± 0.005 |  |  |
| **Sideways into a pole, 32 km/h** | | | | |
| Crush (m) | 0.435 ± 0.011 | 0.427 ± 0.001 | 0.455 to 0.511 | 0.90 |
| Stops after (ms) | 106 ± 5 | 96.2 ± 1.4 | 97.5 to 112 | 1.01 |
| Comes back at (share) | 0.110 ± 0.010 | 0.129 ± 0.002 | 0.195 to 0.248 | 0.50 |
| Hardest slowing (g) | 33.9 ± 1.0 | 23.1 ± 1.5 | 15.9 to 17.9 | 2.00 |
| Hardest push (kN) | 201 ± 5 | 217 ± 5 | 191 to 197 | 1.04 |

What a number stands for: *crush* is how far the car's seat still went after the bumper touched; *gains*
and *loses* are changes of speed; the dents are measured at the heights and in the way the laboratories do.

![How hard a wall slows the car, against real tests](crash-solver-pulse.svg)

The hardest moment is as hard as in a real car, but it is another moment. Real cars are slowed most
when the engine stops, at 40 to 45 ms. Ours has its first blow too hard, 31 g at 12 ms against about
20, and meets the engine 15 to 20 ms late.

### Two errors, apart

**Solving error** is our mesh and step against the finer one. **Model error** is the finer one against real
cars. They are given as shares, so 1 is right, and the two multiply to what is seen together. The finer one is not
proven to be fine enough itself; it is the finest that could be run on every test.

| | Solving error | Model error | Together |
|---|---|---|---|
| **Wall, 40 km/h** | | | |
| Crush | 1.05 | 0.91 | 0.95 |
| Stops after | 0.97 | 1.02 | 0.99 |
| Comes back at | 1.23 | 0.86 | 1.05 |
| Hardest slowing | 1.23 | 0.89 | 1.09 |
| **Wall, 56 km/h** | | | |
| Crush | 1.17 | 0.87 | 1.01 |
| Stops after | 1.32 | 0.80 | 1.07 |
| Comes back at | 1.82 | 0.48 | 0.87 |
| Hardest slowing | 0.53 | 1.91 | 1.02 |
| Hardest push | 1.05 | 1.06 | 1.12 |
| **Angled cart into the front corner, 90 km/h** | | | |
| Car gains by 100 ms | 0.99 | 0.98 | 0.96 |
| Cart loses by 100 ms | 0.98 | 1.04 | 1.02 |
| Hardest push on the car | 1.53 | 0.72 | 1.11 |
| Cart's face pressed in | 0.89 | 0.96 | 0.86 |
| **Cart into the side, crabbed, 62 km/h** | | | |
| Car gains by 50 ms | 0.97 | 0.98 | 0.94 |
| Car gains by 100 ms | 1.00 | 1.04 | 1.04 |
| Hardest push on the car | 1.16 | 1.10 | 1.28 |
| Dent, sill | 0.88 | 1.35 | 1.20 |
| Dent, hip | 0.93 | 1.25 | 1.16 |
| Dent, mid door | 1.04 | 1.16 | 1.20 |
| Dent, window sill | 1.41 | 1.05 | 1.48 |
| Cart's face pressed in | 1.02 | 1.24 | 1.27 |
| **Sideways into a pole, 32 km/h** | | | |
| Crush | 1.02 | 0.88 | 0.90 |
| Stops after | 1.10 | 0.92 | 1.01 |
| Comes back at | 0.85 | 0.58 | 0.50 |
| Hardest slowing | 1.47 | 1.37 | 2.01 |
| Hardest push | 0.93 | 1.12 | 1.04 |

- **Right for the right reason**, both near 1: the wall at 40 km/h, and the speeds that carts give the car.
- **Right by luck**: the angled cart's hardest push, where the mesh adds half as much again to what the car
  has too little of, and the wall at 56 km/h. The finer car stops after 0.58 m and 56 ms, and the last
  5 m/s go in 10 ms, at 83 g. That is the cabin meeting the engine, which already stands against the
  wall. Real cars take 0.67 m, 70 ms and 44 g. So what lies between engine and cabin gives way too
  little, and our coarser mesh hides it by giving way too much.
- **Wrong by the car**: the dents in sill, hip and door, the face of the cart that made them, and
  how far a car springs back from a pole.
- **Wrong by the mesh**: the dent at the window sill. The pole's first blow is half mesh, half car.

## Head-on, from 20 to 200 km/h

Two of the car, each at the speed given. They crash, lie until they are still, and are then pulled
apart with their own weight. (The last two columns are from recordings made two small contact repairs ago,
which change nothing of what is seen in the first 300 ms.)

| Each at | Crush | Stops after | Comes back at | Hardest slowing | Contact made | Came off each | Still after |
|---|---|---|---|---|---|---|---|
| 20 km/h | 0.22 m | 72 ms | 0.20 | 36 g | 0.00 kJ | 14 and 0 kg | 5.4 s |
| 40 km/h | 0.51 m | 86 ms | 0.11 | 36 g | 0.01 kJ | 15 and 14 kg | 6.0 s |
| 60 km/h | 0.70 m | 77 ms | 0.10 | 62 g | 0.00 kJ | 36 and 36 kg | 5.4 s |
| 80 km/h | 1.01 m | 90 ms | 0.13 | 58 g | 0.00 kJ | 53 and 63 kg | 3.5 s |
| 100 km/h | 1.24 m | 91 ms | 0.08 | 68 g | 0.00 kJ | 53 and 54 kg | 4.1 s |
| 130 km/h | 1.89 m | 106 ms | 0.10 | 94 g | 0.01 kJ | 389 and 389 kg | not quite at 9 s |
| 160 km/h | 2.21 m | 93 ms | 0.09 | 113 g | 0.00 kJ | 433 and 456 kg | 8.7 s |
| 200 km/h | 2.29 m | 71 ms | 0.16 | 366 g | 0.01 kJ | 471 and 511 kg | not quite at 9 s |

"Contact made" is what contact had added when the cars had come to a stop. As the fast wrecks then lay
jammed it went on making about 400 W, 1.4 to 3.4 kJ in nine seconds, under 0.13 % of the crash. That
was a fault and is repaired: at 130 km/h it had made 0.62 kJ after three seconds and now makes 0.01.
The recordings are from before the repair, and it changes nothing that can be seen in them.

In the 130 and 200 km/h wrecks something still swung on its last mount after nine seconds. Every pair came
apart, and nothing was through anything at any look. From 130 km/h on the engines come off. The
crush hardly grows from 160 to 200 km/h, because there is little left to crush in front of the seat that it
is measured at. That is when the hardest slowing jumps.

**Four cars at 80 km/h**, two against two and half a car's width out of line: they lay still after 6.3 s,
lost 72, 96, 34 and 34 kg, and came apart. Nothing crossed, and the energy is accounted for within 0.16 %.
Of what they came with, 44 % went into bent metal, 43 % into rubbing (much of it tyres that slide on
the road), 2 % into metal struck flat, and 12 % rang away.

## Where the energy goes

Share of what the cars came with, once the crash is over. (The slowest add up to a little more: 2.6 kJ are in
their springs from the start, because they carry the cars.)

| | Came with | Bent metal | Rubbing | Struck flat | Rang away | Still moving or sprung |
|---|---|---|---|---|---|---|
| Wall, 40 km/h | 106 kJ | 74 % | 13 % | 4 % | 5 % | 5 % |
| Wall, 56 km/h | 207 kJ | 70 % | 14 % | 8 % | 6 % | 3 % |
| Wall, 190 km/h | 2383 kJ | 51 % | 18 % | 21 % | 8 % | 3 % |
| Crushable block, 64 km/h | 268 kJ | 65 % | 17 % | 2 % | 5 % | 10 % |
| Pole, 32 km/h | 62 kJ | 71 % | 16 % | 1 % | 2 % | 10 % |
| Cart into the side, 62 km/h | 211 kJ | 32 % | 19 % | 0 % | 2 % | 47 % |
| Head-on, 20 km/h each | 52 kJ | 67 % | 14 % | 3 % | 12 % | 9 % |
| Head-on, 40 km/h each | 209 kJ | 68 % | 20 % | 4 % | 7 % | 3 % |
| Head-on, 60 km/h each | 471 kJ | 62 % | 22 % | 7 % | 7 % | 2 % |
| Head-on, 80 km/h each | 838 kJ | 60 % | 24 % | 9 % | 6 % | 1 % |
| Head-on, 100 km/h each | 1309 kJ | 59 % | 20 % | 13 % | 7 % | 1 % |
| Head-on, 130 km/h each | 2212 kJ | 57 % | 20 % | 15 % | 7 % | 1 % |
| Head-on, 160 km/h each | 3351 kJ | 54 % | 20 % | 17 % | 8 % | 1 % |
| Head-on, 200 km/h each | 5236 kJ | 49 % | 21 % | 19 % | 10 % | 1 % |

**Metal struck flat** is what two surfaces cannot spring back from when they meet hard. In a real car
it is an engine bay's housings being squashed. Here an engine is rigid, so that energy is taken
where they touch, up to what the metal there can hold. It is booked openly, and at high speed it is
too much of a stand-in for what should bend.

**Rubbing** looks too high. A detailed finite-element model of a midsize sedan at a wall puts sliding
at [about 3 % of 150 kJ](https://webthesis.biblio.polito.it/15776/1/tesi.pdf) (figure 4.8). The cause is not
known. The coefficient has been left at 0.3, because changing it to fit would hide that.

## What is wrong

| What you see | Why |
|---|---|
| The first blow at a wall is 31 g, real cars about 20 | Both rails start to fold at once, at their full peak |
| The engine's blow comes 15 to 20 ms late | Between 40 and 55 ms our front holds about half of what a real one does |
| The pole slows the car by 34 g at 14 ms; real cars about 16 g | The force on the pole climbs too fast, though its peak is right |
| The cabin meets the stopped engine too hard, seen when solved finer | What lies between them is too stiff, or missing |
| Dents from the side are 16 to 48 % too deep | The car, except at the window sill, where it is the mesh. The cause is not known |
| Metal does not tear, windows do not break | Not built yet |
| Hinges in rails up to 1.7 times too strong once formed | [Model error](../crash-solver.md#the-parts) |

## Speed

All eleven tests at every setting, four crashes each or more (three at the finest, from some repairs
earlier). The distances are averages: from real cars over the 26 numbers which those have too, and from the
finest setting over all 47. The cost is that of one core of this machine for each second that is simulated,
over the first 120 ms:

| Cells and steps | From real cars | From the finest | Wall at 56 km/h | Head-on at 100 km/h each |
|---|---|---|---|---|
| 15 cm, 48,000 a second | 21 % | | 202 s | 613 s |
| 25 cm, 16,000 a second | 16 % | 15 % | 52 s | 182 s |
| **35 cm, 16,000** | **17 %** | **16 %** | **39 s** | **125 s** |
| 50 cm, 16,000 | 24 % | 19 % | 25 s | 69 s |
| 25 cm, 8,000 | 26 % | 28 % | 39 s | 195 s |
| 35 cm, 8,000 | 32 % | 25 % | 28 s | 92 s |
| 50 cm, 8,000 | 29 % | 21 % | 16 s | 52 s |
| 35 cm, 4,000 | 45 % | 40 % | 22 s | 103 s |
| 50 cm, 4,000 | 44 % | 34 % | 11 s | 48 s |

- **The laws hold at every setting.** Nothing crosses and no energy appears, however coarse it is. (At 8,000
  steps the books of a car of 25 cm cells were 0.85 % off for one step, in which an engine lost 143 kJ
  against a wall at 190 km/h. The next step they were right again to 0.02 %.)
- **35 cm cells at 16,000 steps a second is the setting to make real time with.** It is as near to real cars and
  to the finest solution as 25 cm cells are, for two thirds of the cost.
- **8,000 steps are too few.** An earlier version of this page put cars of 50 cm cells at 8,000 steps level
  with the finest, 21 % from real ones. That was wrong. Small stand-in triangles, for brackets that have
  no surface of their own, had propped up the doors from within. They now sleep until their bracket falls off,
  and that car's doors dent half as deep again as real ones (1.5 times), and a pole slows it 3.5 times as hard.
- **It is the step, not the mesh.** The same 50 cm car at 16,000 steps dents 1.2 times as deep and the pole's
  blow is 2.1 times as hard. A step can only carry metal up to some stiffness, and what is stiffer is
  softened. With 16,000 steps but every part only as stiff as 8,000 can carry, the wrong answers come back.
  Beams, the webs in them and mounts all have a share in that, so there is no one part to repair.
- **Coarser still is not worth it.** Cars in 60 and 70 cm cells keep all their parts, crush as far
  (1.2 m each at 100 km/h, 0.6 m at the wall), and are only 3 to 10 % quicker.
- **Fewer steps save less than one would think**, in a head-on above all. Contact costs the most there, and that
  goes by how far surfaces move past each other, not by how many steps it takes.

How far that is from real time with four cores of this machine (virtual, at 2.1 GHz, and up to two times
faster or slower from hour to hour):

| | Wall at 56 km/h | Head-on at 100 km/h each |
|---|---|---|
| 25 cm, 16,000 a second | 28 times too slow | 102 times |
| 35 cm, 16,000 a second | 23 | 69 |
| 50 cm, 16,000 a second | 15 | 38 |
| 50 cm, 8,000 a second | 9 | 29 |

Those are the hardest 120 ms of a crash. Contact takes about three quarters of a head-on. No single
function stands out, so no single fix will do. Even in the part that one core must do alone, stopping what
would cross, no single piece of work is over 7 % of the whole.

`--example live` measures this on any computer. Here, with four cores, 35 cm cells and 16,000 steps (2,000
once it is quiet), a second of each crash takes:

| | Hardest 10 ms | First 150 ms | Once quiet |
|---|---|---|---|
| One car, wall at 56 km/h | 35 s | 20 s | 2.4 s |
| Two cars, head-on at 100 km/h each | 86 s | 58 s | 7.5 s |
| Four cars at 80 km/h each | 73 s | 58 s | 48 s, still colliding |

**Longer steps once it is quiet** (`calm=2000`, off unless asked for; [how it
works](../crash-solver.md)). The blow is over in 200 ms and a wreck takes seconds to come to rest, so most
of the wait is for things that hardly move. Two seconds of a crash with four cores:

| | 35 cm, 16,000 throughout | 2,000 while it is quiet | 50 cm, 8,000 throughout | 2,000 while it is quiet |
|---|---|---|---|---|
| Head-on at 100 km/h each | 80 s | 26 s | 26 s | 12 s |
| Wall at 56 km/h | 27 s | 10 s | 11 s | 5 s |

What it changes in the head-on, eight runs each way, one second long, in 35 cm cells:

| | 16,000 throughout | 2,000 while it is quiet |
|---|---|---|
| Crush, hardest slowing, time to stop | 1.279 m, 68 g, 93 ms | the same to the last digit, run by run |
| Bent and struck flat (kJ) | 967 ± 11 | 975 ± 11 |
| Rubbed (kJ) | 263 ± 11 | 260 ± 12 |
| Still moving after 1 s (kJ of 1,309) | 7 ± 3 | 12 ± 4 |
| Energy unaccounted for | 0.02 % | 0.02 % |

So wrecks go on trembling for longer. Four pairs in 50 cm cells that were left to settle lost the same weight of
parts each way, but came to rest after 4.2 to 5.2 s with even steps and after 5.9 to more than 9 s with long
ones. (That was before the boot's brackets, the battery and the radiator were held as they are in a real car,
which has calmed both.) Nothing crossed, at 100 and at 200 km/h each, until they had been dragged apart.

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
cargo run --release -p engine-crash-lab --example crash -- /tmp/suite/car/kit.model.json pile4 speed=80 ms=9000 rest=1 tow=1 check=320 out=/tmp/rec
```
