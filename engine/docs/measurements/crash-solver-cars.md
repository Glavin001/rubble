# Whole cars in the new crash solver (2026-12-24)

The Kit's midsize sedan (`kit_midsize`), cut into 25 cm cells and stepped 16,000 times a second,
in the [crash solver](../crash-solver.md). 1,458 kg, 5,041 points, 391 lengths of rail and pillar.
Nothing in the solver or the car was adjusted to any number on this page.

**In short**

- **The laws hold.** Nothing crossed, nothing fused, and all energy is accounted for to 0.3 %, at up
  to 200 + 200 km/h.
- **The shape of the crash is right, to about a tenth.** At a wall the car crushes 1.06 (56 km/h) and
  1.03 (40 km/h) of what real ones do, and stops in 1.10 and 1.17 of the time.
- **Three things are wrong and known**: the first blow is too hard, a rigid tyre jams at 56 km/h,
  and metal does not tear yet.
- **It is far too slow.** On four 2.1 GHz cores it runs 17 times slower than real time at a wall and
  79 times slower in the worst head-on. The goal is faster than real time.

## At a wall, against real tests

![How hard a wall slows the car, against real tests](crash-solver-pulse.svg)

The real numbers are from nine crash tests of midsize sedans at 56 km/h and two at 40 km/h, by the
US road safety agency (`docs/crash-reference/nhtsa`), read at the same place on the car and filtered
the same way. Ours are six runs with the car moved by a hair, ± their spread.

| | 56 km/h | Real | 40 km/h | Real |
|---|---|---|---|---|
| Crush (m) | 0.708 ± 0.004 | 0.670 ± 0.045 | 0.496 ± 0.005 | 0.489, 0.475 |
| Stops after (ms) | 77 ± 6 | 70 ± 5 | 84 ± 2 | 75, 69 |
| Comes back at, share of its speed | 0.10 ± 0.01 | 0.14 ± 0.04 | 0.09 ± 0.01 | 0.11, 0.15 |
| Hardest slowing (g) | 58 ± 13 | 44 ± 4 | 35.1 ± 0.4 | 31.5, 34.1 |
| Mean force over the crush (kN) | 249 | 300 | 181 | 213 |

The real cars weighed about 1,660 kg with their dummies and instruments, the Kit weighs 1,458 kg, and
a lighter car should crush less. So the Kit's front is softer than the crush alone says: its mean
force is 0.83 and 0.85 of the real one.

### Two errors, apart

**Solving error** is this mesh and step against the same equations solved finely, here 15 cm cells
and 48,000 steps a second, the finest that could be run. **Model error** is that against real cars.

| Crush | Solving error | Model error |
|---|---|---|
| 56 km/h | 0.93 of the fine answer | 1.14 of real |
| 40 km/h | 0.96 | 1.07 |

The two partly cancel, so the default mesh looks a little better than it is. The fine mesh has not
fully settled either:

| Cell, steps a second | 56 km/h: crush (m) | stops (ms) | 40 km/h: crush (m) | stops (ms) | Core-seconds a second, 56 |
|---|---|---|---|---|---|
| 0.30 m, 16,000 | 0.778 ± 0.013 | 85 | 0.498 ± 0.006 | 78 | 32 |
| 0.25 m, 8,000 | 0.836 ± 0.008 | 104 | 0.531 ± 0.006 | 80 | 29 |
| **0.25 m, 16,000** | **0.708 ± 0.004** | **77** | **0.496 ± 0.005** | **84** | **40** |
| 0.25 m, 48,000 | 0.686 ± 0.014 | 87 | 0.487 ± 0.004 | 80 | 96 |
| 0.20 m, 16,000 | 0.780 ± 0.028 | 97 | 0.563 ± 0.002 | 81 | 61 |
| 0.15 m, 16,000 | 0.840 ± 0.021 | 110 | 0.558 ± 0.002 | 81 | 116 |
| 0.15 m, 48,000 | 0.763 ± 0.013 | 93 | 0.517 ± 0.003 | 77 | 210 |

- **Steps.** Three times as many change the crush by 2 to 3 %; half as many by 7 to 18 %. Finer cells
  need more: at 15 cm, 16,000 steps crush 8 to 10 % more than 48,000.
- **Cells.** Between 15 and 30 cm the crush moves by up to 13 %, and not evenly, because where a rail
  is cut decides where it folds.

## Head-on

Two of the car, meeting at the speed given on each side. After the crash both are dragged apart at 3 g.

| | 60 + 60 | 100 + 100 | 200 + 200 |
|---|---|---|---|
| Crossings, at every eighth step | 0 | 0 | 0 |
| Each car's crush (m) | 0.75 | 1.48 | 2.56 |
| Then dragged apart by (m) | 2.5 and 2.4 | 1.7 and 1.6 | 0.8 and 0.9 |
| Energy unaccounted for, at worst | 0.16 % | 0.24 % | 0.25 % |

In another 120 head-ons at 100 and 200 km/h, each a hair different, nothing crossed in their first 30 ms,
and the energy was at worst 0.22 % out.

They meet in the middle and both fold. At 60 the cabins hold; at 100 the fronts are gone up to the
windscreen and the doors buckle; at 200 nothing of either car in front of the rear axle is left whole.

## Where the energy goes

Share of the energy the cars came with, at the end of the recording:

| | Wall 40 | Wall 56 | 60 + 60 | 100 + 100 | 200 + 200 |
|---|---|---|---|---|---|
| Bending, folding, stretching metal | 68 % | 63 % | 59 % | 56 % | 47 % |
| Metal struck flat | 12 % | 18 % | 13 % | 18 % | 25 % |
| Rubbing | 13 % | 13 % | 23 % | 20 % | 18 % |
| Ringing that died away | 2 % | 1 % | 2 % | 2 % | 4 % |
| Still moving | 3 % | 3 % | 16 % | 6 % | 5 % |
| Taken or given by contact itself | 0 | 0 | 0 | 0 | 0 |

**Metal struck flat** is what two surfaces cannot spring back from when they meet hard. In a real car
it is an engine bay's housings and the sections of its beams being squashed. Here an engine is rigid
and a rail's section keeps its outline, so that energy is taken where they touch, up to what the metal
there can hold. It is booked openly and is not friction or damping, but it is a stand-in, and it is
too much: it falls to 13 % on the finest mesh, and sections that can flatten would take most of the
rest into bent metal.

**Rubbing** looks too high. A detailed finite-element model of a midsize sedan at a wall puts sliding
at [about 3 % of 150 kJ](https://webthesis.biblio.polito.it/15776/1/tesi.pdf) (figure 4.8). Ours hardly
depends on the mesh, on the step or even on the coefficient (0.1 in place of 0.3 took three quarters as
much, before struck metal was booked), and is spread over dozens of pairs of parts. The cause is not known. The coefficient has been left at
0.3, because changing it to fit would hide that.

## What is wrong

| What you see | Why | Goes away with |
|---|---|---|
| The first blow is too hard: 33 g at 12 ms, real cars about 20 | Both rails start to fold at once, at their full peak | Not known; crush boxes and tearing first |
| 57 g at 68 ms at 56 km/h; real cars about 25 | A front wheel jams between wall and sill and carries up to 180 kN. Its tyre is rigid | Tyres (phase 6) |
| Bumper covers and rails are drawn out like toffee | Metal and plastic do not tear | Tearing (phase 5) |
| The boot lid slides 10 to 17 cm forward at 56 km/h | Its latch and hinges are not finished | Phase 5 |
| Front doors come loose at 60 + 60 km/h, and all four tear off at 100 + 100 | Their hinges and latches hold what the law asks for (FMVSS 206), and let go at once past it. Whether real ones hold longer has not been checked | Phase 5 |
| The tail gapes: at 40 to 80 ms the boot lid and the rear bumper cover fold open from slowing down alone, already at 56 km/h | Not looked into; seen once the cars were drawn in their paint | Phase 5 |
| Seams at the dashboard beam and the rear cross member let go early | Not looked into | Phase 5 |
| Hinges in rails up to 1.7 times too strong once formed | [Model error](../crash-solver.md#the-parts) | Not planned yet |

## Speed

16 kHz, 25 cm cells, one crash alone on this machine (Xeon, 2.1 GHz, 4 cores). The result is the same
to the last bit on 1, 2 and 4.

| | One core | Four cores | Slower than real time by |
|---|---|---|---|
| Wall, 56 km/h | 4.4 s for 100 ms | 1.7 s | 17 |
| Head-on, 60 + 60 | 10.0 s for 120 ms | 4.1 s | 34 |
| Head-on, 100 + 100 | 15.1 s | 6.0 s | 50 |
| Head-on, 200 + 200 | 26.3 s | 9.5 s | 79 |

Four cores make it 2.4 to 2.8 times faster. With 35 cm cells and 8,000 steps a second, which costs some
accuracy, a wall is 7 times slower than real time and a 100 + 100 km/h head-on 22 times.

## Doing it again

From `engine/`:

```bash
python3 tools/crash-study/study.py run /tmp/study
```

```bash
python3 tools/crash-study/study.py draw /tmp/study docs/measurements/crash-solver-pulse.svg
```

```bash
cargo run --release -p engine-crash-lab --example car -- 0.25 /tmp/car
```

```bash
cargo run --release -p engine-crash-lab --example crash -- /tmp/car/kit.model.json headon speed=200 ms=300 frames=120 tow=3 from=100 check=8 out=/tmp/rec
```
