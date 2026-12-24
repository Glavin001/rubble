# The crash solver

A CPU solver for crashes, written fresh beside the older soft-body one. Real parts and real
numbers go in: shape, gauge, steel grade, speed. How much a thing crushes, springs back,
tears or takes up comes out. Nothing is tuned to a crash.

- `crates/engine-crash`: the solver. It takes a plain model of sheets, members, joints and
  bodies, and knows nothing about vehicles. It depends only on `glam` and `serde`.
- `crates/engine-crash-lab`: builds things for it to break, checks the results and records them.
- `tools/crash-replay`: the page that plays recordings.

## What must hold

These are laws, not targets. The only allowance is computer rounding.

1. Nothing passes through anything, at any speed, angle or overlap.
2. Nothing fuses. Parted wrecks can always be pulled apart.
3. Energy is never created, and all of it is accounted for (`ledger.rs`).
4. Momentum and spin are kept.
5. Contact only pushes and rubs. Apart from friction the right amount for it to take is nothing.
6. No padding, no pushing back out, no memory of sides, no frozen or scaled motion, no step
   undone, no detail that depends on the camera.

Everything else is judged as a share of the right answer for that object, from the best source
there is: theory, then a real test of the same thing, then the same equations solved very
finely. Two errors are always reported apart: **solving error** (this against the same
equations solved finely) and **model error** (the finely solved answer against the truth).

## The parts

**Sheet metal** (`sheet.rs`). Triangles with a real gauge. The strain is a linear map of the
three edge products, so forces act along edges and momentum is exact. Metal that flowed is a
changed rest shape. The stress is followed at four depths, each with its own plastic strain,
hardening and rate, so stretching and bending share one yield.

**Bending** (`crease.rs`). The curvature of a triangle comes from the fold angles at its three
edges. It is exact for a cylinder on a regular mesh, and a coarse mesh folds at its edges with
the same work as a real hinge line.

**Positions** (`simd.rs`). The elements read positions as whole numbers of 1.9 nm, wrapped to
32 bits. Steel is so stiff that 32-bit floating positions a car's length from their origin
make it hum; whole numbers subtract exactly.

**Contact** (`contact/`). Nothing is crossed when a step starts and nothing is crossed when it
ends, so which side a thing is on is never in question.

1. *Find.* Patches of eight triangles near each other keep a list of close pairs, renewed only
   when the metal has moved far enough to matter.
2. *Push.* Within the true gauge a spring pushes the pair apart. All the springs that lean on a
   point share the stiffness the step can carry.
3. *Stop.* Before positions move, any pair that would still cross loses exactly its closing
   speed, equally and oppositely, together with every other pair it leans on. If that does not
   settle, the step is split at the first meeting and goes on from there.

Every pair has an energy account. What a spring or a stop takes from the motion goes in, and
no more than that ever comes back out. That is why contact takes and makes nothing.

**Step.** Explicit leapfrog. Stretching waves cross a triangle far faster than bending ones, so
where the step is too long only the *stretching* is made softer, by just enough. Bending,
yield stress and flow stay the metal's own. `Sim::softened` reports how much metal that is and
by how much.

What it costs, measured on two 300 mm square tubes of 1.2 mm steel meeting at 60 km/h a side
(`--example rates`; its 7 cm cells need 173 kHz for true stiffness):

| Step rate | Stretching softer by | Crushed by 40 ms | Energy in bent metal |
|---|---|---|---|
| 128 kHz and up | 1 to 2 times | 1.03 m | 60 % |
| 64 kHz | 7 | 1.08 m | 53 % |
| 32 kHz | 28 | 1.17 m | 38 % |
| 16 kHz | 110 | 1.24 m | 25 % |

So up to about seven times softer is close, and far beyond that metal turns rubbery. The
factor grows with the square of the step and falls with the square of the cell: 20 cm cells
need only 45 to 60 kHz to begin with.

## Checking it

```bash
cargo test --release -p engine-crash -p engine-crash-lab
```

- `engine-crash/tests/sheet_theory.rs`: stretch, droop, pitch, yield load, plastic moment and
  spin against textbook answers.
- `engine-crash-lab/tests/contact.rs`: tubes, sheets and hoods at up to 200 + 200 km/h and a
  stack squeezed flat. Every step's motion is asked by `crossing.rs`, which shares no method
  with the solver, whether anything crossed.

```bash
cargo run --release -p engine-crash-lab --example clash -- tubes speed=200 out=/tmp/rec
```

runs a scene, prints where the energy went and saves a recording.
