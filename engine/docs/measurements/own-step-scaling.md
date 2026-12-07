# Own-step scaling: why 8 cars do not cost what 1 car costs

Question (2026-12-02): each car's own step runs in its own workgroup(s). On a GPU with idle cores,
the own step of 8 cars should cost about what 1 car costs. Does it, and if not, why?

The cars' own step is the self step (`SelfMember`, or the wide passes) plus self-collision's walk and
pairs.

## Rows

The `scenario-matrix` rows `own1` … `own32` are N identical generated sedans driving 8 m apart on
flat ground, never touching, at t 1.0, with surface contact off. They are the `apart` rows with
`surface: false`.

How to run them:

- **Make the states:** `run.sh --make own1 … own32`, then `matrix.py --make-portable own1 … own32`.
- **Mac profile:** `PROFILE_SPLIT=1 run.sh perf=0 ROWS`.
  - This uses the wide passes for 2 to 8 cars.
  - `EXTRA="--wide 0"` forces the one-workgroup-per-car step that lab8 runs.
- **CUDA profile:** `PROFILE_SPLIT=1 run.sh --cuda vvwide ROWS`.
  - The off half is the `SelfMember` path.
  - Set `THRESHOLD=1000` so that a slower half does not stop the run.

## Mac (M3 Max, Metal, native): flat

Path: `--wide 0`, one workgroup per car. µs per substep, except where marked; timed profile; frame is
the untimed wall time.

| cars | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| self step | 142.4 | 148.6 | 140.6 | 143.1 | 144.3 | 157.5 |
| self pairs | 12.8 | 12.8 | 13.9 | 20.4 | 33.0 | 50.9 |
| self walk (µs a frame, once) | 29 | 51 | 63 | 90 | 131 | 235 |
| members' hits | – | 12.0 | 14.7 | 14.8 | 15.0 | 14.9 |
| split levels | – | 12.3 | 12.5 | 12.7 | 13.3 | 13.5 |
| frame, ms | 4.44 | 5.77 | 6.01 | 6.51 | 7.52 | 8.66 |

- **The self step is flat from 1 to 16 cars** (142–149 µs) and only 10 % higher at 32. So the Mac does
  run the cars' workgroups side by side.
- **The 1 → 8 frame growth (+2.07 ms) is mostly not the own step.**
  - The own-step passes add 0.37 ms: pairs +0.26, walk +0.07, step +0.05.
  - The rest comes from the passes a fleet of two or more cars runs at all, whatever its size:
    - members' hits 0.50 ms;
    - split levels 0.43 ms;
    - fleet plan, walk, pairs and throttles about 1.1 ms (they run 1–2 times a frame even 8 m apart);
    - the gaps between about 300 empty dispatches.
- **Self pairs grow with the work.** Their grid is (most pairs of any car) × cars. From 8 cars on, the
  pass fills the GPU and costs about 1.2–1.6 µs per car per substep.
- **lab8_t2's self step (5.41 ms a frame, 159 µs per substep) is within 10 % of own8's (143 µs).** The
  lab's own step is 8 cars running side by side, plus its cars' heavier self-collision.
- **The wide passes are cheaper than one workgroup per car.** With the default schedule, one car on the
  wide passes costs 113 µs per substep (`explicit wide`, 3.83 ms a frame), against 142 µs for one
  workgroup per car. That is the known "members on the wide passes" item.

## T4 (CUDA): grows, because the cars' data outgrows the 4 MB L2

**Path: `SelfMember`** (`vvwide` off; `explicit_beams_selfsplit_member_vv_wide`, 2 launches a substep),
µs per substep:

| cars | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| self step (member) | 226.5 | 276.0 | 300.8 | 368.7 | 589.7 |
| self pairs | 18.4 | 24.5 | 38.6 | 70.0 | 131.8 |
| self walk | 7.1 | 8.3 | 11.0 | 15.7 | 26.2 |
| group levels | 10.7 | 12.4 | 13.1 | 14.5 | 15.3 |

- The fleet passes (plan, tests, front, post) cost 1.45 ms a frame at every N.
- `lab8_t2`'s member is 297 µs per substep, the same as own8's.

**The member kernel, from Nsight Compute** (`out/modal-profile/ownstep`, the long launch of a substep):

| cars | grid | L2 hit | DRAM bytes a launch | per car | SM busy |
|---|---|---|---|---|---|
| 2 | 40 × 512 | 99 % | 0.33 MB | 0.17 MB | 1 % |
| 8 | 40 × 512 | 81 % | 15.4 MB | 1.9 MB | 3 % |
| 32 | 40 × 512 | 69 % | 101 MB | 3.2 MB | 5 % |

**The cars do run side by side.** The grid is 40 blocks at every N. The SMs are 95–99 % idle, and the
time grows ×2.6, not ×16, from 2 to 32 cars.

**What grows is the latency of the member's dependent load chain** (stall: long_scoreboard).

- With 2 cars, the cars' data fits the T4's 4 MB L2 (99 % hits).
- From 8 cars it does not, so the chain's loads go to DRAM: 81 % hits at 8 cars, 69 % at 32.
- Per car, each launch moves 1.9–3.2 MB from DRAM.

**The Mac's last-level cache is far larger.** That is why the Mac stays flat to 16 cars and adds 10 % at
32.

**Bound** (no result changes; the work at its 2-car level of L2 hits):

| cars | member at 2-car speed | ms a frame on the T4 | share of the member |
|---|---|---|---|
| 8 | 301 → 226 µs | 2.5 | 25 % |
| 32 | 590 → 226 µs | 12.4 | 62 % |

**What does not cause it:**

- No loop over all cars, and no fleet-sized table walked inside a car's workgroup.
  - `selfsplit.slang`'s loops run over the car's own triangles, nodes and candidates.
  - The pairs and walk grids are (most of any car) × cars.
- No per-car dispatches: there are 69 member launches at every N.
- Barriers are the same per car.

## Chrome

Chrome runs on the same M3 Max, so it should be flat like native Metal. That is not measured here
(Chrome only sparingly).

The page comparison sets one car on the ring (2.5 ms) against lab8 (6–8.6 ms). It compares two
different paths and two different self-collision loads, not two car counts:

- the ring's car runs on the wide passes;
- the lab's cars each run in one workgroup, with crushed bodies.
