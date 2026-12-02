# Wide car step: the list and hits floor (2 December 2026)

Two lossless switches in the callers' second perf word shorten the critical chain of a
car's substep on the wide schedule (nodes, centred beams, centred nodes, beams, list,
walk, pairs, hits). Both give the same results bit for bit, and both are on by default
(`perf_flags2_default`). `RUBBLE_PERF_FLAGS2=<mask>` replaces the word. The lab page has a
control for each. A third switch was measured and removed (§1).

| bit | constant | pad bit | what |
|---|---|---|---|
| 4 (16) | (`PERF2_WIDE_HITS_NONE`, removed) | 14 (free) | §1 |
| 5 (32) | `PERF2_WIDE_RAYS_BESIDE` | 15 | wheel rays beside the drive context, not after it (§2) |
| 6 (64) | `PERF2_WIDE_HUB_SUMS` | 16 | the next step's hub beam sums on the list dispatch (§3) |

Tool: `tools/wide-floor/ab.sh ROW SWITCH` replays a matrix row's saved state natively, with
the switch on and then off in one process, and reports bit for bit and time.

## 1. No hit, no hits phase (`PERF2_WIDE_HITS_NONE`): closed, measured, removed

On a step with no self-collision hit, no pending break, no walk to record and no slide
nodes, the hits kernel's lane-0 phase only copies the drive's word. The switch skipped that
phase and its barrier, and started the next step's tyres at once.

- **Gain:** about 2 µs a substep, only for a car with no self hit. On the Mac (own1, timed)
  the hits pass fell from 0.77 to 0.70 ms a frame. On CUDA, drive was −2.4 % and own1
  −1.9 to −2.1 %.
- **Cost where the test never passes:** about +0.1 ms a frame, about 3 µs a substep. The
  lab's mountain car resting on the ledges has self hits on every step (see "Where the
  switches act" below). There the hits pass went from 0.99–1.03 to 1.13–1.14 ms a frame
  with this switch alone.
- **Cost in Chrome:** the test needs every lane to branch the same way, which Chrome's
  uniformity analysis cannot prove. The fix read the answer through `workgroupUniformLoad`,
  an extra barrier on every step, including the steps where the test fails.

It cost in the scene the Chrome gate judges and gained 2 µs elsewhere, so it was removed,
not kept off. The kernel function, its workgroup variable and the uniformize entry are gone.
The callers' bit 4 and pad bit 14 are free again.

## 2. Rays beside the context (`PERF2_WIDE_RAYS_BESIDE`)

In the list dispatch, the wheels workgroup (`wideWheelsApart`) ran three things in turn:
the drive context (8.2 µs), then the wheel rays (5.6 µs), then the bars and the tyres'
first part.

A wheel's rays read only the context's records, the frame and record 5.
`drvCtx(.., frameOnly = true)` stops at that point. With this switch, lane w computes the
frame alone and runs wheel w's rays. Meanwhile the wheel lanes compute the full context. A
vehicle whose wheels see bodies keeps its rays on the wheel lanes, as before. The rays,
their order and the tyre forces are the same.

**Deviation from the agreed design:** the design ran the rays as a workgroup per car on the
beams dispatch. That version (commit a46450f71) worked: list −0.19 ms a frame, beams time
unchanged. But it grew `explicit_beams_wide_beams` from 9384 to 14493 inlined lines,
against a budget of 10311 (`drvRays` 3330, the context 1598). The same overlap inside the
list dispatch stays within every ratchet.

On the Mac (own1, timed), the list pass falls from 1.13 to 0.90 ms a frame.

## 3. Hub sums ahead (`PERF2_WIDE_HUB_SUMS`)

`drvTyrePost` (on the hits dispatch) summed the beam forces on each hub node: 5.3 µs of the
hits chain. With this switch, idle lanes 64 + w of the wheels workgroup do those sums one
dispatch earlier (`driveHubSumsAhead`). They run only when the vehicle has no pending
beam, so the beams cannot change before the hits. The sums go into two new tyre records a
wheel (`TYRE_PRE_RECS` / `DRV_PRE`, from 8 to 10). `drvTyrePost` takes them, with the same
`drvForceFrom` arithmetic. A step with a pending beam stores a zero flag and sums as before.

**Layout change:** portable `VERSION` goes to 2. A version 1 state with raycast wheels still
replays: `portable::upgrade_v1_drive` lays its drive region out again at gMisc's end with
the new stride. A `.fx` state, which is sized exactly, is refused with "remake the fixture".

On the Mac (own1, timed), the hits pass falls from 0.82 to 0.56 ms a frame.

## Results

**The final default, perf2=96** (rays beside and hub sums, against neither). CUDA matrix,
Modal T4, 38 rows: the 36 rows below plus `lab1_t2` and `lab1_t6`, the lab's one-car
mountain. All 38 rows are bit for bit and none is slower.

| row | off ms | on ms | change |
|---|---|---|---|
| drive | 4.085 | 3.734 | −8.6 % |
| own1 | 4.130 | 4.041 | −2.2 % |
| own2 | 7.237 | 6.768 | −6.5 % |
| own4 | 8.621 | 8.084 | −6.2 % |
| own8 | 10.719 | 10.040 | −6.3 % |
| own16 | 15.567 | 14.995 | −3.7 % |
| own32 | 25.277 | 24.393 | −3.5 % |
| wall | 4.939 | 4.578 | −7.3 % |
| bricks | 4.378 | 4.154 | −5.1 % |
| rocks | 4.678 | 4.321 | −7.6 % |
| lab1_t2 | 3.780 | 3.761 | −0.5 % |
| lab1_t6 | 4.594 | 4.576 | −0.4 % |

headon, pile, derby, mountain20, clash, barrier, pole, wall_s, bricks_s and truss change by
less than 0.3 %. On the lab's mountain the two switches are neutral, as natively.

CUDA matrix (Modal T4, `run.sh --cuda SWITCH`, 36 rows). Every A/B in this table had all
36 rows bit for bit and no row slower. The coupled and rigid rows (wall, wall_s, bricks,
bricks_s, rocks, pole, barrier) are in the matrix.

Measured while the third switch existed:

| switch (off = the rest of the default) | drive | own1 | own8 | headon | pile8 | wall | bricks | bricks_s | rocks |
|---|---|---|---|---|---|---|---|---|---|
| perf2=32 | −5.2 % | −5.3 % | −5.0 % | −0.0 % | +0.1 % | −4.2 % | −2.1 % | −0.1 % | −4.5 % |
| perf2=64 | −2.8 % | −3.1 % | −1.7 % | +0.1 % | +0.0 % | −2.8 % | −3.5 % | +0.1 % | −3.4 % |
| perf2=16 (32 and 64 on) | −2.4 % | −1.9 to −2.1 % (2 reruns) | −0.6 % | −0.0 % | +0.0 % | +0.3 % | −1.1 % | −0.2 % | +0.6 % |
| perf2=112, all three | 4.100 → 3.670 ms (−10.5 %) | 4.105 → 3.970 (−3.3 %) | 10.703 → 9.982 (−6.7 %) | 14.648 → 14.642 | 22.152 → 22.157 | 4.930 → 4.595 (−6.8 %) | 4.430 → 4.116 (−7.1 %) | 13.636 → 13.578 | 4.742 → 4.397 (−7.3 %) |

The perf2=16 run's first pass read own1 at +2.4 %. Two reruns of the one-car rows read
−1.9 % and −2.1 %.

Mac (M3 Max, own1, time only, frame ms):

| perf2 | frame ms |
|---|---|
| 1 (old default) | 3.17–3.18 |
| 65 (hub sums) | 3.07–3.10 |
| 113 (all three, new default) | 2.95–2.99 |

That is −0.22 ms a frame. At about 34 substeps a frame, it is about −6.5 µs a substep:
from about 94 to about 87 µs untimed.

Rows with more than a few cars (pile, derby, mountain, clash) change by less than the
noise. Their critical chain is in the contact passes, not in the one-car chain that these
switches shorten.

## Where the switches act (and where not: the lab's mountain)

`WIDE_ACTIVITY=F` (vehicle_lab, with `--from-fixture`; `kernel_profile.rs`) counts, over F
frames of 34 steps:

- the pair list's builds. A build is a walk recorded, so the hits phase must run.
- the hits unit's words after each frame's last step (one step sampled a frame).

The rays switch acts on every step of a car with wheels when its wheels do not see bodies
(`wheelsHitBodies` off, the lab's default). The hub sums act on every step with no pending
beam.

| state | steps with a build | sampled steps with self hits | pending | `HITS_NONE` takes |
|---|---|---|---|---|
| own1, drive (t 1) | 3 % (the frame's first) | 0 % | 0 % | about 97 % |
| bricks (t 0.7) | 3 % | 70 % | 0 % | about 30 % at most |
| wall (t 0.1), rocks (t 1) | 3–6 % | 100 % | 0 % | about 0 % |
| lab mountain, ledges, 1 generated sedan, t 2 (in the air) | 3 % | 0 % | 0 % | about 97 % |
| lab mountain, t 4 / 6 / 8 (on the ledges) | 6 / 11 / 17 % | 100 % | 0 % | 0 % |

Mac, checks on (`RUBBLE_SHADER_CHECKS_OFF=0`), each dispatch timed apart (GPU ms a frame,
off then on):

- **Mountain t 6:** list 1.30–1.32 → 1.30–1.34. Hits 0.99–1.03 → 1.06–1.08.
  - Each switch alone: hits-none 1.13–1.14, rays beside 1.02–1.03, hub sums 1.02–1.04.
  - So on the ledges nothing gains. The hits-none test, which never passes there, costs
    about 0.1 ms a frame, about 3 µs a substep.
- **Mountain t 2:** hits about 0.1 ms lower (normalised by the nodes pass); list mixed.
- **bricks:** hits 1.06–1.15 → 0.81–0.82. List 1.15–1.23 → 0.93–0.94.
- **rocks:** list 1.16–1.21 → 0.96–1.03. Hits about the same.

Rays beside and hub sums shorten the wheels workgroup and the tyre tail. That pays only
where those are the dispatch's critical chain: a car driving, or a car at a rigid wall or
bricks. On the ledges, a car resting with self-contact on every step is critical elsewhere:
the list dispatch's other workgroups and the hits' lane-0 phase.
