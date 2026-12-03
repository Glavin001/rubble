# The ring's opening: why 110k bricks take 4 s to fall asleep

The Chrome row `ring-gen-approach-lock` (ring-impact-wide.md, last table) is over 8 ms a step until
t ≈ 2.2 s. The whole excess is the rigid step while the bricks fall asleep. This is a measurement only,
taken natively on Metal/wgpu, M3 Max, with `ring_opening_probe` (engine-world-lab). The setup is the
drive's ring (`drive_ring`: 110,440 bricks of 1 × 0.5 × 0.5 m, 25 kg) with the page's sleep (0.5 s
below 0.15 m/s and 0.15 rad/s; `ring_drive.rs`), no car and no ball, stepped from rest.

## 1. Per step: awake bodies, contacts and the rigid step's GPU ms

| t (s) | step GPU ms | awake | contacts | manifolds |
|---|---|---|---|---|
| 0.5 | 10.52 | 110,440 | 1,140,241 | 205,628 |
| 1.0 | 9.53 | 84,184 | 913,423 | 166,375 |
| 1.5 | 6.90 | 57,646 | 616,613 | 115,224 |
| 2.0 | 6.21 | 45,845 | 483,342 | 92,641 |
| 2.5 | 5.40 | 40,135 | 420,687 | 82,030 |
| 3.0 | 4.87 | 35,806 | 375,784 | 74,255 |
| 3.5 | 3.56 | 22,505 | 236,837 | 47,906 |
| 4.0 | 2.22 | 8,869 | 92,821 | 19,448 |
| 4.5 | 1.68 | 1,977 | 21,183 | 4,679 |
| 5.0 | 1.54 | 592 | 6,199 | 1,409 |
| 6.0 | 0 (nothing awake) | 0 | 0 | 0 |

**The curve is the awake count.** A fit over every step gives GPU ms = 1.67 + 0.086 × (awake / 1000),
with residuals within ±0.7 ms. Per awake brick that is 95 ns at 110k, 125 ns at 48k, 151 ns at 25k,
237 ns at 10k and 740 ns at 2.4k. The constant part grows as a share as the count falls: broadphase,
then the fixed passes. There are about 10 contacts per awake brick throughout. The rigid step fits
5.5 ms (8 ms minus the car's 2.5) at about **44k awake**, which this run reaches at t ≈ 2.2 s, as in
Chrome.

Kernel split (kernel replay, each dispatch timed alone):

| | step 45 (95k awake, 9.94 ms) | step 120 (46k awake, 6.01 ms) |
|---|---|---|
| `solve_primal_color_compact` (×36–40) | 4.47 ms (45 %) | 2.93 ms (49 %) |
| `solve_dual_compact` (×4) | 1.45 ms (15 %) | 0.55 ms (9 %) |
| `broadphase_query` | 0.85 ms (9 %) | 0.57 ms (10 %) |
| narrowphase (fresh + defer copy) | 1.41 ms (14 %) | 0.77 ms (13 %) |
| `persist_list_copy_persistent` | 0.54 ms (5 %) | 0.34 ms (6 %) |
| `sleep_island_gate` (×8) | 0.47 ms (5 %) | 0.28 ms (5 %) |

The broadphase phase stays at 0.6–1.1 ms at every awake count, down to 6k awake. It is most of the
fixed 1.67 ms.

## 2. Why the bricks stay awake

The bricks are not at rest. 83,177 of the 110,440 bricks reach the sleep speed at some point. **The
wall sinks into its own contacts:** each course drops about 8–9 mm more than the one below. The final
drop by course group (medians) is:

| courses | 0–4 | 5–9 | 10–14 | 15–19 | 20–24 | 25–29 | 30–34 | 35–39 |
|---|---|---|---|---|---|---|---|---|
| drop | 18 mm | 49 mm | 80 mm | 120 mm | 185 mm | 255 mm | 312 mm | 326 mm |

The sideways motion is small: outward up to about 20 mm (p90) and along the ring up to 45 mm (p90). The
top courses move at 0.2–0.4 m/s (median of the moving bricks) for 1–3 s. The last motion per brick is
at p50 1.1 s, p90 3.1 s and p99 3.9 s. The largest displacement is p50 71 mm, p90 263 mm and max 434 mm.

Each awake brick falls into one of three classes:

- **Moving**: at or above the sleep speed.
- **Dwell**: below the sleep speed, but its timer is under 0.5 s.
- **Held**: a sleep candidate that the island gate kept awake.

| t (s) | asleep | moving | dwell | held |
|---|---|---|---|---|
| 0.25 | 0 | 65,149 | 45,291 | 0 |
| 0.5 | 10,340 | 21,732 | 58,967 | 19,401 |
| 1.0 | 27,472 | 30,571 | 28,329 | 24,068 |
| 2.0 | 64,597 | 10,684 | 24,315 | 10,844 |
| 3.0 | 73,861 | 3,039 | 16,864 | 16,676 |
| 4.0 | 98,546 | 169 | 2,640 | 9,085 |

- **Dwell** is almost always the sleep time after real motion. At t 1.0 s, 28,276 of the 28,329 dwell
  bricks had moved, a median 0.13 s earlier. The 0.5 s (30 steps) is `solver.sleep_time`, set to 0.5 by
  `ring_drive.rs` (the page's `sleep`) and by the probes' `BR_SLEEP=1`. The ring's own definition has
  1e6 (no sleep).
- **Held** bricks are kept awake by the gate (`sleep_island_gate`):
  - **What revokes a candidate:** any awake non-candidate that touches it, whether moving *or still
    dwelling*.
  - **How far the revocation travels:** 8 rounds a step (`WgpuSim::sleep_island_rounds`, gpu.rs), in
    place, with quiet rounds on. Each round moves it at least one contact hop, and further depending on
    thread scheduling. The held bricks' hops to the nearest awake non-candidate are mostly 1–8. At
    2.5–3 s about 1.7k are 11+ hops away; that is the in-place multi-hop spread.
  - **Island size:** the gate does not wait on whole islands, but the islands are large. Each radial
    row is its own running-bond sheet around the whole ring (rows are 2 cm apart and do not touch), so
    there are 10 islands of 10k–19k bricks.
- **Re-waking is minor:** 2,052 bricks woke again (2,129 wakes).
- **The delay from a brick's last motion to its first sleep** is p10 0.58 s, p50 0.85 s, p90 1.80 s
  and p99 3.12 s, against the 0.5 s floor. 77k of 81k bricks slept past the sleep time plus 2 steps.
  The excess is the gate waiting on neighbours that are still moving or dwelling.
- **Bricks that never moved** (26,963) slept at p50 0.73 s and p90 1.28 s, not at 0.5 s: they were held.

## 3. Options, ranked by bound

**Lossless (the same results):**

1. **Broadphase over awake colliders only** while sleep events keep the resting table stale. The
   query runs over all 110k colliders every step: 0.6–0.9 ms. Bound: about 0.5 ms a step at 45k awake.
   It saves nothing at the 110k peak, where every brick is awake. This is the other session's file.
2. **A cheaper gate deciding the same.** `sleep_island_gate` costs 0.47 ms at 95k (8 dispatches) and
   0.28 ms at 46k. That is the bound. "Deciding the same" is ill-defined for the in-place gate, whose
   reach depends on scheduling (native runs differ: 0 vs 328 awake at 6 s).
3. **Work that motionless bricks do not need:** none is lossless. Held and dwell bricks still move
   slightly (dwell speed p50 0.05 m/s), so skipping their solve changes results.

**Labelled comparisons (each changes when bricks sleep, or the content; not adopted):**

| comparison | step GPU ms at 0.5 / 1.0 / 1.5 / 2.0 / 3.0 s | steps over 5.5 ms | last over 5.5 ms |
|---|---|---|---|
| as is (0.5 s, 0.15) | 10.07 / 7.82 / 6.21 / 5.70 / 4.30 | 140 | 2.75 s |
| sleep time 0.25 s | 7.78 / 5.91 / 4.73 / 4.12 / 3.18 | 82 | 3.72 s |
| sleep speed 0.30 | 9.65 / 6.12 / 4.16 / 3.40 / 1.73 | 85 | 1.43 s |

These are medians of each half second (the half second starting at the time shown).

- **Starting from the settled wall:** bricks laid at their equilibrium heights (about 8 mm lower per
  course), re-exported at the source. This removes the moving class, which is the root cause. Bound:
  everything asleep from about 0.5–0.6 s, so steps fit 5.5 ms after about 0.5 s.
- **Bricks starting asleep:** the step is at the 1.5–1.7 ms floor from the start. The wall then
  settles when it is touched.
- **No island gate (each candidate sleeps on its own timer):** the held class's cost is 1.7 ms at
  0.5 s, 2.1 ms at 1 s, 0.9 ms at 2 s and 1.4 ms at 3 s (held × 0.086 ms per 1k). It was not run: the
  gate's rounds have no setter.

Logs: engine/out/ring-opening-*.log, CSV per step in engine/out/ring-opening/ (gitignored).
