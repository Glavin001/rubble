# Lab 8 cars, late climb (Chrome, generated sedan, ledges)

Measured 2 December 2026 on the #183 build. The page was frame-locked (`record=1`) with `car=gen`
and `cars=8`, surface off, 548 nodes a car. That is the same configuration as the gate's `runConfig`.

## What climbs

Chrome's frame sits on a 12.6–13.3 ms plateau from simulated t 9 to 16. It then climbs in two steps,
both inside `explicit_frame`. The times below are simulated, because the page runs at about 0.65×
real time, so wall 24 s is sim ≈ 16.6 s.

- **t 16.5, +3 ms: car contact.** This step is not the giant list: with the list off
  (`fleetGiantList=0`), the same +2 ms jump appears. Per-dispatch cost from t 16 to t 17:

  | Pass | t 16 (ms) | t 17 (ms) |
  |---|---|---|
  | split levels | 1.04 | 2.73 |
  | fleet grids | 0.24 | 0.74 |
  | fleet pairs | 0.13 | 0.25 |

  More cars are resting against each other, and car 2's growing torn box may widen the grids. This
  is not separated yet, because the page fixtures hold positions relative to each car's origin.
- **t 19.5, +2 to 2.5 ms: torn triangles pass 64 m.** Car 2 tears at t 9, and seven of its
  collision triangles grow at about 9 m per simulated second. The longest is:

  | t | longest triangle (m) |
  |---|---|
  | 9 | 18 |
  | 16 | 36 |
  | 18 | 51 |
  | 19 | 61 |
  | 20 | 72 |
  | 22 | 97 |

  All seven pass the giant list's 64 m limit at about t 19.3, and the list falls back. From t 19.5,
  list-on and list-off frames are equal. Per-dispatch cost from t 19 to t 20:

  | Pass | t 19 (ms) | t 20 (ms) |
  |---|---|---|
  | fleet triangles/points | 0.73 | 1.52 |
  | walk | 0.73 | 1.36 |
  | listed prefix | 0.20 | 0.48 |
  | pairs' prefix | 0.23 | 0.49 |
  | pairs | 0.23 | 0.54 |

  No other car's triangle passes 2 m.

The content and the 64 m limit are unchanged. A lossless fix would keep listing triangles past
64 m. It can win back at most the list-on/list-off gap: about 2.3 ms on this run, and only after
t 19.3.

## Native rows

These are the `scenario-matrix` rows `lab8_t2`, `lab8_t16`, `lab8_t20` and `lab8_t26`, with
surface 0. The native trajectory differs from the page's: its fleet layout differs and page
fixtures cannot be replayed natively. Native does not show the climb:

| Row | Frame (ms) |
|---|---|
| `lab8_t18` | 17.4 |
| `lab8_t20` | 17.8 |
| `lab8_t26` | 18.0 |

## No-contact frame (native `lab8_t2`, checks on)

The timed span is 12.25 ms, of which the cars' own step is 5.41 ms. About 3.39 ms (28 %) of the
span is not the cars' own step:

| Pass | ms |
|---|---|
| fleet owners' parts | 1.33 |
| fleet grids | 0.74 |
| fleet triangles/points | 0.55 |
| fleet throttles | 0.22 |
| fleet pairs | 0.17 |
| fleet walk | 0.13 |
| fleet pairs' prefix | 0.13 |
| vv plan and bounds | 0.09 |
| fleet listed prefix | 0.04 |

Split levels (1.10 ms) also run with no contact to resolve. Chrome at t 2 shows the fleet passes
at about 3.2 ms of an 11 ms span.

## Reproduce

To save the states every 0.5 s:

```
vehicle-lab-record.mjs --probe --locked --ab 0 --abFrames 1 --abEvery 0.5 --abUntil 22 --abSaveAll L --abOut DIR "lab8:mode=mountain&terrain=ledges&car=gen&cars=8&bitExact=0"
```

To get the per-pass profile, use `--ab 4 --abProfile 1,3` instead. The gate row is `lab8-late` in
`peak-gate.sh`.

## The t 16 → 17 step (frame-locked page states, native)

The page's frame-locked states (`--locked`, surface off, 548 nodes a car) replay natively as rows
`lab8p_t14` … `lab8p_t20`. Each row copies `cars8_tT.00L.fx` to `STATES/lab8p_tT.fx`.
`T16_BOXES=1` with `--ab-profile` prints the following for the last frame:

- each owner's fleet box;
- each car's node box and core box, where the core is the nodes within 4 m of the median node;
- the car pairs whose nodes are within 0.3 m of each other;
- every hit as (triangle, point's car, node).

| t | frame ms | split levels ms | fleet grids ms (dispatches) | hits (owner: n) | cars with nodes < 0.3 m |
|---|---|---|---|---|---|
| 14 | 13.4 | 1.03 | 0.12 (6) | none | 0-2, 4-7 (torn pieces only) |
| 15 | 14.0 | 1.05 | 0.16 (8) | none | same |
| 16 | 14.2 | 1.02 | 0.52 (27) | none | same; cores of 0 and 6 within 0.5 m |
| 16.5 | 17.0 | 3.16 | 0.74 (34) | 6: 2 | + 0-6: 46 node pairs, no torn node |
| 17 | 17.1 | 3.03 | 0.74 (34) | 6: 3 | + 0-6: 82 |
| 17.5 | 17.3 | 3.61 | 0.75 (34) | 0: 4, 6: 3 | + 0-6: 72 |
| 18 | 17.6 | 3.45 | 0.73 (34) | 0: 3, 6: 1 | + 0-6: 56 |

**Every hit from t 16 to t 18 is between car 0 and car 6.**

- In each hit, a body node of one car (1.2 to 2.5 m from its median node) meets a triangle of the
  other car.
- Car 2's torn pieces produce no hit. They lie 8 mm from car 0's torn pieces from t 14 on.

**The levels climb is real contact.** Once the group of 8 has hits, a split levels dispatch costs
93 to 107 µs instead of 30 µs.

**The grids climb is not box size.**

- The grids pass scans each owner's fixed GRID_BUCKETS at a fixed cell. A dispatch costs 19.5 to
  22 µs throughout, while car 3's box grows from 101 m to 176 m.
- What grows is the number of steps that run the pass, from 6 to 34 a frame, as cars 0 and 6 close
  in.

All 28 owner-box pairs already overlap at t 14, because of the torn pieces. That is a constant cost
before the climb, not a part of it.
