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
