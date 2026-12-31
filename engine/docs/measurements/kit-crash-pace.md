# The Kit sedan's crashes against real time (2026-12-28)

**Measured again on 2026-12-31: one Kit sedan's worst step is 5.1 ms as the pages run it. Two crashing into each other
take 15.8 ms: about twice the 8 ms target, as main's own sedan does (15.4 ms).** On an NVIDIA L4, not in Chrome: the
target's verdict is Chrome's, and is not measured here.

## Main against this branch (2026-12-31)

Main (`bd524cf5e`) and the branch (`bc59a353a`) built apart, run in turn in one container on one L4, three times each,
three counted runs a time. Surface contact off, as the pages ship; 56 km/h a car, 2 kHz, one second, ms for each 1/60 s.

| Car | Engine | One car, wall: middle / worst | Two cars, half head-on: middle / worst |
|---|---|---|---|
| Main's `sedan` (548 nodes, 4,343 beams) | main | 3.41 to 3.44 / 4.26 to 4.29 | 13.01 to 13.09 / 15.39 to 15.51 |
| the same | branch | 3.38 to 3.43 / 4.21 to 4.26 | 12.92 to 13.01 / 15.37 to 15.49 |
| Kit sedan (534 nodes, 4,504 beams) | branch | 3.34 to 3.35 / 5.07 to 5.10 | 12.11 to 12.15 / 15.79 to 15.85 |

- The engine is no slower on main's car, and that car ends as long and as fast, to the centimetre.
- The pages' default car changes from main's sedan to the Kit sedan. A step costs less in the middle (0.1 ms for one
  car, 0.9 for two) and more at the impact (0.8 ms for one, 0.4 for two).
- With surface contact on the grown Kit sedan was not timed again: the build lacked those modules.

## The first measurement (2026-12-28)

One car's worst step was 4.3 ms with surface contact off and 8.5 with it on; two cars' 14.2 and 16.4.

Stock `kit_midsize` as it was then (481 nodes, 4,073 beams), 56 km/h a car, discrete contact, self-collision on, 2 kHz, one second,
GPU ms for each 1/60 s. Four counted runs, which agree within 0.1 ms but for one T4 run (5.3 ms where the rest give
4.9). The GPU's cars end as long and as fast as the CPU reference's, to the centimetre.

| Crash | Surface contact | L4 middle | L4 worst | T4 middle | T4 worst |
|---|---|---|---|---|---|
| One car, wall (S11) | off, as the pages ship | 3.3 | **4.3** | 3.6 | 4.9 |
| One car, wall (S11) | on | 6.4 | **8.5** | 6.7 | 9.4 |
| Two cars, half head-on (S08) | off, as the pages ship | 11.0 | **14.2** | 12.8 | 17.2 |
| Two cars, half head-on (S08) | on | 13.0 | **16.4** | 15.1 | 19.7 |

- The worst step is the impact's: 117 to 133 ms in.
- With `RUBBLE_VV_WIDE=0`, the browser's route, the L4 gives the same (4.3 and 14.1 ms).
- Two cars before they touch take 7.1 ms on the L4 with surface contact off, 11 once they do.
- With two cars, the cars' own step (`explicit_beams_selfsplit_member_vv_wide`) is 48 % of the time with surface
  contact off and 39 % with it on. The contact's levels are 16 to 20 %, the front's plan 8 to 10 %, the tests 8 to 9 %.
  [car-step-floor.md](car-step-floor.md) and [car-step-depth.md](car-step-depth.md) looked for a lossless multiple in
  that step on the generated sedan and found none.
- Turning surface contact off also turns off the wall rules that work on its records, so the "off" wall crash ends 1 cm
  shorter.

## Contact that lets nothing cross (velocity contact)

The discrete contact above lets two cars sink into each other: 14 to 85 edges of one stand through the other's skin
from 117 ms on, and 42 still do after a second. Continuous contact with the velocity response
(`DAT_RESPONSE=vel` on the CPU) lets none through, on the L4 too. **It is nowhere near real time there**: ms for each
1/60 s, the first quarter second of the crash, which holds the impact, the same with surface contact on and off to 2 %
but for one car's worst step.

| Crash (L4) | Before they touch | In the impact | Worst |
|---|---|---|---|
| One car, wall (S11), surface contact off / on | 12.5 / 14 | 32 to 200 / 41 to 267 | **200 / 267** |
| Two cars, half head-on (S08) | 17 to 18 | 430 to 475 | **475** |

- With two cars 92 % is the response's one kernel (`explicit_beams_split_ccvel_wide`): 2,471 rounds and 71,735
  iterations over the 15 frames, one after the other in one workgroup, some 55 µs an iteration.
- Even with nothing touching, its route costs 12 to 18 ms: past 8 ms before the first contact.
- One CPU core takes about 160 ms for the same 1/60 s of two cars (4.8 to 5.4 ms a step).
- The GPU port has neither the CPU's warm starts nor its relisting, so its cars are not the CPU's to the bit: speeds
  differ by up to 0.3 m/s with surface contact off, 0.9 m/s with it on, one car's length then by 13 cm.
- Run for a second, two cars stop with an error after the first quarter: the discrete pass's candidate list overflows
  (`VV_ROOM_MAX`). Not looked into.
- The module is not built (`SPLIT_WHICH` leaves out `ccvel`): it was added there for this measurement alone.

**A trap.** The solver takes a route for cars apart until the host has read back that they touch
(`FramePlanner::set_vv_wide_seen`). A timer that never waits between frames keeps to it through the crash: 20 ms where
a live host takes 13. A fresh host's first frames also load kernels, over 100 ms at worst, which is not the physics.

To repeat: list the modules with `crash_pace_cuda --modules` (`--surface 0` and `1`), build with them in
`ENGINE_CUDA_EXPLICIT_MODULES` and nvcc 12.8, then run
`crash_pace_cuda --car local:DIR/kit_midsize/kit_midsize.pc --runs 4 --kernels` on the GPU with `RUBBLE_LOCAL_MODS` at
DIR's folder. Building every large module at once needs more than 15 GB of memory.
