# The Kit sedan's crashes against real time (2026-12-28)

**One Kit sedan's worst step is 4.3 ms as the pages run it and 8.5 ms with surface contact on. Two crashing into each
other take 14.2 and 16.4 ms: about twice the 8 ms target.** On an NVIDIA L4, not in Chrome: the target's verdict is
Chrome's, and is not measured here.

Stock `kit_midsize` (481 nodes, 4,073 beams), 56 km/h a car, discrete contact, self-collision on, 2 kHz, one second,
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

**A trap.** The solver takes a route for cars apart until the host has read back that they touch
(`FramePlanner::set_vv_wide_seen`). A timer that never waits between frames keeps to it through the crash: 20 ms where
a live host takes 13. A fresh host's first frames also load kernels, over 100 ms at worst, which is not the physics.

To repeat: list the modules with `crash_pace_cuda --modules` (`--surface 0` and `1`), build with them in
`ENGINE_CUDA_EXPLICIT_MODULES` and nvcc 12.8, then run
`crash_pace_cuda --car local:DIR/kit_midsize/kit_midsize.pc --runs 4 --kernels` on the GPU with `RUBBLE_LOCAL_MODS` at
DIR's folder. Building every large module at once needs more than 15 GB of memory.
