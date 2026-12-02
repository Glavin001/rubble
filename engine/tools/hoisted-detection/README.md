# Hoisted-detection measurement tools (docs/hoisted-detection.md)

Measurement only; nothing here is in the default build.

- `bounds.diff`: the TIME-ONLY bound switch `RUBBLE_HOIST_BOUND=MASK` (schedule and kernels; 1
  car-against-car detection on substep 0 only, 2 self-collision built on substep 0 and reused, 4
  the levels skipped). Apply on a scratch tree; results differ by design. `bounds.sh` (Mac, under
  one GPU lock) and `cuda-bounds3.sh TAG ROWS` (Modal, `RUBBLE_REPLAY_PERF_CLEAR/SET` mask the
  portable fixtures' own perf flags in `explicit_replay`) run the table of §1.
- `vehicle_lab` `HOIST_DUMP=FILE HOIST_DUMP_N=68 HOIST_DUMP_STEPS=1`: node positions a substep
  apart from a matrix state, with the template's triangles, contacters and contact points.
- `validity.rs`: `rustc -O --edition 2021 -o out/hoist-validity tools/hoisted-detection/validity.rs`,
  then `out/hoist-validity DUMP [2.5,5,10,25]`: displacement distributions, candidate counts by
  margin, rebuilds a frame for the exact oracle and three triggers (§2).
