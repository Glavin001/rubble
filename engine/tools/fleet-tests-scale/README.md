# Fleet tests' measurement probes (fleet-tests-scale.md)

Throwaway measurement tools for `engine/docs/measurements/fleet-tests-scale.md` §1–§2, kept so
the numbers can be made again. Nothing here is built or run by default.

- `probe.diff`: a patch (kernels, layout, vehicle_lab) adding per-substep counters and
  per-owner set hashes to the fleet front in gAcc (`RUBBLE_FLEET_PROBE=1` appends their words;
  `AB_PROBE=frames` in vehicle_lab writes a CSV). Apply it on a scratch tree, then
  `probe.py ROW...` (under the GPU lock: `scripts/gpu-lock.sh --limit 300 -- python3
  tools/fleet-tests-scale/probe.py pile32`) and `analyze.py out/fleet-probe ROW...`.
- `vehicle_lab_dump.diff`: `AB_DUMP=file` in vehicle_lab, every node's world position after each
  of `AB_DUMP_N` frames of `AB_DUMP_STEPS` steps; `rigid.py FILE STEPS` then measures how far nodes
  move from their car's mean translation and from its best rigid motion.
- `labrun.py ROW SWITCH FRAMES [PATTERN]`: one matrix row's lab A/B, output filtered (e.g. with
  `FK_DEBUG=1 AB_EACH=1` for the kept candidates' control words).
