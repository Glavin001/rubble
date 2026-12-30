#!/bin/sh
# Time-only attribution of one car's step (docs/measurements/car-step-floor.md): a
# scenario-matrix row's saved state replayed 20 frames under each ablation mask of the
# frame kernel's ablation module (`vehicle_lab --ab-ablate M:M2:SKIP`). Results under a
# mask are meaningless (the state diverges); only the wall ms a frame are read. From
# engine/, after the matrix's build (target/fast/examples/vehicle_lab):
#   scripts/gpu-lock.sh --limit 300 -- tools/car-step-floor/ablate.sh ROW "MASKS" [args...]
row="$1"; masks="$2"; shift 2
case "$row" in
  drive) args="--cars 1 --scenario tools/scenario-matrix/scenes/drive.json" ;;
  pile8) args="--cars 8" ;;
  pile32) args="--cars 32" ;;
  *) echo "row: drive|pile8|pile32"; exit 2 ;;
esac
# shellcheck disable=SC2086
exec target/fast/examples/vehicle_lab --mode gpu --measure mountain-perf --rockslide 0 --self-split 1 \
  --timing step --bit-exact 1 --car out/gen/kit_midsize_new $args \
  --from-fixture "out/scenario-matrix/kit_midsize/$row.fx" --ab-switch perf=0 --ab-frames 1 --ab-ablate "$masks" "$@"
