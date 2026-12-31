#!/bin/sh
# Time one scenario-matrix row's saved state (out/scenario-matrix/kit_midsize/ROW.fx): the vehicle_lab
# A/B line and any profile lines; extra vehicle_lab args after the row. From engine/:
#   scripts/gpu-lock.sh --limit N -- tools/self-at-rest/row.sh ROW [args...]
row="$1"; shift
st=out/scenario-matrix/kit_midsize
case "$row" in
  drive) a="--cars 1 --scenario tools/scenario-matrix/scenes/drive.json" ;;
  tumble) a="--cars 1" ;;
  pile2) a="--cars 2" ;;
  pile8) a="--cars 8" ;;
  pile32) a="--cars 32" ;;
  apart*|clash*) n=$(echo "$row" | tr -dc 0-9); a="--cars $n --scenario $st/scenes/$row.json" ;;
  headon) a="--cars 2 --scenario tools/scenario-matrix/scenes/headon.json" ;;
  *) a="--cars 1 --scenario tools/scenario-matrix/scenes/$row.json" ;;
esac
# shellcheck disable=SC2086
"${LAB_BIN:-target/fast/examples/vehicle_lab}" --mode gpu --measure mountain-perf --rockslide 0 --self-split 1 \
  --timing step --bit-exact 1 --car out/gen/kit_midsize_new $a --from-fixture "$st/$row.fx" "$@" 2>&1 \
  | grep -E "A/B at|profile at|skips at|census|ablat|Error|panick|differ|listed|stats|builds|near list|words differ"
