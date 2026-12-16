#!/usr/bin/env bash
# From engine/. Build the combined trial into a fresh folder or verify an
# existing export against the same mechanical controls. No changes to lab defaults.
set -euo pipefail
root=${1:?usage: bash tools/vehicle-kit/hood-trial.sh OUT [EXISTING_RIG]}
[[ $# -le 2 && -f crates/engine-softbody/Cargo.toml ]] || { echo "Run from engine/ with OUT [EXISTING_RIG]" >&2; exit 2; }
if [[ -e "$root" ]]; then echo "Choose a new output folder" >&2; exit 2; fi
mkdir -p "$root"
root=$(cd "$root" && pwd)
if [[ $# == 2 ]]; then
  rig=$(cd "$2" && pwd)
else
  rig="$root/rig"
  export HOOD_REQUIRE_PATCHES=1
  FE_BUMPER_BRACE=1 FE_LOCAL_HOOD_LATCH=1 FE_HOUSING_DEPTH=1 \
  FE_COVER_FIT=1 FE_LAMP_APERTURES=1 \
  FE_HOOD_PATCHES=1 FE_HOOD_BUCKLE=1 FE_HOOD_FIT=1 FE_HOOD_FRACTURE=1 \
    cargo run --profile fast -p engine-softbody-lab --example vehicle_gen_rig -- \
      kit_midsize --out "$rig" --audit 2>&1 | tee "$root/export.log"
fi
python3 -I tools/vehicle-kit/audit.py "$rig" --part hood_outer_c > "$root/hood.json"
HOOD_JBEAM="$rig/kit_midsize/kit_midsize_hood.jbeam" HOOD_PULL_JSON="$root/pull.json" \
  cargo test --profile fast -p engine-softbody --test hood_rupture -- --include-ignored --nocapture \
  2>&1 | tee "$root/pull.log"
test -s "$root/pull.json"
HOOD_RIG="$rig" HOOD_PULL_JSON="$root/pull.json" \
  cargo test --profile fast -p engine-softbody-authoring --test kit_hood_release -- --ignored \
  2>&1 | tee "$root/paint.log"
test -s "$root/paint.json"
if [[ ${FE_HOOD_LOCAL_FOLD:-0} == 1 && ${FE_HOOD_LATCH_TRAVEL:-0} == 1 ]]; then
  cargo build --profile fast -p engine-softbody-lab --example kit_pull
  python3 -I tools/vehicle-kit/hood_hardware.py "$rig" --out "$root/hardware" \
    --binary "${CARGO_TARGET_DIR:-target}/fast/examples/kit_pull" | tee "$root/hardware.log"
fi
cargo build --profile fast -p engine-softbody-lab --example crash_ref
python3 -I tools/vehicle-kit/front_check.py "$rig" --out "$root/controls" \
  --binary "${CARGO_TARGET_DIR:-target}/fast/examples/crash_ref"
