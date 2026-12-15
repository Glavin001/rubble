#!/usr/bin/env bash
# From engine/. Build and check the trial or repeat controls on an existing
# export. The base hood trial still exercises the ordinary contact settings.
set -euo pipefail
root=${1:?usage: bash tools/vehicle-kit/front-trial.sh OUT [EXISTING_RIG]}
rig=${2:-$root/rig}
# Opt-in integrated experiment. Keep this separate from the standard car.
# Use the same FRONT_TRIAL on generation and replay of an export.
export FE_FLOOR_WELDS=0 FE_COVER_TENSION=0
if [[ ${FRONT_TRIAL:-base} == tension ]]; then
  export FE_COVER_TENSION=1 FRONT_TRIAL=floor
fi
if [[ ${FRONT_TRIAL:-base} == floor ]]; then
  export FE_FLOOR_WELDS=1 FRONT_TRIAL=retainer
fi
case ${FRONT_TRIAL:-base} in
  base) ;;
  fender|brace|rim|both-covers|full-cut|lip|micro|pitch|grips|retainer|tripod|seals|seam|receiver)
    export FE_COVER_RETAINER=0 FE_LAMP_SEATS=box FE_COVER_MICRO_FIT=0 FE_HOOD_PITCH_FIT=0
    export FE_HOOD_CORNER=0 FE_COVER_RELEASE=1 FE_COVER_TEAR=1 FE_COVER_SITE=front
    export FE_HOOD_LOCAL_FOLD=1 FE_HOOD_LATCH_TRAVEL=1 FE_HOOD_TRIBUTARY=layers
    export FE_COVER_TAB=patch FE_GRILLE_CONTACT=1 FE_COVER_SEAMS=1
    export FE_FENDER_TAB=1 FE_LAMP_TAB=1 FE_LAMP_FRAME=1 FE_MIRRORS=1
    export FE_RAIL_CRUSH=0 FE_RAIL_FOOTPRINT=0
    if [[ $FRONT_TRIAL != fender ]]; then
      export FE_HOOD_HINGE_BRACE=1 FE_COVER_BACKING=1 FE_COVER_PATCH_RELEASE=1
      export FE_HOOD_LIP_FIT=1 FE_FRONT_FACE_FIT=1 FE_HOOD_RIM=0
      if [[ $FRONT_TRIAL != brace ]]; then export FE_HOOD_RIM=1; fi
      export FE_COVER_FULL_CUT=0 FE_HOOD_RECEIVER=0
      if [[ $FRONT_TRIAL == full-cut ]]; then export FE_COVER_FULL_CUT=1; fi
      if [[ $FRONT_TRIAL == retainer ]]; then export FE_COVER_RETAINER=1; fi
      if [[ $FRONT_TRIAL == grips ]]; then export FE_LAMP_SEATS=paired; fi
      if [[ $FRONT_TRIAL == tripod ]]; then export FE_HUB_SEED_LINKS=tripod FE_SEAL_INWARD=hood; fi
      if [[ $FRONT_TRIAL == seam ]]; then export FE_LAMP_SEATS=seam; fi
      if [[ $FRONT_TRIAL == seals ]]; then export FE_SEAL_INWARD=hood; fi
      if [[ $FRONT_TRIAL == pitch ]]; then export FE_HOOD_PITCH_FIT=1; fi
      if [[ $FRONT_TRIAL == micro || $FRONT_TRIAL == pitch ]]; then export FE_COVER_MICRO_FIT=1; fi
      case $FRONT_TRIAL in
        lip|micro|pitch|grips|retainer|tripod|seam|seals) export FE_COVER_FULL_CUT=1 FE_HOOD_CORNER=1 ;;
      esac
      if [[ $FRONT_TRIAL == receiver ]]; then export FE_HOOD_RECEIVER=1; fi
      if [[ $FRONT_TRIAL == both-covers ]]; then export FE_COVER_SITE=1; fi
    fi
    ;;
  *) echo "FRONT_TRIAL must be base, fender, brace, rim, both-covers, full-cut, lip, micro, pitch, grips, retainer, floor, tension, tripod, seals, seam or receiver" >&2; exit 2 ;;
esac
export FE_HOOD_HEM=1 FE_HOOD_WEB=1 FE_FENDER_FIT=1 FE_LINER_RETURN=1
# The trial lamp layers turn with the whole housing. Set to 0 for the local frame control.
export FE_LAMP_FRAME=${FE_LAMP_FRAME:-1}
# Physical mirrors belong to the front assembly trial. Use 0 for the door-bound control.
export FE_MIRRORS=${FE_MIRRORS:-1}
# One effective rating per front cover site on new trials. Leave an existing
# export unclassified unless the caller explicitly selects its site policy.
if [[ $# == 1 ]]; then export FE_COVER_SITE=${FE_COVER_SITE:-front}; fi
export HOOD_REQUIRE_PATCHES=1
# Always establish a control even from a shell configured for the trial.
export RUBBLE_STATIC_GUARD=0 RUBBLE_WEIGHTED_SPLIT=0 RUBBLE_BUDGETED_SHIFT=0
bash tools/vehicle-kit/hood-trial.sh "$@"
root=$(cd "$root" && pwd)
if [[ $FE_FLOOR_WELDS == 1 ]]; then
  "${PY:-python3}" -I tools/vehicle-kit/floor_sections.py "$rig" --json --require-midsize-paths > "$root/floor.json"
fi
if [[ ${FE_HOOD_CORNER:-0} == 1 ]]; then
  "${PY:-python3}" -I tools/vehicle-kit/impact/detail/offset_corner.py "$rig" --require-fit > "$root/corner-fit.json"
fi
export KIT_CORNER_RIG
KIT_CORNER_RIG=$(cd "$rig" && pwd)
if [[ ${FRONT_TRIAL:-base} == tripod ]]; then
  python3 -I tools/vehicle-kit/front_pickups.py "$rig" > "$root/front-pickups.json"
fi
if [[ ${FRONT_TRIAL:-base} == retainer ]]; then
  python3 -I tools/vehicle-kit/lamp_seats.py "$rig" --retainer --out "$root/lamp-seats.json"
elif [[ ${FRONT_TRIAL:-base} == grips ]]; then
  python3 -I tools/vehicle-kit/lamp_seats.py "$rig" --paired --out "$root/lamp-seats.json"
elif [[ ${FE_LAMP_TAB:-0} == 1 && -f "$rig/audit/model.json" ]]; then
  python3 -I tools/vehicle-kit/lamp_seats.py "$rig" --out "$root/lamp-seats.json"
fi
if [[ ${FE_COVER_SITE:-0} == front || ${FE_COVER_SITE:-0} == 1 ]]; then
  cargo test --profile fast -p engine-softbody-authoring --test kit_bumper_sites -- --ignored --nocapture \
    2>&1 | tee "$root/bumper-sites.log"
  cargo build --profile fast -p engine-softbody-lab --example kit_pull
  pull=(--front-sites)
  if [[ ${FE_COVER_TEAR:-0} == 1 ]]; then
    pull=(--front-peel)
  fi
  if [[ ${FE_COVER_TEAR:-0} == 1 && ${FE_COVER_RELEASE:-0} == 1 ]]; then
    cargo test --profile fast -p engine-softbody-authoring --test kit_cover -- --ignored --skip grille_meets \
      2>&1 | tee "$root/cover.log"
    if [[ ${FE_GRILLE_CONTACT:-0} == 1 ]]; then
      cargo test --profile fast -p engine-softbody-authoring --test kit_cover grille_meets -- --ignored \
        2>&1 | tee "$root/grille.log"
    fi
  fi
  if [[ ${FE_FENDER_TAB:-0} == 1 ]]; then
    cargo test --profile fast -p engine-softbody-authoring --test kit_fender_tab -- --ignored --nocapture \
      2>&1 | tee "$root/fender.log"
    pull+=(--panels)
  fi
  python3 -I tools/vehicle-kit/pull_check.py "$rig" "${pull[@]}" --out "$root/bumper-pulls" \
    --binary "${CARGO_TARGET_DIR:-target}/fast/examples/kit_pull" | tee "$root/bumper-pulls.log"
fi
# Older exports may still have the door-bound drawing. Inspect the actual
# export when replaying one, and require both mirrors on a fresh trial.
if [[ -f "$rig/kit_midsize/kit_midsize_mirror_l.jbeam" || -f "$rig/kit_midsize/kit_midsize_mirror_r.jbeam" ||
      ( $# == 1 && $FE_MIRRORS == 1 ) ]]; then
  cargo test --profile fast -p engine-softbody-authoring --test kit_mirror -- --ignored --nocapture \
    2>&1 | tee "$root/mirror.log"
fi
if [[ -f "$rig/kit_midsize/kit_midsize_wheel_liner_FL.jbeam" || -f "$rig/kit_midsize/kit_midsize_wheel_liner_FR.jbeam" ||
      ( $# == 1 && ${FE_LINERS:-0} == 1 ) ]]; then
  cargo test --profile fast -p engine-softbody-authoring --test kit_liner -- --ignored --nocapture \
    2>&1 | tee "$root/liner.log"
fi
export KIT_CORNER_LOG="$root/corner.json"
export RUBBLE_STATIC_GUARD=1 RUBBLE_WEIGHTED_SPLIT=1 RUBBLE_BUDGETED_SHIFT=1 DAT_ENERGY=1
if [[ ${FE_COVER_MICRO_FIT:-0} == 1 ]]; then
  export KIT_REQUIRE_CARRY_V9=1 KIT_PAINT_HZ=250
  for hz in 60 2000; do
    KIT_PAINT_HZ=$hz cargo test --profile fast -p engine-softbody-authoring --test kit_bumper cover_carry_trace \
      -- --ignored --nocapture 2>&1 | tee "$root/carry-$hz.log"
  done
fi
cargo test --profile fast -p engine-softbody-authoring --test kit_bumper --test kit_corner_contact \
  -- --ignored --nocapture 2>&1 | tee "$root/corner.log"
python3 -I tools/vehicle-kit/front_check.py "$rig" --out "$root/guarded" --wall-contact \
  --binary "${CARGO_TARGET_DIR:-target}/fast/examples/crash_ref"
