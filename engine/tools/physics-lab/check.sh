#!/usr/bin/env bash
# Small CPU checks for the capability checklist. No external assets or GPU.
# Continue after a failing suite, then propagate failure to the caller.
set -eu
cd "$(dirname "$0")/../.."
unset RUBBLE_LAB_OUT RUBBLE_LAB_PROBE_TIP_G RUBBLE_LAB_FAST_RIM BARS_V BARS_SELF BARS_BARE BARS_CC BARS_VC BARS_TRACE
unset DAT_PRESSURE DAT_EXACT DAT_RESPONSE DAT_RESTITUTE DAT_E_SELF DAT_E DAT_ITERS DAT_CCD DAT_ZONES DAT_PENALTY DAT_SUBSTEPS DAT_SOFT DAT_NOWARM
status=0
run_suite() {
    printf '\n== %s ==\n' "$1"
    shift
    cargo test --locked --profile fast "$@" --test-threads=1 || status=1
}
run_suite "Specimens, invariants and authoring guards" \
    -p engine-softbody-authoring --test host -- \
    invariants_small:: physics_lab:: damper_tear:: vehicle_lint::
run_suite "Connections, friction, articulation, pressure and wheel mechanisms" \
    -p engine-softbody --test host -- \
    contact_breaks:: explicit_surface_friction:: tension_yield:: explicit_jbeam_ext:: \
    explicit_jbeam:: explicit_bar:: vehicle_contact_work:: explicit_wheels2_shocks2:: --skip community
run_suite "Contact sweeps and independent elastic impulses" -p engine-softbody --lib -- explicit_contact::
run_suite "Contact points, rupture and tab ownership" \
    -p engine-softbody --test hood_rupture --test jbeam_tension \
    --test release_tab_group --test continuous_points --
run_suite "Section and crush mechanics" \
    -p engine-softbody-lab --test beam_yield_law --test section_beam_law --
DAT_ENERGY=1 run_suite "Elastic impact and energy" \
    -p engine-softbody-authoring --test contact_known_solutions -- --nocapture
DAT_RESPONSE=vel DAT_ENERGY=1 run_suite "Elastic impact and energy (velocity response)" \
    -p engine-softbody-authoring --test contact_known_solutions -- --nocapture
exit "$status"
