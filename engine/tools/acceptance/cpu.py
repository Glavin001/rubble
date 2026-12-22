"""Run a roadmap row's existing CPU controls. Passing qualifies only the printed tests."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from contracts import CHECKS
from crossing import strict_crossing
from projection import check_projection, render_contact
from replay import glazing, read, rim, uniform
import withdrawal
import bumper_sweep

ENGINE = Path(__file__).resolve().parents[2]
LAB = "physics_lab::bench::"
RUPTURE = LAB + "rupture::"
MATRIX = LAB + "specimen_matrix"
TAPS = "skin_point::contact::moving::simultaneous_probes_share_recoil"
WEIGHTED = RUPTURE + "kit_glazing::skin_load::exported_skin"
STOCK_STRIKES = RUPTURE + "kit_glazing::kit_second::exported"
KIT_GLASS = RUPTURE + "kit_glazing::intact_openings"
IMPACT = RUPTURE + "kit_glazing::kit_impact::"
ELASTIC = RUPTURE + "uniform::elastic::"
STREETS = {"facing::street_facing": "facing", "facing::refined_facing": "refined",
           "facing::light_facing": "light_facing", "two_facades::both_light": "both_light",
           "two_facades::both_street": "both_street",
           **{"two_facades::" + case: case for case in
              ("endpoint_street", "endpoint_light", "endpoint_refined")}}
SECOND = RUPTURE + "glazing_second::bare_passes_and_film_blocks"
BEARING = "loaded_bearing_early"
EDGE_LOAD = "spatial_bearing_early"
ROCKING = "world::crush::settlement::spatial_late_settlement"
REDIRECT = "stationary_pair_joins_striker_without_losing_first_contact"
SETTLEMENT = "world::crush::settlement::broken_wall_bears_dead_load_after_a_tilt"
RECOIL = "world::crush::tests::rocked_faces_rebound_on_the_bulk_period"
RELOAD = "boundary::equivalence::turning_reload_equivalence"
FAN = "boundary::equivalence::fan_reaction_equivalence"
PROGRESSIVE = "boundary::equivalence::progressive_reload_equivalence"
FASCIA = "boundary::equivalence::fascia_receives_contact"
FOLD = "boundary::equivalence::folding_reload_equivalence"
CONTINUED = "boundary::equivalence::continued_reload_equivalence"
# (Rust test target, exact test name). A missing entry is an instrumentation task.
TESTS = {
    "V1": [("host", RUPTURE + "orthogonal_edges_between_steps"),
           ("continuous_points", "free_strut_sweeps_panel_edge_only_while_intact"),
           ("lib", "explicit_contact::ccd::slide::tests::sliding_hood_does_not_pass_through_the_other_lamp"),
           ("continuous_backs_apart", "backs_apart_velocity_contact"),
           ("continuous_backs_apart", "backs_apart_offset_velocity_contact"),
           ("continuous_backs_apart", withdrawal.TEST),
           ("host", RUPTURE + "pressure::slow_pressure_and_release"),
           ("continuous_backs_apart", bumper_sweep.TEST),
           ("lib", "explicit_contact::ccd::rotation_tests::rigid_rotation_survives_scale_and_rank"),
           ("lib", "explicit_contact::ccd::rotation_tests::rotating_rod_loses_only_axial_energy"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::spinning_edges_lose_only_approach"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::unequal_triangle_and_point_share_speed"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::unsafe_candidates_never_commit"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::normal_fallback_preserves_angular_momentum"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::simultaneous_normals_preserve_free_strain"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::unilateral_active_sets"),
           ("tray_contact", "independent_normal_impulses"),
           ("tray_contact", "final_round_keeps_tangential_motion"),
           ("tray_contact", "final_round_rechecks_redirected_tray"),
           ("tray_relist", REDIRECT),
           ("tray_relist", "unreachable_catcher_stays_at_rest"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::unequal_four_rod_chain_keeps_transverse_strain"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::loaded_plate_releases_weaker_point"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::uncertified_groups_leave_state_unchanged"),
           ("lib", "explicit_contact::ccd::normal_zone::group::tests::release_then_reactivate"),
           ("lib", "explicit_contact::ccd::normal_zone::group::tests::full_chain_and_degenerate_controls"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::independent_full_chains_keep_free_motion"),
           ("continuous_points", "near_contact_requires_closure")],
    "V2": [("host", LAB + "sections::section_controls"),
           ("host", LAB + "sections::punch::straddle_fold_yield"),
           ("crush_rails", "crush_rails"),
           ("sedan_crush", "sedan_crush"),
           ("bumper_crest", "bumper_crest"),
           ("bumper_crest", "sloping_crest_clearance"),
           ("sedan_crush", "boundary::single_wall"),
           ("sedan_crush", "boundary::split_wall"),
           ("sedan_crush", "boundary::reflected_pair"),
           ("sedan_crush", "boundary::ordered_split_wall"),
           ("sedan_crush", "boundary::supported_split_wall"),
           ("sedan_crush", "boundary::supported_pair"),
           ("lib", "explicit_contact::ccd_vel::support::tests::unequal_masses_and_relisted_paths"),
           ("lib", "explicit_contact::ccd_vel::support::tests::sliding_or_rotating_features_need_the_coupled_solver"),
           ("lib", "explicit_contact::ccd_vel::support::tests::sustained_corner_pressure"),
           ("sedan_crush", "boundary::turning_wall"),
           ("sedan_crush", "boundary::turning_pair"),
           ("sedan_crush", "boundary::equivalence::turning_reload_work_bound"),
           ("sedan_crush", RELOAD),
           ("sedan_crush", CONTINUED),
           ("lib", "explicit_contact::ccd_vel::support::turning::tests::offset_impulse_preserves_force_moment_and_work"),
           ("lib", "explicit_contact::ccd_vel::support::turning::tests::finite_rotation_keeps_a_stationary_surface_passive"),
           ("lib", "explicit_contact::ccd_vel::support::turning::sweep::tests::turning_clearance_needs_the_whole_drift"),
           ("lib", "explicit_contact::ccd_vel::support::turning::sweep::tests::tangent_release_and_midstep_intrusion"),
           ("sedan_crush", FAN),
           ("sedan_crush", FOLD),
           ("sedan_crush", "boundary::light_split_wall"),
           ("lib", "explicit_contact::ccd_vel::support::turning::sweep::tests::grazing_arc_predicts_the_tangent_speed"),
           ("sedan_crush", PROGRESSIVE),
           ("sedan_crush", FASCIA),
           ("sedan_crush", "boundary::equivalence::kit_fascia_receives_contact")],
    "V3": [("host", "physics_lab::transfer::release_follows_extension_and_surviving_load_path"),
           ("host", "physics_lab::transfer::breakaway_chain_modes_and_scale"),
           ("host", LAB + "assemblies::bracket_reflection_and_subdivision_are_independent"),
           ("host", RUPTURE + "skin::a_failed_fitting_does_not_own_sheet_area"),
           ("attachments", "attachment_release"),
           ("kit_mounts", "kit_mounts"),
           ("bumper_mounts", "bumper_mounts"),
           ("corner_mounts", "corner_mounts")],
    "V4": [("host", "physics_lab::export::" + test) for test in (
        "reject_loss_of_intent_before_returning_a_truck", "both_skins_survive_physical_release",
        "paint_follows_each_fold_face")] + [("v4_panel","v4_panel")],
    "V5": [("soft", "explicit_wheels2_shocks2::shocks2_force_at_set_rates"),
           ("soft", "explicit_jbeam_ext::pressure_wheel_car_rolls_straight"),
           ("hub_drive", "hub_drive"),
           ("curb", "curb")],
    "V6": [("host", RUPTURE + "glazing_rotated_and_between_steps"),
           ("host", RUPTURE + "glazing_impact::compressed_tip_against_mobile_centre"),
           ("lib", "explicit_beams::brittle_impulse::tests::signed_trapezoids_match_fracture_work"),
           ("lib", "explicit_beams::brittle_impulse::tests::reversals_and_nonterminal_kicks_keep_the_point_law"),
           ("host", RUPTURE + "glazing_reference::convergence"),
           ("lib", "explicit_beams::brittle_impulse::tests::only_selected_brittle_links_integrate_the_last_kick"),
           ("host", RUPTURE + "glazing_impact::clearance_then_surface_impact"),
           ("lib", "explicit_contact::ccd_vel::work::tests::surface_impact_never_rebounds_twice_on_the_same_load"),
           ("lib", "explicit_contact::ccd_vel::work::surface::tests::reversal_reuses_one_impulse_and_requires_a_clear_sweep"),
           ("host", SECOND),
           ("host", KIT_GLASS),
           ("lib", "skin_point::tests::projection_and_flat_limit"),
           ("lib", "skin_point::tests::oblique_transfer_matches_motion_and_conserves_moment"),
           ("host", RUPTURE + "kit_glazing::curvature::affine_and_bowed_controls"),
           ("lib", "skin_point::contact::live_owner_and_earliest_surface"),
           ("lib", "skin_point::contact::moving::tilting_and_stretching_carrier"),
           ("lib", "skin_point::contact::moving::interior_crossing_and_near_miss"),
           ("lib", "skin_point::contact::moving::successive_impacts_follow_recoil"),
           ("lib", "skin_point::contact::joined::shared_edge_force_couple_at_touch"),
           ("lib", "skin_point::contact::joined::both_sides_track_the_same_moving_ridge"),
           ("lib", TAPS),
           ("lib", "skin_point::contact::moving::eight_points_drive_a_free_pane"),
           ("host", WEIGHTED),
           ("lib", "skin_point::weighted::tests::eccentric_load_preserves_force_couple_and_work"),
           ("lib", "skin_point::weighted::tests::rotating_offset_crosses_twice_between_clear_endpoints"),
           ("lib", "skin_point::weighted::tests::finite_face_and_first_arrival"),
           ("lib", "skin_point::weighted::tests::shared_recoil"),
           ("lib", "skin_point::weighted::tests::imported_earliest_and_release"),
           ("lib", "skin_point::weighted::tests::imported_nearer_frame_wins"),
           ("lib", "skin_point::weighted::tests::imported_nearer_pane_wins"),
           ("lib", "skin_point::weighted::tests::coplanar_sliding_is_not_a_strike"),
           ("lib", "skin_point::laminate::descriptor_roundtrip_and_invalid_supports"),
           ("lib", "skin_point::weighted::tests::imported_approach_still_clear_after_one_step"),
           ("lib", "skin_point::weighted::tests::imported_probe_with_separate_spring"),
           ("host", STOCK_STRIKES),
           ("lib", "skin_point::weighted::tests::spring::imported_spring_first_strike"),
           ("lib", "skin_point::weighted::tests::spring::imported_spring_reversal"),
           ("lib", "skin_point::weighted::tests::window::tempered_window_opens_but_frame_stays"),
           ("lib", "skin_point::weighted::tests::window::near_endpoint_strike_leaves_once"),
           ("lib", "skin_point::weighted::tests::window::swept_aperture_distinguishes_rim_from_diagonal"),
           ("lib", "skin_point::weighted::tests::window::reverse_yield_preserves_release_only_in_damaged_clone"),
           ("host", IMPACT + "live_release"), ("host", IMPACT + "strike_energy"),
           ("lib", "skin_point::weighted::tests::spring::loaded_pane_against_free_point"),
           ("lib", "skin_point::weighted::tests::spring::rounded_impulse_is_passive"),
           ("host", IMPACT + "windscreen_work")],
    "V7": [("host", RUPTURE + "tear_rotated_and_between_steps"),
           ("host", RUPTURE + "skin::partial_crack_keeps_a_load_path"),
           ("host", RUPTURE + "puncture::both_sides_stop_a_later_probe"),
           ("host", RUPTURE + "uniform::retained::original_sectors_survive_each_uniform_launch"),
           ("host", RUPTURE + "uniform::retained::both_lips_receive_impulse_and_gap_is_free"),
           ("host", RUPTURE + "uniform::retained::sector_impulse_matches_three_weight_plate"),
           ("host", RUPTURE + "uniform::retained::moving::intact_contact_unchanged"),
           ("host", RUPTURE + "uniform::retained::moving::simultaneous_tips_are_not_an_isolated_strike"),
           ("host", RUPTURE + "uniform::retained::moving::moving_lips"),
           ("host", RUPTURE + "puncture::rim_probe::gentle_control"),
           ("host", RUPTURE + "puncture::rim_probe::live_diagonal"),
           ("host", RUPTURE + "puncture::rim_probe::pressure_on_live_diagonal"),
           ("host", RUPTURE + "uniform::retained::bent_probe"),
           ("lib", "torn_patch::flight::bend::tests::offset_rotating_plane"),
           ("host", RUPTURE + "uniform::retained::stock_truss_and_retained_coverage"),
           ("host", RUPTURE + "uniform::base::first_rear_strike_matches_reduced_mass"),
           ("host", RUPTURE + "uniform::base::first_tear_follows_plastic_travel"),
           ("host", ELASTIC + "isolated_tip_impulse"),
           ("host", ELASTIC + "reject_an_unhandled_response_before_stepping"),
           ("host", ELASTIC + "local_tensile_onset"),
           ("host", ELASTIC + "light_control"),
           ("host", ELASTIC + "hard_trial"),
           ("host", ELASTIC + "released_material_receives_two_impulses"),
           ("lib", "torn_patch::flight::truss::tests::equal_edges_exchange_velocity_and_conserve_work"),
           ("lib", "torn_patch::flight::truss::tests::limit_rebound_by_both_work_measures")],
    "V8": [("sedan_crush", "pileup::opening"),
           ("sedan_crush", "pileup::follower::additional_hit"),
           ("sedan_crush", "pileup::follower::moving_hit"),
           ("lib", "explicit_contact::ccd_vel::support::turning::moving::tests::turning_point_loads_free_face"),
           ("lib", "explicit_contact::ccd_vel::support::turning::moving::tests::finite_witnesses"),
           ("lib", "explicit_contact::ccd_vel::support::turning::moving::tests::perpendicular_edges_share_impulse"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::shared_diagonal_transmits_one_load"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::coincident_support_requires_identical_load_and_both_clearances"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::independent::independent_chain_does_not_erase_strain"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::independent::redirected_load_requires_a_new_group"),
           ("lib", "explicit_contact::ccd::zone_work::tests::repeated_projection_counts_only_incremental_work"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::independent::pressed_chain_keeps_transverse_strain"),
           ("sedan_crush", "pileup::follower::first_compression"),
           ("sedan_crush", "pileup::follower::pressed_hit"),
           ("sedan_crush", "pileup::chain::torn_skin_first_release"),
           ("sedan_crush", "pileup::chain::torn_skin_compression"),
           ("lib", "explicit_contact::ccd_vel::pressed::stalled_open_bounds_preserve_flight_and_forbid_local_gain"),
           ("sedan_crush", "pileup::chain::refined_skin_compression"),
           ("sedan_crush", "pileup::chain::eight_sedans"),
           ("lib", "explicit_contact::ccd_vel::work::surface::edge_return::free_edge_reversal_has_zero_centred_work"),
           ("lib", "explicit_contact::ccd_vel::work::surface::edge_return::returning_edges_require_clear_corners_and_no_physical_radius"),
           ("lib", "explicit_contact::ccd_vel::work::surface::edge_return::old_pressure_does_not_launch_free_edges"),
           ("kit_unstruck", "parallel_rods_share_according_to_area"),
           ("kit_unstruck", "suspension_load_control"),
           ("kit_unstruck", "stock_unstruck"),
           ("sedan_crush", "pileup::chain::before_followers"),
           ("sedan_crush", "pileup::chain::deformable_before_followers"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::loaded::layered_bumper_preserves_strain_and_balances_each_interface"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::loaded::loaded_velocity_certificate_distinguishes_overpush_from_release"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::independent::coupled_load_preserves_both_strain_modes"),
           ("lib", "explicit_contact::ccd::normal_zone::tests::loaded::finite_travel_cannot_unload_a_remote_stack"),
           ("sedan_crush", "pileup::chain::deformable_chain")],
    "B1": [("analytic_benchmarks", "b2_cantilever_matches_euler_bernoulli"),
           ("analytic_benchmarks", "b4_sudden_support_loss_doubles_the_overload_gradual_does_not"),
           ("support_release", "support_release_can_overload_a_surviving_joint"),
           ("floor_bays", "floor_bays")],
    "B2": [("transfer", "moving_the_strike_moves_the_break"),
           ("transfer", "contact_alone_does_not_require_failure"),
           ("transfer", "route_controls"),
           ("wall_lanes", "wall_lanes"),
           ("wall_lanes", "walk_through_breach"),
           ("crushed_contact", "crushed_faces_do_not_let_whole_blocks_cross"),
           ("crushed_contact", "failed_joint_supports_a_sustained_press"),
           ("debris_rest", "loose_stack_transmits_weight_after_impact"),
           ("debris_rest", "a_loose_block_tips_only_beyond_the_support_edge"),
           ("stress_lib", RECOIL),
           ("stress_lib", SETTLEMENT),
           ("stress_lib", "world::crush::settlement::falling_corner_cannot_spend_more_than_gravity_supplies"),
           ("wall_lanes", BEARING),
           ("stress_lib", "world::crush::wedge::distributed_pressure_uses_the_patch_centroid"),
           ("wall_lanes", "volume::transported_core_is_inside_the_measured_start_pose"),
           ("stress_lib", "world::crush::wedge::uniform_pressure_resists_only_the_volume_rate"),
           ("stress_lib", "world::crush::settlement::bulk_pressure_tilted_release"),
           ("stress_lib", "world::crush::wedge::rolling_at_constant_load_resists_both_axes"),
           ("stress_lib", "world::crush::wedge::rolling_wedge_uses_the_moving_edge_tangent"),
           ("stress_lib", "world::crush::settlement::geometric_tilted_release"),
           ("stress_lib", "world::crush::settlement::fully_seated_volume_potential_has_negative_rolling_stiffness"),
           ("stress_lib", "world::crush::settlement::spatial_pressure_restores_both_tilts"),
           ("stress_lib", "world::crush::tests::spatial_gradient_and_handover"),
           ("stress_lib", "world::crush::settlement::spatial_dead_load"),
           ("stress_lib", ROCKING),
           ("wall_lanes", EDGE_LOAD),
           ("stress_lib", "world::crush::rebound::slack_until_reload"),
           ("stress_lib", "world::crush::spatial::tests::first_loaded_region_sets_bearing_onset"),
           ("stress_lib", "world::crush::spatial::tests::rocking_seats_an_edge_before_mean_closure"),
           ("stress_lib", "world::crush::rebound::receded_tip_carries_no_damping"),
           ("stress_lib", "world::crush::rebound::damping_starts_at_bulk_closure"),
           ("stress_lib", "world::crush::rebound::half_width_press_integrates_only_the_engaged_interval"),
           ("wall_lanes", "released_bearings")],
    "B3": [("skybridge", "walkway_hangs_on_its_bearings"),
           ("transfer", "both_simultaneous_strikes_transfer_load"),
           ("landing", "slab_lands_on_both_seats")],
    "B4": [("analytic_benchmarks", "b1_bond_tension_failure_force_and_fracture_energy"),
           ("analytic_benchmarks", "b1_bond_shear_mohr_coulomb_failure_force"),
           ("failure_laws", "rebar_holds_cracked_concrete_together_until_it_ruptures"),
           ("failure_laws", "steel_absorbs_its_large_fracture_energy_brick_shatters_cheaply"),
           ("facade", "facade_capacity_and_locality")],
    "B5": [("principles", "a_box_set_down_flat_rests_at_the_exact_static_equilibrium"),
           ("principles", "a_block_below_the_friction_angle_sticks_without_creep"),
           ("principles", "a_block_above_the_friction_angle_slides_at_the_coulomb_acceleration"),
           ("principles", "a_sliding_block_stops_after_the_coulomb_distance"),
           ("aftermath", "rests_until_second_collision")],
    "X1": [("rail_support", "rail_impulse_shears_only_the_weak_support"),
           ("rail_support", "moving_face_exchanges_energy_before_shear"),
           ("rail_support", "landing::rigid_strike_records_the_panel_reaction_once"),
           ("rail_support", "landing::offset::mirrored_dents_follow_the_point_of_contact"),
           ("sedan_crush", "crossover::sedan_under_canopy"),
           ("sedan_crush", "crossover::brackets::bracket_overload_distinguishes_tension_and_compression"),
           ("sedan_crush", "crossover::brackets::stepped_bay_breaks_only_the_overloaded_bracket"),
           ("lib", "explicit_contact::ccd_vel::precise::many_small_hits_transfer_their_full_momentum"),
           ("lib", "explicit_contact::ccd::rotation::translated_rod_preserves_momentum_about_a_sub_ulp_centre"),
           ("sedan_crush", "crossover::footing::first_strike")],
    "G1": [("determinism", "repeated_runs_are_bit_identical")],
    "B6": [("fracture_fx", "contact_chips"),
           ("fracture_fx", "reject_missing_stale_or_skipped_contact_frames"),
           ("fracture_fx", "enabling_after_break_does_not_replay_a_hit")],
    "B7": [("topple", "hinge_line_and_kerb"), ("topple", "charges_cut_the_tower_free_to_tip"),
           ("storeys", "floors_fail_in_sequence")],
    "B8": [("transfer", "outside_reach_there_is_no_transfer"),
           ("transfer", "moving_the_strike_moves_the_break"),
           ("spread", "falling_panel_crosses_gap"),
           ("two_buildings", "street_transfer"),
           ("two_buildings", "work_quadrature"),
           ("street_cascade", "facing::light_facing"),
           ("street_cascade", "facing::street_facing"),
           ("street_cascade", "facing::refined_facing"),
           ("rigid_spin", "free_debris_has_no_rotational_energy_source"),
           ("stress_lib", "world::crush_front::tests::threshold_section_tracks_only_the_overloaded_part_of_a_wedge"),
           ("fresh_face", "fracture_work_only_follows_the_loaded_section"),
           ("street_cascade", "two_facades::ten_thousand_releases_preserve_the_uncut_column_and_free_fall"),
           ("street_cascade", "two_facades::opposed_hits_preserve_both_donors_even_when_the_net_vanishes"),
           ("street_cascade", "two_facades::both_light"),
           ("street_cascade", "two_facades::both_street"),
           ("street_cascade", "two_facades::tensile_release_at_the_reached_pose"),
           ("street_cascade", "two_facades::endpoint_light"),
           ("street_cascade", "two_facades::endpoint_street"),
           ("street_cascade", "two_facades::endpoint_refined")],
}
LIMITS = {
    "V6": {"range": {"RUBBLE_LAB_PROBE_TIP_G": "10"},
           "phases": {"RUBBLE_LAB_PROBE_TIP_G": "10"},
           "second": {"RUBBLE_LAB_PROBE_TIP_G": "10"}},
    "V7": {"range": {"RUBBLE_LAB_FAST_RIM": "1"}, "sheet": {"RUBBLE_LAB_PLAIN_SHEET": "1"}},
}


def follower_issues(runs):
    if [(r["side"], round(1000*r["gap"], 3)) for r in runs] != [(0,100), (1,100), (0,150), (1,150)]:
        raise ValueError("incomplete follower trials")
    issues = []
    for trial in runs:
        frames = trial["frames"]
        if [f["step"] for f in frames] != list(range(37)):
            raise ValueError("missing follower samples")
        if frames[0]["work"] != 0 or frames[0]["ledger"] != 0:
            raise ValueError("nonzero initial follower work")
        for frame in frames:
            if (not all(math.isfinite(frame[k]) for k in ("work", "ledger", "moving_work"))
                    or abs(frame["work"] - frame["ledger"]) >= .01):
                raise ValueError("inconsistent follower work")
            if not isinstance(frame.get("groups"), list):
                raise ValueError("missing projection audit")
            for group in frame["groups"]:
                cars = [frame["live"], frame["opponent"], frame["third"]]
                if trial["side"]:
                    cars[0], cars[1] = cars[1], cars[0]
                check_projection(group, cars)
            for key in ("hits", "held_hits", "front_hits"):
                if not isinstance(frame.get(key), list):
                    raise ValueError("missing offset crossing audit")
                for hit in frame[key]:
                    if not strict_crossing(hit["xyz_m"]):
                        raise ValueError("reported crossing misses the finite triangle")
        front = [f for f in frames if f["front_hits"]]
        if front:
            issues.append(f'Leader {1+trial["side"]}, {trial["gap"]*1000:.0f} mm gap: '
                          f'front offset crossings in {len(front)} of {len(frames)} samples, first at {front[0]["step"]/2:g} ms')
        hits = [f for f in frames if f["hits"]]
        if hits:
            issues.append(f'Leader {1+trial["side"]}, {trial["gap"]*1000:.0f} mm gap: '
                          f'rear offset crossings in {len(hits)} of {len(frames)} samples, first at {hits[0]["step"]/2:g} ms')
        gain, step = max((b["work"] - a["work"], -b["step"]) for a, b in zip(frames, frames[1:]))
        if gain > .0001:
            issues.append(f'Leader {1+trial["side"]}, {trial["gap"]*1000:.0f} mm gap: '
                          f'contact added {gain:.6f} J at {-step/2:g} ms')
    return issues


def run(folder, target, name, label, settings):
    env = {k: v for k,v in os.environ.items() if not k.startswith(("V8_SKIN_OUT", "RUBBLE_LAB_", "RUBBLE_BRITTLE_IMPULSE", "DAT_", "BARS_", "STRESS_METHODS"))}
    cmd = ["cargo", "test"]
    components = ("crush_rails", "attachments", "kit_mounts", "bumper_mounts", "corner_mounts", "v4_panel", "hub_drive", "curb")
    structures = ("floor_bays", "landing", "storeys", "spread", "two_buildings", "facade", "aftermath")
    authoring = ("host", "continuous_backs_apart", "sedan_crush", "kit_unstruck", "bumper_crest", *components)
    if target in ("sedan_crush", "kit_unstruck", "continuous_backs_apart", "kit_mounts"):
        env = {k:v for k,v in env.items() if not k.startswith(("RIG_", "FE_", "KIT_"))}
        import stock_vehicle
        env["KIT_CORNER_RIG"] = stock_vehicle.prepare(folder, env)
    if target in ("bumper_mounts", "corner_mounts"):
        env = {k:v for k,v in env.items() if not k.startswith(("FE_", "KIT_"))}
        env.update(FE_COVER_SITE="front", FE_COVER_RELEASE="1", FE_COVER_SEAMS="1",
                   FE_COVER_TAB="patch", FE_COVER_BACKING="1", FE_LAMP_TAB="1",
                   FE_FENDER_TAB="1", FE_COVER_FIT="1", FE_COVER_TEAR="1")
        if target == "corner_mounts":
            env.update(FE_HOOD_LOCAL_FOLD="1", FE_LOCAL_HOOD_LATCH="1",
                       FE_HOOD_LATCH_TRAVEL="1")
    if name.startswith(IMPACT) or name in (KIT_GLASS, WEIGHTED, STOCK_STRIKES):
        env = {k:v for k,v in env.items() if not k.startswith(("FE_", "KIT_"))}
    if name == STOCK_STRIKES:
        env["V6_ENFORCE_STOCK"] = "1"
    if target == "rail_support":
        cmd += ["--locked", "--profile", "fast", "-p", "engine-fracture", "--test", target]
    elif target in (*authoring, "soft", "lib", "continuous_points", "tray_contact", "tray_relist"):
        crate = "engine-softbody-authoring" if target in authoring else "engine-softbody"
        cmd += ["--locked", "--profile", "fast", "-p", crate]
        cmd += ["--lib"] if target == "lib" else ["--test", "host" if target == "soft" else target]
        if target == "continuous_backs_apart":
            env["EDGE_CONTACT"] = "1"
    else:
        if target == "street_cascade" or name in (BEARING, ROCKING, EDGE_LOAD, "released_bearings"):
            cmd += ["--release", "--locked"]
        env.update(CARGO_PROFILE_TEST_DEBUG="0", CARGO_INCREMENTAL="0")
        cmd += ["--manifest-path", "stress-oracle/Cargo.toml", "-p", "stress-ref"]
        cmd += ["--lib"] if target == "stress_lib" else ["--test", target]
    log = folder / (label + ".log")
    if name.startswith(IMPACT) or name in (ELASTIC + "hard_trial", MATRIX, TAPS, RECOIL, SETTLEMENT, ROCKING, SECOND, KIT_GLASS, WEIGHTED, STOCK_STRIKES, REDIRECT,
                "independent_normal_impulses", "final_round_keeps_tangential_motion", "a_loose_block_tips_only_beyond_the_support_edge", "contact_chips", "failed_joint_supports_a_sustained_press",
                RUPTURE+"uniform::retained::moving::moving_lips",
                RUPTURE+"uniform::retained::both_lips_receive_impulse_and_gap_is_free") or target in (
            "continuous_backs_apart",
            "rail_support", "support_release", "wall_lanes", "sedan_crush", "street_cascade", *structures, *components):
        env["RUBBLE_LAB_OUT"] = str(folder / label)
    contact_record = name in ("pileup::chain::torn_skin_compression", "pileup::chain::refined_skin_compression")
    if contact_record:
        env["V8_SKIN_OUT"] = str(folder / label)
    cmd += [name, "--", "--exact", "--nocapture"]
    strict_chain = name == "pileup::chain::deformable_chain"
    full_chain = strict_chain or name == "pileup::chain::eight_sedans"
    long_test = full_chain or name.startswith(IMPACT) or name in (KIT_GLASS, WEIGHTED, STOCK_STRIKES, "walk_through_breach", "kit_mounts", "bumper_mounts", "corner_mounts")
    if name in STREETS or name == ELASTIC + "hard_trial" or long_test or contact_record or name in (
            "crossover::sedan_under_canopy",
            BEARING, ROCKING, EDGE_LOAD, "released_bearings", RUPTURE+"puncture::rim_probe::live_diagonal",
                              RUPTURE+"glazing_reference::convergence", "sedan_crush", PROGRESSIVE, FASCIA, bumper_sweep.TEST):
        cmd.append("--ignored")
    elif target in ("continuous_backs_apart", "sedan_crush", "kit_unstruck"):
        cmd.append("--include-ignored")
    with log.open("w") as stream:
        print("Command from engine/", cmd, settings, file=stream, flush=True)
        result = subprocess.run(cmd, cwd=ENGINE, env={**env, **settings, "CARGO_TERM_COLOR": "never"},
                                stdout=stream, stderr=subprocess.STDOUT, timeout=900 if long_test else 300)
    text = log.read_text()
    passed = result.returncode == 0 and exact_pass(text, name)
    directory = folder / label
    # Keep a diagnostic replay even when the final participation check fails.
    if full_chain and (passed or (directory / "chain.jsonl").is_file()):
        if subprocess.run([sys.executable, "-B", str(ENGINE / "tools/physics-lab/chain.py"),
                           str(directory)]).returncode:
            raise ValueError(f"incomplete pileup replay in {directory}")
    if full_chain and passed:
        import chain_baseline
        import chain_work
        phases = [json.loads(l[6:]) for l in text.splitlines() if l.startswith("phase ")]
        with (directory / "chain.jsonl").open() as recording:
            header = json.loads(next(recording))
            report = chain_work.audit(header, map(json.loads, recording), phases, full=True, strict=strict_chain)
            (directory / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            if report["rigid_projections"]:
                print("FAIL", label, report["rigid_projections"], "rigid projections")
                passed = False
        with (directory / "chain.jsonl").open() as recording:
            try:
                chain_baseline.audit(json.loads(next(recording)), map(json.loads, recording))
            except ValueError as error:
                (directory / "issues.json").write_text(json.dumps([str(error)]))
                print("FAIL", error)
                passed = False
    if name in (IMPACT + "live_release", IMPACT + "strike_energy"):
        import pane_work
        try:
            failed = pane_work.audit(json.loads((folder / label / "impact.json").read_text()))
            print(label, "gain screen failures", failed, flush=True)
            if name == IMPACT + "strike_energy" and failed:
                passed = False
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print("FAIL", exc)
            passed = False
    if contact_record and (passed or (folder / label / "bound.jsonl").exists()):
        try:
            passed = render_contact(folder / label) and passed
        except ValueError as exc:
            print("FAIL", exc)
            passed = False
    if name in (withdrawal.TEST, bumper_sweep.TEST) and (passed or (folder / label / "withdrawal.json").is_file()):
        output = folder / label
        data = json.loads((output / "withdrawal.json").read_text())
        if passed and name == bumper_sweep.TEST:
            try:
                data["sweep"] = bumper_sweep.verify(data, output / "skin.f32")
                (output / "sweep.json").write_text(json.dumps(data["sweep"]))
            except ValueError as exc:
                data["sweepError"] = str(exc)
                (output / "issues.json").write_text(json.dumps([str(exc)]))
                print("FAIL", exc)
                passed = False
        elif passed:
            withdrawal.measure(data)
        data["diagnostic"] = settings.get("DAT_SURFACE") == "paint"
        data["pressure"] = settings.get("DAT_PRESSURE") == "1"
        data["motionPassed"] = passed
        withdrawal.surfaces(data)
        del data["samples"]
        template = (ENGINE / "tools/physics-lab/withdrawal.html").read_text()
        (output / "index.html").write_text(template.replace("__RUNS__", json.dumps(data)))
    if target == "wall_lanes" and name in ("wall_lanes", "walk_through_breach") and passed:
        import lanes
        output = folder / label
        walking = name == "walk_through_breach"
        raw = (output / ("walk.json" if walking else "lanes.json")).read_text()
        data = json.loads(raw)
        issues = lanes.walk(data) if walking else lanes.results(data)
        if walking:
            import debris
            issues.extend(debris.check_walk(data))
        (output / "issues.json").write_text(json.dumps(issues))
        for problem in issues:
            print("FAIL", problem)
        passed = not issues
        template = (ENGINE / "tools/physics-lab/lanes.html").read_text()
        (output / "index.html").write_text(template.replace("__RUNS__", json.dumps(data)))
    if name == ROCKING and (passed or (folder / label / "spatial.json").is_file()):
        output = folder / label
        raw = (output / "spatial.json").read_text()
        template = (ENGINE / "tools/physics-lab/rocking.html").read_text()
        (output / "index.html").write_text(template.replace("__RUN__", raw))
    if name == TAPS and passed:
        output = folder / label
        raw = (output / "taps.json").read_text()
        template = (ENGINE / "tools/physics-lab/taps.html").read_text()
        (output / "index.html").write_text(template.replace("__TAPS__", raw))
    if name in (RELOAD, CONTINUED, FAN, FOLD, PROGRESSIVE):
        output = folder / label
        if passed or (output / "reload.json").is_file():
            raw = (output / "reload.json").read_text()
            template = (ENGINE / "tools/physics-lab/reload.html").read_text()
            (output / "index.html").write_text(template.replace("__RELOAD__", raw))
    elif target == "sedan_crush" and name.startswith("boundary::") and not name.startswith("boundary::equivalence::"):
        output = folder / label
        if passed or (output / "projection.json").is_file():
            raw = (output / "projection.json").read_text()
            template = (ENGINE / "tools/physics-lab/projection.html").read_text()
            (output / "index.html").write_text(template.replace("__RUN__", raw))
    follower_modes = {"pileup::follower::additional_hit": (False, False),
                      "pileup::follower::moving_hit": (True, False),
                      "pileup::follower::pressed_hit": (True, True)}
    if name in follower_modes and passed:
        # Rust checks the opening, load, work and permanent set. An
        # independent release gate keeps offset crossings visible even
        # when the structural triangles stay clear.
        output = folder / label
        recording = json.loads((output / "follow.json").read_text())
        moving, pressed = follower_modes[name]
        if recording.get("moving") is not moving or recording.get("pressed") is not pressed:
            raise ValueError("wrong follower contact model")
        issues = follower_issues(recording["runs"])
        (output / "issues.json").write_text(json.dumps(issues))
        for issue in issues:
            print("FAIL", issue)
        passed = not issues
    if name == "sedan_crush" and passed:
        import sedan_crush
        output = folder / label
        sedan_crush.review(output)
        observations = json.loads((output / "observations.json").read_text())
        # A loaded late window cannot grade rebound. It does not erase
        # a resolved peak displacement or a wrong first rail.
        if observations["issues"]:
            (output / "issues.json").write_text(json.dumps(observations["issues"]))
            passed = False
        elif observations["invalid"]:
            raise ValueError("Incomplete comparison: " + ", ".join(observations["invalid"]))
    if target in components and passed:
        from importlib import import_module
        output = folder / label
        module, method = {"crush_rails": ("crush", "review"),
                          "v4_panel": ("v4_panel", "review"),
                          "curb": ("curb", "review"),
                          "hub_drive": ("hub_drive", "review")}.get(target, (target, "render"))
        render = getattr(import_module(module), method)
        try:
            render(output)
        except ValueError as exc:
            (output / "issues.json").write_text(json.dumps([str(exc)]))
            print("FAIL", exc)
            passed = False
    if name in STREETS:
        case = STREETS[name]
        output = folder / label
        if (output / (case + ".json")).is_file():
            with log.open("a") as stream:
                check = subprocess.run([sys.executable, "-B", "tools/physics-lab/observe_street_cascade.py",
                                        str(output), "--masonry", "--single", case, "--check-energy"],
                                       cwd=ENGINE, stdout=stream, stderr=subprocess.STDOUT, timeout=60)
            passed &= check.returncode == 0
        else:
            passed = False
    if target in structures and passed and (target, name) != ("two_buildings", "work_quadrature"):
        import bays
        import landing
        import storeys
        import spread
        import two_buildings
        import facade
        import aftermath
        grader = {"floor_bays": bays, "landing": landing, "storeys": storeys,
                  "spread": spread, "two_buildings": two_buildings, "facade": facade, "aftermath": aftermath}[target]
        stem = grader.__name__
        output = folder / label
        raw = (output / f"{stem}.json").read_text()
        runs = json.loads(raw)
        try:
            records = grader.measure(runs)
        except ValueError as exc:
            (output / "issues.json").write_text(json.dumps([str(exc)]))
            print("FAIL", exc)
            passed = False
        else:
            grader.challenge(runs)
            (output / "observations.json").write_text(json.dumps(records))
            template = (ENGINE / f"tools/physics-lab/{stem}.html").read_text()
            (output / "index.html").write_text(template.replace(f"__{stem.upper()}__", raw))
    if target == "support_release" and passed:
        output = folder / label
        template = (ENGINE / "tools/physics-lab/support.html").read_text()
        (output / "index.html").write_text(template.replace("__RUNS__", (output / "release.json").read_text()))
    if name == MATRIX:
        try:
            cases = read(folder / label / "specimens.json")
            if "RUBBLE_LAB_PLAIN_SHEET" in settings:
                uniform(cases)
            elif "RUBBLE_LAB_FAST_RIM" in settings:
                rim(cases)
            elif "RUBBLE_LAB_PROBE_TIP_G" in settings:
                glazing(cases, tip_g=10)
        except (OSError, ValueError, KeyError, IndexError) as e:
            print("Range observation failed", e)
            passed = False
    success = "CONTROL ONLY" if needs_work_prediction(name) else "PASS"
    print(label, success if passed else "FAIL", name, settings, flush=True)
    if (folder / label / "index.html").is_file():
        print("Inspect", (folder / label / "index.html").as_uri())
    if not passed:
        for line in text.splitlines():
            if line.startswith(("FAIL ", "rim ", "error", "thread ", "test result:")):
                print(line)
        print("Inspect", log)
    return bool(passed)


def exact_pass(text, name):
    summaries = [line for line in text.splitlines() if line.startswith("test result:")]
    return (len(summaries) == 1 and summaries[0].startswith("test result: ok. 1 passed; 0 failed; 0 ignored;")
            and re.findall(r"^test (\S+) \.\.\. ok$", text, re.M) == [name])


def controls(row):
    for i, (target, name) in enumerate(TESTS.get(row, ())):
        yield target, name, f"{row}-{i}", {"RUBBLE_ROUTE_TRACE": "1"} if name == "route_controls" else {}
        if row == "V2" and name in (FOLD, FASCIA):
            yield target, name, f"{row}-{i}-cover", {"RIG_COVER_EDGES": "1"}
        if target == "tray_relist":
            yield target, name, f"{row}-{i}-envelope", {"DAT_RELIST_ENVELOPE":"1"}
    for label, settings in LIMITS.get(row, {}).items():
        # The matrix records the centred hit only. A heavy tip must
        # also satisfy the existing substep and orientation controls.
        test = {"phases": RUPTURE+"glazing_rotated_and_between_steps", "second": SECOND}.get(label, MATRIX)
        yield "host", test, f"{row}-{label}", settings


def output(rows, prefix):
    (ENGINE / "out").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=ENGINE / "out"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ENGINE, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--short"], cwd=ENGINE, text=True)
    (folder / "revision.txt").write_text(revision + "\n" + " ".join(rows) + "\n" + changes)
    print(f"CPU • {revision[:10]}{' (dirty)' if changes else ''}")
    print(folder, flush=True)
    return folder


def needs_work_prediction(name):
    """These controls used the retired fraction or feed an incomplete impact ledger."""
    return (name in {
        MATRIX, SECOND, STOCK_STRIKES, "curb", "sedan_crush", "crossover::sedan_under_canopy",
        "backs_apart_velocity_contact", "backs_apart_offset_velocity_contact",
        RUPTURE+"glazing_rotated_and_between_steps", RUPTURE+"tear_rotated_and_between_steps",
        RUPTURE+"orthogonal_edges_between_steps",
    } or name.startswith((IMPACT, RUPTURE+"puncture::", RUPTURE+"uniform::retained::moving::",
                          "pileup::")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="+", choices=CHECKS)
    parser.add_argument("--only", nargs="+", metavar="LABEL",
                        help="run named controls within one row, e.g. B2 --only B2-24 B2-25")
    args = parser.parse_args()
    if args.only:
        if len(args.rows) != 1:
            parser.error("--only requires a single roadmap row")
        known = {control[2] for control in controls(args.rows[0])}
        unknown = set(args.only) - known
        if unknown:
            parser.error("unknown control(s) for " + args.rows[0] + " · " + ", ".join(sorted(unknown)))
    folder = output(args.rows + (args.only or []), "cpu-controls-")
    failed = missing = False
    for row in dict.fromkeys(args.rows):
        if row not in TESTS:
            print(row, "UNWIRED · no CPU control selected. See docs/v1-acceptance.md")
            missing = True
            continue
        for control in controls(row):
            if args.only and control[2] not in args.only:
                continue
            if not run(folder, *control):
                failed = True
            elif needs_work_prediction(control[1]):
                print(control[2], "UNVERIFIED · independent contact-loss prediction required")
                missing = True
    print("Component controls only. No full-scene verdict.")
    return 1 if failed else 2 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
