"""Link existing CPU replays without copying traces or combining verdicts."""
from html import escape
import json
import os
from pathlib import Path
import re
from urllib.parse import quote


TITLES = {
    "two_facades::both_light": ("Street · Two intact faces", "The light push must leave both buildings supported."),
    "two_facades::both_street": ("Street · Two masonry faces", "Inspect the pink rings at the first deck load. Compare release with the first millimetre of travel."),
    "physics_lab::bench::rupture::kit_glazing::kit_impact::live_release": (
        "Does the broken window stay open?", "Compare both doors with the windscreen after the supports unload."),
    "physics_lab::bench::rupture::kit_glazing::kit_impact::strike_energy": (
        "How much did contact remove?", "Compare the sharp work change with the release step and the largest step gain."),
    "physics_lab::bench::rupture::uniform::elastic::hard_trial": (
        "Where does the tear start?", "Inspect the final supported step and the recorded contact work."),
    "physics_lab::bench::rupture::kit_glazing::kit_second::exported": (
        "Does intact glass stop both strikes?", "Compare the spring and free point at 16 ms, then inspect the second point at 90 ms and the high miss."),
    "pileup::follower::pressed_hit": ("Can a loaded bumper still deform?", "Compare front and rear crossings with the same four moving-surface trials after refining the normal load."),
    "pileup::follower::moving_hit": ("Can turning surfaces carry the next load?", "Compare the experimental moving surface response with standard contact under the same four rear strikes."),
    "pileup::follower::additional_hit": ("What changes on the second strike?", "Compare the crumpling sedan with and without a 100 km/h follower."),
    "pileup::opening": ("Can the first pair feel the other six?", "Follow the leading bumpers over 12 ms and compare both cars with their isolated twins."),
    "physics_lab::bench::rupture::kit_glazing::skin_load::exported_skin": (
        "Does the tap reach the glass?", "Compare the stock windscreen with a frame-only control. Follow the first hit and the second point after recoil."),
    "world::crush::settlement::spatial_late_settlement": ("How does a tilted block settle?", "Follow the compressed edge after a joint breaks. Compare the resting load, drift and speed over the last 400 ms."),
    "skin_point::contact::moving::simultaneous_probes_share_recoil": (
        "Do both probes bounce?", "Watch the pane recoil. Compare two equal taps with one slower arrival."),
    "stationary_pair_joins_striker_without_losing_first_contact": ("Can one hit move all three bodies?", "Move the catcher 4 mm. Compare travel, gaps and work against momentum sharing in one step."),
    "independent_normal_impulses": ("Can the load keep sliding?", "Follow a 19 kg load when the tray tip meets a wall. Compare vertical impact alone with 26 m/s of slide."),
    "final_round_keeps_tangential_motion": ("One round · Experimental", "Check whether a final sweep preserves the same slide and work after just one solver round."),
    "world::crush::settlement::broken_wall_bears_dead_load_after_a_tilt": ("How far should the joint settle?", "Compare loaded travel with the predicted compression after the broken joint is laid flat."),
    "physics_lab::bench::rupture::kit_glazing::intact_openings": ("What stops the first tap?", "Compare the exported windscreen with both front windows. Follow the probe through the visible glass thickness."),
    "landing::rigid_strike_records_the_panel_reaction_once": ("Loose piece · Permanent dent", "Check the panel momentum, the reaction on the rigid piece and the permanent set left in each spring."),
    "moving_face_exchanges_energy_before_shear": ("Moving support · Energy transfer", "Follow the momentum and energy of a centred elastic hit through both joints."),
    "rail_impulse_shears_only_the_weak_support": ("Fixed proxy · Will the shear joints hold?", "Compare the rail impulse against weak and strong supports, a slow tap and a miss."),
    "a_loose_block_tips_only_beyond_the_support_edge": ("Will the block tip?", "Move its centre across the edge of the footing. Compare both directions."),
    "boundary::turning_wall": ("Rotating bumper · Split wall", "Check the third contact point when the surface changes direction."),
    "boundary::equivalence::fan_reaction_equivalence": ("Reload · Turning bumper", "Compare the moving skin and the wall through 5.5 ms."),
    "boundary::equivalence::folding_reload_equivalence": ("Reload · Folding bumper", "Compare contact work and the largest point velocity difference through 6.5 ms."),
    "boundary::equivalence::progressive_reload_equivalence": ("Reload · Continued crush", "Locate the first loss of symmetry through 7 ms."),
    "boundary::equivalence::turning_reload_equivalence": ("Reload · Surface rotation", "Compare the rigid plane and the reflected sedan through 4 ms."),
    "boundary::equivalence::continued_reload_equivalence": ("Reload · The next half millisecond", "Compare each bumper point and the contact work per car through 4.5 ms."),
    "boundary::turning_pair": ("Rotating bumpers · Reflected sedans", "Follow both sets of three contact points in the second loaded step."),
    "boundary::supported_pair": ("Reflected sedans · Experimental", "Compare the two leading corners with the standard reflected impact."),
    "boundary::supported_split_wall": ("Split wall · Experimental", "Check the first impulse against the one-triangle control."),
    "world::crush::tests::rocked_faces_rebound_on_the_bulk_period": ("Does a crushed joint carry load again?", "Compare measured recoil with the spring solution after rocking flat."),
    "physics_lab::bench::rupture::glazing_second::bare_passes_and_film_blocks": ("Will a second probe get through?", "Try both centre lanes, then the outer opening. Each probe has its own work limit."),
    "failed_joint_supports_a_sustained_press": ("What carries compression after a break?", "Follow the platen through failure, unloading and reloading."),
    "physics_lab::bench::rupture::uniform::retained::moving::moving_lips": ("Do the moving edges still stop a probe?", "Compare both sides of the tear with a shot through the opening."),
    "contact_chips": ("Which impact sheds chips?", "Compare both pedestals, a light tap and a miss with the effects muted and enabled."),
    "boundary::single_wall": ("First hit · One triangle", "Check which two bumper points reach the wall during step four."),
    "boundary::light_split_wall": ("First hit · 8 km/h", "Check the smaller load and later arrival on the same split wall."),
    "boundary::split_wall": ("First hit · Split wall", "Check that the diagonal in a flat wall causes no sideways motion."),
    "boundary::reflected_pair": ("First hit · Reflected sedans", "Check whether recessed bumper points slow down while still clear."),
    "boundary::ordered_split_wall": ("First hit · Face first", "Experimental order. Check the same diagonal after the earlier face response."),
    "backs_apart_velocity_contact": ("Head-on · 100 km/h each", "Inspect individual steps for energy gains and losses before either driver reverses."),
    "backs_apart_offset_velocity_contact": ("Offset · 60 km/h each", "Follow both meshes through the worst energy gain, first rigid zone and peak loss."),
    "v4_panel": ("Does the paint follow its panel?", "Compare the attached cover, partial release and full separation. Inspect the first wall contact."),
    "physics_lab::bench::rupture::uniform::retained::both_lips_receive_impulse_and_gap_is_free": (
        "What is left at a tear?", "Compare lost collision faces with retained material. Probe both lips and the centre gap."),
    "withdrawal::loaded_bumpers": ("Can touching bumpers drive apart?", "Inspect the loaded edges, 2 kHz sweep and coast from the same fork."),
    "powered_withdrawal_beats_coast": ("Can the cars pull apart?", "Compare bumper intersections at preload, coasting and powered reverse."),
    "support_release_can_overload_a_surviving_joint": ("What breaks after a support is cut?", "Step to the first break and check the surviving joint."),
    "floor_bays": ("Where does the floor lose support?", "Compare the last held frame with the first break."),
    "wall_lanes": ("Did the ram open a route?", "Compare the 12 and 24 m/s shots in one lane."),
    "walk_through_breach": ("Can a player cross?", "Switch wall heights at First crossing. Red pieces intersect the player."),
    "slab_lands_on_both_seats": ("Which floor catches the slab?", "Watch both seats between first contact and first break."),
    "facade_capacity_and_locality": ("Which joint breaks first?", "Compare glazing, infill and steel under the same pull. Move the pressure source between supports."),
    "rests_until_second_collision": ("Does debris stay put until struck?", "Compare the two ram paths after five seconds of rest. Check the walkway under load."),
    "floors_fail_in_sequence": ("Can one cut bring down three floors?", "Follow each impact from the top floor to the base."),
    "crush_rails": ("What stays bent?", "Compare peak shortening with the rails after rebound."),
    "sedan_crush": ("Wall versus two sedans", "Compare rail shortening at equal speed per car. Loaded values cannot establish rebound."),
    "attachment_release": ("What holds the cover after the clips fail?", "Step through clip break, unloading and free flight."),
    "kit_mounts": ("When does a mirror fold or detach?", "Compare a miss, a glancing hit and an outward pull."),
    "corner_mounts": ("What releases in a front corner scrape?", "Compare left and right hits with misses. Track latch, hinges, clips, mirror and lamps."),
    "bumper_mounts": ("Which bumper clips let go?", "Compare a corner pull with a distributed pull. Check whether the sheet itself tears."),
    "hub_drive": ("Can a broken shaft still drive a wheel?", "Follow both hubs through the strike, then compare drive with braking."),
    "curb": ("Does the opposite wheel still drive?", "Compare a graze, two curb strikes and a miss. Inspect tyre loads before applying power."),
    "crossover::sedan_under_canopy": ("Will the canopy strike back?", "Compare the weak and strong brackets. Jump to the roof hit and inspect the impulse and energy budgets."),
    "facing::street_facing": ("Street · Bonded masonry", "Follow all 70 blocks and the foundation rebound at 20 µs per step."),
    "facing::refined_facing": ("Street · Half timestep", "Check whether the energy error persists at 10 µs per step."),
    "facing::light_facing": ("Street · Light control", "The facing and both frames should stay attached."),
    "street_transfer": ("Can a falling panel open a route across the street?", "Follow a hit on A through the failure of B. Compare a displaced building and a weak strike."),
    "falling_panel_crosses_gap": ("Can debris damage a second building?", "Follow the panel across the gap. Move the receiving structure out of reach and compare."),
}


def title_for(name, label):
    title, tip = TITLES.get(name, (name.split("::")[-1].replace("_"," ").capitalize(),
                                   "Inspect the recording beside the test log."))
    if label.endswith("-cover"):
        title += " · experimental fascia"
    if label.endswith("-envelope"):
        title += " · experimental envelope"
    if name.endswith("::bare_passes_and_film_blocks"):
        title += " · 10 g" if label == "V6-second" else " · 5 g"
    if "specimen_matrix" in name:
        title, tip = {
            "V6-range": ("Will the backing stop the probe?", "Compare glass with and without backing at 10 g."),
            "V7-range": ("Do both torn edges still collide?", "Inspect both sides of the opening after failure."),
            "V7-sheet": ("Can a uniform sheet tear?", "Compare the four impacts on the same stock."),
        }.get(label, (title,tip))
    return title, tip


def status(results):
    return next(s for s in ("ERROR", "FAIL", "UNVERIFIED", "MISSING", "PASS")
                if any(r["status"] == s for r in results))


def write(destination, folders):
    def link(path, label):
        url = quote(os.path.relpath(path, destination.parent))
        return f'<a href="{url}">{escape(label)}</a>'
    cards, rows = [], []
    for folder in folders:
        results = folder / "results.json"
        for row, checks in json.loads(results.read_text()).items():
            verdict = status(checks)
            rows.append(f'<span class="{verdict}">{link(results,row)} {verdict}</span>')
            for check in checks:
                label = Path(check.get("log", "")).stem
                if not re.fullmatch(r"[A-Z]\d+-[\w-]+", label):
                    continue
                filename = "default.html" if check["test"] == "independent_normal_impulses" else "index.html"
                page = folder / label / filename
                if not page.is_file():
                    continue
                title, tip = title_for(check["test"], label)
                linked = [check] + [item for item in checks
                                    if item["test"].startswith(check["test"]+" / ")]
                # Older reports name both withdrawal observers by row.
                if check["test"] == "powered_withdrawal_beats_coast":
                    linked.extend(item for item in checks if item["test"] in
                                  {"V1 / withdrawal contact work", "V1 / offset surface intersections"})
                state = escape(status(linked))
                reason = escape(next((d for item in linked for d in item["details"]), ""))
                cards.append(f"""<article><small>{escape(label)} · <b class="{state}">{state}</b></small>
<h2>{link(page,title)}</h2><p>{escape(tip)}</p><strong>{reason}</strong>
<footer>{link(folder/(label+".log"),'Test log')} · {link(results,folder.name)}</footer></article>""")
    if not cards:
        return
    destination.write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rubble · CPU replays</title><style>
body{font:16px/1.45 system-ui;color:#162e36;background:#f1f6f5;margin:5vw auto;padding:0 5vw;max-width:1100px}
small{letter-spacing:.09em;font-weight:700;color:#526e76}h1,h2{line-height:1.2;margin:.45em 0}
nav{display:flex;gap:.5em;flex-wrap:wrap;margin:1em 0 2em}
span{font:600 13px/1.7 system-ui;background:white;border:1px solid #dce6e4;border-radius:6px;padding:.2em .6em}
span a{color:inherit}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:16px;margin-top:28px}
article{background:white;border:1px solid #dce6e4;border-radius:14px;padding:22px;display:flex;flex-direction:column}
a{color:#005f57;text-underline-offset:.18em}h2{font-size:21px}p{margin:.5em 0}
footer{margin-top:auto;padding-top:22px;font-size:13px}strong,.FAIL,.ERROR{color:#a83522}.PASS{color:#00745d}.UNVERIFIED{color:#935900}
</style><small>RUBBLE · PHYSICS LAB</small><h1>CPU replays</h1>
<p>Row results cover the CPU checks only. Select a row for its evidence. Missing means the complete experiment is still open. Unverified means a required independent prediction is missing.</p>
<nav>"""+"".join(rows)+"""</nav><h2>Recorded experiments</h2>
<p>Each card shows one test. It can pass while another check on the same row fails.</p>
<main>"""+"".join(cards)+"</main></html>")
    print("Replays", destination.resolve().as_uri())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    write(args.output, args.folders)
