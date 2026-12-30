# CPU destruction handoff

**🔴 Hold [PR #209](https://github.com/Glavin001/rubble/pull/209)** · `codex/physics-integration` · Physics evidence from `53be310e7` against production `d5d1e62ab`. [Product scorecard](../../../ROADMAP.md#cpu-scorecard) · [CPU workflow](../destruction-validation.md#cpu-workflow) · [Current checks](https://github.com/Glavin001/rubble/pull/209/checks)

**Legend** · 🚨 P0 core defect · 🟠 P1 visible defect or delivery task · 🟢 Verified at stated scope · 🔴 Failed · ⚪ Unverified · 🧪 Opt-in · ⏸️ Deferred

## 🟢 Done · V8 contact work

Velocity contact now solves by strict contact's laws, so it adds no energy in these crashes. The [four opening and nine reverse measurements](../v1-evidence.md#v8) against production `bd524cf5e` pass with the check unchanged, and default contact gives the same results as production in its 88 crashes and 24 wall runs. Causes, small tests, numbers and CPU cost are in the [evidence](../v1-evidence.md#v8).

```sh
python3 -B engine/tools/acceptance/production_wall.py --velocity-only
python3 -B engine/tools/acceptance/production_wall.py --reverse-only
cd engine && cargo test --release --locked --no-default-features -p engine-softbody-authoring --test velocity_contact_shifts
```

- [ ] **Owner: merge velocity contact's new laws.** They are one commit, apart from the fixes. Velocity contact stays off by default.
- [x] **21 control tests keep the contact this replaces.** The owner agreed on 2026-12-30. They set `velocity_laws = false`, with no limit or assertion changed.
  - 5 unit tests in `dat_ground`, `dat_inner_tests` and `dat_static`; 5 in `sedan_crush`; 1 in `half_wall_entry`.
  - Three of the `sedan_crush` tests keep it for the legacy sedan only. With the new laws that car touches itself and its offset skins cut: a [known limit](../v1-evidence.md#v8).
  - 9 Physics Lab punch benches. Two want bare sheets to touch, where contact now holds its declared 0.5 mm (`min_gap`). One reads the push along the old line. Six follow a tear that rigid blocks shaped, and four of those also fail under the replaced contact when the punch moves 0.5 mm. `launches_create_no_energy` checks the new contact in the same launches.
  - `final_round_rechecks_redirected_tray`. The answer is the same one step later: `a_tray_struck_off_its_catcher_stops_against_it`.
- [ ] **Owner: `generated_powered_vs_coast`.** It passes only when the paint of two pressed cars sinks in. [Evidence and the test that replaces it](../v1-evidence.md#v8).
- [ ] **CPU cost.** 1.7 times the velocity contact it replaces, most of it in the head-ons.

## What to preserve and where to investigate

| Area | What works | What remains |
|---|---|---|
| 🧪 Strict CPU contact | 🟢 Stock 50 and 100 km/h openings complete 143 steps with zero rigid projections. The fixed slope passes simultaneous impacts. The [legacy moving surface](../v1-acceptance.md#localize-work-before-changing-the-solver) passes and is an active test. | 🟢 Stock Kits [back apart after 100 and 60 km/h impacts](../v1-evidence.md#v8). Velocity contact keeps rigid projection only for a step its laws leave unresolved, and used none in 20 crashes. 🟢 Stock Kits now complete [flat wall impacts](../v1-evidence.md#v8) at 56 and 100 km/h. Two Kits meeting head-on still travel 9–12% too far against the wall answer. Do not strengthen the Kit. It is already stiffer than real sedans at 56 km/h. |
| 🚨 V8 pileup | 🟢 Strict run completes 600 steps without detected structural crossings. | 🔴 Only cars 0–5 exchange impulses by 300 ms. Cars 6 and 7 arrive at 343 and 345 ms. Strict then stops at step 709 with an unresolved contact. Keep the deadline and isolated pair control. |
| 🚨 X1 car and canopy | 🟢 The weak brackets release and the canopy strikes the roof at 515.5 ms. Strong brackets hold. | 🔴 Both show +8.82 J peak step work in ordinary mode. Strict mode removes it, but the test does not select strict yet. 🟠 Weak case roof paint crosses by 29.9 mm while nodes stay 0.49 mm clear. [Run the clearance check](../integration-baselines.md#inspect-the-paint-and-live-faces-together). Compare the rest crown with the live collision faces before changing skin weights. |
| Assemblies | 🟢 [Corner fasteners](../v1-evidence.md#v3), [bay support](../v1-evidence.md#b1) and [three-floor collapse](../v1-evidence.md#b7) have limited CPU proofs. | 🔴 [Full-height breach](../v1-evidence.md#b2) and [cross-building work](../v1-evidence.md#b8) remain open. ⚪ No full-scale demonstration qualifies yet. |

## Merge checklist

- [ ] 🚨 **Production comparison.** Run the [PR subset and full comparison](../v1-acceptance.md#compare-vehicle-changes-with-production) against current main. Include the 88 approaches, wall controls, powered versus coast and withdrawal. Document any unchanged production failure with matched inputs. Keep loss unverified without an independent prediction.
- [ ] 🚨 **Changed defaults and browser.** Check stock driving, braking, steering, separation, lamps, mirror hits and misses, replays and affected building scenes. Repeat the [browser wall control](https://github.com/Glavin001/rubble/pull/209#user-content-browser-reproduction-and-stop-condition) on both branches at 108 km/h and 50% overlap, continuous on and off. Sample the first 30 frames at 60 Hz and verify actual dispatch. Earlier legacy peak was 5 mm versus 0 mm. 🟢 The [CPU cause is fixed](../v1-evidence.md#v8) for nodes: 0 mm for both cars. 🔴 The wall's edge still cuts panels whose nodes stay outside, by up to 58 mm with the page's position contact. Only strict contact stops that. 🔴 The browser runs the kernels, which do not have the fix yet.
- [ ] 🟠 **CI and deployment.** On the physics revision [softbody 4/6 was cancelled](https://github.com/Glavin001/rubble/actions/runs/50893311247/job/157094825040). Four reported paint failures are listed on main. Unfinished tests remain unverified. The web build passed but [Vercel failed](https://vercel.com/glavin001s-projects/rubble/GmKijCKxWwFGGir7nMtEmALYJa5p). Run `gh pr checks 209` and inspect the deployed head before sign-off.
- [ ] **Record the decision.** Update this checklist, [dated evidence](../v1-evidence.md#evidence-ledger-and-maintenance), roadmap and PR with revisions, before/after results, remaining limitations and the next experiment. Commit replay generators and tests. Keep recordings under `engine/out/`. Require all applicable checks green, changed defaults verified and zero demonstrated regressions. Leave merging to the owner.

⏸️ [Release qualification](../v1-release.md#merge-and-release-decisions) additionally requires full-scale demonstrations, shared GPU implementation, parity and live performance. Protect existing backend behavior during CPU work.
