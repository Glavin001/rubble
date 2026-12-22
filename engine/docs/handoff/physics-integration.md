# CPU destruction handoff

**🔴 Hold [PR #209](https://github.com/Glavin001/rubble/pull/209)** · `codex/physics-integration` · Physics evidence from `53be310e7` against production `d5d1e62ab`. [Product scorecard](../../../ROADMAP.md#cpu-scorecard) · [CPU workflow](../destruction-validation.md#cpu-workflow) · [Current checks](https://github.com/Glavin001/rubble/pull/209/checks)

**Legend** · 🚨 P0 core defect · 🟠 P1 visible defect or delivery task · 🟢 Verified at stated scope · 🔴 Failed · ⚪ Unverified · 🧪 Opt-in · ⏸️ Deferred

## First assignment · 🚨 V8 contact work

**Start with the ordinary 50 km/h per car opening.** This 143-step case isolates a regression that can change crush and rebound. Use stock `kit_midsize` without FE, KIT, RIG or DAT overrides. Retain the legacy control.

From the [checkout root](../../../CONTRIBUTING.md), compare committed revisions. Uncommitted edits are invisible to this command.

```sh
git fetch origin main
git status -sb
python3 -B engine/tools/acceptance/assignment.py V8
python3 -B engine/tools/acceptance/production_wall.py --velocity-only
```

- [ ] **Reproduce.** Expect exit 1 and [four HOLDs](https://github.com/Glavin001/rubble/actions/runs/50893311243/job/157094823520). These measure positive contact work. Total mechanical energy needs a separate balance.

  | 50 km/h each | Peak step, main → PR | Positive sum, main → PR |
  |---|---:|---:|
  | Stock Kit | 4.00 → 4.80 J | 19.12 → 20.69 J |
  | Legacy sedan | 4.38 → 19.32 J | 6.27 → 23.15 J |

- [ ] **Locate.** Compare the Kit contact list rebuild at step 5 and first differing work at step 6 before the step 33 peak. Trace incoming state, face IDs, normals, warm impulses and rigid contributions in [dat_vel.rs](../../crates/engine-softbody/src/explicit_contact/dat_vel.rs) and [ccd_vel.rs](../../crates/engine-softbody/src/explicit_contact/ccd_vel.rs). Use the [ledger](../v1-acceptance.md#compare-velocity-contact-and-painted-damage) to establish causality.
- [ ] **Prove.** Reduce the first invalid impulse to a failing test. Predict impulse and centred work independently. Reverse row order and add a disjoint hit. Preserve momentum, slip, separation and the [fixed-surface control](../../crates/engine-softbody/src/explicit_contact/ccd_support.rs). Reassess after two unsuccessful approaches. Follow the [15/30/60/120 minute checkpoints](../destruction-validation.md#cpu-workflow).
- [ ] **Verify.** Repeat the opening, then run `python3 -B engine/tools/acceptance/production_wall.py --reverse-only`. Require zero worsening, all four withdrawals over 6 m and no new crossings, locking or unresolved contact. One rejected trial passed both openings but left the offset Kit [only 3.23 m apart](../v1-evidence.md#v8).

## What to preserve and where to investigate

| Area | What works | What remains |
|---|---|---|
| 🧪 Strict CPU contact | 🟢 Stock 50 and 100 km/h openings complete 143 steps with zero rigid projections. The fixed slope passes simultaneous impacts. The [legacy moving surface](../v1-acceptance.md#localize-work-before-changing-the-solver) passes and is an active test. | 🔴 Stock Kits stay [hooked after 100 and 60 km/h impacts](../v1-evidence.md#v8). Ordinary mode still permits rigid projection. 🟢 Stock Kits now complete [flat wall impacts](../v1-evidence.md#v8) at 56 and 100 km/h. Two Kits meeting head-on still travel 9–12% too far against the wall answer. Do not strengthen the Kit to clear its withdrawal. It is already stiffer than real sedans at 56 km/h. |
| 🚨 V8 pileup | 🟢 Strict run completes 600 steps without detected structural crossings. | 🔴 Only cars 0–5 exchange impulses by 300 ms. Cars 6 and 7 arrive at 343 and 345 ms. Strict then stops at step 709 with an unresolved contact. Keep the deadline and isolated pair control. |
| 🚨 X1 car and canopy | 🟢 The weak brackets release and the canopy strikes the roof at 515.5 ms. Strong brackets hold. | 🔴 Both show +8.82 J peak step work in ordinary mode. Strict mode removes it, but the test does not select strict yet. 🟠 Weak case roof paint crosses by 29.9 mm while nodes stay 0.49 mm clear. [Run the clearance check](../integration-baselines.md#inspect-the-paint-and-live-faces-together). Compare the rest crown with the live collision faces before changing skin weights. |
| Assemblies | 🟢 [Corner fasteners](../v1-evidence.md#v3), [bay support](../v1-evidence.md#b1) and [three-floor collapse](../v1-evidence.md#b7) have limited CPU proofs. | 🔴 [Full-height breach](../v1-evidence.md#b2) and [cross-building work](../v1-evidence.md#b8) remain open. ⚪ No full-scale demonstration qualifies yet. |

## Merge checklist

- [ ] 🚨 **Production comparison.** Run the [PR subset and full comparison](../v1-acceptance.md#compare-vehicle-changes-with-production) against current main. Include the 88 approaches, wall controls, powered versus coast and withdrawal. Document any unchanged production failure with matched inputs. Keep loss unverified without an independent prediction.
- [ ] 🚨 **Changed defaults and browser.** Check stock driving, braking, steering, separation, lamps, mirror hits and misses, replays and affected building scenes. Repeat the [browser wall control](https://github.com/Glavin001/rubble/pull/209#user-content-browser-reproduction-and-stop-condition) on both branches at 108 km/h and 50% overlap, continuous on and off. Sample the first 30 frames at 60 Hz and verify actual dispatch. Earlier legacy peak was 5 mm versus 0 mm. 🟢 The [CPU cause is fixed](../v1-evidence.md#v8) for nodes: 0 mm for both cars. 🔴 The wall's edge still cuts panels whose nodes stay outside, by up to 58 mm with the page's position contact. Only strict contact stops that. 🔴 The browser runs the kernels, which do not have the fix yet.
- [ ] 🟠 **CI and deployment.** On the physics revision [softbody 4/6 was cancelled](https://github.com/Glavin001/rubble/actions/runs/50893311247/job/157094825040). Four reported paint failures are listed on main. Unfinished tests remain unverified. The web build passed but [Vercel failed](https://vercel.com/glavin001s-projects/rubble/GmKijCKxWwFGGir7nMtEmALYJa5p). Run `gh pr checks 209` and inspect the deployed head before sign-off.
- [ ] **Record the decision.** Update this checklist, [dated evidence](../v1-evidence.md#evidence-ledger-and-maintenance), roadmap and PR with revisions, before/after results, remaining limitations and the next experiment. Commit replay generators and tests. Keep recordings under `engine/out/`. Require all applicable checks green, changed defaults verified and zero demonstrated regressions. Leave merging to the owner.

⏸️ [Release qualification](../v1-release.md#merge-and-release-decisions) additionally requires full-scale demonstrations, shared GPU implementation, parity and live performance. Protect existing backend behavior during CPU work.
