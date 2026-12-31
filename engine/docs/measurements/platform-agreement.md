# Do the platforms give the same destruction?

One program, one set of kernels, two devices: a real NVIDIA GPU through CUDA (Tesla T4, on
Modal) against wgpu on Vulkan. **The Vulkan side is llvmpipe, a software renderer, not a GPU.**
A Metal or Chrome side on real hardware has not run yet.

- Date: 2026-12-30. Configuration: `load_path` with the strike window
  (`--config load_path --impact-response window`), 5 repeats a scene, each a few last bits apart
  (`--nudge`).
- The rule is `stress-oracle/scripts/platform_agreement.py`'s, written before the first CUDA run:
  the same outcome class, and the other platform's median exit speed, broken joints and pieces
  within the base's own run-to-run range, widened by its width (or a floor of 0.5 % and 1 %).
- Commands: `stress-oracle/scripts/platform_scorecard.py` on each device, then
  `platform_agreement.py --base A.jsonl --other B.jsonl`.

| Set | Agree |
|---|---|
| Held-out hits | **14 of 14** |
| Scorecard | **33 of 34**; `s_house_settlement` fails the rule |

Scores against the reference are equal on both: standing 99, hits 97, lost supports 90, held-out 96.

## The one that does not agree: `s_house_settlement`

A house loses its corner footings over a second and comes down. The T4 breaks 831 joints at the
median (720 to 1,224 over 5 repeats), software 1,231 (1,221 to 1,260). By the rule that is a
failure, and the rule stays as it was.

What was found (`lost_support_shed --trace`, `shed_compare.py`):

- Every joint's load is the same on both to 0.1 % for the first 43 steps (0.73 s). At step 44
  the first pieces fall free and touch, and the two part: 57 joints against 56.
- It is none of CUDA's own paths: with the shared group sums (CUDA had its own then), or
  with indirect launches through the host, the T4's run is the same bit for bit.
- It is rounding. The same kernels with strict floats (no fused multiply-add) also break 56 at
  step 44, and other joints than software does.
- The scene goes one of two ways, on both platforms. The house was moved sideways in steps of
  (1.3, 0.7) mm, which changes nothing physical, and broke this many joints by 1.85 s:

| Moved by | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | range | median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Software | 1219 | 587 | 1101 | 820 | 1148 | 1191 | 713 | 1151 | 704 | 587 to 1219 | 1101 |
| T4 | 1192 | 1245 | 1205 | 1170 | 1216 | 844 | 540 | 1056 | 629 | 540 to 1245 | 1170 |

So a last-bit nudge of the gravity does not show how far this scene moves on its own, and a
millimetre does; over that the platforms overlap. Nine positions are too few to call the two
distributions equal. The reference breaks 459, near the lower of the two ways, so the open
question is one of physics (which way is right, and why a millimetre decides), and is the same on
every platform.

## Every scene

Median (range) over 5 repeats, software → T4.

### Scorecard

| Scene | Agrees | Outcome | Exit m/s | Bonds | Fragments |
|---|---|---|---|---|---|
| arch | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 1 (1..1) → 1 (1..1) |
| b4_support_loss_gradual | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 2 (2..2) → 2 (2..2) |
| b4_support_loss_sudden | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 2 (2..2) → 2 (2..2) |
| b5_ball_v10 | yes | through, toppled ×5 | 9.988 (9.965..10.05) → 9.974 (9.963..10.05) | 388 (378..500) → 399 (395..484) | 65 (64..70) → 69 (64..81) |
| b5_ball_v15 | yes | through, toppled ×5 | 14.16 (14.15..14.16) → 14.16 (14.16..14.16) | 654 (422..1055) → 439 (411..470) | 103 (79..281) → 80 (78..83) |
| b5_ball_v20 | yes | through, toppled ×5 | 18.53 (18.53..18.53) → 18.53 (18.53..18.53) | 663 (500..723) → 502 (500..722) | 124 (107..140) → 109 (107..139) |
| b5_ball_v30 | yes | through, toppled ×5 | 27.47 (27.47..27.47) → 27.47 (27.47..27.47) | 653 (649..672) → 646 (643..669) | 152 (148..152) → 147 (146..149) |
| b5_ball_v40 | yes | through, toppled ×5 | 36.54 (36.54..36.54) → 36.54 (36.54..36.54) | 859 (858..859) → 858 (858..860) | 207 (206..207) → 206 (206..208) |
| b8_frame_gradual | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 12 (12..12) → 12 (12..12) |
| b8_frame_sudden | yes | collapses ×5 | 0 (0..0) → 0 (0..0) | 12 (12..13) → 12 (12..12) | 22 (22..23) → 22 (22..22) |
| floor_drop_1m | yes | breaks ×5 | 0 (0..0) → 0 (0..0) | 142 (140..142) → 142 (142..142) | 47 (45..47) → 47 (47..47) |
| house_ball_ram | yes | stops, holed ×5 | 3.841 (3.735..4.548) → 3.787 (3.747..4.621) | 245 (242..246) → 242 (242..245) | 48 (47..49) → 47 (47..48) |
| house_ball_v60 | yes | stops, holed ×5 | 4.62 (4.526..4.633) → 4.603 (4.572..4.679) | 250 (249..250) → 250 (250..251) | 48 (47..48) → 48 (48..49) |
| house_car_ball | yes | collapses ×5 | 9.584 (9.57..9.595) → 9.591 (9.582..9.601) | 404 (340..518) → 392 (331..511) | 139 (122..189) → 137 (113..156) |
| house_heavy_ram_v5 | yes | stops, holed ×5 | 3.923 (3.288..4.138) → 3.889 (3.758..3.926) | 244 (242..248) → 243 (241..244) | 44 (43..46) → 44 (43..45) |
| house_idle | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 1 (1..1) → 1 (1..1) |
| overhang_thick | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 1 (1..1) → 1 (1..1) |
| overhang_thin | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 1 (1..1) → 1 (1..1) |
| plate_idle_a05 | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 1 (1..1) → 1 (1..1) |
| plate_idle_a10 | yes | stands ×5 | 0 (0..0) → 0 (0..0) | 0 (0..0) → 0 (0..0) | 1 (1..1) → 1 (1..1) |
| plate_weight | yes | breaks ×5 | 1.633 (1.633..1.633) → 1.633 (1.633..1.633) | 3 (3..3) → 3 (3..3) | 2 (2..2) → 2 (2..2) |
| plate_weight_a05 | yes | breaks ×5 | 9.419 (9.418..9.441) → 9.419 (9.418..9.42) | 12 (12..12) → 12 (12..12) | 2 (2..2) → 2 (2..2) |
| plate_weight_a10 | yes | breaks ×5 | 8.99 (8.99..8.99) → 8.99 (8.99..8.99) | 3 (3..3) → 3 (3..3) | 2 (2..2) → 2 (2..2) |
| s_arch_keystone_removed | yes | collapses ×5 | 0 (0..0) → 0 (0..0) | 14 (14..14) → 14 (14..14) | 17 (17..17) → 17 (17..17) |
| s_house_settlement | **no** | collapses ×5 | 0 (0..0) → 0 (0..0) | 1231 (1221..1260) → 831 (720..1224) **outside** | 604 (596..626) → 404 (345..600) **outside** |
| s_supports_one_by_one | yes | collapses ×5 | 0 (0..0) → 0 (0..0) | 1 (1..1) → 1 (1..1) | 4 (4..4) → 4 (4..4) |
| tall_wall_ball_v25 | yes | through, toppled ×5 | 3.481 (3.474..3.518) → 3.532 (3.469..3.831) | 673 (401..704) → 886 (680..1014) | 96 (41..100) → 154 (99..206) |
| tall_wall_ball_v75 | yes | through, toppled ×5 | 19.86 (19.86..19.89) → 19.88 (19.84..19.89) | 893 (888..922) → 906 (882..917) | 179 (176..191) → 178 (169..184) |
| wall_ball_ram | yes | through, toppled ×5 | 32.91 (32.9..32.91) → 32.91 (32.9..32.91) | 335 (335..335) → 335 (335..335) | 108 (108..108) → 108 (108..108) |
| wall_glance45_v60 | yes | through, toppled ×5 | 24.65 (24.65..24.9) → 24.86 (24.64..24.86) | 619 (619..630) → 629 (617..632) | 129 (129..130) → 129 (127..133) |
| wall_row2_ball | yes | through, toppled+toppled ×5 | 22.3 (22.27..22.44) → 22.37 (22.27..22.57) | 704 (694..714) → 696 (690..709) | 239 (235..248) → 234 (232..245) |
| wall_row_shot | yes | through, holed+toppled ×5 | 4.378 (3.161..8.367) → 5.005 (2.374..6.862) | 247 (202..300) → 229 (207..269) | 46 (42..74) → 45 (41..59) |
| wall_shot_perforate | yes | through, holed ×5 | 46.76 (46.76..47.01) → 46.76 (46.74..47.02) | 90 (90..90) → 90 (90..91) | 19 (19..19) → 19 (19..19) |
| wall_shot_spall | yes | through, holed ×5 | 25.1 (25.04..25.16) → 25.05 (25.02..25.15) | 53 (51..54) → 54 (51..54) | 8 (7..9) → 9 (7..9) |

### Held-out hits

| Scene | Agrees | Outcome | Exit m/s | Bonds | Fragments |
|---|---|---|---|---|---|
| ho_b5_ball_v25 | yes | through, toppled ×5 | 21.73 (21.73..21.74) → 21.74 (21.73..21.76) | 484 (483..484) → 483 (483..485) | 113 (112..113) → 112 (112..114) |
| ho_b5_corner_v50 | yes | through, toppled ×5 | 13.44 (13.43..13.44) → 13.44 (13.43..13.44) | 193 (193..197) → 193 (193..195) | 51 (51..54) → 51 (51..52) |
| ho_b5_heavy_v6 | yes | through, toppled ×5 | 6.916 (6.669..7.004) → 6.936 (6.879..7.008) | 468 (445..591) → 469 (441..723) | 80 (72..98) → 87 (80..111) |
| ho_brick_ball_v20 | yes | through, toppled ×5 | 9.263 (9.248..9.269) → 9.265 (9.251..9.269) | 381 (376..383) → 378 (373..385) | 123 (120..124) → 122 (119..125) |
| ho_brick_ball_v60 | yes | through, toppled ×5 | 28.21 (28.21..28.21) → 28.21 (28.21..28.21) | 415 (414..415) → 415 (414..415) | 145 (144..145) → 145 (144..145) |
| ho_glance30_v45 | yes | stops, toppled ×2, through, toppled ×3 → stops, toppled ×3, through, toppled ×2 | 4.551 (4.207..7.669) → 4.648 (4.022..6.686) | 556 (527..576) → 554 (531..575) | 109 (99..112) → 110 (101..114) |
| ho_glance60_v80 | yes | through, toppled ×5 | 54.49 (54.4..54.55) → 54.49 (54.46..54.55) | 677 (669..779) → 670 (666..679) | 151 (148..185) → 151 (146..156) |
| ho_house_ball_v100 | yes | stops, holed ×5 | 5.575 (4.509..5.83) → 5.159 (4.691..6.049) | 250 (249..254) → 248 (247..251) | 52 (51..53) → 50 (49..51) |
| ho_house_heavy_v12 | yes | stops, holed ×5 | 6.7 (6.481..6.72) → 6.54 (6.433..6.841) | 364 (364..365) → 365 (364..367) | 80 (79..80) → 81 (80..81) |
| ho_house_ram_v20 | yes | stops, holed ×5 | 3.498 (3.244..3.883) → 3.735 (2.324..4.161) | 333 (331..334) → 333 (329..333) | 79 (78..80) → 78 (76..79) |
| ho_panel_shot_v90 | yes | through, toppled ×5 | 30.61 (30.61..30.61) → 30.61 (30.61..30.61) | 52 (52..52) → 52 (52..52) | 12 (12..12) → 12 (12..12) |
| ho_tall_ball_v110 | yes | through, toppled ×5 | 33.02 (33.01..33.03) → 33.03 (33.01..33.03) | 1078 (1072..1083) → 1081 (1075..1082) | 242 (241..248) → 245 (240..247) |
| ho_tall_ball_v45 | yes | through, toppled ×5 | 10.05 (10.05..10.06) → 10.05 (10.04..10.12) | 605 (592..614) → 596 (592..600) | 104 (98..106) → 101 (98..102) |
| ho_thick_shot_v300 | yes | through, holed ×5 | 28.05 (27.62..28.07) → 27.72 (27.71..28.05) | 90 (90..91) → 90 (89..91) | 13 (13..13) → 13 (13..14) |
