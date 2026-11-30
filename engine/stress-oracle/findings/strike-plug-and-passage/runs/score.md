| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |
|---|---|---|---|---|---|---|---|
| wall_shot_spall (impact, 100 m/s) | reference | through, holed | 9.4 | 74 | 15 | 889.9 / 1011.1 / 1011.1 | |
| | threshold | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.3 / 53.5 / 4.2 | 72 |
| | load_path | **through, toppled** | 44.2 (+34.8) | 356 (+2.25) | 112 (+2.82) | 4.9 / 93.9 / 6.1 | 23 |
| | impact_local | **stops, holed** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 3.2 / 54.4 / 4.7 | 42 |
| | load_path_instep_pulse | through, holed | 0.8 (-8.5) | 45 (-0.71) | 11 (-0.42) | 3.2 / 91.0 / 3.6 | 92 |
| | load_path_instep_pulse_line | through, holed | 43.9 (+34.5) | 83 (+0.16) | 20 (+0.39) | 3.4 / 91.4 / 3.6 | 90 |
| | load_path_instep_pulse_plug | through, holed | 8.8 (-0.6) | 79 (+0.09) | 19 (+0.32) | 3.8 / 92.3 / 5.4 | 99 |
| wall_shot_perforate (impact, 250 m/s) | reference | through, holed | 49.7 | 89 | 18 | 813.6 / 864.2 / 826.8 | |
| | threshold | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.9 / 53.4 / 4.7 | 12 |
| | load_path | **through, toppled** | 104.4 (+54.7) | 464 (+2.37) | 185 (+3.29) | 4.8 / 94.0 / 5.8 | 25 |
| | impact_local | through, holed | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 3.4 / 53.0 / 3.7 | 84 |
| | load_path_instep_pulse | through, holed | 1.3 (-48.4) | 55 (-0.68) | 11 (-0.66) | 3.3 / 88.3 / 3.5 | 89 |
| | load_path_instep_pulse_line | through, holed | 103.3 (+53.6) | 110 (+0.30) | 22 (+0.28) | 3.6 / 92.6 / 3.8 | 92 |
| | load_path_instep_pulse_plug | through, holed | 21.7 (-28.0) | 95 (+0.09) | 19 (+0.07) | 3.7 / 90.1 / 4.8 | 96 |
| wall_row_shot (impact, 250 m/s) | reference | through, holed+toppled | 8.2 | 291 | 71 | 1626.2 / 2084.9 / 1697.9 | |
| | threshold | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.8 / 53.7 / 4.7 | 14 |
| | load_path | **stops, toppled+held** | 1.8 (-6.4) | 473 (+0.70) | 187 (+1.38) | 4.5 / 96.9 / 6.5 | 44 |
| | impact_local | **through, holed+holed** | 8.5 (+0.4) | 108 (-1.42) | 34 (-1.04) | 3.9 / 53.6 / 4.7 | 38 |
| | load_path_instep_pulse | **stops, holed+held** | 0.0 (-8.2) | 68 (-2.08) | 13 (-2.36) | 3.2 / 91.0 / 3.5 | 32 |
| | load_path_instep_pulse_line | **stops, holed+held** | 1.3 (-6.9) | 117 (-1.31) | 25 (-1.47) | 3.4 / 92.9 / 3.9 | 38 |
| | load_path_instep_pulse_plug | **stops, holed+held** | 1.5 (-6.6) | 134 (-1.11) | 21 (-1.71) | 3.8 / 93.2 / 4.6 | 40 |
| plate_weight (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 63.6 / 66.4 / 66.1 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.2 / 51.2 / 3.4 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.3 / 95.6 / 5.2 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.4 / 52.2 / 3.6 | 17 |
| | load_path_instep_pulse | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.2 / 90.9 / 5.2 | 87 |
| | load_path_instep_pulse_line | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.6 / 92.1 / 5.1 | 87 |
| | load_path_instep_pulse_plug | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.5 / 93.1 / 6.4 | 87 |
| house_idle (standing, 0 m/s) | reference | stands | — | 0 | 1 | 262.8 / 280.3 / 268.5 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 80.7 / 3.2 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 4.7 / 126.0 / 5.2 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 78.6 / 3.3 | 100 |
| | load_path_instep_pulse | stands | — | 0 (+0.00) | 1 (+0.00) | 4.3 / 120.4 / 5.1 | 100 |
| | load_path_instep_pulse_line | stands | — | 0 (+0.00) | 1 (+0.00) | 4.7 / 123.2 / 5.2 | 100 |
| | load_path_instep_pulse_plug | stands | — | 0 (+0.00) | 1 (+0.00) | 4.8 / 125.2 / 5.3 | 100 |
| plate_weight_a10 (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 41.9 / 45.8 / 46.8 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.4 / 3.5 / 3.7 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.5 / 5.2 / 6.1 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.5 / 3.5 / 3.5 | 17 |
| | load_path_instep_pulse | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.1 / 4.8 / 5.6 | 87 |
| | load_path_instep_pulse_line | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.5 / 4.9 / 5.5 | 87 |
| | load_path_instep_pulse_plug | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.4 / 5.1 / 6.8 | 87 |
| plate_weight_a05 (standing, 0 m/s) | reference | breaks | — | 12 | 2 | 803.6 / 863.7 / 863.7 | |
| | threshold | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.6 / 3.9 / 3.9 | 0 |
| | load_path | breaks | — | 22 (+0.82) | 4 (+0.74) | 6.8 / 14.2 / 22.8 | 86 |
| | impact_local | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.4 / 3.9 / 4.2 | 0 |
| | load_path_instep_pulse | breaks | — | 22 (+0.82) | 4 (+0.74) | 3.1 / 5.2 / 4.8 | 86 |
| | load_path_instep_pulse_line | breaks | — | 22 (+0.82) | 4 (+0.74) | 3.4 / 5.4 / 5.4 | 86 |
| | load_path_instep_pulse_plug | breaks | — | 22 (+0.82) | 4 (+0.74) | 3.6 / 5.3 / 5.4 | 86 |
| plate_idle_a10 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 4.0 / 4.1 / 4.3 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.8 / 3.2 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 6.0 / 10.4 / 13.2 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.9 / 3.1 | 100 |
| | load_path_instep_pulse | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 3.9 / 3.9 | 100 |
| | load_path_instep_pulse_line | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 4.1 / 4.2 | 100 |
| | load_path_instep_pulse_plug | stands | — | 0 (+0.00) | 1 (+0.00) | 3.9 / 4.1 / 4.2 | 100 |
| plate_idle_a05 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 43.5 / 44.6 / 44.9 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 3.3 / 6.4 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 6.1 / 10.9 / 16.4 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.9 / 3.0 | 100 |
| | load_path_instep_pulse | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 4.1 / 4.2 | 100 |
| | load_path_instep_pulse_line | stands | — | 0 (+0.00) | 1 (+0.00) | 4.1 / 4.5 / 4.7 | 100 |
| | load_path_instep_pulse_plug | stands | — | 0 (+0.00) | 1 (+0.00) | 4.1 / 4.4 / 4.8 | 100 |
| overhang_thin (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.3 / 2.3 / 2.4 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.2 / 6.6 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 5.7 / 8.6 / 14.3 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 2.9 / 2.9 | 100 |
| | load_path_instep_pulse | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 3.9 / 3.8 | 100 |
| | load_path_instep_pulse_line | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 4.1 / 4.5 | 100 |
| | load_path_instep_pulse_plug | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 4.0 / 4.1 | 100 |
| overhang_thick (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.7 / 2.9 / 4.7 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.8 / 2.8 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 5.7 / 10.2 / 16.3 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 2.8 / 2.9 | 100 |
| | load_path_instep_pulse | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 4.0 / 4.0 | 100 |
| | load_path_instep_pulse_line | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 4.2 / 4.6 | 100 |
| | load_path_instep_pulse_plug | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 4.1 / 4.1 | 100 |
| arch (standing, 0 m/s, 1 ms frames) | reference | stands | — | 0 | 1 | 0.0 / 0.0 / 0.1 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 2.9 / 7.0 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 5.6 / 7.6 / 48.0 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 2.6 / 3.1 | 100 |
| | load_path_instep_pulse | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 3.8 / 4.2 | 100 |
| | load_path_instep_pulse_line | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 3.9 / 5.6 | 100 |
| | load_path_instep_pulse_plug | stands | — | 0 (+0.00) | 1 (+0.00) | 3.6 / 4.0 / 5.1 | 100 |
| floor_drop_1m (standing, 0 m/s, 1 ms frames) | reference | breaks | — | 100 | 35 | 20.7 / 50.6 / 61.6 | |
| | threshold | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.6 / 6.1 / 13.7 | 0 |
| | load_path | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.5 / 6.4 / 27.3 | 69 |
| | impact_local | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.5 / 5.8 / 10.1 | 0 |
| | load_path_instep_pulse | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.5 / 4.8 / 13.8 | 69 |
| | load_path_instep_pulse_line | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.2 / 4.1 / 20.2 | 69 |
| | load_path_instep_pulse_plug | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.5 / 4.8 / 15.0 | 69 |
| wall_ball_ram (impact, 40 m/s) | reference | through, toppled | 32.3 | 391 | 137 | 407.4 / 1000.9 / 682.5 | |
| | threshold | through, toppled | 37.1 (+4.8) | 414 (+0.08) | 157 (+0.20) | 3.4 / 11.3 / 4.7 | 96 |
| | load_path | through, toppled | 35.5 (+3.2) | 483 (+0.30) | 195 (+0.51) | 3.9 / 13.1 / 5.5 | 95 |
| | impact_local | **through, holed** | 14.1 (-18.3) | 36 (-3.41) | 2 (-5.52) | 1.8 / 6.4 / 2.9 | 14 |
| | load_path_instep_pulse | through, toppled | 36.5 (+4.2) | 330 (-0.24) | 80 (-0.77) | 3.5 / 14.6 / 6.8 | 95 |
| | load_path_instep_pulse_line | through, toppled | 36.1 (+3.8) | 339 (-0.21) | 88 (-0.63) | 3.1 / 15.8 / 6.0 | 96 |
| | load_path_instep_pulse_plug | through, toppled | 28.6 (-3.8) | 329 (-0.25) | 79 (-0.79) | 4.0 / 16.4 / 4.6 | 96 |
| wall_row2_ball (impact, 40 m/s) | reference | through, toppled+toppled | 20.5 | 824 | 307 | 1014.1 / 2353.3 / 1519.5 | |
| | threshold | through, toppled+toppled | 37.1 (+16.7) | 828 (+0.01) | 314 (+0.03) | 3.1 / 12.3 / 4.7 | 90 |
| | load_path | through, toppled+toppled | 30.4 (+9.9) | 966 (+0.23) | 390 (+0.34) | 3.6 / 13.3 / 7.9 | 92 |
| | impact_local | **through, holed+holed** | 9.5 (-11.0) | 149 (-2.46) | 47 (-2.68) | 5.6 / 16.6 / 9.7 | 23 |
| | load_path_instep_pulse | through, toppled+toppled | 31.1 (+10.7) | 665 (-0.31) | 165 (-0.89) | 3.6 / 16.8 / 8.2 | 91 |
| | load_path_instep_pulse_line | through, toppled+toppled | 30.0 (+9.6) | 678 (-0.28) | 174 (-0.82) | 3.3 / 14.8 / 7.1 | 92 |
| | load_path_instep_pulse_plug | through, toppled+toppled | 20.5 (+0.0) | 579 (-0.51) | 125 (-1.29) | 3.8 / 16.4 / 4.3 | 96 |
| b5_ball_v10 (impact, 10 m/s) | reference | through, toppled | 9.5 | 423 | 85 | 2723.8 / 3350.1 / 3077.5 | |
| | threshold | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 3.6 / 8.5 / 6.0 | 43 |
| | load_path | through, toppled | 10.6 (+1.0) | 1741 (+2.04) | 587 (+2.77) | 4.7 / 23.1 / 5.6 | 80 |
| | impact_local | **stops, held** | 4.6 (-5.0) | 0 (-8.73) | 1 (-5.43) | 2.0 / 4.9 / 3.7 | 13 |
| | load_path_instep_pulse | through, toppled | 9.5 (-0.1) | 1555 (+1.88) | 460 (+2.42) | 5.0 / 31.0 / 7.4 | 84 |
| | load_path_instep_pulse_line | through, toppled | 10.3 (+0.7) | 1477 (+1.80) | 426 (+2.31) | 5.1 / 30.1 / 6.0 | 83 |
| | load_path_instep_pulse_plug | through, toppled (repeats differ) | 9.8 (+0.2) | 1612 (+1.93) | 485 (+2.50) | 5.0 / 35.5 / 7.8 | 83 |
| b5_ball_v15 (impact, 15 m/s) | reference | through, toppled | 14.1 | 602 | 153 | 2689.6 / 3633.5 / 3208.5 | |
| | threshold | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 3.5 / 9.5 / 6.3 | 46 |
| | load_path | through, toppled | 15.0 (+0.9) | 1873 (+1.64) | 714 (+2.22) | 4.3 / 22.3 / 5.1 | 85 |
| | impact_local | **stops, held** | 4.6 (-9.5) | 0 (-9.24) | 1 (-6.27) | 2.0 / 4.9 / 4.8 | 9 |
| | load_path_instep_pulse | through, toppled | 13.5 (-0.6) | 1052 (+0.80) | 173 (+0.18) | 5.3 / 35.2 / 6.7 | 92 |
| | load_path_instep_pulse_line | through, toppled | 14.7 (+0.6) | 1569 (+1.38) | 498 (+1.70) | 4.4 / 33.7 / 5.1 | 87 |
| | load_path_instep_pulse_plug | through, toppled (repeats differ) | 15.3 (+1.2) | 485 (-0.31) | 85 (-0.84) | 4.5 / 33.6 / 6.5 | 95 |
| b5_ball_v20 (impact, 20 m/s) | reference | through, toppled | 18.5 | 625 | 154 | 3264.4 / 4132.4 / 3484.8 | |
| | threshold | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 3.6 / 9.6 / 6.5 | 46 |
| | load_path | through, toppled | 20.2 (+1.7) | 1907 (+1.61) | 748 (+2.27) | 4.1 / 24.1 / 21.4 | 85 |
| | impact_local | **through, holed** | 8.4 (-10.1) | 62 (-3.31) | 2 (-5.69) | 1.9 / 6.7 / 2.7 | 12 |
| | load_path_instep_pulse | through, toppled | 20.0 (+1.6) | 1467 (+1.23) | 382 (+1.31) | 5.3 / 34.9 / 7.0 | 88 |
| | load_path_instep_pulse_line | through, toppled | 20.1 (+1.7) | 571 (-0.13) | 79 (-0.95) | 4.4 / 35.1 / 6.4 | 97 |
| | load_path_instep_pulse_plug | through, toppled | 20.1 (+1.6) | 571 (-0.13) | 79 (-0.95) | 4.8 / 32.4 / 6.8 | 97 |
| b5_ball_v30 (impact, 30 m/s) | reference | through, toppled | 27.4 | 717 | 195 | 2875.6 / 3763.4 / 3331.6 | |
| | threshold | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 3.8 / 9.7 / 6.2 | 43 |
| | load_path | through, toppled | 29.0 (+1.6) | 1929 (+1.43) | 770 (+1.98) | 4.1 / 21.8 / 4.7 | 87 |
| | impact_local | **through, holed** | 21.5 (-5.9) | 62 (-3.51) | 2 (-6.03) | 1.8 / 6.7 / 3.0 | 20 |
| | load_path_instep_pulse | through, toppled | 29.3 (+1.9) | 1441 (+1.01) | 409 (+1.06) | 6.6 / 35.8 / 8.1 | 90 |
| | load_path_instep_pulse_line | through, toppled | 29.0 (+1.6) | 1031 (+0.52) | 217 (+0.15) | 5.5 / 35.7 / 6.9 | 94 |
| | load_path_instep_pulse_plug | through, toppled (repeats differ) | 29.4 (+2.0) | 1039 (+0.53) | 220 (+0.17) | 5.6 / 34.1 / 7.6 | 94 |
| b5_ball_v40 (impact, 40 m/s) | reference | through, toppled | 36.4 | 833 | 231 | 3096.3 / 4624.4 / 4225.9 | |
| | threshold | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 4.1 / 13.3 / 13.3 | 91 |
| | load_path | through, toppled | 37.5 (+1.1) | 1938 (+1.22) | 779 (+1.75) | 3.9 / 23.8 / 4.5 | 89 |
| | impact_local | **through, holed** | 31.8 (-4.6) | 62 (-3.73) | 2 (-6.27) | 1.8 / 6.1 / 3.4 | 22 |
| | load_path_instep_pulse | through, toppled | 37.5 (+1.1) | 1359 (+0.71) | 331 (+0.52) | 5.6 / 34.2 / 7.5 | 93 |
| | load_path_instep_pulse_line | through, toppled | 37.3 (+0.9) | 1284 (+0.62) | 297 (+0.36) | 4.8 / 36.1 / 6.0 | 94 |
| | load_path_instep_pulse_plug | through, toppled (repeats differ) | 39.4 (+3.0) | 1182 (+0.50) | 254 (+0.14) | 5.4 / 31.6 / 7.0 | 94 |
| house_ball_ram (impact, 12 m/s) | reference | stops, holed | 6.4 | 215 | 51 | 9142.9 / 9643.1 / 9706.2 | |
| | threshold | **stops, held** | 4.4 (-2.0) | 18 (-3.51) | 1 (-4.70) | 3.6 / 4.7 / 4.7 | 21 |
| | load_path | stops, holed | 6.7 (+0.3) | 669 (+1.63) | 171 (+1.73) | 4.0 / 17.6 / 12.0 | 86 |
| | impact_local | **stops, held** | 4.2 (-2.2) | 0 (-7.75) | 1 (-4.70) | 2.9 / 4.0 / 4.0 | 20 |
| | load_path_instep_pulse | stops, holed | 3.9 (-2.5) | 124 (-0.79) | 15 (-1.70) | 3.6 / 22.7 / 14.2 | 88 |
| | load_path_instep_pulse_line | stops, holed | 3.3 (-3.1) | 173 (-0.31) | 28 (-0.84) | 3.4 / 22.3 / 12.8 | 91 |
| | load_path_instep_pulse_plug | stops, holed | 3.3 (-3.1) | 167 (-0.36) | 26 (-0.95) | 3.7 / 22.9 / 13.7 | 90 |
| house_ball_v60 (impact, 60 m/s) | reference | stops, holed | 4.7 | 213 | 49 | 12745.0 / 13296.6 / 13343.7 | |
| | threshold | **through, held** | 18.6 (+14.0) | 38 (-2.46) | 1 (-4.64) | 3.7 / 4.6 / 4.1 | 24 |
| | load_path | stops, holed | 4.4 (-0.3) | 601 (+1.49) | 146 (+1.56) | 3.7 / 17.6 / 4.8 | 87 |
| | impact_local | **stops, held** | 4.6 (-0.1) | 0 (-7.74) | 1 (-4.64) | 3.0 / 4.2 / 4.1 | 25 |
| | load_path_instep_pulse | **stops, held** | 4.3 (-0.4) | 29 (-2.83) | 2 (-4.06) | 2.8 / 23.5 / 3.4 | 26 |
| | load_path_instep_pulse_line | **stops, held** | 4.3 (-0.4) | 29 (-2.83) | 2 (-4.06) | 2.6 / 21.4 / 3.1 | 26 |
| | load_path_instep_pulse_plug | **stops, held** | 4.3 (-0.4) | 29 (-2.83) | 2 (-4.06) | 2.9 / 20.9 / 4.2 | 26 |
| house_heavy_ram_v5 (impact, 5 m/s) | reference | stops, holed | 4.1 | 225 | 51 | 12037.1 / 12621.7 / 12654.8 | |
| | threshold | **stops, held** | 4.7 (+0.6) | 26 (-3.07) | 1 (-4.70) | 3.2 / 4.6 / 4.7 | 22 |
| | load_path | stops, holed | 3.5 (-0.6) | 525 (+1.22) | 119 (+1.21) | 4.0 / 14.6 / 14.6 | 87 |
| | impact_local | **stops, held** | 3.4 (-0.7) | 0 (-7.82) | 1 (-4.70) | 3.0 / 4.0 / 4.0 | 22 |
| | load_path_instep_pulse | stops, holed | 2.6 (-1.5) | 513 (+1.19) | 106 (+1.04) | 4.1 / 19.1 / 19.7 | 83 |
| | load_path_instep_pulse_line | stops, holed | 2.6 (-1.5) | 510 (+1.18) | 103 (+1.00) | 3.8 / 17.6 / 18.1 | 83 |
| | load_path_instep_pulse_plug | stops, holed | 3.9 (-0.2) | 519 (+1.20) | 115 (+1.16) | 4.1 / 20.5 / 22.2 | 89 |
| tall_wall_ball_v25 (impact, 25 m/s) | reference | through, toppled | 4.2 | 482 | 55 | 11284.8 / 11857.1 / 12012.0 | |
| | threshold | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 3.5 / 8.6 / 5.1 | 12 |
| | load_path | **stops, holed** | 3.5 (-0.7) | 1332 (+1.46) | 67 (+0.28) | 3.5 / 37.0 / 8.2 | 37 |
| | impact_local | **stops, held** | 4.7 (+0.5) | 0 (-8.92) | 1 (-4.81) | 3.3 / 4.5 / 4.3 | 24 |
| | load_path_instep_pulse | **stops, holed** | 3.4 (-0.8) | 48 (-3.30) | 9 (-2.49) | 2.9 / 90.9 / 5.2 | 24 |
| | load_path_instep_pulse_line | **through, holed** | 14.1 (+9.9) | 76 (-2.65) | 21 (-1.35) | 2.9 / 91.4 / 3.3 | 18 |
| | load_path_instep_pulse_plug | **through, holed** | 9.0 (+4.8) | 76 (-2.65) | 21 (-1.35) | 3.2 / 87.9 / 3.6 | 23 |
| tall_wall_ball_v75 (impact, 75 m/s) | reference | through, toppled | 23.2 | 695 | 140 | 9094.8 / 9990.6 / 10642.4 | |
| | threshold | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 4.0 / 9.3 / 6.6 | 25 |
| | load_path | through, toppled | 41.7 (+18.4) | 3328 (+2.26) | 1018 (+2.85) | 6.8 / 39.7 / 8.2 | 75 |
| | impact_local | **stops, holed** | 4.7 (-18.5) | 68 (-3.33) | 6 (-4.33) | 3.0 / 8.1 / 4.1 | 19 |
| | load_path_instep_pulse | **stops, holed** | 3.4 (-19.9) | 48 (-3.83) | 9 (-3.82) | 3.0 / 88.3 / 5.2 | 18 |
| | load_path_instep_pulse_line | **through, holed** | 38.0 (+14.7) | 81 (-3.09) | 25 (-2.44) | 3.1 / 89.3 / 4.4 | 20 |
| | load_path_instep_pulse_plug | **through, holed** | 25.8 (+2.5) | 80 (-3.10) | 25 (-2.44) | 3.4 / 89.4 / 3.9 | 24 |
| wall_glance45_v60 (impact, 60 m/s) | reference | through, toppled | 27.0 | 626 | 140 | 3667.7 / 4593.3 / 4421.0 | |
| | threshold | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 4.0 / 7.8 / 4.7 | 26 |
| | load_path | through, toppled | 23.2 (-3.9) | 1808 (+1.53) | 652 (+2.21) | 4.8 / 22.4 / 5.8 | 86 |
| | impact_local | **stops, holed** | 4.6 (-22.4) | 66 (-3.23) | 2 (-5.55) | 3.2 / 8.6 / 4.7 | 16 |
| | load_path_instep_pulse | **stops, holed** | 3.7 (-23.4) | 40 (-3.93) | 10 (-3.68) | 3.1 / 34.1 / 4.8 | 15 |
| | load_path_instep_pulse_line | **stops, holed** | 3.8 (-23.2) | 84 (-2.88) | 21 (-2.68) | 3.2 / 31.1 / 3.5 | 16 |
| | load_path_instep_pulse_plug | **stops, holed** | 3.0 (-24.0) | 537 (-0.22) | 72 (-0.95) | 3.7 / 34.5 / 17.6 | 38 |

| Model | Standing-load score | Impact score | Steady frame ms, worst (scene) | Scenes over 8.3 / 16.7 ms / own frame |
|---|---|---|---|---|
| threshold | 63 (6/10 outcomes) | 43 (4/16 outcomes) | 13.7 (floor_drop_1m) | 2 / 0 / 2 of 26 |
| load_path | 93 (10/10 outcomes) | 73 (12/16 outcomes) | 48.0 (arch) | 10 / 4 / 4 of 26 |
| impact_local | 63 (6/10 outcomes) | 25 (1/16 outcomes) | 10.1 (floor_drop_1m) | 2 / 0 / 2 of 26 |
| load_path_instep_pulse | 93 (10/10 outcomes) | 69 (11/16 outcomes) | 19.7 (house_heavy_ram_v5) | 3 / 1 / 3 of 26 |
| load_path_instep_pulse_line | 93 (10/10 outcomes) | 70 (11/16 outcomes) | 20.2 (floor_drop_1m) | 3 / 2 / 3 of 26 |
| load_path_instep_pulse_plug | 93 (10/10 outcomes) | 74 (11/16 outcomes) | 22.2 (house_heavy_ram_v5) | 4 / 2 / 4 of 26 |
