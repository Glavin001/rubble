| Scene | Model | Outcome | Exit m/s (error) | Bonds (log2) | Fragments (log2) | Frame ms median / p95 / worst after 5 | Score |
|---|---|---|---|---|---|---|---|
| wall_shot_spall (impact, 100 m/s) | reference | through, holed | 9.4 | 74 | 15 | 889.9 / 1011.1 / 1011.1 | |
| | threshold | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.0 / 50.8 / 3.7 | 72 |
| | threshold_instep | through, holed | 46.3 (+37.0) | 119 (+0.68) | 35 (+1.17) | 3.0 / 88.1 / 3.8 | 85 |
| | load_path | **through, toppled** | 44.2 (+34.8) | 356 (+2.25) | 112 (+2.82) | 4.7 / 88.9 / 5.9 | 23 |
| | load_path_eof | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 3.0 / 51.5 / 3.7 | 72 |
| | load_path_eof_analytic | **stops, holed** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.7 / 55.3 / 3.4 | 42 |
| | load_path_eof_analytic_static | **stops, holed** | 2.3 (-7.1) | 100 (+0.43) | 3 (-2.00) | 2.9 / 63.9 / 3.1 | 45 |
| | load_path_eof_analytic_dynamic | **stops, holed** | 2.3 (-7.1) | 90 (+0.28) | 3 (-2.00) | 2.8 / 61.9 / 3.1 | 46 |
| | load_path_instep_dynamic | **through, toppled** | 18.8 (+9.5) | 110 (+0.57) | 11 (-0.42) | 4.5 / 92.7 / 5.1 | 43 |
| | impact_local | **stops, holed** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 2.6 / 51.9 / 2.8 | 42 |
| | blast_gpu | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 4.4 / 55.0 / 5.7 | 72 |
| | blast_gpu_section | through, holed | 100.0 (+90.7) | 119 (+0.68) | 35 (+1.17) | 7.0 / 85.2 / 8.4 | 72 |
| | threshold_ccd | through, holed | 20.7 (+11.3) | 119 (+0.68) | 35 (+1.17) | 5.5 / 91.3 / 8.8 | 92 |
| | impact_local_ccd | **stops, holed** | 2.3 (-7.1) | 45 (-0.71) | 3 (-2.00) | 3.6 / 99.2 / 4.3 | 42 |
| wall_shot_perforate (impact, 250 m/s) | reference | through, holed | 49.7 | 89 | 18 | 813.6 / 864.2 / 826.8 | |
| | threshold | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.2 / 49.3 / 3.6 | 12 |
| | threshold_instep | **through, toppled** | 104.2 (+54.5) | 387 (+2.11) | 139 (+2.88) | 3.4 / 87.2 / 3.5 | 27 |
| | load_path | **through, toppled** | 104.4 (+54.7) | 464 (+2.37) | 185 (+3.29) | 4.3 / 89.9 / 4.6 | 25 |
| | load_path_eof | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 3.2 / 51.9 / 3.5 | 12 |
| | load_path_eof_analytic | through, holed | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 4.1 / 54.7 / 6.6 | 84 |
| | load_path_eof_analytic_static | through, holed | 25.0 (-24.7) | 69 (-0.36) | 2 (-2.66) | 2.5 / 61.3 / 3.3 | 95 |
| | load_path_eof_analytic_dynamic | through, holed | 25.0 (-24.7) | 64 (-0.47) | 2 (-2.66) | 2.5 / 63.3 / 3.3 | 94 |
| | load_path_instep_dynamic | **through, toppled** | 51.0 (+1.3) | 305 (+1.77) | 70 (+1.90) | 4.0 / 92.1 / 4.8 | 35 |
| | impact_local | through, holed | 25.0 (-24.7) | 28 (-1.63) | 2 (-2.66) | 2.7 / 49.8 / 3.6 | 84 |
| | blast_gpu | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 4.9 / 54.0 / 5.6 | 12 |
| | blast_gpu_section | **through, toppled** | 250.0 (+200.3) | 388 (+2.11) | 140 (+2.89) | 7.7 / 58.9 / 8.3 | 12 |
| | threshold_ccd | **through, toppled** | 76.9 (+27.2) | 388 (+2.11) | 140 (+2.89) | 4.4 / 91.7 / 4.9 | 30 |
| | impact_local_ccd | **stops, holed** | 0.2 (-49.5) | 28 (-1.63) | 2 (-2.66) | 3.1 / 94.1 / 3.7 | 31 |
| wall_row_shot (impact, 250 m/s) | reference | through, holed+toppled | 8.2 | 291 | 71 | 1626.2 / 2084.9 / 1697.9 | |
| | threshold | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.5 / 52.7 / 4.0 | 14 |
| | threshold_instep | **stops, toppled+held** | 1.8 (-6.4) | 387 (+0.41) | 140 (+0.97) | 4.0 / 87.8 / 5.8 | 46 |
| | load_path | **stops, toppled+held** | 1.8 (-6.4) | 473 (+0.70) | 187 (+1.38) | 3.8 / 88.9 / 4.3 | 44 |
| | load_path_eof | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 3.6 / 52.7 / 3.8 | 14 |
| | load_path_eof_analytic | **stops, holed+held** | 1.1 (-7.1) | 255 (-0.19) | 56 (-0.34) | 3.8 / 53.6 / 4.4 | 48 |
| | load_path_eof_analytic_static | **stops, holed+held** | 1.1 (-7.1) | 296 (+0.02) | 56 (-0.34) | 3.6 / 61.7 / 4.7 | 49 |
| | load_path_eof_analytic_dynamic | **stops, holed+held** | 1.1 (-7.1) | 291 (+0.00) | 56 (-0.34) | 3.6 / 55.5 / 3.9 | 49 |
| | load_path_instep_dynamic | **stops, toppled+held** | 2.0 (-6.2) | 223 (-0.38) | 50 (-0.50) | 4.0 / 91.2 / 4.8 | 46 |
| | impact_local | **through, holed+holed** | 8.5 (+0.4) | 108 (-1.42) | 34 (-1.04) | 3.4 / 52.9 / 4.2 | 38 |
| | blast_gpu | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 4.3 / 54.7 / 5.8 | 14 |
| | blast_gpu_section | **through, toppled+toppled** | 250.0 (+241.8) | 776 (+1.41) | 280 (+1.96) | 6.3 / 57.6 / 12.2 | 14 |
| | threshold_ccd | **through, toppled+toppled** | 12.8 (+4.6) | 778 (+1.42) | 282 (+1.97) | 4.2 / 92.4 / 5.2 | 38 |
| | impact_local_ccd | **stops, holed+holed** | 0.5 (-7.6) | 108 (-1.42) | 34 (-1.04) | 5.5 / 93.0 / 9.0 | 37 |
| plate_weight (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 63.6 / 66.4 / 66.1 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 1.8 / 49.6 / 2.9 | 17 |
| | threshold_instep | **stands** | — | 0 (-2.00) | 1 (-0.58) | 4.2 / 88.6 / 4.6 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.4 / 88.5 / 4.9 | 87 |
| | load_path_eof | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.2 / 51.2 / 3.2 | 87 |
| | load_path_eof_analytic | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.9 / 53.0 / 6.1 | 87 |
| | load_path_eof_analytic_static | breaks | — | 6 (+0.81) | 3 (+0.42) | 5.7 / 59.2 / 8.4 | 87 |
| | load_path_eof_analytic_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 3.0 / 49.8 / 4.8 | 87 |
| | load_path_instep_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 4.2 / 90.4 / 5.0 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.3 / 51.3 / 3.5 | 17 |
| | blast_gpu | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.7 / 53.4 / 5.6 | 17 |
| | blast_gpu_section | breaks | — | 12 (+1.70) | 5 (+1.00) | 4.5 / 54.8 / 5.6 | 72 |
| | threshold_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 5.1 / 93.0 / 6.2 | 17 |
| | impact_local_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 6.5 / 144.2 / 15.0 | 17 |
| house_idle (standing, 0 m/s) | reference | stands | — | 0 | 1 | 262.8 / 280.3 / 268.5 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.3 / 77.5 / 3.6 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.1 / 115.1 / 4.4 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 115.3 / 2.9 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 80.3 / 2.3 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 4.1 / 81.7 / 4.8 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 4.0 / 81.2 / 4.4 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 81.1 / 4.2 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 4.2 / 123.0 / 5.3 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 79.1 / 3.3 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 83.7 / 6.1 | 100 |
| | blast_gpu_section | **breaks** | — | 13 (+3.81) | 1 (+0.00) | 5.1 / 85.9 / 13.7 | 0 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 120.7 / 4.2 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 6.6 / 175.0 / 19.0 | 100 |
| plate_weight_a10 (standing, 0 m/s) | reference | breaks | — | 3 | 2 | 41.9 / 45.8 / 46.8 | |
| | threshold | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.5 / 3.7 / 4.1 | 17 |
| | threshold_instep | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.8 / 4.1 / 4.3 | 17 |
| | load_path | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.4 / 5.3 / 2.9 | 87 |
| | load_path_eof | breaks | — | 6 (+0.81) | 3 (+0.42) | 1.8 / 4.3 / 4.9 | 87 |
| | load_path_eof_analytic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.5 / 4.4 / 4.4 | 87 |
| | load_path_eof_analytic_static | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.5 / 4.2 / 4.2 | 87 |
| | load_path_eof_analytic_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 2.6 / 4.4 / 4.6 | 87 |
| | load_path_instep_dynamic | breaks | — | 6 (+0.81) | 3 (+0.42) | 6.8 / 11.7 / 17.6 | 87 |
| | impact_local | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.2 / 3.4 / 3.4 | 17 |
| | blast_gpu | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.8 / 3.9 / 4.5 | 17 |
| | blast_gpu_section | breaks | — | 12 (+1.70) | 5 (+1.00) | 3.3 / 5.3 / 6.0 | 72 |
| | threshold_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 2.3 / 3.7 / 3.7 | 17 |
| | impact_local_ccd | **stands** | — | 0 (-2.00) | 1 (-0.58) | 3.2 / 8.9 / 56.7 | 17 |
| plate_weight_a05 (standing, 0 m/s) | reference | breaks | — | 12 | 2 | 803.6 / 863.7 / 863.7 | |
| | threshold | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.3 / 4.0 / 4.1 | 0 |
| | threshold_instep | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.8 / 4.6 / 4.7 | 0 |
| | load_path | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.5 / 5.3 / 4.1 | 86 |
| | load_path_eof | breaks | — | 22 (+0.82) | 4 (+0.74) | 1.9 / 4.3 / 4.2 | 86 |
| | load_path_eof_analytic | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.4 / 4.4 / 3.9 | 86 |
| | load_path_eof_analytic_static | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.5 / 4.4 / 4.0 | 86 |
| | load_path_eof_analytic_dynamic | breaks | — | 22 (+0.82) | 4 (+0.74) | 2.6 / 4.5 / 6.1 | 86 |
| | load_path_instep_dynamic | breaks | — | 22 (+0.82) | 4 (+0.74) | 4.3 / 7.7 / 12.5 | 86 |
| | impact_local | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.3 / 3.9 / 3.8 | 0 |
| | blast_gpu | **stands** | — | 0 (-3.70) | 1 (-0.58) | 3.4 / 4.3 / 5.0 | 0 |
| | blast_gpu_section | breaks | — | 12 (+0.00) | 2 (+0.00) | 5.1 / 8.0 / 13.7 | 100 |
| | threshold_ccd | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.8 / 4.5 / 4.4 | 0 |
| | impact_local_ccd | **stands** | — | 0 (-3.70) | 1 (-0.58) | 2.6 / 6.6 / 8.5 | 0 |
| plate_idle_a10 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 4.0 / 4.1 / 4.3 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 2.8 / 2.9 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 3.6 / 3.8 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 4.5 / 5.1 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.4 / 3.1 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.7 / 3.9 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 3.4 / 4.8 / 8.2 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.3 / 3.5 / 3.5 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.8 / 4.4 / 5.0 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 2.9 / 2.9 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 4.0 / 4.2 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.9 / 7.5 / 22.1 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 3.8 / 4.8 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.9 / 9.7 / 15.1 | 100 |
| plate_idle_a05 (standing, 0 m/s) | reference | stands | — | 0 | 1 | 43.5 / 44.6 / 44.9 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 3.1 / 3.4 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 3.6 / 3.7 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 4.1 / 4.1 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.9 / 3.9 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 7.6 / 9.8 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.5 / 3.6 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.8 / 4.4 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.5 / 4.3 / 4.7 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 3.0 / 3.1 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 5.0 / 5.1 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 6.5 / 7.4 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.5 / 4.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 4.1 / 10.0 / 14.2 | 100 |
| overhang_thin (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.3 / 2.3 / 2.4 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 3.1 / 3.2 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 3.5 / 3.5 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 2.8 / 4.0 / 4.3 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.6 / 3.4 / 3.9 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 4.7 / 6.0 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.2 / 3.3 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.6 / 4.7 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 4.1 / 4.4 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 2.9 / 3.0 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 4.6 / 4.8 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 3.4 / 11.2 / 19.9 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 7.5 / 15.7 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.9 / 10.7 / 18.1 | 100 |
| overhang_thick (standing, 0 m/s) | reference | stands | — | 0 | 1 | 2.7 / 2.9 / 4.7 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 3.1 / 3.2 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 3.3 / 3.6 / 3.8 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 4.3 / 10.1 / 12.8 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 1.7 / 3.5 / 3.5 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.8 / 4.5 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.3 / 3.3 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.5 / 3.7 / 4.2 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.7 / 4.0 / 4.3 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 2.9 / 2.9 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 4.6 / 5.1 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 4.5 / 13.5 / 22.2 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 4.2 / 11.4 / 17.5 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 7.5 / 10.6 | 100 |
| arch (standing, 0 m/s, 1 ms frames) | reference | stands | — | 0 | 1 | 0.0 / 0.0 / 0.1 | |
| | threshold | stands | — | 0 (+0.00) | 1 (+0.00) | 2.0 / 2.6 / 3.6 | 100 |
| | threshold_instep | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.3 / 4.2 | 100 |
| | load_path | stands | — | 0 (+0.00) | 1 (+0.00) | 3.0 / 4.0 / 5.6 | 100 |
| | load_path_eof | stands | — | 0 (+0.00) | 1 (+0.00) | 2.6 / 5.9 / 27.4 | 100 |
| | load_path_eof_analytic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.4 / 3.9 / 14.1 | 100 |
| | load_path_eof_analytic_static | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 6.6 / 60.6 | 100 |
| | load_path_eof_analytic_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 2.9 / 5.9 | 100 |
| | load_path_instep_dynamic | stands | — | 0 (+0.00) | 1 (+0.00) | 3.1 / 3.8 / 5.0 | 100 |
| | impact_local | stands | — | 0 (+0.00) | 1 (+0.00) | 2.2 / 2.8 / 3.8 | 100 |
| | blast_gpu | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 3.5 / 6.5 | 100 |
| | blast_gpu_section | stands | — | 0 (+0.00) | 1 (+0.00) | 3.2 / 7.6 / 34.4 | 100 |
| | threshold_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.7 / 6.7 / 29.0 | 100 |
| | impact_local_ccd | stands | — | 0 (+0.00) | 1 (+0.00) | 2.1 / 5.3 / 18.8 | 100 |
| floor_drop_1m (standing, 0 m/s, 1 ms frames) | reference | breaks | — | 100 | 35 | 20.7 / 50.6 / 61.6 | |
| | threshold | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.5 / 5.9 / 6.1 | 0 |
| | threshold_instep | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.8 / 6.1 / 11.1 | 0 |
| | load_path | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.9 / 3.4 / 10.6 | 69 |
| | load_path_eof | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.7 / 5.9 / 15.8 | 69 |
| | load_path_eof_analytic | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.7 / 6.2 / 16.9 | 69 |
| | load_path_eof_analytic_static | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.1 / 7.1 / 19.9 | 69 |
| | load_path_eof_analytic_dynamic | breaks | — | 359 (+1.83) | 199 (+2.47) | 2.5 / 2.9 / 9.7 | 69 |
| | load_path_instep_dynamic | breaks | — | 359 (+1.83) | 199 (+2.47) | 3.0 / 4.3 / 12.2 | 69 |
| | impact_local | **stands** | — | 0 (-6.66) | 2 (-3.58) | 5.5 / 5.8 / 10.7 | 0 |
| | blast_gpu | breaks | — | 16 (-2.57) | 6 (-2.36) | 3.3 / 9.2 / 13.5 | 57 |
| | blast_gpu_section | breaks | — | 348 (+1.79) | 188 (+2.39) | 4.3 / 9.3 / 35.4 | 70 |
| | threshold_ccd | **stands** | — | 0 (-6.66) | 2 (-3.58) | 6.2 / 8.4 / 23.0 | 0 |
| | impact_local_ccd | **stands** | — | 0 (-6.66) | 2 (-3.58) | 6.0 / 8.2 / 20.6 | 0 |
| wall_ball_ram (impact, 40 m/s) | reference | through, toppled | 32.3 | 391 | 137 | 407.4 / 1000.9 / 682.5 | |
| | threshold | through, toppled | 37.1 (+4.8) | 414 (+0.08) | 157 (+0.20) | 3.0 / 10.5 / 3.5 | 96 |
| | threshold_instep | through, toppled | 36.6 (+4.3) | 414 (+0.08) | 157 (+0.20) | 3.5 / 8.7 / 5.1 | 97 |
| | load_path | through, toppled | 35.5 (+3.2) | 483 (+0.30) | 195 (+0.51) | 3.3 / 6.2 / 4.9 | 95 |
| | load_path_eof | through, toppled | 37.1 (+4.8) | 414 (+0.08) | 157 (+0.20) | 3.3 / 11.9 / 4.5 | 96 |
| | load_path_eof_analytic | **through, holed** | 14.1 (-18.3) | 36 (-3.41) | 2 (-5.52) | 3.2 / 6.6 / 4.6 | 14 |
| | load_path_eof_analytic_static | **through, holed** | 14.3 (-18.0) | 133 (-1.55) | 7 (-4.11) | 2.7 / 3.8 / 3.2 | 26 |
| | load_path_eof_analytic_dynamic | **through, holed** | 14.3 (-18.0) | 138 (-1.50) | 7 (-4.11) | 2.6 / 4.2 / 3.6 | 26 |
| | load_path_instep_dynamic | through, toppled | 35.5 (+3.1) | 507 (+0.37) | 219 (+0.67) | 3.5 / 10.8 / 13.3 | 95 |
| | impact_local | **through, holed** | 14.1 (-18.3) | 36 (-3.41) | 2 (-5.52) | 2.6 / 6.2 / 4.1 | 14 |
| | blast_gpu | through, toppled | 37.1 (+4.8) | 414 (+0.08) | 157 (+0.20) | 5.1 / 7.1 / 6.0 | 96 |
| | blast_gpu_section | through, toppled | 37.1 (+4.8) | 424 (+0.12) | 162 (+0.24) | 5.7 / 9.3 / 15.1 | 96 |
| | threshold_ccd | through, toppled | 35.8 (+3.5) | 414 (+0.08) | 157 (+0.20) | 3.5 / 10.8 / 4.7 | 97 |
| | impact_local_ccd | **through, holed** | 13.3 (-19.1) | 44 (-3.12) | 5 (-4.52) | 3.1 / 6.9 / 4.7 | 13 |
| wall_row2_ball (impact, 40 m/s) | reference | through, toppled+toppled | 20.5 | 824 | 307 | 1014.1 / 2353.3 / 1519.5 | |
| | threshold | through, toppled+toppled | 37.1 (+16.7) | 828 (+0.01) | 314 (+0.03) | 3.2 / 11.0 / 3.7 | 90 |
| | threshold_instep | through, toppled+toppled | 29.9 (+9.4) | 794 (-0.05) | 298 (-0.04) | 3.4 / 9.6 / 5.7 | 94 |
| | load_path | through, toppled+toppled | 30.4 (+9.9) | 966 (+0.23) | 390 (+0.34) | 3.6 / 12.8 / 7.1 | 92 |
| | load_path_eof | through, toppled+toppled | 37.1 (+16.7) | 828 (+0.01) | 314 (+0.03) | 3.2 / 12.1 / 4.7 | 90 |
| | load_path_eof_analytic | **through, holed+holed** | 9.4 (-11.1) | 374 (-1.14) | 102 (-1.58) | 6.2 / 19.7 / 10.4 | 34 |
| | load_path_eof_analytic_static | **through, holed+holed** | 9.4 (-11.1) | 387 (-1.09) | 76 (-2.00) | 5.8 / 16.9 / 10.2 | 34 |
| | load_path_eof_analytic_dynamic | **through, holed+holed** | 9.4 (-11.1) | 392 (-1.07) | 76 (-2.00) | 5.8 / 14.1 / 10.5 | 34 |
| | load_path_instep_dynamic | through, toppled+toppled | 30.5 (+10.1) | 1012 (+0.30) | 436 (+0.50) | 6.0 / 12.9 / 11.7 | 91 |
| | impact_local | **through, holed+holed** | 9.5 (-11.0) | 149 (-2.46) | 47 (-2.68) | 5.5 / 19.4 / 10.0 | 23 |
| | blast_gpu | through, toppled+toppled | 37.1 (+16.7) | 828 (+0.01) | 314 (+0.03) | 4.9 / 6.8 / 6.4 | 90 |
| | blast_gpu_section | through, toppled+toppled | 37.1 (+16.7) | 838 (+0.02) | 319 (+0.06) | 6.0 / 8.2 / 7.5 | 89 |
| | threshold_ccd | through, toppled+toppled | 32.3 (+11.8) | 828 (+0.01) | 314 (+0.03) | 5.4 / 15.2 / 7.7 | 93 |
| | impact_local_ccd | **through, holed+holed** | 9.5 (-11.0) | 154 (-2.41) | 48 (-2.65) | 6.0 / 11.6 / 11.6 | 23 |
| b5_ball_v10 (impact, 10 m/s) | reference | through, toppled | 9.5 | 423 | 85 | 2723.8 / 3350.1 / 3077.5 | |
| | threshold | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 3.2 / 6.9 / 4.2 | 43 |
| | threshold_instep | **through, holed** | 10.5 (+1.0) | 291 (-0.54) | 99 (+0.22) | 3.2 / 7.3 / 6.8 | 43 |
| | load_path | through, toppled | 10.6 (+1.0) | 1741 (+2.04) | 587 (+2.77) | 4.6 / 14.4 / 5.2 | 80 |
| | load_path_eof | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 3.3 / 8.0 / 5.5 | 43 |
| | load_path_eof_analytic | **stops, held** | 4.6 (-5.0) | 0 (-8.73) | 1 (-5.43) | 6.3 / 11.5 / 11.5 | 13 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.6 (-5.0) | 1675 (+1.98) | 544 (+2.66) | 4.4 / 32.9 / 6.0 | 21 |
| | load_path_eof_analytic_dynamic | **stops, toppled** | 4.6 (-5.0) | 1448 (+1.77) | 387 (+2.17) | 4.9 / 30.2 / 5.3 | 23 |
| | load_path_instep_dynamic | through, toppled | 10.6 (+1.0) | 1500 (+1.82) | 421 (+2.29) | 7.9 / 29.2 / 13.9 | 82 |
| | impact_local | **stops, held** | 4.6 (-5.0) | 0 (-8.73) | 1 (-5.43) | 2.9 / 4.4 / 4.1 | 13 |
| | blast_gpu | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 4.6 / 11.3 / 7.1 | 43 |
| | blast_gpu_section | **through, holed** | 10.6 (+1.1) | 297 (-0.51) | 101 (+0.25) | 6.0 / 6.8 / 7.9 | 43 |
| | threshold_ccd | **through, holed** | 10.4 (+0.9) | 297 (-0.51) | 101 (+0.25) | 3.4 / 10.3 / 5.6 | 44 |
| | impact_local_ccd | **stops, held** | 4.6 (-5.0) | 0 (-8.73) | 1 (-5.43) | 3.2 / 5.5 / 5.5 | 13 |
| b5_ball_v15 (impact, 15 m/s) | reference | through, toppled | 14.1 | 602 | 153 | 2689.6 / 3633.5 / 3208.5 | |
| | threshold | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 3.2 / 9.7 / 4.4 | 46 |
| | threshold_instep | **through, holed** | 15.0 (+0.9) | 489 (-0.30) | 169 (+0.14) | 3.7 / 8.6 / 7.1 | 46 |
| | load_path | through, toppled | 15.0 (+0.9) | 1873 (+1.64) | 714 (+2.22) | 4.4 / 12.0 / 5.2 | 85 |
| | load_path_eof | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 5.0 / 16.7 / 16.7 | 46 |
| | load_path_eof_analytic | **stops, held** | 4.6 (-9.5) | 0 (-9.24) | 1 (-6.27) | 6.3 / 12.2 / 12.2 | 9 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.6 (-9.5) | 1672 (+1.47) | 544 (+1.82) | 4.4 / 35.0 / 4.7 | 22 |
| | load_path_eof_analytic_dynamic | **stops, toppled** | 4.6 (-9.5) | 1662 (+1.46) | 537 (+1.80) | 4.2 / 30.8 / 4.6 | 22 |
| | load_path_instep_dynamic | through, toppled | 15.0 (+0.9) | 1730 (+1.52) | 578 (+1.91) | 6.3 / 27.6 / 13.0 | 86 |
| | impact_local | **stops, held** | 4.6 (-9.5) | 0 (-9.24) | 1 (-6.27) | 2.6 / 4.4 / 3.9 | 9 |
| | blast_gpu | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 4.5 / 10.8 / 7.1 | 46 |
| | blast_gpu_section | **through, holed** | 15.4 (+1.3) | 497 (-0.28) | 169 (+0.14) | 5.7 / 6.9 / 7.0 | 46 |
| | threshold_ccd | **through, holed** | 15.0 (+0.9) | 497 (-0.28) | 169 (+0.14) | 3.7 / 9.8 / 5.6 | 46 |
| | impact_local_ccd | **stops, held** | 4.6 (-9.5) | 0 (-9.24) | 1 (-6.27) | 3.5 / 7.7 / 10.6 | 9 |
| b5_ball_v20 (impact, 20 m/s) | reference | through, toppled | 18.5 | 625 | 154 | 3264.4 / 4132.4 / 3484.8 | |
| | threshold | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 3.3 / 9.8 / 3.6 | 46 |
| | threshold_instep | **through, holed** | 20.2 (+1.7) | 700 (+0.16) | 243 (+0.65) | 3.6 / 8.0 / 5.4 | 47 |
| | load_path | through, toppled | 20.2 (+1.7) | 1907 (+1.61) | 748 (+2.27) | 4.1 / 15.7 / 4.7 | 85 |
| | load_path_eof | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 3.4 / 9.4 / 5.4 | 46 |
| | load_path_eof_analytic | **through, holed** | 8.4 (-10.1) | 62 (-3.31) | 2 (-5.69) | 3.5 / 11.0 / 12.7 | 12 |
| | load_path_eof_analytic_static | **through, holed** | 8.4 (-10.1) | 645 (+0.05) | 27 (-2.47) | 2.7 / 7.4 / 11.9 | 37 |
| | load_path_eof_analytic_dynamic | through, toppled | 8.4 (-10.1) | 1065 (+0.77) | 206 (+0.42) | 4.4 / 6.6 / 5.6 | 81 |
| | load_path_instep_dynamic | through, toppled | 20.1 (+1.7) | 1844 (+1.56) | 685 (+2.15) | 5.6 / 33.7 / 12.7 | 85 |
| | impact_local | **through, holed** | 8.4 (-10.1) | 62 (-3.31) | 2 (-5.69) | 2.3 / 6.2 / 4.0 | 12 |
| | blast_gpu | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 4.6 / 11.6 / 6.2 | 46 |
| | blast_gpu_section | **through, holed** | 20.4 (+1.9) | 706 (+0.18) | 243 (+0.65) | 5.9 / 7.0 / 7.3 | 46 |
| | threshold_ccd | **through, holed** | 20.0 (+1.5) | 706 (+0.18) | 243 (+0.65) | 4.2 / 5.5 / 5.5 | 47 |
| | impact_local_ccd | **through, holed** | 8.1 (-10.4) | 64 (-3.27) | 3 (-5.28) | 3.5 / 7.6 / 6.1 | 12 |
| b5_ball_v30 (impact, 30 m/s) | reference | through, toppled | 27.4 | 717 | 195 | 2875.6 / 3763.4 / 3331.6 | |
| | threshold | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 3.4 / 10.0 / 3.6 | 43 |
| | threshold_instep | **through, holed** | 29.0 (+1.7) | 1155 (+0.69) | 417 (+1.09) | 3.8 / 9.4 / 5.6 | 43 |
| | load_path | through, toppled | 29.0 (+1.6) | 1929 (+1.43) | 770 (+1.98) | 4.1 / 22.1 / 5.1 | 87 |
| | load_path_eof | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 4.0 / 10.8 / 9.0 | 43 |
| | load_path_eof_analytic | **through, holed** | 21.5 (-5.9) | 62 (-3.51) | 2 (-6.03) | 3.7 / 9.9 / 12.9 | 20 |
| | load_path_eof_analytic_static | **through, holed** | 21.4 (-5.9) | 629 (-0.19) | 26 (-2.86) | 4.0 / 7.9 / 9.6 | 43 |
| | load_path_eof_analytic_dynamic | through, toppled | 21.5 (-5.9) | 998 (+0.48) | 167 (-0.22) | 4.7 / 6.5 / 5.8 | 91 |
| | load_path_instep_dynamic | through, toppled | 29.1 (+1.7) | 1934 (+1.43) | 775 (+1.99) | 4.0 / 34.9 / 4.4 | 87 |
| | impact_local | **through, holed** | 21.5 (-5.9) | 62 (-3.51) | 2 (-6.03) | 2.6 / 6.2 / 3.3 | 20 |
| | blast_gpu | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 4.4 / 12.0 / 6.2 | 43 |
| | blast_gpu_section | **through, holed** | 29.1 (+1.8) | 1159 (+0.69) | 417 (+1.09) | 5.6 / 6.9 / 6.9 | 43 |
| | threshold_ccd | **through, holed** | 28.5 (+1.1) | 1159 (+0.69) | 417 (+1.09) | 4.5 / 16.6 / 17.4 | 43 |
| | impact_local_ccd | **stops, holed** | 0.6 (-26.8) | 87 (-3.03) | 12 (-3.91) | 3.2 / 9.1 / 10.8 | 3 |
| b5_ball_v40 (impact, 40 m/s) | reference | through, toppled | 36.4 | 833 | 231 | 3096.3 / 4624.4 / 4225.9 | |
| | threshold | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 3.3 / 10.4 / 5.5 | 91 |
| | threshold_instep | through, toppled | 37.3 (+0.9) | 1608 (+0.95) | 615 (+1.41) | 3.8 / 10.3 / 8.2 | 92 |
| | load_path | through, toppled | 37.5 (+1.1) | 1938 (+1.22) | 779 (+1.75) | 4.0 / 16.4 / 4.5 | 89 |
| | load_path_eof | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 3.4 / 10.6 / 5.2 | 91 |
| | load_path_eof_analytic | **through, holed** | 31.8 (-4.6) | 62 (-3.73) | 2 (-6.27) | 3.7 / 6.1 / 6.1 | 22 |
| | load_path_eof_analytic_static | **through, holed** | 31.7 (-4.7) | 626 (-0.41) | 25 (-3.16) | 2.6 / 10.2 / 11.8 | 44 |
| | load_path_eof_analytic_dynamic | through, toppled | 31.8 (-4.6) | 853 (+0.03) | 94 (-1.29) | 4.8 / 6.8 / 6.2 | 97 |
| | load_path_instep_dynamic | through, toppled | 37.5 (+1.1) | 1948 (+1.22) | 789 (+1.77) | 3.8 / 35.3 / 4.1 | 89 |
| | impact_local | **through, holed** | 31.8 (-4.6) | 62 (-3.73) | 2 (-6.27) | 2.6 / 5.6 / 3.7 | 22 |
| | blast_gpu | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 4.6 / 14.7 / 6.5 | 91 |
| | blast_gpu_section | through, toppled | 37.8 (+1.4) | 1614 (+0.95) | 619 (+1.42) | 7.0 / 8.6 / 9.4 | 91 |
| | threshold_ccd | through, toppled | 37.0 (+0.6) | 1614 (+0.95) | 619 (+1.42) | 4.7 / 11.4 / 9.3 | 92 |
| | impact_local_ccd | **through, holed** | 2.9 (-33.5) | 72 (-3.51) | 6 (-5.05) | 5.9 / 10.7 / 16.7 | 4 |
| house_ball_ram (impact, 12 m/s) | reference | stops, holed | 6.4 | 215 | 51 | 9142.9 / 9643.1 / 9706.2 | |
| | threshold | **stops, held** | 4.4 (-2.0) | 18 (-3.51) | 1 (-4.70) | 3.8 / 8.4 / 8.7 | 21 |
| | threshold_instep | **stops, held** | 4.0 (-2.4) | 20 (-3.36) | 1 (-4.70) | 2.9 / 5.8 / 5.4 | 20 |
| | load_path | stops, holed | 6.7 (+0.3) | 669 (+1.63) | 171 (+1.73) | 3.8 / 12.1 / 10.0 | 86 |
| | load_path_eof | stops, holed | 4.4 (-2.0) | 95 (-1.17) | 18 (-1.45) | 3.9 / 6.9 / 7.0 | 86 |
| | load_path_eof_analytic | **stops, held** | 4.2 (-2.2) | 0 (-7.75) | 1 (-4.70) | 5.3 / 11.4 / 11.6 | 20 |
| | load_path_eof_analytic_static | **stops, held** | 4.2 (-2.2) | 12 (-4.05) | 1 (-4.70) | 2.3 / 20.5 / 2.9 | 20 |
| | load_path_eof_analytic_dynamic | **stops, held** | 4.2 (-2.2) | 31 (-2.75) | 1 (-4.70) | 2.2 / 22.3 / 3.0 | 22 |
| | load_path_instep_dynamic | stops, holed | 6.4 (-0.1) | 393 (+0.87) | 84 (+0.71) | 3.5 / 20.5 / 12.7 | 93 |
| | impact_local | **stops, held** | 4.2 (-2.2) | 0 (-7.75) | 1 (-4.70) | 3.0 / 4.6 / 4.1 | 20 |
| | blast_gpu | stops, holed | 4.4 (-2.0) | 152 (-0.50) | 24 (-1.06) | 4.3 / 7.9 / 8.7 | 92 |
| | blast_gpu_section | stops, holed | 4.4 (-2.0) | 514 (+1.25) | 104 (+1.01) | 7.1 / 9.5 / 10.1 | 85 |
| | threshold_ccd | **stops, held** | 4.2 (-2.3) | 20 (-3.36) | 1 (-4.70) | 3.0 / 5.4 / 4.6 | 20 |
| | impact_local_ccd | **stops, held** | 4.2 (-2.2) | 0 (-7.75) | 1 (-4.70) | 2.9 / 5.4 / 4.2 | 20 |
| house_ball_v60 (impact, 60 m/s) | reference | stops, holed | 4.7 | 213 | 49 | 12745.0 / 13296.6 / 13343.7 | |
| | threshold | **through, held** | 18.6 (+14.0) | 38 (-2.46) | 1 (-4.64) | 3.0 / 4.3 / 4.1 | 24 |
| | threshold_instep | stops, holed | 4.6 (-0.1) | 25 (-3.04) | 2 (-4.06) | 3.6 / 6.0 / 5.4 | 75 |
| | load_path | stops, holed | 4.4 (-0.3) | 601 (+1.49) | 146 (+1.56) | 3.9 / 12.0 / 4.9 | 87 |
| | load_path_eof | **through, holed** | 18.6 (+14.0) | 109 (-0.96) | 20 (-1.25) | 4.2 / 6.8 / 7.7 | 36 |
| | load_path_eof_analytic | **stops, held** | 4.6 (-0.1) | 0 (-7.74) | 1 (-4.64) | 6.4 / 10.3 / 10.3 | 25 |
| | load_path_eof_analytic_static | **stops, held** | 4.6 (-0.1) | 24 (-3.10) | 1 (-4.64) | 2.4 / 20.0 / 6.0 | 25 |
| | load_path_eof_analytic_dynamic | **stops, held** | 4.6 (-0.1) | 36 (-2.53) | 2 (-4.06) | 2.4 / 21.1 / 14.5 | 29 |
| | load_path_instep_dynamic | stops, holed | 4.3 (-0.4) | 51 (-2.04) | 2 (-4.06) | 2.7 / 21.5 / 3.0 | 83 |
| | impact_local | **stops, held** | 4.6 (-0.1) | 0 (-7.74) | 1 (-4.64) | 2.9 / 4.5 / 5.0 | 25 |
| | blast_gpu | **through, holed** | 18.6 (+14.0) | 258 (+0.28) | 49 (+0.00) | 4.7 / 7.9 / 9.2 | 42 |
| | blast_gpu_section | **through, toppled** | 18.6 (+14.0) | 627 (+1.55) | 151 (+1.60) | 5.5 / 7.5 / 7.8 | 31 |
| | threshold_ccd | **stops, held** | 4.3 (-0.4) | 18 (-3.49) | 1 (-4.64) | 2.7 / 6.1 / 3.8 | 25 |
| | impact_local_ccd | **stops, held** | 4.4 (-0.2) | 0 (-7.74) | 1 (-4.64) | 3.0 / 6.3 / 4.6 | 25 |
| house_heavy_ram_v5 (impact, 5 m/s) | reference | stops, holed | 4.1 | 225 | 51 | 12037.1 / 12621.7 / 12654.8 | |
| | threshold | **stops, held** | 4.7 (+0.6) | 26 (-3.07) | 1 (-4.70) | 3.2 / 4.1 / 4.1 | 22 |
| | threshold_instep | **stops, held** | 4.4 (+0.3) | 20 (-3.43) | 1 (-4.70) | 3.7 / 5.5 / 5.5 | 23 |
| | load_path | stops, holed | 3.5 (-0.6) | 525 (+1.22) | 119 (+1.21) | 4.0 / 7.8 / 13.5 | 87 |
| | load_path_eof | stops, holed | 4.6 (+0.4) | 133 (-0.75) | 28 (-0.84) | 4.3 / 6.9 / 11.2 | 91 |
| | load_path_eof_analytic | **stops, held** | 3.4 (-0.7) | 0 (-7.82) | 1 (-4.70) | 3.8 / 5.7 / 5.4 | 22 |
| | load_path_eof_analytic_static | stops, holed | 3.4 (-0.7) | 494 (+1.13) | 100 (+0.96) | 4.5 / 23.6 / 23.8 | 87 |
| | load_path_eof_analytic_dynamic | stops, holed | 3.4 (-0.7) | 488 (+1.11) | 105 (+1.03) | 4.3 / 20.5 / 20.6 | 87 |
| | load_path_instep_dynamic | stops, holed | 1.7 (-2.4) | 566 (+1.33) | 134 (+1.38) | 3.6 / 14.5 / 17.9 | 77 |
| | impact_local | **stops, held** | 3.4 (-0.7) | 0 (-7.82) | 1 (-4.70) | 2.8 / 4.0 / 3.9 | 22 |
| | blast_gpu | stops, holed | 4.5 (+0.4) | 165 (-0.45) | 30 (-0.75) | 4.6 / 7.2 / 7.7 | 94 |
| | blast_gpu_section | **stops, toppled** | 4.7 (+0.6) | 612 (+1.44) | 135 (+1.39) | 5.7 / 7.3 / 7.3 | 35 |
| | threshold_ccd | **stops, held** | 4.9 (+0.8) | 26 (-3.07) | 1 (-4.70) | 2.7 / 5.2 / 3.5 | 21 |
| | impact_local_ccd | **stops, held** | 3.4 (-0.7) | 0 (-7.82) | 1 (-4.70) | 3.1 / 5.8 / 5.4 | 22 |
| tall_wall_ball_v25 (impact, 25 m/s) | reference | through, toppled | 4.2 | 482 | 55 | 11284.8 / 11857.1 / 12012.0 | |
| | threshold | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 3.2 / 8.5 / 3.7 | 12 |
| | threshold_instep | **through, holed** | 6.1 (+1.9) | 79 (-2.59) | 21 (-1.35) | 3.1 / 8.7 / 4.7 | 26 |
| | load_path | **stops, holed** | 3.5 (-0.7) | 1332 (+1.46) | 67 (+0.28) | 3.7 / 34.8 / 4.1 | 37 |
| | load_path_eof | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 4.1 / 10.6 / 11.5 | 12 |
| | load_path_eof_analytic | **stops, held** | 4.7 (+0.5) | 0 (-8.92) | 1 (-4.81) | 6.2 / 7.2 / 6.8 | 24 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.7 (+0.5) | 1505 (+1.64) | 111 (+1.00) | 5.4 / 12.0 / 12.0 | 36 |
| | load_path_eof_analytic_dynamic | **stops, held** | 4.7 (+0.5) | 355 (-0.44) | 1 (-4.81) | 2.3 / 3.3 / 3.6 | 46 |
| | load_path_instep_dynamic | through, toppled | 11.5 (+7.3) | 1520 (+1.65) | 375 (+2.75) | 5.5 / 89.0 / 6.7 | 79 |
| | impact_local | **stops, held** | 4.7 (+0.5) | 0 (-8.92) | 1 (-4.81) | 3.0 / 4.5 / 4.4 | 24 |
| | blast_gpu | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 6.2 / 10.0 / 7.8 | 12 |
| | blast_gpu_section | **through, holed** | 20.4 (+16.2) | 79 (-2.59) | 21 (-1.35) | 6.6 / 10.5 / 7.7 | 12 |
| | threshold_ccd | **through, holed** | 11.8 (+7.6) | 80 (-2.58) | 22 (-1.28) | 3.5 / 12.9 / 7.1 | 21 |
| | impact_local_ccd | **stops, held** | 4.7 (+0.5) | 0 (-8.92) | 1 (-4.81) | 2.9 / 5.3 / 5.3 | 24 |
| tall_wall_ball_v75 (impact, 75 m/s) | reference | through, toppled | 23.2 | 695 | 140 | 9094.8 / 9990.6 / 10642.4 | |
| | threshold | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 3.3 / 8.2 / 4.6 | 25 |
| | threshold_instep | **through, holed** | 40.8 (+17.6) | 364 (-0.93) | 113 (-0.31) | 3.7 / 7.6 / 5.1 | 36 |
| | load_path | through, toppled | 41.7 (+18.4) | 3328 (+2.26) | 1018 (+2.85) | 7.2 / 34.3 / 8.6 | 75 |
| | load_path_eof | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 4.3 / 9.9 / 7.9 | 25 |
| | load_path_eof_analytic | **stops, holed** | 4.7 (-18.5) | 68 (-3.33) | 6 (-4.33) | 5.8 / 9.6 / 8.7 | 19 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.7 (-18.5) | 1516 (+1.12) | 106 (-0.40) | 4.8 / 6.8 / 5.9 | 34 |
| | load_path_eof_analytic_dynamic | **stops, holed** | 4.7 (-18.5) | 972 (+0.48) | 26 (-2.38) | 4.1 / 5.0 / 5.2 | 40 |
| | load_path_instep_dynamic | through, toppled | 27.1 (+3.9) | 2868 (+2.04) | 659 (+2.23) | 6.9 / 89.3 / 7.8 | 82 |
| | impact_local | **stops, holed** | 4.7 (-18.5) | 68 (-3.33) | 6 (-4.33) | 3.1 / 8.1 / 4.2 | 19 |
| | blast_gpu | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 6.5 / 9.7 / 8.0 | 25 |
| | blast_gpu_section | **through, holed** | 75.2 (+51.9) | 364 (-0.93) | 113 (-0.31) | 6.5 / 15.9 / 17.1 | 25 |
| | threshold_ccd | **through, holed** | 55.6 (+32.4) | 364 (-0.93) | 113 (-0.31) | 3.8 / 11.1 / 8.1 | 31 |
| | impact_local_ccd | **stops, holed** | 4.7 (-18.5) | 68 (-3.33) | 6 (-4.33) | 3.8 / 10.5 / 10.5 | 19 |
| wall_glance45_v60 (impact, 60 m/s) | reference | through, toppled | 27.0 | 626 | 140 | 3667.7 / 4593.3 / 4421.0 | |
| | threshold | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 3.2 / 8.6 / 3.9 | 26 |
| | threshold_instep | **stops, holed** | 1.8 (-25.3) | 169 (-1.88) | 51 (-1.44) | 3.3 / 7.9 / 5.9 | 24 |
| | load_path | through, toppled | 23.2 (-3.9) | 1808 (+1.53) | 652 (+2.21) | 5.0 / 18.3 / 6.1 | 86 |
| | load_path_eof | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 6.2 / 14.1 / 15.0 | 26 |
| | load_path_eof_analytic | **stops, holed** | 4.6 (-22.4) | 66 (-3.23) | 2 (-5.55) | 3.9 / 8.2 / 5.6 | 16 |
| | load_path_eof_analytic_static | **stops, toppled** | 4.6 (-22.4) | 691 (+0.14) | 62 (-1.16) | 4.7 / 35.5 / 5.3 | 39 |
| | load_path_eof_analytic_dynamic | **stops, holed** | 4.6 (-22.4) | 384 (-0.70) | 5 (-4.55) | 3.7 / 28.9 / 5.4 | 35 |
| | load_path_instep_dynamic | **stops, holed** | 4.2 (-22.8) | 339 (-0.88) | 3 (-5.14) | 2.6 / 30.6 / 2.9 | 33 |
| | impact_local | **stops, holed** | 4.6 (-22.4) | 66 (-3.23) | 2 (-5.55) | 3.0 / 7.2 / 3.7 | 16 |
| | blast_gpu | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 7.8 / 20.0 / 20.0 | 26 |
| | blast_gpu_section | **through, holed** | 60.2 (+33.2) | 260 (-1.26) | 82 (-0.76) | 5.2 / 15.5 / 15.5 | 26 |
| | threshold_ccd | **through, holed** | 21.4 (-5.6) | 357 (-0.81) | 114 (-0.29) | 4.3 / 11.4 / 14.0 | 41 |
| | impact_local_ccd | **stops, holed** | 4.6 (-22.4) | 66 (-3.23) | 2 (-5.55) | 3.4 / 4.9 / 4.9 | 16 |

| Model | Standing-load score | Impact score | Steady frame ms, worst (scene) | Scenes over 8.3 / 16.7 ms / own frame |
|---|---|---|---|---|
| threshold | 63 (6/10 outcomes) | 43 (4/16 outcomes) | 8.7 (house_ball_ram) | 1 / 0 / 2 of 26 |
| threshold_instep | 63 (6/10 outcomes) | 51 (5/16 outcomes) | 11.1 (floor_drop_1m) | 1 / 0 / 2 of 26 |
| load_path | 93 (10/10 outcomes) | 73 (12/16 outcomes) | 13.5 (house_heavy_ram_v5) | 5 / 0 / 2 of 26 |
| load_path_eof | 93 (10/10 outcomes) | 52 (6/16 outcomes) | 27.4 (arch) | 7 / 2 / 3 of 26 |
| load_path_eof_analytic | 93 (10/10 outcomes) | 26 (1/16 outcomes) | 16.9 (floor_drop_1m) | 11 / 1 / 2 of 26 |
| load_path_eof_analytic_static | 93 (10/10 outcomes) | 41 (2/16 outcomes) | 60.6 (arch) | 9 / 3 / 3 of 26 |
| load_path_eof_analytic_dynamic | 93 (10/10 outcomes) | 51 (5/16 outcomes) | 20.6 (house_heavy_ram_v5) | 4 / 1 / 3 of 26 |
| load_path_instep_dynamic | 93 (10/10 outcomes) | 74 (12/16 outcomes) | 17.9 (house_heavy_ram_v5) | 10 / 2 / 4 of 26 |
| impact_local | 63 (6/10 outcomes) | 25 (1/16 outcomes) | 10.7 (floor_drop_1m) | 2 / 0 / 2 of 26 |
| blast_gpu | 69 (7/10 outcomes) | 53 (6/16 outcomes) | 20.0 (wall_glance45_v60) | 4 / 1 / 3 of 26 |
| blast_gpu_section | 81 (9/10 outcomes) | 48 (5/16 outcomes) | 35.4 (floor_drop_1m) | 14 / 6 / 6 of 26 |
| threshold_ccd | 63 (6/10 outcomes) | 49 (4/16 outcomes) | 29.0 (arch) | 8 / 4 / 4 of 26 |
| impact_local_ccd | 63 (6/10 outcomes) | 20 (0/16 outcomes) | 56.7 (plate_weight_a10) | 16 / 6 / 6 of 26 |
