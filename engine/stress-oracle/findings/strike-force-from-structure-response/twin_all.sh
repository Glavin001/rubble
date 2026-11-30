#!/bin/bash
cd /Users/glavin/Development/rubble/.claude/worktrees/doc-strikeforce/engine/stress-oracle
for s in wall_shot_spall wall_shot_perforate wall_row_shot wall_ball_ram wall_row2_ball b5_ball_v10 b5_ball_v15 b5_ball_v20 b5_ball_v30 b5_ball_v40 house_ball_ram house_ball_v60 house_heavy_ram_v5 tall_wall_ball_v25 tall_wall_ball_v75 wall_glance45_v60; do
  /usr/bin/time -p python3 /Users/glavin/Development/rubble/.claude/worktrees/destruction-on-cuda/out/capped.py 290 -- target/release/examples/strike_demand $s --no-reference --out ../../out/sf/$s > ../../out/sf/$s.twin.txt 2>&1 </dev/null
done
echo done
