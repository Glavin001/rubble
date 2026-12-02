#!/bin/sh
# body_by_steel.sh OUT_DIR GEN_SUMMARY [CONVERTED_DIR]
#
# The body-by-steel pictures (part_breakdown.py) of a generated design and, beside it on the
# same scale, of the converted FE cars: OUT_DIR/<car>_grade.png and its parts table
# OUT_DIR/<car>_grade.md, and the generated design pulled apart by kind (<car>_parts.png).
#   GEN_SUMMARY    gen_summary's folder (engine/out/gen-fe/sedan/summary)
#   CONVERTED_DIR  the converted cars' folder (summaries/<model>/ and <car>/car/reduce_report.json);
#                  local data: their pictures are not to be committed or published
# Needs Blender (BLENDER=path, or the macOS app's) and ffmpeg. Run from engine/.
out=$1; gen=$2; conv=$3
BL=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
mkdir -p "$out"
for mode in grade parts; do
  "$BL" -b -P tools/fe-import/part_breakdown.py -- "$gen" "$out/sedan_$mode.png" --mode $mode --title "Rubble generated sedan" --samples ${SAMPLES:-64} > "$out/sedan_$mode.md" 2>&1
done
if [ -n "$conv" ]; then
  for c in "camry:camry-2012-ccsa:Toyota Camry 2012 (converted FE model)" "rogue:rogue-2020-ccsa:Nissan Rogue 2020 (converted FE model)" "taurus:taurus-2001-ncac:Ford Taurus 2001 (converted FE model)" "yaris:yaris-2010-ccsa:Toyota Yaris 2010 (converted FE model)"; do
    n=${c%%:*}; r=${c#*:}; s=${r%%:*}; title=${r#*:}
    [ -d "$conv/summaries/$s" ] || continue
    "$BL" -b -P tools/fe-import/part_breakdown.py -- "$conv/summaries/$s" "$out/${n}_grade.png" --title "$title" --report "$conv/$n/car/reduce_report.json" --samples ${SAMPLES:-64} > "$out/${n}_grade.md" 2>&1
  done
fi
grep -H "by steel" "$out"/*_grade.md
