#!/bin/sh
# body_by_steel.sh OUT_DIR GEN_SUMMARY [CONVERTED_DIR]
#
# The body-by-steel pictures (part_breakdown.py) of a generated design and, beside it on the
# same scale, of the converted FE cars. Per car in OUT_DIR:
#   <car>_grade.png        one sheet of four views (front left, rear right, left side, above),
#                          and each view alone as <car>_grade_<view>.png
#   <car>_grade_apart.png  the same with the parts pulled apart (front, rear, side, from under),
#                          so the joints between steels inside the body show
#   <car>_grade.md         the parts' table (steel, gauge, mass) and the mass in each class
# and the generated design's every part pulled apart by kind (sedan_parts.png).
#   GEN_SUMMARY    gen_summary's folder (engine/out/gen-fe/sedan/summary)
#   CONVERTED_DIR  the converted cars' folder (summaries/<model>/ and <car>/car/reduce_report.json);
#                  local data: their pictures are not to be committed or published
#   ONLY="sedan camry" renders those cars alone. Needs Blender (BLENDER=path, or the macOS
#   app's) and ffmpeg. Run from engine/.
out=$1; gen=$2; conv=$3
BL=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
S="--size ${SIZE:-1500x1000} --samples ${SAMPLES:-48}"
mkdir -p "$out"
both() { # NAME SUMMARY TITLE [--report FILE]
  n=$1; s=$2; t=$3; shift 3
  "$BL" -b -P tools/fe-import/part_breakdown.py -- "$s" "$out/${n}_grade.png" --title "$t" --views front,rear,side,top $S "$@" > "$out/${n}_grade.md" 2>&1
  "$BL" -b -P tools/fe-import/part_breakdown.py -- "$s" "$out/${n}_grade_apart.png" --title "$t" --views front,rear,side,under --explode 0.5 $S "$@" > /dev/null 2>&1
}
want() { [ -z "$ONLY" ] || case " $ONLY " in *" $1 "*) true ;; *) false ;; esac; }
if want sedan; then
  both sedan "$gen" "Rubble generated sedan"
  "$BL" -b -P tools/fe-import/part_breakdown.py -- "$gen" "$out/sedan_parts.png" --mode parts --title "Rubble generated sedan" --views front,rear $S > "$out/sedan_parts.md" 2>&1
fi
if [ -n "$conv" ]; then
  for c in "camry:camry-2012-ccsa:Toyota Camry 2012 (converted FE model)" "rogue:rogue-2020-ccsa:Nissan Rogue 2020 (converted FE model)" "taurus:taurus-2001-ncac:Ford Taurus 2001 (converted FE model)" "yaris:yaris-2010-ccsa:Toyota Yaris 2010 (converted FE model)"; do
    n=${c%%:*}; r=${c#*:}; s=${r%%:*}; title=${r#*:}
    [ -d "$conv/summaries/$s" ] && want $n || continue
    both $n "$conv/summaries/$s" "$title" --report "$conv/$n/car/reduce_report.json"
  done
fi
grep -H "by steel" "$out"/*_grade.md
