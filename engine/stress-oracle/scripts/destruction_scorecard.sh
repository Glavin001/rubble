#!/usr/bin/env bash
# The destruction scorecard's real-time rows and their score against the reference.
#
#   engine/stress-oracle/scripts/destruction_scorecard.sh REF OUT [ROW ...]   (from the repo root)
#
# REF: the reference's bench records (engine/tools/modal/cpu_run.py `submit --bench shots`,
#   `submit --bench standing --args "--seconds 1"`, `submit --bench accuracy --scenes
#   <the impact regimes below>`, then `collect`: engine/stress-oracle/reference/modal/
#   bench-<key>/, or those files copied to a directory). The score takes its shots__*,
#   standing__* and the accuracy__ records of the impact regimes below.
# OUT: a directory for each row's stress_bench lines, score.md and score.json.
# ROW: run only these rows (the score then covers the rows whose lines are in OUT).
# Each row is `stress_bench --solver fracture-gpu --repeats 3` with its configuration, on
# three sets, each its own GPU lock (engine/scripts/with-gpu-lock.py, 240 s cap):
#   - shots (0.25 s): the ball shots, the plate with its weight, the idle house;
#   - standing with --seconds 1 (`scenes::standing`): the plates at two chunk sizes, the
#     overhangs, the arch, the floor drop;
#   - accuracy (0.25 s), its impact regimes only (IMPACT below).
# On the release build of the example (built first: `cargo build --release -p stress-rubble
# --example stress_bench` in engine/stress-oracle). The rows are the ones in
# engine/docs/measurements/destruction-scorecard.md.
set -u
REF=$1
OUT=$2
shift 2
ONLY=" $* "
cd "$(dirname "$0")/../../.."
B=engine/stress-oracle/target/release/examples/stress_bench
[ -x "$B" ] || { echo "destruction_scorecard: build $B first" >&2; exit 2; }
mkdir -p "$OUT"
L=(python3 engine/scripts/with-gpu-lock.py --limit 240 -- env RUBBLE_GPU_LOCK=0)
# The accuracy set's impact regimes the fracture world can run: not house_car (its roof's
# dead load is a scene load, which the fracture world does not apply).
IMPACT=wall_ram,wall_ram_late,wall_row2_late,house_ram,b5_v10,b5_v15,b5_v20,b5_v30,b5_v40
NAMES=()
row() {
  local name=$1
  shift
  NAMES+=("$name")
  [ "$ONLY" = "  " ] || [[ "$ONLY" == *" $name "* ]] || return 0
  : > "$OUT/$name.jsonl"
  : > "$OUT/$name.err"
  for part in "--set shots" "--set standing --seconds 1" "--set accuracy --only $IMPACT"; do
    # shellcheck disable=SC2086
    "${L[@]}" "$B" --solver fracture-gpu $part --repeats 3 "$@" >> "$OUT/$name.jsonl" 2>> "$OUT/$name.err" < /dev/null
    echo "destruction_scorecard: $name ($part) exit $?"
  done
}
row threshold --config threshold
row threshold_instep --config threshold --contact-fracture on
row load_path --config load_path
row load_path_eof --config load_path --contact-fracture off
row load_path_eof_analytic --config load_path --contact-fracture off --strike-prediction on --strike analytic
row load_path_eof_analytic_static --config load_path --contact-fracture off --strike-prediction on --strike analytic --impact-response static
row load_path_eof_analytic_dynamic --config load_path --contact-fracture off --strike-prediction on --strike analytic --impact-response dynamic
row load_path_instep_dynamic --config load_path --impact-response dynamic
row impact_local --config impact_local
row blast_gpu --config blast_gpu
row blast_gpu_section --config blast_gpu --section-bending on
row threshold_ccd --config threshold --toi-ccd on
row impact_local_ccd --config impact_local --toi-ccd on
RUNS=()
for name in "${NAMES[@]}"; do
  [ -s "$OUT/$name.jsonl" ] && RUNS+=(--run "$name=$OUT/$name.jsonl")
done
REFS=("$REF")
if [ -d "$REF" ]; then
  REFS=("$REF"/shots__*.json "$REF"/standing__*.json)
  for r in ${IMPACT//,/ }; do
    REFS+=("$REF"/accuracy__"$r"__*.json)
  done
fi
python3 engine/stress-oracle/scripts/destruction_score.py --reference "${REFS[@]}" "${RUNS[@]}" --md "$OUT/score.md" --json "$OUT/score.json"
echo "destruction_scorecard: $OUT/score.md"
