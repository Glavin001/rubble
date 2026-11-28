#!/usr/bin/env bash
# The destruction scorecard's real-time rows and their score against the reference.
#
#   engine/stress-oracle/scripts/destruction_scorecard.sh REF OUT      (from the repo root)
#
# REF: the reference's bench records for the shots set (engine/tools/modal/cpu_run.py
#   `submit --bench shots`, then `collect`: engine/stress-oracle/reference/modal/bench-<key>/,
#   or its shots__*.json files copied to a directory).
# OUT: a directory for each row's stress_bench lines, score.md and score.json.
# Each row is `stress_bench --solver fracture-gpu --set shots --repeats 3` with its
# configuration, one row per GPU lock (engine/scripts/with-gpu-lock.py, 240 s cap), on the
# release build of the example (built first: `cargo build --release -p stress-rubble
# --example stress_bench` in engine/stress-oracle). The rows are the ones in
# engine/docs/measurements/destruction-scorecard.md.
set -u
REF=$1
OUT=$2
cd "$(dirname "$0")/../../.."
B=engine/stress-oracle/target/release/examples/stress_bench
[ -x "$B" ] || { echo "destruction_scorecard: build $B first" >&2; exit 2; }
mkdir -p "$OUT"
L=(python3 engine/scripts/with-gpu-lock.py --limit 240 -- env RUBBLE_GPU_LOCK=0)
RUNS=()
row() {
  local name=$1
  shift
  "${L[@]}" "$B" --solver fracture-gpu --set shots --repeats 3 "$@" > "$OUT/$name.jsonl" 2> "$OUT/$name.err"
  echo "destruction_scorecard: $name exit $?"
  RUNS+=(--run "$name=$OUT/$name.jsonl")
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
row threshold_ccd --config threshold --toi-ccd on
row impact_local_ccd --config impact_local --toi-ccd on
REFS=("$REF")
[ -d "$REF" ] && REFS=("$REF"/shots__*.json)
python3 engine/stress-oracle/scripts/destruction_score.py --reference "${REFS[@]}" "${RUNS[@]}" --md "$OUT/score.md" --json "$OUT/score.json"
echo "destruction_scorecard: $OUT/score.md"
