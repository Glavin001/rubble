# Measurement only: TIME-ONLY bounds (docs/hoisted-detection.md). Run under ONE GPU lock:
#   python3 scripts/with-gpu-lock.py --limit 590 -- env RUBBLE_GPU_LOCK=0 sh out/logs/bounds.sh TAG ROWS...
# Each line: today's (defaults + levels-once offsets), today's with the kept candidates off,
# then the bounds (keep off): 1 car-car hoisted, 2 self hoisted, 3 both, 7 both + no levels.
tag="$1"; shift
D=970457029
K=$((D & ~32768))
export SCENARIO_MATRIX_LOCKED=1 PROFILE_SPLIT=1 ROUNDS=1 RETRIES=0 FRAMES=10
for spec in "today:$D:0" "keepoff:$K:0" "b1:$K:1" "b2:$K:2" "b3:$K:3" "b7:$K:7"; do
  name="${spec%%:*}"; rest="${spec#*:}"; flags="${rest%%:*}"; hb="${rest#*:}"
  echo "=== $name flags=$flags hoist=$hb"
  RUBBLE_PERF_FLAGS=$flags RUBBLE_HOIST_BOUND=$hb python3 tools/scenario-matrix/matrix.py perf=0 "$@" > "out/logs/$tag-$name.log" 2>&1
  echo "exit $?"
done
