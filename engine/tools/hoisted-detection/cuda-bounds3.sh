# Measurement only: TIME-ONLY bounds on CUDA (Modal T4). sh out/logs/cuda-bounds3.sh TAG ROWS...
tag="$1"; shift
O=268435456
export PROFILE_SPLIT=1 ROUNDS=1 RETRIES=0
for spec in "today:0:0" "keepoff:32768:0" "b1:32768:1" "b2:32768:2" "b3:32768:3" "b7:32768:7"; do
  name="${spec%%:*}"; rest="${spec#*:}"; clr="${rest%%:*}"; hb="${rest#*:}"
  ( MODAL_OPTS="--env RUBBLE_REPLAY_PERF_CLEAR=$clr --env RUBBLE_REPLAY_PERF_SET=$O --env RUBBLE_HOIST_BOUND=$hb" perl -e 'alarm 600; exec @ARGV' \
      tools/scenario-matrix/run.sh --cuda perf=0 "$@" > "out/logs/cu-$tag-$name.log" 2>&1 </dev/null; echo "EXIT $?" >> "out/logs/cu-$tag-$name.log" ) &
  sleep 20
done
wait
