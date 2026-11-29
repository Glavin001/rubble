#!/bin/bash
# trace.sh OPTION SCENE SET : one GPU run of the bench with STRESS_BENCH_TRACE=1
cd /Users/glavin/Development/rubble/.claude/worktrees/doc-strikeforce
B=engine/stress-oracle/target/release/examples/stress_bench
ir=(); [ "$1" = none ] || ir=(--impact-response "$1")
secs=(); [ "$3" = impacts ] && secs=(--seconds 0.5)
python3 engine/scripts/with-gpu-lock.py --limit 240 -- env RUBBLE_GPU_LOCK=0 STRESS_BENCH_TRACE=1 $B --solver fracture-gpu --set "$3" "${secs[@]}" --only "$2" --repeats 1 --config load_path "${ir[@]}" > out/sf/trace_$1_$2.jsonl 2> out/sf/trace_$1_$2.err < /dev/null
echo "$1 $2 exit $?"
