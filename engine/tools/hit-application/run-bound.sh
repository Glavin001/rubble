#!/bin/bash
# Measurement only (hit-application.md): one do-twice bit on the on half, 5 rows, T4.
# usage: ha-run.sh TAG SWITCH [extra MODAL_OPTS]
cd "$(dirname "$0")/../.." && [ -d out/logs ] || mkdir -p out/logs
tag=$1; sw=$2; shift 2
ENGINE_CUDA_FMAD=0 PROFILE_SPLIT=1 ROUNDS=${ROUNDS:-3} RETRIES=0 MODAL_OPTS="--env RUBBLE_REPLAY_PERF_SET=268435460 $*" \
  perl -e 'alarm 600; exec @ARGV' tools/scenario-matrix/run.sh --cuda "$sw" ${ROWS:-pile8 pile32 headon clash8 mountain20_t7} > out/logs/ha-$tag.log 2>&1 </dev/null
echo "EXIT $?" >> out/logs/ha-$tag.log
