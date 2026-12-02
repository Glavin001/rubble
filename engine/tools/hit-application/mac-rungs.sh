#!/bin/bash
# The slot table's Mac rungs, one GPU job at a time (tests take the lock themselves).
cd "$(dirname "$0")/../.."
mkdir -p out/logs; log=out/logs/mac-final.log
out=$(cargo test --profile fast --no-run -p engine-webgpu --test levels_once_offsets_gpu --test fleet_contact_gpu --test group_split_gpu --test explicit_contact_gpu --test explicit_loop_cap 2>&1)
cargo run -q --profile fast -p engine-webgpu --bin kernels >> $log 2>&1
for t in levels_once_offsets_gpu fleet_contact_gpu group_split_gpu explicit_contact_gpu explicit_loop_cap; do
  bin=$(echo "$out" | sed -n "s/.*Executable .*(\(.*\/$t-[^)]*\)).*/\1/p" | tail -1)
  echo "== $t $(date +%T)" >> $log
  ( cd crates/engine-webgpu && perl -e 'alarm 300; exec @ARGV or die' "$PWD/../../$bin" --test-threads 1 >> ../../$log 2>&1 </dev/null; echo "EXIT $t $?" >> ../../$log )
done
echo "== wgsl $(date +%T)" >> $log
source ~/.nvm/nvm.sh >/dev/null 2>&1; nvm use >/dev/null 2>&1
python3 scripts/with-gpu-lock.py --limit 300 -- env EXPLICIT_WGSL_DIR=out/browser-wgsl EXPLICIT_WGSL_MODULES_ONLY=1 node --experimental-websocket crates/engine-webgpu/explicit-wgsl-check.mjs >> $log 2>&1 </dev/null
echo "EXIT wgsl $?" >> $log
echo "ALL DONE" >> $log
