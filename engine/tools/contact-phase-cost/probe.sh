#!/bin/zsh
# usage (from engine/): tools/contact-phase-cost/probe.sh TAG [VAR=value ...]; head 100 for 0.3 s, velocity contact.
tag=$1; shift
bin=$(ls -t target/release/deps/continuous_contact-* | grep -v '\.d$' | head -1)
out=$(env DAT_RESPONSE=vel CC_SCENE=${CC_SCENE:-head} CC_KMH=${CC_KMH:-100} CC_SECS=${CC_SECS:-0.3} "$@" perl -e 'alarm shift; exec @ARGV' 290 $bin continuous_probe --ignored --nocapture </dev/null 2>&1 | grep -E "^PROBE|^ITERS")
echo "$tag: $(echo $out | tr '\n' ' ')"
