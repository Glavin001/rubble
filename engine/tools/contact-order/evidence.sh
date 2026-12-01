#!/usr/bin/env bash
# Whole-run physics evidence for a contact-order option on CUDA (Modal), a container a row:
# explicit_replay --evidence from each row's portable fixture, the reference, the option and
# the nudged reference from one state (docs/measurements/contact-order-options.md).
#
#   tools/contact-order/evidence.sh TAG ORDER FRAMES EVERY ROW ...   (from engine/)
#
# The log: out/contact-order/ev_TAG.log. EV_EXTRA: more evidence options (--cross-every N).
set -euo pipefail
cd "$(dirname "$0")/../.."
tag="$1" order="$2" frames="$3" every="$4"
shift 4
mkdir -p out/contact-order
REPLAY_EXTRA="--evidence --ev-frames $frames --ev-every $every ${EV_EXTRA:-}" ENGINE_CUDA_FMAD=0 \
  MODAL_OPTS="${MODAL_OPTS:---timeout 1800}" perl -e 'alarm 2400; exec @ARGV' \
  tools/scenario-matrix/run.sh --cuda "order=$order" "$@" >"out/contact-order/ev_$tag.log" 2>&1 </dev/null || true
echo "out/contact-order/ev_$tag.log"
