#!/usr/bin/env bash
# World's shared tests and timed scenes in headless Chrome's WebGPU on a Modal NVIDIA GPU:
# builds them for a page here (tools/platform-tests/run.sh chrome) and runs them in one
# container. A run whose Chrome does not have the NVIDIA GPU stops before the first test.
#
#   engine/tools/modal/chrome_run.sh [--on T4] [--cap SECS] [--only REGEX] [--jobs N] [--timed SCENES]
#
# --on: the GPU (default T4). --cap: the container is killed after this long (default 600 s).
# The rest is runner.py's.
# README.md, "Chrome WebGPU": what this needs of Modal, and the same run on another machine.
set -euo pipefail
cd "$(dirname "$0")/../.."
env -u RUBBLE_WEB_TESTS tools/platform-tests/run.sh chrome --build-only
cd ..
exec engine/tools/modal/modal.sh run engine/tools/modal/chrome_run.py "$@"
