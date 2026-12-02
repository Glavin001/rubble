#!/usr/bin/env python3
"""Measurement only: run the fleet probe on matrix rows (one process each, under one lock hold)."""
import os, subprocess, sys
ENGINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ENGINE, "tools/scenario-matrix"))
import matrix  # noqa
OUT = os.environ.get("PROBE_DIR", os.path.join(ENGINE, "out/fleet-probe"))
os.makedirs(OUT, exist_ok=True)
frames = os.environ.get("PROBE_FRAMES", "10")
rows = {r[0]: r for r in matrix.ROWS_ALL}
for name in sys.argv[1:]:
    row = rows[name]
    cmd = matrix.lab_args(row) + ["--from-fixture", matrix.state_file(row), "--ab-switch", "perf=0", "--ab-frames", "1"]
    env = dict(os.environ, AB_PROBE=frames, AB_PROBE_OUT=os.path.join(OUT, name + ".csv"), RUBBLE_FLEET_PROBE="1",
               AB_ROUNDS="1", AB_WARM_MS="0")
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE, env=env)
    lines = [l for l in (p.stdout + p.stderr).splitlines() if "probe" in l or "rror" in l or "panic" in l]
    print(name, p.returncode, *lines[-4:], sep="\n  ", flush=True)
