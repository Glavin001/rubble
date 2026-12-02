#!/usr/bin/env python3
"""Measurement helper: one matrix row's lab A/B with extra args, output filtered."""
import os, subprocess, sys
ENGINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ENGINE, "tools/scenario-matrix"))
import matrix  # noqa
rows = {r[0]: r for r in matrix.ROWS_ALL}
name, switch, frames = sys.argv[1], sys.argv[2], sys.argv[3]
pat = sys.argv[4] if len(sys.argv) > 4 else "fk|kept|frame \\(|frames \\(|differ|bit"
row = rows[name]
cmd = matrix.lab_args(row) + ["--from-fixture", matrix.state_file(row), "--ab-switch", switch, "--ab-frames", frames] + sys.argv[5:]
env = dict(os.environ, AB_ROUNDS=os.environ.get("AB_ROUNDS", "1"), AB_WARM_MS="0")
p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE, env=env)
import re
for l in (p.stdout + p.stderr).splitlines():
    if re.search(pat, l):
        print(l)
print("exit", p.returncode)
