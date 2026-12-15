"""Regression check for a generated midsize bumper, driven by the CPU solver.

From engine, build the kit_pull example, then run
python3 tools/vehicle-kit/pull_check.py out/gen/kit_midsize --out out/pull

The long stroke is a topology stress test. It is not a measured release load.
A tensile link between a corner and the body must fail locally. The opposite
corner may carry redistributed load, but should stay attached during this test.
"""
import argparse
import json
from pathlib import Path
import subprocess


def check(row):
    events = row["events"]
    if row["strokeM"] == 0:
        if events or row["peakPullN"]:
            return "spontaneous failure or tool force in unforced control"
    else:
        if not events or not row["remainingLinks"]:
            return "expected partial release"
        # Ignore the central 20 cm, which can be held by either half.
        remote = [e for e in events if e["restSideM"] < -0.1]
        if remote:
            return f'{len(remote)} far-side links lost, first {remote[0]["group"]}'
        if len({e["step"] for e in events}) < 2:
            return "all failures occurred on one step"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=Path("target/fast/examples/kit_pull"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for node in ("bpf3l", "bpf3r"):
        for distance in ("0", "2"):
            raw = subprocess.check_output([args.binary, args.export, node, distance], timeout=60)
            row = json.loads(raw)
            (args.out / f"{node}-{distance}.json").write_bytes(raw)
            error = check(row)
            failed |= bool(error)
            print(node, distance, "m", len(row["events"]), "released,",
                  row["remainingLinks"], "retained,",
                  round(row["peakPullN"]), "N peak,",
                  round(row["selfSurfaceWorkJ"], 2), "J self/surface work,",
                  error or "pass")
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
