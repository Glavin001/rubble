"""Refresh the CPU evidence for physics-lab-checklist.md in a fresh local directory."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ENGINE = Path(__file__).resolve().parents[2]
MATRIX = "physics_lab::bench::specimen_matrix"
RIM = "physics_lab::bench::rupture::puncture::both_sides_stop_a_later_probe"


def run(folder, name, cmd, **settings):
    env = os.environ.copy()
    env["CARGO_TERM_COLOR"] = "never"  # Keep libtest summaries readable under CI.
    for key in ("RUBBLE_LAB_OUT", "RUBBLE_LAB_FAST_RIM", "RUBBLE_LAB_PROBE_TIP_G",
                "RUBBLE_LAB_PLAIN_SHEET"):
        env.pop(key, None)
    log = folder / (name + ".log")
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=ENGINE, env={**env, **settings}, stdout=stream,
                                stderr=subprocess.STDOUT)
    output = log.read_text()
    rows = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", output)
    passed, failed, ignored = (sum(map(int, col)) for col in zip(*rows)) if rows else (0, 0, 0)
    ok = result.returncode == 0 and failed == 0 and bool(rows) and all(int(row[0]) for row in rows)
    if "--exact" in cmd:
        ok = ok and passed == 1
    print(f"{name}: {passed} passed, {failed} failed, {ignored} ignored", flush=True)
    if not ok:
        print(f"Check {log} (exit {result.returncode}). Missing or empty selections also fail.")
        for line in output.splitlines():
            if line.startswith(("FAIL ", "rim ", "error:", "test result: FAILED")):
                print(line)
    return bool(ok)


def main():
    os.environ.pop("DAT_EXACT", None)
    os.environ.pop("DAT_PRESSURE", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits", action="store_true",
                        help="Also exercise known failures. Returns nonzero while any still fail.")
    args = parser.parse_args()
    (ENGINE / "out").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="lab-audit-", dir=ENGINE / "out"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ENGINE, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--short"], cwd=ENGINE, text=True)
    (folder / "revision.txt").write_text(revision + "\n" + changes)
    print(f"CPU fast • {revision[:10]}{' (dirty)' if changes else ''} • {folder}", flush=True)
    ok = run(folder, "standard", ["bash", "tools/physics-lab/check.sh"])

    def test(name, path, **settings):
        return run(folder, name, ["cargo", "test", "--locked", "--profile", "fast",
                                  "-p", "engine-softbody-authoring", "--test", "host",
                                  path, "--", "--exact", "--nocapture"], **settings)

    recorded = test("replay", MATRIX, RUBBLE_LAB_OUT=str(folder))
    if recorded:
        cases = json.loads((folder / "specimens.json").read_text())["cases"]
        checks = [check for case in cases for check in case["checks"]]
        recorded = (bool(cases) and all(c["checks"] and len(c["frames"]) > 1 for c in cases)
                    and all(c["pass"] is True for c in checks) and (folder / "index.html").is_file())
        print(f"{len(cases)} experiments, {len(checks)} checks inside the matrix (repeat)", flush=True)
        independent = subprocess.run([sys.executable, str(ENGINE / "tools/acceptance/replay.py"),
                                      str(folder / "specimens.json")])
        recorded = recorded and independent.returncode == 0
    print("Standard suite and replay:", "PASS" if ok and recorded else "FAIL", flush=True)
    if args.limits:
        tip = test("glazing-10g", MATRIX, RUBBLE_LAB_PROBE_TIP_G="10")
        rim = test("rim-5mps", RIM, RUBBLE_LAB_FAST_RIM="1")
        sheet = test("uniform-sheet", MATRIX, RUBBLE_LAB_PLAIN_SHEET="1",
                     RUBBLE_LAB_OUT=str(folder / "uniform-sheet"))
        print("UNVERIFIED · contact loss requires independent predictions for the range trials.")
        return 2 if ok and recorded and tip and rim and sheet else 1
    print("Range diagnostics skipped. Use --limits to run them.")
    return int(not (ok and recorded))


if __name__ == "__main__":
    raise SystemExit(main())
