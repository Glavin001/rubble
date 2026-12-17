"""Run portable Physics Lab cases and publish only freshly measured, matching runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ENGINE = Path(__file__).resolve().parents[2]


def run(root, backend):
    folder = root / backend
    cmd = ["cargo", "test", "--locked", "--profile", "fast"]
    if backend == "cpu":
        cmd += ["-p", "engine-softbody-authoring", "--test", "host",
                "physics_lab::bench::specimen_matrix", "--", "--exact", "--nocapture"]
    else:
        cmd = [sys.executable, "scripts/with-gpu-lock.py", "--limit", "300", "--",
               "env", "RUBBLE_GPU_LOCK=0", *cmd, "-p", "engine-webgpu", "--test",
               "invariants_small_gpu", "shared_lab", "--", "--ignored", "--exact", "--nocapture"]
    env = os.environ.copy()
    for key in ("RUBBLE_LAB_PROBE_TIP_G", "RUBBLE_LAB_FAST_RIM", "RUBBLE_LAB_PLAIN_SHEET"):
        env.pop(key, None)
    log = root / (backend + ".log")
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=ENGINE, env={**env, "RUBBLE_LAB_OUT": str(folder)},
                                stdout=stream, stderr=subprocess.STDOUT)
    path = folder / "specimens.json"
    if result.returncode or not path.is_file():
        sys.exit(f"{backend} failed or produced no recording. Inspect {log}")
    d = json.loads(path.read_text())
    cases = [c for c in d["cases"] if c.get("portable")]
    if not cases or any(not c["checks"] or len(c["frames"]) < 2 or
                        any(q["pass"] is not True for q in c["checks"]) for c in cases):
        sys.exit(f"Missing or failing portable check in {path}")
    print(d["backend"], len(cases), "shared cases passed", flush=True)
    return {**{key: d[key] for key in ("schema", "backend", "step_s")},
            "cases": cases, "guides": {c["scene"]["name"]: d["guides"][c["scene"]["name"]]
                                       for c in cases}}


def definition(d):
    # Outcome values may vary within the common bounds. Inputs may not.
    return (d["schema"], d["step_s"], d["guides"], [
        (c["scene"], c["links"], c["faces"], c["frames"][0]["positions"],
         [(f["step"], f["input"], f.get("prediction")) for f in c["frames"]],
         [(q["label"], q["min"], q["max"], q["unit"]) for q in c["checks"]])
        for c in d["cases"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cpu", "gpu", "both"])
    args = parser.parse_args()
    (ENGINE / "out").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="portable-", dir=ENGINE / "out"))
    print(root, flush=True)
    modes = ["cpu", "gpu"] if args.backend == "both" else [args.backend]
    first = run(root, modes[0])
    if len(modes) == 2:
        other = run(root, "gpu")
        if definition(first) != definition(other) or first["backend"] == other["backend"]:
            sys.exit("Incompatible protocols or identical backend identity")
        for a, b in zip(first["cases"], other["cases"]):
            if any(f["broken"] != g["broken"] for f, g in zip(a["frames"], b["frames"])):
                sys.exit("Different release sequence for " + a["scene"]["name"])
        first["alternate"] = other
    page = (root / modes[-1] / "index.html").read_text()
    tag = '<script type="application/json" id="data">'
    start = page.index(tag) + len(tag)
    text = json.dumps(first, separators=(",", ":"), allow_nan=False)
    (root / "index.html").write_text(page[:start] + text.replace("<", "\\u003c") +
                                     page[page.index("</script>", start):])
    print((root / "index.html").as_uri())


if __name__ == "__main__":
    main()
