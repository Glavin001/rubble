"""Run the eight standard CPU crash variations with the same kit drawing.

Keep only the diagnostics per variation. Run record.sh with the same index
to reproduce any full-resolution film. Requires a built release recorder and
energy_probe. Two independent temporary films can be in flight at a time.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import attachments
import probe
import structure


def variant(spec):
    rig, out, scenario, speed, end, index = spec
    key = f"{scenario}-{index}"
    script = Path(__file__).with_name("record.sh")
    with tempfile.TemporaryDirectory(dir=out, prefix=key) as temp:
        work = Path(temp)
        with (work / "recorder.log").open("w") as log:
            subprocess.run([str(script.resolve()), str(rig), temp, scenario,
                            str(speed), str(end), str(index)], check=True, timeout=280,
                           env=dict(os.environ, NUMPY_PYTHON=sys.executable), stdout=log,
                           stderr=subprocess.STDOUT)
        state = json.loads((work / "film/scene.json").read_text())["provenance"]
        if state["run"] != index or state["contact"] != "continuous" or not state["self_collision_nodes"]:
            raise ValueError(f"{key} has the wrong run or contact configuration")
        energy = probe.measure(rig, work)
        checks = structure.analyze(work)
        wheels = attachments.measure(work)
        audit = json.loads((work / "audit.json").read_text())
        peak = checks["peak_visual"]
        row = dict(scenario=scenario, nominal_kmh=speed, run=index,
                   peak_mm=peak["visual_mm"], peak_ms=peak["ms"], piece=peak["mesh"],
                   node_mm=audit["max_node_mm"], over_10mm_ms=audit["ms_over_10mm"],
                   late_mm=audit["max_from_300ms_mm"],
                   tyre_delta_mm=round(max(x["max_change_mm"] for n,x in wheels.items()
                                           if n.startswith("wheel_")), 4),
                   contact_removed_j=round(energy["contact_j"], 6),
                   energy_rise_j=round(energy["gain_j"], 5),
                   rise_percent=round(100*energy["fraction"], 6),
                   broken=sum(g["broken"] for g in checks["beams"].values()),
                   issues=" / ".join(checks["issues"]))
        result = dict(summary=row, provenance=state, checks=checks, attachments=wheels)
        (out / f"{key}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(key, row["peak_mm"], row["contact_removed_j"], row["issues"], flush=True)
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    specs = [(args.rig.resolve(), args.out.resolve(), scenario, speed, end, index)
             for index in range(8) for scenario, speed, end in (("S11",72,400),("S13",32,300))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(variant, specs))
    with (args.out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if args.strict and any(row["issues"] for row in rows):
        raise SystemExit(1)
