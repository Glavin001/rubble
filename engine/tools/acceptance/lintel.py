"""Review held-out 2.76 m diagnostics with the B2 route and debris readers."""
import argparse
import json
from math import isfinite
from pathlib import Path

import debris
import lanes
from contracts import require


def review(shot):
    issues = lanes.walk_case(shot, .46, True)
    report = debris.audit(shot)
    if report["deepest"]:
        issues.append("centre intrusion in loose debris")
    energy = shot["frames"][-1]["energy"]
    loss = energy["contact_dissipation"]
    require(isfinite(loss), "missing contact work")
    return dict(lane=shot["lane"], windows=shot["passages"],
                samples=report["samples"], deepest=report["deepest"],
                peak=next(iter(report["peaks"]), None), contact_loss_j=loss,
                issues=issues)


def reports(data):
    shots = data if isinstance(data, list) else [data]
    require(len(shots) in (1, 2) and all(isinstance(s, dict) for s in shots),
            "expected one wall strike or the mirrored pair")
    require(len({s["lane"] for s in shots}) == len(shots), "duplicate strike lane")
    return [review(shot) for shot in shots]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = reports(json.loads(args.trace.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(any(r["issues"] for r in result)))
