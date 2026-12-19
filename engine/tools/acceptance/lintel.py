"""Review held-out 2.76 m diagnostics with the B2 route and debris readers."""
import argparse
import json
from math import isfinite
from pathlib import Path

import debris
import lanes
from contracts import require


def obstructions(shot, start):
    """Explain whole-lane clearance separately from the moving player."""
    lane = int(shot["lane"] > 0)
    spans = []
    for f in shot["frames"]:
        t = f["step"]
        if not start <= t <= start + 400:
            continue
        ids = f["blocked"][lane]
        if not ids:
            continue
        if spans and spans[-1]["last_ms"] == t - 1 and spans[-1]["ids"] == ids:
            spans[-1]["last_ms"] = t
        else:
            spans.append(dict(first_ms=t, last_ms=t, ids=ids))
    return spans


def review(shot):
    issues = lanes.walk_case(shot, .46, True)
    for window in shot["passages"]:
        spans = obstructions(shot, window["start"])
        require(window["open"] == (not spans), "inconsistent clearance evidence")
        window["obstructions"] = spans
    report = debris.audit(shot)
    debris.annotate(shot, report)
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
    parser.add_argument("trace", type=Path, nargs="+")
    parser.add_argument("--replay", type=Path, help="write a paired or single wall replay in this directory")
    args = parser.parse_args()
    shots = []
    for path in args.trace:
        data = json.loads(path.read_text())
        shots.extend(data if isinstance(data, list) else [data])
    result = reports(shots)
    if args.replay:
        args.replay.mkdir(exist_ok=True, parents=True)
        template = (Path(__file__).resolve().parents[1] / "physics-lab/lanes.html").read_text()
        raw = json.dumps(shots, allow_nan=False, separators=(",", ":"))
        (args.replay / "index.html").write_text(template.replace("__RUNS__", raw))
        (args.replay / "lintel-review.json").write_text(json.dumps(result, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(any(r["issues"] for r in result)))
