"""Audit the 600 ms pre-drive interval. Keep signed gains visible even in a lossy crash."""
import json
import math

CASES = {"backs_apart_velocity_contact": (100, 0.), "backs_apart_offset_velocity_contact": (60, .9)}


def audit(data, speed, offset):
    if (data["kmh"] != speed or not math.isclose(data["offset"], offset, abs_tol=1e-6)
            or not 0 < data["incident"] < math.inf or len(data["steps"]) != 1200):
        raise ValueError("wrong crash or incomplete pre-drive interval")
    previous = 0.
    gains, losses, unresolved, skipped = [], [], [], []
    rows = zones = 0.
    for index, frame in enumerate(data["steps"], 1):
        if (frame["step"] != index or any(not math.isfinite(frame[k]) for k in
                ("contact", "ledger", "rows", "zones", "beam", "stored"))
                or abs(frame["contact"] - frame["ledger"]) >= .01):
            raise ValueError(f"missing step or inconsistent work at step {index}")
        delta = frame["contact"] - previous
        previous = frame["contact"]
        (gains if delta > 0 else losses).append((delta, index))
        for key in ("unresolved", "zone_count", "zone_spin"):
            if type(frame[key]) is not int or frame[key] < 0:
                raise ValueError(f"invalid {key} at step {index}")
        if frame["zone_spin"] > frame["zone_count"]:
            raise ValueError(f"more skipped rotations than zones at step {index}")
        if frame["zone_spin"]:
            skipped.append(index)
        if frame["unresolved"]:
            unresolved.append(index)
        rows += frame["rows"]
        zones += frame["zones"]
        hit = frame["largest"]
        if hit is not None:
            # A repeated solve has a nonzero prior velocity term.
            value = .5 * hit["impulse"] * (hit["pre"] + hit["post"] + hit["prior"])
            if (not math.isfinite(value) or hit["impulse"] <= 0 or value >= 0
                    or not math.isclose(value, hit["work"], abs_tol=1e-9, rel_tol=1e-10)):
                raise ValueError(f"invalid impulse work at step {index}")
    if not losses or min(losses)[0] >= 0:
        raise ValueError("missing impact response")
    return dict(largestGain=max(gains, default=(0., 0)), largestLoss=min(losses),
                added=sum(v for v,_ in gains), removed=-sum(v for v,_ in losses),
                rows=rows, zones=zones, unresolved=unresolved, skipped=skipped)


def check(folder, name, initial, final):
    speed, offset = CASES[name]
    data = json.loads((folder / f"impact-{speed}.json").read_text())
    report = audit(data, speed, offset)
    if initial != data["incident"] or final != data["steps"][-1]["contact"]:
        raise ValueError("log and work trace disagree")
    (folder / "work.json").write_text(json.dumps(report, indent=2))
    issues = []
    gain, step = report["largestGain"]
    if gain > .0001:
        issues.append(f"contact added {gain:.6f} J at step {step} ({step/2:g} ms), "
                      f"{report['added']:.6f} J across all positive increments")
    if report["skipped"]:
        issues.append(f"impact zone rotation skipped at step {report['skipped'][0]}")
    if report["unresolved"]:
        issues.append(f"unresolved contact at step {report['unresolved'][0]}")
    return issues


def replay(folder, name, initial, final):
    """Render the step audit using the same post-step collision topology."""
    from base64 import b64encode
    from pathlib import Path

    issues = check(folder, name, initial, final)
    speed, _ = CASES[name]
    raw = (folder / f"impact-{speed}.json").read_text()
    topology = json.loads(raw)["topology"]
    binary = (folder / f"impact-{speed}.bin").read_bytes()
    stride = sum(t["nodes"] * 12 + len(t["faces"]) for t in topology)
    if len(topology) != 2 or not stride or len(binary) != stride * 1200:
        raise ValueError("incomplete impact geometry")
    template = (Path(__file__).resolve().parents[1] / "physics-lab/impact-work.html").read_text()
    html = (template.replace("__RUN__", raw).replace("__REPORT__", (folder / "work.json").read_text())
            .replace("__GEOMETRY__", b64encode(binary).decode()))
    (folder / "index.html").write_text(html)
    return issues
