"""Compare the same V8 launch on two CPU builds, preserving each contact step."""
import json
import math
from pathlib import Path

MODELS = ("kit_midsize", "sedan")
STEPS = 143


def trace(root, model):
    data = json.loads((root / f"velocity-{model}.json").read_bytes())
    work = [0., *data["work_j"]]
    initial = data["initial_ke_j"]
    if (data["model"] != model or len(work) != STEPS + 1 or not initial > 0
            or not all(map(math.isfinite, [initial, *work]))):
        raise ValueError(f"Invalid velocity run for {model} in {root}")
    delta = [0., *(b-a for a, b in zip(work, work[1:]))]
    return dict(initial=initial, net=work, delta=delta, peak=max(delta),
                added=sum(max(0, v) for v in delta))


def compare(base, head):
    issues = []
    for model in MODELS:
        a, b = (trace(root, model) for root in (base, head))
        if a["initial"] != b["initial"]:
            issues.append(f"{model} velocity launch energy changed")
        # Locate the first changed reading, including a change in dissipation.
        # This does not identify an impulse or change the aggregate gate.
        for step, (x, y) in enumerate(zip(a["delta"], b["delta"], strict=True)):
            if x != y:
                print(f"{model} velocity first different work at step {step} "
                      f"({step * 0.5:g} ms): {x} -> {y} J")
                break
        for key, name in (("peak", "worst step"), ("added", "sum of positive steps"),
                          ("net", "net removal")):
            x, y = ((max(0., -d[key][-1]) if key == "net" else d[key]) for d in (a, b))
            label = f"{model} velocity {name} {x:.6g} -> {y:.6g} J"
            print(label)
            if y > x:
                issues.append(label)
    return issues


def write_review(roots, revisions, output, model):
    raw = [json.loads((root / f"replay-{model}.json").read_bytes()) for root in roots]
    a, b = raw
    if (a["cars"] != b["cars"] or a["names"] != b["names"] or
            a["frames"][0] != b["frames"][0]):
        raise ValueError("Incompatible launch, masses or topology")
    runs = []
    for root, data, rev in zip(roots, raw, revisions):
        frames = data["frames"]
        if len(frames) != STEPS + 1:
            raise ValueError("Incomplete playback")
        for frame in frames:
            for car, state in zip(data["cars"], frame, strict=True):
                masses = car["mass"]
                if len(masses) != len(state["xyz"]):
                    raise ValueError("Missing nodes")
                state["com"] = [sum(x*m for x, m in zip(axis, masses)) / sum(masses)
                                for axis in zip(*state["xyz"])]
        runs.append(dict(**trace(root, model), rev=rev, frames=frames))
    template = Path(__file__).with_suffix(".html").read_text()
    payload = dict(model=model, runs=runs, cars=a["cars"], names=a["names"])
    text = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{model}.html").write_text(template.replace("/*DATA*/", text))


def paint(root, skin, destination, label):
    """Feed the existing Kit film validator and renderer the exact audited states."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "physics-lab"))
    import flex_chain

    model = "kit_midsize"
    data = json.loads((root / f"replay-{model}.json").read_bytes())
    ledger = trace(root, model)
    car, second = data["cars"]
    if car != second or len(data["frames"]) != STEPS + 1:
        raise ValueError("Expected matching Kit vehicles and every step")
    with (root / "chain.jsonl").open("w") as audit:
        print(json.dumps(dict(design=model, edges=car["edges"], faces=car["faces"],
                              hz=2000, end=STEPS)), file=audit)
        for i, frame in enumerate(data["frames"]):
            cars = [dict(broken=c["broken"], mesh=dict(xyz=c["xyz"], broken=c["failed"]))
                    for c in frame]
            print(json.dumps(dict(step=i, work=ledger["net"][i], delta=ledger["delta"][i],
                                  cars=cars)), file=audit)
    review = dict(label=label, triangles=car["faces"],
                  dead=[[c["dead"] for c in frame] for frame in data["frames"]])
    flex_chain.pack(root, None, "impact", skin, review=review, target=destination)
