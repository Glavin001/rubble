"""Compare rupture hypotheses on the same free-hood tensile test.

From engine/, after hood-trial.sh:
    python3 -I tools/vehicle-kit/hood_calibration.py out/hood/rig out/calibration

Writes disposable physics-only inputs, complete pull traces and summary.json.
See docs/hood-calibration.md for assumptions, sources and measured data format.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess


SHEETS = {"panel": "hood_outer_c", "frame": "hood_inner_c"}
HOOD = Path("kit_midsize/kit_midsize_hood.jbeam")


def minimum_a80(thickness_mm):
    """EN 10268 HC220B transverse minimum in the documented product range."""
    if not 0.6 <= thickness_mm <= 2.3:
        raise ValueError("Sheet thickness outside the reference table")
    return 0.30 if thickness_mm <= 0.70 else 0.32


def positive(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"Expected a finite positive number, got {v!r}")
    return v


def fit_coupon(series):
    """Fit Barba's relation at one cross-section using engineering strain.

    A(L) = u + d / L. u is uniform strain and d is localized extension.
    Equal observation weights. Each row describes one fractured specimen.
    """
    if not isinstance(series["source"], str) or not series["source"].strip():
        raise ValueError("Identify the coupon series and test conditions")
    lengths, strains = [], []
    for gauge, extension in series["fracture_mm"]:
        lengths.append(positive(gauge))
        strains.append(positive(extension) / gauge)
    if len(set(lengths)) < 2:
        raise ValueError("At least two distinct gauge lengths are needed to identify localization")
    inv = [1 / length for length in lengths]
    x, y = statistics.mean(inv), statistics.mean(strains)
    d = sum((a-x)*(b-y) for a, b in zip(inv, strains)) / sum((a-x)**2 for a in inv)
    u = y - d*x
    if d < 0 or u <= 0:
        raise ValueError("Coupon fit implies negative localization or nonpositive uniform extension")
    residuals = [u + d / length - e for length, e in zip(lengths, strains)]
    return dict(source=series["source"], uniform=u, local_mm=d,
                gauge_mm=[min(lengths), max(lengths)], n=len(lengths),
                residual_rms=math.sqrt(statistics.mean(e*e for e in residuals)))


def hypotheses(model, coupons):
    parts = {part["name"]: part for part in model["parts"]}
    stock = {}
    for sheet, name in SHEETS.items():
        part = parts[name]
        thickness = 1000 * part["thickness_m"]
        strength = part["material"]["yield_pa"] / 1e6
        if not 220 <= strength <= 270:
            raise ValueError(f"{name} is outside the HC220B proxy's yield range")
        stock[sheet] = dict(name=name, thickness_mm=thickness, yield_mpa=strength,
                            minimum_a80=minimum_a80(thickness))
    # Transverse n10-20 minimum used as constant Hollomon n for sensitivity.
    # No measured necking point is present in the stock assembly.
    u = math.expm1(0.16)
    cases = {"export": None, "minimum": {}, "localized": {}}
    for sheet, source in stock.items():
        a = source["minimum_a80"]
        cases["minimum"][sheet] = dict(uniform=a, local_mm=0, gauge_mm=[80, 80])
        cases["localized"][sheet] = dict(uniform=u, local_mm=80*(a-u), gauge_mm=[80, 80])
    if coupons is not None:
        cases["coupon"] = {s: fit_coupon(coupons[s]) for s in SHEETS}
    return stock, cases


def variant(original, laws):
    model = deepcopy(original)
    part = model["kit_midsize_hood"]
    nodes = {name: (xyz[:3], xyz[3]["collision"]) for name, *xyz in part["nodes"][1:]}
    groups = {s: [] for s in SHEETS}
    for a, b, beam in part["beams"][1:]:
        if a not in nodes or b not in nodes:
            continue  # hinges, latch and supports to the body
        if beam.get("rubbleBreakAtExpansion") is not True:
            raise ValueError("Expected a rupture-enabled stock hood export")
        length = positive(math.dist(nodes[a][0], nodes[b][0]) * 1000)
        sheet = "panel" if nodes[a][1] and nodes[b][1] else "frame"
        if laws is not None:
            law = laws[sheet]
            beam["deformLimitExpansion"] = positive(law["uniform"] + law["local_mm"] / length)
        groups[sheet].append((length, positive(beam["deformLimitExpansion"])))
    summary = {}
    for sheet, links in groups.items():
        if not links:
            raise ValueError(f"No {sheet} beams in hood")
        lengths, limits = zip(*links)
        span = [length * limit for length, limit in links]
        summary[sheet] = dict(count=len(links), length_mm=[min(lengths), max(lengths)],
                              plastic_limit=[min(limits), max(limits)],
                              plastic_extension_mm=[min(span), max(span)])
        if laws is not None:
            lo, hi = laws[sheet]["gauge_mm"]
            summary[sheet]["extrapolated"] = sum(not lo <= length <= hi for length in lengths)
    return model, summary


def summarize(trace):
    side = trace["side"]
    support = []
    for right in (False, True):
        faces = [i for i, f in enumerate(trace["faces"]) if all(side[v] == right for v in f)]
        support.append(dict(right=right, available=len(faces),
                            surviving=sum(not trace["dead"][i] for i in faces)))
    if any(not dead and len({side[i] for i in f}) > 1
           for f, dead in zip(trace["faces"], trace["dead"])):
        raise ValueError("Collision face bridges the physical split")
    dt = trace["dt"]*1000
    return dict(first_ms=dt*trace["failures"][0]["step"], release_ms=dt*trace["history"][-1]["step"],
                broken=len(trace["broken"]), failure_steps=trace["instants"], internal_faces=support)


def build_test():
    command = ["cargo", "test", "--profile", "fast", "-p", "engine-softbody", "--test",
               "hood_rupture", "--no-run", "--message-format=json-render-diagnostics"]
    job = subprocess.run(command, stdout=subprocess.PIPE, check=True, timeout=280)
    messages = map(json.loads, job.stdout.splitlines())
    binary, = (m["executable"] for m in messages if m.get("target", {}).get("name") == "hood_rupture"
               and m.get("executable"))
    return binary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--coupons", type=Path, help="Matched panel and frame series as JSON")
    args = ap.parse_args()
    rig, out = args.rig.resolve(), args.out.resolve()
    src = (rig/HOOD).read_bytes()
    original = json.loads(src)
    stock, cases = hypotheses(json.loads((rig/"audit/model.json").read_text()),
                              json.loads(args.coupons.read_text()) if args.coupons else None)
    out.mkdir(parents=True, exist_ok=False)
    binary = build_test()
    results = {}
    for name, laws in cases.items():
        car, groups = variant(original, laws)
        dest = out/name
        # Copy physics only. Avoid symlinks so the source can never be overwritten.
        (dest/HOOD.parent).mkdir(parents=True)
        files = sorted(p for p in (rig/HOOD.parent).iterdir() if p.suffix in (".pc", ".jbeam")
                       or p.name == "crash.json")
        for p in files:
            shutil.copyfile(p, dest/HOOD.parent/p.name)
        (dest/"files.json").write_text(json.dumps([str(p.relative_to(rig)) for p in files]))
        if laws is not None:
            (dest/HOOD).write_text(json.dumps(car, allow_nan=False))
        trace = out/f"{name}.json"
        job = subprocess.run([binary, "--exact", "generated_hood_pull", "--ignored", "--nocapture"],
                             env={**os.environ, "HOOD_JBEAM": str(dest/HOOD), "HOOD_PULL_JSON": str(trace)},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        (out/f"{name}.log").write_bytes(job.stdout)
        if job.returncode or not trace.is_file():
            raise RuntimeError(f"Pull did not meet the separation test, inspect {name}.log")
        pull = summarize(json.loads(trace.read_text()))
        results[name] = dict(laws=laws, groups=groups, pull=pull)
        print(name, f"first {pull['first_ms']:.1f} ms, release {pull['release_ms']:.1f} ms,",
              pull["broken"], "broken, surviving interior faces",
              [x["surviving"] for x in pull["internal_faces"]])
    report = dict(hood_sha256=hashlib.sha256(src).hexdigest(), stock=stock, cases=results)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
