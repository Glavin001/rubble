"""Regression checks for generated midsize front components, driven by the CPU solver.

From engine, build the kit_pull example, then run
python3 tools/vehicle-kit/pull_check.py out/gen/kit_midsize --out out/pull --panels

For a tearing cover add --front-peel. Keep the individual point loads and add
a two-point yoke. Tearing around one point can isolate a clip before load ever
reaches its neighbor. The yoke tests both while sharing the same spring budget.

The long stroke is a topology stress test. It is not a measured release load.
A tensile link between a corner and the body must fail locally. The opposite
corner may carry redistributed load, but should stay attached during this test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess


def check(row, expected):
    if not row["initialLinks"] or len(row["events"]) + row["remainingLinks"] != row["initialLinks"]:
        return "missing links or inconsistent attachment count"
    if expected == "intact":
        if row["events"] or (row["strokeM"] == 0 and row["peakPullN"]):
            return "unexpected release or force in control"
        return
    if expected == "partial" and not (row["events"] and row["remainingLinks"]):
        return "expected partial release"
    if expected == "free" and row["remainingLinks"]:
        return "unintended links survived complete pull"
    if expected == "free" and len({e["group"] for e in row["events"] if e["group"]}) < 2:
        return "expected multiple named sites"
    if "+" in row["node"] and not progressive([row]):
        return "two-point peel did not release distinct direct clips at different steps"
    return check_locality(row, expected == "free" or row["node"].startswith("bpf"))


def check_locality(row, progressive):
    events = row["events"]
    # Ignore the central 20 cm of the cover, held by either half.
    remote = [e for e in events if e["restSideM"] < -0.1]
    if remote:
        return f'{len(remote)} far-side links lost, first {remote[0]["group"]}'
    if progressive and len({e["step"] for e in events}) < 2:
        return "all failures occurred on one step"


def cover_steps(row):
    """First observed release of each clip, excluding lamp-to-cover bonds."""
    by_site = {}
    for event in row["events"]:
        group = event["group"] or ""
        if group.startswith("bumper_F_bolt_"):
            by_site.setdefault(group, event["step"])
    return by_site


def progressive(rows):
    # Each corner need not have the same fasteners. At least one sustained
    # pull must release two independent clips at distinct steps.
    return any(len(set(cover_steps(row).values())) >= 2 for row in rows)


def cases(panels, front_sites=False, front_peel=False):
    for side in ("l", "r"):
        if front_sites or front_peel:
            # Compare the outer corner with a pull nearer the inboard mounts.
            strokes = (("0", "intact"), ("0.1", "intact"), ("2", "partial"))
            for station in ("bpf3", "bpf1"):
                yield f"{station}{side}", strokes
            if front_peel:
                yield f"bpf3{side}+bpf1{side}", strokes
        else:
            yield f"bpf3{side}", (("0", "intact"), ("2", "partial"))
        if panels:
            # Exercise three outcomes on each side. Distances are diagnostic
            # fixture strokes at 100 ms, not a calibration of joint capacity.
            controls = (("0", "intact"), ("0.2", "intact"))
            yield f"fender_{side.upper()}_7", controls + (("0.4", "partial"), ("0.5", "free"))
            yield f"headlamp_{side}_2", controls + (("0.5", "partial"), ("2", "free"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=Path("target/fast/examples/kit_pull"))
    ap.add_argument("--panels", action="store_true", help="Also exercise the independent front fenders and lamps")
    ap.add_argument("--front-sites", action="store_true", help="Check progressive direct cover clips on FE_COVER_SITE=front")
    ap.add_argument("--front-peel", action="store_true", help="Run --front-sites and a distributed peel on each side for tearing covers")
    ap.add_argument("--paired", action="store_true", help="Run the complete front suite and bind its report to the WebGPU export (requires NumPy)")
    args = ap.parse_args()
    if args.paired:
        args.panels = args.front_peel = True
        prep = runpy.run_path(str(Path(__file__).parent / "impact/detail/prepare.py"))
        def digest():
            return prep["rig_digest"](args.export, json.loads((args.export/"files.json").read_bytes()))
        def solver():
            return hashlib.sha256(args.binary.read_bytes()).hexdigest()
        identity = digest(), solver()
    args.front_sites |= args.front_peel
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    covers = []
    checks = []
    report = args.out / "pulls.json"
    if args.paired:
        report.write_text(json.dumps({"complete": False}))
    for node, strokes in cases(args.panels, args.front_sites, args.front_peel):
        for distance, expected in strokes:
            raw = subprocess.check_output([args.binary, args.export, node, distance], timeout=60)
            row = json.loads(raw)
            (args.out / f"{node}-{distance}.json").write_bytes(raw)
            error = check(row, expected)
            if args.front_sites and node.startswith("bpf") and expected == "partial":
                covers.append(row)
                if not cover_steps(row):
                    error = error or "only secondary attachments released"
            failed |= bool(error)
            checks.append(dict(node=node, stroke=distance, expected=expected, error=error,
                               lost=len(row["events"]), peakN=round(row["peakPullN"]),
                               surfaceJ=row["selfSurfaceWorkJ"]))
            print(node, distance, "m", len(row["events"]), "links released,",
                  row["remainingLinks"], "retained,",
                  round(row["peakPullN"]), "N peak,",
                  round(row["selfSurfaceWorkJ"], 2), "J self/surface work,",
                  error or "pass")
    staged = progressive(covers)
    if args.front_sites and not staged:
        print("No pull released multiple direct cover clips at different steps")
        failed = True
    if args.paired:
        if identity != (digest(), solver()):
            raise ValueError("Rig or solver changed during pulls")
        report.write_text(json.dumps(dict(complete=True, rigDigest=identity[0],
                                          binaryHash=identity[1], progressive=staged,
                                          checks=checks), allow_nan=False, indent=2))
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
