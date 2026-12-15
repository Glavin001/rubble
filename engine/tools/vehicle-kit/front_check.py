"""Run comparable CPU controls on one stock kit export and keep failed evidence.

From engine/ with the crash_ref example built in the fast profile:
python3 -I tools/vehicle-kit/front_check.py out/rig --out out/controls

Add --wall-contact for the three opt-in switches behind Vehicle Lab's
wallContact=1. The CPU continuous response differs from WebGPU edge contact.
Each scenario has a different loading direction. Only compare the gauges
within the same scenario. The side pole is a cabin-loading control.
"""
import argparse
import concurrent.futures
import hashlib
import html
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess

ENGINE = Path(__file__).resolve().parents[2]
SCENARIOS = ("S11", "S01", "S13")
MODES = ("continuous", "edge")
TITLES = {"S11": "Full wall · 56.3 km/h", "S01": "40% offset · 64 km/h", "S13": "Side pole · 32 km/h"}


WALL_SWITCHES = ("RUBBLE_STATIC_GUARD", "RUBBLE_WEIGHTED_SPLIT", "RUBBLE_BUDGETED_SHIFT")


def contact_settings(wall_contact, env):
    settings = {key: "1" if wall_contact else env.get(key, "0") for key in WALL_SWITCHES}
    for key in ("DAT_RESPONSE", "DAT_SELF", "DAT_SELF_GAP", "DAT_CCD", "DAT_ZONES", "DAT_ITERS",
                "DAT_E", "DAT_PENALTY", "DAT_BETA", "DAT_MIN_GAP", "DAT_SURFACE", "DAT_ENFORCE"):
        if key in env:
            settings[key] = env[key]
    return dict(settings, DAT_ENERGY="1", RUBBLE_SERIES_BAR="1")


def fingerprint(rig):
    digest = hashlib.sha256()
    for name in sorted(json.loads((rig / "files.json").read_text())):
        if name.endswith((".pc", ".jbeam", "crash.json")):
            digest.update(name.encode())
            digest.update(hashlib.sha256((rig / name).read_bytes()).digest())
    return digest.hexdigest()


def summary(reports):
    def value(key, scale=1, stat=statistics.median):
        values = [r["metrics"].get(key) for r in reports]
        return None if None in values else stat(values) * scale

    failures = [dict(run=r["run"], **check) for r in reports for check in r["results"]
                if check["asserted"] and not check["pass"]]
    return dict(scenario=reports[0]["id"], mode=reports[0]["contact"], count=len(reports),
                failures=failures, failedRuns=len({f["run"] for f in failures}),
                frontKJ=value("car.zone.front.work_j", .001), cabinKJ=value("car.zone.cabin.work_j", .001),
                widthMm=value("car.gauge.cabin_width.change_peak", 1000),
                detachedMax=value("car.detached_parts", stat=max),
                allDepthMmMax=value("all.box_depth_m", 1000, max),
                contactDepthMmMax=value("all.box_collidable_depth_m", 1000, max),
                ccdRemovedJMax=value("all.contact_removed_j", stat=max),
                datWallRemovedJMax=value("all.dat_wall_removed_j", stat=max),
                datKineticRemovedJMax=value("all.dat_kinetic_removed_j", stat=max),
                datImpulseWorkJMin=value("all.dat_impulse_work_j", stat=min),
                datImpulseWorkJMax=value("all.dat_impulse_work_j", stat=max),
                datMechanicalChangeJMax=value("all.dat_mechanical_change_j", stat=max),
                unresolvedMax=value("all.ccd_unresolved", stat=max),
                wallLimitMax=value("all.dat_wall_limit", stat=max),
                energyGainJMax=value("all.energy_gain_j", stat=max))


def run_case(args, scenario, mode):
    path = args.out / f"{scenario}-{mode}.jsonl"
    config = f"local:{args.rig.name}/kit_midsize/kit_midsize.pc"
    command = [args.binary, scenario, "--set", f"car={config}", "--runs", str(args.runs),
               "--contact", mode, "--json"]
    with path.open("w") as out, path.with_suffix(".log").open("w") as log:
        job = subprocess.run(command, stdout=out, stderr=log, timeout=300,
                             env={**os.environ, "RUBBLE_LOCAL_MODS": str(args.rig.parent), **args.settings})
    reports = [json.loads(line) for line in path.read_text().splitlines()]
    keys = [(r["id"], r["contact"], r["run"]) for r in reports]
    if keys != [(scenario, mode, i) for i in range(args.runs)]:
        raise RuntimeError(f"Incomplete results, see {path.with_suffix('.log')}")
    result = summary(reports)
    if job.returncode and not result["failures"]:
        raise RuntimeError(f"Unexpected crash_ref failure, see {path.with_suffix('.log')}")
    result["exitCode"] = job.returncode
    return result, reports[0]


def comparison(report, overlay, refs):
    matching = sorted((r for r in refs if r["scenario"] == report["id"]), key=lambda r: -r["test"])
    if not matching:
        return ""
    if report["id"] == "S11":
        panels, rows = overlay["frontal"](report, matching, "kit_midsize")
    else:
        panels, rows = overlay["side"](report, matching, True, "kit_midsize")
    title = TITLES[report["id"]] + " · Continuous contact · Run 0"
    chart = overlay["chart"](title, panels, rows)
    return f'<h2>{TITLES[report["id"]]}</h2><div class="chart">{chart}</div>'


def write_page(out, data, comparisons):
    def fmt(number):
        return "—" if number is None else f"{number:.2f}"

    rows, failures = [], []
    for s in data["results"]:
        sid, mode = s["scenario"], s["mode"]
        passed = s["count"] - s["failedRuns"]
        status = "warn" if s["failedRuns"] or s["unresolvedMax"] else "ok"
        if s["unresolvedMax"]:
            failures.append(f'<li>{sid} · {mode} · Unresolved contact remains even if all assertions passed. '
                            'Check the per-run wall limit before attributing it to a moving pair.</li>')
        values = "".join(f"<td>{fmt(s[k])}</td>" for k in
                         ("frontKJ", "cabinKJ", "widthMm", "detachedMax", "allDepthMmMax",
                          "contactDepthMmMax", "datWallRemovedJMax", "ccdRemovedJMax", "datKineticRemovedJMax",
                          "datImpulseWorkJMin", "datImpulseWorkJMax", "datMechanicalChangeJMax",
                          "unresolvedMax", "wallLimitMax", "energyGainJMax"))
        rows.append(f'<tr><td>{TITLES[sid]}</td><td>{mode}</td>'
                    f'<td class="{status}">{passed}/{s["count"]}</td>{values}</tr>')
        for f in s["failures"]:
            bounds = [f"{op} {f[key]}" for key, op in (("lo", "≥"), ("hi", "≤")) if f[key] is not None]
            violation = f'{f["metric"]} = {f["value"]:.6g} (required {" and ".join(bounds)})'
            failures.append(f'<li>{sid} · {mode} · Run {f["run"]} · {html.escape(violation)}</li>')
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace("<!--ROWS-->", "".join(rows)).replace("<!--CHARTS-->", "".join(comparisons))
    page = page.replace("<!--FAILURES-->", "".join(failures) or "<li>All asserted checks passed.</li>")
    settings = " · ".join(k + "=" + v for k, v in sorted(data["contactSettings"].items()))
    page = page.replace("<!--SETTINGS-->", html.escape(settings))
    (out / "index.html").write_text(page.replace("<!--DIGEST-->", data["physicsSha256"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=ENGINE / "target/fast/examples/crash_ref")
    ap.add_argument("--runs", type=int, choices=range(1, 9), default=8)
    ap.add_argument("--wall-contact", action="store_true",
                    help="enable the static guard, weighted split and budgeted shift together")
    args = ap.parse_args()
    args.settings = contact_settings(args.wall_contact, os.environ)
    args.rig = args.rig.resolve()
    if not (args.rig / "kit_midsize/kit_midsize.pc").is_file():
        ap.error("Expected a generated kit_midsize export")
    args.out.mkdir(parents=True, exist_ok=False)
    before = fingerprint(args.rig)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run_case, args, s, mode) for s in SCENARIOS for mode in MODES]
        pairs = [job.result() for job in jobs]
    if before != fingerprint(args.rig):
        raise RuntimeError("Vehicle changed during the controls")
    results = [s for s, _ in pairs]
    data = dict(physicsSha256=before, contactSettings=args.settings, results=results)
    (args.out / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    overlay = runpy.run_path(str(ENGINE / "tools/crash-reference/overlay.py"))
    refs = [json.loads(p.read_text()) for p in (ENGINE / "docs/crash-reference/nhtsa").glob("*.json")]
    plots = [comparison(r, overlay, refs) for s, r in pairs
             if s["mode"] == "continuous" and s["scenario"] in ("S11", "S13")]
    write_page(args.out, data, plots)
    print(args.out / "index.html")
    for s in results:
        print(s["scenario"], s["mode"], s["failedRuns"], "failed of", s["count"])
    return int(any(s["exitCode"] or s["failedRuns"] for s in results))


if __name__ == "__main__":
    raise SystemExit(main())
