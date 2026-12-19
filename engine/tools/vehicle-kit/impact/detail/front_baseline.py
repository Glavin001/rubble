"""Package a front trial, both CPU matrices and eight continuous Chrome recordings.

Run offline with NumPy and ffprobe. Supply one or more non-overlapping capture
directories. The output is a new directory. A failed response still gets a
gallery and witnesses (exit 1). Incomplete or inconsistent inputs exit 2.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import shutil
import subprocess
from urllib.parse import parse_qs

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
front = runpy.run_path(str(KIT / "front_check.py"))
gallery = runpy.run_path(str(KIT.parent / "vehicle-lab/kit-review.py"))
review = runpy.run_path(str(HERE / "mirror_review.py"))
assembly, prep, read = review["assembly"], review["prep"], review["read"]

# Each scenario has a distinct mechanical expectation. The severe offset
# exercises both hinges. A clean miss must keep both detents.
SCENES = {
    **{f"corner{speed}": ("pole", speed, .82, dict(require_release=True, intact="R"))
       for speed in (50, 90, 130)},
    "clip50": ("pole", 50, 1.12, dict(require_fold=True, intact="R")),
    "clipR50": ("pole", 50, -1.12, dict(require_fold=True, intact="L")),
    "miss50": ("pole", 50, 1.30, dict(intact="both")),
    "frontal56": ("wall", 56, None, dict(intact="both")),
    "half108": ("offset", 108, .5, dict(require_fold=True)),
}


def check_case(scene, query, stats):
    kind, speed, aim, _ = SCENES[scene]
    opts = parse_qs(query, keep_blank_values=True, strict_parsing=True)
    required = dict(mode="crash", crashKind=kind, panelDetail="folds", sheetFracture="1")
    if (any(opts.get(k) != [v] for k, v in required.items())
            or float(opts["kmh"][0]) != speed or stats["targetKmh"] != speed
            or aim is not None and float(opts["offset" if kind == "pole" else "overlap"][0]) != aim):
        raise ValueError(f"{scene} has unexpected crash geometry, speed or panel settings")
    # Compare options across recordings even when the export is unchanged.
    return {k: v for k, v in opts.items() if k not in ("crashKind", "kmh", "offset", "overlap", "view")}


def check_matrix(data, guarded, digest):
    expected = {(s, m) for s in front["SCENARIOS"] for m in front["MODES"]}
    rows = data["results"]
    if data["physicsSha256"] != digest or data["contactSettings"] != front["contact_settings"](guarded, {}):
        raise ValueError("Wrong CPU export or contact settings")
    if len(rows) != len(expected) or {(r["scenario"], r["mode"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicate CPU cases")
    for r in rows:
        if r["count"] != 8:
            raise ValueError("Expected eight CPU runs per case")
        ledger = (r["ccdRemovedJMax"], r["datKineticRemovedJMax"])
        if r["mode"] == "continuous" and not all(v is not None and math.isfinite(v) for v in ledger):
            raise ValueError("Missing continuous contact ledger")
    return [f'{r["scenario"]} {r["mode"]}' for r in rows if r["failedRuns"] or r["exitCode"] or r["failures"]]


def folder_for(scene, sources):
    matches = [folder for folder in sources if (folder / f"{scene}.trace.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one recording of {scene}, found {len(matches)}")
    return matches[0]


def copy_rig(source, rig):
    files = read(source / "files.json")
    if not isinstance(files, list) or len(files) != len(set(files)) or "kit_midsize/crash.json" not in files:
        raise ValueError("Invalid kit manifest")
    for name in files:
        if not re.fullmatch(r"kit_midsize/[A-Za-z0-9_]+\.[a-z]+", name):
            raise ValueError(f"Unexpected kit file {name}")
    (rig / "kit_midsize").mkdir(parents=True)
    for name in ["files.json", *files]:
        shutil.copyfile(source / name, rig / name)
    return front["fingerprint"](rig)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def display(value):
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def package(source, trial, out, captures, ref):
    folders = {scene: folder_for(scene, captures) for scene in SCENES}
    out.mkdir(parents=True, exist_ok=False)
    rig = out / "rig"
    physics = copy_rig(source, rig)
    failures = []
    lines = ["## CPU reference", "", "Maximum recorded removal in joules across eight runs per row. "
             "CCD is included in contact. A dash means unavailable.", "",
             "| Setup | Scenario | Mode | CCD | Contact kinetic | Failed runs |",
             "|---|---|---|---:|---:|---:|"]
    for mode in ("controls", "guarded"):
        dest = out / f"{mode}.json"
        shutil.copyfile(trial / mode / "summary.json", dest)
        data = read(dest)
        failures.extend(f"{mode} {s}" for s in check_matrix(data, mode == "guarded", physics))
        for row in data["results"]:
            vals = [row[k] for k in ("scenario", "mode", "ccdRemovedJMax", "datKineticRemovedJMax", "failedRuns")]
            lines.append("| " + " | ".join(display(v) for v in [mode, *vals]) + " |")

    common, scenes = None, {}
    for scene, folder in folders.items():
        movie = f"vehicle-lab-{scene}.mp4"
        for name in [movie, *(f"{scene}.{suffix}.json" for suffix in ("trace", "nodes", "stats"))]:
            shutil.copyfile(folder / name, out / name)
        size = review["check_movie"](out / movie)
        stats = read(out / f"{scene}.stats.json")["stats"]
        result = assembly["inspect"](rig, out, scene, True)
        opts = check_case(scene, result["query"], stats)
        runtime = {k: stats[k] for k in ("bitExact", "debris", "ownTravel", "pieceLabels", "scene",
                                         "vehicleSleep", "vvBandMm", "wheelsHitBodies")}
        signature = (result["rigDigest"], opts, runtime, size)
        if common is not None and common != signature:
            raise ValueError(f"{scene} changed vehicle, capture size or shared settings")
        common = signature
        faces = prep["inspect"](rig, read(out / f"{scene}.nodes.json"), None)
        if faces["samples_with_hits"]:
            failures.append(f"{scene} live collision faces crossed")
        kind, _, _, checks = SCENES[scene]
        for side, status in result["sides"].items():
            failures.extend(f"{scene} {side} {msg}" for msg in assembly["issues"](
                scene, side, status, require_physical=True, fail_on_overlap=kind == "pole", **checks))
        scenes[scene] = dict(mirrors=result, faces=faces)
        print(scene, faces["samples_with_hits"], "of", faces["samples"], "poses with crossings", flush=True)

    verdict = "FAILED" if failures else "PASSED"
    gallery["build"](out, f"Front assembly checks · {verdict}", "First 0.8 s from launch. See BASELINE.md.", rig)
    report = dict(captureRef=ref, physicsSha256=physics, rigDigest=common[0], videoSize=common[3],
                  runtime=common[2], failures=failures, scenes=scenes)
    (out / "results.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    header = [f"# Front assembly checks · {verdict}", "", *[f"- {f}" for f in failures],
              f"Capture revision supplied by operator — `{ref or 'unknown'}`", "",
              "[Replay gallery](index.html) · [Mirror and collision evidence](results.json)", "",
              "The eight single-car recordings sample 0.8 s from launch at 60 frames/s. "
              "Each schedules 1,600 continuous steps. Samples cannot exclude crossings between frames, "
              "paint overlap elsewhere or later damage. These recordings have no GPU contact ledger "
              "and cannot establish real-time performance.", ""]
    header += ["| Scene | Poses with crossings | Left release (ms) | Right release (ms) |",
               "|---|---:|---:|---:|"]
    for scene, result in scenes.items():
        faces = result["faces"]
        sides = result["mirrors"]["sides"]
        times = [display(sides[s].get("first_separated_ms")) for s in ("L", "R")]
        header.append(f"| [{scene}](vehicle-lab-{scene}.mp4) | {faces['samples_with_hits']} / "
                      f"{faces['samples']} | {times[0]} | {times[1]} |")
    header += ["", "Release is the first sampled separation from the door. A dash means none observed.", ""]
    (out / "BASELINE.md").write_text("\n".join(header + lines) + "\n")
    hashes = [f"{sha(p)}  {p.relative_to(out)}\n" for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "SHA256SUMS").write_text("".join(hashes))
    print(verdict, out / "BASELINE.md", *failures, sep="\n")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("trial", type=Path, help="front-trial.sh folder with controls/ and guarded/")
    parser.add_argument("out", type=Path, help="fresh directory for the portable copy")
    parser.add_argument("captures", nargs="+", type=Path, help="kit-review.sh mirrors recording folders")
    parser.add_argument("--capture-ref", help="operator-supplied source revision or build note, if known")
    args = parser.parse_args()
    try:
        raise SystemExit(package(args.rig, args.trial, args.out, args.captures, args.capture_ref))
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
