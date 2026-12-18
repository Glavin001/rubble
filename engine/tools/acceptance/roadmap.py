"""Run open v1 acceptance checks. Default to every required roadmap row."""
import argparse
from contextlib import redirect_stdout
import inspect
import json
import math
import re
from subprocess import TimeoutExpired
import sys

import impact_work
import aftermath
import fracture_fx
import bays
import curb
import corner_mounts
import v4_panel
import facade
import landing
import storeys
import cpu
import replay
from replays import status, write as write_replays
import route
import withdrawal
from contracts import CHECKS
from evidence import COMPANIONS, grade


def requirements():
    text = (cpu.ENGINE.parent / "ROADMAP.md").read_text()
    section = text.split("## Automated coverage\n")[1].split("## Above the line")[0]
    rows = [line.split("|") for line in section.splitlines() if line.startswith("| ")][1:]
    goals = {cols[1].strip(): cols[-2].strip() for cols in rows}
    if len(rows) != len(CHECKS) or goals.keys() != CHECKS.keys() or not all(goals.values()):
        raise ValueError("roadmap and required tests disagree")
    return goals


def execute(folder, target, name, label, settings):
    # Keep the full log and replay. A build failure, timeout or empty Rust
    # selection is never evidence that a model violated a physical invariant.
    result = dict(test=name, log=label+".log", status="ERROR", details=[])
    summary = folder / (label+".txt")
    try:
        with summary.open("w") as out, redirect_stdout(out):
            passed = cpu.run(folder, target, name, label, settings)
        lines = (folder / result["log"]).read_text().splitlines()
        if passed:
            result["status"] = "PASS"
        elif (folder / label / "issues.json").is_file():
            result["details"] = json.loads((folder / label / "issues.json").read_text())
            if result["details"]:
                result["status"] = "FAIL"
        elif f"test {name} ... FAILED" in lines:
            result["details"] = [s[5:] for s in lines if s.startswith("FAIL ")]
            if result["details"] or name != cpu.MATRIX:
                result["status"] = "FAIL"
            if not result["details"]:
                result["details"] = [s for s in lines if "panicked at" in s]
        if result["status"] == "ERROR":
            result["details"] = [f"Check selection, recording and execution in {summary.name}"]
    except (OSError, TimeoutExpired, ValueError, KeyError, IndexError, TypeError) as exc:
        result["details"] = [str(exc)]
    return result


def observe(name, measure):
    try:
        issues = measure() or []
        return dict(test=name, status="FAIL" if issues else "PASS", details=issues)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        return dict(test=name, status="ERROR", details=[str(exc)])


# Register a reviewed driver only when it runs the actual scene, verifies
# the controls and all remaining row-specific assertions, and extracts the
# necessary comparison for contracts.validate. No supplied verdict files.
SCENES = {"B1": bays.scene, "B3": landing.scene, "B4": facade.scene,
          "B5": aftermath.scene, "B6": fracture_fx.scene, "B7": storeys.scene, "V5": curb.scene, "V3": corner_mounts.scene,
          "V4": v4_panel.scene}


def scene_name(row):
    check = CHECKS[row]
    name = f"{row} / {check.__name__}{inspect.signature(check)}"
    extra = COMPANIONS[row]
    return name + f" + {extra.__name__}{inspect.signature(extra)}"


def scene(row, folder, goal):
    name = scene_name(row)
    if row not in SCENES:
        return dict(test=name, status="MISSING", details=[goal])

    def compare():
        values = SCENES[row](folder)
        if not isinstance(values, dict) or set(values) != {"primary", "companion"}:
            raise ValueError("need primary and companion records")
        inspect.signature(CHECKS[row]).bind(**values["primary"])
        inspect.signature(COMPANIONS[row]).bind(values["primary"], **values["companion"])
        try:
            grade(row, **values)
        except ValueError as exc:
            return [str(exc)]
    return observe(name, compare)


def crash_energy(log):
    """Read one signed contact-work interval before any powered withdrawal."""
    (initial, work), = re.findall(
        r"^crash before reverse · incident_j=(\S+) signed_contact_j=(\S+)$", log, re.M)
    initial, work = float(initial), float(work)
    if not (math.isfinite(initial) and initial > 0 and math.isfinite(work)):
        raise ValueError("invalid crash energy")
    return initial, work


def crash_budget(log):
    initial, work = crash_energy(log)
    if not -.05 * initial <= work <= .0001:
        return [f"contact work {work:.3f} J of {initial:.3f} J ({work/initial:.2%}) "
                f"outside [{-.05*initial:.3f}, 0.0001] J"]
    return []


def run(rows, folder):
    goals = requirements()
    controls = {row: [] for row in rows}
    for row in rows:
        print("Running", row, flush=True)
        for control in cpu.controls(row):
            measurement = execute(folder, *control)
            controls[row].append(measurement)
            if measurement["status"] != "PASS":
                continue
            if control[1] == withdrawal.TEST:
                controls[row].append(observe("V1 / withdrawal contact work", lambda:
                    withdrawal.gains(json.loads((folder / control[2] / "withdrawal.json").read_text()))))
                controls[row].append(observe("V1 / offset surface intersections", lambda:
                    withdrawal.surfaces(json.loads((folder / control[2] / "withdrawal.json").read_text()))))
            elif control[1] in impact_work.CASES:
                controls[row].append(observe(control[1]+" / contact budget", lambda:
                    crash_budget((folder / measurement["log"]).read_text())))
                controls[row].append(observe(control[1]+" / step work", lambda:
                    impact_work.replay(folder / control[2], control[1],
                                      *crash_energy((folder / measurement["log"]).read_text()))))
            if control[1] == "route_controls":
                controls[row].append(observe("B2 / sweep both lanes", lambda:
                    route.check((folder / measurement["log"]).read_text())))

    if any(row in replay.COMPONENTS for row in rows):
        standard = execute(folder, "host", cpu.MATRIX, "standard", {})
        for row in rows:
            if row in replay.COMPONENTS:
                if standard["status"] != "PASS":
                    controls[row].append(dict(standard, status="ERROR",
                                              details=["Standard matrix prerequisite failed. See standard.log"]))
                else:
                    grade = replay.COMPONENTS[row]
                    controls[row].append(observe("standard / "+grade.__name__, lambda:
                        grade(replay.read(folder / "standard/specimens.json"))))

    if "V1" in rows:
        # Reuse the V7 recording even when its post-tear checks fail. Only
        # intersections preceding the first fracture are charged to V1.
        if "V7" not in rows:
            sheet = execute(folder, "host", cpu.MATRIX, "V7-sheet", cpu.LIMITS["V7"]["sheet"])
        else:
            sheet = next(r for r in controls["V7"] if r.get("log") == "V7-sheet.log")
        if sheet["status"] == "ERROR":
            controls["V1"].append(sheet)
        else:
            controls["V1"].append(observe("V7-sheet / intact crossings", lambda:
                replay.intact_crossings(replay.read(folder / "V7-sheet/specimens.json"))))

    for row in rows:
        checks = controls[row]
        # A failed measurement is already reported by its control. Do
        # not reclassify missing downstream files as a second error.
        if row not in SCENES or all(r["status"] == "PASS" for r in checks):
            checks.append(scene(row, folder, goals[row]))
        print(f"{row:2} {status(checks):7} · {sum(r['status']=='PASS' for r in checks)} passed")
        for r in checks:
            if r["status"] != "PASS":
                print("  ", r["status"], r["test"], r.get("log",""))
                for detail in r["details"]:
                    print("    ", detail)
    (folder / "results.json").write_text(json.dumps(controls, indent=2, ensure_ascii=False)+"\n")
    print(folder / "results.json")
    write_replays(folder / "index.html", [folder])
    return {"PASS": 0, "FAIL": 1, "MISSING": 2, "ERROR": 3}[status(sum(controls.values(), []))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="*", metavar="ID")
    ids = list(dict.fromkeys(parser.parse_args().rows or CHECKS))
    if set(ids) - CHECKS.keys():
        parser.error("expected IDs from " + ", ".join(CHECKS))
    sys.exit(run(ids, cpu.output(ids, "roadmap-")))
