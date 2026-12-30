#!/usr/bin/env python3
"""One car against reference cars in the same crashes: is it within their range?

    python3 -I tools/fe-import/realism_card.py OUT --subject NAME=CAR [--ref NAME=CAR ...] [--redo NAME] [--jobs 6] [--runs N] [--contact discrete|edge|continuous]

CAR is `MODS_DIR:path/to/car.pc` (a car folder under MODS_DIR, as crash_ref's
`car=local:` with RUBBLE_LOCAL_MODS) or a built-in design's name (`sedan`). Runs each car
through the crashes below on the CPU reference (crash_ref, run 0, edge contact), keeps each
report in OUT/NAME/CASE.json (run again only with --redo NAME), and prints per crash each
measure for the subject, the references' range, and whether the subject is inside it
(widened by the tolerance beside each measure: the references are few). Exit status 1 when
any measure is outside. Two more tables when the files are beside a car's reports: how its
parts are fastened (OUT/NAME/fastenings.json: `connect_profile.py DUMP.json --json`, of that
car alone) and how far its seams open in the 56 km/h wall (OUT/NAME/seams.json:
`seam_gaps.py FILM --json`). Needs ${CARGO_TARGET_DIR:-target}/release/examples/crash_ref.
`--runs N` runs each crash N times (crash_ref's runs 0 to N-1) and scores the median of each
measure and the most energy any run created; `--contact` picks crash_ref's contact (its
default, edge, when not given). Standard library only.
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

CASES = [  # name, scenario, extra --set
    ("wall 40 km/h", "S11", ["speed=40"]),
    ("wall 56 km/h", "S11", []),
    ("wall 80 km/h", "S11", ["speed=80"]),
    ("offset block 40 km/h", "S01", ["speed=40"]),
    ("offset block 64 km/h", "S01", []),
    ("offset block 80 km/h", "S01", ["speed=80"]),
    ("side pole 20 km/h", "S13", ["speed=20"]),
    ("side pole 32 km/h", "S13", []),
    ("side pole 56 km/h", "S13", ["speed=56"]),
    ("side pole 80 km/h", "S13", ["speed=80"]),
]
# measure, label, absolute tolerance added to the references' range, cases it applies to (prefix)
MEASURES = [
    ("all.energy_gain_frac", "energy created (share)", 0.002, ""),
    ("car.pitch_peak_deg", "pitch at its most (deg)", 3.0, "wall"),
    ("car.com.dy_peak", "sideways drift (m)", 0.08, "wall"),
    ("car.yaw_abs_peak_deg", "yaw at its most (deg)", 4.0, "wall"),
    ("car.roll_peak_deg", "roll at its most (deg)", 3.0, "wall"),
    ("car.com.dyn_crush", "crush at its deepest (m)", 0.08, "wall"),
    ("car.zone.front.bent_frac", "front beams bent", 0.12, "wall"),
    ("car.zone.cabin.bent_frac", "cabin beams bent", 0.08, ""),
    ("car.gauge.door_left.change_peak", "door opening change, peak (m)", 0.025, ""),
    ("car.gauge.door_left.change_residual", "door opening change, lasting (m)", 0.025, ""),
    ("car.gauge.roof_height.change_peak", "roof height change (m)", 0.01, ""),
    ("car.side_crush_left_peak", "struck side crush (m)", 0.08, "side"),
    ("car.side_crush_right_peak", "far side moves (m)", 0.06, "side"),
    ("car.gauge.cabin_width.change_peak", "cabin width change (m)", 0.05, "side"),
]

# part (the end of its name), label: its break groups to the body (± 1) and what breaks them all (± 150 kN)
FASTENED = [("door_FL", "front door"), ("door_RL", "rear door"), ("hood", "hood"), ("trunk", "boot lid"), ("bumper_F", "front bumper cover"), ("bumper_R", "rear bumper cover")]
SEAMS = [("open_share", "seam pairs open past 30 mm (share)", 0.05), ("gap_p50_mm", "seam gap, median (mm)", 5.0), ("gap_p90_mm", "seam gap, 90th percentile (mm)", 15.0)]

def extras(out, name):
    """label -> (value, tolerance) from a car's fastenings.json and seams.json (what exists)."""
    v = {}
    try:
        rows = next(iter(json.load(open(os.path.join(out, name, "fastenings.json"))).values()))
        for key, label in FASTENED:
            r = [x for x in rows if x["part"].endswith(key) and x["to"].endswith("body")]
            if r:
                v[f"{label}: fastenings that can break (groups)"] = (r[0]["groups"], 1.0)
                v[f"{label}: what breaks them all (kN)"] = (r[0]["breaks_kn"], 150.0)
    except (OSError, ValueError, StopIteration):
        pass
    try:
        d = json.load(open(os.path.join(out, name, "seams.json")))
        v.update({label: (d[key], tol) for key, label, tol in SEAMS})
    except (OSError, ValueError, KeyError):
        pass
    return v

def opt(k, many=False):
    v = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == k]
    return v if many else (v[0] if v else None)

def path(out, name, case, k, contact):
    tag = ("" if k == 0 else f".run{k}") + (f".{contact}" if contact else "")
    return os.path.join(out, name, case.replace(" ", "_").replace("/", "") + tag + ".json")

def run(out, name, car, case, scen, sets, binary, k=0, contact=None):
    f = path(out, name, case, k, contact)
    if os.path.exists(f) and os.path.getsize(f) > 100:
        return
    os.makedirs(os.path.dirname(f), exist_ok=True)
    env = dict(os.environ)
    if ":" in car:
        mods, pc = car.split(":", 1)
        env["RUBBLE_LOCAL_MODS"] = os.path.abspath(os.path.expanduser(mods))
        car = "local:" + pc
    cmd = [binary, scen, "--set", "car=" + car] + [x for s in sets for x in ("--set", s)] + ["--run", str(k), "--json"] + (["--contact", contact] if contact else [])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if r.returncode != 0 and not r.stdout.strip().startswith("{"):
        sys.stderr.write(f"{name} {case}: {r.stderr[-300:]}\n")
        return
    open(f, "w").write(r.stdout)

def merged(out, name, case, runs, contact):
    """A case's metrics over its runs: the median of each, and the most energy created."""
    ms = [json.load(open(path(out, name, case, k, contact)))["metrics"] for k in range(runs)]
    m = {}
    for key in ms[0]:
        v = sorted(x[key] for x in ms if key in x)
        m[key] = v[-1] if "energy_gain" in key else v[len(v) // 2]
    return m

def main():
    out = sys.argv[1]
    subject = opt("--subject").split("=", 1)
    refs = [r.split("=", 1) for r in opt("--ref", True)]
    cars = [subject] + refs
    binary = os.path.join(os.environ.get("CARGO_TARGET_DIR", "target"), "release/examples/crash_ref")
    runs, contact = int(opt("--runs") or 1), opt("--contact")
    for n in opt("--redo", True):
        for c in CASES:
            for k in range(runs):
                f = path(out, n, c[0], k, contact)
                os.path.exists(f) and os.remove(f)
    with ThreadPoolExecutor(int(opt("--jobs") or 6)) as ex:
        for name, car in cars:
            for case, scen, sets in CASES:
                for k in range(runs):
                    ex.submit(run, out, name, car, case, scen, sets, binary, k, contact)
    get = lambda n, c: merged(out, n, c, runs, contact)
    bad = total = 0
    for case, _, _ in CASES:
        try:
            m = {n: get(n, case) for n, _ in cars}
        except (OSError, ValueError, KeyError) as e:
            print(f"\n### {case}: missing ({e})")
            bad += 1
            continue
        print(f"\n### {case}\n\n| measure | {subject[0]} | " + " | ".join(n for n, _ in refs) + " | references' range (± tolerance) | inside |\n|---|---|" + "---|" * len(refs) + "---|---|")
        for key, label, tol, where in MEASURES:
            if not case.startswith(where) or key not in m[subject[0]]:
                continue
            rv = [m[n][key] for n, _ in refs if key in m[n]]
            if not rv:
                continue
            lo, hi, s = min(rv) - tol, max(rv) + tol, m[subject[0]][key]
            ok = lo <= s <= hi
            total += 1
            bad += not ok
            print(f"| {label} | {s:.3g} | " + " | ".join(f"{m[n].get(key, float('nan')):.3g}" for n, _ in refs) + f" | {min(rv):.3g} to {max(rv):.3g} (± {tol:g}) | {'yes' if ok else '**no**'} |")
    ex = {n: extras(out, n) for n, _ in cars}
    if ex[subject[0]]:
        print(f"\n### fastenings and seams\n\n| measure | {subject[0]} | " + " | ".join(n for n, _ in refs) + " | references' range (± tolerance) | inside |\n|---|---|" + "---|" * len(refs) + "---|---|")
        for label, (s, tol) in ex[subject[0]].items():
            rv = [ex[n][label][0] for n, _ in refs if label in ex[n]]
            if not rv:
                continue
            ok = min(rv) - tol <= s <= max(rv) + tol
            total += 1
            bad += not ok
            print(f"| {label} | {s:.3g} | " + " | ".join(f"{ex[n][label][0]:.3g}" if label in ex[n] else "-" for n, _ in refs) + f" | {min(rv):.3g} to {max(rv):.3g} (± {tol:g}) | {'yes' if ok else '**no**'} |")
    print(f"\n{total - bad} of {total} measures inside the references' range")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
