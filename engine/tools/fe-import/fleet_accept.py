#!/usr/bin/env python3
"""The converter's acceptance run on real models: each step alone, then one table.

    python3 -I engine/tools/fe-import/fleet_accept.py STEP MODEL [...]     (from engine/)
    python3 -I engine/tools/fe-import/fleet_accept.py table [MODEL ...]

STEP is one of (each well under five minutes a model, so each is run on its own):

- `reduce`: `fe_convert SUMMARY --out OUT/MODEL/car --coarse-only` (the node-beam car and
  `reduce_report.json`, whose part groups the visual mesh is cut by);
- `visual`: `fe_visual.py SUMMARY OUT/MODEL/visual --groups .../reduce_report.json`;
- `convert`: `fe_convert SUMMARY --out OUT/MODEL/car --park 1 --visual OUT/MODEL/visual`
  (the car folder with its paint bound; a failed band rule or hard lint failure is a
  non-zero exit, reported in the table, the folder still written);
- `check`: `fe_bind_check OUT/MODEL/car --crash --json OUT/MODEL/check.json` (the paint at
  rest and in the 56 km/h wall, S11 on the CPU reference; how far paint and nodes go into
  the wall);
- `s11`: `crash_ref S11 --set car=local:... --runs 4 --json` to `OUT/MODEL/s11.json`, then the
  same four runs a step at a time (`energy_probe S11 ... --run K --ledger --json`) to
  `OUT/MODEL/probeK.json`: the 4 ms samples can hide a single step's rise (rulebook 12.ae);
- `layers` (after `s11`): the same four runs under velocity contact to `OUT/MODEL/vel/`, then
  `fe_layers`: whether the energy created belongs to the contact position step or not;
- `s11test` (models with an NHTSA row): S11 again at the tests' mass, `fe_crash_audit S11
  --ballast KG --run K` (K = 0, 1) to `OUT/MODEL/s11_test_rK.json`, KG the test mass less the
  car's. The crash suite has no occupant or ballast mechanism (`crash_reference`,
  `crash_templates.rs`: every template runs its design's own mass), so the lab's `--ballast`
  is used: the mass spread over the cabin's floor nodes in proportion (not on the dummies'
  seats and the instruments' boot as the tests place them; stated).

`table` reads what the steps wrote: per model the rules passed and failed (and which), hard
lint failures, park drift, the paint's rest error, its worst stretch and depth into the wall
at 60 ms, and S11's crush, time of maximum crush and restitution (median of the runs), with
the 2012 Camry's NHTSA values beside the Camry (tests 8545 and 7520:
`engine/docs/crash-reference/nhtsa/`).

MODEL names and their summary folders are in `MODELS` (relative to `out/fe-import/`, where
`fe_model.py` wrote them). Everything read and written is under the gitignored `engine/out/`:
the FE models state no licence, so nothing derived from them is committed. The examples are
built first: `cargo build --release -p engine-softbody-lab --example fe_convert --example energy_probe --example fe_layers --example
fe_bind_check --example crash_ref --example fe_crash_audit`.
"""
import json
import os
import subprocess
import sys

ROOT = "out/fe-import"
OUT = os.environ.get("FE_ACCEPT_OUT") or ROOT + "/accept"
# the examples where cargo put them (CARGO_TARGET_DIR when set)
BIN = os.environ.get("FE_BIN") or os.path.join(os.environ.get("CARGO_TARGET_DIR", "target"), "release", "examples")
MODELS = {
    "camry": "camry-2012-ccsa",
    "yaris": "yaris-2010-ccsa/2010-toyota-yaris-detailed-v2j",
    "taurus": "taurus-2001-ncac",
    "rogue": "rogue-2020-ccsa",
    "silverado": "silverado-2007-ccsa/2007-chevrolet-silverado-detailed-v3e",
}
# The real 2012 Camry in the 56 km/h full-width wall (NHTSA 8545, 7520), at the tests' mass
# (1,662-1,664 kg: the car, two dummies, instruments, fluids).
NHTSA = {"camry": {"crush": "0.66-0.69", "t_max": "71-76", "restitution": "0.06-0.10", "test_kg": 1663.0}}
# Paint may lead the collision surface into the wall by this much (m; the owner's guard).
PAINT_GUARD = 0.07


def run(cmd, log, env=None):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    print("%s: exit %d (%s)" % (" ".join(cmd[:2]), r.returncode, log))
    return r.returncode


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def pc_of(m):
    c = load(f"{OUT}/{m}/car/coarse.json")
    return None if c is None else f"{c['name']}/{c['name']}.pc"


def hints(m):
    """`--hints FILE` when the model has a hints file (`models/<summary id>.json`): its class
    overrides and any waiver with a stated physical reason (rulebook section 12)."""
    sid = MODELS[m].split("/")[0]
    h = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", sid + ".json")
    # the same folder holds the summary's mass hints (fe_model.py); only a file with the
    # converter's keys is passed
    return ["--hints", h] if os.path.exists(h) and ({"class", "waive"} & set(load(h) or {})) else []


def step(what, m):
    src, d = f"{ROOT}/{MODELS[m]}", f"{OUT}/{m}"
    if what == "reduce":
        return run([f"{BIN}/fe_convert", src, "--out", f"{d}/car", "--coarse-only"] + hints(m), f"{d}/reduce.log")
    if what == "visual":
        return run([sys.executable, "-I", "tools/fe-import/fe_visual.py", src, f"{d}/visual", "--groups", f"{d}/car/reduce_report.json", "--name", m], f"{d}/visual.log")
    if what == "convert":
        return run([f"{BIN}/fe_convert", src, "--out", f"{d}/car", "--park", "1", "--visual", f"{d}/visual"] + hints(m), f"{d}/convert.log")
    if what == "check":
        return run([f"{BIN}/fe_bind_check", f"{d}/car", "--crash", "--json", f"{d}/check.json"], f"{d}/check.log")
    if what == "s11":
        env = dict(os.environ, RUBBLE_LOCAL_MODS=os.path.abspath(d))
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/s11.json", "w") as o, open(f"{d}/s11.err", "w") as e:
            r = subprocess.run([f"{BIN}/crash_ref", "S11", "--set", f"car=local:car/{pc_of(m)}", "--runs", "4", "--json"], stdout=o, stderr=e, stdin=subprocess.DEVNULL, env=env)
        print(f"crash_ref S11 {m}: exit {r.returncode}")
        # the same four runs a step at a time (energy_probe): the 4 ms samples above can hide a
        # single step's rise (rulebook 12.ae); reported, not a pass criterion of the crash suite
        rc = r.returncode
        for k in range(4):
            rc |= run([f"{BIN}/energy_probe", "S11", "--set", f"car=local:car/{pc_of(m)}", "--run", str(k), "--ledger", "--quiet", "--top", "3", "--coarse", f"{d}/car/coarse.json", "--json", f"{d}/probe{k}.json"], f"{d}/probe{k}.log", env)
        return rc
    if what == "layers":
        # converter or contact (rulebook 12.ak): the same four runs under velocity contact, which
        # has no position step between a car's surfaces, beside `s11`'s under the default contact
        env = dict(os.environ, RUBBLE_LOCAL_MODS=os.path.abspath(d), DAT_RESPONSE="vel")
        os.makedirs(f"{d}/vel", exist_ok=True)
        rc = 0
        for k in range(4):
            rc |= run([f"{BIN}/energy_probe", "S11", "--set", f"car=local:car/{pc_of(m)}", "--run", str(k), "--contact", "continuous", "--ledger", "--quiet", "--top", "3", "--coarse", f"{d}/car/coarse.json", "--json", f"{d}/vel/probe{k}.json"], f"{d}/vel/probe{k}.log", env)
        r = subprocess.run([f"{BIN}/fe_layers", d, f"{d}/vel"], stdin=subprocess.DEVNULL)
        return rc | r.returncode
    if what == "s11test":
        if m not in NHTSA:
            return 0
        c = load(f"{d}/car/coarse.json")
        kg = sum(n["mass"] for n in c["nodes"]) + sum(w["mass"] for w in c.get("wheels", []))
        ballast = "%.1f" % max(0.0, NHTSA[m]["test_kg"] - kg)
        env = dict(os.environ, RUBBLE_LOCAL_MODS=os.path.abspath(d))
        rc = 0
        for k in range(2):
            rc |= run([f"{BIN}/fe_crash_audit", "S11", "--set", f"car=local:car/{pc_of(m)}", "--coarse", f"{d}/car/coarse.json", "--run", str(k), "--ballast", ballast, "--json", f"{d}/s11_test_r{k}.json"], f"{d}/s11_test_r{k}.log", env)
        return rc
    sys.exit("unknown step " + what)


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def row(m):
    d = f"{OUT}/{m}"
    out = {"model": m}
    rep = load(f"{d}/car/reduce_report.json")
    if rep:
        rules = rep.get("rules", [])
        # a rule the model's hints waive with a stated reason (`rule_gate`) is reported apart
        waived = {(w[0], w[1]) for w in rep.get("waived", [])}
        out["waived_ids"] = sorted({w[0] for w in rep.get("waived", [])})
        fails = [r for r in rules if r.get("pass") is False and (r["id"], r["quantity"]) not in waived]
        out["rules"] = "%d/%d" % (sum(1 for r in rules if r.get("pass") is True), sum(1 for r in rules if r.get("pass") is not None))
        out["failed"] = len(fails)
        out["failed_ids"] = sorted({r["id"] for r in fails})
        lint = rep.get("lint") or {}
        out["hard_lint"] = len(lint.get("hard_failures", [])) if lint else None
    log = ""
    try:
        log = open(f"{d}/convert.log").read()
    except OSError:
        pass
    for line in log.splitlines():
        if line.startswith("parked"):
            out["park"] = line.split("worst drift")[1].split("mm")[0].strip() + " mm"
    chk = load(f"{d}/check.json")
    if chk:
        out["rest_mm"] = 1e3 * chk["rest"]["rest_max_m"]
        out["unbound"] = chk["rest"]["unbound"]
        for s in chk.get("stretch", []):
            lab = s.get("label", "")
            if "paint_m" in s and "60" in lab:
                out["paint_in_wall_m"], out["node_in_wall_m"] = s["paint_m"], s["node_m"]
            elif "paint_max" in s and "60" in lab:
                out["stretch_60"] = s["paint_max"]
    runs = []
    try:
        runs = [json.loads(x) for x in open(f"{d}/s11.json") if x.strip().startswith("{")]
    except OSError:
        pass
    if runs:
        g = lambda k: median([r["metrics"].get(k, float("nan")) for r in runs])
        out.update(crush=g("car.crush_peak"), t_max=g("car.com.stop_ms"), restitution=g("car.com.restitution"), energy_j=g("all.energy_gain_j"), cabin_bent=g("car.zone.cabin.bent_frac"))
    # energy a step at a time (energy_probe, rulebook 12.ae): the synchronised energy's largest
    # rise over the runs (nodes, beams and the wheels as the drive pass holds them; the one that
    # says energy was created), its worst single step, and the crash metric's own sum per step
    probes = [p for p in (load(f"{d}/probe{k}.json") for k in range(4)) if p]
    if probes:
        out["energy_step_j"] = max(p.get("sync_step_j", float("nan")) for p in probes)
        out["energy_worst_step_j"] = max(p.get("sync_worst_step_j", float("nan")) for p in probes)
        out["metric_step_j"] = max(p.get("metric_step_j", float("nan")) for p in probes)
    # at the tests' mass (fe_crash_audit's runs, crash_ref's definitions: fe_audit_report.row)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fe_audit_report
    test = [fe_audit_report.row(a) for a in (load(f"{d}/s11_test_r{k}.json") for k in range(2)) if a]
    if test:
        out["test"] = {"mass": median([t["mass"] for t in test]), "crush": median([t["ref_crush_m"] for t in test]), "t_max": median([t["t_max_ms"] for t in test]), "restitution": median([t["restitution"] for t in test])}
    return out


def fmt(v, f="%.2f"):
    return "-" if v is None else (f % v if isinstance(v, float) else str(v))


def table(models):
    rows = [row(m) for m in models]
    cols = [("model", "%s"), ("rules", "%s"), ("failed", "%s"), ("hard_lint", "%s"), ("park", "%s"), ("rest_mm", "%.4f"), ("stretch_60", "%.2f"), ("paint_in_wall_m", "%.3f"), ("crush", "%.2f"), ("t_max", "%.0f"), ("restitution", "%.2f"), ("energy_j", "%.0f"), ("energy_step_j", "%.1f"), ("energy_worst_step_j", "%.1f"), ("metric_step_j", "%.1f"), ("cabin_bent", "%.2f")]
    print("| " + " | ".join(c for c, _ in cols) + " |")
    print("|" + "---|" * len(cols))
    ok = True
    for r in rows:
        print("| " + " | ".join(fmt(r.get(c), f) for c, f in cols) + " |")
        if r["model"] in NHTSA:
            n = NHTSA[r["model"]]
            if r.get("test"):
                t = r["test"]
                print(f"| {r['model']} at the tests' {t['mass']:.0f} kg (compared with NHTSA) |" + " |" * 7 + f" {t['crush']:.2f} | {t['t_max']:.0f} | {t['restitution']:.2f} | | | | | |")
            print(f"| NHTSA 8545, 7520 ({n['test_kg']:.0f} kg) |" + " |" * 7 + f" {n['crush']} | {n['t_max']} | {n['restitution']} | | | | | |")
        good = r.get("failed") == 0 and r.get("hard_lint") == 0 and r.get("unbound") == 0 and r.get("paint_in_wall_m", 1.0) <= PAINT_GUARD and r.get("energy_j", 1.0) <= 0.0
        ok &= good
    for r in rows:
        if r.get("failed_ids"):
            print(f"{r['model']}: failed rules {' '.join(r['failed_ids'])}")
        if r.get("waived_ids"):
            print(f"{r['model']}: waived with a stated reason (its hints file) {' '.join(r['waived_ids'])}")
    print("S11: the model's row is crash_ref at its own mass (as converted); NHTSA is compared with the row at the tests' mass (fe_crash_audit --ballast, crush at the reference location)")
    print("energy: energy_j is the crash report's (the 4 ms samples, median of the runs); energy_step_j and energy_worst_step_j are energy_probe's synchronised energy a step at a time (largest over the runs: its running gain and its worst single step; nodes, beams and the wheels as the drive pass holds them), metric_step_j the crash metric's own sum a step at a time (it also counts an anti-roll bar on a hanging wheel); reported rows (rulebook 12.ae)")
    print("ACCEPT" if ok else "NOT YET: every model needs 0 failed rules, 0 hard lint failures, no unbound paint, paint at most %.0f mm into the wall, no energy created" % (1e3 * PAINT_GUARD))
    return 0 if ok else 1


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "table":
        sys.exit(table(a[1:] or list(MODELS)))
    sys.exit(max(step(a[0], m) for m in (a[1:] or list(MODELS))))


if __name__ == "__main__":
    main()
