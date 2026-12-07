#!/usr/bin/env python3
"""Make a kit design from a reference car by a recipe: every step that fits a twin, in one run.

    python3 -I tools/vehicle-kit/twin_recipe.py RECIPE.json REF_SUMMARY OUT_DIR \
        [--ref-coarse COARSE.json] [--groups GROUPS.json] [--freeze DESIGN.json] [--check DIR]

A twin's design (`engine-vehiclegen/data/kit_<name>.json`: its parameters with its fit and lumps
inline) is made from its reference by tools alone; the recipe records which tools ran with which
switches, so a design can be made again, and the next reference fitted the same way:

1. the reference reduced once (`fe_convert --coarse-only --groups`): its node layout
   (`coarse.json`) and its reduction groups (skipped when --ref-coarse and --groups are given);
2. the base fit (`fit.py`, all parts) and each part fit (`fit.py --part ...`), in parallel, each
   with its own switches (`env`) and arguments (`args`);
3. the part fits merged into the base in order: a part fit replaces every base part of the
   catalog parts it holds (`fit0.json`);
4. the lumps (`fit_lumps.py REF OUT GROUPS`, with the recipe's `lumps.env`);
5. the reference's body nodes declared on the fitted parts (`gen_summary kit_fit` of the fit so
   far, then `fit_points.py` against the reference's coarse car): `fit.json`;
6. the design: the recipe's `params` with the fit and lumps inline (`design.json`, compact).
   `--freeze PATH` writes it there too (the committed design file).

RECIPE.json:

    {"env": {"HOOD_STOPS": "1"},
     "base": {"env": {"FIT_MIRROR": "1"}, "args": []},
     "parts": [{"env": {"STRUT_TOP": "1"}, "args": ["--part", "rear_wheel_house"]}, ...],
     "lumps": {"env": {"LUMP_SPLIT": "alone"}},
     "points": {"env": {"KIT_BODY_HOST": "1"}, "args": []},
     "params": {"cover_places": true, ...}}

`env` (optional) is given to every step (`{groups}` in a value is the reference's reduction
groups' path, e.g. `"SEAT_BODY_GROUPS": "{groups}"`) (the classifier's switches, `part_classify.py`, are
read by the fit, the lumps and the points alike); a step's own `env` adds to it. `fit_env`
(optional) is given to the base and every part fit only: switches that change the fit's
drawing and not its physics (`FIT_DRAW_CELL=0.008`, each outer panel's 8 mm drawn grid), so
the reference's step is not made again. The recipe holds switches and part names only (no reference data), so it can be committed
(`tools/vehicle-kit/recipes/`); the reference, its reduction and every output stay local.
`--check DIR` compares `fit0.json`, `fit.json` and the lumps with those of an earlier build in
DIR (named the same) and prints SAME or DIFF for each. Each step's output is kept in OUT_DIR
and reused when its inputs (command, switches, input files) have not changed. Needs `fe_convert`
and `gen_summary` built (`CARGO_TARGET_DIR`, as `car.sh`). Standard library only.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(os.path.dirname(HERE))
EXAMPLES = os.path.join(os.environ.get("CARGO_TARGET_DIR") or os.path.join(ENGINE, "target"), "release", "examples")
LIMIT_S = 600  # each step's time limit
# the fitting tools' own modules: a change to any of them makes every fitting step run again
TOOLS = [os.path.join(HERE, n) for n in ("fit.py", "fit_lumps.py", "fit_points.py", "fit_layout.py", "part_classify.py", "kit_geom.py")]


def run(name, cmd, env, out, inputs, log_dir, gate_ok=False):
    """Run one step unless its output exists for the same command, switches and inputs.

    gate_ok: a failed exit with the output written is accepted (the reference's reduction fails
    the rulebook gate on the reference's own faults after writing its node layout and groups)."""
    key = hashlib.sha256(json.dumps([cmd, sorted(env.items())]).encode())
    for p in list(inputs) + [t for t in TOOLS if os.path.exists(t)]:
        key.update(open(p, "rb").read())
    stamp = os.path.join(log_dir, name + ".key")
    if os.path.exists(out) and os.path.exists(stamp) and open(stamp).read() == key.hexdigest():
        return f"{name}: kept"
    log = os.path.join(log_dir, name + ".log")
    with open(log, "w") as f:
        r = subprocess.run(cmd, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, cwd=ENGINE, timeout=LIMIT_S)
    if not os.path.exists(out) or (r.returncode != 0 and not gate_ok):
        sys.exit(f"{name} failed (exit {r.returncode}): see {log}")
    if r.returncode != 0:
        print(f"{name}: exit {r.returncode} with its output written (the reference's gate: see {log})")
    open(stamp, "w").write(key.hexdigest())
    return f"{name}: made"


def reference(ref, out, a):
    """The reference's coarse car and reduction groups, given or made once."""
    if a.get("--ref-coarse") and a.get("--groups"):
        return a["--ref-coarse"], a["--groups"]
    car, groups = os.path.join(out, "ref_car"), os.path.join(out, "ref_groups.json")
    env = {"FE_SKIN_FIT": "1", "FE_BODY_SKIN_EXTRA": "0"}
    cmd = [os.path.join(EXAMPLES, "fe_convert"), ref, "--out", car, "--coarse-only", "--groups", groups]
    print(run("ref", cmd, env, groups, [os.path.join(ref, "model.json")], out, gate_ok=True))
    return os.path.join(car, "coarse.json"), groups


GROUPS = {"path": ""}  # the reference's reduction groups, once known: `{groups}` in a switch's value


def env_of(recipe, step):
    env = {**recipe.get("env", {}), **step.get("env", {})}
    return {k: v.replace("{groups}", GROUPS["path"]) for k, v in env.items()}


def fits(recipe, ref, out):
    """The base fit and the part fits, in parallel."""
    fit = os.path.join(HERE, "fit.py")
    steps = [("base", recipe.get("base", {}))] + [(f"part{i}", s) for i, s in enumerate(recipe.get("parts", []))]
    jobs = {}
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for name, s in steps:
            dst = os.path.join(out, name + ".json")
            cmd = [sys.executable, "-I", fit, ref, dst] + list(s.get("args", []))
            env = {**env_of(recipe, s), **recipe.get("fit_env", {})}
            jobs[name] = pool.submit(run, name, cmd, env, dst, [os.path.join(ref, "model.json"), fit], out)
        for name, _ in steps:
            print(jobs[name].result())
    return [os.path.join(out, n + ".json") for n, _ in steps]


def merge(paths, dst):
    """Each part fit replaces every base part of the catalog parts it holds, in order."""
    f = json.load(open(paths[0]))
    for p in paths[1:]:
        q = json.load(open(p))["parts"]
        cats = {v["catalog"] for v in q.values()}
        f["parts"] = {k: v for k, v in f["parts"].items() if v.get("catalog") not in cats}
        f["parts"].update(q)
    json.dump(f, open(dst, "w"))


def lumps(recipe, ref, groups, out):
    dst = os.path.join(out, "lumps.json")
    tool = os.path.join(HERE, "fit_lumps.py")
    cmd = [sys.executable, "-I", tool, ref, dst, groups]
    print(run("lumps", cmd, env_of(recipe, recipe.get("lumps", {})), dst, [os.path.join(ref, "model.json"), groups, tool], out))
    # `lumps.set`: keys set in the lumps file (`covers_skip_far`: a cover place the body does
    # not reach is left out and reported, not refused)
    extra = recipe.get("lumps", {}).get("set")
    if extra:
        doc = json.load(open(dst))
        if any(doc.get(k) != v for k, v in extra.items()):
            doc.update(extra)
            json.dump(doc, open(dst, "w"))
    return dst


def points(recipe, fit0, lumps_path, coarse, out):
    """The reference's body nodes declared on the fitted parts, through a kit build of the fit."""
    params = dict(recipe.get("params", {}), fit=os.path.abspath(fit0), lumps=os.path.abspath(lumps_path))
    p0 = os.path.join(out, "points_params.json")
    json.dump(params, open(p0, "w"))
    s = recipe.get("points", {})
    summary = os.path.join(out, "points_summary")
    cmd = [os.path.join(EXAMPLES, "gen_summary"), "kit_fit", "--params", os.path.abspath(p0), "--out", os.path.abspath(summary)]
    print(run("points_summary", cmd, env_of(recipe, s), os.path.join(summary, "model.json"), [p0, fit0, lumps_path], out))
    dst = os.path.join(out, "fit.json")
    tool = os.path.join(HERE, "fit_points.py")
    cmd = [sys.executable, "-I", tool, summary, fit0, coarse, dst] + list(s.get("args", []))
    print(run("points", cmd, env_of(recipe, {}), dst, [os.path.join(summary, "model.json"), fit0, coarse, tool], out))
    return dst


def check(out, other):
    for n in ("fit0.json", "fit.json", "lumps.json"):
        a, b = os.path.join(out, n), os.path.join(other, n)
        same = os.path.exists(b) and json.load(open(a)) == json.load(open(b))
        print(f"  {n:10} {'SAME' if same else 'DIFF'} against {b}")


# The committed design is split so that no file passes CI's 5 MB limit for raw blobs: the
# design without its drawn grids (`draw_grid`, drawing only, most of the bytes), and the grids
# in side files `<name>_draw<k>.json` of at most DRAW_FILE_MAX bytes each, a map from the JSON
# pointer of the object that held the grid to the grid. `kit/wholes.rs` puts them back.
DRAW_FILE_MAX = 4_000_000


def freeze(design, path):
    design = json.loads(json.dumps(design))
    grids = []

    def walk(x, ptr):
        if isinstance(x, dict):
            if "draw_grid" in x:
                grids.append((ptr, x.pop("draw_grid")))
            for k, v in x.items():
                walk(v, f"{ptr}/{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{ptr}/{i}")
    walk(design, "")
    open(path, "w").write(json.dumps(design, separators=(",", ":")))
    files, cur, size = [], {}, 0
    for ptr, g in grids:
        n = len(json.dumps({ptr: g}, separators=(",", ":")))
        if cur and size + n > DRAW_FILE_MAX:
            files.append(cur)
            cur, size = {}, 0
        cur[ptr], size = g, size + n
    if cur:
        files.append(cur)
    stem = path[:-len(".json")] if path.endswith(".json") else path
    for k, f in enumerate(files, 1):
        open(f"{stem}_draw{k}.json", "w").write(json.dumps(f, separators=(",", ":")))
    print(f"frozen: {path} and {len(files)} drawn-grid files ({len(grids)} grids)")


def main():
    a = sys.argv[1:]
    opts = {}
    for k in ("--ref-coarse", "--groups", "--freeze", "--check"):
        if k in a:
            i = a.index(k)
            opts[k] = a[i + 1]
            del a[i:i + 2]
    if len(a) != 3:
        sys.exit(__doc__)
    recipe, ref, out = json.load(open(a[0])), os.path.abspath(a[1]), os.path.abspath(a[2])
    os.makedirs(out, exist_ok=True)
    coarse, groups = reference(ref, out, opts)
    GROUPS["path"] = os.path.abspath(groups)
    fit0 = os.path.join(out, "fit0.json")
    merge(fits(recipe, ref, out), fit0)
    lp = lumps(recipe, ref, groups, out)
    fit = points(recipe, fit0, lp, coarse, out)
    design = dict(fit=json.load(open(fit)), lumps=json.load(open(lp)), **recipe.get("params", {}))
    text = json.dumps(design, separators=(",", ":"))
    open(os.path.join(out, "design.json"), "w").write(text)
    if opts.get("--freeze"):
        freeze(design, opts["--freeze"])
    print(f"design: {len(design['fit']['parts'])} fitted parts, {len(text) / 1e6:.1f} MB -> {out}/design.json"
          + (f" and {opts['--freeze']}" if opts.get("--freeze") else ""))
    if opts.get("--check"):
        check(out, opts["--check"])


if __name__ == "__main__":
    main()
