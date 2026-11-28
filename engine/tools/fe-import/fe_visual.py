#!/usr/bin/env python3
"""A finite-element car's neutral summary to a render mesh (GLB) ready for binding.

    python3 -I engine/tools/fe-import/fe_visual.py SUMMARY_DIR OUT_DIR
        [--groups REDUCE_REPORT.json] [--tris 300000] [--paint r,g,b] [--stills] [--name NAME]

Writes OUT_DIR/<name>.glb, OUT_DIR/visual.json (per mesh: physics part, look, material,
rigid, FE parts, triangles, surface distances; per FE part: class, look, visible shares,
reason), OUT_DIR/groups.json (FE part -> physics part, and how) and with --stills PNG stills
in OUT_DIR/stills/. Standard library here; the geometry runs in Blender
(blender_fe_visual.py). Method and results: engine/docs/fe-import.md "The visual mesh".
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fe_visual_classify as fc  # noqa: E402
import fe_visual_groups as fg  # noqa: E402

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def run_blender(script, *args, log=None):
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
           "-P", os.path.join(HERE, script), "--"] + list(args)
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if r.returncode != 0 or "Traceback" in open(log).read():
        raise SystemExit("%s failed (exit %d), see %s" % (script, r.returncode, log))


def build_job(summary, out, groups_path, tris, paint, name):
    model = json.load(open(os.path.join(summary, "model.json")))
    mclass = {p["id"]: fc.material_class(p, model) for p in model["parts"]}
    fc.resolve_interlayers(model["parts"], mclass)
    if groups_path:
        groups = fg.from_report(json.load(open(groups_path)), model)
        how = {"source": os.path.abspath(groups_path)}
    else:
        groups, why = fg.default_groups(model, mclass)
        how = {"source": "default (welded components named by position)", "why": why}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "groups.json"), "w") as f:
        json.dump({"how": how, "groups": {str(k): v for k, v in sorted(groups.items())}}, f, indent=1)
    job = {"summary": os.path.abspath(summary), "out": os.path.abspath(out),
           "name": name or model.get("name") or "fe_car", "budget": tris, "paint": paint,
           "groups": {str(k): v for k, v in groups.items()},
           "mclass": {str(k): list(v) for k, v in mclass.items()}}
    path = os.path.join(out, "job.json")
    with open(path, "w") as f:
        json.dump(job, f)
    return path, job


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary")
    ap.add_argument("out")
    ap.add_argument("--groups")
    ap.add_argument("--tris", type=int, default=300000)
    ap.add_argument("--paint", default="0.05,0.12,0.30")
    ap.add_argument("--name")
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args(argv)
    paint = [float(x) for x in a.paint.split(",")]
    t0 = time.time()
    job_path, job = build_job(a.summary, a.out, a.groups, a.tris, paint, a.name)
    run_blender("blender_fe_visual.py", job_path, log=os.path.join(a.out, "blender.log"))
    rep = json.load(open(os.path.join(a.out, "visual.json")))
    t1 = time.time()
    if a.stills:
        glb = os.path.join(a.out, rep["glb"])
        run_blender("blender_fe_visual_stills.py", glb, os.path.join(a.out, "visual.json"),
                    os.path.join(a.out, "stills"), log=os.path.join(a.out, "stills.log"))
    tr = rep["triangles"]
    print("%s: %d summary triangles -> %d (budget %d, %d edge walls), %d meshes in %d groups; "
          "mesh %.0f s%s" % (job["name"], tr["summary"], tr["final"], tr["budget"], tr["edge_walls"],
                             len(rep["meshes"]), len(rep["groups"]), t1 - t0,
                             ", stills %.0f s" % (time.time() - t1) if a.stills else ""))
    paint_p99 = [m["surface"]["reduced_to_fe"]["p99_mm"] for m in rep["meshes"] if m["look"] == "paint"]
    if paint_p99:
        print("exterior paint surface distance p99 (worst mesh): %.2f mm" % max(paint_p99))
    return rep


if __name__ == "__main__":
    main()
