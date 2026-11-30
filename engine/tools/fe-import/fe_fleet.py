#!/usr/bin/env python3
"""Run fe_model.py on every downloaded model and tabulate what came out.

    python3 -I engine/tools/fe-import/fe_fleet.py ROOT --out OUT_DIR [--jobs 6] [--only ID ...] [--extra NAME=DECK ...]

ROOT is the folder of models (`<id>/model/...`, as fetch_models.py writes). The run decks are
fe_census.py's (every `combine.*`, else the largest deck), except where that deck is itself
included by a smaller deck of the same model: then the decks nothing includes (the real run
decks) are used. Each deck's hints are engine/tools/fe-import/models/<id>.json when present.
Every run writes OUT_DIR/<id>[/<deck folder>]/ and has a 280 s limit. Writes OUT_DIR/fleet.json
and OUT_DIR/fleet.md. Standard library only; the decks are only read.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fe_census import DECK_EXT, run_decks  # noqa: E402


def roots(model_dir):
    """Small decks that *INCLUDE others and that no other deck of the model includes."""
    small, included = [], set()
    for d, _, fs in os.walk(model_dir):
        for f in fs:
            p = os.path.join(d, f)
            if not f.lower().endswith(DECK_EXT) or os.path.getsize(p) > 4e6:
                continue
            inc, nxt = False, False
            with open(p, "r", encoding="latin-1") as fh:
                for line in fh:
                    if line.startswith("*"):
                        nxt = line.upper().startswith("*INCLUDE")
                        inc = inc or nxt
                    elif nxt and not line.startswith("$"):
                        s = line.strip().replace("\\", "/")
                        if re.search(r"[A-Za-z_]", s) and re.search(r"\.[A-Za-z]+$", s):
                            included.add(os.path.basename(s).lower())
            if inc:
                small.append(p)
    return sorted(p for p in small if os.path.basename(p).lower() not in included), included


def decks_of(model_dir):
    decks = run_decks(model_dir)
    rs, included = roots(model_dir)
    out = []
    for p in decks:
        if os.path.basename(p).lower() in included and rs:
            out += [r for r in rs if r not in out]
        elif p not in out:
            out.append(p)
    return out


def deck_labels(md, decks):
    """Short distinct labels: each deck's path below the model folder, without the folders all
    share, repeated folder names, or a file name that only says combine."""
    rel = {p: os.path.relpath(p, md).split(os.sep) for p in decks}
    common = 0
    while all(len(r) > common + 1 for r in rel.values()) and len({r[common] for r in rel.values()}) == 1:
        common += 1
    out = {}
    for p, r in rel.items():
        parts = [c for k, c in enumerate(r[common:]) if k == 0 or c != r[common:][k - 1]]
        if parts and parts[-1].lower().startswith("combine") and len(parts) > 1:
            parts = parts[:-1]
        out[p] = "/".join(parts)
    return out


def one(job):
    name, deck, out, hints = job
    t0 = time.time()
    cmd = [sys.executable, "-I", os.path.join(HERE, "fe_model.py"), deck, out, "--name", name]
    if hints:
        cmd += ["--hints", hints]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=280, stdin=subprocess.DEVNULL)
        err = None if r.returncode == 0 else (r.stderr.strip().splitlines() or ["exit %d" % r.returncode])[-1]
    except subprocess.TimeoutExpired:
        err = "timed out after 280 s"
    row = dict(name=name, deck=deck, hints=hints and os.path.basename(hints), seconds=round(time.time() - t0, 1), error=err)
    if err is None:
        m = json.load(open(os.path.join(out, "model.json")))
        kinds = {}
        for j in m["joins"]:
            kinds[j["kind"]] = kinds.get(j["kind"], 0) + j["count"]
        ex = {}
        for p in m["parts"]:
            if p["excluded"]:
                ex[p["excluded"]] = ex.get(p["excluded"], 0) + 1
        ax = m["source"]["axes"]
        row.update(mass_kg=m["mass"]["total_kg"], wheelbase_m=m["wheelbase_m"], cg_m=m["mass"]["cg_m"],
                   length_m=m["length_m"], width_m=m["width_m"], height_m=m["height_m"],
                   inertia=m["mass"]["inertia_kgm2"], excluded_kg=m["mass"]["excluded_by_reason_kg"],
                   up="hint" if "up: hint" in ax else "detected", forward="hint" if "forward: hint" in ax else "detected",
                   axles="hint" if m["axles"][0]["how"].startswith("hint") else "detected",
                   joins=kinds, join_pairs=len(m["joins"]), parts=len(m["parts"]), parts_excluded=ex,
                   axes=ax.split(";")[0], forward_how=ax.split("forward: ")[1].split(";")[0])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--extra", nargs="*", default=[], help="NAME=DECK runs added to the fleet")
    a = ap.parse_args()
    jobs = []
    for mid in sorted(os.listdir(a.root)):
        md = os.path.join(a.root, mid, "model")
        if not os.path.isdir(md) or (a.only and mid not in a.only):
            continue
        decks = decks_of(md)
        hints = os.path.join(HERE, "models", mid + ".json")
        labels = deck_labels(md, decks)
        for p in decks:
            name = mid if len(decks) == 1 else "%s: %s" % (mid, labels[p])
            out = os.path.join(a.out, mid) if len(decks) == 1 else os.path.join(a.out, mid, re.sub(r"[^\w.-]+", "_", labels[p]))
            jobs.append((name, p, out, hints if os.path.exists(hints) else None))
    for e in a.extra:
        name, deck = e.split("=", 1)
        hints = os.path.join(HERE, "models", name + ".json")
        jobs.append((name, deck, os.path.join(a.out, name), hints if os.path.exists(hints) else None))
    rows = []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for row in ex.map(one, jobs):
            print("%s: %s (%.1f s)" % (row["name"], row["error"] or "%.1f kg" % row["mass_kg"], row["seconds"]), flush=True)
            rows.append(row)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "fleet.json"), "w"), indent=1)
    md = ["| Model | Mass (kg) | Wheelbase (m) | CG behind front axle / height / lateral (m) | Up / forward / axles | "
          "Joins by kind (count) | Parts excluded | Time (s) | Failure |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["error"]:
            md.append("| %s | | | | | | | %.0f | %s |" % (r["name"], r["seconds"], r["error"].replace("|", "/")))
            continue
        j = ", ".join("%s %d" % (k, v) for k, v in sorted(r["joins"].items()))
        ex = ", ".join("%d %s" % (v, k) for k, v in sorted(r["parts_excluded"].items())) or "none"
        md.append("| %s | %.1f | %.3f | %.3f / %.3f / %+.3f | %s / %s / %s | %s | %s | %.0f | |" % (
            r["name"], r["mass_kg"], r["wheelbase_m"], -r["cg_m"][2], r["cg_m"][1], r["cg_m"][0], r["up"], r["forward"],
            r["axles"], j, ex, r["seconds"]))
    open(os.path.join(a.out, "fleet.md"), "w").write("\n".join(md) + "\n")
    print("wrote", os.path.join(a.out, "fleet.md"))


if __name__ == "__main__":
    main()
