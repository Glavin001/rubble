#!/usr/bin/env python3
"""Query profile mode's outputs (PROFILE=1 on `tools/scenario-matrix/run.sh --cuda`;
README "Profile mode"). Standard library only: runs on the Mac without Nsight installed.

    profile_query.py list [TAG_DIR]               the runs and rows under out/modal-profile/
    profile_query.py show ROW_DIR                 kernels.md and hot-lines.md
    profile_query.py sql ROW_DIR "SELECT ..."     SQL against the Nsight Systems export
                                                  (timeline.sqlite; tables below)
    profile_query.py kernels ROW_DIR [REGEX]      every kernel in the whole trace: launches,
                                                  total / mean / max µs (all frames, both halves)
    profile_query.py frames ROW_DIR               the frames (kernels between the restores)
                                                  with span, busy and idle µs
    profile_query.py metric ROW_DIR METRIC_REGEX [--kernel REGEX] [--launches]
                                                  Nsight Compute metrics from ncu-raw.csv
                                                  (every metric of every launch of the frame):
                                                  time-weighted per kernel, or each launch
    profile_query.py rules ROW_DIR [REGEX]        the rule results (ncu-rules.csv), with the
                                                  estimated speedups, for kernels matching REGEX
    profile_query.py viz TAG_DIR                  TAG_DIR/report.html again (profile_viz.py: the
                                                  charts of every row; finish writes it too)
    profile_query.py finish TAG_DIR               (gpu_run.sh runs it) the hot lines' source
                                                  text from this tree; prints paths and tables

ROW_DIR is out/modal-profile/TAG/ROW (or a path to its timeline.sqlite). Useful tables in
timeline.sqlite: CUPTI_ACTIVITY_KIND_KERNEL (start, end ns; shortName -> StringIds.id;
gridX.., blockX.., registersPerThread, staticSharedMemory), CUPTI_ACTIVITY_KIND_MEMCPY
(copyKind 1 HtoD, 2 DtoH, 8 DtoD; bytes), CUPTI_ACTIVITY_KIND_RUNTIME (CUDA API calls,
nameId -> StringIds), TARGET_INFO_GPU. Example:

    profile_query.py sql out/modal-profile/T/pile8 "SELECT s.value, COUNT(*), SUM(k.end-k.start)/1e3
      FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
      GROUP BY 1 ORDER BY 3 DESC LIMIT 10"

For anything ncu-raw.csv lacks (the source view, the full set of a top kernel), open
kernels.ncu-rep / hot-J.ncu-rep in Nsight Compute, or `ncu --import FILE --page details`.
"""
import csv
import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "out", "modal-profile")
SLANG_DIRS = [os.path.join(REPO, "engine", "slang"), os.path.join(REPO, "engine", "slang", "kernels"),
              os.path.join(REPO, "engine", "slang", "physics")]


def db(path):
    p = path if path.endswith(".sqlite") else os.path.join(path, "timeline.sqlite")
    if not os.path.isfile(p):
        sys.exit(f"no {p}")
    return sqlite3.connect(p)


def table(rows, head):
    rows = [[("" if v is None else (f"{v:.1f}" if isinstance(v, float) else str(v))) for v in r] for r in rows]
    w = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h)) for i, h in enumerate(head)]
    print("  ".join(str(h).ljust(w[i]) for i, h in enumerate(head)))
    for r in rows:
        print("  ".join(v.ljust(w[i]) if i == 0 else v.rjust(w[i]) for i, v in enumerate(r)))


def cmd_sql(row, q):
    c = db(row).execute(q)
    table(c.fetchall(), [d[0] for d in c.description])


def cmd_kernels(row, rx=None):
    q = ("SELECT s.value, COUNT(*), SUM(k.end - k.start) / 1e3, AVG(k.end - k.start) / 1e3, MAX(k.end - k.start) / 1e3 "
         "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName GROUP BY 1 ORDER BY 3 DESC")
    rows = [r for r in db(row).execute(q) if not rx or re.search(rx, r[0])]
    table(rows, ["kernel", "launches", "total µs", "mean µs", "max µs"])


def cmd_frames(row):
    sys.path.insert(0, os.path.join(REPO, "engine", "tools", "scenario-matrix"))
    sys.dont_write_bytecode = True
    import nsight
    p = row if row.endswith(".sqlite") else os.path.join(row, "timeline.sqlite")
    frames, copies = nsight.frames_from_sqlite(p)
    rows = []
    for i, f in enumerate(frames):
        s = nsight.frame_stats(f)
        k = sum(v["ns"] for v in s["kernels"].values())
        rows.append([i, s["launches"], s["span_ns"] / 1e3, k / 1e3, (s["span_ns"] - s["busy_ns"]) / 1e3])
    table(rows, ["frame", "launches", "span µs", "kernels µs", "idle µs"])
    print("copies: " + ", ".join(f"{k} {v[0]} ({v[1] / 1e6:.1f} MB, {v[2] / 1e3:.0f} µs)" for k, v in copies.items()))


def raw_rows(row):
    p = os.path.join(row, "ncu-raw.csv")
    if not os.path.isfile(p):
        sys.exit(f"no {p}")
    rows = list(csv.reader(open(p)))
    return rows[0], rows[1], rows[2:]


def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def cmd_metric(row, mrx, krx=None, each=False):
    head, units, data = raw_rows(row)
    col = {n: i for i, n in enumerate(head)}
    ms = [n for n in head if re.search(mrx, n)]
    if not ms:
        sys.exit(f"no metric matches {mrx!r} ({len(head)} columns; e.g. {', '.join(head[12:20])})")
    ms = ms[:12]
    kcol, tcol = col.get("Kernel Name"), col.get("gpu__time_duration.sum")
    data = [r for r in data if not krx or re.search(krx, r[kcol])]
    if each:
        table([[r[kcol].split("(")[0], r[col["ID"]]] + [r[col[m]] for m in ms] for r in data],
              ["kernel", "ID"] + [f"{m} ({units[col[m]]})" for m in ms])
        return
    agg = {}
    for r in data:
        name = r[kcol].split("(")[0]
        t = num(r[tcol]) if tcol is not None else 1.0
        a = agg.setdefault(name, {"n": 0, "w": 0.0, "v": {m: 0.0 for m in ms}, "s": {m: 0.0 for m in ms}})
        a["n"] += 1
        a["w"] += t or 0
        for m in ms:
            v = num(r[col[m]])
            if v is not None:
                a["v"][m] += v * (t or 0)
                a["s"][m] += v
    out = []
    for name, a in sorted(agg.items(), key=lambda x: -x[1]["w"]):
        # (Sums stay sums; the rest are weighted by each launch's time.)
        out.append([name, a["n"]] + [a["s"][m] if m.endswith(".sum") else (a["v"][m] / a["w"] if a["w"] else 0.0)
                                     for m in ms])
    table(out, ["kernel", "launches"] + [f"{m} ({units[col[m]]})" for m in ms])


def cmd_rules(row, rx=None):
    p = os.path.join(row, "ncu-rules.csv")
    if not os.path.isfile(p):
        sys.exit(f"no {p}")
    seen = set()
    for r in csv.DictReader(open(p)):
        if rx and not re.search(rx, r["kernel"]):
            continue
        key = (r["kernel"], r["rule"], r["text"])
        if key in seen:
            continue
        seen.add(key)
        sp = f" (est. speedup {r['speedup']} % {r['speedup_type'].lower()})" if r.get("speedup") else ""
        print(f"{r['kernel']} [{r['type']}] {r['rule']}{sp}\n    {r['text']}\n")


def source_line(f, line):
    cands = [os.path.join(d, f) for d in SLANG_DIRS] + [os.path.join(REPO, f), os.path.join(REPO, "engine", f)]
    path = next((c for c in cands if os.path.isfile(c)), None)
    if path is None and f and f != "?":
        base = os.path.basename(f)
        for root, _, files in os.walk(os.path.join(REPO, "engine", "slang")):
            if base in files:
                path = os.path.join(root, base)
                break
    if not path:
        return ""
    try:
        text = open(path, errors="replace").read().splitlines()
        return text[line - 1].strip() if 0 < line <= len(text) else ""
    except OSError:
        return ""


ROWLINE = re.compile(r"^\| `(.+):(\d+)` \|")


def annotate(path):
    lines = open(path).read().splitlines()
    if any("| source |" in l for l in lines):
        return
    out = []
    for l in lines:
        if l.startswith("| file:line |"):
            l += " source |"
        elif l.startswith("|---|---:|---:|---|"):
            l += "---|"
        else:
            m = ROWLINE.match(l)
            if m:
                src = source_line(m.group(1), int(m.group(2))).replace("|", "\\|")
                l += f" `{src[:110]}` |" if src else " |"
        out.append(l)
    open(path, "w").write("\n".join(out) + "\n")


def cmd_finish(tag_dir):
    rows = sorted(d for d in os.listdir(tag_dir) if os.path.isdir(os.path.join(tag_dir, d)))
    print(f"\nprofile mode: {tag_dir}")
    if os.path.isfile(os.path.join(tag_dir, "hardware.md")):
        print(f"  {os.path.join(tag_dir, 'hardware.md')}")
    for r in rows:
        d = os.path.join(tag_dir, r)
        if os.path.isfile(os.path.join(d, "hot-lines.md")):
            annotate(os.path.join(d, "hot-lines.md"))
        files = [f for f in ("kernels.md", "hot-lines.md", "timeline.sqlite", "kernels.ncu-rep", "hot.ncu-rep", "hot-0.ncu-rep", "hot-1.ncu-rep", "hot-2.ncu-rep")
                 if os.path.isfile(os.path.join(d, f))]
        print(f"  {d}/  {' '.join(files)}")
    for r in rows:
        p = os.path.join(tag_dir, r, "kernels.md")
        if os.path.isfile(p):
            print("\n" + open(p).read())
    # The run's report (profile_viz.py: every row's charts in one page).
    try:
        import profile_viz
        profile_viz.main([tag_dir])
    except (Exception, SystemExit) as e:  # the profile's files stand without it
        print(f"profile_query: no report.html ({e})", file=sys.stderr)


def cmd_list(root=OUT):
    for dirpath, dirs, files in os.walk(root):
        if "kernels.md" in files or "summary.json" in files:
            print(dirpath)


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    c, rest = a[0], a[1:]
    if c == "list":
        return cmd_list(*rest[:1])
    if c == "show":
        for f in ("kernels.md", "hot-lines.md"):
            p = os.path.join(rest[0], f)
            if os.path.isfile(p):
                print(open(p).read())
        return
    if c == "sql":
        return cmd_sql(rest[0], rest[1])
    if c == "kernels":
        return cmd_kernels(rest[0], rest[1] if len(rest) > 1 else None)
    if c == "frames":
        return cmd_frames(rest[0])
    if c == "metric":
        krx = rest[rest.index("--kernel") + 1] if "--kernel" in rest else None
        return cmd_metric(rest[0], rest[1], krx, "--launches" in rest)
    if c == "rules":
        return cmd_rules(rest[0], rest[1] if len(rest) > 1 else None)
    if c == "finish":
        return cmd_finish(rest[0])
    if c == "viz":
        import profile_viz
        return profile_viz.main(rest)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
