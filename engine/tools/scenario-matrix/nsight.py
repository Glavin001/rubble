"""Profile mode (PROFILE=1 on `run.sh --cuda`): one scenario-matrix row under NVIDIA's
Nsight Systems and Nsight Compute, written as files a later session (or a model) can
read and query. Runs in gpu_run.py's Nsight image, in a container of its own AFTER the
timed A/B (never inside a timed run). Called by `matrix.py --nsight`.

Per row, into OUT (the Modal Volume rubble-gpu-profiles, TAG/ROW/, downloaded to
<repo>/out/modal-profile/TAG/ROW/):

  timeline.nsys-rep, timeline.sqlite   Nsight Systems: the replay's CUDA trace
  nsys-stats_*.csv, nsys-analyze.txt   `nsys stats` summaries, `nsys analyze` findings
  kernels.ncu-rep, ncu-raw.csv         Nsight Compute: every launch of one frame, the
                                       sections below; ncu-raw.csv is every metric of
                                       every launch (`ncu --page raw --csv`)
  ncu-rules.csv                        the rule results (`--page details`), with the
                                       estimated speedups the rules give
  hot-J.ncu-rep                        the top three kernels' longest launch, `--set full`
                                       with source counters (SASS to .slang lines)
  kernels.md, hot-lines.md, hot-lines.json, summary.json   the small text artifacts
and TAG/hardware.md once per run.

Which frame. The replay restores its fixture before each frame (a burst of host-to-device
copies, one per binding). The kernels between two bursts are one frame. A switch A/B
(`--ab-switch S --ab-frames 1`, AB_ROUNDS=1) has four: on (untimed, timed), off (untimed,
timed); `--run` (the two-build head) has two. Nsight Systems' numbers are the profiled
side's timed frame; Nsight Compute profiles that side's untimed frame (the same launches
from the same state: the first is where modules load), selected by launch index.
"""
import csv
import glob
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time

NCU_SECTIONS = ["SpeedOfLight", "Occupancy", "LaunchStats", "WarpStateStats",
                "ComputeWorkloadAnalysis", "MemoryWorkloadAnalysis", "SchedulerStats"]
NSYS_REPORTS = ["cuda_gpu_kern_sum", "cuda_api_sum", "cuda_gpu_mem_time_sum"]
NSYS_RULES = ["cuda_api_sync", "cuda_memcpy_sync", "cuda_memset_sync", "cuda_memcpy_async",
              "gpu_gaps", "gpu_time_util"]
# A restore is one host-to-device copy per binding (11) with no kernel between them.
BURST = 5
HOT_TOP = 3


def tool(name):
    pats = {"nsys": ["/opt/nvidia/nsight-systems/*/bin/nsys", "/usr/local/cuda*/bin/nsys"],
            "ncu": ["/opt/nvidia/nsight-compute/*/ncu", "/usr/local/cuda*/bin/ncu"]}[name]
    return shutil.which(name) or next(iter(sorted(p for g in pats for p in glob.glob(g))), None)


def ncu_python():
    """NVIDIA's report interface, shipped with ncu in extras/python (not on pip before
    Nsight Compute 2026.1). /usr/local/cuda/bin/ncu is a wrapper script, not a link."""
    import sys
    ncu = tool("ncu")
    cands = sorted(glob.glob("/opt/nvidia/nsight-compute/*/extras/python"), reverse=True)
    if ncu:
        cands.insert(0, os.path.join(os.path.dirname(os.path.realpath(ncu)), "extras", "python"))
    for p in cands:
        if os.path.isfile(os.path.join(p, "ncu_report.py")):
            if p not in sys.path:
                sys.path.append(p)
            break
    try:
        import ncu_report  # noqa: F401
        return ncu_report
    except ImportError:
        return None


def run(cmd, out_dir, log, env=None, timeout=None):
    """Run a tool, its output appended to OUT/log; (exit code, seconds, output)."""
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout,
                           cwd=os.environ.get("NSIGHT_CWD"))
        code, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        code, out = 124, f"TIMEOUT after {timeout} s\n" + str(e.stdout or "")
    secs = time.time() - t0
    with open(os.path.join(out_dir, log), "a") as f:
        f.write(f"$ {' '.join(cmd)}\n{out}\n[exit {code}, {secs:.1f} s]\n\n")
    return code, secs, out


# ---- Nsight Systems ------------------------------------------------------------------

def frames_from_sqlite(path):
    """The kernels in launch order, split into frames at the restores' copy bursts:
    [[{name, start, end, grid, block, regs}, ...], ...] and the copies' totals."""
    db = sqlite3.connect(path)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        return [], {}
    ev = []
    for r in db.execute("SELECT start, end, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ, "
                        "registersPerThread FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        ev.append((r[0], 1, {"name": names.get(r[2], str(r[2])), "start": r[0], "end": r[1],
                             "grid": r[3] * r[4] * r[5], "block": r[6] * r[7] * r[8], "regs": r[9]}))
    copies = {}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for start, end, kind, nbytes in db.execute("SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            label = {1: "HtoD", 2: "DtoH", 8: "DtoD"}.get(kind, str(kind))
            c = copies.setdefault(label, [0, 0, 0])
            c[0] += 1
            c[1] += nbytes
            c[2] += end - start
            if kind == 1:
                ev.append((start, 0, None))
    ev.sort(key=lambda e: (e[0], e[1]))
    frames, cur, run_h2d = [], [], 0
    for _, is_kernel, k in ev:
        if not is_kernel:
            run_h2d += 1
            continue
        if run_h2d >= BURST and cur:
            frames.append(cur)
            cur = []
        run_h2d = 0
        cur.append(k)
    if cur:
        frames.append(cur)
    return frames, copies


def frame_stats(frame):
    """GPU span (first start to last end), busy (union of kernel intervals), by kernel."""
    span = frame[-1]["end"] - frame[0]["start"]
    busy, edge = 0, frame[0]["start"]
    for k in sorted(frame, key=lambda k: k["start"]):
        s, e = max(k["start"], edge), k["end"]
        if e > s:
            busy += e - s
        edge = max(edge, e)
    by = {}
    for k in frame:
        b = by.setdefault(k["name"], {"ns": 0, "launches": 0, "grid": k["grid"], "block": k["block"], "regs": k["regs"]})
        b["ns"] += k["end"] - k["start"]
        b["launches"] += 1
    return {"span_ns": span, "busy_ns": busy, "kernels": by, "launches": len(frame)}


def nsys_capture(cmd, env, out):
    nsys = tool("nsys")
    if not nsys:
        return {"error": "no nsys in this image"}
    rep = os.path.join(out, "timeline")
    code, secs, text = run([nsys, "profile", "--trace", "cuda", "--sample", "none", "--cpuctxsw", "none",
                            "--force-overwrite", "true", "-o", rep, *cmd], out, "nsys.log", env)
    if not os.path.isfile(rep + ".nsys-rep"):
        return {"error": f"nsys profile exit {code}: " + " | ".join(text.strip().splitlines()[-3:])}
    res = {"capture_s": round(secs, 1), "replay_exit": code}
    run([nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", rep + ".sqlite", rep + ".nsys-rep"],
        out, "nsys.log")
    if not os.path.isfile(rep + ".sqlite"):
        res["error"] = "nsys export --type sqlite wrote nothing (nsys.log)"
        return res
    run([nsys, "stats", "--report", ",".join(NSYS_REPORTS), "--format", "csv", "--force-export", "false",
         "--force-overwrite", "true", "-o", os.path.join(out, "nsys-stats"), rep + ".sqlite"], out, "nsys.log")
    _, _, text = run([nsys, "analyze", *sum((["-r", r] for r in NSYS_RULES), []), "--format", "column",
                      rep + ".sqlite"], out, "nsys.log")
    with open(os.path.join(out, "nsys-analyze.txt"), "w") as f:
        f.write(text)
    frames, copies = frames_from_sqlite(rep + ".sqlite")
    res["frames"] = frames
    res["copies"] = copies
    return res


# ---- Nsight Compute ------------------------------------------------------------------

def ncu_base():
    # (Clocks: Modal's gVisor refuses to lock them. Caches: as the frame left them.)
    return [tool("ncu"), "--clock-control", "none", "--force-overwrite"]


def ncu_frame(cmd, env, out, skip, count):
    """Every launch of one frame (launch indices skip .. skip+count): the sections, one
    whole replay per counter pass (--replay-mode application: a replay is deterministic)."""
    rep = os.path.join(out, "kernels")
    secs = sum((["--section", s] for s in NCU_SECTIONS), [])
    code, t, text = run([*ncu_base(), "--cache-control", "none", "--replay-mode", "application",
                         "--launch-skip", str(skip), "--launch-count", str(count), *secs, "-o", rep, *cmd],
                        out, "ncu.log", env)
    if not os.path.isfile(rep + ".ncu-rep"):
        return {"error": f"ncu exit {code}: " + " | ".join(text.strip().splitlines()[-3:])}
    ncu = tool("ncu")
    # (Exports: every metric of every launch, and the details page for its rule rows.)
    raw = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "raw", "--csv"],
                         capture_output=True, text=True).stdout
    with open(os.path.join(out, "ncu-raw.csv"), "w") as f:
        f.write("".join(l + "\n" for l in raw.splitlines() if l.startswith('"')))
    det = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "details", "--csv", "--print-details", "all"],
                         capture_output=True, text=True).stdout
    rules = parse_rules_text("\n".join(l for l in det.splitlines() if l.startswith('"')))
    return {"capture_s": round(t, 1), "exit": code, "rules": rules}


def ncu_hot(cmd, env, out, picks):
    """The top kernels, one launch each, the full set with source counters (kernel replay:
    memory saved and restored around each pass). picks: [(name, invocation)], the
    invocation counted over the whole process from 1 (ncu --kernel-id's), one ncu run a
    kernel into hot-J.ncu-rep. Each kernel's longest launch of the profiled frame
    (hot_picks): its first launch can be a different pass of the same kernel (the split
    groups' frame start, 0.2 % of the kernel's frame time on pile32)."""
    res = {"capture_s": 0.0, "reps": []}
    for j, (name, inv) in enumerate(picks):
        rep = os.path.join(out, f"hot-{j}")
        rx = "regex:^" + re.escape(name) + "$"
        # (--warp-sampling-interval 0: a sample every 32 cycles, the densest; one launch of a
        # small kernel otherwise gives a few dozen samples.)
        code, t, text = run([*ncu_base(), "--replay-mode", "kernel", "--set", "full", "--import-source", "yes",
                             "--warp-sampling-interval", "0", "--kernel-id", f"::{rx}:{inv}", "-o", rep, *cmd],
                            out, "ncu.log", env)
        res["capture_s"] = round(res["capture_s"] + t, 1)
        if os.path.isfile(rep + ".ncu-rep"):
            res["reps"].append(rep + ".ncu-rep")
        else:
            res.setdefault("errors", []).append(f"{name}: ncu exit {code}: " + " | ".join(text.strip().splitlines()[-3:]))
    if not res["reps"]:
        res["error"] = "; ".join(res.get("errors", ["no report"]))
    return res


def hot_picks(frames, frame_index, names):
    """Per name: (name, invocation over the process from 1, that launch's frame µs, its index
    among the kernel's launches in the frame from 0, the kernel's launches in the frame):
    the kernel's longest launch in the profiled (untimed) frame. HOT_LAUNCH=first keeps the
    process's first launch of each kernel."""
    before = {}
    for f in frames[:frame_index]:
        for k in f:
            before[k["name"]] = before.get(k["name"], 0) + 1
    frame = frames[frame_index]
    picks = []
    for name in names:
        mine = [k for k in frame if k["name"] == name]
        if not mine or os.environ.get("HOT_LAUNCH") == "first":
            picks.append((name, 1, None, None, len(mine)))
            continue
        i = max(range(len(mine)), key=lambda i: mine[i]["end"] - mine[i]["start"])
        picks.append((name, before.get(name, 0) + i + 1, us(mine[i]["end"] - mine[i]["start"]), i, len(mine)))
    return picks


def kname(s):
    return s.split("(")[0].strip()


def metric(a, name):
    m = a.metric_by_name(name)
    if m is None:
        return None
    try:
        return float(m.as_double())
    except Exception:  # noqa: BLE001
        try:
            return float(m.as_uint64())
        except Exception:  # noqa: BLE001
            return None


STALL = re.compile(r"^smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio$")
WANT = {
    "time_ns": "gpu__time_duration.sum",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "mem_pct": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "dram__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "l1_hit": "l1tex__t_sector_hit_rate.pct",
    "l2_hit": "lts__t_sector_hit_rate.pct",
    "occ_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "occ_theory": "sm__maximum_warps_per_active_cycle_pct",
    "waves": "launch__waves_per_multiprocessor",
    "regs": "launch__registers_per_thread",
    "issue_pct": "sm__inst_issued.avg.pct_of_peak_sustained_active",
}


def ncu_launches(ncu_report, path):
    """[{name, metrics..., stalls: {reason: ratio}}] for every launch in the report."""
    ctx = ncu_report.load_report(path)
    out = []
    for r in range(ctx.num_ranges()):
        rng = ctx.range_by_idx(r)
        for i in range(rng.num_actions()):
            a = rng.action_by_idx(i)
            d = {"name": kname(a.name()), "idx": len(out)}
            for k, m in WANT.items():
                d[k] = metric(a, m)
            stalls = {}
            for n in a.metric_names():
                s = STALL.match(n)
                if s and s.group(1) not in ("selected",) and not s.group(1).startswith("not_issued"):
                    v = metric(a, n)
                    if v:
                        stalls[s.group(1)] = v
            d["stalls"] = stalls
            out.append(d)
    return out


def device_attrs(ncu_report, path):
    ctx = ncu_report.load_report(path)
    a = ctx.range_by_idx(0).action_by_idx(0)
    want = ["device__attribute_display_name", "device__attribute_multiprocessor_count",
            "device__attribute_max_gpu_frequency_khz", "device__attribute_max_mem_frequency_khz",
            "device__attribute_global_memory_bus_width", "device__attribute_l2_cache_size",
            "device__attribute_max_shared_memory_per_block_optin", "device__attribute_compute_capability_major",
            "device__attribute_compute_capability_minor", "device__attribute_max_warps_per_multiprocessor",
            "device__attribute_max_registers_per_multiprocessor", "dram__bytes.sum.peak_sustained",
            "gpc__cycles_elapsed.avg.per_second", "dram__cycles_elapsed.avg.per_second"]
    res = {}
    for n in want:
        m = a.metric_by_name(n)
        if m is not None:
            try:
                res[n] = m.as_string() if "display_name" in n else m.as_double()
            except Exception:  # noqa: BLE001
                pass
    return res


def parse_rules_text(text):
    """Rule results from `ncu --page details --csv`: [{id, kernel, rule, type, text, speedup}]."""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return []
    head = rows[0]
    col = {n: i for i, n in enumerate(head)}
    get = lambda r, *names: next((r[col[n]] for n in names if n in col and col[n] < len(r)), "")
    out, seen = [], set()
    for r in rows[1:]:
        rule = get(r, "Rule Name")
        if not rule:
            continue
        key = (get(r, "ID"), rule)
        if key in seen:
            continue
        seen.add(key)
        sp = get(r, "Estimated Speedup")
        try:
            sp = float(sp.replace(",", ""))
        except ValueError:
            sp = None
        out.append({"id": get(r, "ID"), "kernel": kname(get(r, "Kernel Name")), "rule": rule,
                    "type": get(r, "Rule Type"), "text": get(r, "Rule Description"),
                    "speedup_type": get(r, "Estimated Speedup Type"), "speedup": sp})
    return out


def limiter(k):
    """What bounds a kernel, from Speed of Light, occupancy, waves and its top stall."""
    sm, mem = k.get("sm_pct") or 0, k.get("mem_pct") or 0
    top = max(k.get("stalls", {}).items(), key=lambda x: x[1], default=None)
    stall = f", top stall {top[0]}" if top else ""
    if max(sm, mem) >= 60:
        return ("memory" if mem >= sm else "compute") + f" throughput{stall}"
    waves = k.get("waves")
    if waves is not None and waves < 1:
        return f"too few blocks ({waves:.2f} waves): launch/latency{stall}"
    occ = k.get("occ_pct")
    if occ is not None and occ < 25:
        return f"latency, low occupancy ({occ:.0f} %){stall}"
    return f"latency{stall}"


def hot_lines(ncu_report, path):
    """Per profiled kernel: [(file, line, samples, inst_executed, top stall)], from the
    SASS-level source counters correlated to source lines (nvcc -lineinfo; the CUDA's
    #line directives name the .slang files)."""
    ctx = ncu_report.load_report(path)
    res = {}
    for r in range(ctx.num_ranges()):
        rng = ctx.range_by_idx(r)
        for i in range(rng.num_actions()):
            a = rng.action_by_idx(i)
            name = kname(a.name())
            per_pc = {}
            avail = []
            for n in a.metric_names():
                m = a.metric_by_name(n)
                try:
                    if not m.has_correlation_ids():
                        continue
                except Exception:  # noqa: BLE001
                    continue
                avail.append(n)
                if not (n == "smsp__pcsamp_sample_count" or n == "inst_executed"
                        or n == "smsp__sass_inst_executed" or n.startswith("smsp__pcsamp_warps_issue_stalled_")):
                    continue
                ids = m.correlation_ids()
                for j in range(m.num_instances()):
                    try:
                        pc = ids.as_uint64(j)
                        v = m.as_double(j)
                    except Exception:  # noqa: BLE001
                        continue
                    per_pc.setdefault(pc, {})[n] = per_pc.get(pc, {}).get(n, 0) + v
            lines = {}
            for pc, ms in per_pc.items():
                try:
                    si = a.source_info(pc)
                    key = (si.file_name(), si.line()) if si else ("?", 0)
                except Exception:  # noqa: BLE001
                    key = ("?", 0)
                d = lines.setdefault(key, {})
                for n, v in ms.items():
                    d[n] = d.get(n, 0) + v
            res[name] = {"lines": [{"file": f, "line": l, **v} for (f, l), v in lines.items()],
                         "metrics_with_pcs": avail, "time_ns": metric(a, "gpu__time_duration.sum")}
    return res


# ---- the text artifacts --------------------------------------------------------------

def us(ns):
    return (ns or 0) / 1e3


def write_kernels_md(out, row, what, side, timed, launches, rules, notes):
    fs = frame_stats(timed) if timed else {"kernels": {}, "span_ns": 0, "busy_ns": 0, "launches": 0}
    # Each rule's estimated speedup for a kernel: weighted by its launches' times (a launch
    # the rule did not fire on counts 0). "global" estimates are the kernel's whole time;
    # "local" ones only the hardware unit's part, so recoverable time uses global ones.
    times = launch_times(os.path.join(out, "ncu-raw.csv"))
    ktime = {}
    for name, t in times.values():
        ktime[name] = ktime.get(name, 0.0) + t
    by_rule = {}
    for r in rules:
        if r["speedup"] is None or r["id"] not in times:
            continue
        name, t = times[r["id"]]
        k = by_rule.setdefault(name, {}).setdefault((r["rule"], r["speedup_type"].lower()), 0.0)
        by_rule[name][(r["rule"], r["speedup_type"].lower())] = k + r["speedup"] * t
    for name, d in by_rule.items():
        for key in d:
            d[key] /= ktime.get(name) or 1.0
    agg = {}
    for l in launches:
        a = agg.setdefault(l["name"], {"n": 0, "w": 0.0, "stalls": {}})
        t = l.get("time_ns") or 0
        a["n"] += 1
        a["w"] += t
        for k in WANT:
            if l.get(k) is not None:
                a[k] = a.get(k, 0.0) + l[k] * t
        for s, v in l["stalls"].items():
            a["stalls"][s] = a["stalls"].get(s, 0.0) + v * t
    for a in agg.values():
        w = a["w"] or 1.0
        for k in WANT:
            if k in a and k != "time_ns":
                a[k] /= w
        a["stalls"] = {s: v / w for s, v in a["stalls"].items()}
    total = sum(k["ns"] for k in fs["kernels"].values()) or 1
    rows = []
    for name, k in fs["kernels"].items():
        a = agg.get(name, {})
        rs = by_rule.get(name, {})
        # Rule speedups overlap (two rules can name one cause): the largest, not the sum.
        g = max(((r, v) for (r, t), v in rs.items() if t == "global"), key=lambda x: x[1], default=None)
        loc = max(((r, v) for (r, t), v in rs.items() if t != "global"), key=lambda x: x[1], default=None)
        best = {"rule": g[0], "speedup": g[1], "local": loc} if g else ({"rule": None, "speedup": 0, "local": loc} if loc else None)
        rec = k["ns"] * (g[1] if g else 0) / 100.0
        rows.append((rec, name, k, a, best))
    # Sorted by measured frame time. The rule estimate is NVIDIA's, often a generic 90+ %
    # for a small grid: shown beside the kernel, never used to rank.
    rows.sort(key=lambda r: -r[2]["ns"])
    L = [f"# Kernels: {row} ({what})", "", "Sorted by measured frame time (Nsight Systems).", "",
         f"Side profiled: {side}. Times from Nsight Systems, the timed frame "
         f"({fs['launches']} launches, kernels {us(sum(k['ns'] for k in fs['kernels'].values())):.0f} µs, "
         f"GPU busy {us(fs['busy_ns']):.0f} µs of a {us(fs['span_ns']):.0f} µs span: "
         f"{100 * (1 - fs['busy_ns'] / fs['span_ns']) if fs['span_ns'] else 0:.0f} % of the span the GPU is idle between launches). "
         "Counters from Nsight Compute on the same side's untimed frame (the same launches), clocks unlocked "
         "(Modal's gVisor refuses clock control): they explain, the timed A/B judges.", ""]
    L += notes
    L += ["| kernel | time µs | share | launches | regs | occ % (theory) | SM % | mem % | DRAM % | L1/L2 hit | bound by | top NVIDIA rule (its est. speedup) | NVIDIA rule estimate, recoverable µs (not a ranking) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|"]
    f = lambda a, k, fmt="{:.0f}": fmt.format(a[k]) if a.get(k) is not None else "-"
    for rec, name, k, a, best in rows:
        rule = rule_cell(best)
        bound = limiter(a) if a else "(not in the ncu frame)"
        L.append(f"| `{name}` | {us(k['ns']):.1f} | {100 * k['ns'] / total:.1f} % | {k['launches']} | {f(a, 'regs')} | "
                 f"{f(a, 'occ_pct')} ({f(a, 'occ_theory')}) | {f(a, 'sm_pct')} | {f(a, 'mem_pct')} | {f(a, 'dram_pct')} | "
                 f"{f(a, 'l1_hit')}/{f(a, 'l2_hit')} | {bound} | {rule} | {us(rec):.1f} |")
    L += ["", "NVIDIA rule estimate, recoverable µs (not a ranking): the kernel's frame time times the largest *global* speedup any Nsight Compute "
          "rule estimates for it, each rule's estimate weighted by its launches' times (rules overlap, so "
          "the largest, not their sum; NVIDIA's estimate, not a promise: LaunchConfiguration on a "
          "one-block launch says the grid fills few of the 40 SMs). Local estimates (one unit's share) "
          "are shown, not counted. "
          "Rule texts: `ncu-rules.csv`; every metric of every launch: `ncu-raw.csv`, `kernels.ncu-rep`; "
          "the timeline: `timeline.sqlite` (`tools/modal/profile_query.py`).", ""]
    with open(os.path.join(out, "kernels.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    return [(name, us(k["ns"]), 100 * k["ns"] / total, k["launches"], (limiter(a) if a else "-"),
             rule_cell(best), us(rec)) for rec, name, k, a, best in rows]


def rule_cell(best):
    if not best:
        return "-"
    s = f"{best['rule']} {best['speedup']:.0f} % global" if best["rule"] else ""
    if best.get("local"):
        s += ("; " if s else "") + f"{best['local'][0]} {best['local'][1]:.0f} % local"
    return s


def launches_from_raw(path):
    """ncu_launches' dicts from ncu-raw.csv (no ncu_report needed)."""
    if not os.path.isfile(path):
        return []
    rows = list(csv.reader(open(path)))
    if len(rows) < 3:
        return []
    head = rows[0]
    col = {n: i for i, n in enumerate(head)}
    stall_cols = [(n, STALL.match(n).group(1)) for n in head
                  if STALL.match(n) and STALL.match(n).group(1) != "selected" and not STALL.match(n).group(1).startswith("not_issued")]

    def val(r, n):
        try:
            return float(r[col[n]].replace(",", ""))
        except (KeyError, ValueError, IndexError):
            return None
    out = []
    for r in rows[2:]:
        d = {"name": kname(r[col["Kernel Name"]]), "idx": len(out)}
        for k, m in WANT.items():
            d[k] = val(r, m)
        d["stalls"] = {s: v for n, s in stall_cols if (v := val(r, n))}
        out.append(d)
    return out


def launch_times(path):
    """{ID: (kernel, ns)} from ncu-raw.csv (the frame's launches under Nsight Compute)."""
    if not os.path.isfile(path):
        return {}
    rows = list(csv.reader(open(path)))
    if len(rows) < 3:
        return {}
    col = {n: i for i, n in enumerate(rows[0])}
    out = {}
    for r in rows[2:]:
        try:
            out[r[col["ID"]]] = (kname(r[col["Kernel Name"]]), float(r[col["gpu__time_duration.sum"]].replace(",", "")))
        except (KeyError, ValueError, IndexError):
            pass
    return out


def short_path(f):
    """The builder's path to a source (/work/KEY/repo/engine/...) as the repository's
    (engine/...: the kernels' line info names engine-cuda's view of engine/slang)."""
    return f.split("/repo/", 1)[1] if "/repo/" in f else f


def write_hot_md(out, row, hot, top, picks=None):
    picks = picks or {}
    L = [f"# Hot lines: {row}", "",
         "The top three kernels by frame time, each one's longest launch in the profiled frame under `ncu --set full` "
         "(source counters; `HOT_LAUNCH=first`: the process's first launch). "
         "Lines are the .slang sources' (nvcc -lineinfo with Slang's #line directives; every build already "
         "carries it, nothing is rebuilt for profiling). `samples`: warp-state samples at the line's "
         "instructions (where warps spend time); `inst`: instructions executed there. Source text is added "
         "on this machine from the working tree (profile_query.py finish), which may differ from a --head REF.", ""]
    for name in top:
        h = hot.get(name)
        if not h:
            L += [f"## `{name}`", "", "(not captured: see ncu.log)", ""]
            continue
        lines = h["lines"]
        tot_s = sum(l.get("smsp__pcsamp_sample_count", 0) for l in lines) or 0
        tot_i = sum(l.get("inst_executed", l.get("smsp__sass_inst_executed", 0)) for l in lines) or 0
        key = (lambda l: l.get("smsp__pcsamp_sample_count", 0)) if tot_s else (lambda l: l.get("inst_executed", l.get("smsp__sass_inst_executed", 0)))
        lines.sort(key=key, reverse=True)
        p = picks.get(name)
        which = (f"; launch {p[3] + 1} of {p[4]} in the frame, {p[2]:.1f} µs there" if p and p[2] is not None
                 else "; the process's first launch")
        L += [f"## `{name}` ({us(h.get('time_ns')):.1f} µs this launch{which})", "",
              "| file:line | samples | inst | top stall here |", "|---|---:|---:|---|"]
        for l in lines[:15]:
            stalls = {k[len("smsp__pcsamp_warps_issue_stalled_"):]: v for k, v in l.items()
                      if k.startswith("smsp__pcsamp_warps_issue_stalled_") and not k.endswith("not_issued")
                      and not k.endswith("_selected")}
            top_s = max(stalls.items(), key=lambda x: x[1], default=None)
            top_s = top_s if top_s and top_s[1] > 0 else None
            s = l.get("smsp__pcsamp_sample_count", 0)
            i = l.get("inst_executed", l.get("smsp__sass_inst_executed", 0))
            L.append(f"| `{short_path(l['file'])}:{l['line']}` | {100 * s / tot_s if tot_s else 0:.1f} % | "
                     f"{100 * i / tot_i if tot_i else 0:.1f} % | {top_s[0] if top_s else '-'} |")
        if not lines:
            L.append(f"(no per-PC metrics; metrics with PCs: {', '.join(h.get('metrics_with_pcs', [])[:12]) or 'none'})")
        L += ["", f"{int(tot_s)} samples in all."]
        L.append("")
    with open(os.path.join(out, "hot-lines.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(out, "hot-lines.json"), "w") as fh:
        json.dump({n: hot.get(n) for n in top}, fh)


def write_hardware_md(path, attrs):
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,"
                          "power.limit,pstate", "--format=csv"], capture_output=True, text=True).stdout.strip()
    vers = []
    for t in ("nsys", "ncu"):
        p = tool(t)
        if p:
            v = subprocess.run([p, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
            vers.append(f"- {t}: {v[-1] if v else '?'}")
    L = ["# Hardware", "", "```", smi, "```", ""] + vers + ["", "Nsight Compute device attributes:", ""]
    L += [f"- `{k}`: {v:.6g}" if isinstance(v, float) else f"- `{k}`: {v}" for k, v in attrs.items()]
    L += ["", "Caveats: Modal runs containers in gVisor, which refuses clock locking (ncu "
          "--clock-control none) and CPU sampling (perf_event_open), so Nsight Systems traces CUDA only "
          "and counters are taken at whatever clock the GPU runs (`gpc__cycles_elapsed.avg.per_second` above "
          "is the SM clock measured during the first profiled launch, against the maximum in "
          "`device__attribute_max_gpu_frequency_khz`). Ratios can come out wrong (one probe "
          "showed 142 % achieved occupancy). A T4 (Turing, sm_75) is not the M3 Max or Chrome: use "
          "this to explain where time goes; the timed A/B decides."]
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def profile_row(row, cmd, env, out, what, side, frame_index, hw_path):
    """The whole profile of one row; returns a summary dict (also summary.json)."""
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    summary = {"row": row, "what": what, "side": side, "cmd": cmd, "steps": {}}
    notes = []
    ns = nsys_capture(cmd, env, out)
    summary["steps"]["nsys"] = {k: v for k, v in ns.items() if k != "frames"}
    frames = ns.get("frames") or []
    summary["frames"] = [len(f) for f in frames]
    # The profiled side's frames: [untimed, timed] at frame_index.
    mine = frames[frame_index:frame_index + 2]
    if len(mine) < 1:
        summary["error"] = ns.get("error") or f"found {len(frames)} frames in the timeline"
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
        return summary
    if len(mine) == 2 and [k["name"] for k in mine[0]] != [k["name"] for k in mine[1]]:
        notes.append("Note: the untimed and timed frames launched different kernel sequences; "
                     "the counters (untimed frame) may not match the times (timed frame) one to one.")
    if len(frames) == 4:
        a, b = frame_stats(frames[1]), frame_stats(frames[3])
        notes.append(f"Both halves' timed frames (Nsight Systems): on {us(a['span_ns']):.0f} µs span, "
                     f"{us(sum(k['ns'] for k in a['kernels'].values())):.0f} µs kernels, {a['launches']} launches; "
                     f"off {us(b['span_ns']):.0f} µs span, {us(sum(k['ns'] for k in b['kernels'].values())):.0f} µs "
                     f"kernels, {b['launches']} launches.")
    if notes:
        notes.append("")
    skip = sum(len(f) for f in frames[:frame_index])
    count = len(mine[0])
    timed = mine[-1]
    summary["ncu_launches"] = [skip, count]
    nc = ncu_frame(cmd, env, out, skip, count)
    summary["steps"]["ncu_frame"] = nc
    rep = ncu_python()
    launches, rules = [], nc.pop("rules", [])
    with open(os.path.join(out, "ncu-rules.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["id", "kernel", "rule", "type", "speedup_type", "speedup", "text"])
        w.writeheader()
        w.writerows(rules)
    summary["rules"] = len(rules)
    launches = launches_from_raw(os.path.join(out, "ncu-raw.csv"))
    if rep is None:
        notes.append("(ncu_report did not import: no hot lines, no hardware.md)")
    elif "error" not in nc:
        try:
            if hw_path and not os.path.isfile(hw_path):
                write_hardware_md(hw_path, device_attrs(rep, os.path.join(out, "kernels.ncu-rep")))
        except Exception as e:  # noqa: BLE001
            notes.append(f"(reading kernels.ncu-rep failed: {e})")
    table = write_kernels_md(out, row, what, side, timed, launches, rules, notes)
    summary["kernels"] = table
    top = [r[0] for r in sorted(table, key=lambda r: -r[1])[:HOT_TOP]]
    summary["hot_kernels"] = top
    if top:
        picks = hot_picks(frames, frame_index, top)
        summary["hot_launches"] = picks
        nh = ncu_hot(cmd, env, out, [(p[0], p[1]) for p in picks])
        summary["steps"]["ncu_hot"] = nh
        hot = {}
        if rep is not None:
            for path in nh.get("reps", []):
                try:
                    hot.update(hot_lines(rep, path))
                except Exception as e:  # noqa: BLE001
                    summary["steps"]["ncu_hot"]["read_error"] = str(e)
        write_hot_md(out, row, hot, top, {p[0]: p for p in picks})
    summary["secs"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    return summary


def print_table(summary):
    print(f"  profile {summary['row']}: {summary.get('secs', 0):.0f} s"
          + (f"; ERROR {summary['error']}" if summary.get("error") else ""), flush=True)
    rows = summary.get("kernels") or []
    if rows:
        print(f"    {'kernel':<44} {'µs':>8} {'share':>6} {'launch':>6} {'rule est':>8}  bound by; top NVIDIA rule (rule est.: NVIDIA's estimate, not a ranking)")
        for name, t, share, n, bound, rule, rec in rows[:15]:
            print(f"    {name[:44]:<44} {t:>8.1f} {share:>5.1f}% {n:>6} {rec:>8.1f}  {bound}; {rule}")
