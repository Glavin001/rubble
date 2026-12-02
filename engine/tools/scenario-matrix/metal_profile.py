#!/usr/bin/env python3
"""The scenario matrix's Metal profile mode: each row's kernels on this Mac's GPU, in the
CUDA profile mode's files, so `tools/modal/profile_viz.py` draws both and compares them.

    tools/scenario-matrix/run.sh --metal-profile SWITCH [ROW ...]      (from engine/)
    python3 tools/scenario-matrix/metal_profile.py SWITCH [ROW ...]    (the same, unlocked
        build steps left to you)

Each row's saved state (out/scenario-matrix/ROW.fx, `run.sh --make ROW`) is replayed by
`vehicle_lab --from-fixture ROW.fx --ab-switch SWITCH --kernel-profile FILE`: the
frame the CUDA profile mode profiles (the first frame of 34 steps from the state with
the switch on, after an untimed one), KP_REPS (default 7) times from the state, in two
ways (`engine_webgpu::LaunchTiming`):

  passes  every launch in its own timed compute pass of one command buffer: each
          kernel's time in the frame (the report's numbers);
  alone   every launch in its own command buffer on an idle GPU (a kernel replay's
          conditions): a column beside them;

and the frame as it runs, untimed (submit to finish, the matrix's own frame time).
Writes out/metal-profile/TAG/ROW/{kernels.md, launches.json}, TAG/hardware.md, then
TAG/report.html (profile_viz.py; COMPARE=DIR adds `--compare DIR`, a CUDA run of the
same rows). PROFILE_TAG names the run (default metal-SWITCH). Each row runs under a kill
timer (ROW_LIMIT, default 300 s) and takes the GPU lock itself (vehicle_lab does).

What Metal cannot give here, and why, is in tools/modal/README.md ("Metal profile
mode"): no registers, occupancy, throughput counters, stall reasons or per-line cost
from the command line; those columns are left empty and the report says so.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.dirname(ENGINE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ENGINE, "tools", "modal"))

COUNTER_COLS = ["regs", "occ % (theory)", "SM %", "mem %", "DRAM %", "L1/L2 hit", "bound by"]


def med(v):
    return statistics.median(v) if v else 0.0


def per_kernel(rep):
    """One repetition's launches -> {entry: (µs, launches, unstamped)}, in first-seen order."""
    out = {}
    for name, ms in rep["launches"]:
        us, n, empty = out.get(name, (0.0, 0, 0))
        out[name] = (us + (ms or 0.0) * 1e3, n + 1, empty + (ms is None))
    return out


def summarize(doc):
    """The kernel profile JSON -> the numbers kernels.md holds (medians over repetitions)."""
    passes, alone = doc["passes"], doc["alone"]
    seqs = [tuple(name for name, _ in r["launches"]) for r in passes + alone]
    same = all(s == seqs[0] for s in seqs)
    reps = [per_kernel(r) for r in passes]
    alone_reps = [per_kernel(r) for r in alone]
    names = list(reps[0])
    for r in reps[1:]:
        names += [n for n in r if n not in names]
    kernels = []
    for n in names:
        us = med([r.get(n, (0.0, 0, 0))[0] for r in reps])
        a_us = med([r.get(n, (0.0, 0, 0))[0] for r in alone_reps])
        launches = reps[0].get(n, (0.0, 0, 0))[1]
        empty = max(r.get(n, (0.0, 0, 0))[2] for r in reps)
        kernels.append({"name": n, "us": us, "alone_us": a_us, "launches": launches, "unstamped": empty})
    total = sum(k["us"] for k in kernels)
    for k in kernels:
        k["share"] = 100.0 * k["us"] / total if total else 0.0
    kernels.sort(key=lambda k: (-k["us"], k["name"]))
    sums = [sum(v[0] for v in r.values()) for r in reps]
    return {
        "kernels": kernels,
        "launches": sum(k["launches"] for k in kernels),
        "kernel_us": total,
        "span_us": max(total, med([r["span_ms"] * 1e3 for r in passes])),
        "alone_us": sum(k["alone_us"] for k in kernels),
        "frame_us": med([m * 1e3 for m in doc["frame_wall_ms"]]),
        "frame_min_us": min(doc["frame_wall_ms"]) * 1e3,
        "frame_max_us": max(doc["frame_wall_ms"]) * 1e3,
        "sum_min_us": min(sums),
        "sum_med_us": med(sums),
        "sum_max_us": max(sums),
        "reps": doc["reps"],
        "same_launches": same,
        "adapter": doc.get("adapter", ""),
        "t": doc.get("t", 0.0),
    }


def kernels_md(row, what, switch, s):
    """kernels.md in the CUDA profile mode's table (profile_viz.parse_kernels reads both)."""
    idle = 100.0 * (s["span_us"] - s["kernel_us"]) / s["span_us"] if s["span_us"] else 0.0
    head = ["kernel", "time µs", "share", "launches"] + COUNTER_COLS + ["alone µs", "unstamped"]
    lines = [
        f"# Kernels: {row} (--ab-switch {switch})",
        "",
        f"Backend: Metal. {what}; the saved state at t {s['t']:.2f} s on {s['adapter']}.",
        "",
        f"Side profiled: switch on. Times from Metal GPU timestamps, every launch in its own timed compute "
        f"pass of one command buffer, the median of {s['reps']} repetitions from the saved state "
        f"({s['launches']} launches, kernels {s['kernel_us']:.0f} µs, GPU busy {s['kernel_us']:.0f} µs of a "
        f"{s['span_us']:.0f} µs span: {idle:.0f} % of the span the GPU is idle between passes).",
        "",
        f"Frame as it runs: {s['frame_us']:.0f} µs (untimed, submit to finish on the host clock; median of "
        f"{s['reps']}, min {s['frame_min_us']:.0f}, max {s['frame_max_us']:.0f}).",
        "",
        f"Each launch alone: {s['alone_us']:.0f} µs of kernel time (every launch in its own command buffer on an "
        f"idle GPU, a kernel replay's conditions; median of {s['reps']}).",
        "",
        f"Kernel time over the repetitions: min {s['sum_min_us']:.0f} µs, median {s['sum_med_us']:.0f} µs, "
        f"max {s['sum_max_us']:.0f} µs.",
        "",
    ]
    if not s["same_launches"]:
        lines += ["Warning: the repetitions did not launch the same kernels in the same order.", ""]
    lines += [
        "Registers, occupancy, throughput, what bounds a kernel and its stalls are left empty: Metal "
        "gives no per-kernel counters outside Xcode (tools/modal/README.md, \"Metal profile mode\"). "
        "`unstamped`: empty indirect dispatches, which Metal does not stamp (counted 0 µs).",
        "",
        "| " + " | ".join(head) + " |",
        "|---|" + "---:|" * 3 + "---:|" * 6 + "---|" + "---:|---:|",
    ]
    for k in s["kernels"]:
        cells = [f"`{k['name']}`", f"{k['us']:.1f}", f"{k['share']:.1f} %", str(k["launches"])]
        cells += [""] * len(COUNTER_COLS)
        cells += [f"{k['alone_us']:.1f}", str(k["unstamped"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def hardware_md(adapter):
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            return ""
    sp = sh(["system_profiler", "SPDisplaysDataType"])
    chip = re.search(r"Chipset Model: (.+)", sp)
    cores = re.search(r"Total Number of Cores: (\d+)", sp)
    mem = sh(["sysctl", "-n", "hw.memsize"]).strip()
    osv = sh(["sw_vers", "-productVersion"]).strip()
    dev = (chip.group(1).strip() if chip else adapter) + (f", {cores.group(1)}-core GPU" if cores else "")
    if mem.isdigit():
        dev += f", {int(mem) // 2**30} GB"
    return "\n".join([
        "# Hardware",
        "",
        "backend: Metal",
        f"device: {dev}",
        "",
        f"- wgpu adapter: {adapter}",
        f"- macOS {osv}",
        "- Timing: Metal GPU timestamps at compute-pass boundaries (Apple GPUs sample counters only at "
        "stage boundaries, not between dispatches), so each launch runs in a pass of its own.",
        "- No hardware counters: registers, occupancy, throughput, stall reasons and per-line cost "
        "come only from Xcode's GPU capture (engine/docs/profiling-metal.md section 2).",
        "",
    ])


def main(argv):
    if not argv:
        sys.exit(__doc__)
    import matrix
    switch, names = argv[0], argv[1:]
    rows = matrix.pick(names)
    tag = os.environ.get("PROFILE_TAG", f"metal-{switch.replace('=', '')}")
    out_root = os.path.join(REPO, "out", "metal-profile", tag)
    missing = [r[0] for r in rows if not os.path.isfile(matrix.state_file(r))]
    if missing:
        sys.exit(f"no saved state for {', '.join(missing)}: tools/scenario-matrix/run.sh --make {' '.join(missing)}")
    limit = float(os.environ.get("ROW_LIMIT", "300"))
    adapter, bad = "", []
    for row in rows:
        d = os.path.join(out_root, row[0])
        os.makedirs(d, exist_ok=True)
        js = os.path.join(d, "launches.json")
        cmd = matrix.lab_args(row) + ["--from-fixture", matrix.state_file(row), "--ab-switch", switch,
                                      "--kernel-profile", js]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE, timeout=limit,
                               stdin=subprocess.DEVNULL)
            ok = p.returncode == 0 and os.path.isfile(js)
            tail = (p.stdout + p.stderr).splitlines()[-8:]
        except subprocess.TimeoutExpired:
            ok, tail = False, [f"killed after {limit:.0f} s (ROW_LIMIT)"]
        if not ok:
            bad.append(row[0])
            print(f"{row[0]}: FAILED ({time.time() - t0:.0f} s)\n    " + "\n    ".join(tail), flush=True)
            continue
        doc = json.load(open(js))
        s = summarize(doc)
        adapter = s["adapter"]
        open(os.path.join(d, "kernels.md"), "w", encoding="utf-8").write(kernels_md(row[0], row[5], switch, s))
        print(f"{row[0]:<14} {s['launches']:>5} launches  kernels {s['kernel_us'] / 1e3:7.2f} ms "
              f"(reps {s['sum_min_us'] / 1e3:.2f}-{s['sum_max_us'] / 1e3:.2f})  frame {s['frame_us'] / 1e3:6.2f} ms  "
              f"alone {s['alone_us'] / 1e3:7.2f} ms  ({time.time() - t0:.0f} s)", flush=True)
    if adapter:
        open(os.path.join(out_root, "hardware.md"), "w", encoding="utf-8").write(hardware_md(adapter))
    if any(os.path.isfile(os.path.join(out_root, n, "kernels.md")) for n in os.listdir(out_root)):
        import profile_viz
        extra = ["--compare", os.environ["COMPARE"]] if os.environ.get("COMPARE") else []
        profile_viz.main([out_root] + extra)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
