#!/usr/bin/env python3
"""profile_viz.py: one HTML report of a profile-mode run (PROFILE=1, README "Profile mode";
or the Metal profile mode, README "Metal profile mode").

    profile_viz.py TAG_DIR [-o FILE] [--fragment] [--json FILE] [--check] [--compare OTHER_TAG_DIR]

Reads every row under TAG_DIR (out/modal-profile/TAG/ROW/{kernels.md,hot-lines.md}, or
out/metal-profile/TAG/ROW/kernels.md) and writes TAG_DIR/report.html: a self-contained page
(data embedded, no network, no libraries) with

  1. where each row's kernel time goes, by kernel family (100 % bars);
  2. the kernel x row share matrix;
  3. launches a frame, time a launch and the GPU's idle share;
  4. registers against occupancy, every kernel;
  5. what the hot kernels stall on (Nsight Compute's source counters);
  6. a row's kernels and hot lines in full, and both halves of its A/B.

A run without counters (Metal) leaves sections 4 and 5 out, each with a line saying why.
The backend and device come from TAG_DIR/hardware.md.

  --compare   another run of the same rows on another backend (TAG_DIR's against it): per
              row both totals and their ratio, launches a frame side by side (a different
              count is flagged: the schedules differ), each backend's own kernel ranking,
              the kernel x row ratio matrix raw and normalised by the row's ratio, the
              kernels relatively slow on each backend, share by family on each. Kernel
              names are compared less a trailing `_gs` (CUDA's indirect launches run the
              grid-stride entry `{entry}_gs`; Metal dispatches indirectly).

`gpu_run.sh` runs it after a profile-mode download (through `profile_query.py finish`),
so every run has its report. The same input gives the same bytes: nothing in the page
depends on the clock or on dictionary order.

  --fragment  no <!doctype>/<html>/<body> wrapper (for publishing as an Artifact)
  --json      also write the parsed data
  --check     verify the parsed data against itself and exit non-zero on a fault:
              each row's kernel times sum to its header's total, its shares to 100 %,
              every hot kernel is one of the row's kernels (both runs with --compare, and
              the comparison's ratios against their parts). Run it before trusting a chart.

Tests: python3 -m unittest tools/modal/test_profile_viz.py (from engine/).
"""
import argparse
import html
import json
import math
import os
import re
import sys

# Kernel families, in the fixed order their colors are assigned (never by rank).
FAMILIES = ["Wide passes", "Self-collision", "Split-group frame", "Fleet planning", "Surface contact", "Other"]
STALLS = ["barrier", "long_scoreboard", "imc_miss", "wait", "branch_resolving", "other"]
STALL_NAMES = {
    "barrier": "Barrier (workgroup sync)",
    "long_scoreboard": "Memory dependency (long scoreboard)",
    "imc_miss": "Instruction cache miss",
    "wait": "Fixed latency (wait)",
    "branch_resolving": "Branch resolving",
    "other": "Other stall",
}


def family(kernel):
    k = kernel
    if "surface" in k:
        return "Surface contact"
    if "fleet" in k:
        return "Fleet planning"
    if "self" in k or k.startswith("wide_list"):
        return "Self-collision"
    if k.startswith("split_"):
        return "Split-group frame"
    if k.startswith("wide"):
        return "Wide passes"
    return "Other"


def short(kernel):
    k = kernel.strip().strip("`")
    for p in ("explicit_beams_", "explicit_"):
        if k.startswith(p):
            return k[len(p):]
    return k


def num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group(0)) if m else None


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_kernels(text):
    """kernels.md of one row -> dict (see `nsight.py`, which writes it)."""
    row = {"kernels": []}
    m = re.search(r"^# Kernels: (\S+)(?: \((.*)\))?", text, re.M)
    if not m:
        raise ValueError("no '# Kernels:' title")
    row["row"], row["what"] = m.group(1), m.group(2) or ""
    m = re.search(r"Side profiled: ([^.]+)\.", text)
    row["side"] = m.group(1) if m else ""
    m = re.search(r"\((\d+) launches, kernels (\d+) µs, GPU busy (\d+) µs of a (\d+) µs span", text)
    if not m:
        raise ValueError(f"{row['row']}: no frame summary line")
    row["launches"], row["kernel_us"], row["busy_us"], row["span_us"] = (int(g) for g in m.groups())
    row["idle_pct"] = round(100.0 * (row["span_us"] - row["busy_us"]) / row["span_us"], 2)
    m = re.search(r"on (\d+) µs span, (\d+) µs kernels, (\d+) launches; off (\d+) µs span, (\d+) µs kernels, (\d+) launches", text)
    if m:
        g = [int(x) for x in m.groups()]
        row["halves"] = {"on": {"span_us": g[0], "kernel_us": g[1], "launches": g[2]},
                         "off": {"span_us": g[3], "kernel_us": g[4], "launches": g[5]}}
    # The Metal profile mode's lines (metal_profile.py): the frame as it runs, each launch
    # alone, the spread of the repetitions.
    m = re.search(r"Frame as it runs: (\d+) µs .*?median of (\d+), min (\d+), max (\d+)\)", text)
    if m:
        row["frame_us"], row["reps"], row["frame_min_us"], row["frame_max_us"] = (int(g) for g in m.groups())
    m = re.search(r"Each launch alone: (\d+) µs", text)
    if m:
        row["alone_us"] = int(m.group(1))
    m = re.search(r"Kernel time over the repetitions: min (\d+) µs, median (\d+) µs, max (\d+) µs", text)
    if m:
        row["kernel_min_us"], row["kernel_med_us"], row["kernel_max_us"] = (int(g) for g in m.groups())
    head = None
    for line in text.splitlines():
        if not line.startswith("|"):
            head = None if head and row["kernels"] else head
            continue
        c = cells(line)
        if c and c[0] == "kernel":
            head = c
            continue
        if head is None or set(line) <= set("|-: "):
            continue
        d = dict(zip(head, c))
        name = short(d["kernel"])
        occ = re.findall(r"\d+(?:\.\d+)?", d.get("occ % (theory)", ""))
        hit = re.findall(r"\d+(?:\.\d+)?", d.get("L1/L2 hit", ""))
        bound = d.get("bound by", "")
        waves = re.search(r"\(([\d.]+) waves\)", bound)
        stall = re.search(r"top stall (\w+)", bound)
        k = {
            "name": name,
            "family": family(name),
            "us": num(d["time µs"]),
            "share": num(d["share"]),
            "launches": int(num(d["launches"])),
            "regs": int(num(d["regs"])) if num(d.get("regs", "")) is not None else None,
            "occ": float(occ[0]) if occ else None,
            "occ_theory": float(occ[1]) if len(occ) > 1 else None,
            "sm_pct": num(d.get("SM %", "")),
            "mem_pct": num(d.get("mem %", "")),
            "dram_pct": num(d.get("DRAM %", "")),
            "l1_hit": float(hit[0]) if hit else None,
            "l2_hit": float(hit[1]) if len(hit) > 1 else None,
            "bound": bound,
            "waves": float(waves.group(1)) if waves else None,
            "stall": stall.group(1) if stall else None,
            "rule": d.get("top NVIDIA rule (its est. speedup)", ""),
        }
        k["us_per_launch"] = round(k["us"] / k["launches"], 2) if k["launches"] else None
        if "alone µs" in d:
            k["alone_us"] = num(d["alone µs"])
            k["unstamped"] = int(num(d.get("unstamped", "")) or 0)
        row["kernels"].append(k)
    if not row["kernels"]:
        raise ValueError(f"{row['row']}: no kernel rows")
    return row


def parse_hot(text):
    """hot-lines.md of one row -> [{kernel, launch_us, samples, lines: [...]}]."""
    out = []
    cur = None
    for line in text.splitlines():
        m = re.match(r"^## `([^`]+)` \(([\d.]+) µs this launch\)", line)
        if m:
            cur = {"kernel": short(m.group(1)), "launch_us": float(m.group(2)), "samples": None, "lines": []}
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"^(\d+) samples in all", line)
        if m:
            cur["samples"] = int(m.group(1))
            continue
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        c = cells(line)
        if c[0].startswith("file:line"):
            continue
        loc = c[0].strip("`")
        m = re.match(r"^(.*):(\d+)$", loc)
        path, ln = (m.group(1), int(m.group(2))) if m else (loc, None)
        stall = c[3] if len(c) > 3 else ""
        cur["lines"].append({
            "file": os.path.basename(path),
            "path": path,
            "line": ln,
            "samples_pct": num(c[1]),
            "inst_pct": num(c[2]) if len(c) > 2 else None,
            "stall": stall,
            "source": c[4] if len(c) > 4 else "",
        })
    return out


def load(tag_dir):
    rows = []
    for name in sorted(os.listdir(tag_dir)):
        d = os.path.join(tag_dir, name)
        kp = os.path.join(d, "kernels.md")
        if not os.path.isfile(kp):
            continue
        row = parse_kernels(open(kp, encoding="utf-8").read())
        hp = os.path.join(d, "hot-lines.md")
        row["hot"] = parse_hot(open(hp, encoding="utf-8").read()) if os.path.isfile(hp) else []
        fam = {f: 0.0 for f in FAMILIES}
        for k in row["kernels"]:
            fam[k["family"]] += k["share"]
        row["families"] = {f: round(v, 2) for f, v in fam.items()}
        row["dominant"] = max(FAMILIES, key=lambda f: fam[f])
        # Share of the frame's kernel time by what the hot kernels' listed lines stall on.
        st = {s: 0.0 for s in STALLS}
        share = {k["name"]: k["share"] for k in row["kernels"]}
        for h in row["hot"]:
            for ln in h["lines"]:
                s = ln["stall"] if ln["stall"] in STALLS else "other"
                st[s] += share.get(h["kernel"], 0.0) * (ln["samples_pct"] or 0.0) / 100.0
        row["stalls"] = {s: round(v, 2) for s, v in st.items()}
        row["hot_cover"] = round(sum(share.get(h["kernel"], 0.0) for h in row["hot"]), 2)
        rows.append(row)
    if not rows:
        raise SystemExit(f"profile_viz: no rows with kernels.md under {tag_dir}")
    rows.sort(key=lambda r: (FAMILIES.index(r["dominant"]), r["kernel_us"], r["row"]))
    hw, backend = "", ""
    hp = os.path.join(tag_dir, "hardware.md")
    if os.path.isfile(hp):
        text = open(hp, encoding="utf-8").read()
        m = re.search(r"^([^\n,]+), [\d.]+, (\d+) MiB", text, re.M)
        hw = f"{m.group(1)}, {int(m.group(2)) // 1024} GB" if m else ""
        m = re.search(r"^device: (.+)$", text, re.M)
        hw = m.group(1).strip() if m else hw
        m = re.search(r"^backend: (.+)$", text, re.M)
        backend = m.group(1).strip() if m else ("CUDA" if "Nsight" in text else "")
    counters = any(k["regs"] is not None or k["occ"] is not None for r in rows for k in r["kernels"])
    hot = any(r["hot"] for r in rows)
    return {"tag": os.path.basename(os.path.normpath(tag_dir)), "hardware": hw, "backend": backend or "GPU",
            "counters": counters, "hot_lines": hot, "families": FAMILIES,
            "stalls": STALLS, "stall_names": STALL_NAMES, "rows": rows}


def key(name):
    """A kernel's name across backends: CUDA's indirect launches run `{entry}_gs`."""
    return name[:-3] if name.endswith("_gs") else name


def r4(x):
    return None if x is None else float(f"{x:.4g}")


def compare(a, b):
    """`a` (this run) against `b` (another backend's run of the same rows): see --compare.
    Ratios are a's time over b's; a kernel's normalised ratio is its ratio over its row's
    (1: as the two GPUs differ on the whole row). Deterministic: every list is sorted."""
    bmap = {r["row"]: r for r in b["rows"]}
    common = [r for r in a["rows"] if r["row"] in bmap]
    renamed = sorted({k["name"] for r in b["rows"] + a["rows"] for k in r["kernels"] if key(k["name"]) != k["name"]})

    def merged(r):
        out = {}
        for k in r["kernels"]:
            m = out.setdefault(key(k["name"]), {"us": 0.0, "launches": 0, "share": 0.0, "unstamped": 0, "family": family(key(k["name"]))})
            m["unstamped"] += k.get("unstamped", 0)
            m["us"] += k["us"]
            m["launches"] += k["launches"]
            m["share"] += k["share"]
        return out

    rows, in_a, in_b, cells = [], set(), set(), []
    for ra in common:
        rb = bmap[ra["row"]]
        ka, kb = merged(ra), merged(rb)
        in_a |= set(ka)
        in_b |= set(kb)
        ratio = ra["kernel_us"] / rb["kernel_us"] if rb["kernel_us"] else None
        rank_a = {n: i + 1 for i, n in enumerate(sorted(ka, key=lambda n: (-ka[n]["share"], n)))}
        rank_b = {n: i + 1 for i, n in enumerate(sorted(kb, key=lambda n: (-kb[n]["share"], n)))}
        kern = []
        for n in sorted(set(ka) | set(kb)):
            x, y = ka.get(n), kb.get(n)
            c = {"name": n, "family": family(n),
                 "a_us": r4(x["us"]) if x else None, "b_us": r4(y["us"]) if y else None,
                 "a_share": r4(x["share"]) if x else None, "b_share": r4(y["share"]) if y else None,
                 "a_launches": x["launches"] if x else 0, "b_launches": y["launches"] if y else 0,
                 "a_rank": rank_a.get(n), "b_rank": rank_b.get(n), "ratio": None, "norm": None,
                 # (Launches the backend did not time: Metal's empty indirect dispatches.
                 # Their neighbours' times are then less certain.)
                 "a_unstamped": x["unstamped"] if x else 0, "b_unstamped": y["unstamped"] if y else 0}
            if x and y and x["us"] > 0 and y["us"] > 0 and ratio:
                c["ratio"] = r4(x["us"] / y["us"])
                c["norm"] = r4(x["us"] / y["us"] / ratio)
                cells.append((ra["row"], c, ratio))
            kern.append(c)
        diff = [c["name"] for c in kern if c["a_launches"] != c["b_launches"]]
        fam = {f: r4(ra["families"][f] - rb["families"][f]) for f in FAMILIES}
        rows.append({"row": ra["row"], "a_us": ra["kernel_us"], "b_us": rb["kernel_us"], "ratio": r4(ratio),
                     "a_frame_us": ra.get("frame_us"), "b_span_us": rb["span_us"],
                     "a_launches": ra["launches"], "b_launches": rb["launches"], "launch_diff": diff,
                     "families": fam, "kernels": kern})

    def slow(on_a):
        agg = {}
        for row, c, ratio in cells:
            n = c["norm"]
            if (n > 1) != on_a or n == 1:
                continue
            share = c["a_share"] if on_a else c["b_share"]
            # (The excess over what the row's ratio predicts, on the slow backend.)
            stake = c["a_us"] - c["b_us"] * ratio if on_a else c["b_us"] - c["a_us"] / ratio
            score = abs(math.log2(n)) * share
            g = agg.setdefault(c["name"], {"name": c["name"], "family": c["family"], "score": 0.0, "stake_us": 0.0, "rows": []})
            g["score"] += score
            g["stake_us"] += stake
            g["rows"].append({"row": row, "norm": c["norm"], "stake_us": r4(stake), "share": share,
                              "unstamped": c["a_unstamped"] + c["b_unstamped"]})
        out = sorted(agg.values(), key=lambda g: (-g["score"], g["name"]))[:8]
        for g in out:
            g["score"], g["stake_us"] = r4(g["score"]), r4(g["stake_us"])
            g["rows"].sort(key=lambda x: (-x["stake_us"], x["row"]))
        return out

    return {"tag": b["tag"], "backend": b["backend"], "hardware": b["hardware"], "rows": rows,
            "missing": sorted(r["row"] for r in a["rows"] if r["row"] not in bmap),
            "only_a": sorted(in_a - in_b), "only_b": sorted(in_b - in_a), "renamed": renamed,
            "slow_a": slow(True), "slow_b": slow(False)}


def check(data):
    """Faults in the parsed data, as text lines (none: the charts can be trusted)."""
    bad = []
    for r in data["rows"]:
        s = sum(k["us"] for k in r["kernels"])
        if abs(s - r["kernel_us"]) > max(2.0, 0.005 * r["kernel_us"]):
            bad.append(f"{r['row']}: kernel times sum to {s:.0f} µs, the header says {r['kernel_us']} µs")
        p = sum(k["share"] for k in r["kernels"])
        if abs(p - 100.0) > 0.6:
            bad.append(f"{r['row']}: shares sum to {p:.1f} %")
        n = sum(k["launches"] for k in r["kernels"])
        if n != r["launches"]:
            bad.append(f"{r['row']}: kernels' launches sum to {n}, the header says {r['launches']}")
        names = {k["name"] for k in r["kernels"]}
        for h in r["hot"]:
            if h["kernel"] not in names:
                bad.append(f"{r['row']}: hot kernel {h['kernel']} is not in kernels.md")
            t = sum(l["samples_pct"] or 0 for l in h["lines"])
            if t > 100.5:
                bad.append(f"{r['row']}: {h['kernel']} hot lines sum to {t:.1f} % of samples")
        for k in r["kernels"]:
            if k["occ"] is not None and k["occ_theory"] is not None and k["occ"] > k["occ_theory"] + 1.0:
                bad.append(f"{r['row']}: {k['name']} occupancy {k['occ']} above its theoretical {k['occ_theory']}")
            if k.get("unstamped", 0) > k["launches"]:
                bad.append(f"{r['row']}: {k['name']} has more unstamped launches than launches")
        if "kernel_min_us" in r and not r["kernel_min_us"] <= r["kernel_med_us"] <= r["kernel_max_us"]:
            bad.append(f"{r['row']}: repetitions' kernel times out of order (min, median, max)")
        if "alone_us" in r and any("alone_us" in k for k in r["kernels"]):
            a = sum(k["alone_us"] for k in r["kernels"])
            if abs(a - r["alone_us"]) > max(2.0, 0.005 * r["alone_us"]):
                bad.append(f"{r['row']}: alone times sum to {a:.0f} µs, the header says {r['alone_us']} µs")
    c = data.get("compare")
    if c:
        for r in c["rows"]:
            if r["ratio"] is not None and abs(r["ratio"] * r["b_us"] - r["a_us"]) > 0.001 * r["a_us"] + 1:
                bad.append(f"compare {r['row']}: ratio {r['ratio']} is not {r['a_us']} / {r['b_us']}")
            for k in r["kernels"]:
                if k["norm"] is not None and abs(k["norm"] * r["ratio"] - k["ratio"]) > 0.002 * k["ratio"]:
                    bad.append(f"compare {r['row']}: {k['name']} normalised ratio does not match its parts")
        names = {k["name"] for r in c["rows"] for k in r["kernels"]}
        if set(c["only_a"]) & set(c["only_b"]) or not set(c["only_a"]) | set(c["only_b"]) <= names:
            bad.append("compare: the one-backend kernel lists are inconsistent")
    return bad


def render(data, fragment=False):
    here = os.path.dirname(os.path.abspath(__file__))
    tpl = open(os.path.join(here, "profile_viz.template.html"), encoding="utf-8").read()
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    body = tpl.replace("__TAG__", html.escape(data["tag"])).replace("__BACKEND__", html.escape(data["backend"]))
    body = body.replace("/*__DATA__*/null", blob)
    if fragment:
        return body
    return "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n" \
           "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n</head>\n<body>\n" + body + "</body>\n</html>\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tag_dir")
    ap.add_argument("-o", "--out")
    ap.add_argument("--fragment", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--compare", metavar="OTHER_TAG_DIR")
    a = ap.parse_args(argv)
    data = load(a.tag_dir)
    bad = []
    if a.compare:
        other = load(a.compare)
        bad += [f"{other['tag']}: {b}" for b in check(other)]
        data["compare"] = compare(data, other)
    bad = check(data) + bad
    for b in bad:
        print(f"profile_viz: CHECK {b}", file=sys.stderr)
    if a.check and bad:
        return 1
    out = a.out or os.path.join(a.tag_dir, "report.fragment.html" if a.fragment else "report.html")
    open(out, "w", encoding="utf-8").write(render(data, a.fragment))
    if a.json:
        open(a.json, "w", encoding="utf-8").write(json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False) + "\n")
    print(f"profile_viz: {len(data['rows'])} rows, {len(bad)} check fault(s) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
