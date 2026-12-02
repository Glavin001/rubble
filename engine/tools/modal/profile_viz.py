#!/usr/bin/env python3
"""profile_viz.py: one HTML report of a profile-mode run (PROFILE=1, README "Profile mode").

    profile_viz.py TAG_DIR [-o FILE] [--fragment] [--json FILE] [--check]

Reads every row under TAG_DIR (out/modal-profile/TAG/ROW/{kernels.md,hot-lines.md}) and
writes TAG_DIR/report.html: a self-contained page (data embedded, no network, no
libraries) with

  1. where each row's kernel time goes, by kernel family (100 % bars);
  2. the kernel x row share matrix;
  3. launches a frame, time a launch and the GPU's idle share;
  4. registers against occupancy, every kernel;
  5. what the hot kernels stall on (Nsight Compute's source counters);
  6. a row's kernels and hot lines in full, and both halves of its A/B.

`gpu_run.sh` runs it after a profile-mode download (through `profile_query.py finish`),
so every run has its report. The same input gives the same bytes: nothing in the page
depends on the clock or on dictionary order.

  --fragment  no <!doctype>/<html>/<body> wrapper (for publishing as an Artifact)
  --json      also write the parsed data
  --check     verify the parsed data against itself and exit non-zero on a fault:
              each row's kernel times sum to its header's total, its shares to 100 %,
              every hot kernel is one of the row's kernels. Run it before trusting a chart.

Tests: python3 -m unittest tools/modal/test_profile_viz.py (from engine/).
"""
import argparse
import html
import json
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
    hw = ""
    hp = os.path.join(tag_dir, "hardware.md")
    if os.path.isfile(hp):
        m = re.search(r"^([^\n,]+), [\d.]+, (\d+) MiB", open(hp, encoding="utf-8").read(), re.M)
        hw = f"{m.group(1)}, {int(m.group(2)) // 1024} GB" if m else ""
    return {"tag": os.path.basename(os.path.normpath(tag_dir)), "hardware": hw, "families": FAMILIES,
            "stalls": STALLS, "stall_names": STALL_NAMES, "rows": rows}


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
    return bad


def render(data, fragment=False):
    here = os.path.dirname(os.path.abspath(__file__))
    tpl = open(os.path.join(here, "profile_viz.template.html"), encoding="utf-8").read()
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    body = tpl.replace("__TAG__", html.escape(data["tag"])).replace("/*__DATA__*/null", blob)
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
    a = ap.parse_args(argv)
    data = load(a.tag_dir)
    bad = check(data)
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
