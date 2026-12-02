#!/usr/bin/env python3
"""Turn a perf-scaling run into data.json, insights.md, report.html and report.png.

    python3 tools/perf-scaling/analyze.py out/perf-scaling/TAG [--compare out/perf-scaling/OLD]

Reads what tools/perf-scaling/run.sh wrote: metal/<sweep>/*.json (metal_profile: the
lockstep step, the phase split, the kernel replay) and vehicles.log (the scenario
matrix with PROFILE_SPLIT=1). The insights are computed, not written by hand, so they
stay true when the numbers move. How to read them: the analyzing-performance-scaling skill.
"""
import glob, html, json, os, re, shutil, subprocess, sys

FRAME_60, FRAME_120 = 1000 / 60, 1000 / 120
HEADROOM = 0.5          # physics within half the frame leaves room for drawing and spikes
TAIL_THREADS = 10_000   # a colour dispatch smaller than this cannot fill the GPU (40 cores)
NOISE = (0.05, 0.05)    # a change counts past 5 % and 0.05 ms (the scenario matrix's)
# Rigid steps are not reproducible: two runs of one commit differed by 5-18 % (60 % for a
# pile's first steps), while the vehicle rows agreed within 2 %. Rigid rows need 20 %.
RIGID_NOISE = 0.20
HERE = os.path.dirname(os.path.abspath(__file__))

PHASES = [("broadphase", "Broadphase", "#8fb4e8"), ("narrowphase", "Narrowphase + contact copies", "#eda100"),
          ("warm", "Warm start", "#b7a36a"), ("graph+", "Graph, colouring, topology", "#b4b2a9"),
          ("primal", "Primal solve: big colours", "#2a78d6"), ("primal_tail", "Primal solve: small-colour tail", "#e34948"),
          ("dual", "Dual solve", "#6250d6"), ("sleep", "Sleep / islands", "#e87ba4")]
VCATS = [("step", "Car step: beams and their responses", "#2a78d6"), ("surface", "Surface contact passes", "#1baf7a"),
         ("self", "Self-collision tests", "#e87ba4"), ("tests", "Car-against-car tests", "#eda100"),
         ("levels", "Car-against-car resolution (levels)", "#e34948"), ("barriers", "Barriers between passes", "#b4b2a9")]


def med(x):
    return x["median"] if isinstance(x, dict) else x


def replay_ops(d):
    def find(o):
        if isinstance(o, dict):
            for v in o.values():
                if isinstance(v, list) and v and isinstance(v[0], dict) and "kernel" in v[0]:
                    return v
                r = find(v)
                if r:
                    return r
    return [o for o in (find(d.get("replay", {})) or []) if not o.get("empty")]


def kernel_group(o):
    k = o["kernel"]
    if k.startswith("solve_primal"):
        return "colour tail" if o["threads"] < TAIL_THREADS else "primal big colours"
    if "copy" in k:
        return "contact list copies"
    for pre, g in (("solve_dual", "dual solve"), ("sleep", "sleep / islands"), ("broadphase", "broadphase"),
                   ("narrowphase", "narrowphase"), ("contact_hash", "contact hash"), ("csr_", "contact graph")):
        if k.startswith(pre):
            return g
    return "other"


def rigid(path):
    d = json.load(open(path))
    m = d["meta"]
    gpu = med(d["lockstep"]["gpu_ms"])
    ph = {p["phase"]: med(p["ms"]) for p in d.get("phases", [])}
    total = sum(ph.values()) or 1
    ph = {k: v * gpu / total for k, v in ph.items()}  # phase shares, scaled to the one-pass step
    ops = replay_ops(d)
    groups = {}
    for o in ops:
        groups[kernel_group(o)] = groups.get(kernel_group(o), 0) + o["median_ms"]
    prim = groups.get("colour tail", 0) + groups.get("primal big colours", 0)
    if "primal" in ph and prim:
        ph["primal_tail"] = ph["primal"] * groups.get("colour tail", 0) / prim
        ph["primal"] -= ph["primal_tail"]
    ph["graph+"] = sum(ph.pop(k, 0) for k in ("graph", "coloring", "topology", "tail"))
    tail_ops = [o for o in ops if kernel_group(o) == "colour tail"]
    return dict(scene=m["scene"], bodies=m["bodies"], awake=m.get("awake_after_timing") or 0,
                contacts=m.get("contacts_after_timing") or 0, gpu=gpu, phases=ph, groups=groups,
                iso_sum=sum(o["median_ms"] for o in ops), tail_dispatches=len(tail_ops),
                tail_us=sorted(o["median_ms"] * 1e3 for o in tail_ops),
                colours=[[o["threads"], round(o["median_ms"] * 1e3, 1)]
                         for o in sorted((o for o in ops if o["kernel"].startswith("solve_primal")), key=lambda o: o.get("index", 0))])


def jsons(d):
    return [f for f in sorted(glob.glob(os.path.join(d, "*.json")))
            if not f.endswith(("index.json", ".trace.json"))]


def vcat(k):
    if k == "between passes":
        return "barriers"
    if k.startswith("explicit_surface"):
        return "surface"
    if k in ("explicit self step", "explicit split member", "explicit wide") or k.startswith("explicit_beams_wide"):
        return "step"   # a car's whole step: `self step` is NOT the self-collision tests
    if k.startswith("explicit self"):
        return "self"
    if k == "explicit split levels" or k.startswith("explicit levels'"):
        return "levels"
    return "tests"


def vehicles(path):
    rows, row = {}, None
    if not os.path.exists(path):
        return rows
    for line in open(path):
        m = re.match(r"^((?:apart|clash|pile)\d+)\s+yes\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            row = m.group(1)
            rows[row] = {"ms": float(m.group(3)), "raw": {}, "inflation": None}
            continue
        if row is None:
            continue
        m = re.match(r"^\s{9}(\S.*?)\s{2,}([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)%", line)
        b = re.match(r"^\s{9}between passes\s+([\d.]+)", line)
        t = re.search(r"the timing adds ([+-][\d.]+) ms \(([+-][\d.]+) %\)", line)
        if b:
            rows[row]["raw"]["between passes"] = float(b.group(1))
        elif m and not m.group(1).startswith(("(empty", "=")):
            rows[row]["raw"][m.group(1)] = float(m.group(2))
        if t:
            rows[row]["inflation"] = float(t.group(2))
    for v in rows.values():
        c = {}
        for k, ms in v["raw"].items():
            c[vcat(k)] = c.get(vcat(k), 0) + ms
        total = sum(c.values()) or 1
        v["cats"] = {g: ms * v["ms"] / total for g, ms in c.items()}  # shares of the untimed frame
    return rows


def load(out):
    D = {"rigid": [rigid(f) for f in jsons(os.path.join(out, "metal", "rigid"))], "settle": [], "cars": []}
    D["rigid"].sort(key=lambda r: r["bodies"])
    for d in sorted(glob.glob(os.path.join(out, "metal", "settle-w*")), key=lambda p: int(p.rsplit("w", 1)[1])):
        for f in jsons(d):
            r = rigid(f)
            r["warm"] = int(d.rsplit("w", 1)[1])
            D["settle"].append(r)
    for f in jsons(os.path.join(out, "metal", "cars")):
        d = json.load(open(f))
        ks = {}
        for o in replay_ops(d):
            ks[o["kernel"]] = ks.get(o["kernel"], 0) + o["median_ms"]
        D["cars"].append(dict(n=d["meta"]["vehicles"], gpu=med(d["lockstep"]["gpu_ms"]), kernels=ks))
    D["cars"].sort(key=lambda r: r["n"])
    D["vehicles"] = vehicles(os.path.join(out, "vehicles.log"))
    fp = os.path.join(out, "failures.txt")
    D["failures"] = [l.strip() for l in open(fp)] if os.path.exists(fp) else []
    return D


def fit(rows):
    """Least squares ms = a + b * awake/1k + c * contacts/1k (3x3 normal equations)."""
    X = [[1, r["awake"] / 1e3, r["contacts"] / 1e3] for r in rows]
    y = [r["gpu"] for r in rows]
    A = [[sum(x[i] * x[j] for x in X) for j in range(3)] + [sum(x[i] * t for x, t in zip(X, y))] for i in range(3)]
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(A[r][i]))
        A[i], A[p] = A[p], A[i]
        if abs(A[i][i]) < 1e-12:
            return None
        for r in range(3):
            if r != i:
                f = A[r][i] / A[i][i]
                A[r] = [a - f * b for a, b in zip(A[r], A[i])]
    c = [A[i][3] / A[i][i] for i in range(3)]
    pred = [sum(a * b for a, b in zip(c, x)) for x in X]
    mean = sum(y) / len(y)
    ss = sum((t - mean) ** 2 for t in y) or 1
    r2 = 1 - sum((t - p) ** 2 for t, p in zip(y, pred)) / ss
    return c, r2


def status(ms, frame):
    s = ms / frame
    return f"{s:.0%} " + ("headroom" if s <= HEADROOM else "tight" if s <= 1 else "**over**")


def insights(D):
    L, top = [], []
    budget = [(r["scene"] + " (rigid step)", r["gpu"], True) for r in D["rigid"]]
    nice = {"apart": "cars apart", "clash": "cars head-on", "pile": "cars piled up"}
    for k, v in D["vehicles"].items():
        kind, n = re.match(r"([a-z]+)(\d+)", k).groups()
        budget.append((f"{n} {nice[kind]} (full fidelity)", v["ms"], False))
    budget += [(f"{c['n']} car{'s' * (c['n'] > 1)} apart (bare, no surface contact)", c["gpu"], False) for c in D["cars"]]
    over = [b for b in budget if b[1] > FRAME_60 * HEADROOM]
    L.append("## Frame budget\n\nGPU ms per 1/60 s of simulated time (one rigid step, or one vehicle frame of "
             "33–34 steps at 2 kHz), against the 16.7 ms of real time it simulates; headroom here means at most "
             f"{HEADROOM:.0%}. At 120 Hz a vehicle frame simulates half as long, so its share is the same; a rigid "
             "scene stepped once a 120 Hz frame (dt 1/120) has double the share.\n")
    L.append("| Scenario | ms | share of real time | rigid, one step a 120 Hz frame |\n|---|---|---|---|")
    for name, ms, is_rigid in sorted(budget, key=lambda b: -b[1]):
        L.append(f"| {name} | {ms:.2f} | {status(ms, FRAME_60)} | {status(ms, FRAME_120) if is_rigid else '-'} |")
    if over:
        worst = max(over, key=lambda b: b[1])
        top.append(f"{len(over)} of {len(budget)} scenarios leave no headroom at 60 Hz; the worst is "
                   f"{worst[0]} at {worst[1]:.1f} ms ({worst[1] / FRAME_60:.1f}× the frame).")
    if D["rigid"]:
        L.append("\n## Rigid bodies\n")
        big = max(D["rigid"], key=lambda r: r["gpu"])
        g = sorted(big["groups"].items(), key=lambda kv: -kv[1])
        iso = big["iso_sum"] or 1
        L.append(f"Where {big['scene']}'s {big['gpu']:.2f} ms step goes (each dispatch alone; they sum to "
                 f"{iso:.2f} ms, so read shares): " + ", ".join(f"{k} {v / iso:.0%}" for k, v in g[:6]) + ".")
        copies = big["groups"].get("contact list copies", 0) / iso
        if copies > 0.15:
            top.append(f"Copying contact lists is {copies:.0%} of {big['scene']}'s step: data movement, not "
                       "physics. Swapping or updating the lists in place would remove it losslessly.")
        tails = [(r["scene"], r["groups"].get("colour tail", 0), r["tail_dispatches"], r["iso_sum"])
                 for r in D["rigid"] if r["tail_dispatches"]]
        if tails:
            us = sorted(u for r in D["rigid"] for u in r["tail_us"])
            L.append(f"\nThe primal solve's small-colour tail (colour dispatches under {TAIL_THREADS:,} threads, too few "
                     f"to fill the GPU): median {us[len(us) // 2]:.0f} µs per dispatch. Per scene: " +
                     ", ".join(f"{n} {ms:.2f} ms in {k} dispatches ({ms / (iso or 1):.0%})" for n, ms, k, iso in tails) + ".")
            n, ms, k, iso = max(tails, key=lambda t: t[1] / (t[3] or 1))
            if ms / (iso or 1) > 0.1:
                top.append(f"The colour solve's small-colour tail is {ms / iso:.0%} of {n}'s step ({k} dispatches, "
                           f"median {us[len(us) // 2]:.0f} µs each, too small to fill the GPU): dependent round trips, "
                           "not work. Merging the tail into one persistent dispatch is lossless.")
        f = fit(D["rigid"])
        if f:
            (a, b, c), r2 = f
            L.append(f"\nFitted over the scenes: step ≈ {a:.2f} ms + {b * 1e3:.1f} ns per awake body + "
                     f"{c * 1e3:.1f} ns per contact (R² {r2:.2f}; a rough guide, scenes differ in shape and solver "
                     "work per contact).")
    for scene in sorted({r["scene"] for r in D["settle"]}):
        s = [r for r in D["settle"] if r["scene"] == scene]
        if len(s) < 2:
            continue
        a0, a1 = s[0], s[-1]
        L.append(f"\n**{scene} over time** (steps {a0['warm']}→{a1['warm']}): awake {a0['awake']:,}→{a1['awake']:,}, "
                 f"contacts {a0['contacts']:,}→{a1['contacts']:,}, step {a0['gpu']:.2f}→{a1['gpu']:.2f} ms.")
        asleep = 1 - a1["awake"] / max(a0["awake"], 1)
        saved = 1 - a1["gpu"] / max(a0["gpu"], 1e-9)
        same_contacts = abs(a1["contacts"] / max(a0["contacts"], 1) - 1) < 0.3
        if asleep > 0.5 and same_contacts and saved < 0.75 * asleep:
            top.append(f"Sleep saves less than it should: {scene} put {asleep:.0%} of its bodies to sleep but "
                       f"its step fell only {saved:.0%} ({a0['gpu']:.2f}→{a1['gpu']:.2f} ms); its "
                       f"{a1['contacts']:,} contacts are still processed every step.")
        peak = max(s, key=lambda r: r["contacts"])
        if peak["contacts"] > 4 * max(a0["contacts"], 1):
            top.append(f"Contacts drive cost at a fixed body count: {scene} went from {a0['contacts']:,} to "
                       f"{peak['contacts']:,} contacts and {a0['gpu']:.2f} to {peak['gpu']:.2f} ms a step.")
    if D["cars"]:
        L.append("\n## Vehicles apart, bare (native Metal, surface contact off)\n")
        cs = D["cars"]
        L.append(", ".join(f"{c['n']}: {c['gpu']:.2f}" for c in cs) + " ms per frame.")
        jumps = [(a, b) for a, b in zip(cs, cs[1:]) if b["gpu"] > a["gpu"] * 1.25]
        if jumps:
            L.append("Cost rises in steps, not a slope: " + ", ".join(
                f"{a['n']}→{b['n']} cars +{b['gpu'] / a['gpu'] - 1:.0%}" for a, b in jumps) +
                ". A flat stretch is idle GPU cores taking the new cars; a step is a new wave (or a path change).")
        if len(cs) > 1 and cs[1]["gpu"] > cs[0]["gpu"] * 1.25:
            top.append(f"Two cars apart cost {cs[1]['gpu'] / cs[0]['gpu'] - 1:.0%} more than one: cars that never "
                       "touch run the contact kernel (see the solo-singletons switch).")
    if D["vehicles"]:
        L.append("\n## Vehicles at full fidelity (wgpu on Metal, surface contact on)\n")
        L.append("| Row | ms | per car | biggest cost | timing inflation |\n|---|---|---|---|---|")
        names = dict((k, n) for k, n, _ in VCATS)
        for k, v in D["vehicles"].items():
            n = int(re.sub(r"\D", "", k))
            g, ms = max(v["cats"].items(), key=lambda kv: kv[1]) if v["cats"] else ("-", 0)
            infl = v["inflation"]
            flag = f"{infl:+.0f} %" + (" (split approximate)" if infl and abs(infl) > 30 else "") if infl is not None else "-"
            L.append(f"| {k} | {v['ms']:.2f} | {v['ms'] / n:.2f} | {names.get(g, g)} {ms / v['ms']:.0%} | {flag} |")
        lv = [(k, v["cats"].get("levels", 0), v["ms"]) for k, v in D["vehicles"].items()]
        worst = max(lv, key=lambda t: t[1])
        if worst[1] > 0.3 * worst[2]:
            top.append(f"Car-against-car resolution by levels is {worst[1]:.1f} of {worst[2]:.1f} ms in {worst[0]}: "
                       "many dependent rounds with little work each, the vehicles' version of the colour tail.")
        one = D["vehicles"].get("apart1")
        if one and D["cars"]:
            top.append(f"One full-fidelity car costs {one['ms']:.2f} ms a frame against {D['cars'][0]['gpu']:.2f} ms "
                       "bare: per-car fixed cost is the first lever for every vehicle goal (bound it with a kernel replay).")
    skipped = [f for f in D["failures"] if "every body sleeps" in f]
    failed = [f for f in D["failures"] if f not in skipped]
    if failed:
        L.append("\n## Failures\n")
        L += [f"- {f}" for f in failed]
        top.append(f"{len(failed)} scene(s) failed: " + "; ".join(failed) + ". A failure is a finding, not noise.")
    if skipped:
        L.append("\n## Skipped (every body asleep: nothing to time)\n")
        L += [f"- {f.split(':')[0]}" for f in skipped]
    return top, L


def compare(D, old):
    def flat(D):
        m = {f"rigid {r['scene']}": r["gpu"] for r in D["rigid"]}
        m.update({f"cars {c['n']}": c["gpu"] for c in D["cars"]})
        m.update({f"vehicles {k}": v["ms"] for k, v in D["vehicles"].items()})
        m.update({f"settle {r['scene']} step {r['warm']}": r["gpu"] for r in D["settle"]})
        return m
    a, b = flat(old), flat(D)
    D["compare"] = [[k, round(a[k], 3), round(b[k], 3)] for k in sorted(set(a) & set(b))]
    L = ["\n## Against the earlier run\n", f"Marked past {NOISE[0]:.0%} and {NOISE[1]} ms; rigid rows past "
         f"{RIGID_NOISE:.0%} (their run-to-run spread). Confirm a rigid change with a second run.\n",
         "| Scenario | before | now | change |", "|---|---|---|---|"]
    for k in sorted(set(a) & set(b)):
        d = b[k] - a[k]
        rel = RIGID_NOISE if k.startswith(("rigid", "settle")) else NOISE[0]
        mark = "" if abs(d) <= NOISE[1] or abs(d) <= rel * a[k] else (" **slower**" if d > 0 else " faster")
        L.append(f"| {k} | {a[k]:.2f} | {b[k]:.2f} | {d / a[k]:+.0%}{mark} |")
    return L


def render(out, D, top):
    tpl = open(os.path.join(HERE, "report-template.html")).read()
    def ph(r):
        return [round(r["phases"].get(k, 0), 3) for k, _, _ in PHASES]
    data = {
        "PH": [list(p) for p in PHASES], "VC": [list(c) for c in VCATS],
        "RIGID": {"labels": [f"{r['scene']}|{r['awake']:,} awake · {r['contacts']:,} contacts" for r in D["rigid"]],
                  "data": [ph(r) for r in D["rigid"]]},
        "SETTLE": {s: {"labels": [f"step {r['warm']}|{r['awake'] / 1e3:.1f}k awake|{r['contacts'] / 1e3:.0f}k contacts"
                                  for r in D["settle"] if r["scene"] == s],
                       "data": [ph(r) for r in D["settle"] if r["scene"] == s]}
                   for s in sorted({r["scene"] for r in D["settle"]})},
        "CARS": {"labels": [str(c["n"]) for c in D["cars"]],
                 "step": [round(sum(v for k, v in c["kernels"].items() if "vv" not in k), 3) for c in D["cars"]],
                 "vv": [round(sum(v for k, v in c["kernels"].items() if "vv" in k), 3) for c in D["cars"]]},
        "VEH": {"labels": list(D["vehicles"]), "data": [[round(v["cats"].get(k, 0), 3) for k, _, _ in VCATS]
                                                       for v in D["vehicles"].values()]},
        "TOP": [html.escape(t) for t in top],
        "BIG": (lambda r: {"scene": r["scene"], "gpu": r["gpu"], "iso": r["iso_sum"],
                           "groups": sorted(([k, round(v, 3)] for k, v in r["groups"].items()), key=lambda kv: -kv[1]),
                           "colours": r["colours"], "tail": TAIL_THREADS})(max(D["rigid"], key=lambda r: r["gpu"]))
               if D["rigid"] else None,
        "CMP": D.get("compare", []),
    }
    page = tpl.replace("/*DATA*/null", json.dumps(data))
    path = os.path.join(out, "report.html")
    open(path, "w").write(page)
    chrome = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                               shutil.which("google-chrome") or "", shutil.which("chromium") or "") if c and os.path.exists(c)), None)
    if chrome:
        h = 600 + (700 if D["rigid"] else 0) + 22 * len(D.get("compare", [])) + 38 * len(D["rigid"]) + 32 * len(D["vehicles"]) + 24 * len(top) + (440 if D["settle"] else 0) + (320 if D["cars"] else 0)
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size=960,{h}", "--virtual-time-budget=5000",
                        f"--screenshot={os.path.join(out, 'report.png')}", "file://" + path],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = os.path.abspath(sys.argv[1])
    D = load(out)
    top, body = insights(D)
    if "--compare" in sys.argv:
        old = sys.argv[sys.argv.index("--compare") + 1]
        body += compare(D, load(os.path.abspath(old)))
    json.dump(D, open(os.path.join(out, "data.json"), "w"), indent=1)
    md = ["# Performance scaling: " + os.path.basename(out), "", "## Top findings", ""]
    md += [f"{i}. {t}" for i, t in enumerate(top, 1)] + [""] + body
    open(os.path.join(out, "insights.md"), "w").write("\n".join(md) + "\n")
    render(out, D, top)
    print("\n".join(md[:4 + len(top)]))
    print(f"\nwrote {out}/insights.md, report.html" + (", report.png" if os.path.exists(os.path.join(out, "report.png")) else ""))


if __name__ == "__main__":
    main()
