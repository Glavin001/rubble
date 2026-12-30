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


ROWPAT = r"((?:apart|clash|pile)\d+|drive|bricks)"
# Surface contact per matrix row: apart and clash are goal rows (on); pile2/8/32 are the
# matrix's default mountain rows and drive/bricks the default scenario rows (both off).
ROWNAME = {"apart": "cars apart", "clash": "cars head-on", "pile": "cars piled up (mountain)",
           "drive": "car driving on flat ground", "bricks": "car into 60 bricks"}


def rowinfo(k):
    """(kind, cars, surface contact on) of a matrix row name."""
    kind = re.match(r"[a-z]+", k).group(0)
    n = int(re.sub(r"\D", "", k) or 1)
    return kind, n, kind in ("apart", "clash")


def rowlabel(k, surf=True):
    kind, n, on = rowinfo(k)
    return f"{n} {ROWNAME[kind]}" + (f" (surface contact {'on' if on else 'off'})" if surf else "")


def vehicles(path):
    rows, row = {}, None
    if not os.path.exists(path):
        return rows
    for line in open(path):
        m = re.match(r"^" + ROWPAT + r"\s+yes\s+([\d.]+)\s+([\d.]+)", line)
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


def ccat(k):
    """Category of a CUDA kernel (engine-cuda's explicit_replay --ab-profile names) in the
    Mac's VCATS. The Mac's labels (vcat(), and GroupOp::label in engine-exec's schedule.rs)
    pair with CUDA's kernel names like this:
      car step   : explicit self step / split member / wide  <-> selfsplit_member_vv, split_member,
                   Wide(n) and explicit_beams_wide_* (each car's WHOLE step, not self-collision tests)
      self tests : self walk / pairs / members' hits          <-> selfsplit_list / walk / pairs / rest,
                   wide_tris / wide_hits
      car-car tests: fleet *, vv *, split begin / front / tests <-> split_fleet*, split_tests, vv_*, Vv(n)
      levels     : split levels, levels' *                    <-> split_group (CUDA's one kernel for the
                   group passes, dominated by the levels part 4), *levels*, *_lv
    A CUDA name that matches nothing counts as car-against-car tests."""
    k = re.sub(r"_wide$", "", k)
    if k.startswith("explicit_surface"):
        return "surface"
    if "levels" in k or k.endswith("_lv") or "grouplv" in k or k == "explicit_beams_split_group":
        return "levels"
    if k.startswith(("explicit_beams_wide_tris", "explicit_beams_wide_hits", "explicit_beams_selfsplit_rest")) \
            or (k.startswith("explicit_beams_selfsplit") and "member" not in k) or k.startswith("explicit_beams_self_"):
        return "self"
    if k.startswith(("explicit_beams_selfsplit_member", "explicit_beams_split_member", "explicit_beams_wide")) \
            or re.match(r"Wide\(\d+\)$", k):
        return "step"
    return "tests"   # explicit_vv_gate, Vv(n), split_tests / fleet*, wheels, anything unnamed


def world_cuda(path):
    """run.sh --world --cuda: per row the World step's GPU median, its parts and whether two
    replays end bit for bit (world_replay's per-row lines)."""
    rows, row = {}, None
    if not os.path.exists(path):
        return rows
    for line in open(path):
        line = re.sub(r"^\[[^\]]*\]\s?", "", line.rstrip("\n"))
        m = re.match(r"^(\w+): \S+ \(vehicle_lab.*\((\d+) vehicles?, (\d+) bodies", line)
        if m:
            row = m.group(1)
            rows[row] = {"vehicles": int(m.group(2)), "bodies": int(m.group(3))}
            continue
        if row is None:
            continue
        m = re.search(r"World step, GPU ms .*median ([\d.]+), p95 ([\d.]+), worst ([\d.]+)", line)
        if m:
            rows[row].update(median=float(m.group(1)), p95=float(m.group(2)), worst=float(m.group(3)))
        m = re.search(r"by part \(medians, GPU ms\): emit ([\d.]+), rigid step ([\d.]+), plan ([\d.]+), explicit frame "
                      r"([\d.]+), loads and status ([\d.]+); frame alone ([\d.]+); the World adds (-?[\d.]+)", line)
        if m:
            rows[row].update(zip(("emit", "rigid", "plan", "frame", "loads", "alone", "adds"), map(float, m.groups())))
        if "a second replay:" in line:
            rows[row]["bit_for_bit"] = "bit for bit" in line.split("a second replay:")[1]
    return {k: v for k, v in rows.items() if "median" in v}


CUDA_BLOCK = re.compile(r"profile at t [\d.]+ \((on|off)\): wall ([\d.]+) ms, GPU ([\d.]+) ms a frame")
CUDA_KERNEL = re.compile(r"^\s+(\S+)\s+([\d.]+) ms\s+[\d.]+x\s+[\d.]+%")
CUDA_ROW = re.compile(r"^" + ROWPAT + r"\s+yes\s+([\d.]+)\s+([\d.]+)")


def cuda_vehicles(path):
    """The CUDA matrix log (PROFILE_SPLIT=1): per row the frame's ms and its kernels by category.
    Both halves (on, off: perf=0 changes nothing) are averaged; kernel shares are scaled to the
    row's frame ms as the Mac's are."""
    rows, row, half = {}, None, None
    if not os.path.exists(path):
        return rows
    for line in open(path):
        line = re.sub(r"^\[[^\]]*\]\s?", "", line.rstrip("\n"))   # the container's row-list prefix
        m = CUDA_ROW.match(line)
        if m:
            row = m.group(1)
            rows[row] = {"ms": float(m.group(3)), "raw": {}, "gpu": None}
            continue
        b = CUDA_BLOCK.search(line)
        if b:
            half = b.group(1)
            if row:
                g = float(b.group(3))
                rows[row]["gpu"] = g if rows[row]["gpu"] is None else (rows[row]["gpu"] + g) / 2
            continue
        k = CUDA_KERNEL.match(line)
        if k and row and half:
            raw = rows[row]["raw"]
            raw[k.group(1)] = raw.get(k.group(1), 0) + float(k.group(2)) / 2
    for v in rows.values():
        c = {}
        for k, ms in v["raw"].items():
            c[ccat(k)] = c.get(ccat(k), 0) + ms
        total = sum(c.values()) or 1
        v["cats"] = {g: ms * v["ms"] / total for g, ms in c.items()}
    return {k: v for k, v in rows.items() if v["raw"]}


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
    D["cuda"] = cuda_vehicles(os.path.join(out, "vehicles-cuda.log"))
    wp = os.path.join(out, "world-cuda.log")
    D["world_cuda"] = world_cuda(wp)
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
    for k, v in D["vehicles"].items():
        budget.append((rowlabel(k), v["ms"], False))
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
                           f"median {us[len(us) // 2]:.0f} µs each, too small to fill the GPU). Each costs one body's "
                           "solve latency, not dispatch overhead: fusing them into one dispatch was measured and does "
                           "not help (primal-tail-colours.md). The levers are fewer colours or a shorter per-body chain.")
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
        L.append("\n## Vehicle matrix rows (wgpu on Metal)\n")
        L.append("Surface contact is ON for apart and clash rows and OFF for pile2/8/32 (the matrix's default "
                 "mountain rows), drive and bricks.\n")
        L.append("| Row | surface contact | ms | per car | biggest cost | timing inflation |\n|---|---|---|---|---|---|")
        names = dict((k, n) for k, n, _ in VCATS)
        for k, v in D["vehicles"].items():
            _, n, on = rowinfo(k)
            g, ms = max(v["cats"].items(), key=lambda kv: kv[1]) if v["cats"] else ("-", 0)
            infl = v["inflation"]
            flag = f"{infl:+.0f} %" + (" (split approximate)" if infl and abs(infl) > 30 else "") if infl is not None else "-"
            L.append(f"| {k} | {'on' if on else 'off'} | {v['ms']:.2f} | {v['ms'] / n:.2f} | {names.get(g, g)} {ms / v['ms']:.0%} | {flag} |")
        lv = [(k, v["cats"].get("levels", 0), v["ms"]) for k, v in D["vehicles"].items()]
        worst = max(lv, key=lambda t: t[1])
        if worst[1] > 0.3 * worst[2]:
            top.append(f"Car-against-car resolution by levels is {worst[1]:.1f} of {worst[2]:.1f} ms in {worst[0]}: "
                       "many dependent rounds with little work each, the vehicles' version of the colour tail.")
        one, drive = D["vehicles"].get("apart1"), D["vehicles"].get("drive")
        if one and drive:
            top.append(f"The same Vehicle Kit midsize sedan costs {one['ms']:.2f} ms a frame with surface contact on (apart1) "
                       f"and {drive['ms']:.2f} ms with it off (the matrix row drive): surface contact is "
                       f"{(one['ms'] - drive['ms']) / one['ms']:.0%} of one car's frame, and the car without it is "
                       "still the per-car fixed cost every vehicle goal pays (bound it with a kernel replay). "
                       "(The bare `cars 1` sweep is a different, parked procedural car with no self-collision: "
                       "not comparable.)")
    both = [k for k in D["vehicles"] if k in D["cuda"]]
    if D["cuda"]:
        L.append("\n## Mac (wgpu on Metal) against Modal T4 (CUDA), the same matrix rows\n")
        L.append("GPU ms per 60 Hz frame (34 steps at 2 kHz), each frame split by kernel kind. **A T4 against an M3 Max, "
                 "through different hosts: timing is directional; read shares and ratios, not the gap as a backend "
                 "verdict.** CUDA categories map from kernel names (`ccat()`; `selfsplit_member_vv` is each car's whole "
                 "step, not self-collision tests). Surface contact: on for apart/clash, off for pile/drive/bricks.\n")
        L.append("| Row | surface | Mac ms | CUDA ms | CUDA / Mac | Mac biggest | CUDA biggest |\n|---|---|---|---|---|---|---|")
        names = dict((k, n.split(":")[0]) for k, n, _ in VCATS)

        def big(v):
            g, ms = max(v["cats"].items(), key=lambda kv: kv[1]) if v["cats"] else ("-", 0)
            return f"{names.get(g, g)} {ms / v['ms']:.0%}"
        for k in D["cuda"]:
            c, m = D["cuda"][k], D["vehicles"].get(k)
            on = "on" if rowinfo(k)[2] else "off"
            L.append(f"| {k} | {on} | {m['ms']:.2f} | {c['ms']:.2f} | {c['ms'] / m['ms']:.2f} | {big(m)} | {big(c)} |"
                     if m else f"| {k} | {on} | - | {c['ms']:.2f} | - | - | {big(c)} |")
        if both:
            ratios = sorted(D["cuda"][k]["ms"] / D["vehicles"][k]["ms"] for k in both)
            same = sum(1 for k in both if max(D["cuda"][k]["cats"], key=D["cuda"][k]["cats"].get)
                       == max(D["vehicles"][k]["cats"], key=D["vehicles"][k]["cats"].get))
            top.append(f"CUDA on a T4 against Metal on the Mac, the same {len(both)} rows: CUDA takes {ratios[0]:.2f} to "
                       f"{ratios[-1]:.2f} times the Mac's frame (median {ratios[len(ratios) // 2]:.2f}); directional only "
                       "(different GPUs and hosts), so compare the shares: both backends' biggest category agrees "
                       f"in {same} of {len(both)} rows.")
    if D["world_cuda"]:
        L.append("\n## The World's own step on CUDA (T4, `run.sh --world --cuda`; directional)\n")
        L.append("One World step (rigid step, coupling, explicit vehicle frame) in GPU ms, medians. The rows are the "
                 "matrix's scenario rows: one car with a few to about 60 rigid bodies, not a rigid-scale scene.\n")
        L.append("| Row | rigid bodies | World step | rigid step | explicit frame | other (emit, plan, loads) | "
                 "frame alone | the World adds | p95 | two replays |\n|---|---|---|---|---|---|---|---|---|---|")
        for k, w in D["world_cuda"].items():
            other = w.get("emit", 0) + w.get("plan", 0) + w.get("loads", 0)
            L.append(f"| {k} | {w['bodies']} | {w['median']:.2f} | {w.get('rigid', 0):.2f} | {w.get('frame', 0):.2f} | "
                     f"{other:.2f} | {w.get('alone', 0):.2f} | {w.get('adds', 0):+.2f} | {w['p95']:.2f} | "
                     f"{'bit for bit' if w.get('bit_for_bit') else 'differ'} |")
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


def cuda_chart(D):
    """Mac and CUDA bars of the same row, one above the other (same stacked categories)."""
    labels, data = [], []
    for k, c in D["cuda"].items():
        m = D["vehicles"].get(k)
        if not m:
            continue
        on = "surface on" if rowinfo(k)[2] else "surface off"
        for tag, v in (("Mac", m), ("CUDA T4", c)):
            labels.append(f"{k} ({on})|Mac" if tag == "Mac" else "CUDA T4")
            data.append([round(v["cats"].get(g, 0), 3) for g, _, _ in VCATS])
    return {"labels": labels, "data": data,
            "note": "Each row twice: Mac (wgpu on Metal) above, Modal T4 (CUDA) below, split by kernel kind (CUDA kernel "
                    "names mapped to the same kinds). A T4 against an M3 Max through different hosts: directional, compare shares."}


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
        "VEH": {"labels": [f"{k}|surface {'on' if rowinfo(k)[2] else 'off'}" for k in D["vehicles"]], "data": [[round(v["cats"].get(k, 0), 3) for k, _, _ in VCATS]
                                                       for v in D["vehicles"].values()]},
        "TOP": [html.escape(t) for t in top],
        "BIG": (lambda r: {"scene": r["scene"], "gpu": r["gpu"], "iso": r["iso_sum"],
                           "groups": sorted(([k, round(v, 3)] for k, v in r["groups"].items()), key=lambda kv: -kv[1]),
                           "colours": r["colours"], "tail": TAIL_THREADS})(max(D["rigid"], key=lambda r: r["gpu"]))
               if D["rigid"] else None,
        "CUDA": cuda_chart(D),
        "CMP": D.get("compare", []),
    }
    page = tpl.replace("/*DATA*/null", json.dumps(data))
    path = os.path.join(out, "report.html")
    open(path, "w").write(page)
    chrome = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                               shutil.which("google-chrome") or "", shutil.which("chromium") or "") if c and os.path.exists(c)), None)
    if chrome:
        h = 600 + (700 if D["rigid"] else 0) + 22 * len(D.get("compare", [])) + 38 * len(D["rigid"]) + 32 * len(D["vehicles"]) + 54 * len(D["cuda"]) + (200 if D["cuda"] else 0) +24 * len(top) + (440 if D["settle"] else 0) + (320 if D["cars"] else 0)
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
