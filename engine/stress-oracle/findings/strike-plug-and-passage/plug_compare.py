"""The plug twin (strike_demand's `plug twin` lines, its bonds.csv and chunks.csv) against
the reference's run of the same scene (strike_demand on Modal, cpu_run.py --demand, whose
record carries the twin's columns too): per verdict the bonds broken in the step against
the reference's breaks within the strike's frame, the chunks each frees near the strike's
line chunk by chunk, the predicted exit speed, and where the reference's momentum went.

    python3 -I plug_compare.py MODAL_DIR SCENE [SCENE ...]
"""
import csv
import io
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

DT = 1.0 / 60.0


def f(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


def freed(n, bonds, broken, support, mass):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, b in enumerate(bonds):
        if not broken[i]:
            ra, rb = find(int(b["a"])), find(int(b["b"]))
            if ra != rb:
                parent[ra] = rb
    piece = [find(k) for k in range(n)]
    if any(support):
        held = {piece[k] for k in range(n) if support[k]}
    else:
        m = Counter()
        for k in range(n):
            m[piece[k]] += mass[k]
        held = {max(m, key=m.get)}
    return [piece[k] not in held for k in range(n)], piece


def layers(ch, sel, key_along="along_n", key_off="off_n", reach=0.35):
    out = {}
    for k, c in enumerate(ch):
        if sel[k] and f(c[key_off]) < reach:
            out.setdefault(round(f(c[key_along]), 2), []).append(round(f(c[key_off]), 2))
    return "; ".join(f"{a}: {len(v)} {sorted(Counter(v).items())}" for a, v in sorted(out.items())) or "none"


def main():
    modal = Path(sys.argv[1])
    for scene in sys.argv[2:]:
        rec = next(modal.glob(f"{scene}__*.json"))
        r = json.load(open(rec))
        out = r["stdout"]
        B = list(csv.DictReader(io.StringIO(r["bonds_csv"])))
        C = list(csv.DictReader(io.StringIO(r["chunks_csv"])))
        n = len(C)
        travel = float(re.search(r"after ([0-9.]+) m", out).group(1))
        speed = float(re.search(r"at ([0-9.]+) m/s; struck", out).group(1))
        shot_mass = float(re.search(r"striker ([0-9.]+) kg r", out).group(1))
        fine_to = math.floor((travel / speed) / DT + 1e-9) * DT + DT
        labels = dict(re.findall(r"(plug\d) = ([^;\n]+)", out))
        sup = [c["support"] == "1" for c in C]
        mass = [f(c["mass"]) for c in C]
        ref_in_frame = [f(b["ref_break_t"]) <= fine_to + 1e-9 for b in B]
        ref_all = [not math.isnan(f(b["ref_break_t"])) for b in B]
        ref_freed, ref_piece = freed(n, B, ref_in_frame, sup, mass)
        shot_frame = re.search(r"reference at the end of the strike's frame: shot along the path (\S+) m/s, along the normal (\S+) m/s", out)
        shot_end = re.search(r"reference at the end of the run: shot along the path (\S+) m/s", out)
        print(f"## {scene} (striker {shot_mass} kg at {speed} m/s; the strike's frame ends {fine_to:.4f} s)")
        print(f"reference: {sum(ref_in_frame)} bonds broken within the strike's frame, {sum(ref_all)} in the run; frees {sum(ref_freed)} chunks by the frame's end")
        print(f"  freed near the line (along the normal: count [offsets]): {layers(C, ref_freed)}")
        if shot_frame:
            vs = f(shot_frame.group(1))
            pu = shot_mass * speed
            p_shot = shot_mass * vs
            p_freed = sum(mass[k] * f(C[k]["ref_vu_frame"]) for k in range(n) if ref_freed[k])
            p_held = sum(mass[k] * f(C[k]["ref_vu_frame"]) for k in range(n) if not ref_freed[k])
            near = [k for k in range(n) if ref_freed[k] and f(C[k]["off_n"]) < 0.25 and -0.01 <= f(C[k]["along_n"]) <= 0.45]
            mn = sum(mass[k] for k in near)
            vn = sum(mass[k] * f(C[k]["ref_vu_frame"]) for k in near) / mn if mn > 0 else float("nan")
            sp = sorted(round(f(C[k]["ref_vu_frame"]), 1) for k in near)
            print(f"  momentum along the path at the frame's end (N s): in {pu:.1f}; shot {p_shot:.1f} ({vs:.2f} m/s); freed chunks {p_freed:.1f}; chunks still held {p_held:.1f}; supports (the rest) {pu - p_shot - p_freed - p_held:.1f}")
            print(f"  the freed chunks near the line: {len(near)}, {mn:.1f} kg, mean speed {vn:.2f} m/s, speeds {sp}")
            if shot_end:
                print(f"  shot at the run's end {f(shot_end.group(1)):.2f} m/s")
        for j in range(len(labels)):
            tag = f"plug{j}"
            br = [b[f"{tag}_broken"] == "1" for b in B]
            tw = [c[f"{tag}_freed"] == "1" for c in C]
            both = sum(1 for i in range(len(B)) if br[i] and ref_in_frame[i])
            line = re.search(re.escape(f"plug {labels[tag]}") + r"\s*: (.*)", out)
            pred = line.group(1) if line else ""
            m_path = re.search(r"path (clear|BLOCKED[^:]*): ([0-9.\-]+) kg in \d+ pieces -> (stops|out ([0-9.]+) m/s)", pred)
            m_cyl = re.search(r"cylinder's freed ([0-9.\-]+) kg -> out ([0-9.]+) m/s", pred)
            # Chunk by chunk near the line (within 0.25 m of it along the normal).
            zone = [k for k in range(n) if f(C[k]["off_n"]) < 0.25 and -0.01 <= f(C[k]["along_n"]) <= 0.45]
            agree = sum(1 for k in zone if tw[k] and ref_freed[k])
            t_only = sum(1 for k in zone if tw[k] and not ref_freed[k])
            r_only = sum(1 for k in zone if ref_freed[k] and not tw[k])
            print(f"{labels[tag]:30}: in step {sum(br):5} (of them the ref's in-frame {both}); frees {sum(tw):4}; near the line both {agree}, twin only {t_only}, ref only {r_only}; "
                  + (f"exit: path {m_path.group(3)} ({m_path.group(2)} kg)" if m_path else "")
                  + (f", plug {m_cyl.group(2)} m/s ({m_cyl.group(1)} kg)" if m_cyl else ""))
            print(f"  freed near the line: {layers(C, tw)}")
        il = re.search(r"impact_local: (.*)", out)
        if il:
            print(f"impact_local: {il.group(1)}")
        print()


main()
