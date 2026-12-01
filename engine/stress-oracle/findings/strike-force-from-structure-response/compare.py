"""The twin's in-step verdicts (strike_demand --no-reference, bonds.csv) against the
reference's run bond by bond (strike_demand on Modal, cpu_run.py --demand), by distance
from the point struck, and each wrong bond's cause.

    python3 compare.py TWIN_DIR MODAL_DIR SCENE [SCENE ...]

Attribution, per bond the combined verdict gets wrong (`v_resp_cap`):
  near field (strength rule at the Hertz peak's increment): the counterfactual is the
  reference's own peak index against 1; far field (fracture-energy rule at the response's
  increment): the reference's own peak index against the bond's ductility `r`.
  - force: the twin's index is on the other side of the threshold from the reference's
    peak, and the reference's peak is on the side its break says;
  - rule: the reference's peak is on the other side of the threshold from its own break
    (the reference did not break by the peak against the threshold);
  - later: the reference broke the bond after the strike's frame (a cascade, a fall or a
    second hit: no in-step verdict decides it).
"""
import csv
import io
import json
import math
import re
import sys
from pathlib import Path

DT = 1.0 / 60.0
EDGES = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 100.0]


def load(twin_dir, modal_dir, scene):
    twin = list(csv.DictReader(open(Path(twin_dir) / scene / "bonds.csv")))
    rec = next(Path(modal_dir).glob(f"{scene}__*.json"))
    r = json.load(open(rec))
    ref = list(csv.DictReader(io.StringIO(r["bonds_csv"])))
    out = r["stdout"]
    m = re.search(r"after (\S+) m; .*\n", out)
    travel = float(re.search(r"after ([0-9.]+) m", out).group(1))
    speed = float(re.search(r"at ([0-9.]+) m/s; struck", out).group(1))
    exit_v = float(re.search(r"exit speed (\S+) m/s", out).group(1))
    fine_to = math.floor((travel / speed) / DT + 1e-9) * DT + DT
    assert len(twin) == len(ref)
    return twin, ref, fine_to, exit_v, speed


def f(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


def main():
    twin_dir, modal_dir, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
    for scene in scenes:
        twin, ref, fine_to, exit_v, speed = load(twin_dir, modal_dir, scene)
        n = len(twin)
        rb = [not math.isnan(f(r["ref_break_t"])) for r in ref]
        rt = [f(r["ref_break_t"]) for r in ref]
        early = [rb[i] and rt[i] < fine_to for i in range(n)]
        pk = [f(r["ref_peak"]) for r in ref]
        duct = [f(r["ref_ductility"]) for r in ref]
        near = [t["near"] == "1" for t in twin]
        idx = [f(t["resp_index"]) for t in twin]
        cols = {"static": [f(t["twin_cg"]) >= 1 for t in twin], "pulse": [t["v_pulse"] == "1" for t in twin], "resp": [t["v_resp_cap"] == "1" for t in twin], "resp_n": [t["v_resp_n"] == "1" for t in twin]}
        print(f"\n## {scene}: {n} bonds; reference broke {sum(rb)} ({sum(early)} within the strike's frame, before {fine_to:.4f} s), exit {exit_v:.2f} m/s of {speed}")
        print(f"| dist m | bonds | ref | ref in frame | static | pulse | response | response (normal depth) | ref median peak | response median index |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for a, b in zip(EDGES, EDGES[1:]):
            sel = [i for i in range(n) if a <= f(twin[i]["dist"]) < b]
            if not sel:
                continue
            med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")
            print(f"| {a:.2f}-{b:.2f} | {len(sel)} | {sum(rb[i] for i in sel)} | {sum(early[i] for i in sel)} | " + " | ".join(str(sum(cols[c][i] for i in sel)) for c in cols) + f" | {med([pk[i] for i in sel if not math.isnan(pk[i])]):.3g} | {med([idx[i] for i in sel]):.3g} |")
        print("| all | %d | %d | %d | " % (n, sum(rb), sum(early)) + " | ".join(str(sum(cols[c])) for c in cols) + " | | |")
        # Attribution of the response verdict's errors.
        v = cols["resp"]
        cause = {"force": [0, 0], "rule": [0, 0], "later": [0, 0]}
        for i in range(n):
            if v[i] == rb[i]:
                continue
            side = 0 if v[i] else 1  # 0: the twin breaks it, the reference does not; 1: the reverse
            if rb[i] and not early[i]:
                cause["later"][side] += 1
                continue
            thr = 1.0 if near[i] else duct[i]
            ref_side = pk[i] >= thr
            if ref_side != rb[i]:
                cause["rule"][side] += 1
            else:
                cause["force"][side] += 1
        both = sum(v[i] and rb[i] for i in range(n))
        print(f"response: {sum(v)} breaks, {both} of them the reference's too; wrong bonds by cause (twin-only / reference-only): " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in cause.items()))


main()
