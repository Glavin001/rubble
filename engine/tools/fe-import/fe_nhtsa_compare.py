#!/usr/bin/env python3
"""A converted car's S11 wall force and cabin pulse beside NHTSA's measured Camrys (measuring
only; plain Python, no numpy).

  python3 -I tools/fe-import/fe_nhtsa_compare.py AUDIT.json CRASH_REF.json NHTSA.json [NHTSA.json ...]

AUDIT.json: `fe_crash_audit` (2 kHz momentum force, reference-location displacement from
contact). CRASH_REF.json: `crash_ref S11 --json` of the same run (CFC 60 cabin pulse at 1 kHz).
NHTSA.json: `docs/crash-reference/nhtsa/<test>.json` (barrier load cells, rear-seat
crossmember X, CFC 60, 1 kHz). Prints: peak and mean force, mean force in 10 ms windows and
in 0.1 m crush bins (work / crush), the energy taken by each crush depth, the cabin pulse's
peak and 10 ms means.
"""
import json
import sys


def load(p):
    with open(p) as f:
        return json.load(f)


def bins_by_crush(d, f, step=0.1, upto=0.8):
    """Mean force (kN) over each crush bin: sum F dd / sum dd, loading only (dd > 0)."""
    out = []
    for k in range(int(round(upto / step))):
        lo, hi = k * step, (k + 1) * step
        w = s = 0.0
        for i in range(1, len(d)):
            dd = d[i] - d[i - 1]
            if dd <= 0:
                continue
            a, b = max(lo, d[i - 1]), min(hi, d[i])
            if b > a:
                w += 0.5 * (f[i] + f[i - 1]) * (b - a)
                s += b - a
        out.append(w / s / 1e3 if s > 0.005 else None)
    return out


def bins_by_time(t, y, step=10.0, upto=100.0):
    out = []
    for k in range(int(upto / step)):
        lo, hi = k * step, (k + 1) * step
        v = [y[i] for i in range(len(t)) if lo <= t[i] < hi]
        out.append(sum(v) / len(v) if v else None)
    return out


def fmt(v, nd=0):
    return " ".join("   -" if x is None else f"{x:5.{nd}f}" for x in v)


def summary(name, t, f, d, ax_t, ax):
    i0 = [i for i in range(len(t)) if t[i] >= 0]
    pk = max(i0, key=lambda i: f[i])
    imax = max(i0, key=lambda i: d[i] if t[i] < 150 else -1)
    work = 0.0
    for i in i0[1:]:
        if i <= imax:
            work += 0.5 * (f[i] + f[i - 1]) * (d[i] - d[i - 1])
    fmean = work / d[imax]
    j0 = [i for i in range(len(ax_t)) if 0 <= ax_t[i] <= 150]
    apk = min(j0, key=lambda i: ax[i])
    print(f"{name}: peak force {f[pk]/1e3:.0f} kN at {t[pk]:.1f} ms; dynamic crush (reference location) {d[imax]:.3f} m at {t[imax]:.1f} ms; "
          f"work to it {work/1e3:.1f} kJ, mean force {fmean/1e3:.0f} kN; cabin CFC60 peak {-ax[apk]:.1f} g at {ax_t[apk]:.1f} ms")
    print(f"   force by 10 ms (kN):   {fmt([x/1e3 if x is not None else None for x in bins_by_time(t, f)])}")
    print(f"   force by 0.1 m (kN):   {fmt(bins_by_crush(d[i0[0]: imax + 1], f[i0[0]: imax + 1]))}")
    print(f"   cabin by 10 ms (g):    {fmt([-x if x is not None else None for x in bins_by_time(ax_t, ax)], 1)}")
    return {"peak_kN": f[pk] / 1e3, "peak_ms": t[pk], "crush": d[imax], "t_max": t[imax], "mean_kN": fmean / 1e3}


def main():
    a = sys.argv[1:]
    au, cr = load(a[0]), (None if a[1] == "-" else load(a[1]))
    c0 = au.get("contact_ms") or 0.0
    h = au["hist"]
    t = [r[0] - c0 for r in h]
    f = [r[1] for r in h]
    d = [r[5] for r in h]
    # smooth the 2 kHz momentum force over 4 ms (central) so peaks compare with the load cells
    fs = []
    for i in range(len(f)):
        w = f[max(0, i - 2): i + 3]
        fs.append(sum(w) / len(w))
    if cr is not None:
        fine = cr["series"]["fine"]
        ax_t = [x - c0 for x in fine["t_ms"]]
        ax = fine["bodies"][0]["reference"]["ax_g"]
    else:
        # no crash_ref run: the reference location's 8 ms mean acceleration from the audit
        vr = [r[3] for r in h]
        ax_t, ax = t[4:-4], [(vr[i + 4] - vr[i - 4]) / ((h[i + 4][0] - h[i - 4][0]) * 1e-3) / 9.81 for i in range(4, len(h) - 4)]
    print(f"Rubble car {au['mass_kg']:.0f} kg (yield x{au['yield_scale']}, damping x{au['damp_scale']}, ballast {au['ballast_kg']} kg)")
    summary("Rubble", t, fs, d, ax_t, ax)
    for p in a[2:]:
        n = load(p)
        c = n["curves"]
        summary(f"NHTSA {n['test']} ({n['vehicle']['test_mass_kg']:.0f} kg)", c["t_ms"], c["force_n"], c["dx_m"], c["t_ms"], c["ax_g"])


if __name__ == "__main__":
    main()
