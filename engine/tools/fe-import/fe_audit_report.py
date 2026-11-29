#!/usr/bin/env python3
"""Summarise `fe_crash_audit` JSON files (measuring only; plain Python, no numpy).

  python3 -I tools/fe-import/fe_audit_report.py AUDIT.json [--detail]
  python3 -I tools/fe-import/fe_audit_report.py --table A.json B.json ...   # one row each

Per file: the energy split at maximum crush and at the end (kinetic, elastic by zone and role,
plastic, damping = beam dissipation - plastic, self-contact, ground), the yielded beams'
F^2/2k against the steel's 1/2 F eps_y L, the station forces and the crush profile.
"""
import json
import sys


def load(p):
    with open(p) as f:
        return json.load(f)


def energy(s):
    led = s["ledger"]
    damp = led["beam_dissipation"] - s["plastic_j"]
    return {
        "ke": s["ke_j"],
        "elastic": sum(s["elastic_by_zone_j"].values()),
        "plastic": s["plastic_j"],
        "damping": damp,
        "self_contact": -led["w_self_contact"],
        "contact_shift": led["w_contact_shift"],
        "ground": -(led["w_ground_vertical"] + led["w_ground_horizontal"] + led["w_ground_shift"]),
    }


def row(d):
    h = d["hist"]
    t_ms = [r[0] for r in h]
    f = [r[1] for r in h]
    ref = [r[5] for r in h]
    v0 = h[0][2]
    vend = h[-1][2]
    c0 = d.get("contact_ms") or 0.0
    i_max = max(range(len(h)), key=lambda i: ref[i] if c0 <= t_ms[i] < 200 else -1e9)
    pk = max(range(len(h)), key=lambda i: f[i])
    mx = d["snapshots"]["max_crush"]
    e = energy(mx)
    return {
        "yield_scale": d["yield_scale"],
        "damp_scale": d["damp_scale"],
        "ballast": d["ballast_kg"],
        "mass": d["mass_kg"],
        "t_max_ms": d["t_max_ms"],
        "ref_crush_m": ref[i_max],
        # crash_ref's definition: the largest rebound speed of the COM within 200 ms of t_m
        "restitution": max(-h[i][2] for i in range(len(h)) if d["t_max_ms"] <= t_ms[i] <= d["t_max_ms"] + 200) / v0,
        "stop_gaps": f"{d.get('stop_gap_front', 0)}/{d.get('stop_gap_rear', 0)}x{d.get('stop_k', 1)}",
        "peak_force_kN": f[pk] / 1e3,
        "peak_force_ms": t_ms[pk],
        "elastic_at_max_kJ": e["elastic"] / 1e3,
        "plastic_end_kJ": d["snapshots"]["end"]["plastic_j"] / 1e3,
        "damping_end_kJ": energy(d["snapshots"]["end"])["damping"] / 1e3,
    }


def main():
    a = sys.argv[1:]
    if a and a[0] == "--table":
        keys = None
        for p in a[1:]:
            r = row(load(p))
            if keys is None:
                keys = list(r)
                print("file | " + " | ".join(keys))
            print(p.split("/")[-1] + " | " + " | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys))
        return
    d = load(a[0])
    print({k: d[k] for k in ("mass_kg", "ke0_j", "contact_ms", "t_max_ms", "yield_scale", "damp_scale", "ballast_kg", "roles_matched", "beams")})
    print(row(d))
    for tag in ("t20", "t30", "t40", "max_crush", "end"):
        s = d["snapshots"].get(tag)
        if not s:
            continue
        e = energy(s)
        print(f"== {tag} t {s['t_ms']:.1f} ms: " + ", ".join(f"{k} {v/1e3:.1f} kJ" for k, v in e.items()))
        print("   elastic by zone kJ", {k: round(v / 1e3, 2) for k, v in s["elastic_by_zone_j"].items()})
        print("   elastic by role kJ", {k: round(v / 1e3, 2) for k, v in s["elastic_by_role_j"].items()})
        print("   plastic by zone kJ", {k: round(v / 1e3, 2) for k, v in s["plastic_by_zone_j"].items()})
        print("   plastic by role kJ", {k: round(v / 1e3, 2) for k, v in s["plastic_by_role_j"].items()})
        if "--detail" in a and tag in ("max_crush", "end"):
            rp = sorted(s["by_role_part"].items(), key=lambda kv: -kv[1]["elastic_j"])
            print("   role|part|yieldable: elastic kJ, plastic kJ, beams")
            for k, v in rp[:25]:
                print(f"     {k:40s} {v['elastic_j']/1e3:7.2f} {v['plastic_j']/1e3:7.2f} {int(v['beams'])}")
            print("   yield by zone: yielded/yieldable, set p50, stored in yielded, F2/2k, steel 1/2 F eps L (kJ)")
            for k, v in s["yield_by_zone"].items():
                print(f"     {k:12s} {int(v['yielded'])}/{int(v['yieldable'])} {v['set_abs_p50']:.4f} {v['stored_in_yielded_j']/1e3:.2f} {v['yield_f2_over_2k_j']/1e3:.2f} {v['steel_half_f_eps_l_j']/1e3:.3f}")
            print("   stations: z (rest, m), spring kN, damping kN, by zone kN")
            for st in s["stations"][::3]:
                print(f"     {st['z']:6.2f} {st['spring_n']/1e3:7.0f} {st['damp_n']/1e3:6.0f} " + str({k: round(v / 1e3) for k, v in st["by_zone_n"].items()}))
            print("   crush profile: from front (m), mass kg, shortening toward the reference location (m)")
            for c in s["crush_profile"]:
                print(f"     {c['from_front_m']:.1f} {c['mass_kg']:6.1f} {c['rel_disp_m']:.3f}")


if __name__ == "__main__":
    main()
