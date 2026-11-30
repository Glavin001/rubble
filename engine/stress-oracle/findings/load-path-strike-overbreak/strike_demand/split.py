import csv, sys, math
exec(open('py/cls.py').read().split("variants = {")[0].replace("rows = list(csv.DictReader(open(sys.argv[1])))", "rows = list(csv.DictReader(open(sys.argv[1])))"))
ref = [not math.isnan(f(r,'ref_break_t')) for r in rows]
fr, nr = cls(ref)
print(f"ref: {sum(ref)} bonds, main {fr:.3f}")
near_rules = {'S': lambda r: f(r,'twin_sweeps') >= 1, 'E': lambda r: r['twin_energy']=='1'}
far_rules = {'dS': lambda r: f(r,'twin_dyn') >= 1, 'dE': lambda r: r['twin_dyn_energy']=='1'}
for h in [0.1, 0.15, 0.2, 0.25, 0.3]:
    out = []
    for nk, nf in near_rules.items():
        for fk, ff in far_rules.items():
            b = [nf(r) if f(r,'dist') <= h else ff(r) for r in rows]
            frac, n = cls(b)
            out.append(f"{nk}/{fk}: {sum(b):4d} {'T' if frac < 0.5 else 'H'}{frac:.2f}")
    print(f"h {h:.2f}: " + " | ".join(out))
