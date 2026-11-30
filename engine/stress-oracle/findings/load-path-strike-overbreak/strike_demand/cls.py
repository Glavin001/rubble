import csv, sys, math
rows = list(csv.DictReader(open(sys.argv[1])))
f = lambda r, k: float(r[k])
mass = {}; sup = {}
for r in rows:
    for e, s, m in (('a','support_a','mass_a'),('b','support_b','mass_b')):
        mass[int(r[e])] = float(r[m]); sup[int(r[e])] = r[s] == '1'
total = sum(mass.values())
def cls(broken):
    par = {k: k for k in mass}
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for r, b in zip(rows, broken):
        if not b:
            par[find(int(r['a']))] = find(int(r['b']))
    comp = {}
    for k in mass:
        comp.setdefault(find(k), []).append(k)
    if any(sup.values()):
        main = sum(sum(mass[k] for k in c) for c in comp.values() if any(sup[k] for k in c))
    else:
        main = max(sum(mass[k] for k in c) for c in comp.values())
    return main / total, len(comp)
variants = {
  'ref': [not math.isnan(f(r,'ref_break_t')) for r in rows] if 'ref_break_t' in rows[0] else None,
  'static(GPU)': [f(r,'twin_sweeps') >= 1 for r in rows],
  'dlf': [f(r,'twin_dyn') >= 1 for r in rows],
  'energy': [r['twin_energy']=='1' for r in rows],
  'dlf+energy': [r['twin_dyn_energy']=='1' for r in rows],
  'transient-strength-remove': [r['trs_broke']=='1' for r in rows],
  'transient-energy-remove': [r['tre_broke']=='1' for r in rows],
}
for k, v in variants.items():
    if v is None: continue
    frac, n = cls(v)
    print(f"{k:28s} broken {sum(v):5d}  main piece {frac:6.3f} of the mass  fragments {n:4d}  {'toppled' if frac < 0.5 else 'standing'}")
