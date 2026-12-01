import csv, sys, math, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
f = lambda r, k: float(r[k])
edges = [0, .1, .2, .3, .5, .75, 1.0, 1.5, 2.0, 3.0, 100]
cols = ['twin_sweeps','twin_dyn','trs_peak','tre_peak','ref_peak']
print(f"{'dist':>10} {'n':>4} " + " ".join(f"{c:>9}" for c in cols) + " | brk: ref static dyn tr-str tr-en")
def block(sel, label):
    med = [st.median([f(r,c) for r in sel]) for c in cols]
    rb = sum(not math.isnan(f(r,'ref_break_t')) for r in sel)
    print(f"{label:>10} {len(sel):4d} " + " ".join(f"{m:9.3f}" for m in med) + f" | {rb:8d} {sum(f(r,'twin_sweeps')>=1 for r in sel):6d} {sum(f(r,'twin_dyn')>=1 for r in sel):3d} {sum(r['trs_broke']=='1' for r in sel):6d} {sum(r['tre_broke']=='1' for r in sel):5d}")
for a, b in zip(edges, edges[1:]):
    sel = [r for r in rows if a <= f(r, 'dist') < b]
    if sel: block(sel, f"{a:.2f}-{b:.2f}")
if len(sys.argv) > 2:
    z0 = float(sys.argv[2])
    block([r for r in rows if abs(f(r,'cz')-z0) < 1e-3], f"base z{z0}")
block(rows, "all")
