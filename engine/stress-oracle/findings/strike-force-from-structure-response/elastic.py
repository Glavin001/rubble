"""Force check on the bonds the reference did not break (their peak is an elastic or
softening demand, not a failure's): the twin's index under the response's load against the
reference's peak, by distance; and the strength rule at the response's load, by distance."""
import csv, io, json, math, sys
from pathlib import Path
E=[0,0.1,0.2,0.3,0.5,0.75,1,1.5,2,3,100]
for s in sys.argv[2:]:
    T=list(csv.DictReader(open(f"{s}/bonds.csv")))
    r=json.load(open(next(Path(sys.argv[1]).glob(f"{s}__*.json"))))
    R=list(csv.DictReader(io.StringIO(r["bonds_csv"])))
    print(f"## {s}")
    print("| dist m | unbroken in ref | median twin/ref (unbroken) | ref breaks | far strength at response | far energy at response |")
    print("|---|---|---|---|---|---|")
    for a,b in zip(E,E[1:]):
        sel=[i for i in range(len(T)) if a<=float(T[i]["dist"])<b]
        if not sel: continue
        un=[i for i in sel if R[i]["ref_break_t"] in ("NaN","nan") and float(R[i]["ref_peak"])>0.05]
        rat=sorted(float(T[i]["resp_index"])/float(R[i]["ref_peak"]) for i in un)
        med=rat[len(rat)//2] if rat else float('nan')
        rb=sum(R[i]["ref_break_t"] not in ("NaN","nan") for i in sel)
        print(f"| {a}-{b} | {len(un)} | {med:.2f} | {rb} | {sum(T[i]['v_resp_strength']=='1' for i in sel)} | {sum(T[i]['v_resp_cap']=='1' for i in sel)} |")
