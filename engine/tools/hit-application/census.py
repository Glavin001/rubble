import re,sys
fn,kind=sys.argv[1],sys.argv[2]
L=[l for l in open(fn) if not l.startswith('[')]
names=["pile8","pile32","headon","clash8","mountain20_t7"]; i=0; ws=[]
for l in L:
    m=re.search(r'census raw car (\d+): \[(.*)\]',l)
    if m: ws.append([int(x) for x in m.group(2).split(',')]); continue
    if 'census all' in l:
        row=names[i]; i+=1; nv=len(ws)
        w2=[w for w in ws if w[0]>0]; ws=[]
        if not w2: print(row,"none"); continue
        s=[sum(w[k] for w in w2) for k in range(8)]; c=s[0]
        mx3=max(w[3] for w in w2); mx7=max(w[7] for w in w2)
        if kind=="self":
            print(f"{row:14} {len(w2)}/{nv} cars: calls with hits {c/nv/340*100:.0f}% of car-substeps, hits/call {s[1]/c:.1f} (most {mx3}), entries walked/call {s[2]/c:.0f} ({s[2]/max(s[1],1)/4:.1f}/role), distinct nodes/call {s[4]/c:.1f} of {4*s[1]/c:.1f} roles, distinct entries/call {s[5]/c:.0f}, hits with force {s[6]/max(s[1],1)*100:.0f}%, most entries a node {mx7}")
        else:
            print(f"{row:14} groups {len(w2)}: calls {c} ({c/340:.2f}/substep), T/call {s[1]/c:.1f} (most {mx3}), H/call {s[2]/c:.1f}, levels/call {s[4]/c:.2f}, lat calls {s[5]}, entries/hit {s[6]/max(s[1],1):.1f}, notTwo calls {s[7]}")
