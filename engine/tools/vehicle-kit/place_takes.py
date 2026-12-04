#!/usr/bin/env python3
"""Which of a part's seeds the placement took, and which its count cut (local diagnosis).

Replays `seed_takes`' loop (nodes::fps_in's seeds) on a dump written with FE_PLACE_DUMP=FILE by
fe_convert: per seed, taken, within MIN_SEP of a node taken ('near'), off the car, or past the
count ('BUDGET'), by what it stands for. Usage: place_takes.py DUMP.json [DUMP2.json ...]
(GROUP=body by default). MIN_SEP, SNAP and the ground clearance are nodes.rs's.
"""
import json,math,os,re,sys,collections
MIN_SEP=0.12; SNAP=0.06; GC=0.05
def sim(G):
    C=G['cands']; sd=G['seeds']; tg=G['tags']
    budget=int(sum(2 if abs(p[0])>0 else 1 for p in G['nodes']))
    dist=[math.inf]*len(C); count=0; res=[]
    for p,t in zip(sd,tg):
        q0=[abs(p[0]),p[1],p[2]]; i=min(range(len(C)),key=lambda j:math.dist(C[j],q0))
        if math.dist(C[i],q0)>0.5: res.append((t,p,'far',0)); continue
        q=list(C[i])
        if q[0]<=-SNAP or q[1]<GC: res.append((t,p,'off',0)); continue
        if dist[i]<MIN_SEP: res.append((t,p,'near',0)); continue
        if abs(q[0])<SNAP: q[0]=0
        u=2 if q[0]!=0 else 1
        if count+u>budget: res.append((t,p,'BUDGET',0)); continue
        count+=u; res.append((t,p,'take',u))
        m=[-q[0],q[1],q[2]]
        for j,c in enumerate(C):
            d=min(math.dist(c,q),math.dist(c,m))
            if d<dist[j]: dist[j]=d
    return budget,count,res
out={}
for nm in sys.argv[1:]:
    G=json.load(open(nm))[os.environ.get('GROUP','body')]; b,c,res=sim(G); out[nm]=res
    k=collections.Counter(r[2] for r in res); print(nm,'budget',b,'seed units',c,dict(k))
    byt=collections.OrderedDict()
    for t,p,w,u in res:
        kk=re.sub(r'[0-9.\-]+','#',t)[:34]; byt.setdefault(kk,collections.Counter())[w]+=1
    print('   budget-dropped kinds:',{k:v['BUDGET'] for k,v in byt.items() if v['BUDGET']})
    print('   first budget drop at seed',next((i for i,r in enumerate(res) if r[2]=='BUDGET'),None),'of',len(res))
