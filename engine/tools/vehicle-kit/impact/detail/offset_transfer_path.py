"""Resolve early 7371 target momentum by part and test joint motion of both cars.

python -I offset_transfer_path.py RIG COMPACT_TRIAL > paths.json

Uses a full 2 kHz Chrome impulse ledger, including ordinary pair and beam
channels. Shared rigid motion is an observable, not a solver zone ID.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
WORK = runpy.run_path(str(HERE/'offset_work.py'))
ENERGY = runpy.run_path(str(HERE/'offset_energy.py'))
TIMES = (10,20,25,30,35,42,64,94,134,170)
KEYS = ('ordinary','continuous','beamsAndCentred','other','delta')


def fit_error(a,b):
    """Worst residual (m) of a proper rotation plus translation."""
    x,y = a-a.mean(axis=0), b-b.mean(axis=0)
    u,s,vt = np.linalg.svd(x.T@y)
    if s[1] < 1e-10:
        return np.inf
    u[:,-1] *= np.sign(np.linalg.det(u@vt))
    return float(np.linalg.norm(x @ u @ vt-y,axis=1).max())


def shared_motion(p, velocity, dv, edge):
    """Screen CC-active nodes preserving distances to both B engine endpoints.
    Fit all candidate nodes together and reject if even one fails. The
    membership may change every substep, so do not call this a weld.
    """
    if (p.shape[0]!=len(dv)+1 or velocity.shape!=dv.shape or p.shape[1:]!=dv.shape[1:]
            or p.shape[1]%2 or not all(np.isfinite(k).all() for k in (p,velocity,dv))):
        raise ValueError('Need consecutive paired positions and ending velocities')
    n = p.shape[1]//2
    anchors = np.array(edge)+n
    if len(set(edge))!=2 or len(edge)!=2 or np.any(anchors<n) or np.any(anchors>=2*n):
        raise ValueError('Need a unique B edge')
    active = np.linalg.norm(dv,axis=2)>1e-4
    selected = active & active[:,anchors].all(axis=1)[:,None]
    for j in anchors:
        dist = np.linalg.norm(p-p[:,j:j+1],axis=2)
        selected &= np.abs(np.diff(dist,axis=0))<=2e-6
    found = {}
    for j,mask in enumerate(selected):
        if mask[:n].sum()<2 or mask[n:].sum()<2:
            continue
        x = p[j,mask]
        err = fit_error(x,p[j+1,mask])
        if err > 5e-6:
            continue
        # Comparator only. Project the measured pre-CC velocity for one
        # step from the start pose. No replay or claim of a saved free pose.
        free = x+.0005*(velocity[j,mask]-dv[j,mask])
        found[j] = dict(nodes=np.flatnonzero(mask),maxErrorUm=round(err*1e6,3),
                        preCcDriftErrorMm=round(1000*fit_error(x,free),4))
    return found


def channels(rows,mass,series):
    base = 59  # state at -0.5 ms, immediately before the first opposed kick
    budget = [r['budget'] for r in rows]
    v = np.array([b['velocity'] for b in budget]).reshape(len(rows),len(mass),3)
    ENERGY['impulse_check'](rows,v,mass,series,base)
    start = base+1
    stop = start+2*TIMES[-1]+1
    hit = budget[start:stop]
    dv = WORK['sparse']('ccDv',hit,len(mass))
    cc = dv[:,:,2]*mass
    pair = WORK['sparse']('nextPairNs',budget[base:stop-1],len(mass))[:,:,2]
    beam = np.array([b['beamNs'] for b in hit])[:,2::3]
    if hit[0]['centredDamping']:
        beam += np.array([b['centredNs'] for b in hit])[:,2::3]
    dp = np.diff(v[base:stop,:,2],axis=0)*mass
    result = np.stack((pair,cc,beam,dp-pair-cc-beam,dp),axis=-1)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite transfer')
    p = np.array([r['after'] for r in rows[base:stop]]).reshape(-1,len(mass),3)
    return p,v[start:stop],dv,result


def totals(values):
    return dict(zip(KEYS,np.round(values.sum(axis=0),2).tolist(),strict=True))


def windows(signals,found,regions,ids):
    if sorted(i for group in regions.values() for i in group)!=list(range(len(ids))):
        raise ValueError('Expected complete disjoint component partition')
    times = []
    first = 0
    for t in TIMES:
        end = 2*t+1
        shared = [j for j in range(first,end) if j in found]
        row = dict(fromExclusiveMs=(first-1)/2,throughMs=t,steps=end-first,sharedSteps=len(shared))
        if shared:
            largest = max(shared,key=lambda j:len(found[j]['nodes']))
            chosen = found[largest]
            names = ['AB'[q//len(ids)]+':'+ids[q%len(ids)] for q in chosen['nodes']]
            row.update(largestAtMs=largest/2,nodes=names,maxErrorUm=chosen['maxErrorUm'],
                preCcDriftErrorMm=chosen['preCcDriftErrorMm'],
                minPreCcDriftErrorMm=min(found[j]['preCcDriftErrorMm'] for j in shared))
        for k in range(2):
            delta = signals[k][first:end].sum(axis=0)
            parts = {key:totals(delta[g]) for key,g in regions.items()}
            top = {name:[(ids[i],round(float(delta[i,l]),2))
                         for i in np.argsort(-abs(delta[:,l]))[:5] if abs(delta[i,l])>.005]
                   for l,name in enumerate(KEYS[:2])}
            row['AB'[k]] = dict(total=totals(delta),parts=parts,top=top,
                engineCcDuringSharedStepsNs=round(float(signals[k][shared][:,regions['engine'],1].sum()),2))
        times.append(row)
        first = end
    return times


def audit(rig,folder):
    trace,b,frames,doc,ids,report = WORK['load'](rig,folder)
    if b.get('assembly')!='subcompact' or b['launchKmh']!=115:
        raise ValueError('Expected the compact 115 km/h launch')
    parts = {key.removeprefix('kit_midsize_'):doc[key] for _,key,*_ in doc['kit_midsize']['slots'][1:]}
    regions = WORK['loads']['contact_regions'](parts,compact=True)
    edge = [ids.index(name) for name in ('eng3','eng1')]
    if not any({'eng1','eng3'}<=set(t[:3]) for t in parts['engine']['triangles'][1:] if isinstance(t,list)):
        raise ValueError('Missing engine front edge')
    samples = []
    for k in (0,1):
        mass = WORK['loads']['snapshot'](trace['data'][0]['cars'][k])[1]
        if len(mass)!=len(ids) or abs(mass.sum()-b['kg'])>1e-6:
            raise ValueError('Wrong mass')
        samples.append(channels([f['cars'][k] for f in frames],mass,b['cars'][k]['series']))
    signals = [s[-1] for s in samples]
    if np.max(abs((signals[0]+signals[1])[:,:,0].sum(axis=1)))>.1:
        raise ValueError('Unbalanced ordinary pair impulse')
    p,v,dv = [np.concatenate([s[j] for s in samples],axis=1) for j in range(3)]
    found = shared_motion(p,v,dv,edge)
    return dict(rig=report['rig'],nodesHash=report['nodesHash'],signedWorkKj=WORK['loads']['signed_work'](b['cars']),
                engineFirstSharedMs=min(found)/2 if found else None,
                engineLastSharedMs=max(found)/2 if found else None,
                windows=windows(signals,found,regions,ids),notes=[
                    'All impulses in world +Z N s. First interval includes the first kick. Signed work spans the full survey.',
                    'Ordinary isolates car-to-car. Continuous includes self-contact. Other includes road and non-pair channels.',
                    'B eng3/eng1 anchor the shared-motion screen. Require two nodes per car with CC velocity changes above 0.1 mm/s.',
                    'Both anchor distances must change by at most 2 µm and all nodes fit one rigid transform within 5 µm per step.',
                    'A shared step can involve different nodes from its neighbours. Shared impulse is concurrent, not causal.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig',type=Path)
    parser.add_argument('folder',type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),allow_nan=False))
