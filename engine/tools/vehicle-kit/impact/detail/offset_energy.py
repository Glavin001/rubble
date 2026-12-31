"""Audit a paired compact 7371 recording against both instrumented sills.

    python3 -I offset_energy.py out/upper/pulse out/p0/compactIntegralHalf115 --out audit.json

Use the original UDS folder and a Chrome trial audited by offset_loads.py.
The test CG accelerometer moves with the cabin. Track the equivalent mounted
point separately from the centroid of all simulated mass. Include detached
parts throughout. Work uses step mean velocity and the first kick interval.
This does not isolate ordinary self-contact, damping or ground work.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).parent
loads = runpy.run_path(str(HERE/'offset_loads.py'))
CHECKS = [20,42,64,94,134,300]


def kinetic(p, v, m):
    """Orthogonal fit to bulk velocity and instantaneous rigid rotation.

    Residual includes deformation, wheel spin and fragment motion. All
    three quantities are kinetic stores in kJ, independent of dissipation.
    """
    if (p.shape != v.shape or p.shape[1:] != (len(m),3) or
            not np.all(np.isfinite(p)) or not np.all(np.isfinite(v)) or
            not np.all(np.isfinite(m) & (m > 0))):
        raise ValueError('Invalid positions, velocities or mass')
    def centre(a):
        return np.average(a, axis=1, weights=m)[:,None]
    r = p-centre(p)
    translation = centre(v)
    u = v-translation
    tensor = r.transpose(0,2,1) @ (r*m[:,None])
    inertia = np.trace(tensor,axis1=1,axis2=2)[:,None,None]*np.eye(3)-tensor
    angular = np.sum(np.cross(r,u)*m[:,None],axis=1)
    omega = np.linalg.solve(inertia,angular[:,:,None]).transpose(0,2,1)
    rotation = np.cross(omega,r)
    def energy(a):
        return np.sum(m[:,None]*a**2,axis=(1,2))/2000
    terms = dict(total=energy(v), translation=energy(translation),
                 rotation=energy(rotation), residual=energy(u-rotation))
    if not np.allclose(terms['total'], terms['translation']+terms['rotation']+terms['residual'],
                       rtol=1e-10,atol=1e-9):
        raise ValueError('Kinetic partition does not close')
    return terms


def impulse_check(rows, v, m, s, base):
    """Independent 3D work check. Pair force is queued, continuous acts now."""
    result = {}
    average = (v[base:-1]+v[base+1:])*.5
    for field, key, lag in [('nextPairNs','pairWorkKj',1),('ccDv','workKj',0)]:
        work = np.zeros(len(average))
        dp = np.zeros((len(average),3))
        for j, velocity in enumerate(average):
            seen = set()
            for n, value in rows[base+1+j-lag]['budget'][field]:
                if n in seen or not 0 <= n < len(m) or len(value)!=3:
                    raise ValueError('Unexpected impulse index or vector')
                seen.add(n)
                impulse = np.asarray(value)*(m[n] if field=='ccDv' else 1.)
                work[j] += impulse@velocity[n]
                dp[j] += impulse
        if not np.allclose(np.cumsum(work)/1000,s[key][base+1:],rtol=0,atol=.000006):
            raise ValueError('Incorrect timing or signed work for '+key)
        result[field] = np.cumsum(dp,axis=0)
    # Only the inter-car pair and continuous passes are observed.
    # The remainder includes the tyre/road interaction and roundoff.
    delta = np.sum((v[base+1:]-v[base])*m[:,None],axis=1)
    result['other'] = delta-result['nextPairNs']-result['ccDv']
    return {t:dict(delta=np.round(delta[2*t],3).tolist(),
                   ordinary=np.round(result['nextPairNs'][2*t],3).tolist(),
                   continuous=np.round(result['ccDv'][2*t],3).tolist(),
                   other=np.round(result['other'][2*t],3).tolist()) for t in CHECKS}


def centroid_lead(ref, p, m, cabin, zero):
    """Each bin's contribution in mm to mass travel minus mounted travel.

    Bins refer to original distance rearward from the foremost node in
    striker coordinates. Both vehicles have the same node ordering.
    """
    centre, rotation, base = loads['cabin_fit'](ref,p,cabin)
    rigid_z = centre[:,0,2,None]+rotation[:,2,:]@(ref-base).T
    local = p[:,:,2]-rigid_z
    contributions = (local-local[zero])*m*1000/m.sum()
    bins = np.digitize(ref[:,2].max()-ref[:,2],[.5,1.,1.5,2.])
    return np.stack([contributions[:,bins==i].sum(1) for i in range(5)],axis=1)


def crossing(mm, clock, distance):
    """Time of first sample reaching the distance, without interpolation."""
    found = np.flatnonzero((clock >= 0) & (mm >= distance))
    return float(clock[found[0]]) if len(found) else None


def motion(s, source, clock, bins):
    mm = {k:1000*s[k] for k in ['massM','sillM','mountedM']}
    if not np.allclose(bins.sum(1), mm['massM']-mm['mountedM'],atol=.011,rtol=0):
        raise ValueError('Centroid and cabin markers do not reconcile')
    measured = {'testSill':1000*np.array(source['sillMean']['m'])}
    if source['cg']:
        measured['testMount'] = 1000*np.array(source['cg']['m'])
    values = {}
    for t in CHECKS:
        j = 60+t*2
        values[t] = dict(sill=round(mm['sillM'][j],2),mount=round(mm['mountedM'][j],2),
                         mass=round(mm['massM'][j],2),leadByDepth=np.round(bins[j],2).tolist(),
                         **{k:round(a[20+t],2) for k,a in measured.items()})
    times = {}
    for dist in (10,50,100,250,500):
        times[dist] = {k:crossing(a,np.arange(-20,301),dist) for k,a in measured.items()}
        times[dist].update({k:crossing(a,clock,dist) for k,a in mm.items()})
    return dict(travelMm=values,firstSampleMs=times)


def audit(folder, pulse):
    raw = (folder/'offset.nodes.json').read_bytes()
    tr = json.loads(raw)
    budget = json.loads((folder/'film/budget.json').read_bytes())
    with gzip.open(folder/'film/loads.json.gz') as f:
        record = json.load(f)
    flags = parse_qs(tr['query'])
    if (len(budget['cars'])!=2 or len(pulse['cars'])!=2 or pulse['test']!=7371 or
            pulse['ms']!=list(range(-20,301)) or budget['assembly']!='subcompact' or budget['kickMs']!=0 or
            flags.get('pairTest')!=['offset'] or flags.get('continuous')!=['1'] or
            flags.get('rideHeight')!=['tyres'] or flags.get('startKmh')!=['115'] or
            record['query']!=tr['query']+'&record=1&clean=1&survey=1' or
            record['nodesHash']!=hashlib.sha256(raw).hexdigest() or
            record['rigDigest']!=tr['rigDigest'] or
            any(record[k]!=budget[k] for k in ['rigDigest','nodesHash','zero'])):
        raise ValueError('Stale or mismatched rolling 115 compact recording')
    clock = np.arange(-30,300.5,.5)
    frames = record['frames']
    if not np.array_equal([r['step']-record['zero'] for r in frames],clock*2):
        raise ValueError('Incomplete or shifted samples')
    ref,m = loads['snapshot'](tr['data'][0]['cars'][0])
    if (not np.array_equal(m,loads['snapshot'](tr['data'][0]['cars'][1])[1])
            or abs(m.sum()-budget['kg'])>1e-6):
        raise ValueError('Mass mismatch')
    result = dict(rigDigest=tr['rigDigest'],nodesHash=budget['nodesHash'],
                  overlap=budget['coverOverlap'],approachKmh=budget['approachKmh'],
                  kg=budget['kg'],cars=[],pair={})
    series = []
    base = 59  # -0.5 ms. Travel uses sample 60 at zero.
    for k,car in enumerate(budget['cars']):
        s = {name:np.array(a) for name,a in car['series'].items()}
        if not np.array_equal(s['sinceKickMs'],clock):
            raise ValueError('Off-clock motion')
        # Seven independently rounded 1e-5 kJ series per car.
        expected = (s['pairWorkKj']+s['workKj']-s['restReleaseKj']-s['breakReleaseKj']
                    +s['positionKj']+s['otherKj'])
        if not np.allclose(s['totalChangeKj'],expected,rtol=0,atol=.000036):
            raise ValueError('Mechanical balance mismatch')
        series.append(s)
        rows = [f['cars'][k] for f in frames]
        p = np.array([row['after'] for row in rows]).reshape(len(rows),len(m),3)
        v = np.array([row['budget']['velocity'] for row in rows]).reshape(p.shape)
        ke = kinetic(p,v,m)
        if not np.allclose(ke['total']-ke['total'][base],s['kineticKj'],rtol=0,atol=.000006):
            raise ValueError('Stale kinetic ledger')
        bins = centroid_lead(ref,p,m,budget['indices']['cabin'],60)
        readings = motion(s,pulse['cars'][k],clock,bins)
        readings['momentumNs'] = impulse_check(rows,v,m,s,base)
        readings['kineticKj'] = {t:{key:round(val[60+int(t*2)],6) for key,val in ke.items()}
                                 for t in [-.5,*CHECKS]}
        result['cars'].append(readings)
    initial = sum(c['kineticKj'][-.5]['total'] for c in result['cars'])
    result['initialKineticKj'] = initial
    if initial<=0:
        raise ValueError('Missing pre-kick energy')
    for t in CHECKS:
        j = 60+2*t
        both = {name:round(sum(s[name][j] for s in series),5) for name in
                ('pairWorkKj','workKj','restReleaseKj','breakReleaseKj','totalChangeKj','positionKj','otherKj')}
        signed = both['pairWorkKj']+both['workKj']
        both['signedWorkPctOfInitialKinetic'] = round(100*signed/initial,3)
        result['pair'][t] = both
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('instruments',type=Path)
    ap.add_argument('folders',nargs='+',type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args = ap.parse_args()
    pulse = runpy.run_path(str(HERE/'offset_instruments.py'))['build'](args.instruments)
    results = []
    for folder in args.folders:
        row = audit(folder,pulse)
        results.append(row)
        b = row['cars'][1]
        print(folder.name, json.dumps(dict(B42mm=b['travelMm'][42],
              first100mmMs=b['firstSampleMs'][100],pair300=row['pair'][300]),allow_nan=False))
    args.out.write_text(json.dumps(dict(
        method='Momentum in world XYZ, +Z down track. Other impulse includes tyre/road contact. '
               'Contact work is signed across both cars, continuous includes self. Displacement includes ground. '
               'Do not infer net contact loss from the work ratio. Rotational fit includes all mass. '
               'Residual kinetic includes spin, deformation and fragments. Depth bins (m) [0,.5), [.5,1), '
               '[1,1.5), [1.5,2), [2,∞) from the original front. Positive lead is along the track.',
        reference=pulse['method'],channels=pulse['channels'],runs=results),allow_nan=False))
