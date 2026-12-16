"""Check independent work channels in a full rolling Chrome offset survey.

python3 -I offset_work.py RIG out/p0/NAME [out/p0/OTHER] --out audit.json

Everything is measured in the track frame. Signed work at mean velocity
adds to kinetic change. A rest-length update or a fracture releases stored
energy, so never add that release to the beam work as a second energy loss.
The uninstrumented kick includes ground and tyres. Report it by location,
never assign it wholesale to friction. The force split is diagnostic only.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

loads = runpy.run_path(str(Path(__file__).with_name('offset_loads.py')))
GRAVITY = float(np.float32(-9.807))


def sparse(field, rows, count):
    result = np.zeros((len(rows), count, 3))
    for a, sample in zip(result, rows):
        seen = set()
        for i, impulse in sample[field]:
            if type(i) is not int or i in seen or not 0 <= i < count or len(impulse) != 3:
                raise ValueError(f'Bad {field} impulse')
            a[i] = impulse
            seen.add(i)
    if not np.isfinite(result).all():
        raise ValueError(f'Non-finite {field} impulse')
    return result


def split(rows, m, v):
    """Impulses for each interval ending at samples 1..n. No missing first kick."""
    if (v.shape != (len(rows), len(m), 3) or len(rows)<2 or
            not np.isfinite(v).all() or not np.all(np.isfinite(m) & (m>0))):
        raise ValueError('Invalid mass or velocity')
    def dense(key):
        a = np.array([r[key] for r in rows], dtype=float)
        if a.shape != (len(rows), 3*len(m)) or not np.isfinite(a).all():
            raise ValueError(f'Bad {key} impulse')
        return a.reshape(v.shape)
    forces = dict(restart=dense('restartNs')[1:], beams=dense('beamNs')[1:],
                  ordinary=sparse('nextPairNs',rows[:-1],len(m)),
                  nonPair=dense('nextNonPairNs')[:-1],
                  continuous=sparse('ccDv',rows[1:],len(m))*m[:,None])
    if not all(type(r['centredDamping']) is bool and
               r['centredDamping']==rows[0]['centredDamping'] and
               r['centredDamping']==('centredNs' in r) for r in rows):
        raise ValueError('Inconsistent damping flags')
    forces['centred'] = dense('centredNs')[1:] if rows[0]['centredDamping'] else np.zeros_like(v[1:])
    forces['remainder'] = np.diff(v,axis=0)*m[:,None]-sum(forces.values())
    mean = (v[1:]+v[:-1])*.5
    work = {k:np.sum(a*mean,axis=2) for k,a in forces.items()}
    dk = .5 * np.diff(np.sum(v**2,axis=2),axis=0)*m
    if not np.allclose(sum(work.values()),dk,atol=1e-7,rtol=1e-10):
        raise ValueError('Work does not close per node')
    return work, forces['remainder']


def check_impulse(value, label):
    # 1 mN s resolves missing impulses well below the 5 N s trigger. The
    # float32 full-speed control peaks below 0.05 mN s. This guards trace
    # completeness, not crash tuning or a safety criterion.
    if not np.isfinite(value) or not 0 <= value <= .001:
        raise ValueError(f'Unaccounted {label} impulse {value} N s')


def ledger(rows, m, wheel_ids, base):
    r = [c['budget'] for c in rows]
    v = np.array([b['velocity'] for b in r]).reshape(len(r),len(m),3)
    p = np.array([c['after'] for c in rows]).reshape(v.shape)
    if not np.isfinite(p).all() or base < 0 or len(r) != base+602:
        raise ValueError('Missing data for full impact window')
    work, remaining = split(r,m,v)
    hubs = np.isin(np.arange(len(m)),wheel_ids)
    # Flat track. Direct node contact evaluates depth before integration.
    floor = p[:-1,:,1] < 0
    elsewhere = ~floor & ~hubs
    mask = {'wheel':hubs, 'low':floor & ~hubs, 'other':elsewhere}
    detail = {k:np.sum(work['remainder']*a,axis=1) for k,a in mask.items()}
    error = np.linalg.norm(remaining,axis=2)*elsewhere
    check_impulse(error.max(), 'off-road non-hub')
    if not np.allclose(work['continuous'].sum(1),[row['workJ'] for row in rows[1:]],
                       rtol=1e-5,atol=.02):
        raise ValueError('Wrong continuous work phase')
    def channel(key):
        a = np.array([b[key] for b in r])
        if a.shape != (len(rows),) or not np.isfinite(a).all():
            raise ValueError(f'Invalid {key}')
        return a
    release = channel('restReleaseJ')+channel('breakReleaseJ')
    post = channel('elasticJ')-release
    gravitational = -GRAVITY*(p[:,:,1]@m)
    kinetic = .5*(np.sum(v*v,axis=2)@m)
    channels = {k:a.sum(1) for k,a in work.items()}
    channels.update(kinetic=np.diff(kinetic),gravity=np.diff(gravitational),
                    elastic=np.diff(post),materialRelease=release[1:],
                    fractureRelease=channel('breakReleaseJ')[1:],
                    position=channel('positionJ')[1:])
    channels['mechanical'] = channels['kinetic']+channels['gravity']+channels['elastic']
    channels['beamLoss'] = -channels['beams']-channels['centred']-channels['elastic']
    result = {}
    # base indexes the velocity 0.5 ms before first contact. Include
    # that first kick and the interval ending exactly on each checkpoint.
    for t in [20,42,64,94,134,170,300]:
        end = base + 1 + 2*t
        window = slice(base,end)
        def sums(d):
            return {k:round(float(a[window].sum()/1000),6) for k,a in d.items()}
        peak = error[window]
        step, node = np.unravel_index(np.argmax(peak),peak.shape)
        result[t] = dict(kj=sums(channels), remainderKj=sums(detail),
                         peakOtherNs=float(peak[step,node]), node=int(node), ms=step/2)
    return result


def load(rig, folder):
    raw = (folder/'offset.nodes.json').read_bytes()
    tr = json.loads(raw)
    b = json.loads((folder/'film/budget.json').read_bytes())
    with gzip.open(folder/'film/loads.json.gz') as f:
        rec = json.load(f)
    flags = parse_qs(tr['query'])
    if (flags.get('pairTest')!=['offset'] or flags.get('continuous')!=['1'] or
            flags.get('rideHeight')!=['tyres'] or b['kickMs']!=0 or
            rec['query']!=tr['query']+'&record=1&clean=1&survey=1' or
            rec['nodesHash']!=hashlib.sha256(raw).hexdigest() or
            rec['rigDigest']!=tr['rigDigest'] or
            any(rec[k]!=b[k] for k in ['rigDigest','nodesHash','zero'])):
        raise ValueError('Unmatched rolling offset trace')
    frames = rec['frames']
    if ([r['step']-rec['zero'] for r in frames]!=list(range(-60,601))
            or any(len(r['cars'])!=2 for r in frames)):
        raise ValueError('Incomplete 2 kHz recording')
    report = dict(rig=tr['rigDigest'],nodesHash=b['nodesHash'],query=tr['query'],cars=[],pair={})
    prep = runpy.run_path(str(Path(__file__).with_name('prepare.py')))
    files = json.loads((rig/'files.json').read_bytes())
    if prep['rig_digest'](rig,files)!=tr['rigDigest']:
        raise ValueError('Wrong rig')
    doc = {k:v for path in files if path.endswith('.jbeam')
           for k,v in json.loads((rig/path).read_bytes()).items()}
    ids = [n[0] for _,key,*_ in doc['kit_midsize']['slots'][1:] for n in doc[key]['nodes'][1:]]
    report['centredDamping'] = frames[0]['cars'][0]['budget']['centredDamping']
    if len({car['budget']['centredDamping'] for f in frames for car in f['cars']}) != 1:
        raise ValueError('Inconsistent damping between cars')
    if report['centredDamping']:
        report['maxDampingDifferenceNs'] = max(car['budget']['centredMaxDifferenceNs']
                                               for f in frames for car in f['cars'])
        check_impulse(report["maxDampingDifferenceNs"], "centred correction")
    return tr, b, frames, doc, ids, report


def audit(rig, folder):
    tr, b, frames, doc, ids, report = load(rig,folder)
    hubs = [i for i,n in enumerate(ids) if n.startswith('hub_')]
    if not hubs:
        raise ValueError('Missing wheel nodes')
    for j in range(2):
        _,m = loads['snapshot'](tr['data'][0]['cars'][j])
        if len(m)!=len(ids) or abs(sum(m)-b['kg'])>1e-6:
            raise ValueError('Inconsistent node masses')
        result = ledger([r['cars'][j] for r in frames],m,hubs,59)
        for t,row in result.items():
            row['id']=ids[row['node']]
            for name,key in [('ordinary','pairWorkKj'),('continuous','workKj'),('kinetic','kineticKj')]:
                if abs(b['cars'][j]['series'][key][60+t*2]-row['kj'][name])>.00001:
                    raise ValueError(f'Independent budget mismatch for {name}')
        report['cars'].append(result)
    for t,a in report['cars'][0].items():
        report['pair'][t]={k:round(x+report['cars'][1][t]['kj'][k],6) for k,x in a['kj'].items()}
    return report


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('rig',type=Path)
    ap.add_argument('runs',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    results = [audit(args.rig,path) for path in args.runs]
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for path,result in zip(args.runs,results):
        print(path,result['pair'][300])
