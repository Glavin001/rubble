"""Split signed contact work into whole-car translation and relative motion.

python -I offset_exchange.py RIG SURVEY --instruments out/upper/pulse > exchange.json

Use a matched rolling offset_loads survey. Includes all detached mass.
Each work term uses the mean of the initial and final velocity of one
substep. The CC stage kinetic change instead uses the mean of predicted
and final velocity. Their difference is the cross term with earlier
impulses. Never add the two measures together. Neither is a measurement
of contact dissipation or a substitute for mechanical energy checks.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

WORK = runpy.run_path(str(Path(__file__).with_name('offset_work.py')))
BASE = 59
TIMES = (10,20,25,30,35,42,64,94,134,170,300)


def decompose(v, mass, pair, cc_dv):
    """Partition m dv · mean(v) in the track frame at each 0.5 ms step."""
    if (v.ndim != 3 or v.shape[0]<2 or v.shape[1:]!=(len(mass),3)
            or not len(mass) or mass.shape!=(len(mass),) or np.any(mass<=0)
            or pair.shape!=v[1:].shape or cc_dv.shape!=pair.shape
            or not all(np.isfinite(x).all() for x in (v,mass,pair,cc_dv))):
        raise ValueError('Invalid mass, velocity or impulses')
    avg = (v[1:]+v[:-1])*.5
    bulk = np.average(avg,axis=1,weights=mass)[:,None]
    cc = cc_dv*mass[:,None]
    change = np.diff(v,axis=0)*mass[:,None]
    dot = lambda a,b: np.einsum('tni,tni->t',a,b)
    terms = {}
    for key,dp in [('ordinary',pair),('continuous',cc),('other',change-pair-cc)]:
        terms[key] = dict(impulseNs=dp.sum(1),signedJ=dot(dp,avg),
                          translationJ=dot(dp,bulk),relativeJ=dot(dp,avg-bulk))
    # Independent predictor-to-final ΔK. Its discrepancy with integrator
    # work is 0.5 dp_cc · (v_predicted - v_start) for each node.
    before = v[1:]-cc_dv
    cc_stage = .5*dot(mass[:,None]*(v[1:]+before),v[1:]-before)
    cross = .5*dot(cc,before-v[:-1])
    if not np.allclose(cc_stage,terms['continuous']['signedJ']+cross,atol=1e-7,rtol=1e-10):
        raise ValueError('Continuous stage mismatch')
    terms['continuous'].update(stageKineticJ=cc_stage,crossJ=cross)
    cm = np.average(v,axis=1,weights=mass)
    delta_bulk = .5*mass.sum()*np.diff((cm**2).sum(1))
    delta_total = .5*np.diff((v**2).sum(2)@mass)
    for key,expected in [('translationJ',delta_bulk),('relativeJ',delta_total-delta_bulk)]:
        if not np.allclose(sum(s[key] for s in terms.values()),expected,atol=1e-7,rtol=1e-10):
            raise ValueError('Kinetic partition mismatch')
    return terms


def car(rows,mass,s):
    data = [r['budget'] for r in rows[BASE:]]
    v = np.array([r['velocity'] for r in data]).reshape(len(data),len(mass),3)
    pair = WORK['sparse']('nextPairNs',data[:-1],len(mass))
    cc_dv = WORK['sparse']('ccDv',data[1:],len(mass))
    terms = decompose(v,mass,pair,cc_dv)
    if len(rows)!=661 or not np.array_equal(s['sinceKickMs'],np.arange(-30,300.5,.5)):
        raise ValueError('Unexpected survey clock')
    if not np.allclose(terms['continuous']['impulseNs'],[r['impulseNs'] for r in rows[BASE+1:]],
                       atol=.00001,rtol=0):
        raise ValueError('Stale CC impulses')
    for key,name in [('ordinary','pairWorkKj'),('continuous','workKj')]:
        if not np.allclose(terms[key]['signedJ'].cumsum()/1000,s[name][BASE+1:],atol=.000006,rtol=0):
            raise ValueError('Work differs from survey')
    return terms


def summarize(terms):
    result = {}
    for t in TIMES:
        result[t] = {}
        for channel,columns in terms.items():
            values = {}
            for key,x in columns.items():
                total = x[:2*t+1].sum(0)
                if key=='impulseNs':
                    values[key] = np.round(total,4).tolist()
                else:
                    values[key[:-1]+'Kj'] = round(float(total)/1000,6)
            result[t][channel] = values
    return result


def intervals(s,pulse,target):
    """Matched finite differences from position. Shift each window as a unit.
    Displacements start at the kick. Momentum includes the kick on the first row.
    """
    if (pulse['test']!=7371 or pulse['ms']!=list(range(-20,301)) or
            not np.array_equal(s['sinceKickMs'],np.arange(-30,300.5,.5))):
        raise ValueError('Unexpected comparison clock')
    sensors = pulse['cars'][1]
    out = []
    start = 0
    for end in TIMES:
        if end>134:
            break
        first = 2*start+1 if start else 0
        ns = {key:round(float(vals['impulseNs'][first:2*end+1,2].sum()),3)
              for key,vals in target.items()}
        row = dict(startMs=start,endMs=end,trackImpulseNs=ns)
        for site,key,ref in [('sill','sillM','sillMean'),('mounted','mountedM','cg')]:
            x = np.array(s[key])
            y = np.array(sensors[ref]['m'])
            if (x.shape!=(661,) or y.shape!=(321,) or
                    not np.isfinite(x).all() or not np.isfinite(y).all()):
                raise ValueError('Invalid travel trace')
            factor = 1000/(end-start)
            sim = factor*(x[60+2*end]-x[60+2*start])
            speeds = [factor*(y[20+end+d]-y[20+start+d]) for d in (-1,0,1)]
            row[site] = dict(simMps=round(float(sim),3),testMps=round(float(speeds[1]),3),
                leadMps=round(float(sim-speeds[1]),3),
                leadRangeMps=np.round([sim-max(speeds),sim-min(speeds)],3).tolist())
        out.append(row)
        start = end
    return out


def audit(rig,folder,instruments=None):
    trace,b,frames,_,ids,report = WORK['load'](rig,folder)
    if len(b['cars'])!=2:
        raise ValueError('Expected two cars')
    reference,expected = WORK['loads']['snapshot'](trace['data'][0]['cars'][0])
    terms = []
    for k in (0,1):
        mass = WORK['loads']['snapshot'](trace['data'][0]['cars'][k])[1]
        if len(mass)!=len(ids) or not np.array_equal(expected,mass) or abs(mass.sum()-b['kg'])>1e-6:
            raise ValueError('Wrong mass')
        terms.append(car([f['cars'][k] for f in frames],mass,b['cars'][k]['series']))
    striker,target = terms
    pair = {k:{name:x+target[k][name] for name,x in v.items()} for k,v in striker.items()}
    # Same impulse closure check as offset_transfer_path, for all axes.
    if np.max(abs(pair['ordinary']['impulseNs']))>.1:
        raise ValueError('Unbalanced ordinary impulses')
    report.update(cars=[summarize(c) for c in terms], pair=summarize(pair),
                  signedWorkKj=WORK['loads']['signed_work'](b['cars']),
                  notes=['Cumulative from -0.5 ms through each key, A then B. World XYZ including detached mass.',
                         'Signed equals translation plus relative, including rotation and fragments.',
                         'Continuous includes self. Other includes structural, gravitational, tyre and road impulses.',
                         'Stage kinetic equals continuous signed plus cross. Excludes changes in stored energy.',
                         'These are kinetic partitions. Do not infer dissipation or add stage kinetic again.'])
    if instruments is not None:
        if b.get('assembly')!='subcompact' or b['launchKmh']!=115:
            raise ValueError('Need the compact 115 km/h launch')
        pulse = runpy.run_path(str(Path(__file__).with_name('offset_instruments.py')))['build'](instruments)
        # Check both simulated sensor tracks against this exact 2 kHz motion.
        p = np.array([f['cars'][1]['after'] for f in frames]).reshape(len(frames),len(expected),3)
        motion = WORK['loads']['motion'](reference,expected,p,b['indices']['cabin'],60)
        motion.update(WORK['loads']['lower_tracks'](p,b['indices'],60))
        series = b['cars'][1]['series']
        for key in ('mountedM','sillM'):
            if not np.allclose(motion[key],series[key],atol=.000006,rtol=0):
                raise ValueError('Stale sensor track')
        report.update(targetWindows=intervals(series,pulse,target),
                      reference=pulse['method'],channels=pulse['channels'])
        report['notes'].extend([
            'B mean track speeds from displacement. Lead is simulation minus test. Range shifts test by −1, 0, +1 ms.',
            'Sill and mount are proxies. The CG accelerometer is cabin mounted. Neither measures total momentum.',
            'Impulse windows end inclusive and start exclusive, except the first includes the kick.'])
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--instruments',type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2,allow_nan=False))
