"""Trace the early engine load into each carrier in a compact 7371 survey.

python -I offset_mount_path.py out/rail/compact/wing3 out/p0/compactRoadHalf115

Use a complete, rolling 2 kHz ledger. Resolve the plain generated mounts
and compression stops from observed step starts. Require their resultant
to agree with the independently recorded engine beam impulses at every
step. No resimulation, fitting or inference of lost kinetic energy.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

PATH = runpy.run_path(str(Path(__file__).with_name('offset_transfer_path.py')))
WORK = PATH['WORK']
END = 42
ZERO = 60
DT = .0005


def links(parts, ids, breaks):
    """Include both ends of the cut even if the carrier authored the beam."""
    engine = {n[0] for n in parts['engine']['nodes'][1:]}
    index = {name:i for i,name in enumerate(ids)}
    if not engine or len(index)!=len(ids) or not engine<=index.keys():
        raise ValueError('Missing or ambiguous engine nodes')
    if any((a in engine) != (z in engine) and ms<=END for a,z,ms in breaks):
        raise ValueError('Engine connection broke during early transfer')
    rows = []
    for part in parts.values():
        for a,z,q in part['beams'][1:]:
            if (a in engine)==(z in engine):
                continue
            if z in engine:
                a,z=z,a
            stop = q['beamType']=='|SUPPORT'
            fields = {'beamDamp','beamSpring','beamDeform','beamType','beamStrength','breakGroup'}
            if stop:
                fields.update(('beamLongBound','beamPrecompression'))
            if (set(q)!=fields or q['beamType'] not in ('|NORMAL','|SUPPORT')
                    or bool(q['breakGroup'])==stop):
                raise ValueError(f'Unsupported engine connection {a} {z}')
            rows.append((index[a],index[z],q))
    if not rows:
        raise ValueError('No engine attachments')
    return sorted(index[n] for n in engine), rows


def reconstruct(reference, starts, velocities, rows):
    """Impulse on the carrier. Only plain generated links without filters,
    expansion limits or nonzero plastic coefficients. Use the two yield
    branches of explicit_beams::jbeam_force_filtered, including hardening.
    """
    if (starts.ndim!=3 or starts.shape[1:]!=reference.shape or starts.shape[-1]!=3
            or velocities.shape!=starts.shape or not len(starts) or not rows
            or not all(np.isfinite(x).all() for x in (reference,starts,velocities))):
        raise ValueError('Invalid engine motion')
    a,b = np.array([(i,j) for i,j,_ in rows]).T
    def values(key):
        return np.array([q.get(key,1.) for _,_,q in rows], dtype=float)
    k,c,tc,pre = map(values,('beamSpring','beamDamp','beamDeform','beamPrecompression'))
    tt = tc.copy()
    stop = np.array([q['beamType']=='|SUPPORT' for _,_,q in rows])
    rest = np.linalg.norm(reference[a]-reference[b],axis=1)*pre
    delta = starts[:,a]-starts[:,b]
    length = np.linalg.norm(delta,axis=2)
    if (np.any(length<=0) or np.any(c<0) or np.any(k<=0) or np.any(tc<=0)
            or np.any(rest<=0) or not np.isfinite([k,c,tc,rest]).all()):
        raise ValueError('Invalid engine link')
    n = delta/length[:,:,None]
    speed = ((velocities[:,a]-velocities[:,b])*n).sum(axis=2)
    out = np.empty_like(delta,dtype=float)
    for t,l in enumerate(length):
        e = l-rest
        f = np.where(stop & (e>0),0.,-e*k-c*speed[t])
        shorten = (f>tc) & (e+tc/k<0)
        extend = (-f>tt) & (e-tt/k>0)
        new = np.where(shorten,np.minimum(rest,np.maximum(.1,l+tc/k)),
                       np.where(extend,l-tt/k,rest))
        f[shorten] = .5*(f[shorten]+tc[shorten])
        limited = shorten & (l+tc/k<.1)
        f[limited] = (-k*(l-new)-c*speed[t])[limited]
        f[extend] = .5*(f[extend]-tt[extend])
        tc[shorten] *= rest[shorten]/new[shorten]
        tt[extend] *= new[extend]/rest[extend]
        rest = new
        out[t] = -DT*f[:,None]*n[t]
    return out


def verify(out, recorded):
    # Float32 start positions include world translation. Check all three
    # directions individually at each step, before opposite errors can cancel.
    if recorded.shape!=(len(out),3) or not len(out):
        raise ValueError('Invalid beam ledger')
    err = np.linalg.norm(out.sum(axis=1)+recorded,axis=1)
    if not np.isfinite(err).all() or err.max()>.002:
        raise ValueError(f'Engine force mismatch at {err.argmax()/2} ms, {err.max()} N s')
    return float(err.max())


def window(first, last, signals, engine, out, rows, centred, ids, indices):
    s = slice(0 if first is None else 2*first+1,2*last+1)
    delta = signals[s].sum(axis=0)
    by_site = {}
    for (a,z,q),impulse in zip(rows,out[s,:,2].sum(axis=0),strict=True):
        site = q['breakGroup'] or 'stops'
        by_site[site] = by_site.get(site,0.)+impulse
    result = dict(fromExclusiveMs=first,throughMs=last,
                  vehicle=PATH['totals'](delta),engine=PATH['totals'](delta[engine]),
                  sill=PATH['totals'](delta[indices['sill']]),
                  cabin=PATH['totals'](delta[indices['cabin']]),
                  carrierNs={k:round(float(x),3) for k,x in by_site.items()},
                  carrierCentredNs=round(float(-centred[s].sum()),3))
    if first==20 and last==END:
        result['links'] = [dict(site=q['breakGroup'] or 'stops',a=ids[a],b=ids[z],
                                carrierNs=round(float(x),3))
                           for (a,z,q),x in zip(rows,out[s,:,2].sum(axis=0),strict=True)]
        result['engineContinuousNs'] = {ids[i]:round(float(delta[i,1]),3) for i in engine}
    return result


def audit(rig,folder):
    trace,b,frames,doc,ids,report = WORK['load'](rig,folder)
    if b.get('assembly')!='subcompact' or b['launchKmh']!=115:
        raise ValueError('Expected a fitted compact 115 km/h launch')
    parts = {k.removeprefix('kit_midsize_'):doc[k] for _,k,*_ in doc['kit_midsize']['slots'][1:]}
    end = ZERO+2*END
    for i,car in enumerate(b['cars']):
        reference,mass = WORK['loads']['snapshot'](trace['data'][0]['cars'][i])
        if len(ids)!=len(mass) or abs(mass.sum()-b['kg'])>1e-6:
            raise ValueError('Wrong mass')
        samples = [f['cars'][i] for f in frames]
        signals = PATH['channels'](samples,mass,car['series'])[-1]
        engine,rows = links(parts,ids,car['breaks'])
        p = np.array([s['after'] for s in samples[:end]]).reshape(end,len(ids),3)
        def ledger(key,start,stop):
            return np.array([s['budget'][key] for s in samples[start:stop]]).reshape(-1,len(ids),3)
        # Include pre-impact travel in the rest length history.
        out = reconstruct(reference,p,ledger('velocity',0,end),rows)[ZERO-1:]
        measured = ledger('beamNs',ZERO,end+1)[:,engine].sum(axis=1)
        error = verify(out,measured)
        centred = signals[:len(out),engine,2].sum(axis=1)-measured[:,2]
        windows = [window(lo,hi,signals,engine,out,rows,centred,ids,b['indices'])
                   for lo,hi in [(None,20),(20,25),(25,30),(30,35),(35,42),(20,42)]]
        report['cars'].append(dict(maxStepResidualNs=error,windows=windows))
    report.update(signedWorkKj=WORK['loads']['signed_work'](b['cars']),notes=[
        'Cars A then B. All impulses in track +Z N s. First interval includes the kick. Last overlaps four subintervals.',
        'Positive carrier impulse acts on the other end of an engine link. Centred correction is separate.',
        'Continuous includes self. Other includes road. Signed contact work covers the whole recording.',
        'Step residual is the peak norm of the 3D sum. Individual link shares are estimates, not independent measurements.',
        'A carrier can be a battery or remote body point. These are not direct sill impulses or proof of causation.'])
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig',type=Path)
    parser.add_argument('folder',type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2,allow_nan=False))
