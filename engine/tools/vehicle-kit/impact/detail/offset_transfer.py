"""C004 target cover. Find which load paths remain after a local tear.

The Chrome recording contains contact impulses and velocities, not beam
forces. Report the measured change in momentum and the contact part of
it separately. Estimate the internal cover links crossing into the
right wing and loads on the arch using the unfiltered NORMAL rule on observed positions and
velocities. This is a section estimate, not a replay or an energy ledger.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy

import numpy as np

loads = runpy.run_path(str(Path(__file__).with_name('offset_loads.py')))
DT = .0005
SEAM = ('bpfs1l', 'bpfs2l')


def verify_no_slit(base, candidate):
    """An upper bound only. Past the limit the two active links become elastic."""
    files = json.loads((base/'files.json').read_bytes())
    path = 'kit_midsize/kit_midsize_bumper_F.jbeam'
    if path not in files or any((base/f).read_bytes() != (candidate/f).read_bytes()
                                for f in ['files.json',*files] if f != path):
        raise ValueError('Expected the front cover as the only changed file')
    data = json.loads((base/path).read_bytes())
    pending = {frozenset(n[:-1]+s for n in SEAM) for s in 'lr'}
    for a,b,spec in data['kit_midsize_bumper_F']['beams'][1:]:
        edge = frozenset((a,b))
        if edge in pending:
            if spec.get('rubbleBreakAtExpansion') is not True or spec.get('breakGroupType'):
                raise ValueError('Expected active rupturing links in base')
            pending.remove(edge)
            spec['rubbleBreakAtExpansion'] = False
    if pending or data != json.loads((candidate/path).read_bytes()):
        raise ValueError('Only mirrored seam rupture flags may change')


def connectivity(links, broken, ms, source):
    """Count direct bridges and reachable cover nodes without outside mounts."""
    live = [(a, b) for a, b in links if broken.get(frozenset((a, b)), np.inf) > ms]
    reached = {source}
    while True:
        step = {n for a, b in live if a in reached or b in reached for n in (a, b)}
        if not step-reached:
            break
        reached |= step
    return dict(ms=ms, links=len(live), reachable=len(reached),
                rightReachable=sum(n.endswith('r') for n in reached),
                leftRight=sum({a[-1], b[-1]} == {'l', 'r'} for a, b in live),
                centreRight=sum({a[-1], b[-1]} == {'c', 'r'} for a, b in live))


def section_force(spec, spawn, length, rate):
    """Signed pull in N. Plastic rest starts at spawn, 30 ms before contact.

    Mirrors the plastic return and hardening of jbeam_force_filtered in
    explicit_beams.rs with keep=true, plastic=0. No clamp or extension
    beyond the measured loss step is used as evidence of transmitted force.
    """
    required = {'beamSpring', 'beamDamp', 'beamDeform', 'beamStrength', 'beamType',
                'breakGroup', 'deformLimitExpansion', 'rubbleBreakAtExpansion'}
    if (set(spec)-{'breakGroupType','rubbleTensionYield'} != required or spec['beamType'] != '|NORMAL'
            or (spec['beamStrength'] != 'FLT_MAX' and not 0 < spec['beamStrength'] < np.inf)):
        raise ValueError('Unsupported cover beam law')
    k, c, y, expansion = (spec[s] for s in ('beamSpring', 'beamDamp', 'beamDeform',
                                           'deformLimitExpansion'))
    if not (np.isfinite([k, c, y, expansion, spawn]).all() and min(k,y,spawn,expansion)>0 and c>=0):
        raise ValueError('Invalid cover law')
    rest = spawn
    compressive = y
    tensile = spec.get('rubbleTensionYield', y)
    if type(tensile) not in (float, int) or not 0 < tensile < np.inf:
        raise ValueError('Invalid tensile yield')
    limit = spawn*(1+expansion)
    out = []
    for span, speed in zip(length, rate, strict=True):
        old = rest
        elastic = k*(span-rest)
        force = elastic+c*speed
        if min(force, elastic) > tensile:
            free = span-tensile/k
            rest = min(free, limit)
            force = k*(span-rest)+c*speed if free > limit else (force+tensile)/2
            tensile *= rest/old
        elif max(force, elastic) < -compressive:
            free = span+compressive/k
            rest = min(old, max(free, .1))
            force = k*(span-rest)+c*speed if free < .1 else (force-compressive)/2
            compressive *= old/rest
        out.append(force)
    return np.asarray(out)


def contact(rows, mass):
    """The ordinary impulse is queued for the next step, continuous is immediate."""
    out = np.zeros((len(rows), len(mass), 3))
    for i, row in enumerate(rows):
        for n, dv in row['ccDv']:
            out[i, n] += mass[n]*np.asarray(dv)
        if i+1 < len(rows):
            for n, impulse in row['nextPairNs']:
                out[i+1, n] += impulse
    return out



def section(links, inside, origin, broken, ids, rest, xyz, vel, times):
    """Positive force pulls an inside node toward its outside neighbour."""
    total = {}
    peaks = {}
    for (a, b), spec in links.items():
        if (a in inside) == (b in inside):
            continue
        if b in inside:
            a, b = b, a
        i, j = ids[a], ids[b]
        # A force at t acts on the state recorded at t-0.5 ms.
        stop = np.searchsorted(times, broken.get(frozenset((a,b)), np.inf))
        if stop < 2 or times[stop-1] < 0:
            raise ValueError('Missing intact approach')
        delta = xyz[:stop-1, j]-xyz[:stop-1, i]
        length = np.linalg.norm(delta, axis=1)
        if not (length > 0).all():
            raise ValueError('Collapsed cover link')
        axis = delta/length[:, None]
        rate = ((vel[:stop-1, j]-vel[:stop-1, i])*axis).sum(1)
        force = section_force(spec, np.linalg.norm(rest[j]-rest[i]), length, rate)
        kind = origin(b)
        vec, pull = total.setdefault(kind, (np.zeros((len(times),3)), np.zeros(len(times))))
        vec[1:stop] += axis*force[:,None]*DT
        pull[1:stop] += np.maximum(force,0)*DT
        if kind in ('lamp','body'):
            active = (times[1:stop]>=0) & (times[1:stop]<=134)
            peaks[a+'-'+b] = dict(peakTensionN=round(float(max(0,force[active].max()))),
                                 proofN=spec['beamDeform'], lostMs=broken.get(frozenset((a,b))))
    return total, peaks


def vector(j, rotation, window):
    return np.einsum('ti,tij->j', j[window], rotation[window]).round(3).tolist()


def balance(dp, pair, gravity, sections, rotation, window):
    """Unmodelled terms include self-contact, damping and truncation error."""
    residual = dp-pair-gravity-sum(net for net,_ in sections.values())
    return dict(deltaPNs=vector(dp,rotation,window), pairNs=vector(pair,rotation,window),
                estimatedNs={k:vector(net,rotation,window) for k,(net,_) in sections.items()},
                residualNs=vector(residual,rotation,window),
                sumResidualNormNs=round(float(np.linalg.norm(residual[window],axis=1).sum()),3))


def analyse(rig, run, trial=False):
    budget = loads['audit'](rig, run, trial=trial)
    if budget['launchKmh'] != 115 or budget['firstNodes'][1] != 'bpfs3l':
        raise ValueError('Check 7371 speed and first B contact before comparing paths')
    doc = {k:v for file in json.loads((rig/'files.json').read_bytes()) if file.endswith('.jbeam')
           for k,v in json.loads((rig/file).read_bytes()).items()}
    parts = [doc[n] for _,n,*_ in doc['kit_midsize']['slots'][1:]]
    rows = [r for p in parts for r in p['nodes'][1:]]
    ids = {r[0]:i for i,r in enumerate(rows)}
    rest = np.array([(x,z,-y) for _,x,y,z,*_ in rows])
    _, mass = loads['snapshot'](json.loads((run/'offset.nodes.json').read_bytes())['data'][0]['cars'][1])
    cover = doc['kit_midsize_bumper_F']
    own = {n[0] for n in cover['nodes'][1:]}
    if {n[-1] for n in own} != set('lrc') or not all(n.startswith('bpf') for n in own):
        raise ValueError('Review cover node selection')
    links = {(a,b):s for a,b,s in cover['beams'][1:] if a in own and b in own}
    if len({frozenset((a,b)) for a,b in links}) != sum(
            a in own and b in own for a,b,s in cover['beams'][1:]):
        raise ValueError('Ambiguous cover links')
    broken = {frozenset((a,b)):ms for a,b,ms in budget['cars'][1]['breaks']}
    events = sorted({broken[frozenset(e)] for e in links if frozenset(e) in broken})
    first = events[0] if events else None
    with gzip.open(run/'film/loads.json.gz') as f:
        rec = json.load(f)
    times = (np.array([s['step'] for s in rec['frames']])-budget['kickStep'])/2
    if not np.all(np.diff(times)==.5) or times[0]>=0 or times[-1]<170:
        raise ValueError('Expected uninterrupted 2 kHz approach and crash')
    target = [s['cars'][1] for s in rec['frames']]
    records = [s['budget'] for s in target]
    xyz = np.array([s['after'] for s in target]).reshape(len(times),-1,3)
    v = np.array([s['velocity'] for s in records]).reshape(xyz.shape)
    rotation = loads['cabin_fit'](rest, xyz, budget['indices']['cabin'])[1]
    right = {n for n in own if n.endswith('r')}
    arch = {'bpf3r', 'bpf2r', 'bpfs4r'}
    arch_links = {}
    for part in parts:
        for a,b,spec in part.get('beams', [])[1:]:
            if (a in arch) != (b in arch):
                if (a,b) in arch_links or (b,a) in arch_links:
                    raise ValueError('Ambiguous arch link')
                arch_links[a,b] = spec

    def origin(n):
        if n in own:
            return 'cover'
        if n.startswith('headlamp_r_'):
            return 'lamp'
        if n in {row[0] for row in doc['kit_midsize_body']['nodes'][1:]}:
            return 'body'
        raise ValueError(f'Unknown arch link to {n}')

    states = broken, ids, rest, xyz, v, times
    estimate, _ = section(links, right, lambda n:n[-1], *states)
    supports, peaks = section(arch_links, arch, origin, *states)
    hit = contact(records, mass)
    dp = np.diff(v, axis=0, prepend=v[:1])*mass[:,None]
    arch_ids = [ids[n] for n in sorted(arch)]
    gravity = np.array([0.,-float(np.float32(9.807))*DT*mass[arch_ids].sum(),0.])
    arch_balance = balance(dp[:,arch_ids].sum(1), hit[:,arch_ids].sum(1), gravity,
                           supports, rotation, (times>=0)&(times<=134))
    indices = [ids[n] for n in sorted(right)]
    pair = hit[:,indices].sum(1)
    change = dp[:,indices].sum(1)

    def interval(lo, hi):
        window = (times > lo) & (times <= hi)
        predicted = {side:dict(netNs=vector(j,rotation,window), tensileNs=round(float(pull[window].sum()),3))
                     for side,(j,pull) in estimate.items()}
        return dict(afterMs=lo, throughMs=hi, steps=int(window.sum()),
                    rightDeltaPNs=vector(change,rotation,window), rightPairNs=vector(pair,rotation,window),
                    rightOtherNs=vector(change-pair,rotation,window),
                    estimateFromLeft=predicted['l'], estimateFromCentre=predicted['c'])

    def span(a,b):
        x = np.linalg.norm(xyz[:,ids[a]]-xyz[:,ids[b]],axis=1)
        loss = broken.get(frozenset((a,b)))
        live = (times>=0) & (times<=134) & (times < (loss if loss is not None else np.inf))
        change = 100*(x/x[0]-1)
        return dict(ends=[a,b], lostMs=loss, peakIntactPct=round(float(change[live].max()),2),
                    at134Pct=round(float(change[times==134].item()),2))

    keys = sorted({-.5,16.5,34,64,134,145,170,*[t for t in events if 0<=t<=170]})
    first_links = [e for e in links if first is not None and broken.get(frozenset(e))==first]
    return dict(rigDigest=budget['rigDigest'], nodesHash=budget['nodesHash'], target='B',
                signedSystemWorkKj=loads['signed_work'](budget['cars']), coverNodes=len(own),
                firstTearMs=first, firstTearLinks=first_links,
                firstActiveLinks=[e for e in first_links if not links[e].get('breakGroupType')],
                topology=[connectivity(links,broken,t,'bpfs3l') for t in keys],
                spans=[span(*e) for e in [SEAM, ('bpfs2l','bpfs0c'), ('bpfs0c','bpfs2r'),
                                          ('bpfs3l','bpfs3r')]],
                intervals=[interval(a,b) for a,b in zip(keys,keys[1:])],
                axes=['left','up','forward'], archThrough134=dict(nodes=sorted(arch),
                    balance=arch_balance, estimatedMounts=peaks),
                limits='Per-step vectors in B cabin axes. Other includes all non-pair terms. '
                       'Section forces estimated from spawn rest and recorded kinematics, '
                       'excluding loss steps. Tensile sums do not cancel. Connectivity is not force.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--trial', action='store_true')
    parser.add_argument('--no-slit-base', type=Path,
                        help='Verify a diagnostic export disables only BOTH seam rupture flags')
    args = parser.parse_args()
    if args.no_slit_base:
        verify_no_slit(args.no_slit_base,args.rig)
    report = analyse(args.rig,args.run,args.trial)
    if args.no_slit_base:
        report['noSlitBase'] = str(args.no_slit_base)
    print(json.dumps(report, indent=2,allow_nan=False))
