#!/usr/bin/env python3
"""A car's crashes against the range of several reference cars: is each measure inside it?

    python3 -I tools/vehicle-kit/ref_range.py CAR_DIR REF_DIR [REF_DIR ...]

CAR_DIR is a `car.sh` result (out/kit/NAME/HASH), or several meshes of one car joined by commas
(`floors.sh`'s x* folders: each row is then their median, the reduction's noise taken out; energy created their most); each REF_DIR a reference's cached crashes
(out/kit/ref/REF), all with `<scenario>-<speed>.json` from `crash_ref`. Run car.sh once per
reference with the same CRASHES (e.g. "S11:56 S01:64 S13:32 S11:80 S01:80 S13:80"). Prints,
per crash, the car's peak deceleration, crush, pitch, door openings, roof, cabin width, side
crush, fastenings opened, seam opening (90th percentile), rebound (leaving speed over arriving speed
along the travel: the share of the crash the structure gives back) and energy created beside the references' least and most, and how many are inside.
With several meshes, a row whose median is out but one of whose meshes is inside is marked
`noise` (the difference is inside the reduction's own layout spread) and counted apart: the
strict count is unchanged.
Energy created passes at 0.1 % or less; the fastening count (the car's break groups) is one
row before the crashes. Standard library only; the output is local.
"""
import json,sys,os
tws=sys.argv[1].split(','); tw=tws[0]; refs=sys.argv[2:]
med=lambda v: sorted(v)[len(v)//2] if len(v)%2 else 0.5*(sorted(v)[len(v)//2-1]+sorted(v)[len(v)//2])
M=[('peak decel g','car.decel_peak_g',1),('crush peak mm','car.crush_peak',1000),('pitch peak deg','car.pitch_peak_deg',1),
   ('door L peak mm','car.gauge.door_left.change_peak',1000),('door R peak mm','car.gauge.door_right.change_peak',1000),
   ('roof peak mm','car.gauge.roof_height.change_peak',1000),('cabin width peak mm','car.gauge.cabin_width.change_peak',1000),
   ('side crush L mm','car.side_crush_left_peak',1000),('fastenings opened','car.fastenings_opened',1),('seam open p90 mm','car.seam.open_p90',1000),
   ('rebound %','x.rebound',100),('energy created %','all.energy_gain_frac',100)]
def load(path):
    """A crash's metrics, with the rebound: the speed it leaves at as a share of the speed it arrived at, along its travel."""
    m=json.load(open(path))['metrics']; a0,a1=m.get('all.momentum_along_start'),m.get('all.momentum_along_end')
    if a0 and a1 is not None: m['x.rebound']=-a1/a0
    return m
inside=total=noise=0
F=[json.load(open(os.path.join(d,'S11-56.json')))['metrics'].get('car.fastenings') for d in tws[:1]+refs if os.path.exists(os.path.join(d,'S11-56.json'))]
if F and None not in F:
    ok=min(F[1:])<=F[0]<=max(F[1:]); total+=1; inside+=ok
    print(f'  fastenings             twin {F[0]:8.0f}   refs {min(F[1:]):8.0f}..{max(F[1:]):8.0f}   {"in" if ok else "OUT"}')
# RANGE_CRASHES="S11-40 S11-56 ..." (unset: the six below) chooses the crashes
for c in (os.environ.get('RANGE_CRASHES') or 'S11-56 S01-64 S13-32 S11-80 S01-80 S13-80').split():
    f=os.path.join(tw,c+'.json')
    if not os.path.exists(f): continue
    Ts=[load(os.path.join(d,c+'.json')) for d in tws if os.path.exists(os.path.join(d,c+'.json'))]
    T={k:(max if k=='all.energy_gain_frac' else med)([t[k] for t in Ts]) for k in Ts[0] if all(k in t for t in Ts)}; R=[load(os.path.join(r,c+'.json')) for r in refs if os.path.exists(os.path.join(r,c+'.json'))]
    print(f'## {c} (references: {len(R)})')
    for lab,k,s in M:
        if k not in T or any(k not in r for r in R): continue
        v=T[k]*s; vs=[r[k]*s for r in R]
        if k=='all.energy_gain_frac': ok=v<=0.1
        else: ok=min(vs)<=v<=max(vs)
        total+=1; inside+=ok
        # (a mesh inside where the median is out: the layouts' spread covers the difference)
        nz=not ok and k!='all.energy_gain_frac' and len(Ts)>1 and any(min(vs)<=t[k]*s<=max(vs) for t in Ts if k in t)
        noise+=nz
        print(f'  {lab:22s} twin {v:8.1f}   refs {min(vs):8.1f}..{max(vs):8.1f}   {"in" if ok else ("OUT noise" if nz else "OUT")}')
print(f'{inside} of {total} inside the references\' range' + (f'; {inside+noise} counting {noise} out by less than the meshes\' own spread' if noise else ''))
