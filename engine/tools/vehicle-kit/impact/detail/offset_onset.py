"""Check C009 paint against both hood depths, then compare B's sills to 7371.

python -I offset_onset.py COMPACT_RIG SHORT_TRIAL UDS_DIR PAIRED_FILM
Use only paired hand keys before 100 ms. Depth is along a camera ray's
optical axis, taken from surviving collision faces. This is a layering
diagnostic. Neither contact nor penetration follows from a projected overlap.
"""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).parent
GEOM = runpy.run_path(str(HERE / 'offset_geometry.py'))
TRIAL = GEOM['TRIAL']
TRACKS = TRIAL['tracks']
W, H = 1152, 768


def nearest(uv, z, faces, pixels):
    """Perspective-correct depth at pixel centres, with infinity for uncovered rays."""
    depth = np.full(len(pixels), np.inf)
    uv, z = np.asarray(uv), np.asarray(z)
    if not np.all(np.isfinite(z) & (z > 0)):
        raise ValueError('Invalid camera depth')
    for ids in faces:
        matrix = np.column_stack((uv[ids], np.ones(3)))
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        bary = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(matrix)
        inside = (bary >= -1e-10).all(axis=1)
        depth[inside] = np.minimum(depth[inside], 1/(bary[inside] @ (1/z[ids])))
    return depth


def overlap(surfaces):
    """Both live hoods, regardless of visibility through any other geometry."""
    lo = np.maximum(np.max([np.min(s[0],axis=0) for s in surfaces], axis=0), 0)
    hi = np.minimum(np.min([np.max(s[0],axis=0) for s in surfaces], axis=0), 1)
    x,y = np.meshgrid(*(np.arange(int(a*d), int(np.ceil(b*d))) for a,b,d in zip(lo,hi,(W,H))))
    pixels = (np.column_stack((x.ravel(),y.ravel()))+.5)/[W,H]
    a,b = [nearest(*s,pixels) for s in surfaces]
    shared = np.isfinite(a) & np.isfinite(b)
    gap = (a[shared]-b[shared])*1000
    return dict(sharedPx=len(gap), bNearerPx=int((gap>0).sum()),
                bLeadMedianMm=round(float(np.median(gap)),1) if len(gap) else None)


def layers(section, rgb, i, surfaces):
    line = section['skin']
    if not line:
        return None
    y = int(H*line[0][1])
    x = np.arange(*(int(np.ceil(W*p[0])) for p in line))
    pixels = np.column_stack(((x+.5)/W, np.full(len(x), (y+.5)/H)))
    own, other = [nearest(*surfaces[k], pixels) for k in (i, 1-i)]
    covered = np.flatnonzero(np.isfinite(own))
    gaps = int(np.isinf(own[covered[0]:covered[-1]]).sum()) if len(covered) else None
    # Match offset_tracks.sections' colour rule. Count only the strip outside
    # the visible scan, distinguishing blue/red paint from dark gaps and tape.
    paint = np.frombuffer(rgb, np.uint8).reshape(H, W, 3)[y, x].astype(int)
    r, g, b = paint.T
    primary, rival = (b, r) if i == 0 else (r, b)
    tint = (primary-rival > 18) & (primary-g > 5)
    visible = section['visible']
    clipped = np.ones(len(x), bool)
    if visible:
        lo, hi = [round(W*p[0]) for p in visible]
        clipped = (x < lo) | (x >= hi)
    return dict(y=y, clippedPx=int(clipped.sum()), rivalPaintPx=int((clipped & tint).sum()),
                rivalPaintOnlyRivalFacePx=int((clipped & tint & np.isinf(own) & np.isfinite(other)).sum()),
                sharedFacePx=int((np.isfinite(own) & np.isfinite(other)).sum()), internalGapPx=gaps)


def surface(cameras, frame):
    views = frame['views']
    uv = views['009']['nodes']
    xyz = np.array([GEOM['triangulate'](cameras, views, 'nodes', j) for j in range(len(uv))])
    eye, basis, _ = GEOM['camera_basis'](cameras['009'])
    return uv, (xyz-eye) @ basis[2], frame['triangles']


def compare(trial, hood, folder):
    traces = [TRIAL['read'](HERE/f'7371-{name}.json')['009'] for name in TRIAL['ROLES']]
    base, rows = [], []
    for j, shot in enumerate(trial['shots']):
        t = shot['ms']
        if t > 100 or not all(str(t) in trace['keys'] for trace in traces):
            continue
        rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(folder/'film'/f'009-{t}.jpg'),
            '-vf','scale=1152:768','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
        surfaces = [surface(trial['cameras'], f) for f in shot['tracks']]
        row = dict(ms=t, hoodOverlap=overlap(surfaces))
        for i, role in enumerate(TRIAL['ROLES']):
            ref = TRACKS['reference'](traces[i], t)
            section = TRACKS['sections'](shot['tracks'][i], ref, rgb, i)
            lengths = {k:TRACKS['length'](line) for k,line in section.items()}
            if t == 0:
                if not all(lengths.values()) or lengths['real'] <= 10:
                    raise ValueError('Missing initial section')
                base.append(lengths)
            pct = {k:round(100*v/base[i][k],1) if v else None for k,v in lengths.items()}
            # Same ±5 px endpoint sensitivity as offset_tracks.measure, not a CI.
            bounds = [round(100*(lengths['real']+d)/(base[i]['real']-d),1) for d in (-10,10)]
            fixed = hood[role][j]
            row[role] = dict(percent=pct, realSensitivityPct=bounds,
                layering=layers(section, rgb, i, surfaces), fixedForeAftPct=fixed['fixedForeAftPct'],
                fixedImagePct=fixed['fixedImagePct'], innerRiseMm=(fixed['inner'] or {}).get('riseMm'))
        rows.append(row)
    return rows


def motion(budget, pulse):
    cars = budget['cars']
    s = cars[1]['series']
    ref = pulse['cars'][1]
    start = pulse['ms'].index(0)
    real = np.array(ref['sillMean']['m'][start:])
    if not np.array_equal(pulse['ms'][start:], np.arange(len(real))):
        raise ValueError('Expected 1 ms UDS samples')
    rows = []
    for t in (20,25,30,35,42,64,94):
        j = s['sinceKickMs'].index(t)
        if any(c['series']['sinceKickMs'][j] != t for c in cars):
            raise ValueError('Off-clock impulses')

        def impulse(i, region, axis):
            terms = cars[i]['impulses'][region]
            return round(sum(terms[k][j][axis] for k in ('pair','continuous')), 2)

        rows.append(dict(ms=t, sillMm=round(1000*s['sillM'][j], 2), realSillMm=round(1000*real[t], 2),
            sillLeadMm=round(1000*(s['sillM'][j]-real[t]), 2),
            leadWithTriggerShiftMm=[round(1000*(s['sillM'][j]-real[t+d]), 2) for d in (1,-1)],
            mountedMm=round(1000*s['mountedM'][j], 2), realCgSensorMm=round(1000*ref['cg']['m'][start+t], 2),
            massCentreMm=round(1000*s['massM'][j], 2), engineForwardNs=impulse(1,'engine',2),
            hoodVerticalNs=[impulse(i,'hood',1) for i in (0,1)]))
    return rows


def audit(rig, folder, instruments, film):
    trial, budget = TRIAL['verify'](folder)
    if budget['launchKmh'] != 115:
        raise ValueError('Use the 115 km/h launch for the 7371 comparison')
    hood = runpy.run_path(str(HERE/'offset_hood.py'))['audit'](rig,folder)
    if any(hood[k] != budget[k] for k in ('nodesHash','rigDigest','signedWorkKj')):
        raise ValueError('Stale budget')
    pulse = runpy.run_path(str(HERE/'offset_instruments.py'))['build'](instruments)
    movies = TRIAL['read'](film/'film.json')['movies']
    with TemporaryDirectory() as tmp:
        refs = {cam:GEOM['reference'](film,movies,cam,Path(tmp))['offsetsMm'] for cam in GEOM['KEYS']}
    a,b = [GEOM['triangulate'](trial['cameras'],f['views'],'tape',1) for f in trial['shots'][0]['tracks']]
    breaks = [min((t for x,y,t in c['breaks'] if x.startswith('hd') and y.startswith('hd')),default=None)
              for c in budget['cars']]
    return dict(nodesHash=hood['nodesHash'],rigDigest=hood['rigDigest'], signedWorkKj=hood['signedWorkKj'],
        approachKmh=budget['approachKmh'],kg=budget['kg'], firstHoodInternalBreakMs=breaks,
        lipOffsetMm=dict(sim=GEOM['values']((b-a)[[2,0]]*1000),film=refs),
        keyframes=compare(trial,hood,folder), targetMotion=motion(budget,pulse),
        notes=['Lip offsets are along and across travel. Film uses approximate tape picks and disk scale.',
               'Rival paint outside the visible span and nearer rival faces are independent clues.',
               'The trigger sensitivity shifts only the UDS sample by ±1 ms. Mounted and sill positions are proxies.',
               'Impulses include self-contact, in world axes. Hood order is A, B.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rig','folder','instruments','film'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)),indent=2,allow_nan=False))
