"""Decompose target B's overhead lead before tuning its load path.

python -I offset_parallax.py SHORT_TRIAL PAIRED_FILM UDS_DIR NHTSA_API_DIR

Use converging C009 floor seams to test a longitudinal perspective hypothesis.
This sensitivity study leaves the original marker and instrument data untouched.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np

HERE = Path(__file__).parent
TRIAL = runpy.run_path(str(HERE/'offset_trials.py'))
MOTION = runpy.run_path(str(HERE/'offset_motion.py'))
SOURCE = 'c6bbc5c6a7cbc0219abee2d10c8e9cbcf463b1070948408febad6659cc485db0'
W, H = MOTION['W'], MOTION['H']
X = np.array([320, 1000])


def seam(gray, x, centre, radius):
    """Dark centroid in a narrow window around a seam in the reference frame."""
    y = np.arange(centre-radius, centre+radius+1)
    level = gray[y, x-3:x+4].mean(axis=1)
    weight = np.maximum(0, np.mean(level[[0,-1]])-level)
    if weight.max() < 20:
        raise ValueError('Indistinct floor seam')
    return float(np.average(y, weights=weight))


def floor(gray):
    # Endpoint windows are specific to the original 1152x768 left half.
    rows = []
    for centres, radius in [([34,73],6), ([602,594],12)]:
        y = [seam(gray,x,c,radius) for x,c in zip(X,centres)]
        middle = np.interp(645,X,y)
        if abs(seam(gray,645,round(middle),radius)-middle) > 3:
            raise ValueError('Seam misses the check at x=645 by over 3 px')
        rows.append(y)
    return np.array(rows)


def vanishing(rows):
    """Horizontal coordinate where two longitudinal floor lines meet."""
    left,right = rows[1]-rows[0]
    if not left > right > 0:
        raise ValueError('Missing or reversed convergence')
    v = X[0]+np.ptp(X)*left/(left-right)
    if v <= W:
        raise ValueError('Vanishing point inside frame')
    return v


def travel(a, b, v=np.inf):
    """A 1D projective map with vanishing point v is affine in x/(1-x/v).
    Refit the approach scale after every change of coordinates. B's motion
    along the same line at the same height is the hypothesis under test.
    """
    def rectify(x):
        return x/(1-x/v)
    ppm = np.polyfit(np.arange(len(a)),rectify(a),1)[0]*1000/(112.7/3.6)
    if not 90 < ppm < 210:
        raise ValueError('Unexpected C009 approach scale')
    return float(np.diff(rectify(b))[0]/ppm)


def lead(sim_roof, real_roof, sim_point, real_point):
    return dict(simRoofMinusPointMm=round(1000*(sim_roof-sim_point),1),
                pointLeadMm=round(1000*(sim_point-real_point),1),
                realPointMinusRoofMm=round(1000*(real_point-real_roof),1))


def track(folder, trial, motion):
    """Use prior sparse hits for the search seed even if the older car left frame."""
    hits = {}
    for shot in trial['shots']:
        t = shot['ms']
        if t > 170:
            break
        if len(hits) >= 2:
            a, b = list(hits)[-2:]
            seed = dict(hits[b])
            for key in ('x','y'):
                seed[key] += (t-b)*(hits[b][key]-hits[a][key])/(b-a)
            # Keep the 49-pixel search patch in view. The fitted disk centre
            # may still lie to its right, as it does near +170 ms.
            seed['x'] = min(seed['x'], W-25)
        else:
            seed = motion['sim']['cars'][1][20+t]
        rgb = subprocess.check_output(['ffmpeg','-v','error','-i',str(folder/'film'/f'009-{t}.jpg'),
            '-vf','scale=1152:768','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
        p = TRIAL['marker'](rgb, seed, MOTION['locate'])
        if not p:
            raise ValueError(f'No reliable B marker at +{t} ms')
        hits[t] = p
    return hits


def audit(folder, paired, instruments, api):
    trial,budget = TRIAL['verify'](folder)
    motion = TRIAL['read'](paired/'motion.json')
    film = TRIAL['read'](paired/'film.json')
    movie = film['movies']['009']
    path = paired/'film-009.mp4'
    if (movie['source'] != SOURCE or movie['zero'] != 22 or movie['hash'] != motion['movie']
            or movie['hash'] != hashlib.sha256(path.read_bytes()).hexdigest()
            or film['cameras']['009'] != trial['cameras']['009'] or budget['launchKmh'] != 115):
        raise ValueError('Expected aligned C009 and the 115 km/h survey')
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),
        '-vf','trim=start_frame=20,crop=1152:768:0:0','-frames:v','1','-pix_fmt','gray','-f','rawvideo','pipe:1'])
    seams = floor(np.frombuffer(raw,np.uint8).reshape(H,W))
    v = vanishing(seams)
    variants = [vanishing(seams+np.reshape(d,(2,2))) for d in product((-3,3),repeat=4)]
    hits = track(folder,trial,motion)
    pulse = runpy.run_path(str(HERE/'offset_instruments.py'))['build'](instruments)
    target = pulse['cars'][1]
    test = runpy.run_path(str(HERE/'offset_profile.py'))['reference'](api,2)
    s = budget['cars'][1]['series']
    real_a,real_b = motion['real']['cars']
    a = np.array([p['x'] for p in real_a[2:16]])
    rows = []
    for t,p in hits.items():
        if t < 42:
            continue
        j = s['sinceKickMs'].index(t)
        k = pulse['ms'].index(t)
        b = np.array([real_b[i]['x'] for i in (20,20+t)])
        naive = travel(a,b)
        if abs(naive-real_b[20+t]['m']) > .0001:
            raise ValueError('Wrong raw film marker or clock')
        corrected = travel(a,b,v)
        sensitivity = [travel(a,b,w) for w in variants]
        sim = (p['x']-hits[0]['x']) / motion['sim']['pxPerM']
        impulse = budget['kg']*(s['vz'][j]-s['vz'][s['sinceKickMs'].index(0)])
        row = dict(ms=t, roofSimMm=round(1000*sim,1),roofFilmMm=round(1000*naive,1),
                   rawLeadMm=round(1000*(sim-naive),1), rectifiedFilmMm=round(1000*corrected,1),
                   rectifiedLeadMm=round(1000*(sim-corrected),1),
                   seamSensitivityLeadMm=[round(1000*(sim-x),1) for x in (max(sensitivity),min(sensitivity))],
                   simMassCentreMm=round(1000*s['massM'][j],1),simMassVelocityMps=round(s['vz'][j],2),
                   simNetImpulseNs=round(impulse,1),sameImpulseAtTestKgDeltaMps=round(impulse/test['test_mass_kg'],2))
        for key, mapped in [('sillMean','sillM'),('cg','mountedM')]:
            ref = target[key]
            point = s[mapped][j]
            offsets = [1000*(point-ref['m'][k+d]) for d in (-1,0,1)]
            row[key] = dict(**lead(sim,corrected,point,ref['m'][k]),
                timingLeadMm=[round(x,1) for x in (min(offsets),max(offsets))],
                simMm=round(1000*point,1),realMm=round(1000*ref['m'][k],1),
                simMps=round(50*(s[mapped][j+20]-s[mapped][j-20]),2),
                realMps=round(50*(ref['m'][k+10]-ref['m'][k-10]),2))
        rows.append(row)
    return dict(movie=movie['hash'],nodesHash=trial['nodesHash'],signedWorkKj=budget['signedWorkKj'],
        testKg=test['test_mass_kg'],testSource=test['source'],testHash=test['sha256'],
        kg=budget['kg'],approachKmh=budget['approachKmh'],seamXPx=X.tolist(),seamYPx=seams.round(2).tolist(),
        vanishingXPx=round(v,1),simHits=hits,rows=rows,notes=[
            'Lead is Rubble minus film. Refit the C009 A approach (-18 to -5 ms) after rectification.',
            'Assume parallel floor seams, pinhole projection and purely longitudinal motion at fixed roof height.',
            'Vary seam endpoints independently ±3 px and UDS timing ±1 ms separately. These are sensitivities only.',
            'Yaw, pitch, lens distortion, marker placement and local deformation remain. No camera calibration is claimed.',
            'CG is a mounted sensor proxy. Mass centre includes detached parts. Net impulse includes road forces.',
            'Same impulse at test mass is a scale check only. Changing both cars would also change the impulse.',
            'Point speeds use ±10 ms slopes. The sensor integration uses initial axes throughout.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','paired','instruments','api'):
        parser.add_argument(key,type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2,allow_nan=False))
