"""Measure B's two hood disks relative to its roof in paired 7371 C009 frames.

Usage: python3 -I offset_disk.py PAIRED_FOLDER > report.json
All positions are pixels in one movie half. A positive rear retreat shortens
the projected roof-to-rear-hood-disk distance relative to that half at impact.
Marker span is front-to-rear disk spacing. Tape span uses the full traced
centre strip in film and the whole projected centre strip in the drawing.
The physical stickers and simulated rest-paint disks need not be at identical
stations. Shoulder compares an exposed outline with a live-face envelope
including hidden geometry. None of these projected lengths is 3D crush.

The angle follows the projected roof stripe, independently of the hood.
The range varies each endpoint by 1.5 px along the axis and yaw by at
least 2 degrees or the discrepancy with the roof quadrant fit. It tests
sensitivity, not camera distortion, pitch, visibility or statistical error.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np

HERE = Path(__file__).parent
SECTION = runpy.run_path(str(HERE / 'offset_section.py'))
SIZE = (1152, 768)
KEYS = (0, 20, 42, 94)
# Manual visibility review of C009 with the C010 contact detail at the
# same times. C010 loses the target's centre by +94. Do not infer depth.
VISIBILITY = {
    0: 'Shoulder visible before overlap',
    20: 'A overlaps the marked shoulder in C010',
    42: 'A hides part of B’s shoulder in C010',
    94: 'Shoulder boundary ambiguous in C009, centre outside C010',
}


def verify(folder, film, hood, motion):
    """Reject a different car, stale camera, timing or unpaired movie."""
    source = json.loads((HERE/'7371-target.json').read_bytes())
    movie = film['movies']['009']
    if (hood['car'] != 1 or hood['role'] != 'target' or hood['source'] != source
            or any(hood[k] != film[k] for k in ('rigDigest', 'movies', 'cameras'))
            or any(doc[k] != film[k] for doc in (hood, motion) for k in ('zero', 'nodesHash'))
            or motion['movie'] != movie['hash'] or len(hood['frames']) != film['count']
            or list(SIZE) != source['009']['size']):
        raise ValueError('Mismatched target, camera, recording or clock')
    for camera in ('009', '010'):
        spec = film['movies'][camera]
        clip = folder / f'film-{camera}.mp4'
        if (any(spec[k] != source[camera][k] for k in ('zero', 'source'))
                or hashlib.sha256(clip.read_bytes()).hexdigest() != spec['hash']):
            raise ValueError('Stale C'+camera)
    for ms in KEYS:
        frame = hood['frames'][ms+20]
        ref = SECTION['tracks']['reference'](source['009'], ms)
        if (frame['ms'] != ms or frame['step'] != film['zero']+2*ms or not ref['key']
                or frame['views']['009']['ref'] != ref):
            raise ValueError(f'Stale C009 trace at {ms} ms')


def decode(path):
    """One decoded RGB pair per key, without playback frame interpolation."""
    w, h = SIZE
    select = '+'.join(f'eq(n\\,{ms+20})' for ms in KEYS)
    cmd = ['ffmpeg','-v','error','-i',str(path),'-vf','select='+select,
           '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    data = subprocess.check_output(cmd)
    if len(data) != len(KEYS)*2*w*h*3:
        raise ValueError('Missing frames or wrong C009 movie dimensions')
    return np.frombuffer(data, np.uint8).reshape(len(KEYS),h,2*w,3)


def locate(channel, guess, radius, sign, search=12):
    """Alternating quadrants in the green channel, independent of red/blue paint.
    Score only the interior and allow the sticker to turn relative to the car.
    """
    x,y = np.rint(guess).astype(int)
    width = search+radius
    if x < width or y < width or x+width >= channel.shape[1] or y+width >= channel.shape[0]:
        raise ValueError('Offscreen marker window')
    patch = channel[y-width:y+width+1,x-width:x+width+1].astype(float) - 150
    samples = np.lib.stride_tricks.sliding_window_view(patch, (2*radius+1,)*2)
    a = np.deg2rad(np.arange(-10,41,2))[:,None,None]
    v,u = np.mgrid[-radius:radius+1,-radius:radius+1]
    X,Y = np.cos(a)*u+np.sin(a)*v, np.cos(a)*v-np.sin(a)*u
    weights = sign * np.clip(X,-1,1)*np.clip(Y,-1,1)*(u*u+v*v <= radius*radius)
    scores = np.einsum('aij,xyij->axy',weights,samples) / (u*u+v*v <= radius*radius).sum()
    i,j,k = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[i,j,k]
    yy,xx = np.indices(scores.shape[1:])
    alternative = scores[:, (xx-k)**2+(yy-j)**2 >= radius**2].max(initial=-np.inf)
    if (best < 35 or alternative > best-5
            or not (0 < j < 2*search and 0 < k < 2*search)):
        raise ValueError(f'Missing or ambiguous disk near {guess} (score {best:.1f})')

    def refine(left, right):
        den = 2*best-left-right
        return .5*(right-left)/den if den > 0 else 0.

    dx = refine(scores[i,j,k-1], scores[i,j,k+1])
    dy = refine(scores[i,j-1,k], scores[i,j+1,k])
    return np.array([x+k-search+dx, y+j-search+dy]), round(float(best),1)


def unit(angle):
    return np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])


def roof_axis(img, roof, angle, real):
    """The filmed small roof targets straddle the main disk. Rubble has a
    continuous stripe instead. Fit both sides, keeping the big disk out.
    """
    if real:
        a,b = [locate(img[:,:,1], roof+unit(angle)*d, 6, 1)[0] for d in (-35,136)]
        axis = b-a
    else:
        y,x = np.where((img[:,:,0]>156)&(img[:,:,1]>150)&(img[:,:,2]<155))
        delta = np.column_stack([x,y])-roof
        along = delta @ unit(angle)
        band = np.abs(delta @ unit(angle+90)) < 14
        keep = band & (np.abs(along)>31) & (along>-64) & (along<115)
        if min((along[keep]>0).sum(), (along[keep]<0).sum()) < 24:
            raise ValueError('Insufficient yellow roof tape on both sides')
        u,v = delta[keep].T
        axis = np.array([1, (u @ v)/(u @ u)])
    heading = np.rad2deg(np.arctan2(axis[1], axis[0]))
    if abs(angle-heading)>8:
        raise ValueError('Roof angle disagrees with roof markers')
    return float(heading)


def point(p):
    return p.round(2).tolist()


def read(img, frame, disk, real, *, search=12):
    # surveyPaint in vehicle-lab-film.mjs uses p.z=-.085 and +.36 in
    # undeformed coordinates. Track the actual rendered material marks.
    if not disk or disk['ms'] != frame['ms']:
        raise ValueError('Missing target roof track')
    if not np.isfinite([disk['x'],disk['y'],disk['angle']]).all():
        raise ValueError('Nonfinite roof track')
    roof = np.array([disk['x'], disk['y']])
    sign = 1 if real else -1
    green = img[:,:,1]
    check,_ = locate(green, roof, 16, sign, search=4)
    if np.linalg.norm(check-roof) > 2:
        raise ValueError('Roof track misses image')
    angle = roof_axis(img, roof, disk['angle'], real)
    v = frame['views']['009']
    tape = (np.asarray(v['ref']['pts'])[[8,3]] if real else np.asarray(v['tape']))*SIZE
    cowl,lip = tape
    # Seeds only. The two independent fits can move relative to either end.
    (rear,sr),(front,sf) = [locate(green,cowl+f*(lip-cowl),6 if real else 8,sign,search=search)
                            for f in (.07,.59 if real else .53)]
    axis = unit(angle)
    if not ((roof-rear) @ axis > (cowl-lip) @ axis > (rear-front) @ axis > 0):
        raise ValueError('Inconsistent disk order')
    shoulder,line = SECTION['sections'](frame,SIZE,dict(angle=angle,ms=frame['ms']),real)[1]
    return dict(roof=point(roof), rear=point(rear), front=point(front),
                tape=point(tape), angleDeg=round(angle,2), roofDiskDeg=disk['angle'],
                rearScore=sr,frontScore=sf, shoulderPx=round(shoulder,2),
                shoulderLine=point(np.asarray(line)*SIZE))


def distances(row):
    """Positive camera-plane distances. Vary each endpoint and the angle."""
    axis = unit(row['angleDeg'])
    delta = np.subtract(row['roof'], row['rear'])
    yaw = max(2, abs(row['angleDeg']-row['roofDiskDeg']))
    alignment = np.rad2deg(np.arctan2(delta[1],delta[0]))
    lo,hi = row['angleDeg']-yaw, row['angleDeg']+yaw
    spans = [delta @ unit(a) for a in (lo,hi,np.clip(alignment,lo,hi))]
    if min(spans) <= 3:
        raise ValueError('Degenerate roof to hood spacing')
    return (delta @ axis, min(spans)-3, max(spans)+3,
            np.subtract(row['rear'],row['front']) @ axis,
            np.subtract(*row['tape']) @ axis, row['shoulderPx'])


def metrics(row, start):
    rear,low,high,markers,tape,shoulder = distances(row)
    base,blo,bhi,m0,t0,s0 = distances(start)
    def pct(ratio):
        return round(float(100*ratio),1)
    return dict(rearRetreatPx=round(float(base-rear),2), rearRetreatPct=pct(1-rear/base),
                rearRangePct=[pct(1-high/blo), pct(1-low/bhi)] if row is not start else [0.,0.],
                markerSpanPct=pct(markers/m0), tapeSpanPct=pct(tape/t0),
                shoulderPct=pct(shoulder/s0))


def compare(folder):
    film, hood, motion = [json.loads((folder/(name+'.json')).read_bytes())
                          for name in ('film','hood','motion')]
    verify(folder, film, hood, motion)
    roof = runpy.run_path(str(HERE / 'offset_disk_edges.py'))
    initial = {}
    rows = []
    for ms,pair in zip(KEYS,decode(folder/'film-009.mp4'),strict=True):
        row = dict(ms=ms, occlusion=VISIBILITY[ms])
        measured = {}
        for key,img in zip(('real','sim'),np.hsplit(pair,2)):
            item = read(img,hood['frames'][ms+20],motion[key]['cars'][1][ms+20],key=='real')
            item.update(metrics(item,rows[0][key] if rows else item))
            measured[key] = roof['observe'](img, item, key == 'real')
            if ms == 0:
                initial[key] = measured[key]
            item['roofCheck'] = roof['summarize'](measured[key], initial[key])
            row[key] = item
        row['sameProportionRealPct'] = roof['reweight'](measured['real'], initial['real'], initial['sim'])
        rows.append(row)
    return dict(method=__doc__, roofMethod=roof['__doc__'], rigDigest=film['rigDigest'], nodesHash=film['nodesHash'],
                movie=film['movies']['009']['hash'], closeMovie=film['movies']['010']['hash'],
                zero=film['zero'], size=SIZE, approachKmh=hood.get('approachKmh'),
                source={k:film['movies'][k] for k in ('009','010')},
                speed=hood['speed'], rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(json.dumps(compare(parser.parse_args().folder),allow_nan=False,indent=2))
