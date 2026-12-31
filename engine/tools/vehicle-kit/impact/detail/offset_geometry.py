"""Compare the two 7371 hoods at first contact, before scoring a fold.

python -I offset_geometry.py PAIRED_FILM DEST --trial MIDSIZE --compact FITTED
Repeat either switch for additional placements. Requires the sparse trial
folder with the matching 2 kHz loads. All film points are in original pixels.
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
TRIAL = runpy.run_path(str(HERE / 'offset_trials.py'))
LOCATE = runpy.run_path(str(HERE / 'offset_disk.py'))['locate']
# A then B. Hand picks on the black cowl boundary, hood seam and visible
# nose on the centre tape axis at nominal 0. Fitted disks are independent.
# The decoded C009 lead frame actually reads -18.62, not -19.62.
KEYS = {
    '010': dict(stamps=[-10., 0.], lead=(77, 634), radius=18, pickPx=6,
                disks=[[(82, 636), (218, 642)], [(736, 374), (605, 332)]],
                landmarks=[[(55, 635), (319, 645), (405, 648)],
                           [(761, 382), (509, 302), (423, 275)]]),
    '009': dict(stamps=[-18.62, .38], lead=(373, 392), radius=6, pickPx=3,
                disks=[[(417, 393), (462, 393)], [(623, 303), (580, 291)]],
                landmarks=[[(405, 393), (495, 394), (520, 395)],
                           [(631, 305), (550, 283), (517, 274)]])
}
APPROACH_KMH = 112.7


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError('Invalid axis')
    return v/norm


def values(v):
    return np.asarray(v).round(3).tolist()


def axis_frame(axis):
    u, v = unit(axis)
    return np.array([[u, v], [v, -u]])


def scale(lead, end, stamps):
    """Estimated world mm per pixel in A's direction of travel."""
    distance = APPROACH_KMH/3.6*(stamps[1]-stamps[0])
    pixels = np.linalg.norm(end-lead)
    if not distance > 0 or not np.isfinite(pixels) or pixels <= 2:
        raise ValueError('Invalid calibration travel')
    return distance / pixels, distance, pixels


def film_measure(green, early, key):
    def disk(img, seed):
        return LOCATE(img, seed, key['radius'], 1, search=8)[0]

    p0 = disk(early, key['lead'])
    pairs = [[disk(green, seed) for seed in pair] for pair in key['disks']]
    factor, mm, px = scale(p0, pairs[0][1], key['stamps'])
    rows = []
    for (rear, front), pts in zip(pairs, key['landmarks'], strict=True):
        axis = unit(front-rear)
        cowl, lip, nose = np.array(pts)
        if not 0 < (rear-cowl)@axis < (front-cowl)@axis < (lip-cowl)@axis < (nose-cowl)@axis:
            raise ValueError('Inconsistent landmark order')
        extent = np.array([(lip-cowl)@axis, (nose-lip)@axis, (front-rear)@axis])
        # Sensitivity only. Two independent point picks along a fixed axis.
        margin = np.array([key['pickPx']*2]*2 + [2])
        ranges = np.column_stack([(extent-margin)*mm/(px+2), (extent+margin)*mm/(px-2)])
        rows.append(dict(line=pts, markers=values([rear, front]), mm=values(extent*factor),
                         rangeMm=values(ranges)))
    delta = np.subtract(*[r['line'][1] for r in rows[::-1]])
    offsets = axis_frame(pairs[0][1]-p0)@delta * factor
    return dict(cars=rows, lead=values(p0), stamps=key['stamps'], pickPx=key['pickPx'],
                travelPx=round(px, 2), pxPerM=round(1000/factor, 2), offsetsMm=values(offsets))


def camera_basis(camera):
    e = np.array(camera['eye'])
    z = unit(camera['at']-e)
    x = unit(np.cross(z, camera['up']))
    return e, np.array([x, np.cross(z, x), z]), 2*np.tan(camera['fov']/2)


def triangulate(cameras, views, field, index):
    """Back-project C010 in its square crop, C004/C009 in full 3:2."""
    equations = []
    for cam in ('009', '010', '004'):
        eye, basis, span = camera_basis(cameras[cam])
        uv = np.array(views[cam][field][index])-.5
        q = unit(np.r_[span*uv*[1. if cam == '010' else 1.5, 1.], 1.] @ basis)
        n = np.eye(3)-np.outer(q, q)
        equations.append((n, n@eye))
    a, b = zip(*equations)
    point, _, rank, _ = np.linalg.lstsq(np.vstack(a), np.hstack(b), rcond=None)
    if rank != 3 or not all(np.linalg.norm(n@point-p)<.0002 for n, p in equations):
        raise ValueError('Camera rays do not meet')
    return point


def project(camera, size, point):
    # The sparse JPEG is full frame even for the C010 square movie crop.
    eye, basis, span = camera_basis(camera)
    x, y, z = basis @ (point-eye)
    if z <= 0:
        raise ValueError('Landmark behind camera')
    return np.array(size)/2 + np.array([x,y])*size[1]/(span*z)


def survey(cameras, views, nodes, cover):
    """Use world plan distances. Vertical relief is kept separately."""
    probe = triangulate(cameras, views, 'nodes', 0)
    if np.min(np.linalg.norm(nodes-probe, axis=1)) > .0002:
        raise ValueError('Node trace disagrees with hood at first contact')
    cowl, lip = [triangulate(cameras, views, 'tape', i) for i in (0, 1)]
    delta = lip-cowl
    axis = unit(delta[[0, 2]])
    offsets = (nodes[cover]-lip)[:, [0, 2]] @ axis_frame(axis).T
    i = offsets[:, 0].argmax()
    if abs(offsets[i, 1])>.025 or offsets[i, 0]<=0:
        raise ValueError('Foremost cover node is not central or ahead of lip')
    return dict(world=values([cowl*1000, lip*1000, nodes[cover[i]]*1000]),
                mm=values([delta[[0,2]]@axis*1000, offsets[i,0]*1000]),
                chordMm=round(float(np.linalg.norm(delta)*1000), 2), coverNode=int(cover[i]))


def sim_frame(path, camera, cars, compact):
    img = Image.open(path)
    green = np.asarray(img)[:,:,1]
    rows = []
    for car in cars:
        line = np.array([project(camera, img.size, p) for p in np.array(car['world'])/1000])
        cowl, lip, _ = line
        # Fit the interior of the 78 mm radius paint disk. The depth
        # varies with the vehicle and the view, as does the search window.
        eye, basis, span = camera_basis(camera)
        depth = (np.mean(car['world'][:2], axis=0)/1000-eye) @ basis[2]
        radius = int(round(.055*img.height/(span*depth)))
        markers = []
        for f in ([.52] if compact else [.055, .52]):
            seed = cowl+f*(lip-cowl)
            point, _ = LOCATE(green, seed, radius, -1, search=radius)
            markers.append(point)
        rows.append(dict(line=values(line), markers=values(markers)))
    return dict(size=img.size, cars=rows)


def candidate(folder, compact, cameras, dest, i):
    trial, budget = TRIAL['verify'](folder)
    if ((budget.get('assembly') == 'subcompact') != compact
            or budget['launchKmh'] != 115 or trial['cameras'] != cameras):
        raise ValueError('Expected matching vehicle class, cameras and 115 km/h launch')
    with gzip.open(folder/'film/loads.json.gz') as f:
        frames = json.load(f)['frames']
    kick, = (fr for fr in frames if fr['step']==budget['kickStep'])
    cars = [survey(cameras, track['views'], np.array(car['after']).reshape(-1,3),
                   budget['indices']['cover'])
            for track, car in zip(trial['shots'][0]['tracks'], kick['cars'], strict=True)]
    images = {}
    for cam in KEYS:
        src = folder/'film'/f'{cam}-0.jpg'
        image = sim_frame(src, cameras[cam], cars, compact)
        image['src'] = f'{i}-{cam}.jpg'
        shutil.copyfile(src, dest/image['src'])
        images[cam] = image
    delta = np.subtract(cars[1]['world'][1], cars[0]['world'][1])
    return dict(label='Compact' if compact else 'Midsize', folder=folder.name,
                coverPct=round(budget['coverOverlap']*100, 2), cars=cars, images=images,
                offsetsMm=values(delta[[2,0,1]]), approachKmh=round(budget['approachKmh'],2),
                clock=trial['clock'], step=trial['zero'], rigDigest=trial['rigDigest'],
                nodesHash=trial['nodesHash'], views=trial['shots'][0]['views'])


def reference(folder, movies, cam, dest):
    movie = movies[cam]
    trace = TRIAL['read'](HERE/'7371-target.json')[cam]
    if any(movie[k]!=trace[k] for k in ('source', 'zero')):
        raise ValueError('Unexpected source film or clock')
    with TemporaryDirectory(dir=dest) as tmp:
        key = KEYS[cam]
        TRIAL['reference_frames'](folder/f'film-{cam}.mp4', movie['hash'], Path(tmp),
                                  cam, [-20 if cam=='009' else -10, 0])
        paths = [Path(tmp)/f'real-{cam}-{j}.jpg' for j in (0, 1)]
        early, now = [Image.open(p) for p in paths]
        if list(now.size)!=trace['size'] or early.size!=now.size:
            raise ValueError('Wrong NHTSA frame dimensions')
        row = film_measure(np.asarray(now)[:,:,1], np.asarray(early)[:,:,1], key)
        row.update(src=paths[1].name, before=paths[0].name, size=now.size, movie=movie)
        for p in paths:
            p.replace(dest/p.name)
        return row


def build(folder, dest, trials, compacts):
    if set(trials).intersection(compacts):
        raise ValueError('A trial cannot belong to both vehicle classes')
    if not trials and not compacts:
        raise ValueError('Expected at least one trial')
    dest.mkdir(parents=True, exist_ok=True)
    film = TRIAL['read'](folder/'film.json')
    ref = {cam:reference(folder, film['movies'], cam, dest) for cam in KEYS}
    runs = [candidate(p, p in compacts, film['cameras'], dest, i)
            for i, p in enumerate(trials+compacts)]
    report = dict(film=ref, runs=runs, referenceKmh=APPROACH_KMH)
    payload = json.dumps(report, allow_nan=False, indent=2)
    (dest/'geometry.json').write_text(payload)
    template = (HERE/'offset_geometry.html').read_text()
    (dest/'index.html').write_text(template.replace('/*REPORT*/', payload.replace('<', r'\u003c')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('film', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--trial', action='append', default=[], type=Path)
    parser.add_argument('--compact', action='append', default=[], type=Path)
    args = parser.parse_args()
    build(args.film, args.dest, args.trial, args.compact)
