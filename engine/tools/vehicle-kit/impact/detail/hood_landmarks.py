"""Compare NHTSA 7371 B in three views. Run hood_landmarks.py PAIRED_FAST SPARSE_TRIAL.

Only measured film keys are used, with a fresh roof origin in each overhead frame.
Retreat is a projected displacement, positive towards the roof. The roof disk
supplies approximate yaw. Each movie's scale comes from its own striker approach.
approachPct divides retreat by each striker's projected approach speed times
elapsed time. imageXPx omits yaw correction for sensitivity. centreRemainingPct
is the remaining projected length of the centre tape. The side and close
cameras have no metric calibration. The visible lip, particularly
where A overlaps B, need not identify the same material over time.

C010 stagger is leading edge X on the engaged side minus X at the centre
tape. Compare the raw image rows with rows translated by tapeShiftPx from
the filmed to the simulated tape tip, either once at impact (simFixed)
or at each key (simTape). Pixel coordinates are relative to each half.
Translation tests framing sensitivity only. It leaves yaw, perspective,
occlusion and the changing spacing between the hand keys unresolved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent


def verified(folder, trial_dir):
    trial, budget = runpy.run_path(str(HERE/'offset_trials.py'))['verify'](trial_dir)
    film, hood, motion = [json.loads((folder/name).read_bytes())
                          for name in ('film.json', 'hood.json', 'motion.json')]
    if (hood['car'] != 1 or hood['source'] != json.loads((HERE/'7371-target.json').read_bytes())
            or film['rigDigest'] != hood['rigDigest'] or film['rigDigest'] != trial['rigDigest']
            or film['movies'] != hood['movies'] or film['cameras'] != hood['cameras']
            or motion['movie'] != film['movies']['009']['hash']
            or any(doc[key] != film[key] for doc in (motion, hood) for key in ('nodesHash', 'zero'))
            or film['zero'] != trial['zero']):
        raise ValueError('Mismatched vehicle, clocks, movies or roof tracks')
    for cam in ('004', '009', '010'):
        movie = film['movies'][cam]
        if (movie['source'] != hood['source'][cam]['source']
                or movie['zero'] != hood['source'][cam]['zero']
                or movie['hash'] != hashlib.sha256((folder/f'film-{cam}.mp4').read_bytes()).hexdigest()):
            raise ValueError('Stale movie '+cam)
    # The sparse and full node files differ in length. Compare the common
    # observations, including the camera coordinates, before sharing a ledger.
    for shot in trial['shots']:
        sample = hood['frames'][20+shot['ms']]
        target = shot['tracks'][1]
        if (sample['step'] != shot['step'] or sample['triangles'] != target['triangles']
                or any(sample['views'][cam][k] != data[k] for cam, data in target['views'].items()
                       for k in ('tape', 'nodes', 'outline'))):
            raise ValueError('Sparse and full recordings differ at '+str(shot['ms']))
    return hood, motion, budget


def overhead(points, disk):
    theta = np.deg2rad(disk['angle'])
    delta = np.asarray([disk['x'], disk['y']]) - points
    return delta @ [np.cos(theta), np.sin(theta)], delta[:, 0]


def profile(points, closed, x):
    """Upper intersection for an open hand trace or the closed outline."""
    path = np.vstack([points, points[0]]) if closed else points
    return min(y + (x-a)*(z-y)/(b-a) for (a, y), (b, z) in zip(path, path[1:])
               if min(a,b) <= x < max(a,b))


def side(points, closed):
    """The target faces right in this camera. Positive rear dip = down."""
    x, y = points[points[:, 0].argmin()]
    tip, lip = points[points[:, 0].argmax()]
    width = tip-x
    if width < 10:
        raise ValueError('No visible side span')
    # A local sag on the rear 40% of the contour, independent of overall tilt.
    mid, end = [profile(points, closed, x+u*width) for u in (.2, .4)]
    return dict(spanPx=round(float(width), 1), tipDropPx=round(float(lip-y), 1),
                rearDipPx=round(float(mid-(y+end)/2), 1))


def close_stagger(points, outline, tape, size, impact_shift):
    """C010 key 0 is below key 1 on B. Positive stagger means further right."""
    rows = points[:2, 1]
    if (tape.shape != (2, 2) or not np.isfinite(tape).all()
            or not np.isfinite(outline).all() or not rows[0] > rows[1]
            or not np.all((points[:2] >= 0) & (points[:2] < size))):
        raise ValueError('Invalid C010 target tape or leading seam')
    # Simulator tape runs from cowl to lip. Only the tip needs to be
    # onscreen. Both rows move together, preserving the signed separation.
    tip = tape[1]
    shift = float(tip[1]-rows[1])

    def sample(offset):
        line = []
        for y in rows + offset:
            if not (0 <= y < size[1] and outline[:, 1].min() <= y < outline[:, 1].max()):
                return None
            x = profile(outline[:, ::-1], True, y)
            if not 0 <= x < size[0]:
                return None
            line.append([x, y])
        return np.array(line)

    def stagger(line):
        return None if line is None else round(float(line[0, 0]-line[1, 0]), 1)

    raw = sample(0.)
    if raw is None:
        raise ValueError('Missing raw C010 target profile')
    if not np.all((tip >= 0) & (tip < size)):
        raise ValueError('C010 tape tip outside frame')
    moved = sample(shift)
    return dict(realStaggerPx=stagger(points), simStaggerPx=stagger(raw),
                tapeShiftPx=round(shift, 1), simFixedStaggerPx=stagger(sample(impact_shift)),
                simTapeStaggerPx=stagger(moved),
                simTapePointsPx=moved.round(2).tolist() if moved is not None else None)


def change(current, initial, approach_px):
    labels = ('tapeFront','cowlCentre','engagedRear','oppositeRear','scanFront','scanRear')
    result = {}
    for key, now, base in zip(labels, zip(*current), zip(*initial), strict=True):
        along, raw = np.subtract(base, now)
        result[key] = dict(retreatPx=round(float(along), 1), imageXPx=round(float(raw), 1),
                           approachPct=round(float(100*along/approach_px), 1) if approach_px else None)
    def span(d):
        return d[0][0]-d[0][1]
    if span(initial) <= 0:
        raise ValueError('Expected a left-facing target at impact')
    result['centreRemainingPct'] = round(100*float(span(current)/span(initial)), 1)
    return result


def rows(hood, motion):
    tracks = runpy.run_path(str(HERE/'offset_tracks.py'))
    result = {'009': [], '004': [], '010': []}
    base = {}
    for frame in hood['frames']:
        ms = frame['ms']
        if not 0 <= ms <= 170:
            continue
        if frame['step'] != hood['zero'] + 2*ms:
            raise ValueError('Off-clock hood frame')
        for cam, output in result.items():
            view = frame['views'][cam]
            ref = tracks['reference'](hood['source'][cam], ms)
            if ref != view['ref']:
                raise ValueError('Stale reference at '+str(ms))
            if not ref or not ref['key']:
                continue
            size = hood['source'][cam]['size']
            points = np.array(ref['pts'])*size
            outline = np.array(view['outline'])*size
            row = dict(ms=ms)
            if cam == '009':
                for source, key in [('real','real'), ('sim','live')]:
                    track = motion[source]
                    disk = track['cars'][1][ms+20]
                    if not disk or disk['ms'] != ms or not frame['section'][key]:
                        raise ValueError('Missing disk or scan at '+str(ms))
                    # B faces left. Point 6 lies on the struck side, point 0 opposite.
                    p = (points[[3,8,6,0]] if source == 'real' else
                         np.array([*view['tape'][::-1], *view['nodes'][:2]])*size)
                    current = overhead(np.vstack([p, np.array(frame['section'][key])*size]), disk)
                    if ms == 0:
                        base[source] = current
                    approach = track['pxPerM']*track['approachMps']*ms/1000
                    row[source] = change(current, base[source], approach)
                    row[source]['scanRemainingPct'] = frame['percent'][key]
            elif cam == '004':
                # Side looks across the opposite edge. The hand-traced lip
                # and complete simulated silhouette have different visibility.
                row.update(real=side(points, False), sim=side(outline, True))
            else:
                tape = np.asarray(view['tape'])*size
                if ms == 0 and tape.shape == (2, 2):
                    base[cam] = tape[1, 1]-points[1, 1]
                if cam not in base:
                    raise ValueError('Missing C010 impact tape')
                row.update(close_stagger(points, outline, tape, size, base[cam]))
            output.append(row)
    return result


def compare(folder, trial_dir):
    hood, motion, budget = verified(folder, trial_dir)
    work = runpy.run_path(str(HERE/'offset_loads.py'))['signed_work'](budget['cars'])
    approach = {k: motion[k]['approachMps'] for k in ('real','sim')}
    return dict(method=__doc__, rigDigest=hood['rigDigest'], nodesHash=hood['nodesHash'],
                trialNodesHash=budget['nodesHash'], pairedWorkKj=work,
                approachMps=approach, views=rows(hood, motion))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('film', type=Path)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.film, args.trial), allow_nan=False, indent=2))
