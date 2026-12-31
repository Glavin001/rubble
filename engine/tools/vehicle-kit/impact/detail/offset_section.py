"""Check how the 7371 target shoulder comparison changes with camera axes.

Run offset_section.py FOLDER [--ms 94] beside the paired hood and roof tracks.
Rotate each half by its own roof marker angle in *pixel* coordinates. Measure
the projected outer span parallel to the car at three fractions of the way
from cowl centre to struck rear corner. Each station uses its own impact
span as denominator. Lines are normalized to the unrotated movie half.

The film follows a hand-traced visible boundary. The simulation follows the
envelope of live faces, including hidden faces and gaps. Yaw correction leaves
perspective, foreshortening and occlusion. The range tests station choice,
not statistical uncertainty. Use a material trace for physical shortening.
"""
import argparse
import json
import math
from pathlib import Path
import runpy

tracks = runpy.run_path(str(Path(__file__).with_name('offset_tracks.py')))
FRACTIONS = (0.4, 0.5, 0.6)


def sections(frame, size, disk, real):
    """A common translation cancels in both span and station placement."""
    if not disk or disk['ms'] != frame['ms'] or not math.isfinite(disk['angle']):
        raise ValueError('Missing or off-clock target roof angle')
    angle = math.radians(disk['angle'])
    c, s = math.cos(angle), math.sin(angle)
    w, h = size

    def rotate(point):
        x, y = point[0]*w, point[1]*h
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError('Nonfinite shoulder point')
        return x*c+y*s, y*c-x*s

    def restore(x, y):
        return (x*c-y*s)/w, (x*s+y*c)/h

    view = frame['views']['009']
    if real:
        points = [rotate(p) for p in view['ref']['pts']]
        polygons = [points]
        centre, corner = points[8][1], points[6][1]
    else:
        points = [rotate(p) for p in view['nodes']]
        polygons = []
        for face in frame['triangles']:
            if len(set(face)) != 3 or len(face) != 3 or min(face) < 0 or max(face) >= len(points):
                raise ValueError('Invalid hood face')
            polygons.append([points[i] for i in face])
        centre, corner = rotate(view['tape'][0])[1], points[0][1]
    if corner <= centre:
        raise ValueError('Missing struck-side span')
    result = []
    for fraction in FRACTIONS:
        row = centre + fraction*(corner-centre)
        xs = [x for poly in polygons for x in tracks['span'](poly, row) or []]
        if not xs or max(xs) <= min(xs):
            raise ValueError('No shoulder section')
        line = [restore(x, row) for x in (min(xs), max(xs))]
        if not all(0 <= v <= 1 for p in line for v in p):
            raise ValueError('Offscreen shoulder section')
        result.append((max(xs)-min(xs), [[round(v, 6) for v in p] for p in line]))
    return result


def measure(hood, motion, ms=94):
    """Compare one measured key with impact, using the target in both halves."""
    source, movie = hood['source']['009'], hood['movies']['009']
    if (hood['car'] != 1 or hood['role'] != 'target' or movie['hash'] != motion['movie']
            or any(hood[k] != motion[k] for k in ('zero', 'nodesHash'))
            or any(source[k] != movie[k] for k in ('zero', 'source'))):
        raise ValueError('Mismatched target hood, movie or motion')

    def at(time):
        if not isinstance(time, int) or time < 0 or str(time) not in source['keys']:
            raise ValueError('Requires a measured post-contact or impact key')
        index = time + 20
        if (index >= len(hood['frames']) or
                any(index >= len(motion[key]['cars'][1]) for key in ('real', 'sim'))):
            raise ValueError('Missing target hood or motion frame')
        frame = hood['frames'][index]
        if (not frame or frame['ms'] != time or frame['step'] != hood['zero']+2*time or
                frame['views']['009']['ref'] != tracks['reference'](source, time)):
            raise ValueError('Stale target track or clock')
        return {name: sections(frame, source['size'], motion[key]['cars'][1][index], key == 'real')
                for name, key in [('real', 'real'), ('live', 'sim')]}

    start, now = at(0), at(ms)
    rows = [dict(fraction=f) for f in FRACTIONS]
    result = dict(ms=ms, rows=rows)
    for name in ('real', 'live'):
        key = name+'Pct'
        for i, row in enumerate(rows):
            row[key] = round(100*now[name][i][0]/start[name][i][0], 1)
        values = [r[key] for r in rows]
        result[key] = values[1]
        result[name+'RangePct'] = [min(values), max(values)]
        result[name+'Line'] = now[name][1][1]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--ms', type=int, default=94)
    args = parser.parse_args()
    hood, motion = [json.loads((args.folder/f'{name}.json').read_bytes()) for name in ('hood', 'motion')]
    print(json.dumps(measure(hood, motion, args.ms), allow_nan=False, indent=2))
