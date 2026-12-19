"""Physical rim clearance for the flat 7371 paired recording, before any rendering.

Use the metal hub dimensions, not the tyre radius. Raycast tyres compress.
The nominal rigid rim is a cylinder on the current two-node axle.
"""
import numpy as np


def rims(parts, ids):
    for part in parts.values():
        cfg = {}
        for row in part.get('pressureWheels', [])[1:]:
            if isinstance(row, dict):
                cfg.update(row)
                continue
            spec = cfg | (row[-1] if isinstance(row[-1], dict) else {})
            if row[3] == row[4] or not (0 < spec['hubRadius'] < spec['radius']
                                       and spec['hubWidth'] > 0):
                raise ValueError('Invalid two-node rim '+row[0])
            yield row[0], [ids.index(s) for s in row[3:5]], spec['hubRadius'], spec['hubWidth'], spec['radius']


def survey(points, ms, wheels, height=0.):
    result = {}
    for name, pair, radius, width, tyre in wheels:
        if name in result:
            raise ValueError('Duplicate rim '+name)
        inner, outer = points[:, pair].transpose(1, 0, 2)
        axis = outer-inner
        length = np.linalg.norm(axis,axis=1)
        if not np.isfinite(axis).all() or (length < 1e-6).any():
            raise ValueError('Collapsed hub '+name)
        sine = abs(axis[:,1])/length
        reach = radius*np.sqrt(np.maximum(0.,1-sine*sine)) + width*.5*sine
        y = (inner[:,1]+outer[:,1])*.5
        gap = (y-height-reach)*1000
        low = int(gap.argmin())
        result[name] = dict(radiusMm=radius*1000,widthMm=width*1000,
                            firstTreadMm=round(float((y[0]-height-tyre)*1000),2),
                            minimumMm=round(float(gap[low]),2),atMs=float(ms[low]),
                            hubHeightMm=round(float(y[low]-height)*1000,2),
                            belowSamples=int((gap < 0).sum()))
    return result


def launch(points, wheels, rolling):
    """Check the actual recorded start, independently of crash-window samples."""
    result = survey(points[None], [0], wheels)
    if rolling and min(row['firstTreadMm'] for row in result.values()) < 0:
        raise ValueError('Rolling launch starts with a tyre below the road')
    return result
