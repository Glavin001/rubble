"""Measure a midsize hood hinge crossing its own support plane while intact.

Use only with the verified 2 kHz paired survey from offset_loads. This is a
joint geometry check. It does not infer a material tear from a painted edge.
"""
import numpy as np


def measure(points, ms, until):
    """Columns are the pivot, nearby seat and the three original receivers."""
    stop = len(ms) if until is None else int(np.searchsorted(ms, until))
    if not stop or not np.isfinite(points[:stop]).all():
        raise ValueError('Missing intact hinge history')
    pivot, seat, a, b, c = points[:stop].transpose(1,0,2)
    normal = np.cross(b-a,c-a)
    norm = np.linalg.norm(normal,axis=1)
    if np.any(norm < 1e-8):
        raise ValueError('Collapsed hinge support triangle')
    normal /= norm[:,None]
    along = lambda p: np.sum((p-a)*normal, axis=1)
    height, backing = along(pivot), along(seat)
    if height[0]*backing[0] <= 0:
        raise ValueError('Pivot does not start beside receiver')
    sign = np.sign(height[0])
    inverted = (sign*height < 0) & (sign*backing > 0)
    gap = 1000*np.linalg.norm(pivot-seat,axis=1)
    return dict(peakMm=round(float(gap.max()),1), initialMm=round(float(gap[0]),1),
                peakMs=float(ms[gap.argmax()]), untilMs=until,
                firstMs=float(ms[inverted.argmax()]) if inverted.any() else None,
                count=int(inverted.sum()), gapMm=gap.round(1).tolist(),
                inverted=np.flatnonzero(inverted).tolist())


def audit(ids, sites, events, points, ms):
    out = {}
    for side in ('l','r'):
        name = 'hood_hinge_'+side
        labels = [prefix+side for prefix in ('hd0','b6','b0','b26','b47')]
        if name not in sites or not set(labels).issubset(ids):
            continue
        indices = [ids.index(s) for s in labels]
        pivot = indices[0]
        links = sites[name]
        supports = {i for link in links if pivot in link for i in link if i != pivot}
        if len(supports) != len(links) or not supports.issuperset(indices[2:]):
            continue  # other hinge topologies do not share this datum
        out[side] = dict(links=len(links), points=labels,
                         **measure(points[:,indices],ms,events[name]['first']))
    return out
