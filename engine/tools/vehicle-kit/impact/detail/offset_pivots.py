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


def check_brace(report, points, reference, ms, labels, strokes):
    """Test the other three faces while the four links are all present.

    A small sign change can be flex of a shallow support face. Flag the
    alternate only when the fourth link simultaneously stretches past its
    initial elastic stroke. This is a geometry warning, not a rupture law.
    """
    report['alternate'] = []
    flags = set(report['inverted'])
    for omitted in range(2,5):
        plane = measure(np.delete(points, omitted, axis=1), ms, report['untilMs'])
        indices = np.array(plane['inverted'], dtype=int)
        length = np.linalg.norm(points[indices,0]-points[indices,omitted],axis=1)
        extension = length - np.linalg.norm(reference[0]-reference[omitted])
        limit = strokes[labels[omitted]]
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError('Hinge requires positive elastic stroke')
        critical = indices[extension > limit].tolist()
        flags.update(critical)
        report['alternate'].append(dict(
            opposite=labels[omitted], count=len(indices), critical=critical,
            firstMs=plane['firstMs'], strokeMm=round(1000*limit,2),
            maxExtensionMm=round(float(extension.max()*1000),2) if indices.size else None))
    report.update(primary=report['inverted'], inverted=sorted(flags),
                  count=len(flags), firstMs=float(ms[min(flags)]) if flags else None)


def audit(ids, sites, events, points, ms, reference=None, beams=()):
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
        if len(links) not in (3,4):
            continue
        report = measure(points[:,indices],ms,events[name]['first'])
        if len(links) == 4:
            extra, = supports.difference(indices[2:])
            indices.append(extra)
            labels.append(ids[extra])
            strokes = {b if a == labels[0] else a: spec['beamDeform']/spec['beamSpring']
                       for a,b,spec in beams if spec.get('breakGroup') == name
                       and spec['beamType'] == '|NORMAL'}
            if reference is None or set(strokes) != set(labels[2:]):
                raise ValueError('Missing undeformed hinge or beam data')
            check_brace(report, points[:,indices], reference[indices], ms, labels, strokes)
        out[side] = dict(links=len(links), points=labels, **report)
    return out
