"""C004 target lamp and cover diagnostics, included in offset_peel.py output.

The visible edge is the first run of body colour below the lamp, viewed
from the wheel towards the nose. The physical measure removes housing
rotation before comparing both endpoints of each live link with t=0.
Neither result measures the travel of a real fastener at its seat.
"""
from pathlib import Path
import runpy

import numpy as np

register = runpy.run_path(str(Path(__file__).with_name('offset_loads.py')))['register']


def edge_samples(image, lamp, channel):
    """For the 1152 px C004 half. Ignore short speckles and clipped starts."""
    x, y = map(int, lamp)
    if channel not in (0, 2) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected a red or blue target in RGB')
    y += 37
    if x < 90 or x+120 > image.shape[1] or y < 5 or y+5 >= image.shape[0]:
        return [None]*9
    patch = image[[y, y-5, y+5], x-90:x+120].astype(int)
    colour = patch[:, :, channel] - np.delete(patch, channel, axis=2).max(2)
    samples = []
    for threshold in (18, 12, 24):
        for line in colour:
            runs = np.flatnonzero(np.diff(np.r_[0, line > threshold, 0])).reshape(-1, 2)
            samples.append(next((int(a)-90 for a, b in runs if a > 0 and b-a >= 9), None))
    return samples


def edge_shift(start, current):
    """Pair each threshold and search row with its own zero-frame baseline."""
    shifts = [None if a is None or b is None else b-a
              for a, b in zip(start, current, strict=True)]
    valid = [v for v in shifts if v is not None]
    return dict(fromLampPx=current[0], shiftPx=shifts[0], valid=len(valid),
                lowPx=min(valid, default=None), highPx=max(valid, default=None))


def motion(xyz, times, ids, housing, events, keys):
    """Distances in mm from the kick through the last requested key, exclusive of release."""
    keys = list(keys)
    if (not keys or keys[0] != 0 or sorted(set(keys)) != keys
            or not np.isin(keys, times).all() or not np.all(np.diff(times) == .5)):
        raise ValueError('Expected ordered keys from contact on the 2 kHz clock')
    window = (times >= 0) & (times <= keys[-1])
    times, xyz = times[window], xyz[window]
    hull = [ids[n] for n in housing]
    if (xyz.shape != (len(times), len(ids), 3) or not np.isfinite(xyz).all()
            or len(set(hull)) != len(hull)
            or np.any(np.linalg.matrix_rank(xyz[:, hull]-xyz[:, hull].mean(1, keepdims=True)) < 2)):
        raise ValueError('The housing cannot define a local frame')
    local = register(xyz[0], xyz, hull, slice(None))
    residual = 1000*(local[:, hull]-xyz[0, hull])
    rms = np.sqrt((residual**2).sum(-1).mean(-1))
    ties = []
    for site, event in events.items():
        if not event['lamp']:
            continue
        for link in event['links']:
            a, b = ids[link['cover']], ids[link['other']]
            if a in hull or b not in hull:
                raise ValueError('Expected a cover-to-lamp link')
            lost = link['lostMs']
            end = len(times) if lost is None else np.searchsorted(times, lost)
            row = dict(site=site, **link, liveSamples=int(end))
            ties.append(row)
            if not end:
                continue
            spans = 1000*(local[:end, a]-local[:end, b])
            lengths = np.linalg.norm(spans, axis=1)
            vector = np.linalg.norm(spans-spans[0], axis=1)
            peak = int(vector.argmax())
            row.update(initialMm=round(float(lengths[0]), 1),
                       peakVectorChangeMm=round(float(vector[peak]), 1),
                       peakMs=float(times[peak]), maxExtensionMm=round(float(lengths.max()-lengths[0]), 1),
                       vectorChangeMm={ms: round(float(vector[i]), 1) if i < end else None
                                       for ms, i in zip(keys, np.searchsorted(times, keys))})
    return dict(throughMs=keys[-1], maxHousingRmsMm=round(float(rms.max()), 1), ties=ties,
                scope='Endpoint vector changes in a best-fit housing frame, not clip slip. '
                      'Extension is axial relative to contact and includes elastic motion. '
                      'The paint edge shift follows visible colour at lamp +37 px, '
                      'varying the row by ±5 px and colour threshold from 12 to 24. '
                      'Positive is towards the nose. Occlusion, pose and shadows can move it.')
