"""C009 perspective controls for offset_disk.py, in each movie half's pixels.

The upper windshield edge and rear window edge are projected onto the roof
stripe. The hood paint edge is measured beside the rear hood sticker. It
does not locate the concealed cowl or a hinge. Track the roof-to-sticker
distance as two intervals split at the upper windshield edge. The range
varies the adjacent sampling bands and paint contrast threshold. It is
independent of the disk localization sensitivity in the main report.

scaledRetreatPct assumes uniform magnification measured by roof length.
sameProportionRealPct uses the filmed fractional change of each interval
but the simulation's initial proportions. Neither corrects pitch, local
bending, height parallax or lens distortion. Positive means shortening.
"""
import numpy as np


def crossing(x, color, threshold, rising):
    """Last directed threshold crossing through the median flanking colors."""
    paint = color >= threshold
    indices = np.flatnonzero((paint[1:] == rising) & (paint[1:] != paint[:-1]))
    if not len(indices):
        return None
    i = indices[-1]
    return x[i] + (threshold-color[i]) / (color[i+1]-color[i])


def boundary(img, origin, frame, real, bounds, rising):
    # Skip the centre tape, quartered stickers and the main roof disk.
    # These search windows are for the 1152x768 halves of this survey.
    x = np.arange(*bounds)
    flanks = np.r_[-27:-10, 11:28]
    samples = origin + np.stack(np.meshgrid(x, flanks), -1) @ frame
    u, v = np.moveaxis(np.rint(samples).astype(int), -1, 0)
    if u.min() < 0 or v.min() < 0 or u.max() >= img.shape[1] or v.max() >= img.shape[0]:
        return None
    rgb = img[v, u].astype(float)
    # Signed red or blue excess over green distinguishes paint from glass.
    tint = rgb[..., 0 if real else 2] - rgb[..., 1]
    hits = []
    for shift in (0, 4, 8):
        mask = np.abs(np.abs(flanks)-(15+shift)) <= 4
        color = np.median(tint[mask], axis=0)
        for factor in (1., .7, 1.3):
            hit = crossing(x, color, (50 if real else 25)*factor, rising)
            if hit is None:
                return None
            hits.append(hit)
    # If the edge wanders by more than a sampling band, leave it unscored.
    return np.asarray(hits) if np.ptp(hits) <= 8 else None


def observe(img, row, real):
    """Return measured pixel intervals. A hidden roof edge disables this check."""
    theta = np.deg2rad(row['angleDeg'])
    c, s = np.cos(theta), np.sin(theta)
    frame = np.array([[c, s], [-s, c]])
    roof = np.asarray(row['roof'])
    disk, offset = frame @ (np.asarray(row['rear'])-roof)
    upper = boundary(img, roof, frame, real, (-100, -26), True)
    back = boundary(img, roof, frame, real, (102, 192), False)
    if upper is None or back is None or disk >= upper.min():
        return None
    # Check visible paint independently of roof measurements. Offset the
    # sampling line to follow the hood if it slides sideways in the impact.
    base = roof + offset * frame[1]
    lip = boundary(img, base, frame, real, (int(disk)-6, int(disk)+21), False)

    def point(origin, station):
        return (origin + station*frame[0]).round(2).tolist()

    return dict(upper=point(roof, upper[0]), back=point(roof, back[0]),
                hoodEdge=None if lip is None else point(base, lip[0]),
                roofSpanPx=float(back[0]-upper[0]), roofFrontPx=float(-upper[0]),
                upperToRearPx=float(upper[0]-disk),
                upperToRearRangePx=[round(float(x-disk), 2) for x in (upper.min(),upper.max())])


def total(row):
    return row['roofFrontPx'] + row['upperToRearPx']


def summarize(now, start):
    if now is None or start is None:
        return None
    scale = now['roofSpanPx']/start['roofSpanPx']
    out = {k: round(v, 2) if isinstance(v, float) else v for k,v in now.items()}
    out.update(roofSpanPct=round(100*scale, 1),
               upperToRearRetreatPct=round(100*(1-now['upperToRearPx']/start['upperToRearPx']),1),
               scaledRetreatPct=round(100*(1-total(now)/total(start)/scale),1),
               initialGlassSharePct=round(100*start['upperToRearPx']/total(start),1))
    return out


def reweight(real, start, sim_start):
    """Substitute only the initial geometry, without editing any image or track."""
    if real is None or start is None or sim_start is None:
        return None
    expected = sum(sim_start[k]*real[k]/start[k] for k in ('roofFrontPx','upperToRearPx'))
    return round(100*(1-expected/total(sim_start)),1)
