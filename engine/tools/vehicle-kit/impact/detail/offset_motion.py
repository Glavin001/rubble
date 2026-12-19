"""Track the C009 roof targets on the paired 7371 movies. Local evidence only."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

W, H = 1152, 768
# Centres on the first-contact picture in each half. A, B. The filmed
# targets and the rendered ones have opposite quadrant polarity.
SEEDS = (((197, 392), (819, 355)), ((159, 389), (819, 349)))


def locate(img, guess, angle, polarity):
    """Fit the alternating quadrants in a radius smaller than the small
    semi-axis of the foreshortened disk. Follow yaw, ignore tape and rim.
    """
    x, y = np.rint(guess).astype(int)
    if not (24 <= x < W-24 and 24 <= y < H-24):
        return None
    patch = img[y-24:y+25, x-24:x+25].astype(float)
    # A sliding 33x33 patch, +/-8 px from the predicted centre.
    patches = np.lib.stride_tricks.sliding_window_view(patch, (33,33))
    angles = angle + np.arange(-4, 5, 2)
    r = np.deg2rad(angles)[:,None,None]
    v, u = np.mgrid[-16:17, -16:17]
    a = np.cos(r)*u + np.sin(r)*v
    b = -np.sin(r)*u + np.cos(r)*v
    weight = polarity * np.clip(a, -1, 1)*np.clip(b, -1, 1)*(u*u+v*v<=256)
    score = np.einsum('ijk,xyjk->ixy', weight, patches)/np.abs(weight).sum(axis=(1,2))[:,None,None]
    i, j, k = np.unravel_index(score.argmax(), score.shape)
    if score[i,j,k] < 36 or not (0 < j < 16 and 0 < k < 16):
        return None

    def peak(left, mid, right):
        return .5*(left-right)/(left-2*mid+right) if mid > min(left, right) else 0

    dx = peak(*score[i,j,k-1:k+2])
    dy = peak(*score[i,j-1:j+2,k])
    return np.array([float(x+k-8+dx),float(y+j-8+dy)]), float(angles[i]), round(float(score[i,j,k]),1)


def initial_marker(img, guess, angle, polarity):
    """Search along the approach axis only on frame zero. The onset
    clock and nose length change where the striker meets the target.
    Keep the full contrast requirement and refuse ambiguous markers.
    """
    hits = []
    for dx in (0, -12, 12, -24, 24, -36, 36, -48, 48, -60, 60):
        hit = locate(img, [guess[0]+dx,guess[1]], angle, polarity)
        if hit:
            hits.append(hit)
    if hits and any(np.linalg.norm(p-hits[0][0])>2 for p,_,_ in hits):
        raise ValueError("Ambiguous roof marker")
    return max(hits, key=lambda x:x[2], default=None)


def follow(images):
    """Seed at zero and track in both directions. Keep only the pre-roll."""
    motion = [[[] for _ in pair] for pair in SEEDS]
    pre = [next(images) for _ in range(21)]
    for backwards, sequence in ((True, reversed(pre)), (False, images)):
        for i, img in enumerate(sequence):
            for side, pair in enumerate(motion):
                for car, samples in enumerate(pair):
                    if not backwards and i == 0:
                        # Seed the forward pass from zero again. End the
                        # track if the marker leaves view or loses contrast.
                        samples.reverse()
                        if any(p is None for p in samples):
                            raise ValueError(f"Missing initial marker, side {side} car {car}")
                    last = samples[-1] if samples else None
                    if samples and not last:
                        samples.append(None)
                        continue
                    guess = SEEDS[side][car]
                    angle = 15 if car else 0
                    if last:
                        guess = [last["x"], last["y"]]
                        angle = last["angle"]
                        if len(samples)>1:
                            guess = [2*last[k]-samples[-2][k] for k in ("x", "y")]
                    find = initial_marker if not samples and side == 1 and car == 0 else locate
                    hit = find(img[:,side*W:(side+1)*W], guess, angle, 1 if not side else -1)
                    if hit:
                        pt, rotation, confidence = hit
                        samples.append(dict(x=round(pt[0],2), y=round(pt[1],2),
                                            angle=rotation, contrast=confidence))
                    else:
                        samples.append(None)
    return motion


def decode(path, count):
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for _ in range(count):
            raw = proc.stdout.read(W*H*2)
            if len(raw) != W*H*2:
                raise ValueError("Incomplete marker film")
            yield np.frombuffer(raw, dtype=np.uint8).reshape(H,W*2)
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("Marker movie length mismatch")


def physical(samples, zero):
    """Forward (+Z) node-mass average over all nodes including detached parts."""
    result = []
    for frame in samples:
        t = round(1000*frame["t"]-zero/2, 3)
        if not -45 <= t <= 325:
            continue
        cars = []
        for car in frame["cars"]:
            n = np.asarray(car["n"])
            nodes = n[:-4].reshape(-1, 12)
            z, v = np.average(nodes[:, [2,6]], axis=0, weights=nodes[:,3])
            cars.append(dict(z=round(float(z+n[-2]),5), mps=round(float(v),4)))
        result.append(dict(ms=t,cars=cars))
    return result


def quantify(row, approach):
    # Use the striker at roof height in each camera. Fit before the impulse
    # threshold. Exclude the repeated opening reference frame.
    pixels = np.array([p["x"] for p in row[0][2:16]])
    slope = np.polyfit(np.arange(len(pixels)), pixels, 1)[0]
    ppm = slope*1000/approach
    if not 90 < ppm < 210:
        raise ValueError("Check roof scale and film clock")
    for track in row:
        for i, p in enumerate(track):
            if not p:
                break
            p["ms"] = i-20
            p["m"] = round((p["x"]-track[20]["x"])/ppm, 4)
            p["mps"] = None
            if i >= 10 and i+10 < len(track) and track[i+10]:
                p["mps"] = round((track[i+10]["x"]-track[i-10]["x"])*50/ppm, 2)
    times = {}
    for cm in (5, 10, 25, 50, 100):
        times[str(cm)] = next((p["ms"] for p in row[1] if p and p["m"] >= cm/100), None)
    return dict(cars=row, approachMps=round(approach, 3), pxPerM=round(ppm, 2), targetCm=times)


def build(folder, nodes):
    movie = folder/"film-009.mp4"
    film = json.loads((folder/"film.json").read_text())
    body = nodes.read_bytes()
    if (hashlib.sha256(body).hexdigest()!=film["nodesHash"]
            or hashlib.sha256(movie.read_bytes()).hexdigest()!=film["movies"]["009"]["hash"]):
        raise ValueError("Stale motion input")
    com = physical(json.loads(body)["data"], film["zero"])
    if film["count"] <= 21:
        raise ValueError("Need post-impact frames for motion")
    motion = follow(decode(movie, film["count"]))
    approach = next(f["cars"][0]["mps"] for f in com if f["ms"] >= -25)
    result = dict(nodesHash=film["nodesHash"], movie=film["movies"]["009"]["hash"], zero=film["zero"],
                  method="Roof disk centres, pixels in each C009 half. X displacement from zero. Estimate scale from A’s -18 to -5 ms approach. Velocity uses a centred 20 ms difference. Out-of-frame tracks end. COM uses both cars’ separate 60 Hz node-mass averages including detached pieces, along world +Z.",
                  real=quantify(motion[0],112.7/3.6), sim=quantify(motion[1],approach), com=com)
    for side in ("real","sim"):
        print(side, result[side]["pxPerM"], result[side]["targetCm"])
    (folder/"motion.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    import sys
    build(*map(Path, sys.argv[1:]))
