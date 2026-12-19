"""Track two visible B-side disks in the 7371 paired C004 movie, 0 to +94 ms.

    python3 -I tools/vehicle-kit/impact/detail/offset_side.py "$folder" --html side.html > side.json

Folder contains film.json and film-004.mp4. Seeds apply to the matching
115 km/h midsize camera only. Return local coordinates within each half.
Use projected changes within a view. Physical disk locations, side camera
perspective and body dimensions are different, so these are not CG speeds.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np

WIDTH, HEIGHT = 1152, 768
TOP, BAND = 400, 96
SEEDS = {'reference': [(238, 443), (453, 450)], 'simulation': [(241, 443), (454, 452)]}
LAST_MS = 94
C004_SOURCE = "9e6714585decf3ea856a83401263999e2b7e0f93791d4e81cc2e770ec2690d7e"


def locate(image, x, y):
    """Find the quarter boundary. Require both pale quarters above both dark ones."""
    radius, side = 7, 5
    margin = radius + side
    if not (margin <= x <= image.shape[1]-margin and margin <= y <= image.shape[0]-margin):
        raise ValueError('B disk left the side measurement area')
    crop = image[y-margin:y+margin, x-margin:x+margin]
    patches = np.lib.stride_tricks.sliding_window_view(crop, (side*2, side*2))
    regions = patches.reshape(*patches.shape[:2], 2, side, 2, side).mean(axis=(3,5))
    bright = np.minimum(regions[:,:,0,1], regions[:,:,1,0])
    dark = np.maximum(regions[:,:,0,0], regions[:,:,1,1])
    score = bright - dark
    j, i = np.unravel_index(score.argmax(), score.shape)
    if min(i, j, radius*2-i, radius*2-j) == 0 or score[j,i] < 30:
        raise ValueError('Weak or clipped B side disk')
    return dict(x=int(x+i-radius), y=int(y+j-radius), contrast=round(float(score[j,i]), 1))


def follow(frames):
    result = {}
    if frames.shape != (LAST_MS+1, BAND, WIDTH*2):
        raise ValueError('Need both full side bands, 0 through +94 ms')
    for k, (name, seeds) in enumerate(SEEDS.items()):
        rows = []
        points = seeds
        for ms, frame in enumerate(frames):
            markers = []
            for x, y in points:
                m = locate(frame[:, k*WIDTH:(k+1)*WIDTH], x, y-TOP)
                m['y'] += TOP
                markers.append(m)
            points = [(m['x'],m['y']) for m in markers]
            (x0, y0), (x1, y1) = points
            if x1 <= x0:
                raise ValueError('Reversed B marker order')
            angle = math.degrees(math.atan2(y1-y0, x1-x0))
            if not rows:
                initial, initial_angle = points, angle
            for m, (x, y) in zip(markers, initial):
                m.update(leftPx=x-m['x'], downPx=m['y']-y)
            rows.append(dict(ms=ms, door=markers[0], forward=markers[1],
                             tiltChangeDeg=round(angle-initial_angle, 2)))
        result[name] = rows
    return result


def build(folder):
    film = json.loads((folder/'film.json').read_bytes())
    path = folder/'film-004.mp4'
    digest = sha256(path.read_bytes()).hexdigest()
    movie = film['movies']['004']
    if (digest != movie['hash'] or movie['source'] != C004_SOURCE
            or movie['zero'] != 22 or film['count'] < 21 + LAST_MS):
        raise ValueError('Stale or incomplete 7371 side movie')
    dims = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height','-of','csv=p=0',str(path)], text=True).strip()
    if dims != f'{2*WIDTH},{HEIGHT}':
        raise ValueError('Expected two unscaled side views')
    # offset_film.encode trims source to a 20-frame pre-roll in each half.
    vf = f'trim=start_frame=20:end_frame={21+LAST_MS},crop={2*WIDTH}:{BAND}:0:{TOP},format=gray'
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',vf,
                                   '-fps_mode','passthrough','-f','rawvideo','pipe:1'])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BAND, 2*WIDTH)
    return dict(movie=digest, rigDigest=film['rigDigest'], nodesHash=film['nodesHash'],
                scope='B visible flank in C004. Left and down are positive. Positive tilt means '
                      'the forward disk drops relative to the door in the image. Includes yaw, '
                      'perspective and local deformation. Neither CG travel nor true pitch.',
                **follow(frames))


def sheet(folder, result):
    """Embed the measured frames without seeking a video player to a nearby frame."""
    import base64
    out = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>7371 · Target B from the side</title><style>
body{max-width:1180px;margin:auto;padding:18px;background:#081119;color:#edf4fa;font:16px system-ui}
h1,h2,p{margin:8px 0}p{color:#c2cedc;line-height:1.45}
section{display:grid;grid-template-columns:1fr 1fr;gap:12px}
article{min-width:0;background:#13202f;border-radius:8px;overflow:hidden}
b,small{display:block;padding:6px 12px}svg{display:block;width:100%}
line,circle{fill:none;stroke:currentColor;stroke-width:2}
g{filter:drop-shadow(0 1px 2px black)}
#clean:checked~section g{display:none}
@media(max-width:700px){section{grid-template-columns:1fr}}
</style><h1>How does the target's front move?</h1>
<p>Follow the two circles on car B. The dotted line carries the initial slope
with the door marker. A solid line below it at the front means the nose
turned down relative to the door in this view.</p>
<input id="clean" type="checkbox"><label for="clean"> Hide guides</label>''']
    for ms in (0, 64, 94):
        out.append(f'<h2>+{ms} ms</h2><section>')
        for k, (name, title, colour) in enumerate((('reference','NHTSA 7371','#ffbf53'),
                                                    ('simulation','Rubble','#5bf2d1'))):
            row = result[name][ms]
            x, y = row['door']['x'], row['door']['y']
            u, v = row['forward']['x'], row['forward']['y']
            start = result[name][0]
            slope = ((start['forward']['y'] - start['door']['y']) /
                     (start['forward']['x'] - start['door']['x']))
            vf = f'trim=start_frame={ms+20}:end_frame={ms+21},crop=620:242:{k*WIDTH}:342'
            raw = subprocess.check_output(['ffmpeg','-v','error','-i', str(folder/'film-004.mp4'),
                '-vf',vf,'-frames:v','1','-c:v','png','-f','image2pipe','pipe:1'])
            image = base64.b64encode(raw).decode()
            down = row['forward']['downPx']
            vertical = ('down' if down > 0 else 'up') + f' {abs(down)} px' if down else 'level'
            out.append(f'''<article style="color:{colour}"><b>{title}</b>
<svg viewBox="0 342 620 242" role="img" aria-label="{title} target at {ms} milliseconds">
<image x="0" y="342" width="620" height="242" href="data:image/png;base64,{image}"/>
<g><line x1="{x}" y1="{y}" x2="{u}" y2="{y+(u-x)*slope:.2f}" stroke="white" style="stroke:white" stroke-dasharray="4 4"/>
<line x1="{x}" y1="{y}" x2="{u}" y2="{v}"/>
<circle cx="{x}" cy="{y}" r="14"/><circle cx="{u}" cy="{v}" r="14"/></g></svg>
<small>Forward disk · left {row['forward']['leftPx']} px · {vertical} · tilt change {row['tiltChangeDeg']:+.2f}°</small></article>''')
        out.append('</section>')
    out.append('''<p>Both panels use the same fixed crop of C004. Pixel motion includes
camera perspective, turning and local deformation. These measurements
cannot isolate pitch or establish the speed of the centre of mass.</p></html>''')
    return ''.join(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--html', type=Path, help='Write an annotated 0, 64 and 94 ms sheet')
    args = parser.parse_args()
    result = build(args.folder)
    if args.html:
        args.html.write_text(sheet(args.folder, result), encoding='utf-8')
    print(json.dumps(result, allow_nan=False))
