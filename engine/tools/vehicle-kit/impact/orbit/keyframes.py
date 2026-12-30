#!/usr/bin/env python3
"""Pack selected full-resolution poses as one portable WebGL inspector.

Uses the original frame positions and triangle indices. All angular speeds,
node positions and sample times remain available for wheel integration.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent


def encoded(data):
    return base64.b64encode(zlib.compress(data, 2)).decode('ascii')


def recording(run):
    film = run / 'film'
    scene = json.loads((film / 'scene.json').read_text())
    audit = json.loads((run / 'audit.json').read_text())
    series = json.loads((run / 'report.json').read_text())[scene['scenario'].lower()]['series']
    force = {round(t, 2): f for t, f in zip(series['t_ms'], series['box_force_n'])}
    times = scene['times_ms']
    frames = audit['frames']
    if [f['ms'] for f in frames] != times:
        raise ValueError("Mismatched pose times")
    ids = {0, len(times)-1, times.index(0), times.index(audit['peak_visual']['ms']),
           max(range(len(times)), key=lambda k: force[round(times[k], 2)]),
           max(range(len(times)), key=lambda k: frames[k]['bent'])}
    scene['keyframes'] = sorted(ids)
    rig = run.parent / 'rig/kit_midsize/kit_midsize.glb'
    if 'finishes' not in scene and rig.is_file() and any(p[0].endswith(':window_seal_c') for p in scene['pieces']):
        from finishes import finishes
        scene['finishes'] = finishes(rig, scene, (film/'mesh.bin').read_bytes())
    files = {'scene.json': encoded(json.dumps(scene, allow_nan=False).encode())}
    for name in ['mesh.bin', 'nodes.bin']:
        files[name] = encoded((film / name).read_bytes())
    for i, k in enumerate(sorted(ids)):
        data = (film / f'frame_{k:04d}.bin').read_bytes()
        files[f'frame_{i:04d}.bin'] = encoded(data)
    print(scene['scenario'], [times[i] for i in sorted(ids)], 'ms', flush=True)
    side = scene['scenario']=='S13'
    label = ('Side post' if side else 'Wall') + f" · {scene['speed_kmh']:g} km/h"
    return dict(id='pole' if side else 'wall', label=label, files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    sources = [recording(run) for run in args.runs]
    html = (HERE/'index.html').read_text().replace('3D crash replay','3D crash key poses')
    html = html.replace('<link rel="stylesheet" href="style.css">',
                        '<style>' + (HERE/'style.css').read_text() + '</style>')
    scripts = ['<script id="poses" type="application/json">', json.dumps(sources), '</script>']
    for name in ['model.js', 'renderer.js', 'viewer.js']:
        html = html.replace(f'<script src="{name}" defer></script>', '')
        scripts.extend(('<script>', (HERE/name).read_text(), '</script>'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html.replace('</body>', '\n'.join(scripts) + '\n</body>'))
    print(args.out, hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
