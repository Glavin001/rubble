"""Validate a dense capture and measure visible vs physical overlap before rendering.

    python3 inspect_film.py out/cine/pole

Requires numpy. Blender's bundled python also works. Measures every recorded
frame in the input. Distance is to the nearest face, zero outside each box.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def deepest(points, boxes):
    depth, idx = 0.0, None
    for box in boxes:
        if box.get('yaw_rad', 0):
            raise ValueError('Expected an axis-aligned box')
        d = np.minimum.reduce([r - np.abs(points[:,i] - c)
                               for i, (c,r) in enumerate(zip(box['centre'], box['half']))])
        k = int(d.argmax())
        if d[k] > depth:
            depth, idx = float(d[k]), k
    return round(1000*depth, 3), idx


def audit(run, rig=None):
    film = run / 'film'
    s = json.loads((film/'scene.json').read_text())
    report = json.loads((run/'report.json').read_text())
    record = report[s['scenario'].lower()]
    if record['provenance'] != s['provenance'] or record['parameters'] != s['parameters']:
        raise ValueError('Capture and crash report do not match')
    times = s['times_ms']
    nf = s['frames']
    if len(times) != nf or times != sorted(set(times)):
        raise ValueError('Missing, duplicate or unsorted frame timestamps')
    with (film/'mesh.bin').open('rb') as f:
        nv, nt = struct.unpack('<II',f.read(8))
        if f.seek(0,2) != 8+12*(nv+nt):
            raise ValueError('Unexpected mesh size')
        f.seek(8+12*nv)
        if np.fromfile(f,'<u4').max() >= nv:
            raise ValueError('Triangle index outside the mesh')
    nodes = np.fromfile(film/'nodes.bin','<f4').reshape(nf,s['node_count'],3)
    members = json.loads((film/'members.json').read_text())['nodes'] if (film/'members.json').exists() else []
    active = None
    if members and all('collision' in n for n in members):
        if len(members) != s['node_count']:
            raise ValueError('Node metadata and recorded positions disagree')
        active = np.flatnonzero([n['collision'] for n in members])
    flags = np.fromfile(film/'beam_flags.bin','u1').reshape(nf,len(s['beams']))
    lengths = np.array(s['beam_is_length'],dtype=bool)
    if not np.isfinite(nodes).all() or len(lengths) != len(s['beams']):
        raise ValueError('Invalid solver record')
    for k in ['skin', 'beams']:
        index = np.array(s[k])
        if index.min() < 0 or index.max() >= s['node_count']:
            raise ValueError(f'{k} references a missing node')
    pieces = s['pieces']
    boxes = [o['box'] for o in s['obstacles']]
    frames = []
    for k, t in enumerate(times):
        p = np.fromfile(film/f'frame_{k:04d}.bin','<f4').reshape(nv,3)
        if not np.isfinite(p).all():
            raise ValueError(f'Invalid flexbody vertex at frame {k}')
        nd, ni = deepest(nodes[k], boxes)
        vd, vi = deepest(p, boxes)
        piece = next((n for n,i,c in pieces if vi is not None and i <= vi < i+c), None)
        frames.append(dict(ms=t, visual_mm=vd, mesh=piece, node_mm=nd, node=ni,
                           bent=int(((flags[k,lengths]&2)!=0).sum()),
                           broken=int(((flags[k,lengths]&1)!=0).sum())))
    peak = max(frames,key=lambda x:x['visual_mm'])
    # Visual limits are independent of the solver's penetrations. Hold each
    # sample until the next, so a single excursion is not counted multiple times.
    over = sum(y['ms']-x['ms'] for x,y in zip(frames,frames[1:]) if x['visual_mm']>10)
    result = dict(vertices=nv, triangles=nt, pieces=len(pieces), peak_visual=peak,
                  max_node_mm=max(f['node_mm'] for f in frames),
                  ms_over_10mm=over, max_from_300ms_mm=max((f['visual_mm'] for f in frames
                  if f['ms'] >= 300),default=None), frames=frames)
    # Keep the original all-node measurement. Frame helpers can be deliberately
    # excluded from static contact and should not be mistaken for a failed guard.
    if active is not None and len(active):
        result['max_collision_node_mm'] = max(deepest(p[active], boxes)[0] for p in nodes)
    # The full offline replay and the portable poses should show the
    # same material boundaries. Do this only after matching every index.
    if rig and any(piece[0].endswith(':window_seal_c') for piece in pieces):
        from orbit.finishes import finishes
        model = rig / s["design"] / (s["design"] + ".glb")
        s["finishes"] = finishes(model, s, (film / "mesh.bin").read_bytes())
        tmp = film / "scene.pending"
        tmp.write_text(json.dumps(s, indent=2, allow_nan=False) + "\n")
        tmp.replace(film / "scene.json")
    (run/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument("--rig", type=Path, help="match kit GLB finishes for the local viewer")
    args = parser.parse_args()
    print({k:v for k,v in audit(args.run, args.rig).items() if k!='frames'})
