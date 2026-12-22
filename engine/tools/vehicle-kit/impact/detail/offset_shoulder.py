"""Draw actual static collision chords against the finished hood, including both sides.

python -I offset_shoulder.py CONTROL_RIG REVISED_RIG OUTPUT.html
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).parent
LIP = runpy.run_path(str(HERE / 'offset_lip.py'))


def profile(path):
    LIP['static'](path)  # Require each chord to be an actual boundary.
    folder = path / 'kit_midsize'
    rows = json.loads((folder / 'kit_midsize_hood.jbeam').read_bytes())['kit_midsize_hood']['nodes']
    nodes = {k: np.array([x, z, -y]) for k, x, y, z, *_ in rows[1:]}
    xyz, faces = LIP['ARCH']['prep']['view']['geometry'](folder / 'kit_midsize.glb')
    tri = np.array(xyz)[faces]
    sides = []
    for side, sign in [('l', 1), ('r', -1)]:
        points = np.stack([nodes[k + side] for k in ('hd7', 'hd3', 'hd6')])
        x = np.linspace(points[0, 0], points[-1, 0], 161)
        outer = np.array([LIP['LIP'](tri, u) for u in x])
        for p in (outer, points):
            p[:, 0] *= sign
        if np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError('Non-monotonic lip')
        scale = lambda p: (1000 * p).round(3).tolist()
        sides.append(dict(edge=scale(points), paint=scale(outer)))
    return sides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('control', 'candidate', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = [profile(p) for p in (args.control, args.candidate)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(HERE.joinpath('offset_shoulder.html').read_text().replace(
        '/*DATA*/', json.dumps(data, allow_nan=False)))


if __name__ == '__main__':
    main()
