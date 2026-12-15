"""Check local midsize hood hardware after export and on a free CPU vehicle.

Build the kit_pull example and a front trial with FE_HOOD_LOCAL_FOLD=1
and FE_HOOD_LATCH_TRAVEL=1. Run from engine/ with RIG --out OUT.
The 200 ms lateral grab probes topology, not the real latch's release load.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess


def hardware(rig, bearings=None):
    base = rig / 'kit_midsize'

    def part(name):
        key = f'kit_midsize_{name}'
        return json.loads((base / f'{key}.jbeam').read_bytes())[key]

    hood = part('hood')
    body = part('body')
    points = {row[0] for row in hood['nodes'][1:]}
    nodes = {row[0]: row[1:4] for p in (hood, body) for row in p['nodes'][1:]}
    holds = {}
    for a, b, beam in hood['beams'][1:] + body['beams'][1:]:
        if (a in points) == (b in points):
            continue
        if b in points:
            a, b = b, a
        if beam['beamType'] == '|SUPPORT':
            if bearings is not None:
                # Exported JBeam is Z-up. Match the paired test's edge keys.
                span = math.dist(nodes[a], nodes[b])
                bearings[f'{a}-{b}'] = {
                    'length_m': span,
                    'vertical_cosine': (nodes[a][2] - nodes[b][2]) / span,
                }
            continue
        name = beam.get('breakGroup')
        if not isinstance(name, str) or not name:
            raise ValueError(f'unnamed retaining link {a}–{b}')
        holds.setdefault(name, []).append((a, b, beam))
    if set(holds) != {'hood_latch', 'hood_hinge_l', 'hood_hinge_r'}:
        raise ValueError(f'unexpected retaining groups {list(holds)}')
    for side in 'lr':
        hinge = holds['hood_hinge_' + side]
        if len(hinge) != 3 or any(a != 'hd0' + side for a, _, _ in hinge):
            raise ValueError(f'expected one three-link mount on {side}')
    latch = holds['hood_latch']
    if len({b for _, b, _ in latch}) != 4 or len(latch) != 4:
        raise ValueError('expected a four-link striker fan')
    for a, b, beam in latch:
        if a != 'hd1c' or not beam.get('rubbleBreakAtExpansion'):
            raise ValueError('missing local, finite striker release')
        stroke = beam['deformLimitExpansion'] * math.dist(nodes[a], nodes[b])
        # Material proxy on the local span. Allow 0.1 mm file rounding.
        if abs(stroke - 0.32 * math.dist(nodes[a], nodes['b7c'])) > 0.0001:
            raise ValueError(f'inconsistent latch stroke on {a}–{b}')
    return {b for _, b, _ in latch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--binary', type=Path, default=Path('target/fast/examples/kit_pull'))
    args = parser.parse_args()
    bearings = {}
    fan = hardware(args.rig, bearings)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'hood-stops.json').write_text(json.dumps(bearings, indent=2, sort_keys=True) + '\n')
    for stroke, release in [('0', False), ('0.15', False), ('0.75', True)]:
        raw = subprocess.check_output([args.binary, args.rig, 'hd1c', stroke, '0.2'], timeout=60)
        (args.out / f'hd1c-{stroke}.json').write_bytes(raw)
        row = json.loads(raw)
        events = row['events']
        print(f"{stroke} m, {round(row['peakPullN'])} N peak grab, "
              f"{row['selfSurfaceWorkJ']:.2f} J self/surface work, "
              f"{len(events)} links released, {row['remainingLinks']} retained")
        expected = fan if release else set()
        if (row['initialLinks'] != len(fan) + 6 or row['remainingLinks'] != len(fan) + 6 - len(expected)
                or len(events) != len(expected) or {e['otherNode'] for e in events} != expected
                or any(e['group'] != 'hood_latch' for e in events)):
            raise ValueError(f'unexpected hardware response at {stroke} m')


if __name__ == '__main__':
    main()
