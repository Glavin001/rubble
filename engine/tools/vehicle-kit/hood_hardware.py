"""Check local midsize hood hardware after export and on a free CPU vehicle.

Build the kit_pull example and a front trial with FE_HOOD_LOCAL_FOLD=1
and FE_HOOD_LATCH_TRAVEL=1. Run from engine/ with RIG --out OUT.
For the fourth support trial, set FE_HOOD_HINGE_BRACE=1 on both steps.
For the direct striker trial, set FE_HOOD_RECEIVER=1 on both steps.
The 200 ms lateral grab probes topology, not the real latch's release load.
"""
import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess


def check_brace(nodes, body, hinge, side):
    # The frame support trial reindexes surface nodes. Identify the
    # fourth receiver mechanically, independent of that ordering.
    anchors = [name + side for name in ('b0', 'b26', 'b47')]
    targets = {b for _, b, _ in hinge}
    if len(targets) != 4 or not targets.issuperset(anchors):
        raise ValueError(f'wrong midsize pivot anchors on {side}: {targets}')
    fourth, = targets.difference(anchors)
    if not any({a, b} == {'b6' + side, fourth} and link['beamType'] == '|NORMAL'
               for a, b, link in body['beams'][1:]):
        raise ValueError(f'fourth anchor unsupported at the receiver on {side}')
    pin = nodes['hd0' + side]
    a, b, c, u = ([x - y for x, y in zip(nodes[k], pin)] for k in [*anchors, fourth])
    ab = [x - y for x, y in zip(b, a)]
    ac = [x - y for x, y in zip(c, a)]
    normal = [ab[j] * ac[k] - ab[k] * ac[j] for j, k in [(1, 2), (2, 0), (0, 1)]]
    def along(p):
        return sum(x * y for x, y in zip(p, normal))
    if along(a) * along(u) >= 0:
        raise ValueError(f'fourth anchor fails to bracket pivot on {side}')
    for key, limit in [('beamDeform', 16000), ('beamStrength', 40000)]:
        if not all(link[key] == limit * 3 / 4 for _, _, link in hinge):
            raise ValueError(f'wrong hinge rating on {side}: {key}')


def check_receiver(nodes, latch):
    # The skin-fitted pin picks three independent braces. Mirror each
    # across the centreline, leaving the short central link unpaired.
    expected = {'b7c', 'b10l', 'b10r', 'b11l', 'b11r', 'b22l', 'b22r'}
    if len(latch) != len(expected) or {b for _, b, _ in latch} != expected:
        raise ValueError('expected one direct striker link and three mirrored braces')
    pin, seat = nodes['hd1c'], nodes['b7c']
    if pin[0] != 0 or seat[0] != 0 or seat[2] >= pin[2]:
        raise ValueError('expected a centred receiver below the striker')
    if not 0.12 <= math.dist(pin, seat) <= 0.15:
        raise ValueError('expected a local receiver within the stable link range')
    # Maximise the resultant at rest over all compression/tension directions.
    # More links must not grant a second proof load to this one latch.
    for key, rating in [('beamDeform', 12000), ('beamStrength', 30000)]:
        def force(a, b, beam):
            p, q = nodes[a], nodes[b]
            scale = beam[key] / math.dist(p, q)
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f'invalid striker rating: {key}')
            return [scale * (x - y) for x, y in zip(p, q)]
        axes = list(zip(*(force(*link) for link in latch)))
        for signs in product([-1, 1], repeat=len(latch)):
            resultant = math.hypot(*(sum(x * s for x, s in zip(v, signs)) for v in axes))
            if resultant > rating:
                raise ValueError(f'aggregate striker rating exceeds {rating} N: {key}')
        if len({beam[key] for _, _, beam in latch}) != 1:
            raise ValueError(f'expected evenly shared striker rating: {key}')


def hardware(rig, bearings=None, *, braced=False, receiver=False):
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
        links = 4 if braced else 3
        if len(hinge) != links or any(a != 'hd0' + side for a, _, _ in hinge):
            raise ValueError(f'expected one {links}-link mount on {side}')
        if braced:
            check_brace(nodes, body, hinge, side)
    latch = holds['hood_latch']
    if receiver:
        check_receiver(nodes, latch)
    elif len({b for _, b, _ in latch}) != 4 or len(latch) != 4:
        raise ValueError('expected a four-link striker fan')
    for a, b, beam in latch:
        if a != 'hd1c' or not beam.get('rubbleBreakAtExpansion'):
            raise ValueError('missing local, finite striker release')
        stroke = beam['deformLimitExpansion'] * math.dist(nodes[a], nodes[b])
        # Material proxy on the local span. Allow 0.1 mm file rounding.
        if abs(stroke - 0.32 * math.dist(nodes[a], nodes['b7c'])) > 0.0001:
            raise ValueError(f'inconsistent latch stroke on {a}–{b}')
    return {b for _, b, _ in latch}


def check_seals(bearings):
    """Check the serialized, Z-up hardware again on replay of an existing export."""
    if len(bearings) < 8:
        raise ValueError('expected at least eight hood bearings')
    for pair, seat in bearings.items():
        if not 0.5 <= seat['vertical_cosine'] <= 1.0:
            raise ValueError(f'{pair} too shallow or inverted for the inward hood trial')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--binary', type=Path, default=Path('target/fast/examples/kit_pull'))
    args = parser.parse_args()
    bearings = {}
    braced = os.environ.get('FE_HOOD_HINGE_BRACE') == '1'
    receiver = os.environ.get('FE_HOOD_RECEIVER') == '1'
    fan = hardware(args.rig, bearings, braced=braced, receiver=receiver)
    if os.environ.get('FE_SEAL_INWARD') == 'hood':
        check_seals(bearings)
    initial = len(fan) + (8 if braced else 6)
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
        if (row['initialLinks'] != initial or row['remainingLinks'] != initial - len(expected)
                or len(events) != len(expected) or {e['otherNode'] for e in events} != expected
                or any(e['group'] != 'hood_latch' for e in events)):
            raise ValueError(f'unexpected hardware response at {stroke} m')


if __name__ == '__main__':
    main()
