"""Guard the separation between a kit drawing variant and its crash physics.

Compare two output folders containing summary/ and rig/. Pass --runs post wall
to additionally verify recorded node and beam states for those scenarios.
"""
import argparse
from pathlib import Path
import re


def identical(a, b, label):
    if a != b:
        raise ValueError(f"Drawing variant changed {label}")
    print("Identical", label)


def check(before, after, runs):
    for name in ['model.json', 'nodes.f32', 'tris.u32']:
        identical((before/'summary'/name).read_bytes(), (after/'summary'/name).read_bytes(), name)
    a, b = (root/'rig/kit_midsize' for root in (before, after))
    for name in ['crash.json', 'kit_midsize.pc']:
        identical((a/name).read_bytes(), (b/name).read_bytes(), name)
    # Strip only the emitted flexbody rows. Deform groups on beams, even glass
    # triggers, must compare byte-for-byte with their original values.
    def physical(path):
        return re.sub(rb'    "flexbodies": \[.*?\n    \]', b'', path.read_bytes(), flags=re.S)

    files = sorted(f.name for f in a.glob('*.jbeam'))
    if not files:
        raise ValueError(f"Missing JBeam parts under {a}")
    identical(files, sorted(f.name for f in b.glob('*.jbeam')), "part list")
    for name in files:
        identical(physical(a/name), physical(b/name), name + " excluding flexbodies")
    for run in runs:
        for name in ['nodes.bin', 'beam_rest.bin', 'beam_flags.bin']:
            path = Path(run)/'film'/name
            identical((before/path).read_bytes(), (after/path).read_bytes(), str(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--runs', nargs='*', default=[])
    args = parser.parse_args()
    check(args.before, args.after, args.runs)
