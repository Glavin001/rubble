"""Build a local CPU replay and independently enumerate every strict surface cut."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'acceptance'))
from crossing import audit_surfaces


def compare(folder):
    captures = {}
    for key in ('entry', 'normal', 'bound'):
        frames = [json.loads(line) for line in (folder / (key+'.jsonl')).read_text().splitlines()]
        if [r['step'] for r in frames] != list(range(1, 37)):
            raise ValueError(f'{key} needs 36 consecutive samples')
        for r in frames:
            audit_surfaces(r)
        print(key, sum(len(r['hits']) for r in frames), 'verified directed cuts', flush=True)
        captures[key] = frames
    return captures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    data = compare(args.folder)
    template = Path(__file__).with_suffix('.html').read_text()
    (args.folder / 'index.html').write_text(template.replace('/*records*/', json.dumps(data, allow_nan=False, separators=(',', ':'))))
