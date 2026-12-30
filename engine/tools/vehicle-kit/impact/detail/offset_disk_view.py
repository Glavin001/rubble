"""Register the target hood against the roof on four paired, verified frames."""
import argparse
import json
import shutil
from pathlib import Path
import runpy

from PIL import Image

HERE = Path(__file__).parent
DISK = runpy.run_path(str(HERE / 'offset_disk.py'))


def build(folder, dest, trials=(), rigs=()):
    report = DISK['compare'](folder)
    dest.mkdir(parents=True, exist_ok=True)
    for row, frame in zip(report['rows'], DISK['decode'](folder/'film-009.mp4'), strict=True):
        Image.fromarray(frame).save(dest/f"{row['ms']}.png")
    trial = runpy.run_path(str(HERE/'offset_disk_trial.py'))
    report['trials'] = {}
    exports = dict(item.split('=', 1) for item in rigs)
    if len(exports) != len(rigs):
        raise ValueError('Duplicate motion rig')
    motion = runpy.run_path(str(HERE/'offset_hood_motion.py')) if exports else None
    film = json.loads((folder/'film.json').read_bytes())
    for index, option in enumerate(trials):
        name, path = option.split('=', 1)
        if not name.strip() or name in report['trials']:
            raise ValueError('Expected distinct nonempty trial labels')
        images = []
        result = trial['score'](Path(path), film, report, images)
        if name in exports:
            data = motion['audit'](Path(exports.pop(name)), Path(path), result)
            for row, physical in zip(result['rows'], data['rows'], strict=True):
                row['sim']['physical'] = physical
        report['trials'][name] = result
        for row, image in zip(result['rows'], images, strict=True):
            row['image'] = f"trial-{index}-{row['ms']}.png"
            image.save(dest/row['image'])
    if exports:
        raise ValueError('Unmatched motion rig')
    (dest/'markers.json').write_text(json.dumps(report, allow_nan=False, indent=2))
    shutil.copyfile(folder/"film-009.mp4", dest/"film-009.mp4")
    template = (HERE/'offset_disk_view.html').read_text()
    payload = json.dumps(report, allow_nan=False).replace('<', r'\u003c')
    (dest/'index.html').write_text(template.replace('/*REPORT*/', payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--trial', action='append', default=[], metavar='NAME=FOLDER')
    parser.add_argument('--rig', action='append', default=[], metavar='NAME=RIG',
                        help='Show physical hood motion for a matching midsize trial')
    args = parser.parse_args()
    build(args.folder, args.dest, args.trial, args.rig)
