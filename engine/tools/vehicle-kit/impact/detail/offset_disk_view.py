"""Register the target hood against the roof on four paired, verified frames."""
import argparse
import json
import shutil
from pathlib import Path
import runpy

from PIL import Image

HERE = Path(__file__).parent
DISK = runpy.run_path(str(HERE / 'offset_disk.py'))


def build(folder, dest):
    report = DISK['compare'](folder)
    dest.mkdir(parents=True, exist_ok=True)
    for row, frame in zip(report['rows'], DISK['decode'](folder/'film-009.mp4'), strict=True):
        Image.fromarray(frame).save(dest/f"{row['ms']}.png")
    (dest/'markers.json').write_text(json.dumps(report, allow_nan=False, indent=2))
    shutil.copyfile(folder/"film-009.mp4", dest/"film-009.mp4")
    template = (HERE/'offset_disk_view.html').read_text()
    payload = json.dumps(report, allow_nan=False).replace('<', r'\u003c')
    (dest/'index.html').write_text(template.replace('/*REPORT*/', payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    build(args.folder, args.dest)
