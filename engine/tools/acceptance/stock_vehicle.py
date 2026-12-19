"""One clean stock Vehicle Kit export per CPU run, shared across test processes."""
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[2]


def verify(root):
    files = json.loads((root / 'files.json').read_bytes())
    pc = 'kit_midsize/kit_midsize.pc'
    if [p for p in files if p.endswith('.pc')] != [pc]:
        raise ValueError(f'expected only the stock midsize configuration {pc}')
    config = json.loads((root / pc).read_bytes())
    if any(config.get(k) != 'kit_midsize' for k in ('mainPartName', 'model')):
        raise ValueError('mismatched midsize configuration')
    if config.get('parts', {}).get('kit_midsize_body') != 'kit_midsize_body' or 'kit_midsize/kit_midsize_body.jbeam' not in files:
        raise ValueError('mismatched midsize body')
    for part in ('kit_midsize_mirror_l', 'kit_midsize_mirror_r'):
        if config['parts'].get(part) != part:
            raise ValueError(f'stale stock export lacks {part}')
    for ext in ('jbeam', 'glb', 'rskin'):
        if f'kit_midsize/kit_midsize.{ext}' not in files:
            raise ValueError(f'missing vehicle {ext}')
    for part in config['parts'].values():
        if f'kit_midsize/{part}.jbeam' not in files:
            raise ValueError(f'missing configured part {part}')
    for name in files:
        if not (root / name).is_file() or not (root / name).stat().st_size:
            raise ValueError(f'incomplete vehicle export at {name}')


def prepare(folder, env):
    # The run directory is unique to one invocation. Do not reuse an ambient
    # export with the right name but unknown design parameters or revision.
    root = folder.resolve() / 'kit_midsize_new'
    with (folder / 'vehicle.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not root.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp, (folder / 'vehicle.log').open('w') as log:
                path = Path(tmp).resolve() / 'export'
                cmd = ['cargo', 'run', '--locked', '--profile', 'fast', '-p', 'engine-softbody-lab',
                       '--example', 'vehicle_gen_rig', '--', 'kit_midsize', '--out', str(path)]
                result = subprocess.run(cmd, cwd=ENGINE, env=env, timeout=900,
                                        stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise ValueError(f'stock vehicle generation failed, see {log.name}')
                verify(path)
                path.rename(root)
        verify(root)
    return str(root)


if __name__ == '__main__':
    import sys
    verify(Path(sys.argv[1]))
