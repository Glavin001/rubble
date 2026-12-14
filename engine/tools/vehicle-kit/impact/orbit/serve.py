"""Serve only the replay inspector and an explicit selection of crash recordings.

    python3 serve.py --pole PATH/TO/pole/film --wall PATH/TO/wall/film
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
PUBLIC = {
    'index.html': 'text/html; charset=utf-8',
    'style.css': 'text/css; charset=utf-8',
    'model.js': 'text/javascript; charset=utf-8',
    'renderer.js': 'text/javascript; charset=utf-8',
    'viewer.js': 'text/javascript; charset=utf-8',
}
TITLE = {'S13': 'Side pole', 'S11': 'Full-width wall', 'S01': 'Offset barrier'}


def recordings(args):
    paths = {}
    cases = []
    for name in ('pole', 'wall'):
        folder = getattr(args, name)
        if not folder:
            continue
        if (folder / 'film/scene.json').is_file():
            folder /= 'film'
        meta = json.loads((folder / 'scene.json').read_text())
        scenario = meta['scenario']
        label = f"{TITLE.get(scenario, scenario)} · {meta['speed_kmh']:g} km/h"
        cases.append(dict(id=name, label=label))
        files = ['scene.json', 'mesh.bin']
        if meta.get('wheel_axles') and meta.get('wheel_spin_rad_s'):
            files.append('nodes.bin')
        for i in range(meta['frames']):
            files.append(f'frame_{i:04d}.bin')
        for filename in files:
            path = folder / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'Missing or linked recording file {path}')
            mime = 'application/json' if path.suffix == '.json' else 'application/octet-stream'
            paths[f'/{name}/{filename}'] = (path, mime)
    for filename, mime in PUBLIC.items():
        paths[f'/{filename}'] = (ROOT / filename, mime)
    paths['/'] = paths['/index.html']
    return paths, json.dumps(cases).encode()


class Handler(BaseHTTPRequestHandler):
    def headers_for(self, mime, size):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.end_headers()

    def do_GET(self):
        if self.headers.get('Host', '').split(':')[0] not in {'localhost', '127.0.0.1'}:
            self.send_error(403)
            return
        key = urlsplit(self.path).path
        try:
            if key == '/scenes.json':
                data = self.server.cases
                self.headers_for('application/json', len(data))
                self.wfile.write(data)
            elif key in self.server.paths:
                path, mime = self.server.paths[key]
                with path.open('rb') as files:
                    self.headers_for(mime, path.stat().st_size)
                    shutil.copyfileobj(files, self.wfile, length=256 * 1024)
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The user switched films.
        except FileNotFoundError:
            self.send_error(404)

    def log_request(self, code='-', size='-'):
        if code != 200:
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pole', type=Path, help='Path to a pole recording')
    parser.add_argument('--wall', type=Path, help='Path to a wall recording')
    parser.add_argument('--port', type=int, default=8098)
    args = parser.parse_args()
    if not (args.pole or args.wall):
        parser.error('Provide --pole or --wall with a recording folder')
    try:
        paths, cases = recordings(args)
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f'Cannot read the requested recording. {e}')
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as http:
        http.paths = paths
        http.cases = cases
        print(f'Open http://127.0.0.1:{http.server_port}/   Ctrl+C stops the preview.', flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
