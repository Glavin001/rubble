"""Serve the local Vehicle Lab with a generated kit_midsize rig on loopback."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEB = Path(__file__).resolve().parents[3] / "crates/engine-webgpu"
CAR = "kit_midsize"
PREFIX = f"/__mods/{CAR}/"
DESIGN = dict(name=CAR, title="Kit midsize", folder=CAR, pc=f"{CAR}/{CAR}.pc")
QUERY = "car=kit_midsize&visual=full&play=1&surface=1&edge=1&seriesBar=1&crashKind=offset&overlap=0.5&kmh=108"


class Lab(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript",
                      ".js": "text/javascript", ".wasm": "application/wasm"}

    def translate_path(self, path):
        name = unquote(urlsplit(path).path)
        root, rel = (self.server.rig, name[len(PREFIX):]) if name.startswith(PREFIX) else (WEB, name.lstrip("/"))
        file = (root / rel).resolve()
        if file.is_relative_to(root) and file.is_file():
            return str(file)
        return str(WEB / ".missing")

    def send_head(self):
        path = urlsplit(self.path).path
        if path in ("/", "/drive"):
            mode = "drive" if path == "/drive" else "crash"
            trial = "&wallContact=1&panelDetail=folds&sheetFracture=1" if self.server.front_trial else ""
            self.send_response(302)
            self.send_header("Location", f"/vehicle-lab.html?mode={mode}&{QUERY}{trial}")
            self.end_headers()
            return None
        if path in ("/__mods/designs.json", "/__mods/index.json"):
            data = json.dumps([DESIGN] if path.endswith("designs.json") else []).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return BytesIO(data)
        return super().send_head()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("--port", type=int, default=8774)
    parser.add_argument("--front-trial", action="store_true",
                        help="use the wall, panel and fracture options for the front trial export")
    args = parser.parse_args()
    for file in (args.rig / "files.json", args.rig / DESIGN["pc"],
                 WEB / "generated/world-wasm/engine_world_wasm.js"):
        if not file.is_file():
            parser.error(f"Missing {file}")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Lab) as server:
        server.rig = args.rig.resolve()
        server.front_trial = args.front_trial
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
