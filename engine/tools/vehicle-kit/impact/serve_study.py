"""Serve a local crash study with single byte ranges for scrubbing MP4 files."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re


def interval(header, size):
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", header)
    if not match or not any(match.groups()):
        return None
    start, end = match.groups()
    if not start:
        return max(0, size - int(end)), size
    return int(start), min(size, int(end) + 1) if end else size


class Study(SimpleHTTPRequestHandler):
    def send_head(self):
        self.remaining = None
        file = Path(self.translate_path(self.path)).resolve()
        if not file.is_relative_to(self.server.root):
            self.send_error(404)
            return None
        if file.suffix != ".mp4" or not file.is_file():
            return super().send_head()
        size = file.stat().st_size
        bounds = interval(self.headers.get("Range", ""), size)
        start, stop = bounds or (0, size)
        if stop <= start:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        stream = file.open("rb")
        stream.seek(start)
        self.remaining = stop - start
        self.send_response(206 if bounds else 200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(self.remaining))
        if bounds:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
        self.end_headers()
        return stream

    def copyfile(self, source, outputfile):
        try:
            if self.remaining is None:
                return super().copyfile(source, outputfile)
            while self.remaining:
                chunk = source.read(min(self.remaining, 256 * 1024))
                if not chunk:
                    return
                outputfile.write(chunk)
                self.remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The viewer switched cameras or sought to another range.


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--port", type=int, default=8793)
    args = p.parse_args()
    root = args.directory.resolve(strict=True)
    if not (root / "index.html").is_file():
        p.error("Expected a generated study with index.html")
    with ThreadingHTTPServer(("127.0.0.1", args.port),
                             lambda *a: Study(*a, directory=str(root))) as server:
        server.root = root
        server.serve_forever()
