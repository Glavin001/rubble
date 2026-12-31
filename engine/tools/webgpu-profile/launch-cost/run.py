"""What a dispatch costs in Chrome on this machine's GPU: empty and small ones, direct and
indirect, against one workgroup that loops (index.html). The strike window's design rests on
these (docs/measurements/strike-window-speed.md).

    python3 run.py [--gpu gpu|nvidia|software]

Chrome's switches are the shared tests' (../../platform-tests/chrome.py). Prints the adapter,
then the median milliseconds of ten runs: `encode` on the page, `total` to the end of the
work as the page sees it, `gpu` between the pass's timestamps."""
import argparse
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "platform-tests"))
import chrome  # noqa: E402


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--gpu", choices=["gpu", "nvidia", "software"], default="gpu")
    gpu = args.parse_args().gpu
    result, done = {}, threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            page = open(os.path.join(HERE, "index.html"), "rb").read()
            self.send_response(200)
            self.send_header("content-type", "text/html")
            self.send_header("content-length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            result.update(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    browser = os.environ.get("CHROME") or next((p for p in map(shutil.which, chrome.BY_NAME) if p), None)
    if not browser:
        raise SystemExit("no Chrome found: set CHROME to its executable")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        page = subprocess.Popen([browser, *chrome.flags(gpu), f"--user-data-dir={profile}", f"http://127.0.0.1:{server.server_port}/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not done.wait(240):
                raise SystemExit("the page did not finish in 240 s")
        finally:
            page.terminate()
            page.wait()
    adapter = result.pop("adapter", {})
    print("adapter:", json.dumps(adapter), json.dumps(result.pop("limits", {})))
    if gpu != "software" and (adapter.get("fallback") or adapter.get("arch") == "swiftshader"):
        raise SystemExit("STOPPED: asked for a GPU, got a software renderer")
    lockstep = result.pop("lockstep", [])
    print(f"{'':34} {'encode':>8} {'total':>9} {'gpu':>9}")
    for name, t in result.items():
        print(f"{name:34} {t['encode_ms']:>8} {t['total_ms']:>9} {t['gpu_ms'] if t['gpu_ms'] is not None else '-':>9}" if isinstance(t, dict) else f"{name}: {t}")

    print("\nworkgroups of 256 in lockstep for 1032 substeps (launches needed; the slowest group's substep after the first)")
    for t in lockstep:
        print(f"{t['how']:9} body {t['body']:4} groups {t['groups']:3} ms {t['ms']} launches {t['launches']} after the first {t['after_first']}")


main()
