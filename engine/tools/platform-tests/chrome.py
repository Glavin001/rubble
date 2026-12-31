"""runner.py's Chrome: each test in a page of a headless Chrome of its own, on the machine's
GPU through WebGPU. Standard library only: a server gives the pages their files and takes
their results, so no browser driver is needed.

A test program here is the folder wasm-pack wrote for engine-world-web-tests (run.sh). The
pages of one job share a profile, and so Chrome's cache of compiled kernels.

By itself it runs one of Rubble's command-line tools in a page (the crate's tools.rs), as the
native program would:

    chrome.py [--gpu gpu|nvidia|software] [--files DIR] [--profile DIR] [--timeout SECS] BUILD TOOL [ARGS...]

BUILD: that folder. TOOL: stress_bench, destruction_matrix, destruction_film. Its lines go to
stdout; the files it writes go under --files (by default the current folder), nowhere else.
"""
import argparse
import atexit
import http.server
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
TYPES = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}
# What a page may be given of the repository.
SERVED = re.compile(r"^(crates|stress-oracle/packs)/")
BY_NAME = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]


def exports(wasm):
    """The names a wasm module exports (its export section)."""
    data, at, out = open(wasm, "rb").read(), 8, []

    def number():
        nonlocal at
        value = shift = 0
        while True:
            byte = data[at]
            at += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value

    while at < len(data):
        section, size = data[at], 0
        at += 1
        size = number()
        end = at + size
        if section == 7:
            for _ in range(number()):
                length = number()
                out.append(data[at : at + length].decode())
                at += length + 1
                number()
        at = end
    return out


def flags(gpu):
    """Chrome's switches: headless with WebGPU on, its driver named and its GPU timestamps not
    rounded (the developer features). Linux needs Vulkan asked for, without a
    window to present to (developer.chrome.com/blog/supercharge-web-ai-testing)."""
    out = ["--headless=new", "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu", "--enable-webgpu-developer-features", "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--enable-logging=stderr"]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        out.append("--no-sandbox")
    if gpu == "software":
        # (CONTRIBUTING.md's. Chrome offers no other software renderer, whatever Vulkan drivers
        # the machine has, and SwiftShader takes minutes and over 10 GB to compile one World.)
        out += ["--enable-features=Vulkan", "--use-vulkan=swiftshader", "--use-angle=swiftshader", "--disable-vulkan-fallback-to-gl-for-testing", "--disable-gpu-sandbox"]
    elif platform.system() == "Linux":
        out += ["--enable-gpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface"]
    return out + os.environ.get("CHROME_ARGS", "").split()


class Chrome:
    def __init__(self, build, gpu, files=None):
        self.build, self.gpu, self.files = os.path.abspath(build), gpu, files and os.path.realpath(files)
        self.chrome = os.environ.get("CHROME") or next((p for p in map(shutil.which, BY_NAME) if p), None)
        if not self.chrome:
            raise SystemExit("no Chrome found: set CHROME to its executable")
        self.names = exports(os.path.join(self.build, "engine_world_web_tests_bg.wasm"))
        self.waiting, self.lock, self.idle, self.running, self.closed = {}, threading.Lock(), [], set(), False
        self.profiles = tempfile.mkdtemp(prefix="rubble-chrome-")
        host = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
                file = host.file(path)
                if file is None or not os.path.isfile(file):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("content-type", TYPES.get(os.path.splitext(file)[1], "application/octet-stream"))
                self.send_header("content-length", str(os.path.getsize(file)))
                self.end_headers()
                with open(file, "rb") as f:
                    shutil.copyfileobj(f, self.wfile)

            def do_POST(self):
                url = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(url.query)
                body = self.rfile.read(int(self.headers["content-length"]))
                if url.path == "/write":
                    if not host.write(query["path"][0], body):
                        self.send_error(403)
                        return
                else:
                    host.said(query["id"][0], url.path, body.decode())
                self.send_response(204)
                self.end_headers()

            def log_message(self, *_):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def file(self, path):
        if path == "/":
            return os.path.join(HERE, "chrome.html")
        for prefix, root in (("/build/", self.build), ("/engine/", ENGINE)):
            if path.startswith(prefix):
                rest = os.path.normpath(path[len(prefix) :])
                if rest.startswith("..") or os.path.isabs(rest) or (root == ENGINE and not SERVED.match(rest)):
                    return None
                return os.path.join(root, rest)
        return None

    def write(self, path, body):
        """A tool's file, inside the folder it was given."""
        if not self.files:
            return False
        to = os.path.realpath(os.path.join(self.files, path))
        if os.path.commonpath([to, self.files]) != self.files:
            return False
        os.makedirs(os.path.dirname(to), exist_ok=True)
        with open(to, "wb") as f:
            f.write(body)
        return True

    def complete(self):
        """Stops for a build that is not all of the shared tests: one left out by a feature or
        an older build would otherwise just not be there."""
        source = lambda crate, name: open(os.path.join(ENGINE, "crates", crate, "tests", name + ".rs")).read()
        modules = [("engine-world", m) for m in re.findall(r"^mod (\w+);", source("engine-world", "platforms"), re.M)]
        for crate, module in [("engine-gpu", "device"), *modules]:
            written = len(re.findall(r"^\s*#\[test\]", source(crate, module), re.M))
            built = sum(n.split(":", 1)[1].startswith(module + "::") for n in self.names if n.startswith(("test:", "by-hand:")))
            if written != built:
                raise SystemExit(f"STOPPED, no test was run: {module}.rs has {written} tests and {self.build} has {built} of them")

    def listed(self, by_hand=False):
        kinds = ("by-hand:",) if by_hand else ("test:", "by-hand:")
        return [n.split(":", 1)[1] for n in self.names if n.startswith(kinds)]

    def said(self, page, path, body):
        with self.lock:
            entry = self.waiting.get(page)
        if entry is None:
            return
        if path == "/done":
            entry["done"] = json.loads(body)
            entry["event"].set()
        else:
            entry["so_far"] = body

    def page(self, run, log, timeout, env=None, profile=None):
        """Runs export `run` in a new Chrome; returns (exit code, the page's report)."""
        with self.lock:
            number = len(self.waiting)
            own = profile or (self.idle.pop() if self.idle else os.path.join(self.profiles, str(number)))
            entry = self.waiting[str(number)] = {"event": threading.Event(), "done": None, "so_far": ""}
        query = {"id": number, "run": run, "RUBBLE_GPU": self.gpu, **(env or {})}
        url = f"http://127.0.0.1:{self.server.server_port}/?{urllib.parse.urlencode(query)}"
        with open(log + ".chrome", "w") as err:
            with self.lock:
                if self.closed:
                    return "stopped", None
                chrome = subprocess.Popen([self.chrome, *flags(self.gpu), f"--user-data-dir={own}", url], stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
                self.running.add(chrome)
            end, code = time.time() + timeout, None
            while not entry["event"].wait(0.2):
                if chrome.poll() is not None:
                    code = f"Chrome exited ({chrome.returncode})"
                    break
                if time.time() > end:
                    code = "timeout"
                    break
            # (Closing it by itself lets it write its cache of compiled kernels.)
            chrome.terminate()
            try:
                chrome.wait(10)
            except subprocess.TimeoutExpired:
                pass
            self.kill(chrome)
        if profile is None:
            with self.lock:
                self.idle.append(own)
        done = entry["done"]
        if code is None:
            code = 0 if done["ok"] else 1
        with open(log, "w") as f:
            if done:
                f.write("\n".join([*done["lines"], *done["errors"]]) + "\n")
                f.write(f"adapter: {json.dumps(done['adapter'])}; {done['pipelines']} pipelines\n")
            else:
                f.write(entry["so_far"] + "\n")
        return code, done

    def run(self, test, log, timeout):
        return self.page(f"test:{test}", log, timeout)[0]

    def device(self, out):
        """The device pages get, opened as every test opens it. Anything but what was asked
        for ends the run here."""
        log = os.path.join(out, "device.txt")
        code = self.page("device", log, 60)[0]
        text = open(log).read().strip()
        if code or "rubble: running on" not in text:
            raise SystemExit(f"STOPPED, no test was run: Chrome did not give the device that was asked for (RUBBLE_GPU={self.gpu}, {self.chrome}) [{code}]\n{text}\nChrome's own log: {log}.chrome")
        return text

    def kill(self, chrome):
        """Ends what is left of a Chrome: its GPU process outlives it for a while otherwise."""
        try:
            os.killpg(chrome.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:  # macOS's answer when all that is left of the group has ended
            if chrome.poll() is None:
                chrome.kill()
        try:
            chrome.wait(30)
        except subprocess.TimeoutExpired:  # stuck in the GPU's driver: nothing ends it
            print(f"runner: Chrome {chrome.pid} outlived a kill", flush=True)
        self.running.discard(chrome)

    def close(self):
        """Leaves no Chrome behind, however the run ended."""
        with self.lock:
            self.closed = True
        self.server.shutdown()
        for chrome in list(self.running):
            self.kill(chrome)
        # (Its last processes can still be writing.)
        for _ in range(10):
            shutil.rmtree(self.profiles, ignore_errors=True)
            if not os.path.exists(self.profiles):
                break
            time.sleep(0.2)


def tool():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", choices=["gpu", "nvidia", "software"], default="gpu")
    ap.add_argument("--files", default=".")
    ap.add_argument("--profile", help="a Chrome profile to keep (its compiled kernels)")
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("build")
    ap.add_argument("tool")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    host = Chrome(a.build, a.gpu, a.files)
    atexit.register(host.close)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    if f"tool:{a.tool}" not in host.names:
        sys.exit(f"{a.build} has no tool {a.tool}; it has {', '.join(n[5:] for n in host.names if n.startswith('tool:'))}")
    log = os.path.join(host.profiles, "log")
    code, _ = host.page(f"tool:{a.tool}", log, a.timeout, {"args": json.dumps(a.args)}, a.profile and os.path.abspath(a.profile))
    sys.stdout.write(open(log).read())
    if code:
        sys.exit(f"{a.tool} in Chrome: failed [{code}]")


if __name__ == "__main__":
    tool()
