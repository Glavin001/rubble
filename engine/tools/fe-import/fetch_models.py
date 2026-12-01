#!/usr/bin/env python3
"""Fetch the public finite-element vehicle models listed in `models.json` into a local folder.

    fetch_models.py ROOT [ID ...] [--list] [--jobs 4]

ROOT is outside the repository's tracked files (`inspiration/fe-models`, gitignored): the
models are local only, never committed or shared, and no test or build reads them. Each
model gets `ROOT/<id>/dl/<archive>` (as served), `ROOT/<id>/model/` (the archive extracted)
and `ROOT/<id>/SOURCE.md` (URL, date, bytes, SHA-256 of each archive, and the extracted
files with their sizes).

`--list`: ask each URL for its size only (HEAD) and print the table; nothing is downloaded.
Resumable: an archive already here at the served size is kept; a download is written beside
its name (`.part`) and renamed when whole. A URL that fails is reported and the run goes on.
A model with no direct URL (`folder`: a listing to resolve by hand) or marked `have` is
skipped and said so. Standard library only; run with `python3 -I`.
"""
import argparse
import concurrent.futures as cf
import datetime
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile

AGENT = "fe-model-fetch/1.0"
HERE = os.path.dirname(os.path.abspath(__file__))


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length") or 0)


def name_of(url):
    return urllib.parse.unquote(os.path.basename(urllib.parse.urlparse(url).path))


def download(url, path):
    try:
        size = head(url)
    except Exception as e:  # noqa: BLE001 (reported per file; the run goes on)
        return f"failed: {e}"
    if os.path.exists(path) and size and os.path.getsize(path) == size:
        return "kept"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if size and os.path.getsize(part) != size:
            return f"size {os.path.getsize(part)} != served {size}"
        os.replace(part, path)
        return "fetched"
    except Exception as e:  # noqa: BLE001
        return f"failed: {e}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def inside(root, name):
    """`name` joined under `root`, refusing a path that leaves it."""
    p = os.path.realpath(os.path.join(root, name))
    if not (p + os.sep).startswith(os.path.realpath(root) + os.sep):
        raise ValueError(f"archive member leaves its folder: {name}")
    return p


def extract(archive, out):
    """Extract into `out` (fresh). Members are data: paths are checked, links are skipped."""
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    low = archive.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                if m.is_dir():
                    continue
                p = inside(out, m.filename)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with z.open(m) as src, open(p, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    elif low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            for m in t:
                if not m.isfile():
                    continue
                p = inside(out, m.name)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with t.extractfile(m) as src, open(p, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    elif low.endswith(".gz"):
        with gzip.open(archive, "rb") as src, open(os.path.join(out, os.path.basename(archive)[:-3]), "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    else:
        shutil.copy(archive, out)


def source_md(m, mdir, rows):
    files = []
    for d, _, fs in os.walk(os.path.join(mdir, "model")):
        for f in fs:
            p = os.path.join(d, f)
            files.append((os.path.relpath(p, mdir), os.path.getsize(p)))
    files.sort()
    lines = [
        f"# {m['vehicle']} ({m['by']}): source record",
        "",
        "Local only. This folder is gitignored and is never committed or shared.",
        f"Fetched {datetime.date.today().isoformat()} by `engine/tools/fe-import/fetch_models.py` (client `{AGENT}`), no account.",
        f"Listed on: {'https://www.nhtsa.gov/crash-simulation-vehicle-models' if m['page'] == 'nhtsa' else 'https://www.ccsa.gmu.edu/models/'}",
        "",
        "| Archive | URL | Bytes | SHA-256 |",
        "|---|---|---|---|",
    ]
    lines += [f"| dl/{n} | {u} | {b:,} | {h} |" for n, u, b, h in rows]
    lines += ["", f"## Extracted ({len(files)} files, {sum(b for _, b in files):,} bytes)", "", "| File | Bytes |", "|---|---|"]
    lines += [f"| {f} | {b:,} |" for f, b in files[:400]]
    if len(files) > 400:
        lines.append(f"| ... {len(files) - 400} more | |")
    open(os.path.join(mdir, "SOURCE.md"), "w").write("\n".join(lines) + "\n")


def fetch(root, m):
    mdir = os.path.join(root, m["id"])
    rows, notes = [], []
    for u in m["urls"]:
        path = os.path.join(mdir, "dl", name_of(u))
        res = download(u, path)
        notes.append(f"{name_of(u)}: {res}")
        if res in ("kept", "fetched"):
            rows.append((name_of(u), u, os.path.getsize(path), sha256(path)))
    if rows and len(rows) == len(m["urls"]):
        out = os.path.join(mdir, "model")
        if any(n.endswith("fetched") for n in notes) or not os.path.isdir(out):
            tmp = out + ".new"
            if os.path.isdir(tmp):
                shutil.rmtree(tmp)
            for n, _, _, _ in rows:
                sub = tmp if len(rows) == 1 else os.path.join(tmp, os.path.splitext(n)[0])
                extract(os.path.join(mdir, "dl", n), sub)
            if os.path.isdir(out):
                shutil.rmtree(out)
            os.replace(tmp, out)
        source_md(m, mdir, rows)
    return m["id"], notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    models = json.load(open(os.path.join(HERE, "models.json")))["models"]
    if a.ids:
        models = [m for m in models if m["id"] in a.ids]
    todo = []
    for m in models:
        if m.get("have"):
            print(f"{m['id']}: already here ({m['have']})")
        elif m.get("refused"):
            print(f"{m['id']}: not fetched: {m['refused']}")
        elif not m["urls"]:
            print(f"{m['id']}: no direct URL, resolve by hand: {m.get('folder', '')}")
        elif a.list:
            for u in m["urls"]:
                try:
                    print(f"{m['id']}: {head(u) / 1e6:9.1f} MB  {u}")
                except Exception as e:  # noqa: BLE001
                    print(f"{m['id']}: FAILED {e}  {u}")
        else:
            todo.append(m)
    bad = 0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for mid, notes in ex.map(lambda m: fetch(a.root, m), todo):
            print(f"{mid}: " + "; ".join(notes), flush=True)
            bad += sum(1 for n in notes if not n.endswith(("kept", "fetched")))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
