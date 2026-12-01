#!/usr/bin/env python3
"""Render the performance progress chart from progress.json.

    python3 engine/tools/perf-progress/render.py [OUT_DIR]

Writes OUT_DIR/progress.html and progress.png (default: out/perf-progress at the repo
root). Add a milestone to progress.json after each measured change (Chrome peak gate
numbers: tools/webgpu-profile/peak-gate.sh) and move ledger rows between running, kept,
parked and closed; then re-run this and send the PNG to the owner.
"""
import json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
out = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(REPO, "out", "perf-progress")
os.makedirs(out, exist_ok=True)
data = json.load(open(os.path.join(HERE, "progress.json")))
page = open(os.path.join(HERE, "template.html")).read().replace("/*DATA*/null", json.dumps(data))
path = os.path.join(out, "progress.html")
open(path, "w").write(page)
chrome = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                           shutil.which("google-chrome") or "", shutil.which("chromium") or "") if c and os.path.exists(c)), None)
if chrome:
    per_chart = 70 + len(data["scenarios"]) * (14 * len(data["milestones"]) + 16)
    # A ledger row is as tall as its longest wrapped cell (columns hold about 44, 30 and
    # 80 characters a line at this width; 16 px a line, 12 px of padding).
    def row_px(r):
        lines = max(-(-len(r[0]) // 44), -(-len(r[2]) // 30), -(-len(r[3]) // 80), 1)
        return 12 + 16 * lines
    h = 680 + 2 * per_chart + sum(row_px(r) for r in data["ledger"])
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size=980,{h}", "--virtual-time-budget=5000",
                    f"--screenshot={os.path.join(out, 'progress.png')}", "file://" + path],
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
print("wrote", path, "and progress.png" if chrome else "(no Chrome found: open the html)")
