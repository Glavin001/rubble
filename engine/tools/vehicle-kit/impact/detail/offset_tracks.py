"""NHTSA 7371 hood comparison. Coordinates are relative to each half-frame.
The displayed section is a projected width, never a crash-depth estimate.
Only hand keys can raise a review flag. Movie time is in milliseconds.
"""
import json
import math
import runpy
from pathlib import Path
import subprocess

CAMS = ("009", "004", "010")


def reference(view, ms):
    times = sorted(map(int, view["keys"]))
    if ms < times[0] or ms > times[-1]:
        return None
    lo = max(t for t in times if t <= ms)
    hi = min(t for t in times if t >= ms)
    u = (ms-lo)/(hi-lo) if hi > lo else 0
    a, b = (view["keys"][str(t)] for t in (lo, hi))
    if len(a) != len(b):
        raise ValueError("Trace topology changed")
    return dict(key=hi == lo, pts=[
        [round((offset+x*(1-u)+y*u)/size, 6)
         for x, y, offset, size in zip(p, q, view["origin"], view["size"])] for p, q in zip(a, b)])


def span(poly, y):
    cuts = [x0+(x1-x0)*(y-y0)/(y1-y0)
            for (x0, y0), (x1, y1) in zip(poly, poly[1:]+poly[:1])
            if min(y0, y1) <= y < max(y0, y1)]
    return [min(cuts), max(cuts)] if len(cuts) > 1 else None


def segment(bounds, y):
    if not bounds or not 0 <= bounds[0] < bounds[1] <= 1 or not 0 <= y <= 1:
        return None
    return [[round(x, 6), round(y, 6)] for x in bounds]


def sections(frame, ref, rgb, car=1):
    """Scan at mid-distance in image Y from centre cowl to near rear corner.
    Both cars engage on hd0l, opposite edges in image space.
    Survey paint is red on the striker (0) and blue on the target (1).
    Return the full GPU envelope and live face envelope independently.
    """
    v = frame["views"]["009"]
    y = (v["tape"][0][1] + v["nodes"][0][1])/2
    skin = span(v["outline"], y)
    faces = [span([v["nodes"][i] for i in face], y) for face in frame["triangles"]]
    xs = [x for cut in faces if cut for x in cut]
    live = [min(xs), max(xs)] if xs else None
    paint = []
    if y < 1 and segment(skin, y):
        for x in range(math.ceil(1152*skin[0]), math.ceil(1152*skin[1])):
            j = 3*(1152*int(y*768)+x)
            r, g, b = rgb[j:j+3]
            primary, other = (r, b) if car == 0 else (b, r)
            if primary-other > 18 and primary-g > 5:
                paint.append(x)
    visible = [paint[0]/1152, (paint[-1]+1)/1152] if len(paint) >= 5 else None
    real = None
    if ref:
        points = ref["pts"]
        row = (points[6][1]+points[8][1])/2
        real = segment(span(points, row), row)
    return dict(real=real, skin=segment(skin, y), visible=segment(visible, y), live=segment(live, y))


def length(line):
    return line and 1152*(line[1][0]-line[0][0])


def measure(frames, matched, brake_ms):
    baseline = next(f["section"] for f in frames if f["ms"] == 0)
    if not all(length(line) for line in baseline.values()) or length(baseline["real"]) <= 10:
        raise ValueError("Missing pre-crush section")
    streak, flagged, direction = [], [], 0
    for frame in frames:
        frame["keyGap"] = None
        lines = frame["section"]
        frame["percent"] = {k: round(100*length(line)/length(baseline[k]), 1) if line else None
                            for k, line in lines.items()}
        if not matched or not frame["views"]["009"]["ref"] or not frame["views"]["009"]["ref"]["key"]:
            continue
        # Review heuristic, not a statistical interval or a validation bar.
        # Shift both manual endpoints by 5 px in the adverse direction,
        # at both baseline and current. Do not score interpolated samples.
        score = frame["percent"]
        delta = (score["visible"] or 0) - (score["real"] or 0)
        sign = 1 if delta > 0 else -1
        if sign != direction:
            streak.clear()
        direction = sign
        if (not (0 < frame["ms"] < brake_ms and score["visible"] and score["real"])
                or abs(delta) < 20
                or sign*(score["visible"] - 100*(length(lines["real"])+sign*10)
                         / (length(baseline["real"])-sign*10)) <= 0):
            streak.clear()
            continue
        # Keep isolated evidence even when another checkpoint breaks
        # the run. It has passed the same tracing uncertainty test.
        frame["keyGap"] = round(delta, 1)
        streak.append(frame["ms"])
        if len(streak) >= 3:
            flagged.extend(t for t in streak if t not in flagged)
    return flagged


def build(path, film, movie, speed, target, car=1):
    role = {0: "striker", 1: "target"}[car]
    traces = json.loads(Path(__file__).with_name(f"7371-{role}.json").read_text())
    track = json.loads(path.read_text())
    if (track.get("car", 1) != car or any(track[k] != film[k] for k in ("zero", "rigDigest", "nodesHash", "cameras"))
            or len(track["frames"]) != film["count"] or any(
                film["movies"][cam][k] != traces[cam][k] for cam in CAMS for k in ("zero", "source"))):
        raise ValueError("Mismatched hood, movie or reference")
    frames = track["frames"]
    cmd = ["ffmpeg", "-v", "error", "-i", str(movie), "-vf", "crop=1152:768:1152:0",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as pipe:
        for i, f in enumerate(frames):
            if f["ms"] != i-20 or f["step"] != film["zero"]+2*f["ms"]:
                raise ValueError("Track is not on the movie clock")
            for cam in CAMS:
                f["views"][cam]["ref"] = reference(traces[cam], f["ms"])
            side = f["views"]["004"]
            side["crest"] = {
                "skin": min(side["outline"], key=lambda p: p[1]),
                "real": min(side["ref"]["pts"], key=lambda p: p[1]) if side["ref"] else None,
            }
            rgb = pipe.stdout.read(1152*768*3)
            if len(rgb) != 1152*768*3:
                raise ValueError("Incomplete RGB frame")
            f["section"] = sections(f, f["views"]["009"]["ref"], rgb, car)
        if pipe.stdout.read(1) or pipe.wait():
            raise ValueError("Expected one hood pose per video frame")
    flags = measure(frames, speed == 115, 550-film["zero"]/2)
    if film.get('clock') == 'opposed-5Ns':
        trace = runpy.run_path(str(Path(__file__).with_name('offset_hood.py')))['image_trace']
        shots = [dict(ms=f["ms"],tracks={car:f}) for f in frames]
        for f, points in zip(frames, trace(shots,car), strict=True):
            f['fixed'] = points
    track.update(car=car, role=role, approachKmh=film.get("approachKmh"), source=traces, movies=film["movies"], speed=speed, flags=flags,
                 metric="Projected horizontal span halfway from centre cowl to near rear hood corner in image Y. Each span is a percentage of its value at first contact. Includes perspective and occlusion.",
                 rule="115 only. Three successive hand keys before braking, visible simulation at least 20 percentage points different in the same direction after normalization, still longer with manual endpoints perturbed by 5 pixels each.")
    target.write_text(json.dumps(track, separators=(",", ":"), allow_nan=False))
    target.with_name(target.stem+"-review.md").write_text(review(track))
    return flags

def review(track):
    """A reproducible, local issue record. No automatic solver diagnosis."""
    if track["speed"] != 115:
        return "Control only. No speed-matched assessment.\n"
    role = track["role"]
    stem = "striker" if role == "striker" else "hood"
    flags = track["flags"]
    status = "Open discrepancy" if flags else "No persistent discrepancy flagged"
    rows = []
    for f in track["frames"]:
        ref = f["views"]["009"]["ref"]
        if not ref or not ref["key"]:
            continue
        values = [f["percent"][k] for k in ("real", "visible", "skin", "live")]
        cells = " | ".join("—" if v is None else f"{v:.1f}%" for v in values)
        rows.append(f'| {f["ms"]:+} | {cells} | {"Review" if f["ms"] in flags else ""} |')
    approach = (f" Measured approach was {track['approachKmh']:.2f} km/h."
                if track.get('approachKmh') else "")
    return f"""# NHTSA 7371 · {role} hood · {status}

**Scope** — 15° offset, {track["source"]["subject"]}.
Compare the 112.7 km/h reference with the generated midsize at the 115 km/h setting.{approach}
The expected behavior is a comparable progression of the struck corner's fold
when the initial geometry and loading are comparable.

**Reproduce** — Open the offset study, select 115 km/h and Overhead.
Enable the {role} hood, compare impact with +94 ms, then enable Collision faces.
Use Side to check the fold and Contact close-up for early engagement.

{track["metric"]}

| ms | Film | Visible paint | GPU envelope | Live faces | Action |
|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

**Review rule** — {track["rule"]}

**Investigate** — Check camera registration, yaw, overlap, vehicle dimensions
and which corner engages first. Check the hand trace against the second view.
Look for occlusion and detached parts before interpreting apparent shortening.
Compare hood node travel relative to the cowl, hinges and latch, then the rail
loads and contact timing. A disagreement between skin and faces warrants a
binding check. A shared mismatch warrants checking the input and structural
response. This screen alone cannot measure 3D crush or assign a solver fault.

**Recheck** — Regenerate the same three views and contact history after changes.
Resolve by demonstrating the cause or reducing the discrepancy with matched
loading and corroborating evidence. Keep the 50 km/h control independent.

Solver zero step {track["zero"]} · reference zero index {track["movies"]["009"]["zero"]}

Rig `{track["rigDigest"]}`

Recording `{track["nodesHash"]}`

Paired C009 `{track["movies"]["009"]["hash"]}`

See {stem}.json for the per-frame tracks, film hashes and reference keys.
"""


def motion_review(motion):
    """Compare pre-brake milestones with an adverse camera-scale perturbation."""
    lines = [
        "# NHTSA 7371 · Target roof motion at the 115 km/h setting", "",
        "A strikes B. Positive lead means B reaches that distance earlier in Rubble.",
        "Only thresholds reached in both pictures before scripted braking are compared.", "",
        "| B travel | Film | Rubble | Lead | Lead with adverse scale |",
        "|---:|---:|---:|---:|---:|",
    ]
    brake = 550-motion["zero"]/2
    for cm in (5, 10, 25, 50, 100):
        def crossing(key, factor):
            data = motion[key]
            samples = data["cars"][1]
            width = round(data["pxPerM"]*factor*cm/100, 8)
            return next((p["ms"] for p in samples if p and 0 <= p["ms"] < brake
                         and round(p["x"]-samples[20]["x"], 8) >= width), None)

        film, sim = (motion[k]["targetCm"][str(cm)] for k in ("real", "sim"))
        if film is None or sim is None or max(film, sim) >= brake:
            continue
        low, high = (0.9, 1.1) if film >= sim else (1.1, 0.9)
        a, b = crossing("real", low), crossing("sim", high)
        lead = "—" if a is None or b is None else f"{a-b:+} ms"
        lines.append(f"| {cm} cm | {film} ms | {sim} ms | {film-sim:+} ms | {lead} |")
    lines.extend(["", motion["method"], "",
                  "The sensitivity column perturbs the cameras’ pixels per metre by 10% in opposite "
                  "directions to reduce each difference. This is an illustrative stress test. "
                  "Timing uncertainty, perspective, yaw, pitch and marker placement remain.", "",
                  "Check the approach geometry, time origin, mass ratio and first load paths before "
                  "attributing motion to a particular contact or material model. Look at both hoods, "
                  "the node mass average and the energy ledger. Roof displacement alone cannot "
                  "establish dissipation. See motion.json for the measured tracks and source hashes.", ""])
    return "\n".join(lines)
