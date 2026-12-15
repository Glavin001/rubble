"""Embed a sampled mirror study if the optional post diagnostic was run."""
import json
import hashlib
import base64
from pathlib import Path


def view_digest(folder):
    """Bind projected points to the exact side cameras and source images."""
    h = hashlib.sha256()
    for frame in range(1, 49):
        for ext in ("json", "jpg"):
            path = folder / f"side{frame:02d}.{ext}"
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def mirror_section(work, scenes, continuous):
    filename = work / "mirrors.json"
    if not filename.exists():
        return ""
    data = json.loads(filename.read_text())
    studies = {}
    for scene in scenes:
        if scene not in data:
            continue
        item = data[scene]
        digest = hashlib.sha256((continuous / (scene + ".nodes.json")).read_bytes()).hexdigest()
        if digest != item.get("pose_sha256") or view_digest(work / scene / "collectcc") != item.get("view_sha256"):
            raise ValueError(f"{scene} mirror poses or views are stale. Rerun mirror.py.")
        frames = item["frames"]
        hits = [i for i, f in enumerate(frames) if f["count"]]
        peak = max(hits, key=lambda i: frames[i]["inside_mm"]) if hits else len(frames) // 2
        # Approach and departure are clear poses immediately outside the event.
        before = max(0, (hits[0] if hits else peak)-1)
        after = min(len(frames)-1, (hits[-1] if hits else peak)+1)
        shots = []
        for i in [before, peak, after]:
            jpg = work / scene / "collectcc" / f"side{i+1:02d}.jpg"
            shots.append(dict(frames[i], jpg="data:image/jpeg;base64," +
                              base64.b64encode(jpg.read_bytes()).decode()))
        studies[scene] = dict(shots=shots, vertices=item["vertices"],
                              times=[frames[i]["ms"] for i in hits], speed=int(scene[6:]))
    template = Path(__file__).with_name("mirror.html").read_text()
    return template.replace("MIRROR_DATA", json.dumps(studies, allow_nan=False).replace("<", r"\u003c"))
