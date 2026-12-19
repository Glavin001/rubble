"""Independent audit of step work and the individual rigid projections in V8."""
import json
import math
from pathlib import Path

from crossing import audit_surfaces


def check_projection(group, profiles):
    """Recompute both cumulative works separately from absolute velocities."""
    seen, changes = set(), []
    for body, node, mass, velocities in group["members"]:
        if (type(body) is not int or type(node) is not int or not 0 <= body < len(profiles)
                or not 0 <= node < len(profiles[body]["nodes"]) or (body, node) in seen
                or not math.isfinite(mass) or mass <= 0 or len(velocities) != 4
                or any(len(v) != 3 or not all(map(math.isfinite, v)) for v in velocities)):
            raise ValueError("invalid projection member")
        seen.add((body, node))
        pre, free, before, after = velocities

        def work(v):
            return .5 * mass * math.fsum((x-b)*(a+x) for a,b,x in zip(pre, free, v))

        changes.append(work(after) - work(before))
    if (not seen or not math.isfinite(group["work"])
            or not math.isclose(group["work"], math.fsum(changes), rel_tol=1e-10, abs_tol=1e-8)):
        raise ValueError("inconsistent rigid projection work")


def audit_contact(frames):
    if [r["step"] for r in frames] != list(range(1, 37)):
        raise ValueError("expected all 36 post-drift samples")
    incident = frames[0]["incident"]
    previous = 0.
    peak = 0.
    for r in frames:
        audit_surfaces(r, verify_markers=True)
        trace = r["contact"]
        if not (0 < incident < math.inf and r["incident"] == incident
                and all(map(math.isfinite, [r["work"], r["jump_mm"], trace["rows"], trace["zones"]]))):
            raise ValueError("invalid contact measurement")
        cars = [{"nodes": nodes} for nodes in r["xyz"]]
        for group in trace["groups"]:
            check_projection(group, cars)
            if len(group["points"]) != len(group["members"]) or any(
                    len(p) != 3 or not all(map(math.isfinite, p)) for p in group["points"]):
                raise ValueError("missing projection positions")
        # Zone totals may also include normal-only fallback. Attribute only
        # recorded rigid increments to locking. Check the independent ledger
        # at the same 0.01 J resolution as the Rust ledger comparison.
        delta = r["work"] - previous
        if abs(delta - trace["rows"] - trace["zones"]) >= .01:
            raise ValueError(f"unbalanced contact ledger at step {r['step']}")
        peak = max(peak, delta)
        previous = r["work"]
    return (not any(r["hits"] for r in frames) and peak <= 1.e-4 and previous >= -.05 * incident
            and any(r["retired"] > 0 for r in frames) and max(r["jump_mm"] for r in frames) < .001)


def render_contact(folder):
    frames = [json.loads(line) for line in (folder / "bound.jsonl").read_text().splitlines()]
    ok = audit_contact(frames)
    template = Path(__file__).resolve().parents[1] / "physics-lab" / "contact_work.html"
    (folder / "index.html").write_text(template.read_text().replace(
        "/*frames*/", json.dumps(frames, allow_nan=False, separators=(",", ":"))))
    print("Rigid projection work", math.fsum(g["work"] for r in frames for g in r["contact"]["groups"]),
          "J of", frames[-1]["work"], "J total contact work", folder / "index.html")
    return ok
