"""Audit every half-millisecond work increment independently of the release grade."""
from math import isclose, isfinite

from contracts import require


def audit(runs):
    panes = ("glass_windshield_c", "glass_door_front_l", "glass_door_front_r")
    expected = {(p, v, n) for p in panes for v, n in ((50, True), (100, True), (100, False))}
    failures = []
    for r in runs:
        key = r["pane"], r["kmh"], r["normal"]
        require(type(r["normal"]) is bool and key in expected, "unknown or repeated shot")
        expected.remove(key)
        work = [f["work"] for f in r["frames"]]
        require(len(work) == 181 and work[0] == 0 and
                all(type(w) in (float, int) and isfinite(w) for w in work), "invalid work history")
        # The 5 kg primary projectile sets the budget. Its launch velocity
        # was rounded to f32. Never use the reported loss as a denominator.
        incident = .5 * 5 * (r["kmh"] / 3.6)**2
        require(isclose(r["incident"], incident, rel_tol=2e-7), "wrong launch energy")
        gain = max(0, max(b - a for a, b in zip(work, work[1:])))
        require(work[-1] == r["work"] and isclose(gain, r["gain"], abs_tol=1e-12),
                "inconsistent contact ledger")
        passed = gain <= .0001 and work[-1] >= -.05 * r["incident"]
        require(r["energy_ok"] is passed, "incorrect energy verdict")
        if not passed:
            failures.append(key)
    require(not expected, "missing strike")
    return failures
