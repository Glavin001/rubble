"""The visual mesh's triangle budget across its meshes (blender_fe_visual.py step 9): a
water fill by weight, paint evened by its measured surface error, and the next attempt's
targets from a model of each mesh's closed total."""

import numpy as np

import blender_fe_visual_check as vc

# paint's surface error the budget aims for (p99, m): the single-sheet meshes' doors
PAINT_P99 = 0.0008


def even_paint(meshes, want, dg):
    """Paint meshes' weights moved towards one surface error: each scaled by its outer face's
    p99 distance to the FE surface over the paint's area-weighted mean (decimation error
    goes as 1 / triangles), at most 3x a step and 4x in all either way."""
    paint = [(k, m) for k, m in enumerate(meshes) if m["look"] == "paint" and m["solid"]["outer_triangles"]]
    if len(paint) < 2:
        return
    err = {k: vc.p99_quick(m["obj"], m["fe_obj"], dg, m["solid"]["outer_triangles"]) for k, m in paint}
    # towards PAINT_P99 when the paint is all finer than that: the rest goes to the other looks
    ref = max(sum(err[k] * m["area"] for k, m in paint) / sum(m["area"] for _, m in paint), PAINT_P99)
    for k, m in paint:
        f = float(np.clip(err[k] / max(ref, 1e-6), 1 / 3, 3))
        g = float(np.clip(m.get("err_w", 1.0) * f, 0.25, 4.0))
        want[k] *= g / m.get("err_w", 1.0)
        m["err_w"] = g


def refill(want, cap, target, meshes, objs, budget):
    """Outer targets for the next attempt: each mesh's total modelled from this attempt as
    a x outer (its outer and inner faces) + rim x sqrt(outer / outer now) (a border shrinks
    as the square root of the faces), the water-fill total found by bisection so the sum
    comes to 97 % of the budget."""
    model, eff = {}, {}
    for k, m in enumerate(meshes):
        s = m["solid"]
        o = max(s["outer_triangles"], 1)
        # a look's weight buys drawn triangles, closing included: a mesh that costs more to
        # close gets fewer outer triangles for the same weight; paint buys outer triangles
        eff[k] = want[k] if m["look"] == "paint" else want[k] * o / max(len(objs[k].data.polygons), o)
        e = o / max(target[k], 1)
        model[k] = (e * (o + s["inner_triangles"]) / o, s["wall_triangles"], o / e,
                    len(objs[k].data.polygons) - o - s["inner_triangles"] - s["wall_triangles"])

    def cost(T):
        fill = water_fill(eff, cap, T)
        tot = 0.0
        for k, (a, rim, o, rest) in model.items():
            tot += a * fill[k] + rim * np.sqrt(fill[k] / o) + rest
        return tot, fill

    lo, hi = 0.0, float(sum(cap.values()))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if cost(mid)[0] > 0.97 * budget:
            hi = mid
        else:
            lo = mid
    return cost(lo)[1]


def water_fill(want, cap, total):
    """Split `total` in proportion to `want`, no mesh above its `cap`; at least 24 each."""
    out = {k: 0 for k in want}
    free = dict(want)
    left = total
    while free and left > 0:
        s = sum(free.values()) or 1.0
        done = []
        for k, w in free.items():
            share = left * w / s
            if share >= cap[k]:
                out[k] = cap[k]
                done.append(k)
        if not done:
            for k, w in free.items():
                out[k] = left * w / s
            break
        for k in done:
            free.pop(k)
        left = total - sum(out.values())
    return {k: int(min(cap[k], max(24, round(v)))) for k, v in out.items()}
