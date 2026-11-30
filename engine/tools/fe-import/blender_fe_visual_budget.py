"""The visual mesh's triangle budget across its meshes (blender_fe_visual.py step 9): a
water fill by weight, every mesh evened by its measured surface error against its look's
tolerance, and the next attempt's targets from a model of each mesh's closed total."""

import numpy as np

import blender_fe_visual_check as vc


def even_error(meshes, want, dg, look_p99):
    """Meshes' weights moved towards one surface error relative to their look's tolerance
    (`look_p99`, m), in three pools: the paint, the cabin (interior, soft) and the other
    looks, each among itself (the look weights set what each pool gets; this moves it within
    the pool, so the cabin's trim is not starved by sheet metal far past its tolerance).
    Each mesh is scaled by its outer face's p99 distance to the FE surface over its tolerance,
    against the pool's budget-weighted mean of that ratio (so the pool keeps its total), or 1
    when the whole pool is within tolerance (the rest goes to the other pool); at most 3x up
    and 0.75x down a step, 8x in all either way (decimation error goes as 1 / triangles,
    until a soup's error jumps where collapse runs out of surface to take). A trim panel
    decimated past what its shape needs folds into shards with a p99 of centimetres (the
    Camry's door cards: 17 mm at 1,100 triangles, 1.2 mm at 2,500): this gives it the
    triangles its shape needs from looks finer than they need to be."""
    # not a remeshed or clustered mesh: its error is the voxel's or the grid's, and more
    # triangles there only grow the remesh (the Taurus's seat foam swung 46 k -> 279 k)
    live = [(k, m) for k, m in enumerate(meshes) if m["solid"]["outer_triangles"]
            and m.get("remeshed_mm") is None and m.get("clustered_mm") is None]
    ratio = {k: vc.p99_quick(m["obj"], m["fe_obj"], dg, m["solid"]["outer_triangles"]) / look_p99[m["look"]]
             for k, m in live}
    pool_of = lambda lk: 0 if lk == "paint" else 1 if lk in ("interior", "interior_soft") else 2
    for pool in (0, 1, 2):
        mine = [(k, m) for k, m in live if pool_of(m["look"]) == pool]
        if len(mine) < 2:
            continue
        ref = max(sum(ratio[k] * want[k] for k, _ in mine) / sum(want[k] for k, _ in mine), 1.0)
        for k, m in mine:
            # down gently: below what its shape needs a soup's error jumps (collapse folds it)
            f = float(np.clip(ratio[k] / ref, 0.75, 3))
            g = float(np.clip(m.get("err_w", 1.0) * f, 1 / 8, 8.0))
            want[k] *= g / m.get("err_w", 1.0)
            m["err_w"] = g


def refill(want, cap, target, meshes, objs, budget):
    """Outer targets for the next attempt: each mesh's total modelled from this attempt as
    a x outer (its outer and inner faces) + rim x sqrt(outer / outer now) (a border shrinks
    as the square root of the faces), the water-fill total found by bisection so the sum
    comes to 97 % of the budget; no mesh under its floor (`m["floor"]`)."""
    model, eff = {}, {}
    floor = {k: m.get("floor", 24) for k, m in enumerate(meshes)}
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
        fill = water_fill(eff, cap, T, floor)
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


def water_fill(want, cap, total, floor=None):
    """Split `total` in proportion to `want`, no mesh above its `cap`; at least its `floor`
    (24 when none) each."""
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
    floor = floor or {}
    return {k: int(min(cap[k], max(floor.get(k, 24), 24, round(v)))) for k, v in out.items()}
