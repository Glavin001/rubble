#!/usr/bin/env python3
"""A vehicle's part graph: the components its unbreakable holding beams join, and the
break units (a break group, or a lone breakable beam) between them.

    python3 part_graph.py FILE.json      # from `ghost_triangles <mod> --json FILE`
"""
import json
import sys
from collections import Counter, defaultdict


def main():
    d = json.load(open(sys.argv[1]))
    parts, beams = d["parts"], d["beams"]
    n = len(parts)
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b, h, brk, g, k, lb in beams:
        if h and not brk:
            par[f(a)] = f(b)
    comps = defaultdict(list)
    for i in range(n):
        comps[f(i)].append(i)
    print("components", len(comps), "largest", sorted((len(v) for v in comps.values()), reverse=True)[:15])

    def cname(r):
        c = Counter(parts[i] for i in comps[r])
        return "+".join(p.replace("sedan_", "") for p, _ in c.most_common(3)) + f"[{len(comps[r])}]"

    units = defaultdict(set)
    for j, (a, b, h, brk, g, k, lb) in enumerate(beams):
        if h and brk:
            key = ("g", abs(g)) if g else ("b", j)
            units[key].add(f(a))
            units[key].add(f(b))
    cross = [(u, s) for u, s in units.items() if len(s) > 1]
    print("units", len(units), "joining two or more components", len(cross))
    adj = defaultdict(Counter)
    for u, s in cross:
        s = sorted(s)
        for x in s:
            for y in s:
                if x < y:
                    adj[(x, y)][u[0]] += 1
    for (x, y), c in sorted(adj.items(), key=lambda kv: -sum(kv[1].values())):
        print(cname(x), "<->", cname(y), dict(c))


if __name__ == "__main__":
    main()
