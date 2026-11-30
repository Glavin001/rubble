"""Momentum and energy along the strike from stress_bench's STRESS_BENCH_TRACE lines (one
file of stderr per option and scene): the shot's and the dynamic pieces' momentum along the
path, what the static bodies took (the frame's change of the two: nothing else acts along a
level path; negative = taken), and the shot's and pieces' translational kinetic energy.

    python3 -I balance.py TRACE.err [...]
"""
import json
import sys

for path in sys.argv[1:]:
    rows = []
    for line in open(path):
        if line.startswith('{"trace"'):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if not rows:
        print(f"{path}: no trace lines")
        continue
    name = path.rsplit("/", 1)[-1].removeprefix("trace_").removesuffix(".err")
    taken = sum(r["static_impulse"] for r in rows[1:])
    # The strike's frame: the first with a broken bond (else the first after the start).
    si = next((i for i, r in enumerate(rows) if r["broken"] > 0), 1)
    strike = rows[si]
    gains = [(r["static_impulse"], r["trace"]) for r in rows[1:]]
    worst_gain = max(gains, default=(0.0, 0))
    ke = [r.get("ke", float("nan")) for r in rows]
    ke_rise = max((ke[i] - ke[i - 1] for i in range(si + 1, len(ke))), default=0.0)
    print(
        f"{name:42} shot {rows[0]['shot_v']:.1f} -> {strike['shot_v']:.2f} (strike frame {si}) -> {rows[-1]['shot_v']:.2f} m/s; "
        f"strike frame: pieces {strike['pieces']} ({strike['pieces_mass']:.1f} kg, {strike['pieces_p']:.1f} N s), static took {-strike['static_impulse']:.1f} N s; "
        f"over the run the static took {-taken:.1f} N s (largest gain to the moving bodies in a frame {worst_gain[0]:+.2f}, frame {worst_gain[1]}); "
        f"KE {ke[si - 1]:.0f} -> {ke[si]:.0f} -> {ke[-1]:.0f} J (largest rise in a later frame {ke_rise:+.0f} J: falls included)"
    )
