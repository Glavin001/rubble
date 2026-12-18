"""Reconstruct the largest glazing impacts from the 2 kHz recording."""
from math import dist, isfinite

from contracts import require


def impact(frames, j, tip_g):
    # Symplectic Euler drifts with the post-kick velocity. The five
    # projectile nodes are free. Gravity has no Z component and the probe
    # springs cancel in their sum. Validate the isolated tip/fragment row
    # only where the recorded loss is large enough to resolve reliably.
    def velocity(k, i):
        a, b = (frames[n]["positions"][i] for n in (k-1, k))
        return [(y-x)*2000 for x, y in zip(a, b)]

    def momentum(k):
        mass = tip_g / 1000
        return sum(m*velocity(k, i)[2] for i, m in enumerate([mass]+[(.5-mass)/4]*4, -5))

    row = frames[j]["contact"]["loss"]
    require(j >= 2 and row["split"] == 3 and row["ids"] == [0, 1, 2, len(frames[j]["positions"])-5],
            f"unexpected contact pair at {j}")
    n, weights = row["normal"], row["weights"]
    require(abs(dist(n, (0,0,0))-1) < 1e-5 and n[2] > 0 and
            len(weights)==4 and weights[-1]==1 and max(weights[:3])<=0 and abs(sum(weights))<1e-5,
            f"invalid contact direction or interpolation at {j}")
    def speed(k):
        return sum(w*sum(a*b for a,b in zip(n,velocity(k,i))) for w,i in zip(weights,row["ids"]))
    pre, post = speed(j-1), speed(j)
    impulse = (momentum(j)-momentum(j-1))/n[2]
    # f32 positions at <0.5 m have <=30 nm spacing. Differencing twice
    # at 2 kHz bounds momentum error on 0.5 kg by 0.00006 N s.
    require(abs(pre-row["pre"]) < .0002 and abs(post-row["post"]) < .0002 and
            impulse > 0 and abs(impulse-row["impulse"]) < .00006 and row["prior"] == 0,
            f"tip impulse disagrees with motion at {j}")
    work = .5*(pre+post)*impulse
    require(abs(work-row["work"]) <= .0002*abs(impulse)+.00003*abs(pre+post),
            f"wrong impulse work at {j}")
    return work


def verify(frames, tip_g, total, variant):
    require([f["step"] for f in frames] == list(range(181)), "missing glazing interval")
    ledger = [f["contact"]["work_j"] for f in frames]
    require(ledger[0] == 0 and all(map(isfinite, ledger)) and abs(ledger[-1]-total)<.0001,
            "inconsistent glazing work history")
    for j in range(1, len(frames)):
        change = ledger[j]-ledger[j-1]
        if change < -.001:
            work = impact(frames, j, tip_g)
            require(abs(work-change)<.001, f"unattributed tip loss at {j}")
            print(f"{variant} · step {j} · {j/2:g} ms · tip against centre face "
                  f"{work:+.5f} J · cumulative {ledger[j]:+.5f} J")
