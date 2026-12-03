import re, sys, statistics as st
# Each file: one vehicle_lab A/B run with AB_EACH=1: per round 20 'on' frames then 20 'off'.
ons, offs = [], []
for path in sys.argv[1:]:
    fr = [(m.group(1), float(m.group(2))) for m in re.finditer(r'frame \((on|off)\): ([0-9.]+) ms', open(path).read())]
    i = 0
    while i < len(fr):
        side = fr[i][0]
        j = i
        while j < len(fr) and fr[j][0] == side:
            j += 1
        blk = [x[1] for x in fr[i:j]]
        (ons if side == 'on' else offs).append(st.mean(blk))
        i = j
n = min(len(ons), len(offs))
d = [ons[k] - offs[k] for k in range(n)]
print(f"rounds {n}: off {st.median(offs[:n]):.2f} on {st.median(ons[:n]):.2f} delta median {st.median(d):+.3f} range {min(d):+.3f}..{max(d):+.3f}")
