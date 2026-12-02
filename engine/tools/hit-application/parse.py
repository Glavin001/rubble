import sys,re
for fn in sys.argv[1:]:
    L=[l for l in open(fn) if not l.startswith('[')]
    rows=[l.rstrip() for l in L if re.match(r'^\s*(pile8|pile32|headon|clash8|mountain20_t7)\s',l)]
    prof=[];cur=None
    for l in L:
        m=re.search(r'profile at t ([\d.]+) \((on|off)\)',l)
        if m: cur=(m.group(1),m.group(2)); continue
        m=re.match(r'\s+(explicit_beams_selfsplit_member_vv_wide|explicit_beams_split_grouplevels_wide)\s+([\d.]+) ms',l)
        if m and cur: prof.append((cur,m.group(1)[15:30],float(m.group(2))))
    print('==',fn, [l for l in L if l.startswith('EXIT') or 'verdict' in l][-1:])
    for r in rows[:5]: print(r)
    # pair on/off
    seen={}
    for (t,side),k,v in prof: seen.setdefault((t,k),{})[side]=v
    for (t,k),d in seen.items():
        if 'on' in d and 'off' in d: print(f"   t{t:5} {k:16} on {d['on']:8.3f} off {d['off']:8.3f}  d/substep {1000*(d['on']-d['off'])/34:7.2f} us")
