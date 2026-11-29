import json, sys, glob, os
old_dir, new_dir = sys.argv[1], sys.argv[2]
def load(p):
    d = {}
    for l in open(p):
        try: j = json.loads(l)
        except: continue
        if 'digest' in j: d[(j['regime'], j.get('repeat'))] = j['digest']
    return d
print("row\tsame\tdiffer\tmissing")
for p in sorted(glob.glob(os.path.join(new_dir, '*.jsonl'))):
    name = os.path.basename(p)
    o = os.path.join(old_dir, name)
    if not os.path.exists(o): continue
    a, b = load(o), load(p)
    same = sum(1 for k in b if a.get(k) == b[k]); diff = [k for k in b if k in a and a[k] != b[k]]
    print(f"{name[:-6]}\t{same}\t{len(diff)}\t{sum(1 for k in a if k not in b)}" + (f"\t{diff[:4]}" if diff else ""))
