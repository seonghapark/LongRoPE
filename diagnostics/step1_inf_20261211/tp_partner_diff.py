"""Diff norm-weight grad shard bits between TP partners (rank 2k vs 2k+1).
TP partners hold the same FSDP slice of a TP-Replicate param and should be
bit-identical; mismatches show the full extent of corruption."""
import glob, json, os, struct, sys
from collections import Counter

def f(b): return struct.unpack('<f', struct.pack('<i', b))[0]

root = sys.argv[1]
for ev in sorted(glob.glob(f"{root}/*/probe/event_*_allranks.json")) + [None]:
    pass
dirs = sorted({os.path.dirname(p) for p in glob.glob(f"{root}/*/probe/event_*_r*/norm_weights_bits.json")})
events = sorted({(d.split('/')[-3], d.split('/')[-1].rsplit('_r', 1)[0]) for d in dirs})
for run, ev in events:
    base = f"{root}/{run}/probe"
    bits = {}
    for p in glob.glob(f"{base}/{ev}_r*/norm_weights_bits.json"):
        r = int(p.split('_r')[-1].split('/')[0]); bits[r] = json.load(open(p))
    mism = Counter(); detail = []
    for r in sorted(bits):
        if r % 2 or r + 1 not in bits: continue
        a, b = bits[r], bits[r + 1]
        for name in a:
            d = [i for i, (x, y) in enumerate(zip(a[name], b[name])) if x != y]
            if d:
                mism[name] += 1
                detail.append((r, name, len(d), [(i, f(a[name][i]), f(b[name][i])) for i in d[:6]]))
    print(f"== {run} {ev}: ranks={len(bits)} pairs_with_diff_by_param={dict(mism)}")
    for r, name, n, ex in detail:
        print(f"   pair({r},{r+1}) {name}: ndiff={n}  " + "  ".join(f"[{i}] {x:.3g} vs {y:.3g}" for i, x, y in ex))
