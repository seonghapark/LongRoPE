"""Summarize AGPT_GRAD_DIAG traces: python -I analyze_grad_diag.py <grad_diag dir> [threshold].

Per step: global grad_norm, then for each phase (fwd/bwd/rs_in/rs_out/pg) the
largest value with rank/microbatch/name, and the number of records above the
threshold. For any step whose grad_norm is non-finite or above the threshold,
it also prints, per rank, the FIRST record over the threshold in host
execution order (bwd and rs records interleave in the order they were issued).
"""

import glob
import json
import math
import os
import sys
from collections import defaultdict

root = sys.argv[1]
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 1e4
steps = defaultdict(list)  # step -> [line per rank]
names = None
for path in sorted(glob.glob(os.path.join(root, "rank_*.jsonl"))):
    for raw in open(path):
        d = json.loads(raw)
        if d.get("header"):
            if d["rs_errors"] or d["rs_taps"] == 0:
                print(f"rank {d['rank']}: rs_taps={d['rs_taps']} errors={d['rs_errors'][:2]}")
            continue
        names = d.get("pg_names") or names
        steps[d["step"]].append(d)


def big(v):
    return not math.isfinite(v) or v > thr


for step in sorted(steps):
    lines = steps[step]
    gn = lines[0]["grad_norm"]
    print(f"== step {step}: grad_norm={gn:.6g} ranks={len(lines)}")
    best = {}  # phase -> (value, rank, mb, name)
    over = defaultdict(int)
    for d in lines:
        recs = [(r[1], r[3], r[0], r[2]) for r in d["records"]]
        for mb, row in enumerate(d["pg"]):
            for i, v in enumerate(row):
                recs.append(("pg", v, mb, names[i] if names else str(i)))
        for ph, v, mb, nm in recs:
            key = v if math.isfinite(v) else math.inf
            if ph not in best or key > best[ph][0]:
                best[ph] = (key, d["rank"], mb, nm)
            over[ph] += big(v)
    for ph in ("fwd", "bwd", "rs_in", "rs_out", "pg"):
        if ph in best:
            v, rank, mb, nm = best[ph]
            print(f"   {ph:6s} max={v:.4g} rank={rank} mb={mb} {nm}  (>{thr:g}: {over[ph]})")
    if big(gn):
        for d in sorted(lines, key=lambda d: d["rank"]):
            first = next((r for r in d["records"] if r[1] != "fwd" and big(r[3])), None)
            pg_first = next(
                ((mb, names[i] if names else i, v) for mb, row in enumerate(d["pg"])
                 for i, v in enumerate(row) if big(v)),
                None,
            )
            if first or pg_first:
                print(f"   rank {d['rank']:2d} {d['host']}: first {first}  pg_first {pg_first}")
