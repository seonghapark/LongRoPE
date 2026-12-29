"""Summarise one run's grad_probe output (AGPT_GRAD_PROBE_DIR).

usage: python -I analyze_probe.py <probe_dir>
Prints, per (phase, step): production norm, gloo fp64 norm, the (rank, param)
with the largest local sum of squares / amax, flagged params, and for events a
classification hint (see job_grad_rate.sh header for the decision table).
"""

import glob
import json
import math
import os
import sys
from collections import defaultdict


def main(d: str) -> None:
    files = sorted(glob.glob(os.path.join(d, "rank_*.jsonl")))
    if not files:
        print(f"  probe: no rank files in {d}")
        return
    names, coord, steps = None, {}, defaultdict(dict)
    for fn in files:
        for line in open(fn):
            r = json.loads(line)
            if r.get("header"):
                names = names or [p["fqn"] for p in r["params"]]
                coord[r["rank"]] = (r["host"], r["params"][0].get("mesh_coord"))
                continue
            steps[(r["phase"], r["step"])][r["rank"]] = r
    order = sorted(steps, key=lambda k: (k[0] != "warmup", k[1]))
    for key in order:
        ranks = steps[key]
        any_r = next(iter(ranks.values()))
        tots = {r["tot"] for r in ranks.values()}
        best_sq = max(((r["sq"][k], rk, r["idx"][k]) for rk, r in ranks.items()
                       for k in range(len(r["idx"])) if math.isfinite(r["sq"][k])), default=None)
        best_am = max(((r["am"][k], rk, r["idx"][k]) for rk, r in ranks.items()
                       for k in range(len(r["idx"])) if math.isfinite(r["am"][k])), default=None)
        nonfin = sorted({(rk, names[i]) for rk, r in ranks.items()
                         for k, i in enumerate(r["idx"])
                         if not (math.isfinite(r["sq"][k]) and math.isfinite(r["am"][k]))})
        flagged = sorted({(rk, names[i]) for rk, r in ranks.items() for i in r["flagged"]})
        event = any(r["event"] for r in ranks.values())
        print(f"  [{key[0]} step {key[1]}] ranks={len(ranks)} tot={sorted(tots)} "
              f"gloo={any_r['total_gloo']:.6g} EVENT={'Y' if event else 'N'}")
        if best_sq:
            print(f"     max sq={best_sq[0]:.4g} rank={best_sq[1]} {names[best_sq[2]]}   "
                  f"max am={best_am[0]:.4g} rank={best_am[1]} {names[best_am[2]]}")
        if nonfin:
            print(f"     NONFINITE local stats: {nonfin[:8]}")
        if flagged:
            print(f"     flagged ({len(flagged)}): {flagged[:8]}")
        mism = sorted({(rk, names[i]) for rk, r in ranks.items() for i in r["st_mismatch"] + r["fe_vs_sq"]})
        if mism:
            print(f"     fe/st/sq mismatch: {mism[:8]}")
        for rk, r in sorted(ranks.items()):
            if "dump" in r or "dump_error" in r:
                print(f"     rank {rk} ({coord.get(rk)}): dump={r.get('dump', {}).get('dumped')} "
                      f"tot2={r.get('dump', {}).get('tot2')} err={r.get('dump_error')}")
        if event:
            tot = next(iter(tots))
            tot2 = next((r.get("dump", {}).get("tot2") for r in ranks.values() if "dump" in r), None)
            gloo = any_r["total_gloo"]
            if not flagged and math.isfinite(gloo) and gloo < 1e3:
                hint = "L1/L2: grads normal, garbage in the norm path (tot2=%s)" % tot2
            elif flagged and all(n.endswith("norm.weight") for _, n in flagged):
                hint = "L3d: only norm weights (check TP-peer bits)"
            elif flagged:
                units = {n.split(".")[1] if n.startswith("layers.") else n for _, n in flagged}
                hint = (f"L3: grads bad on {len({rk for rk, _ in flagged})} ranks, "
                        f"{len({n for _, n in flagged})} params, units {sorted(units)[:6]}"
                        f"; tot2==tot: {tot2 == tot}")
            else:
                hint = "unclassified"
            print(f"     CLASS: {hint}")
            for meta in sorted(glob.glob(os.path.join(d, f"event_{key[0]}_s{key[1]}_r*/*.json"))):
                if meta.endswith("norm_weights_bits.json"):
                    continue
                m = json.load(open(meta))
                print(f"     {os.path.basename(os.path.dirname(meta))} {m['fqn']} unit={m.get('unit')} "
                      f"n_bad={m['n_bad']} runs={m['runs'][:4]} rs_range={m.get('rs_range')} "
                      f"unit_rs_numel={m.get('unit_rs_numel')} late_write={m['late_write']}")


if __name__ == "__main__":
    main(sys.argv[1])
