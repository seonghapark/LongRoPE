"""Summarize job_tp4c.sh: tp4c_summary.py OUT_DIR [--quick]

Per arm (2B 16K TP4, 4 nodes): runs whose step-1 loss differs from the
reference 2.91634 (forward race signature, jobs 9243386/9244546), one-sided
Fisher exact p-value against the no-sync baseline D, exact step-1 norm spread
(rank-0 probe), step-2 throughput, and whether tp_coll_sync was installed with
the arm's mode/ops. Without --quick also TP-partner divergence at steps 1/2
from all ranks' probes (slow: minutes).
"""

import glob
import importlib.util
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "tp4_summary", os.path.join(HERE, "..", "tp4_gradnorm_20261221", "tp4_summary.py"))
t4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t4)

REF_LOSS = "2.91634"
ARMS = {  # arm: (mode, ops, description)
    "D": (None, None, "no collective sync (baseline)"),
    "PRE": ("pre", "all", "sync before every collective"),
    "POST": ("post", "all", "wait + sync after every collective"),
    "AG": ("prepost", "all_gather_single", "prepost, all-gather only"),
    "RS": ("prepost", "reduce_scatter_single", "prepost, reduce-scatter only"),
    "AR": ("prepost", "all_reduce", "prepost, all-reduce only"),
}
COLL = re.compile(r"TP_COLL_SYNC: tp_coll_sync mode='(\w+)' ops=(\S+) installed")
TPS = re.compile(r"step:\s*2\s.*?tps:\s*([\d,]+)")


def rank0_tot(probe):
    path = os.path.join(probe, "rank_00000.jsonl")
    if not os.path.exists(path):
        return None
    with open(path) as stream:
        for raw in stream:
            j = json.loads(raw)
            if j.get("phase") == "train" and j.get("step") == 1:
                return j.get("tot")
    return None


def fisher_less(k1, n1, k2, n2):
    """P(X <= k1) for X ~ hypergeometric: arm with k1/n1 off vs baseline k2/n2."""
    total, off = n1 + n2, k1 + k2
    denom = math.comb(total, n1)
    return sum(math.comb(off, x) * math.comb(total - off, n1 - x)
               for x in range(0, min(k1, off) + 1) if n1 - x <= total - off) / denom


def main():
    out = sys.argv[1]
    quick = "--quick" in sys.argv[2:]
    arms = defaultdict(list)
    bad = []
    for run in sorted(glob.glob(os.path.join(out, "L*_*_*"))):
        name = os.path.basename(run)
        arm = name.rsplit("_", 1)[1]
        log = os.path.join(run, "train.log")
        text = t4.ANSI.sub("", open(log, errors="replace").read()) if os.path.exists(log) else ""
        rc_path = os.path.join(run, "exit_code")
        rc = open(rc_path).read().strip() if os.path.exists(rc_path) else "?"
        steps = {}
        for m in t4.STEP.finditer(text):
            steps.setdefault(int(m.group(1)), (m.group(2), m.group(3)))
        mode, ops, _ = ARMS.get(arm, (None, None, ""))
        coll = COLL.search(text)
        coll_ok = (coll is not None and coll.group(1) == mode and coll.group(2) == ops) if mode else coll is None
        fsdp_ok = "FSDP_TP_SYNC: fsdp_tp_sync mode='pre' installed" in text
        tps = TPS.search(text)
        if rc != "0" or 1 not in steps or not coll_ok or not fsdp_ok:
            bad.append(f"{name} rc={rc} step1={'yes' if 1 in steps else 'no'} coll_ok={coll_ok} fsdp_pre={fsdp_ok}")
            continue
        item = dict(name=name, loss1=steps[1][0], tps=float(tps.group(1).replace(",", "")) if tps else None,
                    tot=rank0_tot(os.path.join(run, "probe")))
        if not quick:
            ranks = t4.load_probe(os.path.join(run, "probe"))
            item["div"] = {s: t4.tp_divergence(ranks, s) for s in (1, 2)}
        arms[arm].append(item)

    print(f"=== 2B 16K TP4, 4 nodes; reference step-1 loss {REF_LOSS}"
          + (" (quick: no TP-divergence analysis)" if quick else ""))
    if bad:
        print("excluded runs:\n  " + "\n  ".join(bad))
    base = arms.get("D", [])
    k_base = sum(i["loss1"] != REF_LOSS for i in base)
    print(f"\n{'arm':5s} {'sync':34s} {'runs':>4s} {'loss!=ref':>9s} {'p vs D':>8s} {'norm spread':>11s} "
          f"{'tps med':>8s}" + ("" if quick else f" {'TPdiv s1':>8s} {'TPdiv s2':>8s}"))
    for arm, (_, _, desc) in ARMS.items():
        items = arms.get(arm, [])
        if not items:
            print(f"{arm:5s} {desc:34s} {0:4d}")
            continue
        k = sum(i["loss1"] != REF_LOSS for i in items)
        p = fisher_less(k, len(items), k_base, len(base)) if arm != "D" and base else float("nan")
        tots = [i["tot"] for i in items if i["tot"] is not None]
        spread = (max(tots) - min(tots)) / statistics.median(tots) if len(tots) > 1 else float("nan")
        tps = [i["tps"] for i in items if i["tps"]]
        row = (f"{arm:5s} {desc:34s} {len(items):4d} {k:4d}/{len(items):<4d} {p:8.1e} {spread:11.2e} "
               f"{statistics.median(tps) if tps else float('nan'):8.0f}")
        if not quick:
            for s in (1, 2):
                hit = sum(1 for i in items if i["div"][s][0])
                row += f" {hit:4d}/{len(items):<3d}"
        print(row)
        losses = Counter(i["loss1"] for i in items)
        if len(losses) > 1:
            print(f"      losses: {dict(losses)}")
    print("\nReading: an arm whose off-reference count is ~0 with p << 0.05 against D removes the race;"
          " PRE vs POST gives the side, AG / RS / AR the collective.")


if __name__ == "__main__":
    main()
