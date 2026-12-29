"""Summarize job_tp4b.sh: tp4b_summary.py OUT_DIR

Per run: exit code, step-1/2 loss and grad_norm, exact step-1 norm (probe 'tot'),
TP-partner divergence of TP-replicated grads at steps 1/2, tp_coll_sync install
and call counts (Q/S). Per arm: step-1 loss values, exact-norm spread, runs with
TP divergence, and the layer x category table of run-to-run step-1 differences.
Probe parsing reuses ../tp4_gradnorm_20261221/tp4_summary.py (job 9243386).
"""

import glob
import importlib.util
import json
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

ARMS = {
    "P": "2B 32K TP4, 16 nodes, FSDP_TP_SYNC=pre (production)",
    "Q": "2B 32K TP4, 16 nodes, pre + TP_COLL_SYNC=prepost",
    "D": "2B 16K TP4, 4 nodes, pre",
    "S": "2B 16K TP4, 4 nodes, pre + TP_COLL_SYNC=prepost",
}
PAIRS = (("P", "Q"), ("D", "S"))
REFERENCE = {
    "P": "crash pretest 9240647/9240791 at 16 nodes: gn1 15.87 / 16.00 / 16.04 (~1%)",
    "D": "job 9243386 arm D: step-1 loss 2.91634 in 12/16 runs (2.91636 x2, 2.91640, 2.91650); "
         "TP divergence at step 2 in 1/16",
}
COLL = re.compile(r"TP_COLL_SYNC: tp_coll_sync mode='(\w+)' installed")


def main():
    out = sys.argv[1]
    per_arm = defaultdict(list)
    print("=== runs (tot1 = exact step-1 norm from the probe, rank 0)")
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
        probe = os.path.join(run, "probe")
        ranks = t4.load_probe(probe) if os.path.isdir(probe) else {}
        tot = ranks.get(0, {}).get("steps", {}).get(1, {}).get("tot")
        div = {}
        for s in (1, 2):
            d, n, worst = t4.tp_divergence(ranks, s)
            div[s] = (d, n, max(worst.values()) if worst else 0.0,
                      sorted(worst, key=lambda k: -worst[k])[:2])
        fsdp_ok = "FSDP_TP_SYNC: fsdp_tp_sync mode='pre' installed" in text
        coll = COLL.search(text)
        coll_counts = {}
        count_file = os.path.join(run, "tpcoll", "rank_00000.json")
        if os.path.exists(count_file):
            coll_counts = json.load(open(count_file)).get("counts", {})
        expect_coll = arm in ("Q", "S")
        coll_ok = (bool(coll) and coll.group(1) == "prepost") if expect_coll else not coll
        divtxt = " ".join(f"s{s}:{d}/{n}" + (f"(max rel {w:.1e} {top})" if d else "")
                          for s, (d, n, w, top) in div.items() if n)
        print(f"{name:10s} rc={rc:>3s} loss1={steps.get(1, ('-', '-'))[0]:>8s} "
              f"gn1={steps.get(1, ('-', '-'))[1]:>8s} gn2={steps.get(2, ('-', '-'))[1]:>8s} "
              f"tot1={tot!r:>20s} fsdp_pre={fsdp_ok} coll={'ok' if coll_ok else 'MISMATCH'} "
              f"tp_div[{divtxt}]" + (f" coll_calls={coll_counts}" if expect_coll else ""))
        if 1 in steps and ranks and 1 in ranks.get(0, {}).get("steps", {}) and fsdp_ok and coll_ok:
            per_arm[arm].append(dict(name=name, loss1=steps[1][0], tot=tot, div=div,
                                     sums=t4.param_sums(ranks, 1)))

    print("\n=== per arm")
    for left, right in PAIRS:
        for arm in (left, right):
            items = per_arm.get(arm, [])
            print(f"\n[{arm}] {ARMS[arm]}: {len(items)} complete runs")
            if arm in REFERENCE:
                print(f"  reference: {REFERENCE[arm]}")
            if not items:
                continue
            losses = Counter(i["loss1"] for i in items)
            mode, n_mode = losses.most_common(1)[0]
            print(f"  step-1 loss: {dict(losses)} -> {len(items) - n_mode}/{len(items)} runs differ from {mode}")
            tots = [i["tot"] for i in items if i["tot"] is not None]
            if len(tots) > 1:
                med = statistics.median(tots)
                print(f"  exact step-1 norm: median {med:.6f}, spread (max-min)/median "
                      f"{(max(tots) - min(tots)) / med:.2e}, distinct {len(set(tots))}/{len(tots)}")
            for s in (1, 2):
                hit = [i for i in items if i["div"][s][0]]
                worst = max((i["div"][s][2] for i in hit), default=0.0)
                print(f"  TP-partner divergence at step {s}: {len(hit)}/{len(items)} runs"
                      + (f" (max rel {worst:.1e})" if hit else ""))
            if len(items) > 1:
                ref = items[0]
                merged = {}
                for other in items[1:]:
                    for fqn, value in t4.compare(ref["sums"], other["sums"]).items():
                        merged[fqn] = max(merged.get(fqn, 0.0), value)
                print("  max relative run-to-run difference of step-1 per-param grad sums "
                      "(layer x category; backward runs top to bottom):")
                print("\n".join(t4.table(merged)))
    print("\n=== reading")
    for left, right in PAIRS:
        a, b = per_arm.get(left, []), per_arm.get(right, [])
        if not a or not b:
            print(f"  {left} vs {right}: incomplete ({len(a)} / {len(b)} runs)")
            continue
        def stats(items):
            losses = Counter(i["loss1"] for i in items)
            tots = [i["tot"] for i in items if i["tot"] is not None]
            spread = (max(tots) - min(tots)) / statistics.median(tots) if len(tots) > 1 else float("nan")
            return (len(items) - losses.most_common(1)[0][1], len(losses), spread,
                    sum(1 for i in items if i["div"][1][0] or i["div"][2][0]))
        sa, sb = stats(a), stats(b)
        print(f"  {left} (no coll sync) vs {right} (coll sync): runs with off-mode step-1 loss "
              f"{sa[0]}/{len(a)} vs {sb[0]}/{len(b)}; distinct losses {sa[1]} vs {sb[1]}; "
              f"norm spread {sa[2]:.2e} vs {sb[2]:.2e}; runs with TP divergence {sa[3]}/{len(a)} vs {sb[3]}/{len(b)}")


if __name__ == "__main__":
    main()
