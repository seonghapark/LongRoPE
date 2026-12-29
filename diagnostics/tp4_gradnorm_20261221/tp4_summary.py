"""Summarize job_tp4.sh: tp4_summary.py OUT_DIR [--arms A,B,...].

Per run: exit code, logged step-1/2 loss and grad_norm, exact step-1 total norm
(probe 'tot', rank 0), TP-partner divergence of TP-replicated grads (rep_bits),
AGPT_FSDP_TP_SYNC=check violations.
Per arm: run-to-run differences of the per-rank fp64 per-param grad sums of
squares at step 1 against the arm's first complete run, as a layer x category
table of max relative difference (0 = bit-identical on every rank).
"""

import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r"step:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)")
LAYER = re.compile(r"layers\.(\d+)\.")
CATS = ("attn_norm", "attn", "ffn_norm", "ffn")


def f32(bits):
    return struct.unpack("<f", struct.pack("<i", bits))[0]


def category(fqn):
    if "attention_norm" in fqn:
        return "attn_norm"
    if "ffn_norm" in fqn:
        return "ffn_norm"
    if ".attention." in fqn:
        return "attn"
    if "feed_forward" in fqn:
        return "ffn"
    return fqn.replace(".weight", "")


def load_probe(probe):
    """{rank: {"meta": {fqn: meta}, "steps": {step: line}}}"""
    ranks = {}
    for path in glob.glob(os.path.join(probe, "rank_*.jsonl")):
        meta, steps = {}, {}
        with open(path) as stream:
            for raw in stream:
                j = json.loads(raw)
                if j.get("header"):
                    meta = {m["fqn"]: m for m in j["params"]}
                    names = [m["fqn"] for m in j["params"]]
                elif j.get("phase") == "train":
                    j["names"] = names
                    steps[j["step"]] = j
        if meta:
            ranks[int(os.path.basename(path)[5:10])] = {"meta": meta, "steps": steps}
    return ranks


def tp_divergence(ranks, step):
    """(diverged groups, groups, {fqn: max relative partner difference})"""
    groups = defaultdict(list)
    for rank, data in ranks.items():
        line = data["steps"].get(step)
        if not line or "rep_bits" not in line:
            continue
        for fqn, bits in line["rep_bits"].items():
            m = data["meta"].get(fqn, {})
            coord, dims = m.get("mesh_coord"), m.get("mesh_dims") or []
            if coord is None:
                continue
            tp = dims.index("tp") if "tp" in dims else len(coord) - 1
            key = (fqn, tuple(c for i, c in enumerate(coord) if i != tp))
            groups[key].append(bits)
    diverged, worst = 0, {}
    for (fqn, _), members in groups.items():
        if len(members) < 2:
            continue
        if any(b != members[0] for b in members[1:]):
            diverged += 1
            vals = [[f32(x) for x in b] for b in members]
            scale = max((abs(v) for row in vals for v in row if v == v), default=0.0) or 1e-30
            diff = max(abs(a - b) for row in vals[1:] for a, b in zip(vals[0], row))
            worst[fqn] = max(worst.get(fqn, 0.0), diff / scale)
    return diverged, sum(len(m) > 1 for m in groups.values()), worst


def param_sums(ranks, step):
    """{rank: {fqn: sq}} at this step."""
    out = {}
    for rank, data in ranks.items():
        line = data["steps"].get(step)
        if line:
            out[rank] = {line["names"][i]: s for i, s in zip(line["idx"], line["sq"])}
    return out


def relative(a, b):
    if a == b:
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("inf")
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def compare(ref, other):
    """{fqn: max relative difference over common ranks}"""
    worst = {}
    for rank in set(ref) & set(other):
        for fqn, value in ref[rank].items():
            if fqn in other[rank]:
                worst[fqn] = max(worst.get(fqn, 0.0), relative(value, other[rank][fqn]))
    return worst


def table(worst):
    layers = sorted({int(m.group(1)) for f in worst if (m := LAYER.search(f))}, reverse=True)
    rows = ["      layer " + " ".join(f"{c:>10s}" for c in CATS)]
    for layer in layers:
        cells = []
        for cat in CATS:
            vals = [v for f, v in worst.items() if LAYER.search(f) and int(LAYER.search(f).group(1)) == layer
                    and category(f) == cat]
            cells.append(f"{max(vals):10.2e}" if vals else f"{'-':>10s}")
        rows.append(f"      {layer:5d} " + " ".join(cells))
    other = {category(f): v for f, v in worst.items() if not LAYER.search(f)}
    rows.append("      other: " + ", ".join(f"{k} {v:.2e}" for k, v in sorted(other.items())))
    return rows


def main():
    out = sys.argv[1]
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[2] == "--arms" else None
    runs = defaultdict(list)
    print("=== runs (step-1 'tot' = exact production norm from the probe, rank 0)")
    for run in sorted(glob.glob(os.path.join(out, "L*_*_*"))):
        name = os.path.basename(run)
        arm = name.rsplit("_", 1)[1]
        if only and arm not in only:
            continue
        log = os.path.join(run, "train.log")
        text = ANSI.sub("", open(log, errors="replace").read()) if os.path.exists(log) else ""
        rc_path = os.path.join(run, "exit_code")
        rc = open(rc_path).read().strip() if os.path.exists(rc_path) else "?"
        steps = {}
        for m in STEP.finditer(text):
            steps.setdefault(int(m.group(1)), (m.group(2), m.group(3)))
        ranks = load_probe(os.path.join(run, "probe")) if os.path.isdir(os.path.join(run, "probe")) else {}
        tot = ranks.get(0, {}).get("steps", {}).get(1, {}).get("tot")
        divs = []
        for s in (1, 2):
            d, n, worst = tp_divergence(ranks, s)
            if n:
                top = sorted(worst, key=lambda k: -worst[k])[:2]
                divs.append(f"s{s}:{d}/{n}" + (f"(max rel {max(worst.values()):.1e} {top})" if d else ""))
        chk = [json.loads(l) for p in glob.glob(os.path.join(run, "tpsync", "rank_*.jsonl")) for l in open(p)]
        chk_bad = sum(1 for c in chk if c.get("diff_bytes"))
        patch = "installed" in text if arm in "ABDG" else ("installed" not in text)
        print(f"{name:10s} rc={rc:>3s} loss1={steps.get(1, ('-', '-'))[0]:>8s} gn1={steps.get(1, ('-', '-'))[1]:>8s} "
              f"gn2={steps.get(2, ('-', '-'))[1]:>8s} tot1={tot!r:>22s} sync_patch_ok={patch} "
              f"tp_div[{' '.join(divs)}]" + (f" CHECK_VIOLATIONS={chk_bad}" if arm == "G" else ""))
        if 1 in steps and ranks and 1 in ranks.get(0, {}).get("steps", {}):
            runs[arm].append((name, steps[1], tot, param_sums(ranks, 1), ranks))

    print("\n=== per arm: run-to-run differences at step 1 (vs the arm's first complete run)")
    for arm in sorted(runs):
        items = runs[arm]
        losses = sorted({s[0] for _, s, _, _, _ in items})
        tots = [t for _, _, t, _, _ in items]
        print(f"\n[{arm}] {len(items)} complete runs; step-1 losses {losses}; distinct exact step-1 norms "
              f"{len(set(tots))}: {sorted(set(tots))[:6]}")
        if len(items) < 2:
            continue
        ref_name, _, _, ref, _ = items[0]
        merged = {}
        for name, _, _, sums, _ in items[1:]:
            worst = compare(ref, sums)
            nz = sum(1 for v in worst.values() if v > 0)
            print(f"  {name} vs {ref_name}: {nz}/{len(worst)} params differ on some rank; "
                  f"max rel {max(worst.values(), default=0):.2e}")
            for f, v in worst.items():
                merged[f] = max(merged.get(f, 0.0), v)
        print("  max relative difference over all runs (layer x category; backward runs top to bottom):")
        print("\n".join(table(merged)))
        top = sorted(merged, key=lambda k: -merged[k])[:8]
        print("  largest: " + ", ".join(f"{f} {merged[f]:.2e}" for f in top))


if __name__ == "__main__":
    main()
