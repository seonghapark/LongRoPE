"""Summarize the TP-race re-check of the stream-level sync (job_tpsync_stream.sh, copied from
step1_inf_20261211/tp_sync_summary.py; arms P control, W stream sync, Q production pre): per-run grad_norm events,
TP-partner bit divergence of TP-Replicate (norm) grads from probe rep_bits,
and AGPT_FSDP_TP_SYNC=check stream-order violations."""
import glob, json, math, os, re, struct, sys
from collections import defaultdict

out = sys.argv[1]
ansi = re.compile(r"\x1b\[[0-9;]*m")
step_re = re.compile(r"step:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)")
f32 = lambda b: struct.unpack("<f", struct.pack("<i", b))[0]

def bad(v):
    try:
        x = float(v)
    except ValueError:
        return True
    return not math.isfinite(x) or x > 1e3

def tp_div(probe):
    """{step: (n_pairs_diverged, n_pairs, params_hit, max_abs_value)}"""
    coord, rows = {}, defaultdict(dict)
    for p in glob.glob(f"{probe}/rank_*.jsonl"):
        for ln in open(p):
            j = json.loads(ln)
            if j.get("header"):
                coord[j["rank"]] = {m["fqn"]: m.get("mesh_coord") for m in j["params"]}
            elif j.get("phase") == "train" and "rep_bits" in j:
                rows[j["step"]][j["rank"]] = j["rep_bits"]
    res = {}
    for step, byrank in sorted(rows.items()):
        groups = defaultdict(list)  # (fqn, fsdp coord) -> [(tp, bits)]
        for r, rv in byrank.items():
            for fqn, bits in rv.items():
                c = coord.get(r, {}).get(fqn)
                if c:
                    groups[(fqn, c[0])].append((c[1], bits))
        npair = ndiv = 0
        hit, vmax = defaultdict(int), 0.0
        for (fqn, _), lst in groups.items():
            if len(lst) < 2:
                continue
            npair += 1
            base = lst[0][1]
            if any(b != base for _, b in lst[1:]):
                ndiv += 1
                hit[fqn] += 1
            for _, b in lst:
                for x in b:
                    v = abs(f32(x))
                    if v > vmax or v != v:
                        vmax = v
        res[step] = (ndiv, npair, dict(hit), vmax)
    return res

tally = defaultdict(lambda: defaultdict(int))
for run in sorted(glob.glob(os.path.join(out, "L*_*_*"))):
    name = os.path.basename(run)
    arm = name.rsplit("_", 1)[1]
    text = ansi.sub("", open(os.path.join(run, "train.log"), errors="replace").read())
    rc = open(os.path.join(run, "exit_code")).read().strip() if os.path.exists(os.path.join(run, "exit_code")) else "?"
    steps = {int(m.group(1)): (m.group(2), m.group(3)) for m in step_re.finditer(text)}
    ev = [f"s{s}" for s, (_, g) in sorted(steps.items()) if bad(g)]
    done = 1 in steps and 2 in steps
    inst = ("TPSYNC_STREAM" in text) if arm == "W" else ("installed" in text) if arm == "Q" else True
    div = tp_div(os.path.join(run, "probe")) if os.path.isdir(os.path.join(run, "probe")) else {}
    chk = [json.loads(l) for p in glob.glob(f"{run}/tpsync/rank_*.jsonl") for l in open(p)]
    chk_bad = [c for c in chk if c.get("diff_bytes")]
    t = tally[arm]
    t["runs"] += 1; t["done"] += done; t["event"] += bool(ev)
    t["div_runs"] += any(d[0] for d in div.values())
    t["chk_bad_runs"] += bool(chk_bad)
    divs = " ".join(f"s{s}:{d[0]}/{d[1]}" + (f"(max|g|={d[3]:.3g} {sorted(d[2], key=lambda k: -d[2][k])[:3]})" if d[0] else "")
                    for s, d in div.items())
    print(f"{name:12s} rc={rc:3s} loss1={steps.get(1, ('-',))[0]:8s} g1={steps.get(1, ('', '-'))[1]:>12s} "
          f"g2={steps.get(2, ('', '-'))[1]:>12s} EVENT={','.join(ev) or 'N'} patch={'ok' if inst else 'MISSING'} "
          f"tpdiv[{divs}]" + (f" CHECK_VIOLATIONS={len(chk_bad)} e.g. {chk_bad[:2]}" if chk_bad else ""))
print("\n=== per arm")
for arm, t in tally.items():
    print(f"  {arm}: runs={t['runs']} completed={t['done']} grad_norm_event={t['event']} "
          f"tp_divergence_runs={t['div_runs']}" + (f" check_violation_runs={t['chk_bad_runs']}" if arm == "C" else ""))

def fisher(a, n1, b, n2):
    k, n = a + b, n1 + n2
    p = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    obs = p(a)
    return sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= obs * (1 + 1e-9))
P = tally["P"]
for arm in "WQ":
    if tally[arm]["done"] and P["done"]:
        print(f"  Fisher P vs {arm}: events p={fisher(P['event'], P['done'], tally[arm]['event'], tally[arm]['done']):.3g}  "
              f"tp-divergence p={fisher(P['div_runs'], P['done'], tally[arm]['div_runs'], tally[arm]['done']):.3g}")
