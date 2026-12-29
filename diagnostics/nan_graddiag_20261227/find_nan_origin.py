"""Find where a non-finite gradient first appears in an AGPT_GRAD_DIAG trace (2026-12-27).

Production ProLong YaRN 20B 128K runs with AGPT_GRAD_DIAG=1 (plan.json
'grad_diag_runs', prolong_wave.train()); each leg writes
<run>/grad_diag-<job>[-rN]/rank_NNNNN.jsonl, one line per step per rank
(tools/grad_diag.py). Background: 20B CP4 runs skip ~0.8% of steps with
grad_norm=nan (AGPT_SKIP_NONFINITE); loss is finite on every rank, all 579 local
grads are NaN after the reductions, and the same step replays finite.

Per rank, the records of a step are in execution order: fwd (module outputs),
then bwd (grad w.r.t. module outputs, backward order, before FSDP reduction) with
rs_in / rs_out (FSDP reduce-scatter input / output) interleaved. The first
non-finite record says where it started on that rank:
  bwd   -> this rank's backward produced it (that module, or the TP/CP comms inside it)
  rs_in -> local weight grads non-finite although the activation grads were finite
  rs_out with rs_in finite -> the reduce-scatter collective (from another rank)

First capture (leg 9275185, YaRN 20B 128K step 395): one TP group (ranks 212-215, one
node) had bwd norm and rs_in lm_head NaN first; the other 508 ranks only got it from
rs_out lm_head. Since 2026-12-28 lm_head is watched too: bwd lm_head (logits grad)
non-finite first -> loss / cross-entropy backward; bwd lm_head finite but bwd norm
non-finite -> the lm_head backward matmul (or the TP comm of its input grad).

Usage: python find_nan_origin.py <grad_diag dir> [step]   (default: every non-finite step)
       python find_nan_origin.py <run>/loss_diag [step]  (loss-only runs, plan.json
       'loss_diag_runs' since 2026-12-29: no grad_diag trace, so this lists every
       loss_diag record with a non-finite or inconsistent field)
"""

import collections
import json
import math
import sys
from pathlib import Path


def finite(value):
    return value is not None and math.isfinite(value)


def load(directory):
    steps = collections.defaultdict(dict)  # step -> rank -> line
    hosts = {}
    for path in sorted(Path(directory).glob("rank_*.jsonl")):
        for text in path.read_text().splitlines():
            line = json.loads(text)
            if line.get("header"):
                hosts[line["rank"]] = (line["host"], line.get("rs_taps"), line.get("rs_errors"))
                continue
            steps[line["step"]][line["rank"]] = line
    return steps, hosts


def first_bad(line):
    for index, (mb, phase, name, value) in enumerate(line["records"]):
        if not finite(value):
            return index, mb, phase, name
    return None


def report(steps, step):
    ranks = steps[step]
    firsts = {rank: first_bad(line) for rank, line in ranks.items()}
    bad = {rank: f for rank, f in firsts.items() if f is not None}
    print(f"== step {step}: {len(ranks)} ranks, {len(bad)} with a non-finite record, "
          f"grad_norm(rank 0)={ranks.get(0, {}).get('grad_norm')}")
    if not bad:
        return
    earliest = min(f[0] for f in bad.values())
    by_origin = collections.Counter((f[2], f[3], f[1]) for f in bad.values())
    print("  first non-finite record per rank (phase, module, microbatch): count")
    for (phase, name, mb), count in by_origin.most_common(8):
        print(f"    {phase:6s} {name:40s} mb {mb}: {count}")
    print(f"  ranks whose first bad record is earliest (record index {earliest}):")
    for rank in sorted(r for r, f in bad.items() if f[0] == earliest)[:16]:
        line = ranks[rank]
        index, mb, phase, name = bad[rank]
        context = line["records"][max(0, index - 3):index]
        print(f"    rank {rank} {line['host']}: {phase} {name} mb {mb}; preceding "
              + ", ".join(f"{p}:{n}={v:.3g}" if finite(v) else f"{p}:{n}={v}" for _, p, n, v in context))
    fwd_bad = sorted(r for r, f in bad.items() if f[2] == "fwd")
    if fwd_bad:
        print(f"  NOTE forward outputs non-finite on ranks {fwd_bad[:16]}")
    return sorted(r for r, f in bad.items() if f[0] == earliest)


def loss_records(directory, step, ranks):
    """AGPT_LOSS_DIAG lines of this step for these ranks (<run>/loss_diag, since 2026-12-28)."""
    base = Path(directory).parent / "loss_diag"
    if not base.is_dir():
        return
    keys_fwd = ("logit_rows_nonfinite", "max_post_nonfinite", "max_post_below_local",
                "sumexp_post_le0", "sumexp_post_nonfinite", "gather_post_nonfinite",
                "nll_nonfinite", "loss_sum", "valid_tokens")
    keys_bwd = ("saved_changed", "checksum_diff", "fwd_nonfinite", "bwd_nonfinite",
                "grad_output_nonfinite", "grad_output_absmax", "grad_nonfinite",
                "grad_rows_nonfinite", "grad_first_bad_row", "ignore_rows")
    print(f"  loss_diag ({base}):")
    for rank in ranks[:8]:
        path = base / f"rank_{rank:05d}.jsonl"
        if not path.is_file():
            continue
        for text in path.read_text().splitlines():
            line = json.loads(text)
            if line.get("step") != step:
                continue
            keys = keys_bwd if line.get("phase") == "bwd" else keys_fwd
            tag = f"bwd of call {line.get('fwd_call')}" if line.get("phase") == "bwd" else f"fwd call {line.get('call')}"
            print(f"    rank {rank} {tag}: " + ", ".join(f"{k}={line.get(k)}" for k in keys))


LOSS_FLAGS = ("saved_changed", "fwd_nonfinite", "bwd_nonfinite", "grad_output_nonfinite",
              "grad_nonfinite", "logit_rows_nonfinite", "max_post_nonfinite",
              "max_post_below_local", "sumexp_post_le0", "sumexp_post_nonfinite",
              "gather_post_nonfinite", "nll_nonfinite")


def loss_only(base, step=None):
    hits = collections.defaultdict(list)
    files = sorted(Path(base).glob("rank_*.jsonl"))
    for path in files:
        for text in path.read_text().splitlines():
            line = json.loads(text)
            if step is not None and line.get("step") != int(step):
                continue
            bad = [k for k in LOSS_FLAGS if line.get(k) not in (None, 0)]
            if "loss_sum" in line and not isinstance(line["loss_sum"], (int, float)):
                bad.append("loss_sum")  # loss_diag writes non-finite values as strings
            if bad:
                hits[line["step"]].append((line, bad))
    print(f"{base}: {len(files)} ranks, {'step ' + str(step) if step is not None else 'all steps'}")
    if not hits:
        print("no flagged loss_diag record")
    for s in sorted(hits):
        rows = sorted(hits[s], key=lambda h: h[0].get("time", 0))
        print(f"step {s}: {len(rows)} flagged records, ranks {sorted({h[0]['rank'] for h in rows})[:32]}")
        for line, bad in rows[:16]:
            tag = (f"bwd of call {line.get('fwd_call')}" if line.get("phase") == "bwd"
                   else f"fwd call {line.get('call')}")
            print(f"  rank {line['rank']} ({line.get('host')}, t={line.get('time')}) {tag}: "
                  + ", ".join(f"{k}={line.get(k)}" for k in bad))


def main(directory, step=None):
    if Path(directory).name == "loss_diag":
        loss_only(directory, step)
        return
    steps, hosts = load(directory)
    print(f"{directory}: {len(hosts)} ranks, steps {min(steps, default=None)}-{max(steps, default=None)}, "
          f"rs_errors on {sum(1 for h in hosts.values() if h[2])} ranks")
    targets = [int(step)] if step is not None else sorted(
        s for s, ranks in steps.items() if any(not finite(l["grad_norm"]) for l in ranks.values()))
    if not targets:
        print("no non-finite step in this trace")
    for target in targets:
        first = report(steps, target)
        if first:
            loss_records(directory, target, first)


if __name__ == "__main__":
    main(*sys.argv[1:])
