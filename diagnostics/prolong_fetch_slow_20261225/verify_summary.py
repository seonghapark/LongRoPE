"""Per-step fetch / fwd_bwd / loss of the fast-fetch verification arms (job_verify.sh)."""

import collections
import json
import re
import sys
from pathlib import Path

METRIC = re.compile(r"\bstep:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAGE = "2b_independent_131072"


def steps(path):
    """Per step: {'total', 'fetching_batch', 'fwd_bwd', ...} seconds from one rank's structured log."""
    events = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        events.append((record["time_us"], record["log_type_name"]))
    events.sort()
    result, current, starts = [], None, {}
    for t, name in events:
        if name == "step_start":
            current, starts = collections.defaultdict(float, t0=t), {}
        elif current is None:
            continue
        elif name == "step_end":
            current["total"] = (t - current["t0"]) / 1e6
            result.append(current)
            current = None
        elif name.endswith("_start"):
            starts[name[:-6]] = t
        elif name.endswith("_end") and name[:-4] in starts:
            current[name[:-4]] += (t - starts.pop(name[:-4])) / 1e6
    return result


def arm(directory):
    run = directory / STAGE
    log = ANSI.sub("", (run / "train.log").read_text()) if (run / "train.log").is_file() else ""
    metrics = {int(m[1]): (m[2], m[3]) for m in METRIC.finditer(log)}
    paths = sorted((run / "structured_logs").glob("training.global_rank_*.jsonl"))
    ranks = [steps(p) for p in paths]
    rank0 = next((s for p, s in zip(paths, ranks) if p.name.startswith("training.global_rank_0.")), [])
    exit_code = (directory / "exit_code").read_text().strip() if (directory / "exit_code").is_file() else "?"
    return {"metrics": metrics, "ranks": ranks, "rank0": rank0, "exit": exit_code,
            "warnings": log.count("ProLong prefetch")}


def main(out):
    out = Path(out)
    arms = {name: arm(out / name) for name in ("B_new", "A_old") if (out / name).is_dir()}
    for name, data in arms.items():
        print(f"== {name}: exit {data['exit']}, {len(data['ranks'])} rank logs, "
              f"prefetch warnings {data['warnings']}")
        print("  step  total_s  fetch_s(rank0/max)  fwd_bwd_s  loss  grad_norm")
        for i, s in enumerate(data["rank0"], 1):
            fetch_max = max((r[i - 1].get("fetching_batch", 0) for r in data["ranks"] if len(r) >= i),
                            default=float("nan"))
            loss, norm = data["metrics"].get(i, ("-", "-"))
            print(f"  {i:4d} {s.get('total', 0):8.1f} {s.get('fetching_batch', 0):8.1f}/{fetch_max:6.1f}"
                  f" {s.get('fwd_bwd', 0):10.1f}  {loss}  {norm}")
        steady = [s.get("fetching_batch", 0) for s in data["rank0"][1:]]
        if steady:
            print(f"  steps 2+: mean fetch {sum(steady) / len(steady):.1f} s, mean step "
                  f"{sum(s.get('total', 0) for s in data['rank0'][1:]) / len(steady):.1f} s")
    if len(arms) == 2:
        new, old = arms["B_new"]["metrics"], arms["A_old"]["metrics"]
        common = sorted(set(new) & set(old))
        same = [step for step in common if new[step] == old[step]]
        print(f"== loss/grad_norm identical on {len(same)}/{len(common)} common steps "
              f"({', '.join(f'{s}: {new[s][0]} vs {old[s][0]}' for s in common if s not in same) or 'all equal'})")


if __name__ == "__main__":
    main(sys.argv[1])
