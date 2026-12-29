"""Summarize fetch_bench.py results: per arm medians/worst and projected fetch per step."""

import json
import statistics
import sys
from pathlib import Path

# Per-dp-rank tokens fetched per step (production fixed schedule: GAS x (seq_len + 1)).
STEPS = {"2B 16K": 16 * 16385, "2B 64K": 16 * 65537, "2B 128K": 16 * 131073,
         "20B 64K": 4 * 65537, "20B 128K": 1 * 131073}


def main(run):
    run = Path(run)
    for phase in ("prolong", "pg19"):
        rows = [json.loads(line) for path in sorted((run / phase).glob("rank*.jsonl"))
                for line in path.read_text().splitlines()]
        if not rows:
            print(f"== {phase}: no results")
            continue
        loads = [r["seconds"] for r in rows if r["arm"] == "load"]
        print(f"== {phase}: dataset load median {statistics.median(loads):.0f} s, max {max(loads):.0f} s")
        print(f"{'arm':5s} {'ranks':>5s} {'ms/row':>14s} {'ktok/s':>14s} {'flt/row':>7s} "
              f"{'MB/row':>6s} {'read%':>5s} " + " ".join(f"{k:>12s}" for k in STEPS))
        for arm in dict.fromkeys(r["arm"] for r in rows if r["arm"] != "load"):
            items = [r for r in rows if r["arm"] == arm]
            ms = [r["ms_per_row"] for r in items]
            tps = [r["tokens_per_s"] for r in items]
            nrows = sum(r["rows"] for r in items)
            faults = sum(r["majflt"] for r in items) / nrows
            mb = sum(r.get("read_bytes", 0) for r in items) / nrows / 1e6
            read = (100 * sum(r["read_s"] for r in items) / sum(r["seconds"] for r in items)
                    if "read_s" in items[0] else float("nan"))
            projected = " ".join(f"{t / statistics.median(tps):5.0f}/{t / min(tps):5.0f}s"
                                 for t in STEPS.values())
            print(f"{arm:5s} {len(items):5d} {statistics.median(ms):6.1f}/{max(ms):6.1f} "
                  f"{statistics.median(tps) / 1e3:6.1f}/{min(tps) / 1e3:6.1f} {faults:7.2f} "
                  f"{mb:6.2f} {read:5.0f} {projected}")
        print("(ms/row and ktok/s: median/worst rank; step columns: projected fetch "
              "seconds per step at median/worst rank)")


if __name__ == "__main__":
    main(sys.argv[1])
