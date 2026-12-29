"""Parallel LongRoPE search smoke (2026-12-17).

Generation 0 scored in parallel (one candidate per host, search.score_parallel)
must reproduce the scores of the earlier sequential searches with the same
source, calibration and seed: 2B cumulative 32K (PG19 chain) and 20B
cumulative 32K (pg19_longrope_seeded). Scratch roots under
experiments/search_parallel_smoke_20261217; writes SUMMARY.json there.
"""
import hashlib
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

HOME = Path("/lus/flare/projects/datascience/seonghapark/LongRoPE")
sys.path[:0] = [str(HOME), str(HOME / "runtime")]
import prolong_wave as wave  # noqa: E402  (sets post50.STAGES to the 14 PG19 stages)
import search  # noqa: E402

core = wave.core
EXP = HOME / "experiments/search_parallel_smoke_20261217"
CASES = [
    ("lr2b", ("2b", "cumulative", 32768), ("2b", "shared", 16384), 400,
     HOME / "experiments/pg19_capacity_4x16_400_20261213/longrope/models/2b_shared_16384/step-400",
     HOME / "experiments/pg19_capacity_4x16_400_20261213/longrope/search/2b_cumulative_32768", 1500),
    ("lr20b", ("20b", "cumulative", 32768), ("20b", "shared", 16384), 104,
     HOME / "experiments/pg19_longrope_seeded/models/20b_shared_16384/step-104",
     HOME / "experiments/pg19_longrope_seeded/search/20b_cumulative_32768", 2400),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    summary = {"job": os.environ.get("PBS_JOBID"), "hosts": hosts, "cases": {}}
    for name, stage, parent, step, model, reference, budget in CASES:
        root = EXP / name
        if not root.exists():
            for folder in ("search", "profiles", "cache", "logs", f"models/{core.tag(parent)}"):
                (root / folder).mkdir(parents=True)
            core.save(root / "plan.json", {"steps": 400, "stage_steps": {core.tag(parent): step}})
            (root / "models" / core.tag(parent) / f"step-{step}").symlink_to(model, target_is_directory=True)
        index = wave.serial.STAGES.index(stage)
        started = time.time()
        rc = search.run(Namespace(root=root, stage=index, samples=4, population=8, generations=1,
                                  seed=1234, budget_seconds=budget, hosts=hosts))
        elapsed = time.time() - started
        directory = root / "search" / core.tag(stage)
        rows = []
        for c in range(8):
            new, old = directory / f"g0_c{c}", reference / f"g0_c{c}"
            row = {"candidate": c,
                   "same_profile": (json.loads((new / "profile.json").read_text())["long_factor"]
                                    == json.loads((old / "profile.json").read_text())["long_factor"])
                   if (new / "profile.json").exists() else None}
            if (new / "score.json").exists():
                a = json.loads((new / "score.json").read_text())["nll"]
                b = json.loads((old / "score.json").read_text())["nll"]
                row.update(parallel_nll=a, sequential_nll=b, abs_diff=abs(a - b))
            rows.append(row)
        scored = [r for r in rows if "parallel_nll" in r]
        case = {"rc": rc, "seconds": round(elapsed), "hosts": len(hosts),
                "same_calibration": sha(directory / "calibration.json") == sha(reference / "calibration.json"),
                "scored": len(scored), "max_abs_diff": max((r["abs_diff"] for r in scored), default=None),
                "all_profiles_same": all(r["same_profile"] for r in rows if r["same_profile"] is not None),
                "candidates": rows}
        summary["cases"][name] = case
        core.save(EXP / "SUMMARY.json", summary)
        print(name, {k: v for k, v in case.items() if k != "candidates"}, flush=True)


if __name__ == "__main__":
    main()
