"""HF-export vs DCP initial weights for a cumulative stage (2026-12-17).

YaRN 2B cumulative 32K trains a few steps twice on the same 2 nodes: once from
the verified HF export of the PG19 chain's YaRN 2B 16K (step 400, the current
path) and once from that run's step-400 DCP through checkpoint/step-0
(prolong_wave.seed_initial_checkpoint, the new chain path). Same data seed and
layout; per-step loss and grad norm must match. Scratch roots under
experiments/dcp_init_equiv_20261217; writes SUMMARY.json there.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HOME = Path("/lus/flare/projects/datascience/seonghapark/LongRoPE")
sys.path[:0] = [str(HOME), str(HOME / "runtime")]
import prolong_wave as wave  # noqa: E402

core, serial = wave.core, wave.serial
SRC = HOME / "experiments/pg19_capacity_4x16_400_20261213/yarn"
EXP = HOME / "experiments/dcp_init_equiv_20261217"
PARENT = ("2b", "shared", 16384)
METRIC = re.compile(r"\bstep:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)")
LOADED = re.compile(r"Finished loading the checkpoint in ([0-9.]+) seconds")
BUDGET = 1300


def make(name):
    experiment = EXP / name
    root = experiment / "yarn"
    (root / "runs").mkdir(parents=True)
    (root / "logs").mkdir()
    (experiment / "logs").mkdir()
    (root / f"models/{core.tag(PARENT)}").mkdir(parents=True)
    (root / f"models/{core.tag(PARENT)}/step-400").symlink_to(SRC / "models/2b_shared_16384/step-400")
    core.save(root / "plan.json", {"steps": 400, "milestone_count": 8, "dataset": "PG19"})
    core.save(experiment / "plan.json", {"dataset": "PG19"})
    return experiment


def main():
    EXP.mkdir(exist_ok=True)
    variants = os.environ.get("EQUIV_VARIANTS", "hf,dcp").split(",")
    hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    hostfile = EXP / "hosts"
    hostfile.write_text("\n".join(hosts) + "\n")
    schedule = wave.fixed_schedule(serial.STAGES[wave.SECOND], len(hosts))
    summary = {"job": os.environ.get("PBS_JOBID"), "hosts": hosts,
               "layout": {k: schedule[0][k] for k in ("nodes", "world_size", "tp", "cp", "fsdp", "gbs",
                                                       "gradient_accumulation")}, "runs": {}}
    if (EXP / "SUMMARY.json").exists():  # keep results of variants run by an earlier job
        summary["runs"] = json.loads((EXP / "SUMMARY.json").read_text())["runs"]
    source_dcp = core.checkpoints(SRC / "runs/2b_shared_16384")[400]
    for name, init in (("hf", None), ("dcp", source_dcp)):
        if name not in variants:
            continue
        experiment = make(name)
        if name == "dcp":
            (experiment / "datasets").symlink_to(EXP / "hf/datasets", target_is_directory=True)
        run = serial.stage_paths("yarn", wave.SECOND, experiment)[2]
        command, env, cwd = serial.training_command(
            "yarn", wave.SECOND, hostfile, 29500, experiment, slot_nodefile=True,
            schedule=schedule, loss_budget=None, dataset="PG19")
        if init is not None:  # after training_command, as in prolong_wave.train()
            wave.seed_initial_checkpoint(run, init)
        command.extend(("--metrics.log_freq", "1"))
        run.mkdir(parents=True, exist_ok=True)
        log = run / "train.log"
        started = time.time()
        with log.open("w") as stream:
            rc = subprocess.run(["timeout", "--kill-after=30", str(BUDGET), *command], env=env, cwd=cwd,
                                stdout=stream, stderr=subprocess.STDOUT).returncode
        steps, loads = {}, []
        for line in log.read_text(errors="replace").splitlines():
            metric = METRIC.search(re.sub(r"\x1b\[[0-9;]*m", "", line))
            if metric and int(metric.group(1)) not in steps:
                steps[int(metric.group(1))] = (float(metric.group(2)), float(metric.group(3)))
            loaded = LOADED.search(line)
            if loaded:
                loads.append(float(loaded.group(1)))
        summary["runs"][name] = {"rc": rc, "seconds": round(time.time() - started),
                                 "init": str(init) if init else "HF export",
                                 "load_seconds_max": max(loads, default=None), "loads": len(loads),
                                 "steps": {str(k): v for k, v in sorted(steps.items())}}
        core.save(EXP / "SUMMARY.json", summary)
        print(name, summary["runs"][name], flush=True)
    a, b = summary["runs"]["hf"]["steps"], summary["runs"]["dcp"]["steps"]
    common = sorted(set(a) & set(b), key=int)
    summary["compared_steps"] = common
    summary["max_loss_diff"] = max((abs(a[k][0] - b[k][0]) for k in common), default=None)
    summary["max_grad_norm_diff"] = max((abs(a[k][1] - b[k][1]) for k in common), default=None)
    core.save(EXP / "SUMMARY.json", summary)
    print("compared", common, "max loss diff", summary["max_loss_diff"],
          "max grad-norm diff", summary["max_grad_norm_diff"], flush=True)


if __name__ == "__main__":
    main()
