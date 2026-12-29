"""Compare 20B YaRN PG19 16K weight-load paths on 8 nodes x 8 ranks each (2026-12-16).

Phase 1 (concurrent): hf_a1 = original HF safetensors (Lustre stripe 1) vs
hf_stripe = the same files copied with stripe 16; hf_stripe also exports the
loaded weights as a model-only step-0 DCP. Phase 2 (concurrent): hf_a2 =
original HF again vs dcp = that step-0 DCP. Every run stops after step 1 with
the same seeds, so equal step-1 loss shows all paths load the same weights.

    load_compare.py ROOT            (in the 16-node PBS job)
    load_compare.py ROOT --dry-run  (print the four commands)
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import measure_20b as measurement

wave, serial, core = measurement.wave, measurement.serial, measurement.core
STAGE = ("20b", "shared", 16384)
INDEX = serial.STAGES.index(STAGE)
STRIPED = core.BASE / "agpt-20b-v2-512n-step-4000-safetensors-stripe16"
TEMPLATE = serial.HOME / "experiments/pg19_20b128k_8n_ce_20261213"
PHASES = ((("hf_a1", None), ("hf_stripe", "export")), (("hf_a2", None), ("dcp", "dcp")))
PHASE_DEADLINES = (1560, 3240)  # seconds after job start


def prepare(root):
    """Four isolated plan roots sharing the template's prebuilt PG19 cache."""
    for name in ("hf_a1", "hf_stripe", "hf_a2", "dcp"):
        exp = root / name
        (exp / "yarn/runs").mkdir(parents=True)
        (exp / "logs").mkdir()
        shutil.copy2(TEMPLATE / "plan.json", exp / "plan.json")
        shutil.copy2(TEMPLATE / "yarn/plan.json", exp / "yarn/plan.json")
        (exp / "datasets").symlink_to((TEMPLATE / "datasets").resolve(), target_is_directory=True)


def build(exp, hosts, port, mode):
    schedule = wave.fixed_schedule(STAGE, nodes=8)
    cmd, env, cwd = serial.training_command(
        "yarn", INDEX, hosts, port, exp, slot_nodefile=True,
        schedule=schedule, loss_budget=None, dataset="PG19")
    cmd.extend(("--metrics.log_freq", "1"))
    env["AGPT_DIAGNOSTIC_STOP_STEP"] = "1"
    if mode == "export":
        cmd[cmd.index("--hf_assets_path") + 1] = str(STRIPED)
        env["AGPT_DIAGNOSTIC_SAVE_INITIAL_DCP"] = "1"
    return schedule[0], cmd, env, cwd


def run_dir(exp):
    return serial.stage_paths("yarn", INDEX, exp)[2]


def summarize(log, rc):
    loads, starts, steps, saves, errors = [], [], {}, [], set()
    first = None
    with log.open(errors="replace") as stream:
        for raw in stream:
            line = measurement.ANSI.sub("", raw)
            t = measurement.stamp(line)
            first = first or t
            if (m := measurement.LOAD.search(line)):
                loads.append(float(m.group(1)))
            elif (m := measurement.SAVE.search(line)):
                saves.append(float(m.group(1)))
            elif "Training starts at step" in line and t:
                starts.append(t)
            elif (m := measurement.METRIC.search(line)) and t:
                steps.setdefault(int(m.group(1)), (t, m.group(2), m.group(3), float(m.group(4))))
            for word in measurement.ERRORS:
                if word.lower() in line.lower():
                    errors.add(word)
    step1 = steps.get(1)
    return dict(exit_code=rc, load_seconds_max_rank=max(loads, default=None),
                load_seconds_min_rank=min(loads, default=None),
                launch_to_train_start_s=round(max(starts) - first, 1) if starts and first else None,
                step1_seconds=round(step1[0] - max(starts), 1) if step1 and starts else None,
                step1_loss=step1[1] if step1 else None, step1_grad_norm=step1[2] if step1 else None,
                step1_mem_gib=step1[3] if step1 else None,
                dcp_save_seconds=max(saves, default=None), errors=sorted(errors))


def main():
    root = Path(sys.argv[1]).resolve()
    root.relative_to(serial.HOME / "experiments")
    dry = sys.argv[2:] == ["--dry-run"]
    if not (root / "hf_a1").exists():
        prepare(root)
    if dry:
        hosts = root / "dry.hosts"
        hosts.write_text("".join(f"dryhost{i}\n" for i in range(8)))
        with patch("prolong_data.stage_seed", return_value=811700880):
            for phase in PHASES:
                for name, mode in phase:
                    config, cmd, env, _ = build(root / name, hosts, 31500, mode)
                    extra = {k: v for k, v in env.items() if k.startswith("AGPT_DIAGNOSTIC")}
                    print(name, config["world_size"], cmd[cmd.index("--hf_assets_path") + 1], extra)
        return 0
    start = time.monotonic()
    nodes = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    if len(nodes) != 16:
        raise ValueError(f"Expected 16 nodes, got {len(nodes)}")
    summary = {"job": os.environ["PBS_JOBID"]}
    for p, phase in enumerate(PHASES):
        deadline = start + PHASE_DEADLINES[p]
        procs = []
        for k, (name, mode) in enumerate(phase):
            exp = root / name
            if mode == "dcp":
                source = run_dir(root / "hf_stripe") / "checkpoint/step-0"
                if not (source / ".metadata").is_file():
                    summary[name] = {"skipped": f"no step-0 DCP at {source}"}
                    continue
                (run_dir(exp) / "checkpoint").mkdir(parents=True)
                (run_dir(exp) / "checkpoint/step-0").symlink_to(source, target_is_directory=True)
            hosts = root / f"{name}.hosts"
            hosts.write_text("\n".join(nodes[8 * k:8 * k + 8]) + "\n")
            config, cmd, env, cwd = build(exp, hosts, 31500 + 10 * p + k, mode)
            log = run_dir(exp) / "train.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            stream = log.open("x")
            print(f"MPI_LAUNCH world_size={config['world_size']} nodes=8 ranks_per_node=8", file=stream)
            print("$", *cmd, file=stream, flush=True)
            remaining = max(60, int(deadline - time.monotonic()))
            procs.append((name, log, stream, subprocess.Popen(
                ["timeout", "--kill-after=30", str(remaining), *cmd], env=env, cwd=cwd,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)))
            print(f"{time.strftime('%H:%M:%S')} phase {p + 1} launched {name}", flush=True)
        for name, log, stream, proc in procs:
            rc = proc.wait()
            stream.close()
            summary[name] = summarize(log, rc)
            print(name, json.dumps(summary[name]), flush=True)
        core.save(root / "SUMMARY.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
