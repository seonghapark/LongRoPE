"""Verify the 400-step 20B YaRN PG19 schedule through step 50, then resume to 60."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import measure_20b as measurement

wave, serial, core = measurement.wave, measurement.serial, measurement.core
STAGE = ("20b", "independent", 131072)
INDEX = serial.STAGES.index(STAGE)
WRAPPER = Path(__file__).with_name("job_stability_128k.sh").resolve()
FAILURE = re.compile(r"DistStoreError|out of memory|OUT_OF_RESOURCES|"
                     r"SIGSEGV|segmentation fault|Traceback", re.I)


def build(root, hosts, target):
    config, steps = wave.fixed_schedule(STAGE, nodes=8)
    if steps != 400 or config["world_size"] != 64 or config["gbs"] * STAGE[2] != 4_194_304:
        raise ValueError(f"Unexpected stability schedule: {config}, steps={steps}")
    cmd, env, cwd = serial.training_command(
        "yarn", INDEX, hosts, 31480, root, slot_nodefile=True,
        schedule=(config, steps), loss_budget=None, dataset="PG19")
    cmd.extend(("--metrics.log_freq", "1", "--checkpoint.no-last_save_model_only",
                "--checkpoint.keep_every_n_steps", "50", "--checkpoint.purge_before_milestone",
                "--checkpoint.async_mode", "disabled"))
    if target == 60:
        cmd.extend(("--checkpoint.load_step", "50"))
    env["AGPT_DIAGNOSTIC_STOP_STEP"] = str(target)
    return cmd, env, cwd


def evidence(log, run, start, target, rc):
    result = wave.training_evidence(log, run, target, rc, loss_budget=None)
    metrics, starts, errors = {}, set(), set()
    with log.open(errors="replace") as stream:
        for line in stream:
            line = measurement.ANSI.sub("", line)
            if match := measurement.METRIC.search(line):
                step, _, _, memory, *_ = match.groups()
                step, memory = int(step), float(memory)
                metrics[step] = max(memory, metrics.get(step, 0))
            if match := re.search(r"Training starts at step (\d+)", line):
                starts.add(int(match[1]))
            if match := FAILURE.search(line):
                errors.add(match[0])
    result.update(expected_start=start, observed_start_steps=sorted(starts),
                  missing_steps=sorted(set(range(start, target + 1)) - metrics.keys()),
                  peak_reserved_gib_by_step=metrics, error_signatures=sorted(errors))
    if starts != {start} or result["missing_steps"] or errors:
        result["status"] = "failed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=int, choices=(50, 60))
    args = parser.parse_args()
    root = args.root.resolve()
    root.relative_to(serial.HOME / "experiments")
    target = args.target
    _, _, run, _ = serial.stage_paths("yarn", INDEX, root)
    job = os.environ["PBS_JOBID"]
    start = 1 if target == 50 else 51
    if target == 50 and run.exists():
        raise FileExistsError(run)
    if target == 60:
        prior = json.loads((root / "result-50.json").read_text())
        if prior["status"] != "clean" or max(core.checkpoints(run), default=0) != 50:
            raise RuntimeError("Resume requires a passing step-50 test and its DCP")
    hosts = root / "logs" / f"{job}.hosts"
    nodefile = Path(os.environ["PBS_NODEFILE"])
    hosts.write_text("\n".join(dict.fromkeys(nodefile.read_text().split())) + "\n")
    deadline = time.monotonic() + wave.allocation_seconds(job, 24 * 3600 - 300)
    for key in tuple(os.environ):
        if key.startswith("AGPT_"):
            del os.environ[key]
    cmd, env, cwd = build(root, hosts, target)
    log = run / f"train-through-{target}.log"
    rc = wave.execute(cmd, log, deadline, env=env, cwd=cwd,
                      header="MPI_LAUNCH world_size=64 nodes=8 ranks_per_node=8")
    result = evidence(log, run, start, target, rc)
    result.update(job=job, log=str(log))
    receipt = root / f"result-{target}.json"
    core.save(receipt, result)
    if result["status"] != "clean":
        raise RuntimeError(f"Stability test failed: {receipt}")
    if target == 50:
        queued = subprocess.run(
            ["qsub", "-N", "pg19_stable_60", "-o", str(root / "logs/phase60.pbs.log"),
             "-W", f"depend=afterok:{job}",
             "-v", f"STABILITY_ROOT={root},STABILITY_TARGET=60", str(WRAPPER)],
            capture_output=True, text=True)
        successor = queued.stdout.strip()
        if queued.returncode or not re.fullmatch(r"\d+\.[\w.-]+", successor):
            result["submission_error"] = queued.stderr.strip() or f"Unexpected response: {successor!r}"
            core.save(receipt, result)
            raise RuntimeError(result["submission_error"])
        result["resume_job"] = successor
        core.save(receipt, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())