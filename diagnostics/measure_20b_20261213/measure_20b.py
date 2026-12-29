"""Measure the 20B base stages at the production 8-ppn fixed schedule (2026-12-13).

One 16-node debug-scaling job runs the four 20B YaRN base stages (shared 16K,
independent 32K/64K/128K) concurrently, 4 nodes x 8 ranks each, with exactly
the production command (prolong_serial.training_command + wave_schedule +
the milestone flags prolong_wave.train adds), except --checkpoint.interval 1
and --checkpoint.keep_latest_k 2 so that a DCP save is measured even at 128K.
Output: s/step, peak memory, DCP save time, HF load time, OOM/traceback flags,
and leg/node-hour estimates for 400 steps -> SUMMARY.json / SUMMARY.txt.

    measure_20b.py ROOT SECONDS OUT          (in the PBS job)
    measure_20b.py ROOT --dry-run            (print commands only)
    measure_20b.py ROOT --summarize OUT      (re-parse logs)
"""

import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # LongRoPE/
import prolong_wave as wave  # noqa: E402

serial, core = wave.serial, wave.core
METHOD = "yarn"
STAGE_IDS = [i for i, s in enumerate(serial.STAGES) if s[0] == "20b" and s[1] != "cumulative"]
NODES_PER_STAGE = 4
STAGGER = 20
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r"^\[titan\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})")
METRIC = re.compile(r"\bstep:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)\s+memory:\s*([\d.]+)GiB\(([\d.]+)%\)"
                    r"(?:\s+tps:\s*([\d,]+))?(?:\s+tflops:\s*([\d.]+))?(?:\s+mfu:\s*([\d.]+)%)?")
SAVE = re.compile(r"Finished saving the checkpoint in ([\d.]+) seconds")
LOAD = re.compile(r"Finished loading the checkpoint in ([\d.]+) seconds")
ERRORS = ("out of memory", "OUT_OF_DEVICE_MEMORY", "Traceback", "DistStoreError", "Segmentation fault")


def build(root, index, hostfile, port):
    stage = serial.STAGES[index]
    method_root, _, run, _ = serial.stage_paths(METHOD, index, root)
    schedule, budget = wave.wave_schedule(root, method_root, stage)
    config, steps = schedule
    command, env, cwd = serial.training_command(
        METHOD, index, hostfile, port, root, slot_nodefile=True,
        schedule=schedule, loss_budget=budget, dataset="PG19")
    command[command.index("--checkpoint.interval") + 1] = "1"
    command[command.index("--checkpoint.keep_latest_k") + 1] = "2"
    command.extend(("--metrics.log_freq", "1", "--checkpoint.no-last_save_model_only"))
    milestones = core.milestones(method_root, stage)
    if len(milestones) > 1:
        command.extend(("--checkpoint.keep_every_n_steps", str(milestones[0]),
                        "--checkpoint.purge_before_milestone", "--checkpoint.async_mode", "disabled"))
    return stage, run, config, steps, command, env, cwd


def stamp(line):
    match = STAMP.match(line)
    return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp() if match else None


def summarize_log(log, config, steps):
    steps_seen, saves, loads, errors = {}, [], [], {}
    first_line = load_done = None
    with log.open(errors="replace") as stream:
        for raw in stream:
            line = ANSI.sub("", raw)
            t = stamp(line)
            if t is not None and first_line is None:
                first_line = t
            if (m := METRIC.search(line)):
                step = int(m.group(1))
                entry = steps_seen.setdefault(step, {"t": t, "loss": m.group(2), "grad_norm": m.group(3),
                                                     "mem_gib": 0.0, "mem_pct": 0.0, "tps": None, "mfu": None})
                entry["t"] = min(x for x in (entry["t"], t) if x is not None) if t else entry["t"]
                entry["mem_gib"] = max(entry["mem_gib"], float(m.group(4)))
                entry["mem_pct"] = max(entry["mem_pct"], float(m.group(5)))
                if m.group(6):
                    entry["tps"] = int(m.group(6).replace(",", ""))
                if m.group(8):
                    entry["mfu"] = float(m.group(8))
            elif (m := SAVE.search(line)):
                saves.append((t, float(m.group(1))))
            elif (m := LOAD.search(line)):
                loads.append(float(m.group(1)))
                load_done = max(load_done or 0, t or 0)
            for word in ERRORS:
                if word.lower() in line.lower():
                    errors[word] = errors.get(word, 0) + 1
    # one save event per distinct second-bucket; per event take the slowest rank
    events = {}
    for t, seconds in saves:
        key = round(t) if t else len(events)
        events[key] = max(events.get(key, 0), seconds)
    save_times = [events[k] for k in sorted(events)]
    ordered = sorted(steps_seen)
    wall = {s: steps_seen[s]["t"] for s in ordered if steps_seen[s]["t"]}
    deltas = [wall[b] - wall[a] for a, b in zip(ordered, ordered[1:]) if a in wall and b in wall]
    median_save = statistics.median(save_times) if save_times else 0.0
    steady = deltas[1:] if len(deltas) > 1 else deltas  # step 2->3 onward if available
    step_with_save = statistics.median(steady) if steady else None
    step_compute = step_with_save - median_save if step_with_save else None
    first_step = (wall[ordered[0]] - load_done) if ordered and load_done and ordered[0] in wall else None
    result = dict(
        world_size=config["world_size"], ranks_per_node=config["ranks_per_node"],
        tp=config["tp"], cp=config["cp"], fsdp=config.get("fsdp"), gbs=config["gbs"],
        gradient_accumulation=config.get("gradient_accumulation"), planned_steps=steps,
        logged_steps=ordered, hf_load_seconds=max(loads) if loads else None,
        startup_to_load_done_seconds=(load_done - first_line) if load_done and first_line else None,
        first_step_seconds_after_load=first_step, step_deltas_seconds=[round(d, 1) for d in deltas],
        step_seconds_incl_save_interval1=step_with_save, dcp_save_seconds=save_times,
        step_seconds_compute=step_compute,
        peak_memory_gib=max((e["mem_gib"] for e in steps_seen.values()), default=None),
        peak_memory_pct=max((e["mem_pct"] for e in steps_seen.values()), default=None),
        grad_norms=[steps_seen[s]["grad_norm"] for s in ordered],
        losses=[steps_seen[s]["loss"] for s in ordered],
        mfu_pct=[steps_seen[s]["mfu"] for s in ordered], errors=errors,
    )
    if step_compute:
        leg = wave.CAPACITY_RUN_SECONDS - 2 * STAGGER * 4  # pair offsets in an 8-node group
        overhead = (result["startup_to_load_done_seconds"] or 0) + (first_step or step_compute) - step_compute
        for interval in (1, 5):
            per_step = step_compute + median_save / interval
            usable = leg - overhead - 120  # leg-end margin before the deadline kill
            steps_per_leg = max(0, int(usable // per_step))
            committed = steps_per_leg - steps_per_leg % interval
            result[f"interval{interval}"] = dict(
                seconds_per_step=round(per_step, 1), steps_per_leg=steps_per_leg,
                committed_steps_per_leg=committed,
                legs_for_400=(-(-steps // committed) if committed else None),
                node_hours_for_400=(round(-(-steps // committed) * 3 * NODES_PER_STAGE, 1) if committed else None))
    return result


def summarize(root, out):
    summary = {}
    for k, index in enumerate(STAGE_IDS):
        stage = serial.STAGES[index]
        method_root, _, run, _ = serial.stage_paths(METHOD, index, root)
        config, steps = wave.wave_schedule(root, method_root, stage)[0]
        log = run / "train.log"
        summary[core.tag(stage)] = summarize_log(log, config, steps) if log.is_file() else {"error": "no log"}
    out.mkdir(parents=True, exist_ok=True)
    core.save(out / "SUMMARY.json", summary)
    lines = []
    for tag, r in summary.items():
        if "error" in r:
            lines.append(f"{tag}: {r['error']}")
            continue
        lines.append(f"{tag}: tp{r['tp']} cp{r['cp']} fsdp{r['fsdp']} gbs{r['gbs']} ga{r['gradient_accumulation']} "
                     f"| steps {r['logged_steps']} | hf_load {r['hf_load_seconds']} s, startup {r['startup_to_load_done_seconds']} s, "
                     f"first step {r['first_step_seconds_after_load']} s | step deltas {r['step_deltas_seconds']} "
                     f"| DCP save {r['dcp_save_seconds']} s | compute/step {r['step_seconds_compute']} "
                     f"| peak mem {r['peak_memory_gib']} GiB ({r['peak_memory_pct']}%) | grad {r['grad_norms']} "
                     f"| errors {r['errors']}")
        for interval in (1, 5):
            if f"interval{interval}" in r:
                lines.append(f"    interval {interval}: {r[f'interval{interval}']}")
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "--summarize":
        return summarize(root, Path(sys.argv[3]))
    dry = sys.argv[2] == "--dry-run"
    if dry:
        hosts = [f"dryhost{i}" for i in range(NODES_PER_STAGE * len(STAGE_IDS))]
    else:
        seconds, out = float(sys.argv[2]), Path(sys.argv[3])
        deadline = time.monotonic() + seconds
        hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    if len(STAGE_IDS) != 4 or len(hosts) != NODES_PER_STAGE * len(STAGE_IDS):
        raise ValueError(f"Expected 4 20B stages and 16 hosts, got {STAGE_IDS} / {len(hosts)}")
    procs = {}
    for k, index in enumerate(STAGE_IDS):
        tag = core.tag(serial.STAGES[index])
        hostfile = (Path("/tmp") if dry else root / "logs") / f"measure_{tag}.hosts"
        hostfile.write_text("\n".join(hosts[NODES_PER_STAGE * k:NODES_PER_STAGE * (k + 1)]) + "\n")
        if dry:
            # training_command writes SAMPLING.json into the run dir; dry-run must not.
            import prolong_data
            prolong_data_stage_seed = prolong_data.stage_seed
            prolong_data.stage_seed = lambda run, dataset="prolong": 811700880
            try:
                stage, run, config, steps, command, env, cwd = build(root, index, hostfile, 31300 + k)
            finally:
                prolong_data.stage_seed = prolong_data_stage_seed
            delta = {key: env[key] for key in sorted(env) if key.startswith(("AGPT_", "LONGROPE", "TORCHTITAN", "HF_DATASETS", "PBS_NODEFILE", "MASTER"))}
            print(f"== {tag} config={ {key: config[key] for key in ('nodes', 'ranks_per_node', 'world_size', 'tp', 'cp', 'fsdp', 'gbs', 'gradient_accumulation')} } steps={steps}")
            print("   env:", delta, "\n   cwd:", cwd, "\n   cmd:", " ".join(command[:6]), "...", " ".join(command[16:]))
            continue
        remaining = max(1, int(deadline - time.monotonic()))
        stage, run, config, steps, command, env, cwd = build(root, index, hostfile, 31300 + k)
        run.mkdir(parents=True, exist_ok=True)
        log = run / "train.log"
        stream = log.open("x")
        print(f"MPI_LAUNCH world_size={config['world_size']} nodes={config['nodes']} "
              f"ranks_per_node={config['ranks_per_node']}", file=stream)
        print("$", *command, file=stream, flush=True)
        procs[tag] = (subprocess.Popen(["timeout", "--kill-after=30", str(remaining), *command],
                                       env=env, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True), stream)
        print(f"{time.strftime('%H:%M:%S')} launched {tag} on {hosts[NODES_PER_STAGE * k]}.. "
              f"(timeout {remaining} s)", flush=True)
        time.sleep(STAGGER)
    if dry:
        return 0
    codes = {}
    for tag, (proc, stream) in procs.items():
        codes[tag] = proc.wait()
        stream.close()
    print("exit codes:", codes, flush=True)
    summarize(root, out)
    core.save(out / "EXIT_CODES.json", codes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
