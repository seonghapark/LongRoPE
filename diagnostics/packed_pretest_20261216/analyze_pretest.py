"""Summarize a packed pre-test leg (stdlib only; run with python3 -I).

Usage: analyze_pretest.py EXPERIMENT_ROOT [JOB_ID]
Reads summary-packed-JOB.json / allocation-packed-JOB.json, each launched slot's
run result.json and train-JOB.log, and projects 400-step legs for 12 h prod jobs.
"""

import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

STAGES = [("2b", "shared", 16384), ("2b", "independent", 32768), ("2b", "independent", 65536),
          ("2b", "independent", 131072), ("20b", "shared", 16384), ("20b", "independent", 32768),
          ("20b", "independent", 65536), ("20b", "independent", 131072)]
METHODS = ("yarn", "longrope")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r"^\[titan\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})")
METRIC = re.compile(r"\bstep:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)\s+memory:\s*([\d.]+)GiB\(([\d.]+)%\)")
SAVE = re.compile(r"Finished saving the checkpoint in ([\d.]+) seconds")
LOAD = re.compile(r"Finished loading the checkpoint in ([\d.]+) seconds")
ERRORS = ("out of memory", "OUT_OF_RESOURCES", "OUT_OF_DEVICE_MEMORY", "Traceback",
          "DistStoreError", "Segmentation fault", "FSDP_TP_SYNC")
LEG_SECONDS = 12 * 3600 - 300  # prod small walltime minus LEG_END_MARGIN
STEPS, INTERVAL = 400, 5


def stamp(line):
    match = STAMP.match(line)
    return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp() if match else None


def parse(log):
    steps, saves, loads, errors = {}, {}, [], {}
    first = load_done = None
    with log.open(errors="replace") as stream:
        for raw in stream:
            line = ANSI.sub("", raw)
            t = stamp(line)
            if t is not None and first is None:
                first = t
            if (m := METRIC.search(line)):
                entry = steps.setdefault(int(m.group(1)), dict(t=t, loss=m.group(2), grad=m.group(3), mem=0.0, pct=0.0))
                if t is not None and (entry["t"] is None or t < entry["t"]):
                    entry["t"] = t
                entry["mem"], entry["pct"] = max(entry["mem"], float(m.group(4))), max(entry["pct"], float(m.group(5)))
            elif (m := SAVE.search(line)):
                key = round(t) if t else len(saves)
                saves[key] = max(saves.get(key, 0.0), float(m.group(1)))
            elif (m := LOAD.search(line)):
                loads.append(float(m.group(1)))
                load_done = max(load_done or 0, t or 0)
            for word in ERRORS:
                if word.lower() in line.lower():
                    errors[word] = errors.get(word, 0) + 1
    ordered = sorted(steps)
    wall = [(s, steps[s]["t"]) for s in ordered if steps[s]["t"] is not None]
    deltas = [b[1] - a[1] for a, b in zip(wall, wall[1:]) if b[0] == a[0] + 1]
    steady = deltas[1:] if len(deltas) > 2 else deltas
    save_list = [saves[k] for k in sorted(saves)]
    return dict(
        logged_steps=f"{ordered[0]}-{ordered[-1]}" if ordered else "none",
        startup_to_load_s=round(load_done - first) if load_done and first else None,
        hf_load_s=round(max(loads)) if loads else None,
        first_step_after_load_s=round(wall[0][1] - load_done) if wall and load_done else None,
        median_step_s=round(statistics.median(steady), 1) if steady else None,
        min_step_s=round(min(steady), 1) if steady else None,
        dcp_save_s=[round(x) for x in save_list],
        peak_mem_gib=max((e["mem"] for e in steps.values()), default=None),
        peak_mem_pct=max((e["pct"] for e in steps.values()), default=None),
        nonfinite=[s for s in ordered if not all(map(_finite, (steps[s]["loss"], steps[s]["grad"])))],
        first_losses=[steps[s]["loss"] for s in ordered[:3]], log_matches=errors)


def _finite(text):
    try:
        value = float(text)
    except ValueError:
        return False
    return value == value and abs(value) != float("inf")


def project(info):
    step, saves = info["median_step_s"], info["dcp_save_s"]
    if not step:
        return None
    # median step deltas already exclude most save spikes; add the save cost per interval
    save = statistics.median(saves) if saves else 0.0
    per_step = step + save / INTERVAL
    overhead = (info["startup_to_load_s"] or 0) + 420  # launch stagger of a full packed leg
    committed = int((LEG_SECONDS - overhead) // per_step)
    committed -= committed % INTERVAL
    return dict(s_per_step_with_saves=round(per_step, 1), hours_400=round(STEPS * per_step / 3600, 1),
                steps_per_12h_leg=committed, legs_400=(-(-STEPS // committed) if committed else None))


def main():
    root = Path(sys.argv[1]).resolve()
    summary_path = root / (f"summary-packed-{sys.argv[2]}.json" if len(sys.argv) > 2 else "summary-packed.json")
    summary = json.loads(summary_path.read_text())
    job = summary["job"]
    allocation = json.loads((root / f"allocation-packed-{job}.json").read_text())
    print(f"job {job}  finished {summary['finished']}")
    print(f"initial {allocation['slot_ids']} nodes {allocation['slot_nodes']} idle {allocation['idle_hosts']}")
    for key in ("slot_ids", "slot_exit_codes", "backfilled_slots", "deferred_slots", "pending_slots",
                "failed_slots", "next_job", "successor_command"):
        print(f"  {key}: {summary.get(key)}")
    for slot in summary["slot_ids"]:
        method, stage = METHODS[slot % 2], STAGES[slot // 2]
        tag = "_".join(map(str, stage))
        run = root / method / "runs" / tag
        result = json.loads((run / "result.json").read_text()) if (run / "result.json").is_file() else {}
        log = run / f"train-{job}.log"
        print(f"\n== slot {slot} {method} {tag}: nodes {summary['slot_nodes'].get(str(slot))} "
              f"status {result.get('status')} rc {result.get('exit_code')} ckpt {result.get('checkpoint_step')} "
              f"GAS {result.get('gradient_accumulation_steps')} topo {result.get('launch_topology')}")
        if not log.is_file():
            print(f"   no {log.name}")
            continue
        info = parse(log)
        for key, value in info.items():
            print(f"   {key}: {value}")
        print(f"   projection: {project(info)}")


if __name__ == "__main__":
    main()
