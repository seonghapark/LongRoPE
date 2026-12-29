"""20B 128K at 8 nodes x 8 ranks per slot: default vs chunked cross-entropy (2026-12-13).

The 4-node 20B 128K run (job 9198653) died in step 2 with
UR_RESULT_ERROR_OUT_OF_RESOURCES in the CE backward. Production now uses
8 nodes per 20B slot (plan slot_nodes). This 16-node debug-scaling job runs the
production command for 20B 128K twice side by side, 8 nodes each:
  A: --config agpt_20b_yarn            (unchanged, default CE)
  B: --config agpt_20b_yarn_chunkedce  (ChunkedLossWrapper, num_chunks=8)
Checkpoint interval 1 / keep_latest_k 2 as in measure_20b.py. Step 2 is the
first step with AdamW states, i.e. the step that failed at 4 nodes.

    measure_128k_8n.py ROOT_A ROOT_B SECONDS OUT
    measure_128k_8n.py ROOT_A ROOT_B --dry-run
"""

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_20b as m  # noqa: E402  (also puts LongRoPE/ on sys.path)

wave, serial, core = m.wave, m.serial, m.core
INDEX = next(i for i, s in enumerate(serial.STAGES) if s == ("20b", "independent", 131072))
SPECS = (("default_ce", "agpt_20b_yarn"), ("chunked_ce", "agpt_20b_yarn_chunkedce"))
LEG_SECONDS = 24 * 3600 - wave.LEG_END_MARGIN


def command_for(root, hostfile, port, config_name):
    stage, run, config, steps, command, env, cwd = m.build(root, INDEX, hostfile, port)
    i = command.index("--config")
    if command[i + 1] != "agpt_20b_yarn":
        raise ValueError(f"Unexpected base config {command[i + 1]!r}")
    command[i + 1] = config_name
    if config["nodes"] != 8:
        raise ValueError(f"{root} is not an 8-node slot plan: {config}")
    return stage, run, config, steps, command, env, cwd


def main():
    roots = [Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()]
    dry = sys.argv[3] == "--dry-run"
    if dry:
        hosts = [f"dryhost{i}" for i in range(16)]
    else:
        seconds, out = float(sys.argv[3]), Path(sys.argv[4])
        deadline = time.monotonic() + seconds
        hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    if len(hosts) != 16:
        raise ValueError(f"Expected 16 hosts, got {len(hosts)}")
    procs = {}
    for k, ((label, config_name), root) in enumerate(zip(SPECS, roots)):
        hostfile = (Path("/tmp") if dry else root / "logs") / f"measure_128k_{label}.hosts"
        hostfile.write_text("\n".join(hosts[8 * k:8 * (k + 1)]) + "\n")
        if dry:
            import prolong_data
            saved = prolong_data.stage_seed
            prolong_data.stage_seed = lambda run, dataset="prolong": 811700880
            try:
                stage, run, config, steps, command, env, cwd = command_for(root, hostfile, 31400 + k, config_name)
            finally:
                prolong_data.stage_seed = saved
            print(f"== {label}: {root.name} config="
                  f"{ {key: config[key] for key in ('nodes', 'world_size', 'tp', 'cp', 'fsdp', 'gbs', 'gradient_accumulation')} }"
                  f" AGPT_FSDP_TP_SYNC={env.get('AGPT_FSDP_TP_SYNC')}\n   {' '.join(command[:8])} ... "
                  f"--config {command[command.index('--config') + 1]} ... {' '.join(command[-14:])}")
            continue
        remaining = max(1, int(deadline - time.monotonic()))
        stage, run, config, steps, command, env, cwd = command_for(root, hostfile, 31400 + k, config_name)
        run.mkdir(parents=True, exist_ok=True)
        stream = (run / "train.log").open("x")
        print(f"MPI_LAUNCH world_size={config['world_size']} nodes={config['nodes']} "
              f"ranks_per_node={config['ranks_per_node']}", file=stream)
        print("$", *command, file=stream, flush=True)
        procs[label] = (subprocess.Popen(["timeout", "--kill-after=30", str(remaining), *command],
                                         env=env, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True), stream, run, config, steps)
        print(f"{time.strftime('%H:%M:%S')} launched {label} ({config_name}) on {hosts[8 * k]}.. "
              f"(timeout {remaining} s)", flush=True)
        time.sleep(m.STAGGER)
    if dry:
        return 0
    summary, lines = {}, []
    for label, (proc, stream, run, config, steps) in procs.items():
        rc = proc.wait()
        stream.close()
        r = m.summarize_log(run / "train.log", config, steps)
        r["exit_code"] = rc
        for key in [k for k in r if k.startswith("interval")]:
            del r[key]  # 3 h / 4-node estimates from measure_20b do not apply here
        compute = r["step_seconds_compute"] or r["first_step_seconds_after_load"]
        if compute:
            save = (sorted(r["dcp_save_seconds"]) or [0])[len(r["dcp_save_seconds"]) // 2]
            usable = LEG_SECONDS - (r["startup_to_load_done_seconds"] or 0) - 300
            for interval in (1, 5):
                per_step = compute + save / interval
                legs = -(-steps // max(1, int(usable // per_step)))
                r[f"interval{interval}_24h"] = dict(seconds_per_step=round(per_step, 1),
                                                    steps_per_leg=int(usable // per_step), legs_for_400=legs,
                                                    node_hours_for_400=round(legs * 24 * 8, 1),
                                                    training_hours_for_400=round(steps * per_step / 3600, 1))
        summary[label] = r
        lines.append(f"{label}: exit {rc} | steps {r['logged_steps']} | hf_load {r['hf_load_seconds']} s | first step "
                     f"{r['first_step_seconds_after_load']} s | deltas {r['step_deltas_seconds']} | save "
                     f"{r['dcp_save_seconds']} | peak mem {r['peak_memory_gib']} GiB ({r['peak_memory_pct']}%) | "
                     f"grad {r['grad_norms']} | loss {r['losses']} | errors {r['errors']}")
        for key in ("interval1_24h", "interval5_24h"):
            if key in r:
                lines.append(f"    {key}: {r[key]}")
    out.mkdir(parents=True, exist_ok=True)
    core.save(out / "SUMMARY_128k_8n.json", summary)
    (out / "SUMMARY_128k_8n.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
