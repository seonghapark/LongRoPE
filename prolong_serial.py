"""Run the ProLong 10M sweep as a serial chain of PBS allocations."""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pg19_parallel as pg

HOME = pg.HOME
core = pg.core
STAGES = pg.STAGES
ROOT = HOME / "experiments/prolong_serial_10m_20261125"
DATA = HOME / "experiments/prolong128k/data/prolong"
PG19_DATA = core.BASE / "assets/hf/datasets/pg19/data"
BUDGET = 10_000_000
METHODS = ("yarn", "longrope")
# User decision 2026-12-18: save a DCP only every 50 steps, the milestone spacing
# of the 400-step fixed schedule, so every save is also a retained milestone
# (interval 5 cost ~30% at 64-node 20B: a ~70 s save per 5 steps of ~46 s). A
# leg that ends or crashes between saves loses the steps since the last one;
# prolong_wave.train() then resumes from that DCP (or from scratch).
# User decision 2026-12-23 (packed legs moved to 1 h, 256-node debug-scaling jobs):
# save at 15, 30, 45, 50, 65, 80, 95, 100, ... 395, 400, i.e. every 15 steps counted
# from the latest 50-step milestone (prolong_wave.train() passes
# --checkpoint.interval_from_milestone with keep_every_n_steps). A 1 h leg trains
# ~3,300 s; 15 steps of 20B 32K take ~2,655 s (177 s/step).
CHECKPOINT_INTERVAL = 15
# Extra early save (0 = none): a 20B run starting from HF loads for ~450-1,000 s,
# which can leave too little of a 1 h leg to reach step 15.
# 2026-12-24 (20B 32K back with pre_stream, HF init): leg 9253863 timeline from
# HF: loaded 6.2 min after launch, step 1 at 9.6 min, then ~172 s/step -> step 15
# at ~49.7 min, past the leg deadline (start + 60 min - 2 x LEG_END_MARGIN = 50
# min) once the 30 s launch stagger is added. Step 10 lands at ~38 min.
# Both values are defaults: a root's plan.json may set "checkpoint_interval" and
# "first_save_step" (prolong_wave.save_schedule; user decision 2026-12-25).
FIRST_SAVE_STEP = 10


def prolong_data(experiment=None):
    """ProLong data root: the experiment plan's 'data_path' if set, else the 512K conversion."""
    plan = Path(experiment) / "plan.json" if experiment is not None else None
    if plan is not None and plan.is_file():
        path = json.loads(plan.read_text()).get("data_path")
        if path is not None:
            return Path(path).resolve()
    return DATA


def layout(stage, nodes=4):
    config = pg.pg.topology(stage, nodes=nodes, steps=1)
    capacity = config["gbs"] * stage[2]
    return config, (BUDGET + capacity - 1) // capacity


def method_root(method):
    return ROOT / method


def stage_paths(method, index, experiment=None):
    root = method_root(method) if experiment is None else experiment / method
    stage = STAGES[index]
    tag = core.tag(stage)
    return root, stage, root / "runs" / tag, root / "profiles" / f"{tag}.json"


def submit(parent, method, index, action, *, bootstrap=False):
    queue, nodes = ("debug-scaling", 4) if action == "train" else ("debug", 1)
    dep = "afterany" if bootstrap else "afterok"
    result = subprocess.run(
        ["qsub", "-A", "AuroraGPT", "-q", queue, "-l", f"select={nodes}",
         "-l", "walltime=01:00:00", "-l", "filesystems=home:flare", "-j", "oe",
         "-N", f"prolong_{action}", "-o", str(ROOT / "logs"),
         "-W", f"depend={dep}:{parent}", "-v",
         f"PROLONG_METHOD={method},PROLONG_INDEX={index},PROLONG_ACTION={action},"
         f"PROLONG_PARENT={parent}", str(HOME / "job_prolong_serial.sh")],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(f"qsub failed: {result.stderr.strip()}")
    job = result.stdout.strip()
    if not re.fullmatch(r"\d+\.[\w.-]+", job):
        raise RuntimeError(f"Unexpected PBS job ID: {job!r}")
    state = dict(job=job, parent=parent, method=method, index=index, action=action)
    core.save(ROOT / "state.json", state)
    with (ROOT / "submissions.jsonl").open("a") as stream:
        stream.write(json.dumps(state) + "\n")
    print(json.dumps(state), flush=True)


def start(parent):
    if not re.fullmatch(r"\d+\.[\w.-]+", parent):
        raise ValueError("Expected a full PBS job ID")
    status = job_status(parent)
    if (status.get("Job_Name") != "prolong_yarn2b_16k"
            or status.get("queue") != "debug-scaling"
            or status["Resource_List"]["nodect"] != 4):
        raise ValueError("The first job must be the four-node debug-scaling YaRN stage")
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for marker in ("state.json", "DONE", "HALT"):
            if (ROOT / marker).exists():
                raise FileExistsError(ROOT / marker)
        (ROOT / "logs").mkdir(exist_ok=True)
        for method in METHODS:
            root = method_root(method)
            for folder in ("runs", "profiles", "search", "cache", "logs", "models", "data"):
                (root / folder).mkdir(parents=True, exist_ok=True)
            link = root / "data/prolong"
            if not link.is_symlink():
                link.symlink_to(DATA, target_is_directory=True)
            core.save(root / "plan.json", {
                "stages": STAGES, "steps": 26, "milestone_count": 1,
                "stage_steps": {core.tag(stage): layout(stage)[1] for stage in STAGES},
                "dataset": "prolong", "loss_tokens": BUDGET, "training_nodes": 4,
            })
        submit(parent, "yarn", 0, "adopt", bootstrap=True)


def job_status(job):
    result = subprocess.run(["qstat", "-xf", "-F", "json", job],
                            capture_output=True, check=True, text=True)
    return json.loads(result.stdout)["Jobs"][job]


def bootstrap(parent, run):
    first = HOME / f"experiments/prolong_yarn2b_shared_16384_10m_{parent.split('.')[0]}"
    training = first / "training"
    exit_status = job_status(parent).get("Exit_status")
    step = max(core.checkpoints(training), default=0)
    if exit_status == 0 and step == 26 and (first / "DONE").is_file():
        action = "export"
    elif exit_status == 124 and 0 < step < 26:
        action = "train"
    else:
        raise RuntimeError(f"First job {parent} did not finish cleanly; inspect {first}")
    run.symlink_to(training, target_is_directory=True)
    return action


def profile_ready(root, stage, profile):
    from longrope_profile import load

    parent = core.source(root, stage)
    if profile.exists():
        load(profile, source=parent, length=stage[2], searched=True)
        return True
    if stage[1] != "cumulative":
        for archive in ("pg19_longrope_seeded", "pg19_post50"):
            candidate = HOME / "experiments" / archive / "profiles" / profile.name
            if candidate.is_file():
                try:
                    load(candidate, source=parent, length=stage[2], searched=True)
                except ValueError:
                    continue
                shutil.copyfile(candidate, profile)
                return True
    return False


def training_command(method, index, hostfile, port, experiment, *, slot_nodefile=False,
                     schedule=None, loss_budget=BUDGET, dataset="prolong",
                     checkpoint_interval=CHECKPOINT_INTERVAL):
    from prolong_data import stage_seed

    root, stage, run, profile = stage_paths(method, index, experiment)
    size, _, length = stage
    config, steps = layout(stage) if schedule is None else schedule
    parent = core.source(root, stage)
    if dataset not in ("prolong", "PG19"):
        raise ValueError(f"Unsupported dataset: {dataset}")
    data = prolong_data(experiment) if dataset == "prolong" else PG19_DATA
    stage_seed_value = stage_seed(run, dataset=dataset)
    if stage_seed_value != 811700880:
        raise ValueError(f"Unexpected ProLong sampling seed: {stage_seed_value}")
    hosts = hostfile.read_text().split()
    if len(hosts) != config["nodes"] or len(set(hosts)) != config["nodes"]:
        raise ValueError(f"Expected {config['nodes']} distinct hosts in {hostfile}")
    launcher = pg.YARN_HOME if method == "yarn" else core.LAUNCH
    titan = launcher / "xpu_torchtitan"
    env = dict(os.environ, TORCHTITAN_ROOT=str(titan / "torchtitan_repo"),
               MASTER_ADDR=hosts[0], MASTER_PORT=str(port), AGPT_DATASET_NAME=dataset,
               AGPT_DATA_SEED=str(stage_seed_value),
               AGPT_CP_ROTATE_METHOD="alltoall" if size == "20b" else "allgather",
               HF_DATASETS_CACHE=str(experiment / "datasets"),
               # XPU/XCCL race fix (2026-12-12, diagnostics/step1_inf_20261211,
               # jobs 9195783/9196644): sync before FSDP2's post-backward TP
               # all-reduce of the SP norm-weight grads (tools/fsdp_tp_sync.py).
               # 2026-12-24 (user): "pre_stream" = current-stream synchronize
               # instead of the device-wide torch.xpu.synchronize() of "pre",
               # which triggered a use-after-free SIGSEGV in SYCL submit_barrier for
               # 20B 32K (CP 2) on 16 nodes (diagnostics/segv_cp2_20261223 rounds
               # 3-5). Same TP-race fix (diagnostics/tpsync_stream_20261224: 0/10
               # divergent runs vs 5/5 without a sync); no crash over 9 boundaries.
               AGPT_FSDP_TP_SYNC="pre_stream",
               # The site module sets 600 s; a rank that finishes its (HF) load
               # later than that aborts the whole slot (combined pre-test
               # 9223681, 2026-12-17). User decision 2026-12-17: 1800 s.
               MPIR_CVAR_PROGRESS_TIMEOUT="1800",
               # User decision 2026-12-24: skip the optimizer update of a step
               # whose grad norm is non-finite (trainer logs NONFINITE_SKIP).
               # 20B TP4 runs went NaN out of a normal step (YaRN 64K step 21,
               # LongRoPE 128K step 46); the NaN updates were applied, the
               # NaN step-50 milestone was saved and purged the good DCPs.
               AGPT_SKIP_NONFINITE="1")
    if loss_budget is None:
        env.pop("AGPT_LOSS_TOKEN_BUDGET", None)
    else:
        env["AGPT_LOSS_TOKEN_BUDGET"] = str(loss_budget)
    if slot_nodefile:
        env["PBS_NODEFILE"] = str(hostfile)
    env.pop("LONGROPE_PROFILE", None)
    if method == "longrope":
        env["LONGROPE_PROFILE"] = str(profile)
    command = [
        "mpiexec", "-n", str(config["world_size"]), "--ppn", str(config["ranks_per_node"]),
        "--hostfile", str(hostfile),
        "--cpu-bind", "none", "--envall", str(core.PYTHON), str(titan / "titan_train.py"),
        "--module", "agpt", "--config", f"agpt_{size}_yarn", "--hf_assets_path", str(parent),
        "--dump_folder", str(run), "--dataloader.dataset", dataset.lower(),
        "--dataloader.dataset_path", str(data), "--debug.seed", "1234",
        "--training.steps", str(steps), "--training.seq_len", str(length),
        "--training.local_batch_size", "1", "--training.global_batch_size", str(config["gbs"]),
        "--parallelism.tensor_parallel_degree", str(config["tp"]),
        "--parallelism.context_parallel_degree", str(config["cp"]),
        "--parallelism.pipeline_parallel_degree", "1", "--compile.no-enable",
        "--lr_scheduler.warmup_steps", str(steps // 2), "--checkpoint.enable",
        "--checkpoint.interval", str(checkpoint_interval), "--checkpoint.keep_latest_k", "3",
        "--comm.init_timeout_seconds", "1800", "--optimizer.param-groups.0.optimizer-name",
        "AdamW", "--optimizer.param-groups.0.optimizer-kwargs.lr", "2.28e-5",
    ]
    return command, env, titan / "torchtitan_repo"


def train(method, index, job):
    root, stage, run, _ = stage_paths(method, index)
    _, steps = layout(stage)
    before = max(core.checkpoints(run), default=0)
    hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    hostfile = root / "logs" / f"{job}.hosts"
    hostfile.write_text("\n".join(hosts) + "\n")
    command, env, cwd = training_command(method, index, hostfile, 29553, ROOT)
    log = root / "logs" / f"{job}.train.log"
    with log.open("w") as stream:
        rc = subprocess.run(["timeout", "--signal=TERM", "--kill-after=60", "3360", *command],
                            env=env, cwd=cwd,
                            stdout=stream, stderr=subprocess.STDOUT).returncode
    after = max(core.checkpoints(run), default=0)
    if rc == 124 and before < after < steps:
        return "train"
    if rc != 0 or after != steps:
        raise RuntimeError(f"Training failed (rc={rc}, checkpoints {before}->{after}/{steps}): {log}")
    marker = f"LOSS_TOKEN_BUDGET step={steps} seen={BUDGET} target={BUDGET}"
    with log.open() as stream:
        if not any(marker in line for line in stream):
            raise RuntimeError(f"Final loss-token count is missing: {log}")
    return "export"


def run():
    job = os.environ["PBS_JOBID"]
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (ROOT / "HALT").exists():
            raise RuntimeError((ROOT / "HALT").read_text())
        state = json.loads((ROOT / "state.json").read_text())
        if state["job"] != job:
            raise RuntimeError(f"Refusing stale job {job}; expected {state['job']}")
        method, index, action = (state[name] for name in ("method", "index", "action"))
        root, stage, directory, profile = stage_paths(method, index)
        try:
            if action == "adopt":
                successor = bootstrap(state["parent"], directory)
            elif action == "search":
                import search

                if profile_ready(root, stage, profile):
                    successor = "train"
                else:
                    rc = search.run(argparse.Namespace(root=root, stage=index, samples=4,
                                                       population=8, generations=8, seed=1234,
                                                       budget_seconds=3360))
                    if rc not in (0, 124):
                        raise RuntimeError(f"LongRoPE search returned {rc}")
                    successor = "train" if rc == 0 else "search"
            elif action == "train":
                successor = train(method, index, job)
            elif action == "export":
                if method == "yarn":
                    yarn = pg.yarn_core()
                    yarn.export(root, stage, layout(stage)[1])
                    model = core.model(root, stage)
                    checkpoint = core.checkpoints(directory)[layout(stage)[1]]
                    (model / "TRAINED_STEPS").write_text(
                        f"step-{layout(stage)[1]} of {layout(stage)[1]}, from {checkpoint}\n")
                else:
                    core.parameters = pg.pg.original_parameters
                    core.export(root, stage, layout(stage)[1])
                if not (core.model(root, stage) / "VERIFIED.json").is_file():
                    raise FileNotFoundError("Export verification marker missing")
                index += 1
                if index == len(STAGES):
                    if method == METHODS[-1]:
                        (ROOT / "DONE").write_text("28 verified 10M-token training stages.\n")
                        return
                    method, index = METHODS[1], 0
                successor = "search" if method == "longrope" else "train"
            else:
                raise ValueError(f"Unknown sweep action: {action}")
            submit(job, method, index, successor)
        except Exception as error:
            (ROOT / "HALT").write_text(f"{job} {method} {index} {action}: {error}\n")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-after")
    args = parser.parse_args()
    if args.start_after:
        start(args.start_after)
    else:
        run()
