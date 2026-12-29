"""Run a bounded ProLong concurrency check on disjoint four-node slots."""

import argparse
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import prolong_serial as serial

core, pg = serial.core, serial.pg
BASE_STAGES = tuple(i for i, stage in enumerate(serial.STAGES) if stage[1] != "cumulative")
SLOTS = tuple((method, index) for index in BASE_STAGES for method in serial.METHODS)
SECOND = serial.STAGES.index(("2b", "cumulative", 32768))
# Cumulative chains (2026-12-17): slot ids after the 16 base slots. Capacity
# groups never own them; they run only in the combined packed prod job of
# several roots (plan "combined"). Each chain keeps its hosts from stage to
# stage: before every stage it exports the verified parent (and LongRoPE
# searches the stage profile), so all its stages use the same node count.
CHAIN_SLOTS = tuple(
    (method, tuple(serial.STAGES.index((size, "cumulative", length)) for length in lengths))
    for size, lengths in (("2b", (65536, 131072)), ("20b", (32768, 65536, 131072)))
    for method in serial.METHODS)
CHAIN_BASE = len(SLOTS)
SEARCH_HOSTS = 8  # one LongRoPE candidate per host; a generation has <= 8 candidates
EXPORT_PHASE_SECONDS = {"2b": 900, "20b": 2400}
SEARCH_PHASE_SECONDS = 600
PROD_MIN_NODES = 256  # prod routes to queue "small": 256-1024 nodes
STAGGER = 30
RUN_SECONDS = 3360
CAPACITY_RUN_SECONDS = 3 * 3600 - 240  # fallback when the job walltime is unknown
# Leg end: deadline + 40 s grace, kill, summary, successor qsub (with retries)
# must fit before the PBS walltime (2026-12-13: 24 h legs).
LEG_END_MARGIN = 300
# 32/64-node slots exist only for packed prod jobs (2026-12-16); a capacity
# group still has to fit CAPACITY_MAX_NODES (submit_successor checks).
SLOT_NODE_CHOICES = (4, 8, 16, 32, 64)
CAPACITY_MAX_NODES = 16  # capacity queue resources_max.nodect
FIXED_STEPS = 400
INPUT_TOKENS = 4_194_304
RANKS_PER_NODE = 8
MIN_PHASE_SECONDS = 300
# Do not start (or resume) the cumulative 32K training with less time left.
# Since 2026-12-18 a leg that ends without a new DCP keeps the run
# resume_pending (train()), so this only avoids loads that cannot train at all.
TRAIN_PHASE_SECONDS = 1200
# Same for a chain stage (20B DCP init + first steps). With 50-step saves
# (serial.CHECKPOINT_INTERVAL) a stage may reach no DCP before the leg ends;
# it then resumes from its last DCP in the next leg.
CHAIN_TRAIN_SECONDS = {"2b": TRAIN_PHASE_SECONDS, "20b": 2400}
RESUME = 75
# Slot exit after a training crash that train() judged resumable (user decision
# 2026-12-18, after the one-rank XPU segfault of pretest 9225184): pending like
# RESUME, and the packed/combined loop relaunches it once in the same leg.
CRASHED = 76
UNFINISHED = (RESUME, CRASHED)
# A run fails once this many consecutive attempts ended without a new DCP and
# either crashed or never logged a step (deterministic errors, hung loads).
MAX_STALLS = 3
METRIC = re.compile(r"\bstep:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)")
# AGPT_SKIP_NONFINITE=1 (2026-12-24): the trainer skips the optimizer update of a
# step with a non-finite grad norm and logs this line (every rank). A skipped
# step does not fail the run (the weights stay finite); more than
# MAX_NONFINITE_SKIPS in one attempt does (a persistent NaN makes no progress).
SKIP = re.compile(r"NONFINITE_SKIP step=(\d+)")
MAX_NONFINITE_SKIPS = 5
TOKEN = re.compile(r"LOSS_TOKEN_BUDGET step=(\d+) seen=(\d+) target=(\d+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# capacity: max_queued=5 / max_run=2 per user (queued+held+running). A leg-end
# successor qsub can race a sibling job that has not left the queue yet
# (~40-60 s), so retry those rejections; 8 x 15 s fits between deadline+40 s
# and the 03:00:00 walltime. Other qsub errors fail immediately.
QSUB_ATTEMPTS = 8
QSUB_RETRY_SECONDS = 15
QSUB_RETRYABLE = ("Maximum number of jobs", "cannot connect to server", "Connection refused",
                  "End of File", "timed out")


def attempt_suffix():
    """'-<PBS job>', plus '-r<n>' for an in-leg retry: names one attempt's logs and receipts."""
    retry = int(os.environ.get("PROLONG_WAVE_RETRY", "0"))
    return f"-{os.environ['PBS_JOBID']}" + (f"-r{retry}" if retry else "")


def group_slots(group):
    if group is None:
        return tuple(range(len(SLOTS)))
    if not 0 <= group < 4:
        raise ValueError(f"Invalid capacity group: {group}")
    return tuple(range(4 * group, 4 * (group + 1)))


def partition(nodefile, slots=len(SLOTS)):
    """Split the PBS hosts into consecutive per-slot host lists.

    ``slots`` is a slot count (4 nodes each) or a sequence of per-slot node counts.
    """
    sizes = (4,) * slots if isinstance(slots, int) else tuple(slots)
    hosts = tuple(dict.fromkeys(nodefile.read_text().split()))
    expected = sum(sizes)
    if len(hosts) != expected or any(not re.fullmatch(r"[\w.-]+", host) for host in hosts):
        raise ValueError(f"Expected exactly {expected} distinct PBS hosts")
    chunks, offset = [], 0
    for size in sizes:
        chunks.append(hosts[offset:offset + size])
        offset += size
    return tuple(chunks)


def slot_nodes(experiment, stage):
    """Nodes per training slot for this model size (plan 'slot_nodes', default 4)."""
    nodes = json.loads((experiment / "plan.json").read_text()).get("slot_nodes", {}).get(stage[0], 4)
    if nodes not in SLOT_NODE_CHOICES:
        raise ValueError(f"Unsupported slot_nodes {nodes!r} for {stage}")
    return nodes


def planned_nodes(experiment, stage):
    """Nodes for this stage: plan 'stage_nodes' by stage tag, else 'slot_nodes' by size.

    A stage keeps its node count until it finishes (train() checks the world size
    on resume), so only change 'stage_nodes' for stages that have not started.
    """
    nodes = json.loads((experiment / "plan.json").read_text()).get("stage_nodes", {}).get(core.tag(stage))
    if nodes is None:
        return slot_nodes(experiment, stage)
    if nodes not in SLOT_NODE_CHOICES:
        raise ValueError(f"Unsupported stage_nodes {nodes!r} for {stage}")
    return nodes


def group_nodes(experiment, group):
    return [planned_nodes(experiment, serial.STAGES[SLOTS[i][1]]) for i in capacity_groups(experiment)[group]]


def allocation_seconds(job, default):
    """Seconds left in this PBS allocation minus LEG_END_MARGIN (default if unknown).

    Uses the job's own Resource_List.walltime and stime, so jobs submitted with a
    3 h walltime and 24 h legs (or a qalter'd walltime) both end their legs in time.
    """
    try:
        status = serial.job_status(job)
        hours, minutes, seconds = map(int, status["Resource_List"]["walltime"].split(":"))
        walltime = 3600 * hours + 60 * minutes + seconds
        # qstat prints stime in this node's local time, which mktime assumes.
        started = time.mktime(time.strptime(status["stime"], "%a %b %d %H:%M:%S %Y"))
        elapsed = time.time() - started
        if not 0 <= elapsed < 3600:
            raise ValueError(f"implausible elapsed time {elapsed:.0f} s since stime {status['stime']!r}")
        left = walltime - elapsed - LEG_END_MARGIN
        if left < 600:
            raise ValueError(f"only {left:.0f} s left of walltime {walltime} s")
        return left
    except Exception as error:  # noqa: BLE001
        print(f"{pg.now_utc()} allocation_seconds fallback {default} s: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return default


def prepare(experiment, *, capacity=False, dataset="prolong", data_path=None):
    from prolong_data import shared_seed, validate_data

    if shared_seed() != 811700880:
        raise ValueError("Unexpected shared ProLong data seed")
    data = serial.DATA
    if data_path is not None:
        # Per-experiment ProLong data (2026-12-17: sww 64K+512K mix), recorded in
        # plan.json 'data_path' and read by prolong_serial.prolong_data().
        if dataset != "prolong":
            raise ValueError("--data-path applies only to the ProLong dataset")
        data = Path(data_path).resolve()
        validate_data(data)
    if dataset == "PG19":
        if not capacity:
            raise ValueError("PG19 requires a fixed capacity plan")
        if not any(serial.PG19_DATA.glob("train-*.parquet")):
            raise FileNotFoundError(f"PG19 training parquet missing: {serial.PG19_DATA}")
    experiment.mkdir(mode=0o700)
    (experiment / "logs").mkdir()
    for method in serial.METHODS:
        root = experiment / method
        for folder in ("runs", "profiles", "search", "cache", "logs", "data"):
            (root / folder).mkdir(parents=True)
        if dataset == "prolong":
            (root / "data/prolong").symlink_to(data, target_is_directory=True)
        core.save(root / "plan.json", {
            "steps": 26, "milestone_count": 1, "dataset": dataset,
            "loss_tokens": serial.BUDGET, "training_nodes": 4,
            "stage_steps": {core.tag(stage): serial.layout(stage)[1] for stage in serial.STAGES},
        })
        for index in BASE_STAGES:
            _, stage, _, profile = serial.stage_paths(method, index, experiment)
            source = core.source(root, stage)
            if not (source / "config.json").is_file() or not list(source.glob("*.safetensors")):
                raise FileNotFoundError(source)
            if method == "longrope" and not serial.profile_ready(root, stage, profile):
                raise FileNotFoundError(f"No source-matched LongRoPE profile for {stage}")
    plan = {
        "slots": SLOTS, "second_wave": [("yarn", SECOND), ("longrope", SECOND)],
        "stagger_seconds": STAGGER, "data_seed": 811700880, "training_seed": 1234,
        "loss_tokens": serial.BUDGET, "run_seconds": RUN_SECONDS, "dataset": dataset,
    }
    if data_path is not None:
        plan["data_path"] = str(data)
    if capacity:
        plan.update(run_seconds=CAPACITY_RUN_SECONDS, queue="capacity", walltime="03:00:00",
                    groups=[group_slots(i) for i in range(4)])
    core.save(experiment / "plan.json", plan)
    if dataset == "PG19":
        configure_fixed(experiment)


def training_dataset(experiment):
    dataset = json.loads((experiment / "plan.json").read_text()).get("dataset", "prolong")
    if dataset not in ("prolong", "PG19"):
        raise ValueError(f"Unsupported dataset: {dataset}")
    return dataset


def warm_cache(experiment):
    from prolong_data import file_sha256, load_text, shared_seed

    if training_dataset(experiment) != "prolong":
        raise ValueError("This cache job is only for ProLong")
    os.environ.update(HF_DATASETS_CACHE=str(experiment / "datasets"),
                      AGPT_DATA_SEED=str(shared_seed()))
    data = serial.prolong_data(experiment)
    first = load_text(data)

    def snapshot(dataset):
        return {entry["filename"]: Path(entry["filename"]).stat().st_mtime_ns
                for entry in dataset.cache_files}

    paths = snapshot(first)
    size = len(first)
    if not paths or size <= 0:
        raise RuntimeError("ProLong produced no reusable dataset cache")
    del first
    second = load_text(data)
    if len(second) != size or snapshot(second) != paths:
        raise RuntimeError("Second ProLong load did not reuse the same cache files")
    core.save(experiment / "CACHE_READY.json",
              dict(rows=size, seed=shared_seed(), cache_files=len(paths),
                   job=os.environ["PBS_JOBID"], verified=pg.now_utc(), data=str(data),
                   manifest_sha256=file_sha256(data / "manifest.json")))


def fixed_schedule(stage, nodes=4):
    # TP/CP depend only on the stage. pg19_post50.topology() caps nodes at 32,
    # so take them from the default layout instead of asking for 64 nodes.
    config = dict(serial.layout(stage)[0], nodes=nodes)
    world = config["nodes"] * RANKS_PER_NODE
    dp, mesh_remainder = divmod(world, config["tp"] * config["cp"] * config["pp"])
    batch, length_remainder = divmod(INPUT_TOKENS, stage[2])
    if not dp or mesh_remainder or length_remainder or batch % dp:
        raise ValueError(f"Cannot achieve uniform input tokens for {stage}")
    return dict(config, world_size=world, ranks_per_node=RANKS_PER_NODE,
                fsdp=dp, gbs=batch, gradient_accumulation=batch // dp,
                tokens_per_stage=INPUT_TOKENS * FIXED_STEPS), FIXED_STEPS


def configure_fixed(experiment):
    path = experiment / "plan.json"
    plan = json.loads(path.read_text())
    if plan.get("queue") != "capacity":
        raise ValueError("Fixed input-token schedule requires a capacity plan")
    if any(experiment.glob("allocation-group*.json")) or any(
            entry for method in serial.METHODS for entry in (experiment / method / "runs").iterdir()):
        raise ValueError("Refusing to change the schedule of existing training runs")
    stage_steps = {core.tag(stage): fixed_schedule(stage)[1] for stage in serial.STAGES}
    for method in serial.METHODS:
        method_path = experiment / method / "plan.json"
        method_plan = json.loads(method_path.read_text())
        method_plan.pop("loss_tokens", None)
        method_plan.update(steps=FIXED_STEPS, stage_steps=stage_steps,
                           input_tokens_per_step=INPUT_TOKENS, ranks_per_node=RANKS_PER_NODE)
        core.save(method_path, method_plan)
    plan.pop("loss_tokens", None)
    plan.update(steps=FIXED_STEPS, input_tokens_per_step=INPUT_TOKENS, ranks_per_node=RANKS_PER_NODE)
    core.save(path, plan)


def save_schedule(experiment):
    """(checkpoint interval, first save step) for a root: plan.json overrides, else serial's.

    User decision 2026-12-25: ProLong steps are slower than PG19 (20B 64K reached
    step 7-8 in its first 1 h leg, 2B 128K needs ~75 min for 15 steps), so the
    ProLong root saves at 5 and then every 10 steps while PG19 keeps 10 / 15.
    """
    plan = json.loads((experiment / "plan.json").read_text())
    interval = plan.get("checkpoint_interval", serial.CHECKPOINT_INTERVAL)
    first_save = plan.get("first_save_step", serial.FIRST_SAVE_STEP)
    if type(interval) is not int or interval < 1 or type(first_save) is not int or first_save < 0:
        raise ValueError(f"Invalid save schedule in {experiment / 'plan.json'}: "
                         f"checkpoint_interval={interval!r}, first_save_step={first_save!r}")
    return interval, first_save


def _yarn_runs(experiment, key):
    runs = json.loads((experiment / "plan.json").read_text()).get(key, [])
    if not isinstance(runs, list) or any(not isinstance(r, str) or not r.startswith("yarn/")
                                         for r in runs):
        raise ValueError(f"{key} must list YaRN runs ('yarn/<stage>'): {runs!r}")
    return set(runs)


def grad_diag_runs(experiment):
    """Runs traced with AGPT_GRAD_DIAG: plan.json 'grad_diag_runs', e.g. ["yarn/20b_independent_131072"].

    tools/grad_diag.py exists only in the YaRN trainer (xpu_launcher), so only YaRN runs.
    """
    return _yarn_runs(experiment, "grad_diag_runs")


def loss_diag_runs(experiment):
    """Runs with AGPT_LOSS_DIAG only: plan.json 'loss_diag_runs' (2026-12-29 user, CP2 stages).

    GradDiag.flush() calls the device-wide torch.xpu.synchronize() that crashed 20B
    CP2 under AGPT_FSDP_TP_SYNC=pre; loss_diag only waits on the current stream. Its
    backward check exists only in the YaRN trainer, so only YaRN runs.
    """
    return _yarn_runs(experiment, "loss_diag_runs")


def wave_schedule(experiment, root, stage):
    plan = json.loads((experiment / "plan.json").read_text())
    if "input_tokens_per_step" in plan:
        schedule = fixed_schedule(stage, planned_nodes(experiment, stage))
        if (plan["input_tokens_per_step"], plan["ranks_per_node"], plan["steps"],
                core.total_steps(root, stage)) != (
                INPUT_TOKENS, RANKS_PER_NODE, FIXED_STEPS, FIXED_STEPS):
            raise ValueError(f"Inconsistent fixed schedule for {stage}")
        return schedule, None
    return serial.layout(stage), serial.BUDGET


def training_evidence(log, run, steps, rc, *, timed_out=False, loss_budget=serial.BUDGET):
    metrics, tokens, skipped = {}, {}, set()
    with log.open(errors="replace") as stream:
        for line in stream:
            skip = SKIP.search(line)
            if skip:
                skipped.add(int(skip.group(1)))
            metric = METRIC.search(ANSI.sub("", line))
            if metric:
                step, loss, grad = metric.groups()
                finite = math.isfinite(float(loss)) and math.isfinite(float(grad))
                metrics[int(step)] = metrics.get(int(step), True) and finite
            token = TOKEN.search(line)
            if token:
                step, seen, target = map(int, token.groups())
                tokens[step] = (seen, target)
    checkpoint = max(core.checkpoints(run), default=0)
    exact = None if loss_budget is None else tokens.get(steps) == (loss_budget, loss_budget)
    nonfinite = sorted(step for step, finite in metrics.items() if not finite and step not in skipped)
    if len(skipped) > MAX_NONFINITE_SKIPS:
        nonfinite = sorted(set(nonfinite) | skipped)
    return dict(status=("clean" if rc == 0 and (loss_budget is None or exact) and checkpoint == steps
                        and (metrics.get(steps) or steps in skipped) and not nonfinite
                        else "deadline" if timed_out and not nonfinite else "failed"),
                exit_code=rc, goal_steps=steps, logged_step=max(metrics, default=0),
                last_budget_step=max(tokens, default=0), checkpoint_step=checkpoint,
                final_budget_verified=exact, nonfinite_steps=nonfinite,
                skipped_nonfinite_steps=sorted(skipped))


def execute(command, log, deadline, *, env=None, cwd=None, header=None):
    remaining = max(1, int(deadline - time.monotonic()))
    with log.open("x") as stream:
        if header is not None:
            print(header, file=stream)
        print("$", *command, file=stream, flush=True)
        return subprocess.run(
            ["timeout", "--kill-after=30", str(remaining), *command],
            env=env, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
        ).returncode


def seed_initial_checkpoint(run, source):
    """Start a run from another run's DCP: torchtitan loads MODEL only from checkpoint/step-0.

    2026-12-17 (combined pre-test 9223681): every rank reads the whole HF export
    (20B fp32: 78 GB; 512 ranks took 22.5 min and one rank never finished), while
    a DCP load reads only each rank's shard. step-0 holds symlinks to the source
    files (the source is a final/milestone step that is never purged); torchtitan
    never purges step-0 (a multiple of keep_every_n_steps) and never writes it.
    """
    source = Path(source).resolve()
    if not (source / ".metadata").is_file():
        raise FileNotFoundError(f"No DCP metadata in {source}")
    target = run / "checkpoint" / "step-0"
    target.mkdir(parents=True)
    files = sorted(source.iterdir())
    for path in files:
        (target / path.name).symlink_to(path)
    core.save(run / "INIT_CHECKPOINT.json", dict(source=str(source), files=len(files), created=pg.now_utc()))


# User decision 2026-12-23 (1 h debug-scaling legs): a new base run starts from a
# model-only DCP of its HF base model instead of the HF files. Six concurrent 20B
# HF loads took ~1,000 s in pre-test 9218468; a DCP load reads only each rank's
# shard (64 nodes: 62-86 s). The DCPs come from convert_base_dcp.py, which
# repeats CheckpointManager.hf_load() (same adapter, cast to fp32) and reloads
# the result bit for bit.
BASE_DCP = {"agpt-2b-v2-256n-step-92859-safetensors": core.BASE / "agpt-2b-v2-256n-step-92859-dcp",
            "agpt-20b-v2-512n-step-4000-safetensors": core.BASE / "agpt-20b-v2-512n-step-4000-dcp"}
# User decision 2026-12-23: these stages still start from HF. 20B 32K (CP 2) died
# 4/4 with an XPU segfault in step-2 backward after a base-DCP init (PG19 leg 9253619:
# FSDP2 pre_backward -> _wait_all_gather_streams_on_event -> Stream.wait_event),
# while HF-init 20B 32K ran 225 steps (pre-test 9218468). Cause under study.
HF_INIT_STAGES = {("20b", "independent", 32768)}


def base_checkpoint(experiment, method, index):
    """step-0 DCP for a base (non-cumulative) stage; None for cumulative stages."""
    root, stage, _, _ = serial.stage_paths(method, index, experiment)
    if stage[1] == "cumulative" or stage in HF_INIT_STAGES:
        return None
    source = core.source(root, stage)
    converted = BASE_DCP[source.name]
    record = json.loads((converted / "CONVERTED.json").read_text())
    if record.get("source") != str(source) or record.get("reload_bitwise_equal") is not True:
        raise RuntimeError(f"{converted} is not a verified conversion of {source}")
    return converted / "step-0"


def train(experiment, method, index, hosts, port, deadline, *, resume=False, init_checkpoint=None):
    root, stage, run, profile = serial.stage_paths(method, index, experiment)
    previous = None
    if resume and (run / "result.json").is_file():
        previous = json.loads((run / "result.json").read_text())
        if previous["status"] == "clean":
            return 0
    elif run.exists():
        raise FileExistsError(f"Concurrency check cannot overwrite an existing run: {run}")
    if method == "longrope" and not serial.profile_ready(root, stage, profile):
        raise FileNotFoundError(profile)
    schedule, budget = wave_schedule(experiment, root, stage)
    config, steps = schedule
    milestones = core.milestones(root, stage)
    if len(milestones) > 1 and milestones != tuple(range(milestones[0], steps + 1, milestones[0])):
        raise ValueError(f"Checkpoint retention requires uniformly spaced milestones for {stage}")
    before = stalls = 0
    if previous is not None:
        before = previous["checkpoint_step"]
        # before == 0: an attempt that ended before its first DCP starts over
        # (from HF, or from the seeded checkpoint/step-0 of a chain stage).
        if (previous["status"] != "resume_pending" or not 0 <= before < steps
                or before != max(core.checkpoints(run), default=0)):
            raise RuntimeError(f"No eligible checkpoint to resume in {run}")
        stalls = previous.get("stalls", 0)
        # The dataloader cannot reshard: a stage must resume on the world size it started with.
        launched = previous.get("launch_topology")
        if launched is not None and launched["world_size"] != config["world_size"]:
            raise RuntimeError(f"{run} started with {launched}; planned world size "
                               f"{config['world_size']} cannot resume it")
    interval, first_save = save_schedule(experiment)
    command, env, cwd = serial.training_command(
        method, index, hosts, port, experiment, slot_nodefile=True,
        schedule=schedule, loss_budget=budget, dataset=training_dataset(experiment),
        checkpoint_interval=interval)
    if init_checkpoint is not None and previous is None:
        # After training_command: its stage_seed() writes SAMPLING.json, and it
        # refuses a new seed once a checkpoint exists (equivalence test 9225176).
        seed_initial_checkpoint(run, init_checkpoint)
    command.extend(("--metrics.log_freq", "1", "--checkpoint.no-last_save_model_only"))
    if len(milestones) > 1:
        command.extend(("--checkpoint.keep_every_n_steps", str(milestones[0]),
                        "--checkpoint.purge_before_milestone", "--checkpoint.async_mode", "disabled",
                        # 2026-12-23: the save interval restarts at every milestone.
                        "--checkpoint.interval_from_milestone"))
    if first_save:
        command.extend(("--checkpoint.first_save_step", str(first_save)))
    if before:
        command.extend(("--checkpoint.load_step", str(before)))
    suffix = attempt_suffix() if resume else ""
    log = run / f"train{suffix}.log"
    traced = f"{method}/{run.name}"
    if traced in grad_diag_runs(experiment):
        # 2026-12-27 user: find where the rare backward NaN of 20B CP4 runs starts
        # (per-rank, per-module grad amax before/after FSDP reduce-scatter).
        # 2026-12-28 user: plus the cross-entropy forward/backward check (loss_diag:
        # all-reduce stages, saved log_probs fingerprint, grad_output) in <run>/loss_diag/.
        env = dict(env, AGPT_GRAD_DIAG="1", AGPT_GRAD_DIAG_DIR=str(run / f"grad_diag{suffix}"),
                   AGPT_LOSS_DIAG="1")
    elif traced in loss_diag_runs(experiment):
        env = dict(env, AGPT_LOSS_DIAG="1")
    topology = {key: config[key] for key in ("nodes", "ranks_per_node", "world_size")}
    header = (f"MPI_LAUNCH world_size={topology['world_size']} "
              f"nodes={topology['nodes']} ranks_per_node={topology['ranks_per_node']}")
    rc = execute(command, log, deadline, env=env, cwd=cwd, header=header)
    # 137: timeout had to SIGKILL the launcher 30 s after its SIGTERM at the deadline.
    timed_out = rc in (124, 137) and time.monotonic() >= deadline - 2
    receipt = training_evidence(log, run, steps, rc, loss_budget=budget, timed_out=timed_out)
    if len(milestones) > 1:
        available = core.checkpoints(run)
        missing = [step for step in milestones if step <= receipt["checkpoint_step"]
                   and step not in available]
        receipt["missing_milestone_checkpoints"] = missing
        if missing:
            receipt["status"] = "failed"
    if resume:
        progress = receipt["checkpoint_step"] > before
        stalls = 0 if progress else stalls
        healthy = not receipt["nonfinite_steps"] and not receipt.get("missing_milestone_checkpoints")
        complete = (receipt["checkpoint_step"] == steps and receipt["logged_step"] >= steps
                    and receipt["final_budget_verified"] is not False)
        if healthy and rc != 0 and complete:
            # Killed or crashed after the final DCP was committed (DCP writes
            # .metadata last): the stage is finished.
            receipt["status"] = "clean"
            receipt["clean_despite_exit_code"] = True
        elif healthy and receipt["status"] == "deadline":
            # 50-step saves: a leg may end between saves (those steps are lost).
            # Only an attempt that never logged a new step counts as a stall.
            if not progress and receipt["logged_step"] <= before:
                stalls += 1
            receipt["status"] = "resume_pending"
        elif healthy and rc != 0 and not timed_out:
            # Crash (e.g. a one-rank XPU segfault): resume from the last DCP,
            # or from scratch if this run has none yet.
            stalls += 1
            receipt["status"] = "resume_pending"
            receipt["crashed"] = True
        if receipt["status"] == "resume_pending" and stalls >= MAX_STALLS:
            receipt["status"] = "failed"
            receipt["stalled_out"] = True
        receipt["stalls"] = stalls
    receipt["loaded_checkpoint_step"] = before
    receipt["log"] = log.name
    receipt["planned_input_tokens_per_step"] = config["gbs"] * stage[2]
    receipt["gradient_accumulation_steps"] = config["gradient_accumulation"]
    receipt["launch_topology"] = topology
    if resume:
        core.save(run / f"result{suffix}.json", receipt)
    core.save(run / "result.json", receipt)
    if receipt["status"] == "resume_pending":
        return CRASHED if receipt.get("crashed") else RESUME
    return 0 if receipt["status"] == "clean" else 1


def auxiliary(experiment, method, index, kind, budget):
    if kind == "export":
        root, stage, run, _ = serial.stage_paths(method, index, experiment)
        _, step = wave_schedule(experiment, root, stage)[0]
        model = core.model(root, stage)
        if method == "yarn":
            pg.yarn_core().export(root, stage, step)
            (model / "TRAINED_STEPS").write_text(
                f"step-{step} of {step}, from {core.checkpoints(run)[step]}\n")
        else:
            core.export(root, stage, step, export_parameters=partial(
                pg.pg.original_parameters, dataset=training_dataset(experiment)))
        child = child_stage(stage)
        if child is not None:
            core.source(root, child)  # raises unless the export is verified
    elif kind == "search" and method == "longrope":
        import search

        root, _, _, profile = serial.stage_paths(method, index, experiment)
        # Chain slots pass their hosts: candidates of a generation run in parallel.
        hosts = [host for host in os.environ.get("PROLONG_SEARCH_HOSTS", "").split(",") if host]
        rc = search.run(argparse.Namespace(root=root, stage=index, samples=4,
                                           population=8, generations=8, seed=1234,
                                           budget_seconds=budget, hosts=hosts or None))
        if rc != 0 or not profile.is_file():
            raise SystemExit(rc or 1)
    else:
        raise ValueError(f"Unexpected auxiliary task: {method}/{kind}")


def slot(experiment, slot_id, deadline, second_not_before, *, resume=False):
    method, index = SLOTS[slot_id]
    job = os.environ["PBS_JOBID"] if resume else None
    suffix = f"-{job}" if resume else ""
    hosts = experiment / "logs" / f"slot{slot_id:02}{suffix}.hosts"
    # Only a new run is seeded (train() ignores init_checkpoint when resuming).
    new = not (serial.stage_paths(method, index, experiment)[2] / "result.json").is_file()
    rc = train(experiment, method, index, hosts, 31000 + slot_id, deadline, resume=resume,
               init_checkpoint=base_checkpoint(experiment, method, index) if new else None)
    if rc:
        return rc
    if serial.STAGES[index] != ("2b", "shared", 16384):
        return 0

    root, stage, _, _ = serial.stage_paths(method, index, experiment)
    _, _, _, profile = serial.stage_paths(method, SECOND, experiment)
    receipt = root / "logs" / "cumulative-32k.json"
    host = hosts.read_text().split()[0]
    for kind, stage_id in (("export", index), ("search", SECOND)):
        if kind == "search" and method != "longrope":
            continue
        if resume and (kind == "export" and (core.model(root, stage) / "VERIFIED.json").is_file()
                       or kind == "search" and profile.is_file()):
            continue
        if deadline - time.monotonic() < MIN_PHASE_SECONDS:
            core.save(receipt, dict(status="blocked", phase=kind, reason="walltime"))
            return RESUME if resume else 1
        interpreter = pg.EVAL_PYTHON if kind == "search" else core.PYTHON
        log = receipt.with_name(f"cumulative-32k-{kind}{attempt_suffix() if resume else ''}.log")
        env = dict(os.environ, PBS_NODEFILE=str(hosts))
        rc = execute(["mpiexec", "-n", "1", "--ppn", "1", "--hosts", host,
                      "--envall", "--cpu-bind", "none",
                      str(interpreter), __file__, str(experiment),
                      "aux", method, str(stage_id), kind,
                      str(max(1, int(deadline - time.monotonic()) - 45))],
                     log, deadline, env=env)
        if rc:
            if resume and kind == "search" and rc == 124:
                # Search budget/walltime ran out; search.py resumes from its
                # state.json (and fails itself after 3 legs without progress).
                core.save(receipt, dict(status="blocked", phase=kind, reason="walltime",
                                        exit_code=rc, log=str(log)))
                return RESUME
            core.save(receipt, dict(status="blocked", phase=kind, exit_code=rc, log=str(log)))
            return 1
    time.sleep(max(0, second_not_before + slot_id * STAGGER - time.monotonic()))
    if deadline - time.monotonic() < (TRAIN_PHASE_SECONDS if resume else MIN_PHASE_SECONDS):
        core.save(receipt, dict(status="blocked", phase="train", reason="walltime"))
        return RESUME if resume else 1
    core.save(receipt, dict(status="started", phase="train"))
    return train(experiment, method, SECOND, hosts, 31100 + slot_id, deadline, resume=resume)


def run(experiment, group=None):
    if group is None:
        return run_allocation(experiment, group, None)
    packed = json.loads((experiment / "plan.json").read_text()).get("packed")
    if packed is not None and set(capacity_groups(experiment)[group]) & set(packed["slots"]):
        raise RuntimeError(f"Group {group} slots belong to the packed job; not running them here")
    with (experiment / "logs" / f"group{group}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = experiment / f"summary-group{group}.json"
        previous = json.loads(path.read_text()) if path.exists() else None
        return run_allocation(experiment, group, previous)


def submit_successor(experiment, group, *parents):
    prefix = "pg19" if training_dataset(experiment) == "PG19" else "prolong"
    nodes = sum(group_nodes(experiment, group))
    if nodes > CAPACITY_MAX_NODES:
        raise ValueError(f"Group {group} needs {nodes} nodes > capacity max {CAPACITY_MAX_NODES}")
    walltime = json.loads((experiment / "plan.json").read_text()).get("walltime", "03:00:00")
    if not re.fullmatch(r"\d{1,3}:\d\d:\d\d", walltime):
        raise ValueError(f"Invalid plan walltime: {walltime!r}")
    command = ["qsub", "-A", "AuroraGPT", "-q", "capacity", "-l", f"select={nodes}",
               "-l", f"walltime={walltime}", "-N", f"{prefix}_cap_{group}", "-o",
               str(experiment / "logs"), "-W", "depend=afterok:" + ":".join(parents), "-v",
               f"PROLONG_WAVE_ROOT={experiment},PROLONG_WAVE_GROUP={group}",
               str(serial.HOME / "job_prolong_wave.sh")]
    return qsub(command, f"{experiment.name} group {group}")


def qsub(command, label):
    for attempt in range(1, QSUB_ATTEMPTS + 1):
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            break
        except subprocess.CalledProcessError as error:
            reason = (error.stderr or "").strip()
            if attempt == QSUB_ATTEMPTS or not any(text in reason for text in QSUB_RETRYABLE):
                raise
            print(f"{pg.now_utc()} qsub {label} attempt {attempt} "
                  f"rejected: {reason!r}; retrying in {QSUB_RETRY_SECONDS} s",
                  file=sys.stderr, flush=True)
            time.sleep(QSUB_RETRY_SECONDS)
    job = result.stdout.strip()
    if not re.fullmatch(r"\d+\.[\w.-]+", job):
        raise RuntimeError(f"Unexpected successor job ID: {job!r}")
    return job


def capacity_groups(experiment):
    groups = json.loads((experiment / "plan.json").read_text()).get("groups")
    if groups is None:
        return tuple(group_slots(i) for i in range(4))
    if (any(len(group) not in (2, 4) for group in groups)
            or [slot for group in groups for slot in group] != list(range(len(SLOTS)))):
        raise ValueError("Capacity groups must cover each slot exactly once")
    return tuple(map(tuple, groups))


def finished_job_status(job):
    """qstat -xf status, or None when PBS has purged the job from its history.

    A purged job finished long ago (it can no longer be an afterok dependency);
    callers must then rely on on-disk evidence. Other qstat errors still raise.
    """
    try:
        return serial.job_status(job)
    except subprocess.CalledProcessError as error:
        if "Unknown Job Id" in (error.stderr or ""):
            return None
        raise


def handoff(experiment, job):
    plan = json.loads((experiment / "plan.json").read_text())
    if "on_success" not in plan:
        return
    settings = plan["on_success"]
    target = (serial.HOME / "experiments" / settings["experiment"]).resolve()
    target.relative_to(serial.HOME / "experiments")
    with (experiment / "logs/handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        parents = []
        for group in range(len(capacity_groups(experiment))):
            path = experiment / f"summary-group{group}.json"
            if not path.exists():
                return
            summary = json.loads(path.read_text())
            if summary["pending_slots"] or summary["failed_slots"]:
                return
            parents.append(summary["job"])
        if (training_dataset(experiment) != "PG19" or training_dataset(target) != "prolong"
                or job not in parents):
            raise ValueError("Invalid PG19-to-ProLong handoff")

        receipt = experiment / "handoff.json"
        previous = json.loads(receipt.read_text()) if receipt.exists() else None
        if previous is not None and "error" not in previous:
            return
        # A failed handoff is retried by the next call: groups already submitted
        # are kept, only the missing ones are submitted.
        dependencies = []
        state = {"source_jobs": parents, "target": str(target),
                 "jobs": list(previous["jobs"]) if previous else []}
        if previous is not None:
            state["previous_errors"] = [*previous.get("previous_errors", []), previous["error"]]
        try:
            for parent in [*parents, settings["cache_job"]]:
                status = finished_job_status(parent)
                if status is None:
                    # Purged from PBS history (e.g. cache job 9127937, 2026-12-13):
                    # parents are vouched for by their clean summaries above; the
                    # cache job only by a readiness marker it wrote itself.
                    if parent == settings["cache_job"]:
                        marker = target / "CACHE_READY.json"
                        if (not marker.is_file()
                                or json.loads(marker.read_text()).get("job") != parent):
                            raise RuntimeError(
                                f"ProLong cache job {parent} purged from PBS without its readiness marker")
                    continue
                if status["job_state"] == "F":
                    if status.get("Exit_status") != 0:
                        raise RuntimeError(f"Required PBS job failed: {parent}")
                else:
                    dependencies.append(parent)
            if settings["cache_job"] not in dependencies and not (target / "CACHE_READY.json").is_file():
                raise RuntimeError("ProLong cache job succeeded without a readiness marker")
            # An eight-group target starts groups 0-3; each clean group g releases
            # g+4 (run_allocation), keeping the user within capacity max_queued=5.
            target_groups = len(capacity_groups(target))
            initial = 4 if target_groups == 8 else target_groups
            for group in range(len(state["jobs"]), initial):
                state["jobs"].append(submit_successor(target, group, *dependencies))
                core.save(receipt, state)
            core.save(receipt, state)
        except (RuntimeError, subprocess.CalledProcessError) as error:
            state["error"] = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
            core.save(receipt, state)
            raise


def stop_workers(workers):
    """SIGTERM every process group of slot workers that are still running."""
    for proc in workers.values():
        if proc.poll() is None:
            for pgid in {proc.pid, *(pgid for _, pgid in pg.session_processes(proc.pid))}:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def run_allocation(experiment, group, previous):
    start = time.monotonic()
    job = os.environ["PBS_JOBID"]
    deadline = start + (RUN_SECONDS if group is None
                        else allocation_seconds(job, CAPACITY_RUN_SECONDS))
    resume = group is not None and "input_tokens_per_step" in json.loads(
        (experiment / "plan.json").read_text())
    if (group is not None and training_dataset(experiment) == "prolong"
            and not (experiment / "CACHE_READY.json").is_file()):
        raise RuntimeError("Capacity training requires the verified shared cache")
    groups = capacity_groups(experiment) if group is not None else ()
    owned = groups[group] if group is not None else group_slots(None)
    ids = owned
    if previous is not None:
        if not resume or previous.get("next_job") != job:
            raise RuntimeError(f"Refusing unexpected allocation {job} for group {group}")
        ids = tuple(previous["pending_slots"])
        if not ids or tuple(sorted(set(ids))) != ids or any(i not in owned for i in ids):
            raise ValueError(f"Invalid pending slots for group {group}: {ids}")
    sizes = len(owned) if group is None else group_nodes(experiment, group)
    allocation = dict(zip(owned, partition(Path(os.environ["PBS_NODEFILE"]), sizes)))
    hosts = {i: allocation[i] for i in ids}
    logs = experiment / "logs"
    suffix = "" if group is None else f"-group{group}"
    attempt = f"-{job}" if resume else ""
    allocation_path = experiment / f"allocation{suffix}{attempt}.json"
    if allocation_path.exists():
        raise FileExistsError(allocation_path)
    core.save(allocation_path, dict(job=job, slots=list(hosts.values()),
                                   slot_ids=ids, started=pg.now_utc()))
    workers = {}
    env = {key: value for key, value in os.environ.items() if not key.startswith("AGPT_")}
    for i, slot_hosts in hosts.items():
        (logs / f"slot{i:02}{attempt}.hosts").write_text("\n".join(slot_hosts) + "\n")

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        # Distinct launch windows even if two separate allocations start together.
        offset = 0 if group is None else group * STAGGER
        for local_index, i in enumerate(ids):
            method, index = SLOTS[i]
            stride = 1 if group is None else 4
            time.sleep(max(0, start + offset + local_index * stride * STAGGER - time.monotonic()))
            with (logs / f"slot{i:02}{attempt}.log").open("x") as stream:
                print(f"{pg.now_utc()} {method} {serial.STAGES[index]} on {hosts[i]}",
                      file=stream, flush=True)
                workers[i] = subprocess.Popen(
                    [sys.executable, __file__, str(experiment), "slot", str(i), str(deadline),
                     str(start + len(ids) * stride * STAGGER),
                     *(["--resume"] if resume else [])],
                    env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                )
        while any(proc.poll() is None for proc in workers.values()) and time.monotonic() < deadline + 40:
            time.sleep(5)
    finally:
        stop_workers(workers)
        codes = [workers[i].poll() if i in workers else None for i in ids]
        pending = [i for i, rc in zip(ids, codes) if resume and rc in UNFINISHED]
        failed = list(previous["failed_slots"]) if previous else []
        failed.extend(i for i, rc in zip(ids, codes) if rc != 0 and i not in pending)
        summary = dict(job=job, finished=pg.now_utc(), slot_ids=ids,
                       slot_exit_codes=codes, pending_slots=pending, failed_slots=failed)
        summary_path = experiment / f"summary{suffix}.json"
        core.save(summary_path, summary)
        if resume:
            core.save(experiment / f"summary{suffix}{attempt}.json", summary)
    if pending and all(rc is not None for rc in codes):
        try:
            summary["next_job"] = submit_successor(experiment, group, job)
        except subprocess.CalledProcessError as error:
            summary["submission_error"] = error.stderr.strip()
            core.save(summary_path, summary)
            raise RuntimeError(f"Continuation qsub failed: {summary['submission_error']}") from error
        core.save(experiment / f"summary{suffix}{attempt}.json", summary)
        core.save(summary_path, summary)
        return 0  # Release the afterok successor; slot failures remain in the summary.
    if failed or pending:
        return 1
    if resume:
        if len(groups) == 8 and group < 4:
            try:
                summary["next_group_job"] = submit_successor(experiment, group + 4, job)
            except subprocess.CalledProcessError as error:
                summary["submission_error"] = error.stderr.strip()
                core.save(summary_path, summary)
                raise RuntimeError(f"Next group qsub failed: {summary['submission_error']}") from error
            core.save(experiment / f"summary{suffix}{attempt}.json", summary)
            core.save(summary_path, summary)
        try:
            handoff(experiment, job)
        except Exception as error:  # noqa: BLE001
            # This group finished cleanly: exit 0 anyway, so ProLong groups that
            # were already submitted (afterok on this job) are not deleted.
            # handoff.json records the error; a later handoff() call retries.
            summary["handoff_error"] = f"{type(error).__name__}: {error}"
            core.save(summary_path, summary)
            print(f"{pg.now_utc()} handoff failed: {summary['handoff_error']}", file=sys.stderr, flush=True)
    return 0


# Packed mode (2026-12-16): one large PBS job (prod: >= 256 nodes, <= 12 h in
# queue "small") runs many slots of one fixed-schedule root at once, each on
# its planned_nodes() hosts. Plan field:
#   "packed": {"queue": "prod", "nodes": 256, "walltime": "12:00:00",
#              "slots": [slot ids in priority order]}
# Slot state comes from the runs' result.json files. A leg first resumes the
# started slots, then starts new ones in plan order while hosts remain. When a
# slot finishes clean, its hosts start deferred slots (backfill) if at least
# BACKFILL_MIN_SECONDS remain; hosts of failed slots are not reused in that
# leg. Pending slots continue in one afterok successor job. Packed jobs never
# hand off to ProLong (that data is being replaced).
# With 50-step saves a late 20B start may reach no DCP before the leg ends;
# train() keeps such a run resume_pending, so only those node-hours are lost.
BACKFILL_MIN_SECONDS = 2400  # 20B HF load (~8-10 min) plus first steps
# A slot whose training crashed (CRASHED) is relaunched once on the same hosts
# if at least this much of the leg is left (user decision 2026-12-18); a second
# crash in the leg leaves its hosts idle in case a node is bad.
RETRY_MIN_SECONDS = 2400


def walltime_seconds(text):
    if not re.fullmatch(r"\d{1,3}:\d\d:\d\d", text):
        raise ValueError(f"Invalid walltime: {text!r}")
    hours, minutes, seconds = map(int, text.split(":"))
    return 3600 * hours + 60 * minutes + seconds


def packed_plan(experiment):
    plan = json.loads((experiment / "plan.json").read_text())
    packed = plan.get("packed")
    if packed is None or "input_tokens_per_step" not in plan:
        raise ValueError("Packed mode needs a fixed-schedule plan with a 'packed' field")
    slots = tuple(packed["slots"])
    if (not slots or len(set(slots)) != len(slots)
            or any(not 0 <= i < CHAIN_BASE + len(CHAIN_SLOTS) for i in slots)):
        raise ValueError(f"Invalid packed slots: {slots}")
    walltime_seconds(packed["walltime"])
    if type(packed["nodes"]) is not int or packed["nodes"] < 1:
        raise ValueError(f"Invalid packed node count: {packed['nodes']!r}")
    return dict(packed, slots=slots)


def slot_spec(slot_id):
    """(method, stage indices) of a slot.

    Base slots 0-15: one stage, except 2B shared 16K slots that continue with
    cumulative 32K. Chain slots 16-19: cumulative chains (CHAIN_SLOTS).
    """
    if 0 <= slot_id < len(SLOTS):
        method, index = SLOTS[slot_id]
        return method, ((index, SECOND) if serial.STAGES[index] == ("2b", "shared", 16384)
                        else (index,))
    if CHAIN_BASE <= slot_id < CHAIN_BASE + len(CHAIN_SLOTS):
        return CHAIN_SLOTS[slot_id - CHAIN_BASE]
    raise ValueError(f"Unknown slot {slot_id}")


def slot_stages(slot_id):
    return slot_spec(slot_id)[1]


def is_chain(slot_id):
    return CHAIN_BASE <= slot_id < CHAIN_BASE + len(CHAIN_SLOTS)


def slot_runs(experiment, slot_id):
    method, stages = slot_spec(slot_id)
    return [serial.stage_paths(method, index, experiment)[2] for index in stages]


def parent_stage(stage):
    """The stage a cumulative stage starts from (same rule as core.source)."""
    size, mode, length = stage
    if mode != "cumulative":
        raise ValueError(f"{stage} is not cumulative")
    return (size, "shared" if length == 32768 else "cumulative", length // 2)


def child_stage(stage):
    """The cumulative stage that starts from this stage's export, if any."""
    size, mode, length = stage
    if mode == "independent" or length >= 131072:
        return None
    return (size, "cumulative", length * 2)


def run_status(experiment, method, index):
    path = serial.stage_paths(method, index, experiment)[2] / "result.json"
    return json.loads(path.read_text())["status"] if path.is_file() else None


def chain_ready(experiment, slot_id):
    """A chain can start once the parent of its first stage trained clean."""
    method, stages = slot_spec(slot_id)
    parent = serial.STAGES.index(parent_stage(serial.STAGES[stages[0]]))
    return run_status(experiment, method, parent) == "clean"


def chain_blocked(experiment, slot_id):
    """A chain whose first parent failed can never start (failed slots are not retried)."""
    if not is_chain(slot_id) or slot_started(experiment, slot_id):
        return False
    method, stages = slot_spec(slot_id)
    parent = serial.STAGES.index(parent_stage(serial.STAGES[stages[0]]))
    return run_status(experiment, method, parent) == "failed"


def launchable(experiment, slot_id):
    return not is_chain(slot_id) or slot_started(experiment, slot_id) or chain_ready(experiment, slot_id)


def main_failed(experiment):
    path = experiment / "summary-packed.json"
    return set(json.loads(path.read_text()).get("failed_slots", [])) if path.is_file() else set()


def lease_nodes(queue, cap, sizes):
    """Smallest lease for these slots: their total (at most cap), but prod needs 256."""
    nodes = min(cap, sum(sizes))
    return max(PROD_MIN_NODES, nodes) if queue == "prod" else nodes


def slot_done(experiment, slot_id):
    return all((run / "result.json").is_file()
               and json.loads((run / "result.json").read_text())["status"] == "clean"
               for run in slot_runs(experiment, slot_id))


def slot_started(experiment, slot_id):
    return any(run.exists() for run in slot_runs(experiment, slot_id))


def slot_size(experiment, slot_id):
    return max(planned_nodes(experiment, serial.STAGES[index]) for index in slot_stages(slot_id))


def select_packed(experiment, candidates, hosts):
    """Slots to launch now: started candidates first, then new ones, in plan order, while they fit.

    Base slots always go before chain slots (2026-12-17: 2B cumulative chains
    only use hosts the base slots leave idle). A started slot that does not fit
    waits (deferred) and keeps its node count.
    """
    chosen, used = set(), 0
    for chains in (False, True):
        for started in (True, False):
            for i in candidates:
                if (is_chain(i) == chains and slot_started(experiment, i) == started
                        and used + slot_size(experiment, i) <= hosts):
                    chosen.add(i)
                    used += slot_size(experiment, i)
    return tuple(i for i in candidates if i in chosen)


def submit_packed_successor(experiment, packed, parent, pending=None):
    prefix = "pg19" if training_dataset(experiment) == "PG19" else "prolong"
    # Lease only what the pending slots need (2026-12-17), never more than plan nodes.
    nodes = (packed["nodes"] if pending is None else
             lease_nodes(packed["queue"], packed["nodes"], [slot_size(experiment, i) for i in pending]))
    command = ["qsub", "-A", "AuroraGPT", "-q", packed["queue"], "-l", f"select={nodes}",
               "-l", f"walltime={packed['walltime']}", "-N", f"{prefix}_packed", "-o",
               str(experiment / "logs"), "-W", f"depend=afterok:{parent}", "-v",
               f"PROLONG_WAVE_ROOT={experiment},PROLONG_WAVE_PACKED=1",
               str(serial.HOME / "job_prolong_wave.sh")]
    if os.environ.get("PROLONG_WAVE_DRY_SUCCESSOR") == "1":
        return None, command
    return qsub(command, f"{experiment.name} packed"), command


def require_cache(experiment):
    """ProLong ranks must reuse the prebuilt Arrow cache of the experiment's data.

    Without it every rank of every slot would build it at startup (hours, idle nodes).
    """
    marker = experiment / "CACHE_READY.json"
    if not marker.is_file():
        raise RuntimeError(f"ProLong training requires the verified shared cache: {marker}")
    data = json.loads(marker.read_text()).get("data")
    if data is not None and Path(data) != serial.prolong_data(experiment):
        raise RuntimeError(f"{marker} was built for {data}, not {serial.prolong_data(experiment)}")


def run_packed(experiment):
    packed = packed_plan(experiment)
    if training_dataset(experiment) == "prolong":
        require_cache(experiment)
    groups = capacity_groups(experiment)
    with ExitStack() as stack:
        # Exclude a concurrent packed job and any capacity job of the same groups.
        names = ["packed", *(f"group{g}" for g, owned in enumerate(groups)
                             if set(owned) & set(packed["slots"]))]
        for name in names:
            lock = stack.enter_context((experiment / "logs" / f"{name}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = experiment / "summary-packed.json"
        previous = json.loads(path.read_text()) if path.exists() else None
        return packed_allocation(experiment, packed, previous)


def packed_allocation(experiment, packed, previous):
    start = time.monotonic()
    job = os.environ["PBS_JOBID"]
    deadline = start + allocation_seconds(job, walltime_seconds(packed["walltime"]) - 2 * LEG_END_MARGIN)
    if previous is not None and previous.get("next_job") != job:
        raise RuntimeError(f"Refusing unexpected packed allocation {job}")
    failed = list(previous["failed_slots"]) if previous else []
    candidates = tuple(i for i in packed["slots"] if i not in failed and not slot_done(experiment, i)
                       and not chain_blocked(experiment, i))
    nodefile = Path(os.environ["PBS_NODEFILE"])
    free = list(dict.fromkeys(nodefile.read_text().split()))
    if any(not re.fullmatch(r"[\w.-]+", host) for host in free):
        raise ValueError(f"Invalid PBS host in {nodefile}")
    # Chain slots wait until their parent trained clean (possibly later in this leg).
    initial = select_packed(experiment, [i for i in candidates if launchable(experiment, i)], len(free))
    if not initial:
        raise RuntimeError(f"No packed slot fits: candidates {candidates}, {len(free)} hosts")
    deferred = [i for i in candidates if i not in initial]
    logs = experiment / "logs"
    attempt = f"-{job}"
    allocation_path = experiment / f"allocation-packed{attempt}.json"
    if allocation_path.exists():
        raise FileExistsError(allocation_path)
    hosts, workers, launches, backfilled, retried = {}, {}, [], [], []
    for i in initial:
        size = slot_size(experiment, i)
        hosts[i], free = tuple(free[:size]), free[size:]
    core.save(allocation_path, dict(job=job, slot_ids=list(initial),
                                   slot_nodes=[len(hosts[i]) for i in initial],
                                   slots=[hosts[i] for i in initial], deferred_slots=deferred,
                                   idle_hosts=len(free), started=pg.now_utc()))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("AGPT_") and key != "PROLONG_WAVE_RETRY"}

    def launch(i, second_not_before, retry=0):
        method, stages = slot_spec(i)
        label = [serial.STAGES[k] for k in stages] if is_chain(i) else serial.STAGES[stages[0]]
        (logs / f"slot{i:02}{attempt}.hosts").write_text("\n".join(hosts[i]) + "\n")
        with (logs / f"slot{i:02}{attempt}{f'-r{retry}' if retry else ''}.log").open("x") as stream:
            print(f"{pg.now_utc()} {method} {label} on {len(hosts[i])} nodes "
                  f"{hosts[i]}{f' (in-leg retry {retry} after a crash)' if retry else ''}",
                  file=stream, flush=True)
            workers[i] = subprocess.Popen(
                [sys.executable, __file__, str(experiment), "slot", str(i), str(deadline),
                 str(second_not_before), "--resume"],
                env=dict(env, PROLONG_WAVE_RETRY=str(retry)), stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        launches.append(i)

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    summary_path = experiment / "summary-packed.json"
    try:
        for local_index, i in enumerate(initial):
            time.sleep(max(0, start + local_index * STAGGER - time.monotonic()))
            launch(i, start + len(initial) * STAGGER)
        released = set()
        # Release and backfill before checking for running workers, so deferred
        # slots still start when the last running ones finish together.
        while time.monotonic() < deadline + 40:
            for i, proc in list(workers.items()):
                if i not in released and proc.poll() is not None:
                    if (proc.returncode == CRASHED and i not in retried
                            and deadline - time.monotonic() >= RETRY_MIN_SECONDS):
                        retried.append(i)
                        launch(i, time.monotonic(), retry=1)
                        continue
                    released.add(i)
                    if proc.returncode == 0:  # hosts of a failed slot may be bad: keep them idle
                        free.extend(hosts[i])
            if deadline - time.monotonic() >= BACKFILL_MIN_SECONDS:
                base_waiting = False
                for i in list(deferred):
                    chain = is_chain(i)
                    # Chains only take hosts no base slot is waiting for.
                    if chain and (base_waiting or not launchable(experiment, i)):
                        continue
                    size = slot_size(experiment, i)
                    if size <= len(free):
                        hosts[i], free = tuple(free[:size]), free[size:]
                        deferred.remove(i)
                        backfilled.append(i)
                        launch(i, time.monotonic())
                    elif not chain:
                        base_waiting = True
            if all(proc.poll() is not None for proc in workers.values()):
                break
            time.sleep(5)
    finally:
        stop_workers(workers)
        codes = {i: workers[i].poll() if i in workers else None for i in [*initial, *backfilled]}
        failed.extend(i for i, rc in codes.items() if rc not in (0, *UNFINISHED))
        unfinished = [i for i in candidates if i in deferred or codes.get(i) in UNFINISHED]
        # Only base slots need a successor; unfinished chains continue in a
        # successor if there is one (idle hosts), otherwise in the combined job.
        pending = [i for i in unfinished if not is_chain(i)]
        chain_pending = [i for i in unfinished if is_chain(i) and not chain_blocked(experiment, i)]
        summary = dict(job=job, finished=pg.now_utc(), slot_ids=list(codes),
                       slot_exit_codes=list(codes.values()), backfilled_slots=backfilled,
                       retried_slots=retried, slot_nodes={str(i): len(hosts[i]) for i in codes},
                       deferred_slots=deferred, pending_slots=pending,
                       chain_pending_slots=chain_pending, failed_slots=failed)
        core.save(summary_path, summary)
        core.save(experiment / f"summary-packed{attempt}.json", summary)
    if pending and all(rc is not None for rc in codes.values()):
        try:
            summary["next_job"], summary["successor_command"] = submit_packed_successor(
                experiment, packed, job, pending)
        except subprocess.CalledProcessError as error:
            summary["submission_error"] = error.stderr.strip()
            core.save(summary_path, summary)
            raise RuntimeError(f"Packed continuation qsub failed: {summary['submission_error']}") from error
        core.save(experiment / f"summary-packed{attempt}.json", summary)
        core.save(summary_path, summary)
        return 0  # Release the afterok successor; slot failures remain in the summary.
    if not pending:
        # This root's packed slots are finished: start the cumulative chains once
        # every root of the combined plan is finished too (kickoff_combined).
        try:
            combined = maybe_kickoff_combined(experiment, job)
            if combined is not None:
                summary["combined_job"] = combined
        except Exception as error:  # noqa: BLE001
            summary["combined_kickoff_error"] = f"{type(error).__name__}: {error}"
            print(f"{pg.now_utc()} combined kickoff failed: {summary['combined_kickoff_error']}",
                  file=sys.stderr, flush=True)
        core.save(experiment / f"summary-packed{attempt}.json", summary)
        core.save(summary_path, summary)
    return 1 if failed or pending else 0


# Cumulative chains (2026-12-17) ------------------------------------------------
# One chain slot trains its cumulative stages in order on fixed hosts. Before a
# stage it exports the parent (1 host, aux) unless VERIFIED, and for LongRoPE
# searches the stage profile with candidates in parallel on up to SEARCH_HOSTS
# of its hosts. A phase that cannot finish in this leg returns RESUME.

def chain_slot(experiment, slot_id, deadline):
    method, stages = slot_spec(slot_id)
    job = os.environ["PBS_JOBID"]
    hostfile = experiment / "logs" / f"slot{slot_id:02}-{job}.hosts"
    hosts = hostfile.read_text().split()
    with (experiment / "logs" / f"slot{slot_id:02}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index in stages:
            stage = serial.STAGES[index]
            if run_status(experiment, method, index) == "clean":
                continue
            root, _, _, profile = serial.stage_paths(method, index, experiment)
            receipt = root / "logs" / f"chain-{core.tag(stage)}.json"
            parent = parent_stage(stage)
            parent_index = serial.STAGES.index(parent)
            if run_status(experiment, method, parent_index) != "clean":
                core.save(receipt, dict(status="blocked", phase="parent", parent=core.tag(parent)))
                return 1
            # Weights come from the parent's final DCP (sharded load); the verified
            # HF export still provides config/tokenizer, the LongRoPE search source
            # and evaluation.
            parent_run = serial.stage_paths(method, parent_index, experiment)[2]
            init = core.checkpoints(parent_run).get(core.total_steps(root, parent))
            if init is None:
                core.save(receipt, dict(status="blocked", phase="parent", parent=core.tag(parent),
                                        reason="final parent DCP missing"))
                return 1
            phases = []
            if not (core.model(root, parent) / "VERIFIED.json").is_file():
                phases.append(("export", parent_index, EXPORT_PHASE_SECONDS[stage[0]]))
            if method == "longrope" and not profile.is_file():
                phases.append(("search", index, SEARCH_PHASE_SECONDS))
            for kind, stage_id, needed in phases:
                if deadline - time.monotonic() < needed:
                    core.save(receipt, dict(status="blocked", phase=kind, reason="walltime"))
                    return RESUME
                budget = str(max(1, int(deadline - time.monotonic()) - 45))
                env = dict(os.environ, PBS_NODEFILE=str(hostfile))
                if kind == "export":
                    command = ["mpiexec", "-n", "1", "--ppn", "1", "--hosts", hosts[0], "--envall",
                               "--cpu-bind", "none", str(core.PYTHON), __file__, str(experiment),
                               "aux", method, str(stage_id), kind, budget]
                else:
                    # The search driver stays on this (mom) node and starts each
                    # candidate with mpiexec on its own host: no nested mpiexec.
                    command = [str(pg.EVAL_PYTHON), __file__, str(experiment),
                               "aux", method, str(stage_id), kind, budget]
                    env["PROLONG_SEARCH_HOSTS"] = ",".join(hosts[:SEARCH_HOSTS])
                log = root / "logs" / f"chain-{core.tag(stage)}-{kind}{attempt_suffix()}.log"
                core.save(receipt, dict(status="running", phase=kind, log=str(log)))
                rc = execute(command, log, deadline, env=env)
                if rc:
                    core.save(receipt, dict(status="blocked", phase=kind, exit_code=rc, log=str(log),
                                            **({"reason": "walltime"} if rc == 124 else {})))
                    return RESUME if rc == 124 else 1
            if deadline - time.monotonic() < CHAIN_TRAIN_SECONDS[stage[0]]:
                core.save(receipt, dict(status="blocked", phase="train", reason="walltime"))
                return RESUME
            core.save(receipt, dict(status="started", phase="train"))
            rc = train(experiment, method, index, hostfile, 31200 + slot_id, deadline, resume=True,
                       init_checkpoint=init)
            if rc:
                return rc
            core.save(receipt, dict(status="clean", phase="train"))
    return 0


# Combined packed job: one prod lease runs the chain slots of several roots.
# Coordinator directory under experiments/ with plan.json:
#   {"kind": "combined_cumulative", "roots": {"pg19": "<experiments name>", ...},
#    "queue": "prod", "nodes": 256, "walltime": "12:00:00",
#    "slots": [["pg19", 19], ...]}   (priority order)
# Each root's plan names the coordinator in "combined". When a root's packed
# job finishes with nothing pending, kickoff_combined() submits the combined
# job once every root is finished. Legs continue with afterok successors whose
# lease is lease_nodes() of the pending chains (prod: at least 256).

def ref_key(ref):
    return f"{ref[0]}:{ref[1]}"


def combined_plan(coordinator):
    plan = json.loads((coordinator / "plan.json").read_text())
    if plan.get("kind") != "combined_cumulative":
        raise ValueError(f"{coordinator} is not a combined cumulative plan")
    experiments = serial.HOME / "experiments"
    roots = {}
    for name, folder in plan["roots"].items():
        root = (experiments / folder).resolve()
        root.relative_to(experiments)
        if "input_tokens_per_step" not in json.loads((root / "plan.json").read_text()):
            raise ValueError(f"{root} needs a fixed-schedule plan")
        roots[name] = root
    slots = tuple((name, int(i)) for name, i in plan["slots"])
    if not slots or len(set(slots)) != len(slots):
        raise ValueError(f"Invalid combined slots: {slots}")
    for name, i in slots:
        if name not in roots or not CHAIN_BASE <= i < CHAIN_BASE + len(CHAIN_SLOTS):
            raise ValueError(f"Invalid combined slot {name}:{i}")
        sizes = {planned_nodes(roots[name], serial.STAGES[index]) for index in slot_stages(i)}
        if len(sizes) != 1:
            raise ValueError(f"Chain {name}:{i} needs one node count for all stages, got {sizes}")
        nodes = next(iter(sizes))
        for index in slot_stages(i):
            fixed_schedule(serial.STAGES[index], nodes)  # raises on an invalid layout
    walltime_seconds(plan["walltime"])
    if type(plan["nodes"]) is not int or plan["nodes"] < 1:
        raise ValueError(f"Invalid combined node count: {plan['nodes']!r}")
    return dict(plan, roots=roots, slots=slots)


def combined_candidates(cplan, failed):
    """(eligible, blocked) chain refs: eligible = started or parent clean, not done/failed."""
    eligible, blocked = [], []
    for ref in cplan["slots"]:
        experiment = cplan["roots"][ref[0]]
        if (ref_key(ref) in failed or slot_done(experiment, ref[1])
                or ref[1] in main_failed(experiment) or chain_blocked(experiment, ref[1])):
            continue
        if slot_started(experiment, ref[1]) or chain_ready(experiment, ref[1]):
            eligible.append(ref)
        else:
            blocked.append(ref)
    return eligible, blocked


def ref_size(cplan, ref):
    return slot_size(cplan["roots"][ref[0]], ref[1])


def select_refs(cplan, candidates, hosts):
    """Chains in plan priority order while they fit (20B first even if a 2B chain
    started in a packed leg; a started chain keeps its size and waits for backfill)."""
    chosen, used = set(), 0
    for ref in candidates:
        size = ref_size(cplan, ref)
        if used + size <= hosts:
            chosen.add(ref)
            used += size
    return tuple(ref for ref in candidates if ref in chosen)


def submit_combined(coordinator, cplan, nodes, parent=None):
    command = ["qsub", "-A", "AuroraGPT", "-q", cplan["queue"], "-l", f"select={nodes}",
               "-l", f"walltime={cplan['walltime']}", "-N", "cumulative_packed", "-o",
               str(coordinator / "logs"),
               *(["-W", f"depend=afterok:{parent}"] if parent else []), "-v",
               f"PROLONG_WAVE_ROOT={coordinator},PROLONG_WAVE_ACTION=combined",
               str(serial.HOME / "job_prolong_wave.sh")]
    if os.environ.get("PROLONG_WAVE_DRY_SUCCESSOR") == "1":
        return None, command
    return qsub(command, f"{coordinator.name} combined"), command


def kickoff_combined(coordinator, caller):
    """Submit the first combined job once every root's packed job is finished (once)."""
    cplan = combined_plan(coordinator)
    (coordinator / "logs").mkdir(exist_ok=True)
    with (coordinator / "logs" / "kickoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = coordinator / "kickoff.json"
        if receipt.is_file() and json.loads(receipt.read_text()).get("job"):
            return None
        for experiment in cplan["roots"].values():
            path = experiment / "summary-packed.json"
            if not path.is_file() or json.loads(path.read_text())["pending_slots"]:
                return None  # that root's packed legs are still training
        eligible, blocked = combined_candidates(cplan, [])
        state = dict(checked=pg.now_utc(), by=caller, slots=[ref_key(r) for r in eligible],
                     blocked=[ref_key(r) for r in blocked])
        if not eligible:
            core.save(receipt, dict(state, skipped="no eligible chain"))
            return None
        nodes = lease_nodes(cplan["queue"], cplan["nodes"], [ref_size(cplan, r) for r in eligible])
        job, command = submit_combined(coordinator, cplan, nodes)
        core.save(receipt, dict(state, job=job, nodes=nodes, command=command))
        return job


def maybe_kickoff_combined(experiment, caller):
    name = json.loads((experiment / "plan.json").read_text()).get("combined")
    if name is None:
        return None
    coordinator = (serial.HOME / "experiments" / name).resolve()
    coordinator.relative_to(serial.HOME / "experiments")
    return kickoff_combined(coordinator, caller)


def run_combined(coordinator):
    cplan = combined_plan(coordinator)
    for experiment in cplan["roots"].values():
        if training_dataset(experiment) == "prolong":
            require_cache(experiment)
    (coordinator / "logs").mkdir(exist_ok=True)
    with (coordinator / "logs" / "combined.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = coordinator / "summary-combined.json"
        previous = json.loads(path.read_text()) if path.exists() else None
        return combined_allocation(coordinator, cplan, previous)


def combined_allocation(coordinator, cplan, previous):
    start = time.monotonic()
    job = os.environ["PBS_JOBID"]
    deadline = start + allocation_seconds(job, walltime_seconds(cplan["walltime"]) - 2 * LEG_END_MARGIN)
    if previous is not None and previous.get("next_job") != job:
        raise RuntimeError(f"Refusing unexpected combined allocation {job}")
    failed = list(previous["failed_slots"]) if previous else []
    candidates, blocked = combined_candidates(cplan, failed)
    nodefile = Path(os.environ["PBS_NODEFILE"])
    free = list(dict.fromkeys(nodefile.read_text().split()))
    if any(not re.fullmatch(r"[\w.-]+", host) for host in free):
        raise ValueError(f"Invalid PBS host in {nodefile}")
    initial = select_refs(cplan, candidates, len(free))
    if not initial:
        raise RuntimeError(f"No chain fits: candidates {candidates}, {len(free)} hosts")
    deferred = [ref for ref in candidates if ref not in initial]
    attempt = f"-{job}"
    allocation_path = coordinator / f"allocation-combined{attempt}.json"
    if allocation_path.exists():
        raise FileExistsError(allocation_path)
    hosts, workers, backfilled, retried = {}, {}, [], []
    for ref in initial:
        size = ref_size(cplan, ref)
        hosts[ref], free = tuple(free[:size]), free[size:]
    core.save(allocation_path, dict(job=job, slots=[ref_key(r) for r in initial],
                                   slot_nodes=[len(hosts[r]) for r in initial],
                                   hosts=[hosts[r] for r in initial],
                                   deferred_slots=[ref_key(r) for r in deferred],
                                   blocked_slots=[ref_key(r) for r in blocked],
                                   idle_hosts=len(free), started=pg.now_utc()))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("AGPT_") and key != "PROLONG_WAVE_RETRY"}

    def launch(ref, second_not_before, retry=0):
        experiment, i = cplan["roots"][ref[0]], ref[1]
        logs = experiment / "logs"
        (logs / f"slot{i:02}{attempt}.hosts").write_text("\n".join(hosts[ref]) + "\n")
        method, stages = slot_spec(i)
        with (logs / f"slot{i:02}{attempt}{f'-r{retry}' if retry else ''}.log").open("x") as stream:
            print(f"{pg.now_utc()} combined {method} {[serial.STAGES[k] for k in stages]} on "
                  f"{len(hosts[ref])} nodes {hosts[ref]}"
                  f"{f' (in-leg retry {retry} after a crash)' if retry else ''}", file=stream, flush=True)
            workers[ref] = subprocess.Popen(
                [sys.executable, __file__, str(experiment), "slot", str(i), str(deadline),
                 str(second_not_before), "--resume"],
                env=dict(env, PROLONG_WAVE_RETRY=str(retry)), stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True,
            )

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    summary_path = coordinator / "summary-combined.json"
    try:
        for local_index, ref in enumerate(initial):
            time.sleep(max(0, start + local_index * STAGGER - time.monotonic()))
            launch(ref, start + len(initial) * STAGGER)
        released = set()
        while time.monotonic() < deadline + 40:
            for ref, proc in list(workers.items()):
                if ref not in released and proc.poll() is not None:
                    if (proc.returncode == CRASHED and ref not in retried
                            and deadline - time.monotonic() >= RETRY_MIN_SECONDS):
                        retried.append(ref)
                        launch(ref, time.monotonic(), retry=1)
                        continue
                    released.add(ref)
                    if proc.returncode == 0:  # hosts of a failed slot may be bad: keep them idle
                        free.extend(hosts[ref])
            if deadline - time.monotonic() >= BACKFILL_MIN_SECONDS:
                for ref in list(deferred):
                    size = ref_size(cplan, ref)
                    if size <= len(free):
                        hosts[ref], free = tuple(free[:size]), free[size:]
                        deferred.remove(ref)
                        backfilled.append(ref)
                        launch(ref, time.monotonic())
            if all(proc.poll() is not None for proc in workers.values()):
                break
            time.sleep(5)
    finally:
        stop_workers(workers)
        codes = {ref: workers[ref].poll() if ref in workers else None for ref in [*initial, *backfilled]}
        failed.extend(ref_key(ref) for ref, rc in codes.items() if rc not in (0, *UNFINISHED))
        pending = [ref for ref in candidates if ref in deferred or codes.get(ref) in UNFINISHED]
        summary = dict(job=job, finished=pg.now_utc(), slot_ids=[ref_key(r) for r in codes],
                       slot_exit_codes=list(codes.values()),
                       backfilled_slots=[ref_key(r) for r in backfilled],
                       retried_slots=[ref_key(r) for r in retried],
                       slot_nodes={ref_key(r): len(hosts[r]) for r in codes},
                       deferred_slots=[ref_key(r) for r in deferred],
                       blocked_slots=[ref_key(r) for r in blocked],
                       pending_slots=[ref_key(r) for r in pending], failed_slots=failed)
        core.save(summary_path, summary)
        core.save(coordinator / f"summary-combined{attempt}.json", summary)
    if pending and all(rc is not None for rc in codes.values()):
        nodes = lease_nodes(cplan["queue"], cplan["nodes"], [ref_size(cplan, r) for r in pending])
        try:
            summary["next_job"], summary["successor_command"] = submit_combined(
                coordinator, cplan, nodes, job)
        except subprocess.CalledProcessError as error:
            summary["submission_error"] = error.stderr.strip()
            core.save(summary_path, summary)
            raise RuntimeError(f"Combined continuation qsub failed: {summary['submission_error']}") from error
        core.save(coordinator / f"summary-combined{attempt}.json", summary)
        core.save(summary_path, summary)
        return 0  # Release the afterok successor; slot failures remain in the summary.
    return 1 if failed or pending else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("action", choices=("prepare", "configure-fixed", "cache", "run", "slot", "aux",
                                           "combined", "kickoff"))
    parser.add_argument("arguments", nargs="*")
    parser.add_argument("--group", type=int, choices=range(8))
    parser.add_argument("--capacity", action="store_true")
    parser.add_argument("--dataset", choices=("prolong", "PG19"), default="prolong")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--data-path", type=Path, help="prepare: ProLong data root (default: 512K conversion)")
    args = parser.parse_args()
    if args.packed and (args.action != "run" or args.group is not None):
        parser.error("--packed only applies to 'run' without --group")
    root = args.experiment.resolve()
    root.relative_to(serial.HOME / "experiments")
    if args.action == "prepare":
        prepare(root, capacity=args.capacity, dataset=args.dataset, data_path=args.data_path)
    elif args.action == "configure-fixed":
        configure_fixed(root)
    elif args.action == "cache":
        warm_cache(root)
    elif args.action == "run" and args.packed:
        return run_packed(root)
    elif args.action == "run":
        return run(root, args.group)
    elif args.action == "combined":
        return run_combined(root)
    elif args.action == "kickoff":
        print(kickoff_combined(root, "manual"))
    elif args.action == "slot":
        index, deadline, next_wave = args.arguments
        if int(index) >= CHAIN_BASE:
            if not args.resume:
                parser.error("chain slots run only with --resume (combined job)")
            return chain_slot(root, int(index), float(deadline))
        return slot(root, int(index), float(deadline), float(next_wave), resume=args.resume)
    else:
        method, index, kind, budget = args.arguments
        auxiliary(root, method, int(index), kind, int(budget))


if __name__ == "__main__":
    sys.exit(main())
