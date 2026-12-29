"""Isolated PG19 LongRoPE sweep with plan-controlled capacity training."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "runtime"))
import post50 as core  # noqa: E402

ROOT = HOME / "experiments/pg19_post50"
STAGES = [(size, mode, length) for size in ("2b", "20b")
          for mode, lengths in (("shared", (16384,)),
                                ("independent", (32768, 65536, 131072)),
                                ("cumulative", (32768, 65536, 131072)))
          for length in lengths]
original_parameters = core.parameters


def topology(stage, nodes=6, steps=400, cp=None):
    """Layout of one training. `cp` overrides the default context-parallel
    degree (plan "cp_overrides"), e.g. CP 2 instead of 4 so a 10-node slot can
    run 12 ranks/node: 10 x 12 = 120 ranks divide by TP x CP = 8 but not 16."""
    size, _, length = stage
    tp = 2 if size == "2b" and length == 16384 else 4
    if cp is None:
        cp = ({16384: 1, 32768: 1, 65536: 2, 131072: 4} if size == "2b"
              else {16384: 1, 32768: 2, 65536: 4, 131072: 4})[length]
    elif cp not in (1, 2, 4, 8) or length % cp:
        raise ValueError(f"Unsupported CP {cp!r} for {stage}")
    if type(nodes) is not int or not 1 <= nodes <= 32:
        raise ValueError(f"Unsupported PG19 node count: {nodes}")
    ppn = next((ranks for ranks in range(12, 0, -1)
                if nodes * ranks % (tp * cp) == 0), None)
    if ppn is None:
        raise ValueError(f"No valid ranks/node for {stage} on {nodes} nodes")
    world = nodes * ppn
    fsdp = world // (tp * cp)
    return dict(nodes=nodes, ranks_per_node=ppn, world_size=world,
                tp=tp, cp=cp, pp=1, fsdp=fsdp,
                lbs=1, gradient_accumulation=1, gbs=fsdp,
                tokens_per_stage=fsdp * length * steps)


def planned_topology(stage, plan):
    nodes = plan.get("training_node_overrides", {}).get(
        core.tag(stage), plan.get("training_nodes", 6))
    steps = plan.get("stage_steps", {}).get(core.tag(stage), plan.get("steps", 400))
    cp = plan.get("cp_overrides", {}).get(core.tag(stage))
    return topology(stage, nodes, steps, cp)


def layout_env(stage, plan):
    """TP, CP and ranks/node of the planned layout, as launcher env vars.

    The launchers' own parameters() hard-code TP/CP per sequence length; these
    values must override them so the launch matches the plan (and its steps)."""
    layout = planned_topology(stage, plan)
    values = {"AGPT_TP": str(layout["tp"]), "AGPT_CP": str(layout["cp"]),
              "AGPT_PPN": str(layout["ranks_per_node"])}
    # Rolling checkpoint interval per model size (plan "checkpoint_interval",
    # e.g. {"20b": 5}); milestones are saved too (checkpoint.py _should_save).
    interval = plan.get("checkpoint_interval", {}).get(stage[0])
    if interval is not None:
        if type(interval) is not int or interval < 1:
            raise ValueError(f"Bad checkpoint_interval for {stage[0]}: {interval!r}")
        values["AGPT_CKPT_INTERVAL"] = str(interval)
    # Communicator setup timeout per model size (plan "init_timeout_seconds",
    # e.g. {"20b": 1800}) -> torchtitan --comm.init_timeout_seconds.
    timeout = plan.get("init_timeout_seconds", {}).get(stage[0])
    if timeout is not None:
        if type(timeout) is not int or timeout < 1:
            raise ValueError(f"Bad init_timeout_seconds for {stage[0]}: {timeout!r}")
        values["AGPT_INIT_TIMEOUT"] = str(timeout)
    # Per-rank cross-entropy diagnostics per model size (plan "loss_diag",
    # e.g. {"2b": true, "20b": true}) -> torchtitan/tools/loss_diag.py.
    if plan.get("loss_diag", {}).get(stage[0]) is True:
        values["AGPT_LOSS_DIAG"] = "1"
    return values


TRAINING_QUEUES = ("capacity", "debug-scaling")


def aux_queue(plan):
    """Queue for single-node search, export and continuation-guard jobs."""
    queue = plan.get("aux_queue", "capacity")
    if queue not in TRAINING_QUEUES:
        raise ValueError(f"Unsupported PG19 auxiliary queue: {queue!r}")
    return queue


def guard_queue(plan):
    """Queue for continuation guards. Keep it separate from the training/aux
    queue when that queue allows only one queued job per user (debug-scaling),
    otherwise a guard and the next real job would compete for that one slot."""
    queue = plan.get("guard_queue", aux_queue(plan))
    if queue not in TRAINING_QUEUES + ("debug",):
        raise ValueError(f"Unsupported PG19 guard queue: {queue!r}")
    return queue


def training_walltime(root):
    plan_path = root / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    walltime = plan.get("training_walltime", "06:00:00")
    if walltime not in ("00:30:00", "01:00:00", "02:00:00", "04:00:00", "06:00:00",
                        "48:00:00", "72:00:00"):
        raise ValueError(f"Unsupported PG19 training walltime: {walltime}")
    return walltime


def parameters(root, stage):
    values = original_parameters(root, stage, dataset="PG19")
    plan_path = root / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    rotation = plan.get("cp_rotate_overrides", {}).get(core.tag(stage))
    if rotation is not None:
        if rotation not in ("allgather", "alltoall"):
            raise ValueError(f"Unsupported PG19 CP rotation: {rotation!r}")
        values["AGPT_CP_ROTATE_METHOD"] = rotation
    layout = planned_topology(stage, plan)
    hours, minutes, seconds = map(int, training_walltime(root).split(":"))
    seconds += hours * 3600 + minutes * 60
    values.update(AGPT_TRAIN_TIMEOUT=str(seconds - 600),
                  AGPT_WALLTIME_S=str(seconds),
                  **layout_env(stage, plan))
    run = root / "runs" / core.tag(stage)
    available = core.checkpoints(run)
    if available:
        folders = {path.parent for path in available.values()}
        if len(folders) != 1:
            raise RuntimeError(f"Multiple PG19 checkpoint folders: {folders}")
        values["AGPT_CHECKPOINT_FOLDER"] = str(next(iter(folders)).resolve())
        reset = plan.get("dataloader_reset")
        latest = available[max(available)].resolve()
        if reset and latest == Path(reset["checkpoint"]).resolve():
            if (reset["stage"] != list(stage) or reset["step"] != max(available)
                    or reset["to_dp"] != layout["fsdp"]):
                raise ValueError("PG19 dataloader reset does not match the resume topology")
            values["AGPT_RESET_DATALOADER"] = "1"
            print(f"[DATA RESET] {latest}: DP {reset['from_dp']} -> "
                  f"{reset['to_dp']}; restoring model/optimizer/step, not data position",
                  flush=True)
    return values


def submit(root, action):
    if action is None:
        count = len(STAGES) * len(core.milestones(root))
        (root / "DONE").write_text(
            f"{len(STAGES)} PG19 LongRoPE stages; {count} verified milestone exports.\n")
        return
    stage = STAGES[action["index"]]
    plan_path = root / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    nodes = planned_topology(stage, plan)["nodes"]
    search = action["action"] == "search"
    walltime = (training_walltime(root) if action["action"] == "train"
                else "01:00:00")
    if action["action"] == "export":
        nodes = plan.get("export_nodes", nodes)
        if type(nodes) is not int or not 1 <= nodes <= 16:
            raise ValueError(f"Unsupported PG19 export nodes: {nodes}")
        walltime = plan.get("export_walltime", "01:00:00")
        if walltime not in ("00:15:00", "01:00:00", "02:00:00"):
            raise ValueError(f"Unsupported PG19 export walltime: {walltime}")
    # Search and export use the plan's single-node queue (default capacity).
    queue = aux_queue(plan)
    if action["action"] == "train":
        queue = plan.get("training_queue", "capacity")
        if queue not in TRAINING_QUEUES:
            raise ValueError(f"Unsupported PG19 training queue: {queue!r}")
        if queue == "debug-scaling" and (nodes > 256 or walltime > "01:00:00"):
            raise ValueError("debug-scaling allows at most 256 nodes and 01:00:00")
    result = subprocess.run(
        ["qsub", "-A", "AuroraGPT", "-q", queue, "-l",
         f"select={1 if search else nodes}", "-l", f"walltime={walltime}",
         "-l", "filesystems=home:flare", "-N", f"lrpg_{stage[0]}_{stage[2]}",
         "-j", "oe", "-o", str(root / "logs"),
         "-v", f"LONGROPE_ROOT={root}", str(HOME / "job_pg19_longrope.sh")],
        capture_output=True, text=True, check=True)
    job = result.stdout.strip()
    if not job.split(".")[0].isdigit():
        raise RuntimeError(f"Unexpected qsub response: {job!r}")
    state = dict(action, job=job, stage=stage)
    core.save(root / "state.json", state)
    with (root / "submissions.jsonl").open("a") as stream:
        stream.write(json.dumps(state) + "\n")
    print(json.dumps(state), flush=True)


def reserve_continuation(root, parent):
    receipt = root / "logs" / f"continuation_{parent}.json"
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            return json.loads(receipt.read_text())["job"]
        plan_path = root / "plan.json"
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
        result = subprocess.run(
            ["qsub", "-A", "AuroraGPT", "-q", guard_queue(plan), "-l", "select=1",
             "-l", "walltime=00:05:00", "-l", "filesystems=home:flare",
             "-W", f"depend=afterany:{parent}", "-N", "lrpg_continue",
             "-j", "oe", "-o", str(root / "logs" / f"continue_after_{parent}.log"),
             "-v", f"LONGROPE_ROOT={root},PG19_CONTINUE_PARENT={parent}",
             str(HOME / "job_pg19_longrope.sh")],
            check=True, capture_output=True, text=True)
        job = result.stdout.strip()
        if not job.split(".")[0].isdigit():
            raise RuntimeError(f"Unexpected continuation qsub response: {job!r}")
        core.save(receipt, {"job": job, "parent": parent})
        print(f"[CONTINUATION] Reserved {job} afterany:{parent}", flush=True)
        return job


def continue_after(root, parent):
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / "DONE").exists():
            return
        if (root / "HALT").exists():
            raise RuntimeError((root / "HALT").read_text())
        state = json.loads((root / "state.json").read_text())
        if state["job"] != parent:
            print("[CONTINUATION] Parent already submitted its successor; no duplicate.",
                  flush=True)
            return
        submit(root, core.next_action(root, state["index"]))


core.STAGES = STAGES
core.parameters = parameters
core.submit = submit


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    for name in ("profiles", "search", "logs", "runs", "models", "evaluation"):
        (root / name).mkdir()
    core.save(root / "plan.json", {
        "dataset": "PG19", "stages": STAGES, "steps": 400,
        "milestones": core.MILESTONES, "exports": 112,
        "training_queue": "capacity", "training_nodes": 6,
        "training_walltime": "06:00:00", "training_timeout_seconds": 21000,
        "search_queue": "capacity", "search_nodes": 1,
        "topology": [{"stage": stage, **topology(stage)} for stage in STAGES],
        "search": {"population": 8, "generations": 8, "samples": 4,
                   "split": "PG19 validation"},
        "initialization": "shared/direct use original weights; cumulative uses preceding verified stage",
        "sampling": "Unseeded streaming PG19 order, as in YaRN+PG19; seeded checkpoints keep their seed",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "start", "run", "reserve", "continue"))
    args = parser.parse_args()
    root = Path(os.environ.get("LONGROPE_ROOT", ROOT)).resolve()
    root.relative_to(HOME / "experiments")
    if args.action == "prepare":
        prepare(root)
        return
    plan = json.loads((root / "plan.json").read_text())
    if plan["stages"] != [list(s) for s in STAGES] or plan["dataset"] != "PG19":
        raise ValueError("Incompatible PG19 LongRoPE plan")
    os.environ["LONGROPE_ROOT"] = str(root)
    if args.action == "continue":
        continue_after(root, os.environ["PG19_CONTINUE_PARENT"])
        return
    if args.action == "reserve":
        state = json.loads((root / "state.json").read_text())
        reserve_continuation(root, state["job"])
        return
    if args.action == "start":
        with (root / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (root / "state.json").exists() or (root / "HALT").exists():
                raise FileExistsError("Existing experiment state/HALT")
            for pattern in ("train-*.parquet", "validation-*.parquet"):
                if not list((core.BASE / "assets/hf/datasets/pg19/data").glob(pattern)):
                    raise FileNotFoundError(pattern)
            submit(root, core.next_action(root, 0))
        return
    state = json.loads((root / "state.json").read_text())
    if state["job"] != os.environ["PBS_JOBID"]:
        raise RuntimeError("Stale/duplicate job refused")
    reserve_continuation(root, state["job"])
    if state["action"] == "search":
        with (root / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            import search

            try:
                rc = search.run(argparse.Namespace(
                    root=root, stage=state["index"], budget_seconds=2700,
                    samples=4, population=8, generations=8, seed=1234))
                if rc not in (0, 124):
                    raise RuntimeError(f"Search failed rc={rc}")
                submit(root, core.next_action(root, state["index"]))
            except Exception as error:
                (root / "HALT").write_text(f"{type(error).__name__}: {error}\n")
                raise
    else:
        sys.argv = [sys.argv[0], "run"]
        core.main()


if __name__ == "__main__":
    main()
