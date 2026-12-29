"""Parallel PG19 runner: one PBS job trains several LongRoPE and YaRN models at once.

The main (LongRoPE) root owns the plan and the job chain; plan `companions`
lists further experiment roots (currently one YaRN root). The allocation
(plan `job_nodes`, e.g. 64) is split into slots of `training_nodes` (e.g. 4).
Every ready training gets a whole slot; trainings start in batches of
TRAIN_BATCH at least TRAIN_STAGGER_SECONDS apart (so the slots do not all hit
rendezvous and the checkpoint read at once), and slots held for trainings
still waiting are not handed to searches/exports. Ready LongRoPE RoPE searches
and HF exports run on single spare nodes via `mpiexec --hosts`. Stage progress is
derived from disk (profiles, DCP checkpoints, verified exports), so each job
continues where the previous one stopped. Both methods use the shared
persisted PG19 data seed (experiments/SHARED_DATA_SEED.json).

One job runs at a time. Shortly before its walltime ends a job submits its
successor if work remains. A 5-minute guard job (plan `guard_queue`) waits on
each job; it resubmits only if PBS killed that job before it could submit,
and it also makes sure the successor has a guard of its own.
A failure halts only that stage (runs/<tag>/HALT in its root) and the stages
that depend on it; the main root's HALT stops everything. A training whose
output stops for STALL_SECONDS is stopped (and halted if it made no progress).

Commands (LONGROPE_ROOT selects the main root):
  prepare --reuse-profiles-from DIR --yarn-root DIR   create both roots
  start                                               submit the first job
  status                                              print per-stage progress
  run / guard                                         used inside PBS jobs
  task search|export METHOD INDEX ARG                 used on one node via mpiexec
"""

import argparse
import datetime
import fcntl
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "runtime"))
import pg19_post50 as pg  # noqa: E402  (also binds the PG19 stages into core)

core = pg.core
STAGES = pg.STAGES
EVAL_PYTHON = core.BASE / "llm_evaluation/.venv-post2b/bin/python"
JOB_SCRIPT = HOME / "job_pg19_parallel.sh"
LONGROPE_LAUNCHER = core.LAUNCH / "job_agpt_post.sh"
YARN_HOME = core.BASE / "xpu_launcher"
YARN_LAUNCHER = YARN_HOME / "job_agpt_post.sh"
YARN_TORCHTITAN = YARN_HOME / "xpu_torchtitan/torchtitan_repo"

MARGIN = 420            # seconds kept free before walltime: teardown + successor
TERMINATE_AT = 120      # seconds before the deadline: SIGTERM tasks still running
KILL_AT = 45            # seconds before the deadline: SIGKILL them
POLL_SECONDS = 30
TRAIN_BATCH = 2              # trainings started together in one start window...
TRAIN_STAGGER_SECONDS = 60   # ...and at least this long between start windows
STALL_SECONDS = 15 * 60  # no training output for this long: treat as hung
MIN_TRAIN = {"2b": 25 * 60, "20b": 40 * 60}   # shorter legs risk a no-progress HALT
MIN_EXPORT = {"2b": 15 * 60, "20b": 45 * 60}
MIN_SEARCH = 15 * 60
MAX_EXPORT_ATTEMPTS = 3
MAX_CONSECUTIVE_CRASHES = 2
LOCK_WAIT_SECONDS = 180
QUEUE_LIMITS = {"debug-scaling": (256, 3600), "debug": (2, 3600)}
METHODS = ("longrope", "yarn")
_yarn_core = None


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def seconds(walltime):
    hours, minutes, secs = map(int, walltime.split(":"))
    return hours * 3600 + minutes * 60 + secs


def yarn_core():
    """The YaRN controller module (xpu_launcher/post50.py), loaded on demand."""
    global _yarn_core
    if _yarn_core is None:
        spec = importlib.util.spec_from_file_location("yarn_pg19_core", YARN_HOME / "post50.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Use the checkpoint scanner that skips NaN-quarantined 'poisoned' steps,
        # and per-stage final steps for model paths (source of cumulative
        # stages, AGPT_FINAL_OUT), both read from the YaRN root's plan.
        module.checkpoints = core.checkpoints
        module.model = core.model
        _yarn_core = module
    return _yarn_core


def session_processes(sid):
    """(pid, pgid) of live (non-zombie) processes in session `sid`.

    Tasks start with start_new_session=True, so every process a launcher
    starts keeps this session id even after `timeout` moves itself into its
    own process group."""
    found = []
    if not isinstance(sid, int):
        return found
    try:
        names = os.listdir("/proc")
    except OSError:
        return found
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as stream:
                rest = stream.read().rsplit(")", 1)[1].split()
            state, pgrp, session = rest[0], int(rest[2]), int(rest[3])
        except (OSError, IndexError, ValueError):
            continue
        if session == sid and state != "Z":
            found.append((int(name), pgrp))
    return found


def load_plan(root):
    plan = json.loads((root / "plan.json").read_text())
    if plan.get("mode") != "parallel":
        raise ValueError(f"Not a parallel PG19 plan: {root}")
    slot, nodes = plan["training_nodes"], plan["job_nodes"]
    if type(slot) is not int or type(nodes) is not int or slot < 1 or nodes < slot:
        raise ValueError(f"job_nodes {nodes} must be at least training_nodes {slot}")
    later = plan.get("cumulative_job_nodes", nodes)
    if type(later) is not int or later < slot:
        raise ValueError(f"cumulative_job_nodes {later} must be at least training_nodes {slot}")
    queue = plan["training_queue"]
    limit = QUEUE_LIMITS.get(queue)
    if limit and (max(nodes, later) > limit[0] or seconds(plan["training_walltime"]) > limit[1]):
        raise ValueError(f"{queue} allows at most {limit[0]} nodes and {limit[1]} s")
    if plan["guard_queue"] == queue and queue in QUEUE_LIMITS:
        raise ValueError("guard_queue must differ from training_queue on a one-queued-job queue")
    for companion in plan.get("companions", []):
        if companion["method"] not in METHODS:
            raise ValueError(f"Unknown companion method {companion['method']!r}")
    return plan


def locked(path, wait=LOCK_WAIT_SECONDS):
    """Open and exclusively lock `path`, retrying for up to `wait` seconds.

    A guard holds the controller lock for a few seconds only, while a live job
    holds it for its whole allocation, so a bounded wait tells them apart."""
    stream = path.open("a")
    deadline = time.monotonic() + wait
    while True:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return stream
        except BlockingIOError:
            if time.monotonic() >= deadline:
                stream.close()
                raise
            time.sleep(2)


# --------------------------------------------------------------------------
# Experiments and stage progress, derived from disk
# --------------------------------------------------------------------------

class Experiment:
    def __init__(self, method, root):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.root = method, Path(root)

    def label(self, index):
        return f"{self.method}:{core.tag(STAGES[index])}"

    def run_dir(self, index):
        return self.root / "runs" / core.tag(STAGES[index])

    def __repr__(self):
        return f"Experiment({self.method}, {self.root})"


def experiments(root):
    plan = load_plan(root)
    found = [Experiment("longrope", root)]
    for companion in plan.get("companions", []):
        found.append(Experiment(companion["method"], Path(companion["root"])))
    return found


def parent_index(stage):
    size, mode, length = stage
    if mode != "cumulative":
        return None
    return STAGES.index((size, "shared" if length == 32768 else "cumulative", length // 2))


def status(exp, index):
    """One of: halted, blocked, search, train, export, done (+ pending exports)."""
    if not isinstance(exp, Experiment):          # older call style: status(root, i)
        exp = Experiment("longrope", exp)
    root, stage = exp.root, STAGES[index]
    run = exp.run_dir(index)
    if (run / "HALT").exists():
        return {"state": "halted", "reason": (run / "HALT").read_text().strip()}
    parent = parent_index(stage)
    if parent is not None and not (core.model(root, STAGES[parent]) / "VERIFIED.json").is_file():
        return {"state": "blocked", "parent": parent}
    if exp.method == "longrope" and not (root / "profiles" / f"{core.tag(stage)}.json").exists():
        return {"state": "search"}
    available = core.checkpoints(run)
    milestones = core.milestones(root, stage)
    exports = [step for step in milestones if step in available
               and not (core.model(root, stage, step) / "VERIFIED.json").exists()]
    final = core.total_steps(root, stage)
    if final not in available:
        if (run / "DONE").exists():
            return {"state": "halted",
                    "reason": f"launcher DONE before step {final}: {(run / 'DONE').read_text().strip()}"}
        return {"state": "train", "exports": exports, "step": max(available, default=0)}
    if exports:
        return {"state": "export", "exports": exports, "step": max(available)}
    missing = [step for step in milestones
               if not (core.model(root, stage, step) / "VERIFIED.json").is_file()]
    if missing:
        return {"state": "halted", "reason": f"milestone checkpoints missing: {missing}"}
    return {"state": "done"}


def halt_stage(exp, index, message):
    if not isinstance(exp, Experiment):
        exp = Experiment("longrope", exp)
    run = exp.run_dir(index)
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "HALT").exists():
        (run / "HALT").write_text(message.rstrip() + "\n")


def safe_status(exp, index):
    """status() that turns an unexpected error into a HALT of that stage only."""
    try:
        return status(exp, index)
    except Exception as error:
        halt_stage(exp, index, f"status check failed: {type(error).__name__}: {error}")
        return {"state": "halted", "reason": str(error)}


def all_status(exps):
    """{experiment index: [status per stage]} for a list of experiments."""
    return {e: [safe_status(exp, i) for i in range(len(STAGES))] for e, exp in enumerate(exps)}


def dead(statuses):
    """Indices (of one experiment's statuses) that can never finish."""
    result = set()
    for index, st in enumerate(statuses):
        if st["state"] == "halted" or (st["state"] == "blocked" and st["parent"] in result):
            result.add(index)
    return result


# --------------------------------------------------------------------------
# Scheduler (one PBS job)
# --------------------------------------------------------------------------

class Task:
    def __init__(self, e, kind, index, step, hosts, proc, extra=None):
        self.e, self.kind, self.index, self.step = e, kind, index, step
        self.hosts, self.proc, self.extra = hosts, proc, extra or {}
        self.started = time.monotonic()

    @property
    def key(self):
        return (self.e, self.kind, self.index, self.step)


class Scheduler:
    def __init__(self, root, hosts, deadline, *, job="local", spawn=None,
                 clock=time.monotonic, log=None, on_tick=None, on_deadline=None):
        self.root = Path(root)
        self.plan = load_plan(self.root)
        self.exps = experiments(self.root)
        # Nodes named in plan "exclude_hosts" (short names, e.g. a node that
        # produced a NaN) are never used, even if PBS allocates them.
        banned = set(self.plan.get("exclude_hosts", []))
        self.excluded = [h for h in hosts if h.split(".")[0] in banned]
        hosts = [h for h in hosts if h.split(".")[0] not in banned]
        size = self.plan["training_nodes"]
        usable = len(hosts) - len(hosts) % size
        self.slots = [hosts[i:i + size] for i in range(0, usable, size)]
        # Nodes left over after whole slots (e.g. 64 = 6 x 10 + 4) form a spare
        # pool for single-node searches and exports.
        self.spare = list(hosts[usable:])
        self.deadline, self.clock, self.job = deadline, clock, job
        self.spawn = spawn or self._spawn
        self.log = log or (lambda message: print(f"[{now_utc()}] {message}", flush=True))
        self.on_tick, self.on_deadline = on_tick, on_deadline
        self.deadline_handled = False
        self.stopping = None          # None, "term" or "kill"
        self.launches = 0
        self.last_train_window = None   # clock() when the latest training batch started
        self.tasks = {}
        self.busy = set()
        self.logs = self.root / "logs" / f"parallel_{job.split('.')[0]}"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.yarn_script = None

    # -- resources ---------------------------------------------------------
    def remaining(self):
        return self.deadline - self.clock()

    def free_slots(self):
        return [(n, slot) for n, slot in enumerate(self.slots) if not self.busy.intersection(slot)]

    def free_slot(self):
        free = self.free_slots()
        return free[0] if free else None

    def free_host(self, reserve=0):
        # Prefer spare nodes, then nodes in slots that are already partly used,
        # so whole slots stay free for trainings; then the highest free slot,
        # but never one of the `reserve` whole slots held for trainings.
        spare = [h for h in self.spare if h not in self.busy]
        if spare:
            return spare[0]
        partial = [h for slot in self.slots if self.busy.intersection(slot)
                   for h in slot if h not in self.busy]
        if partial:
            return partial[0]
        free = self.free_slots()
        if len(free) <= reserve:
            return None
        return free[-1][1][-1]

    def running(self, e, kind, index, step=None):
        return (e, kind, index, step) in self.tasks

    def task_log(self, e, kind, index, step):
        exp = self.exps[e]
        return self.logs / (f"{exp.method}_{core.tag(STAGES[index])}_{kind}"
                            f"{'' if step is None else step}.log")

    # -- process launch ----------------------------------------------------
    def _yarn_launcher(self):
        # Freeze the YaRN launcher for this job, as the YaRN controller does.
        if self.yarn_script is None:
            self.yarn_script = self.logs / "job_agpt_post_yarn.sh"
            shutil.copyfile(YARN_LAUNCHER, self.yarn_script)
        return self.yarn_script

    def _spawn(self, e, kind, index, step, hosts, extra):
        exp = self.exps[e]
        stage = STAGES[index]
        tag = core.tag(stage)
        logfile = self.task_log(e, kind, index, step).open("a")
        env = {k: v for k, v in os.environ.items() if not k.startswith("AGPT_")}
        env["LONGROPE_ROOT"] = str(self.root)
        short = self.job.split(".")[0]
        if exp.method == "yarn":
            env.pop("LONGROPE_PROFILE", None)
            env.update(TORCHTITAN_ROOT=str(YARN_TORCHTITAN), PYTHONPATH=str(HOME / "runtime"),
                       POST50_ROOT=str(exp.root))
        if kind == "train":
            hostfile = self.logs / f"hosts_slot{extra['slot']}.txt"
            hostfile.write_text("\n".join(hosts) + "\n")
            if exp.method == "longrope":
                env.update(pg.parameters(exp.root, stage))
                command = ["bash", str(LONGROPE_LAUNCHER)]
            else:
                env.update(yarn_core().parameters(exp.root, stage, dataset="PG19"))
                env.update(schedule_env(exp.root, stage, self.plan))
                command = ["bash", str(self._yarn_launcher())]
            # Both methods launch the planned layout (plan cp_overrides etc.),
            # not the TP/CP their parameters() hard-code per sequence length.
            env.update(pg.layout_env(stage, self.plan))
            env.update(PBS_NODEFILE=str(hostfile),
                       AGPT_JOB_TAG=f"slot{extra['slot']}_{exp.method}_{tag}",
                       AGPT_TRAIN_TIMEOUT=str(extra["timeout"]),
                       AGPT_WALLTIME_S=str(extra["walltime"]),
                       # one port per launch: a slot can be reused in the same job
                       MASTER_PORT=str(31000 + extra["launch"] % 500))
        else:
            cache = HOME / "experiments/pg19_post50/cache/.cache"
            env.update(VLLM_CACHE_ROOT=str(cache / f"vllm_{short}_{exp.method}_{tag}_{kind}"),
                       TORCHINDUCTOR_CACHE_DIR=str(cache / f"inductor_{short}_{exp.method}_{tag}_{kind}"))
            argument = str(extra["budget"]) if kind == "search" else str(step)
            command = ["timeout", "--kill-after=30", str(extra["budget"]),
                       "mpiexec", "-n", "1", "--ppn", "1", "--hosts", hosts[0],
                       "--envall", "--cpu-bind", "none",
                       str(EVAL_PYTHON), str(HOME / "pg19_parallel.py"),
                       "task", kind, exp.method, str(index), argument]
        logfile.write(f"\n=== {now_utc()} job {self.job} {kind} {exp.label(index)} "
                      f"step={step} hosts={','.join(hosts)}\n$ {' '.join(command)}\n")
        logfile.flush()
        # Own process group, so stopping a task also stops timeout/mpiexec/ranks.
        return subprocess.Popen(command, env=env, stdout=logfile, stderr=subprocess.STDOUT,
                                cwd=str(HOME), start_new_session=True)

    def start(self, e, kind, index, step, hosts, extra=None):
        exp = self.exps[e]
        run = exp.run_dir(index)
        extra = dict(extra or {})
        self.launches += 1
        extra["launch"] = self.launches
        if kind == "train":
            history = run / "NAN_HISTORY"
            extra["nan_before"] = len(history.read_text().splitlines()) if history.exists() else 0
            extra["step_before"] = max(core.checkpoints(run), default=0)
        try:
            proc = self.spawn(e, kind, index, step, hosts, extra)
        except Exception as error:   # profile/source validation, bad plan, ...
            halt_stage(exp, index, f"{kind} could not start in job {self.job}: "
                                   f"{type(error).__name__}: {error}")
            self.log(f"HALT {exp.label(index)}: {kind} failed to start: {error}")
            return
        task = Task(e, kind, index, step, hosts, proc, extra)
        self.tasks[task.key] = task
        self.busy.update(hosts)
        self.log(f"start {kind} {exp.label(index)}"
                 f"{'' if step is None else f' step {step}'} on {','.join(hosts)}"
                 f" ({int(self.remaining() // 60)} min left)")

    def _signal(self, task, which):
        """Signal every process group in the task's session (launcher, timeout,
        run scripts, mpiexec), not only the launcher's own group."""
        sid = task.proc.pid
        groups = {pgid for _, pgid in session_processes(sid)}
        if isinstance(sid, int):
            groups.add(sid)
        for group in groups:
            try:
                os.killpg(group, which)
            except OSError:
                pass
        try:
            task.proc.send_signal(which)
        except Exception:
            pass

    def draining(self, task):
        """True while a finished launcher still has live processes (e.g. ranks
        behind mpiexec). Keeps its hosts busy and escalates TERM -> KILL."""
        if not session_processes(task.proc.pid):
            return False
        now = time.time()
        label = self.exps[task.e].label(task.index)
        since = task.extra.setdefault("drain_since", now)
        if since == now:
            self.log(f"drain: {task.kind} {label} launcher exited but its processes remain; stopping them")
            self._signal(task, signal.SIGTERM)
            return True
        if now - since > 300:
            self.log(f"drain: {task.kind} {label} processes still alive after 5 min; releasing hosts anyway")
            return False
        if now - since > 90 and not task.extra.get("drain_killed"):
            task.extra["drain_killed"] = True
            self._signal(task, signal.SIGKILL)
        return True

    def signal_tasks(self, which):
        for task in self.tasks.values():
            self._signal(task, which)

    def check_stalls(self):
        """Stop trainings whose output stopped (e.g. a collective hang)."""
        for task in self.tasks.values():
            if task.kind != "train":
                continue
            if task.extra.get("stalled"):
                # Still alive 90 s after SIGTERM: kill the whole process group.
                if not task.extra.get("stall_killed") and time.time() > task.extra["stall_kill_after"]:
                    task.extra["stall_killed"] = True
                    self._signal(task, signal.SIGKILL)
                continue
            try:
                quiet = time.time() - os.path.getmtime(self.task_log(task.e, task.kind,
                                                                     task.index, task.step))
            except OSError:
                continue
            if quiet > STALL_SECONDS:
                task.extra["stalled"] = int(quiet)
                task.extra["stall_kill_after"] = time.time() + 90
                self.log(f"stall: {self.exps[task.e].label(task.index)} wrote nothing for "
                         f"{int(quiet // 60)} min; stopping it")
                self._signal(task, signal.SIGTERM)

    # -- completion --------------------------------------------------------
    def export_attempt(self, exp, index, step):
        counter = exp.run_dir(index) / f"EXPORT_ATTEMPTS_step{step}"
        counter.parent.mkdir(parents=True, exist_ok=True)
        count = int(counter.read_text()) + 1 if counter.exists() else 1
        counter.write_text(f"{count}\n")
        return count

    def reap(self):
        for key, task in list(self.tasks.items()):
            rc = task.proc.poll()
            if rc is None or self.draining(task):
                continue
            del self.tasks[key]
            self.busy.difference_update(task.hosts)
            exp = self.exps[task.e]
            label = f"{task.kind} {exp.label(task.index)}{'' if task.step is None else f' step {task.step}'}"
            run = exp.run_dir(task.index)
            if rc == 0:
                self.log(f"finished {label} rc=0")
                continue
            if self.stopping and not task.extra.get("stalled"):   # deadline stop
                self.log(f"stopped {label} at the deadline (rc={rc}); resumes next job")
                continue
            progressed = False
            if task.kind == "train":
                try:
                    progressed = max(core.checkpoints(run), default=0) > task.extra.get("step_before", 0)
                except Exception:
                    progressed = False
            resumable, why = False, ""
            if task.extra.get("stalled"):
                if progressed and not (run / "HALT").exists():
                    resumable, why = True, "stalled after making progress"
            else:
                if task.kind in ("train", "search") and rc == 124:
                    resumable, why = True, "time budget used"
                if task.kind == "train" and not resumable:
                    history = run / "NAN_HISTORY"
                    after = len(history.read_text().splitlines()) if history.exists() else 0
                    if after > task.extra.get("nan_before", 0):
                        resumable, why = True, "NaN retry recorded"
                    elif progressed and not (run / "HALT").exists():
                        resumable, why = True, "checkpoint progress made"
                if task.kind == "export" and rc in (124, 137):
                    attempts = self.export_attempt(exp, task.index, task.step)
                    if attempts < MAX_EXPORT_ATTEMPTS:
                        resumable, why = True, f"export timed out (attempt {attempts})"
            if resumable:
                self.log(f"finished {label} rc={rc}: {why}; will resume")
                continue
            reason = (f"stalled: no output for {task.extra['stalled'] // 60} min, no checkpoint progress"
                      if task.extra.get("stalled") else f"failed rc={rc}")
            halt_stage(exp, task.index, f"{label} {reason} in job {self.job}; log {self.logs}")
            self.log(f"HALT {exp.label(task.index)}: {task.kind} {reason}")

    # -- one scheduling pass -------------------------------------------------
    def tick(self):
        self.reap()
        if self.stopping or (self.root / "HALT").exists():
            return False
        self.check_stalls()
        left = self.remaining()
        statuses = all_status(self.exps)
        gone = {e: dead(sts) for e, sts in statuses.items()}
        # Keep one whole slot free only for a training that could start now.
        # Blocked (cumulative) stages wait on exports, so they must not hold
        # back the very exports that unblock them.
        needs_slot = any(
            st["state"] == "train" and not self.running(e, "train", i)
            and left >= MIN_TRAIN[STAGES[i][0]] + MARGIN
            for e, sts in statuses.items() for i, st in enumerate(sts))
        launched = False
        # Trainings start TRAIN_BATCH at a time, one batch per start window
        # (>= TRAIN_STAGGER_SECONDS apart), so the slots do not all hit
        # rendezvous and the checkpoint read at the same moment.
        now = self.clock()
        window_open = (self.last_train_window is None
                       or now - self.last_train_window >= TRAIN_STAGGER_SECONDS)
        started = waiting = 0
        for e, sts in statuses.items():                # 1. trainings: whole slots
            for index, st in enumerate(sts):
                if st["state"] != "train" or self.running(e, "train", index):
                    continue
                if left < MIN_TRAIN[STAGES[index][0]] + MARGIN:
                    continue
                if not window_open or started >= TRAIN_BATCH:
                    waiting += 1                       # starts in a later window
                    continue
                free = self.free_slot()
                if free is None:
                    break
                number, slot = free
                self.start(e, "train", index, None, slot,
                           {"slot": number, "timeout": int(left - MARGIN), "walltime": int(left)})
                launched = True
                if self.running(e, "train", index):
                    started += 1
        if started:
            self.last_train_window = now
        # Whole slots held for trainings waiting on a later start window; the
        # searches and exports below must not take them in the meantime.
        held = min(waiting, len(self.free_slots()))
        if started and waiting:
            self.log(f"stagger: {waiting} more training(s) wait for later start windows "
                     f"({TRAIN_BATCH} per {TRAIN_STAGGER_SECONDS} s)")
        for e, sts in statuses.items():                # 2. searches (LongRoPE): one node
            for index, st in enumerate(sts):
                if st["state"] != "search" or self.running(e, "search", index):
                    continue
                if left < MIN_SEARCH + MARGIN:
                    continue
                host = self.free_host(reserve=held)
                if host is None:
                    break
                self.start(e, "search", index, None, [host], {"budget": int(left - MARGIN - 120)})
                launched = True
        for e, sts in statuses.items():                # 3. exports: one node each
            for index, st in enumerate(sts):
                for step in st.get("exports", []):
                    if self.running(e, "export", index, step):
                        continue
                    # Never export the newest checkpoint of a live training: a
                    # NaN at that step would quarantine it while it is read.
                    if self.running(e, "train", index) and step >= st.get("step", 0):
                        continue
                    if left < MIN_EXPORT[STAGES[index][0]] + MARGIN:
                        continue
                    host = self.free_host(reserve=max(held, int(needs_slot)))
                    if host is None:
                        break
                    self.start(e, "export", index, step, [host], {"budget": int(left - MARGIN)})
                    launched = True
        # A training waiting for its start window counts as pending work, so
        # run() keeps polling even if every running task has already ended.
        return launched or waiting > 0

    def run(self, sleep=time.sleep):
        self.log(f"job {self.job}: {len(self.slots)} slots x {self.plan['training_nodes']} nodes, "
                 f"{len(self.exps)} experiment(s), {int(self.remaining() // 60)} min")
        if self.excluded:
            self.log(f"excluded host(s) (plan exclude_hosts): {', '.join(self.excluded)}")
        while True:
            launched = self.tick()
            if self.on_tick:
                self.on_tick()
            left = self.remaining()
            if left <= MARGIN and not self.deadline_handled:
                # Submit the successor now, whatever is still running: a task
                # that overruns must not cost the chain its next job.
                self.deadline_handled = True
                if self.on_deadline:
                    self.on_deadline(all_status(self.exps))
            if self.tasks and left <= KILL_AT and self.stopping != "kill":
                self.stopping = "kill"
                self.log(f"deadline: killing {len(self.tasks)} task(s)")
                self.signal_tasks(signal.SIGKILL)
            elif self.tasks and left <= TERMINATE_AT and not self.stopping:
                self.stopping = "term"
                self.log(f"deadline: stopping {len(self.tasks)} task(s)")
                self.signal_tasks(signal.SIGTERM)
            if not self.tasks and not launched:
                break          # nothing running and nothing more can start in this job
            sleep(POLL_SECONDS)
        return all_status(self.exps)


# --------------------------------------------------------------------------
# Job chain: submission, guard, end-of-job decision
# --------------------------------------------------------------------------

def record_submission(root, job, kind, nodes=None):
    state = {"job": job, "mode": "parallel", "kind": kind, "nodes": nodes,
             "submitted_at_utc": now_utc()}
    core.save(root / "state.json", state)
    with (root / "submissions.jsonl").open("a") as stream:
        stream.write(json.dumps(state) + "\n")
    print(json.dumps(state), flush=True)


def job_nodes(root, statuses=None):
    """Allocation size for the next job.

    `job_nodes` while any shared/independent stage still needs a search or
    training; `cumulative_job_nodes` once only cumulative stages remain to be
    trained (their exports and searches fit the smaller job)."""
    plan = load_plan(root)
    if "cumulative_job_nodes" not in plan:
        return plan["job_nodes"]
    statuses = statuses if statuses is not None else all_status(experiments(root))
    for sts in statuses.values():
        gone = dead(sts)
        for index, st in enumerate(sts):
            if (STAGES[index][1] != "cumulative" and index not in gone
                    and st["state"] in ("search", "train")):
                return plan["job_nodes"]
    return plan["cumulative_job_nodes"]


def submit_job(root, kind="job", statuses=None):
    plan = load_plan(root)
    nodes = job_nodes(root, statuses)
    result = subprocess.run(
        ["qsub", "-A", "AuroraGPT", "-q", plan["training_queue"],
         "-l", f"select={nodes}", "-l", f"walltime={plan['training_walltime']}",
         "-l", "filesystems=home:flare", "-N", "lrpg_par", "-j", "oe",
         "-o", str(root / "logs"), "-v", f"LONGROPE_ROOT={root}", str(JOB_SCRIPT)],
        capture_output=True, text=True, check=True)
    job = result.stdout.strip()
    if not job.split(".")[0].isdigit():
        raise RuntimeError(f"Unexpected qsub response: {job!r}")
    record_submission(root, job, kind, nodes)
    return job


def reserve_guard(root, parent):
    plan = load_plan(root)
    receipt = root / "logs" / f"guard_{parent}.json"
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            return json.loads(receipt.read_text())["job"]
        result = subprocess.run(
            ["qsub", "-A", "AuroraGPT", "-q", plan["guard_queue"], "-l", "select=1",
             "-l", "walltime=00:05:00", "-l", "filesystems=home:flare",
             "-W", f"depend=afterany:{parent}", "-N", "lrpg_par_guard", "-j", "oe",
             "-o", str(root / "logs" / f"guard_after_{parent}.log"),
             "-v", f"LONGROPE_ROOT={root},PG19_PARALLEL_PARENT={parent}", str(JOB_SCRIPT)],
            capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"guard qsub rc={result.returncode}: "
                               f"{(result.stderr or result.stdout).strip()}")
        job = result.stdout.strip()
        if not job.split(".")[0].isdigit():
            raise RuntimeError(f"Unexpected guard qsub response: {job!r}")
        core.save(receipt, {"job": job, "parent": parent})
        print(f"[GUARD] reserved {job} afterany:{parent}", flush=True)
        return job


def try_guard(root, parent):
    try:
        reserve_guard(root, parent)
        return True
    except Exception as error:
        print(f"[GUARD] could not reserve a guard for {parent} yet: {error}", flush=True)
        return False


def finish(root, statuses, exps=None):
    """Write DONE, halt, or submit the successor. Returns the new job or None."""
    exps = exps or experiments(root)
    if (root / "HALT").exists():
        print(f"[END] root HALT: {(root / 'HALT').read_text().strip()}", flush=True)
        return None
    if all(st["state"] == "done" for sts in statuses.values() for st in sts):
        count = len(exps) * len(STAGES) * len(core.milestones(root))
        (root / "DONE").write_text(
            f"{len(exps)} method(s) x {len(STAGES)} PG19 stages; {count} verified milestone exports.\n")
        print("[END] all stages done", flush=True)
        return None
    live, gone_names = [], []
    for e, sts in statuses.items():
        gone = dead(sts)
        gone_names += [exps[e].label(i) for i in sorted(gone)]
        live += [(e, i) for i, st in enumerate(sts) if st["state"] != "done" and i not in gone]
    if not live:
        (root / "HALT").write_text(f"No runnable stages left; halted or blocked: {', '.join(gone_names)}\n")
        print(f"[END] nothing runnable: {', '.join(gone_names)}", flush=True)
        return None
    return submit_job(root, "successor", statuses)


def note_crash(root, job, error):
    crashes = root / "CRASHES"
    lines = crashes.read_text().splitlines() if crashes.exists() else []
    lines.append(f"{now_utc()} {job} {type(error).__name__}: {error}")
    crashes.write_text("\n".join(lines) + "\n")
    (root / "logs" / f"crash_{job.split('.')[0]}.txt").write_text(traceback.format_exc())
    if len(lines) >= MAX_CONSECUTIVE_CRASHES:
        (root / "HALT").write_text(
            f"{len(lines)} consecutive controller crashes; last: {lines[-1]} (see CRASHES)\n")


def run_job(root):
    job = os.environ["PBS_JOBID"]
    try:
        lock = locked(root / "controller.lock")
    except BlockingIOError:
        print("[RUN] another controller holds the lock for the whole wait; exiting.", flush=True)
        return
    with lock:
        try:
            if (root / "HALT").exists():
                raise RuntimeError((root / "HALT").read_text())
            state = json.loads((root / "state.json").read_text())
            if state["job"] != job:
                print(f"[RUN] stale/duplicate job: state names {state['job']}; exiting.", flush=True)
                return
            guarded = [try_guard(root, job)]

            def keep_guarding():
                if not guarded[0]:
                    guarded[0] = try_guard(root, job)
            submitted = []
            exps = experiments(root)

            def at_deadline(statuses):
                submitted.append(finish(root, statuses, exps))
            plan = load_plan(root)
            hosts = list(dict.fromkeys(
                line.split()[0] for line in Path(os.environ["PBS_NODEFILE"]).read_text().splitlines()
                if line.strip()))
            deadline = time.monotonic() + seconds(plan["training_walltime"]) - 30
            statuses = Scheduler(root, hosts, deadline, job=job, on_tick=keep_guarding,
                                 on_deadline=at_deadline).run()
            if not submitted:
                finish(root, statuses, exps)
            # else: the successor was submitted at the deadline; it re-derives
            # everything from disk (and writes DONE if the last stage finished).
            (root / "CRASHES").unlink(missing_ok=True)
        except Exception as error:
            note_crash(root, job, error)
            raise


def guard(root, parent):
    def cover(successor):
        # The successor reserves its own guard, but if it failed to (queue
        # limit, early crash) this running guard can still do it.
        if successor and successor != parent:
            try_guard(root, successor)

    if (root / "DONE").exists():
        return None
    state = json.loads((root / "state.json").read_text())
    if state["job"] != parent:
        print("[GUARD] parent already submitted its successor.", flush=True)
        return cover(state["job"])
    try:
        lock = locked(root / "controller.lock", wait=200)
    except BlockingIOError:
        print("[GUARD] controller lock busy for the whole wait: a job is live.", flush=True)
        return None
    with lock:
        if (root / "DONE").exists():
            return None
        if (root / "HALT").exists():
            raise RuntimeError((root / "HALT").read_text())
        state = json.loads((root / "state.json").read_text())
        if state["job"] != parent:
            return cover(state["job"])
        print("[GUARD] parent ended without a successor; recomputing.", flush=True)
        exps = experiments(root)
        return cover(finish(root, all_status(exps), exps))


# --------------------------------------------------------------------------
# Preparation, status, single-node tasks
# --------------------------------------------------------------------------

SAMPLING_NOTE = ("shared persisted PG19 data seed (experiments/SHARED_DATA_SEED.json), "
                 "the same for LongRoPE and YaRN at every model size and context length")
MILESTONE_COUNT = 8
WARMUP_FRACTION = 0.5     # the 400-step config ran 200 warmup + 200 decay


def target_tokens(stage):
    """Requested training volume per stage (token exposures)."""
    size, _, length = stage
    return 157286400 if size == "2b" or length == 131072 else 78643200


def stage_steps(training_nodes):
    """Steps per stage that give exactly target_tokens() on this layout."""
    steps = {}
    for stage in STAGES:
        layout = pg.topology(stage, training_nodes, 1)
        per_step = layout["gbs"] * stage[2]
        count, rest = divmod(target_tokens(stage), per_step)
        if rest or count % MILESTONE_COUNT:
            raise ValueError(f"{core.tag(stage)}: {target_tokens(stage)} tokens do not fit "
                             f"{per_step} tokens/step x {MILESTONE_COUNT} equal milestones")
        steps[core.tag(stage)] = count
    return steps


def schedule_env(root, stage, plan):
    """Steps, warmup, milestone interval and ranks/node for a training in `root`."""
    values = {"AGPT_STEPS": core.total_steps(root, stage),
              "AGPT_KEEP_EVERY": core.milestones(root, stage)[0],
              **pg.layout_env(stage, plan)}
    warmup = core.warmup_steps(root, stage)
    if warmup is not None:
        values["AGPT_WARMUP_STEPS"] = warmup
    return {key: str(value) for key, value in values.items()}


def prepare(root, reuse=None, yarn_root=None, job_nodes=64, check_location=True,
            training_nodes=10):
    pg.prepare(root)                                   # refuses an existing root
    plan = json.loads((root / "plan.json").read_text())
    steps = stage_steps(training_nodes)
    schedule = {"stage_steps": steps, "milestone_count": MILESTONE_COUNT,
                "warmup_fraction": WARMUP_FRACTION}
    slots = job_nodes // training_nodes
    plan.update(
        mode="parallel", exports=len(STAGES) * MILESTONE_COUNT, **schedule,
        training_nodes=training_nodes, job_nodes=job_nodes, training_queue="debug-scaling",
        training_walltime="01:00:00", guard_queue="debug", sampling=SAMPLING_NOTE,
        lr_schedule="per stage: warmup = half the steps, then linear decay to 0",
        scheduling=(f"one {job_nodes}-node job at a time; {slots} slots x {training_nodes} "
                    f"nodes + {job_nodes - slots * training_nodes} spare; trainings take whole "
                    "slots, searches/exports one spare node each"),
    )
    for key in ("steps", "milestones", "training_timeout_seconds", "search_queue",
                "search_nodes", "export_nodes", "export_walltime"):
        plan.pop(key, None)
    plan["topology"] = [{"stage": s, **pg.topology(s, training_nodes, steps[core.tag(s)])}
                        for s in STAGES]
    if yarn_root:
        yarn_root = Path(yarn_root).resolve()
        if check_location:
            yarn_root.relative_to(HOME / "experiments")
        yarn_root.mkdir(parents=True, exist_ok=False)
        for name in ("logs", "runs", "models"):
            (yarn_root / name).mkdir()
        core.save(yarn_root / "plan.json", {
            "method": "yarn", "dataset": "PG19", "stages": STAGES, **schedule,
            "exports": len(STAGES) * MILESTONE_COUNT,
            "sampling": SAMPLING_NOTE, "managed_by": str(root),
            "initialization": "shared/direct use original weights; cumulative uses preceding verified YaRN stage",
            "launcher": str(YARN_LAUNCHER), "export": "xpu_launcher/post50.py export()",
        })
        plan["companions"] = [{"method": "yarn", "root": str(yarn_root)}]
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    load_plan(root)
    copied = []
    if reuse:
        for stage in STAGES:
            tag = core.tag(stage)
            source = Path(reuse) / "profiles" / f"{tag}.json"
            if stage[1] in ("shared", "independent") and source.is_file():
                shutil.copy2(source, root / "profiles" / source.name)
                calibration = Path(reuse) / "search" / tag / "calibration.json"
                if calibration.is_file():   # record only; never copy candidate dirs
                    (root / "search" / tag).mkdir(exist_ok=True)
                    shutil.copy2(calibration, root / "search" / tag / "calibration.json")
                copied.append(tag)
    print(json.dumps({"root": str(root), "yarn_root": str(yarn_root) if yarn_root else None,
                      "reused_profiles": copied}, indent=2))


def print_status(root):
    exps = experiments(root)
    for e, sts in all_status(exps).items():
        for index, st in enumerate(sts):
            extra = ""
            if st["state"] == "train":
                extra = f" (last checkpoint {st['step']})"
            if st.get("exports"):
                extra += f" exports pending {st['exports']}"
            if st["state"] == "blocked":
                extra = f" (waiting for {core.tag(STAGES[st['parent']])})"
            if st["state"] == "halted":
                extra = f" ({st['reason'][:110]})"
            print(f"{exps[e].label(index):34} {st['state']}{extra}")


def task(root, kind, method, index, argument):
    exps = {exp.method: exp for exp in experiments(root)}
    exp, stage = exps[method], STAGES[index]
    if kind == "search" and method == "longrope":
        import search

        rc = search.run(argparse.Namespace(
            root=exp.root, stage=index, budget_seconds=int(argument),
            samples=4, population=8, generations=8, seed=1234))
        return 0 if rc in (0, 124) else (rc or 1)
    if kind == "export":
        if method == "longrope":
            core.export(exp.root, stage, int(argument))
        else:
            yarn_core().export(exp.root, stage, int(argument))
        return 0
    raise ValueError(f"Unknown task {kind} for {method}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "start", "status", "run", "guard", "task"))
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--reuse-profiles-from")
    parser.add_argument("--yarn-root")
    parser.add_argument("--job-nodes", type=int, default=64)
    parser.add_argument("--training-nodes", type=int, default=10)
    args = parser.parse_args()
    root = Path(os.environ["LONGROPE_ROOT"]).resolve()
    root.relative_to(HOME / "experiments")
    os.environ["LONGROPE_ROOT"] = str(root)
    if args.action == "prepare":
        return prepare(root, args.reuse_profiles_from, args.yarn_root, args.job_nodes,
                       training_nodes=args.training_nodes)
    if args.action == "status":
        return print_status(root)
    if args.action == "start":
        load_plan(root)
        with (root / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (root / "state.json").exists() or (root / "HALT").exists():
                raise FileExistsError("Existing experiment state/HALT")
            for pattern in ("train-*.parquet", "validation-*.parquet"):
                if not list((core.BASE / "assets/hf/datasets/pg19/data").glob(pattern)):
                    raise FileNotFoundError(pattern)
            submit_job(root, "start")
        return None
    if args.action == "run":
        return run_job(root)
    if args.action == "guard":
        return guard(root, os.environ["PG19_PARALLEL_PARENT"])
    kind, method, index, argument = args.rest
    sys.exit(task(root, kind, method, int(index), argument))


if __name__ == "__main__":
    main()
