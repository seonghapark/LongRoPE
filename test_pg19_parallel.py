import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pg19_parallel as par

core = par.core
STAGES = par.STAGES
INDEX = {core.tag(s): i for i, s in enumerate(STAGES)}
HOSTS = [f"x{n:02d}" for n in range(64)]
LR, YA = 0, 1          # experiment indices: LongRoPE main root, YaRN companion


class FakeProc:
    def __init__(self):
        self.rc = None
        self.pid = None

    def poll(self):
        return self.rc

    def send_signal(self, which):
        pass


class Clock:
    def __init__(self, value=0.0):
        self.value = value

    def __call__(self):
        return self.value


def make_roots(directory):
    root = Path(directory) / "longrope"
    yarn = Path(directory) / "yarn"
    with patch("builtins.print"):
        par.prepare(root, yarn_root=yarn, check_location=False)
    return root, yarn


def give_profiles(root, tags):
    for tag in tags:
        (root / "profiles" / f"{tag}.json").write_text("{}")


def checkpoint(root, tag, step):
    path = root / "runs" / tag / "ckpt" / f"step-{step}"
    path.mkdir(parents=True, exist_ok=True)
    (path / ".metadata").touch()


def verify(root, tag, step):
    path = core.model(root, STAGES[INDEX[tag]], step)
    path.mkdir(parents=True, exist_ok=True)
    (path / "VERIFIED.json").write_text("{}")


REUSED = ["2b_shared_16384", "2b_independent_32768", "2b_independent_65536",
          "2b_independent_131072", "20b_shared_16384", "20b_independent_32768",
          "20b_independent_65536"]
INDEPENDENT = REUSED + ["20b_independent_131072"]


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root, self.yarn = make_roots(self.directory)
        self.spawned = []
        self.clock = Clock()

    def scheduler(self, minutes=60, hosts=HOSTS):
        def spawn(e, kind, index, step, hosts, extra):
            proc = FakeProc()
            self.spawned.append((e, kind, core.tag(STAGES[index]), step, list(hosts), extra, proc))
            return proc
        return par.Scheduler(self.root, hosts, minutes * 60, job="1.server",
                             spawn=spawn, clock=self.clock, log=lambda m: None)

    def of(self, e=None, kind=None):
        return [t for t in self.spawned if (e is None or t[0] == e) and (kind is None or t[1] == kind)]

    # -- plan ----------------------------------------------------------------
    def test_plan_10_node_trainings_hit_requested_token_volumes(self):
        plan = par.load_plan(self.root)
        self.assertEqual((plan["training_nodes"], plan["job_nodes"]), (10, 64))
        self.assertEqual(plan["companions"], [{"method": "yarn", "root": str(self.yarn.resolve())}])
        yarn = self.yarn
        for stage in STAGES:
            expected = 157286400 if stage[0] == "2b" or stage[2] == 131072 else 78643200
            layout = par.pg.planned_topology(stage, plan)
            cp16 = layout["tp"] * layout["cp"] == 16
            self.assertEqual(layout["world_size"], 80 if cp16 else 120, stage)
            self.assertEqual(layout["tokens_per_stage"], expected, stage)
            steps = core.total_steps(self.root, stage)
            self.assertEqual(steps, 240 if cp16 else 160, stage)
            self.assertEqual(core.total_steps(yarn, stage), steps)
            self.assertEqual(core.milestones(self.root, stage),
                             tuple(steps // 8 * k for k in range(1, 9)))
            self.assertEqual(core.warmup_steps(self.root, stage), steps // 2)
            self.assertTrue(str(core.model(yarn, stage)).endswith(f"step-{steps}"))

    def test_guard_queue_must_differ_on_one_queued_job_queue(self):
        plan = json.loads((self.root / "plan.json").read_text())
        plan["guard_queue"] = "debug-scaling"
        (self.root / "plan.json").write_text(json.dumps(plan))
        with self.assertRaises(ValueError):
            par.load_plan(self.root)

    # -- scheduling ----------------------------------------------------------
    def test_six_10_node_slots_fill_in_staggered_batches_and_search_on_a_spare_node(self):
        give_profiles(self.root, REUSED)
        s = self.scheduler()
        self.assertEqual((len(s.slots), len(s.spare)), (6, 4))
        # 2 trainings per start window, windows >= TRAIN_STAGGER_SECONDS apart.
        expected = [(0, 2), (30, 2), (par.TRAIN_STAGGER_SECONDS, 4),
                    (par.TRAIN_STAGGER_SECONDS + 30, 4), (2 * par.TRAIN_STAGGER_SECONDS, 6)]
        for at, count in expected:
            self.clock.value = at
            s.tick()
            self.assertEqual(len(self.of(kind="train")), count, f"t={at}s")
        self.assertEqual(par.TRAIN_BATCH, 2)
        self.assertEqual([t[2] for t in self.of(LR, "search")], ["20b_independent_131072"])
        self.assertIn(self.of(LR, "search")[0][4][0], s.spare)
        self.assertFalse(self.of(YA, "search"), "YaRN needs no RoPE search")
        used = [h for t in self.spawned for h in t[4]]
        self.assertEqual(len(used), len(set(used)), "hosts must not be shared")
        for t in self.of(kind="train"):
            self.assertEqual(len(t[4]), 10)
            self.assertIn(t[4], s.slots)
        for tag in ("2b_cumulative_32768", "20b_cumulative_131072"):
            self.assertEqual(par.status(par.Experiment("yarn", self.yarn), INDEX[tag])["state"], "blocked")

    def test_slots_held_for_waiting_trainings_are_not_given_to_searches(self):
        give_profiles(self.root, REUSED)          # a LongRoPE search is pending too
        s = self.scheduler(hosts=HOSTS[:60])      # 6 slots, no spare nodes
        self.assertEqual((len(s.slots), len(s.spare)), (6, 0))
        for window in range(3):
            self.clock.value = window * par.TRAIN_STAGGER_SECONDS
            s.tick()
            self.assertFalse(self.of(kind="search"),
                             f"window {window}: search took a slot held for a training")
        self.assertEqual(len(self.of(kind="train")), 6)
        used = [h for t in self.spawned for h in t[4]]
        self.assertEqual(len(used), len(set(used)), "hosts must not be shared")

    def test_waiting_trainings_keep_the_job_polling(self):
        give_profiles(self.root, INDEPENDENT)     # trainings only, no searches
        s = self.scheduler()
        self.assertTrue(s.tick())
        self.assertEqual(len(self.of(kind="train")), 2)
        for t in self.spawned:                    # first batch ends at once
            t[6].rc = 0
        self.clock.value = 10                     # start window still closed
        self.assertTrue(s.tick(), "run() would exit with trainings still waiting")
        self.assertFalse(s.tasks)                 # nothing running, yet work is pending
        self.assertEqual(len(self.of(kind="train")), 2)
        self.clock.value = par.TRAIN_STAGGER_SECONDS
        s.tick()
        self.assertEqual(len(self.of(kind="train")), 4)

    def test_cp_override_gives_12_ranks_per_node_on_10_nodes(self):
        plan = par.load_plan(self.root)
        stage = STAGES[INDEX["20b_independent_65536"]]
        self.assertEqual(par.pg.planned_topology(stage, plan)["ranks_per_node"], 8)
        plan["cp_overrides"] = {"20b_independent_65536": 2}
        layout = par.pg.planned_topology(stage, plan)
        self.assertEqual((layout["ranks_per_node"], layout["world_size"], layout["tp"],
                          layout["cp"], layout["fsdp"]), (12, 120, 4, 2, 15))
        self.assertEqual(par.pg.layout_env(stage, plan),
                         {"AGPT_TP": "4", "AGPT_CP": "2", "AGPT_PPN": "12"})
        with self.assertRaises(ValueError):
            par.pg.topology(stage, 10, 1, cp=3)

    def test_training_launch_env_follows_the_planned_layout(self):
        plan = json.loads((self.root / "plan.json").read_text())
        plan["cp_overrides"] = {"2b_independent_131072": 2}
        (self.root / "plan.json").write_text(json.dumps(plan))
        s = par.Scheduler(self.root, HOSTS, 3600, job="1.server", clock=self.clock,
                          log=lambda m: None)
        hardcoded = {"AGPT_TP": "4", "AGPT_CP": "4", "AGPT_PPN": "8"}  # parameters() defaults
        envs = []
        with patch.object(par.pg, "parameters", return_value=dict(hardcoded)), \
                patch.object(par.subprocess, "Popen",
                             side_effect=lambda *a, **k: envs.append(k["env"]) or FakeProc()):
            s._spawn(LR, "train", INDEX["2b_independent_131072"], None, s.slots[0],
                     {"slot": 0, "timeout": 100, "walltime": 200, "launch": 1})
        self.assertEqual({k: envs[0][k] for k in hardcoded},
                         {"AGPT_TP": "4", "AGPT_CP": "2", "AGPT_PPN": "12"})

    def test_excluded_hosts_are_never_used(self):
        plan = json.loads((self.root / "plan.json").read_text())
        bad = "x07"
        plan["exclude_hosts"] = [bad]
        (self.root / "plan.json").write_text(json.dumps(plan))
        hosts = [f"x{n:02d}.hsn.cm.aurora.alcf.anl.gov" for n in range(65)]   # FQDNs, as in PBS_NODEFILE
        s = self.scheduler(hosts=hosts)
        self.assertEqual(s.excluded, [f"{bad}.hsn.cm.aurora.alcf.anl.gov"])
        pool = [h for slot in s.slots for h in slot] + s.spare
        self.assertNotIn(f"{bad}.hsn.cm.aurora.alcf.anl.gov", pool)
        self.assertEqual((len(s.slots), len(s.spare)), (6, 4))   # 64 usable hosts left

    def test_checkpoint_interval_per_model_size(self):
        plan = par.load_plan(self.root)
        plan["checkpoint_interval"] = {"20b": 5}
        big = par.pg.layout_env(STAGES[INDEX["20b_shared_16384"]], plan)
        small = par.pg.layout_env(STAGES[INDEX["2b_shared_16384"]], plan)
        self.assertEqual(big["AGPT_CKPT_INTERVAL"], "5")
        self.assertNotIn("AGPT_CKPT_INTERVAL", small)       # 2B keeps the launcher default
        plan["checkpoint_interval"] = {"20b": 0}
        with self.assertRaises(ValueError):
            par.pg.layout_env(STAGES[INDEX["20b_shared_16384"]], plan)

    def test_init_timeout_per_model_size_reaches_both_launchers(self):
        plan = par.load_plan(self.root)
        plan["init_timeout_seconds"] = {"20b": 1800}
        self.assertEqual(par.pg.layout_env(STAGES[INDEX["20b_independent_32768"]], plan)
                         ["AGPT_INIT_TIMEOUT"], "1800")
        self.assertNotIn("AGPT_INIT_TIMEOUT",
                         par.pg.layout_env(STAGES[INDEX["2b_shared_16384"]], plan))
        plan["init_timeout_seconds"] = {"20b": "1800"}
        with self.assertRaises(ValueError):
            par.pg.layout_env(STAGES[INDEX["20b_shared_16384"]], plan)
        for launcher in (par.LONGROPE_LAUNCHER, par.YARN_LAUNCHER):
            text = launcher.read_text()
            self.assertIn('INIT_TIMEOUT_FLAG=(--comm.init_timeout_seconds "$AGPT_INIT_TIMEOUT")', text)
            self.assertIn('"${INIT_TIMEOUT_FLAG[@]}"', text)

    def test_loss_diag_switch_per_model_size(self):
        plan = par.load_plan(self.root)
        stage20, stage2 = STAGES[INDEX["20b_shared_16384"]], STAGES[INDEX["2b_shared_16384"]]
        self.assertNotIn("AGPT_LOSS_DIAG", par.pg.layout_env(stage20, plan))   # off by default
        plan["loss_diag"] = {"20b": True}
        self.assertEqual(par.pg.layout_env(stage20, plan)["AGPT_LOSS_DIAG"], "1")
        self.assertNotIn("AGPT_LOSS_DIAG", par.pg.layout_env(stage2, plan))
        for repo in (par.HOME / "runtime/xpu_torchtitan/torchtitan_repo", par.YARN_TORCHTITAN):
            loss = (repo / "torchtitan/components/loss.py").read_text()
            self.assertIn("loss_diag.emit(_d", loss, repo)
            self.assertIn("loss_diag.set_step(self.step", (repo / "torchtitan/trainer.py").read_text())
            self.assertTrue((repo / "torchtitan/tools/loss_diag.py").is_file())

    def test_16_node_slots_run_12_ranks_per_node_at_default_cp(self):
        for stage in STAGES:
            layout = par.pg.topology(stage, 16, 1)
            self.assertEqual(layout["ranks_per_node"], 12, stage)
            per_step = layout["gbs"] * stage[2]
            self.assertEqual(par.target_tokens(stage) / per_step, 100, stage)

    def test_torchtitan_saves_milestones_off_the_rolling_interval(self):
        for repo in (par.HOME / "runtime/xpu_torchtitan/torchtitan_repo", par.YARN_TORCHTITAN):
            text = (repo / "torchtitan/components/checkpoint.py").read_text()
            body = text[text.index("def _should_save"):text.index("def _should_purge")]
            self.assertIn("curr_step % self.keep_every_n_steps == 0", body, repo)

    def test_trainings_need_enough_time_left(self):
        give_profiles(self.root, REUSED)
        s = self.scheduler(minutes=par.MIN_TRAIN["2b"] // 60 + 5)
        s.tick()
        self.assertFalse(self.of(kind="train"))

    def test_exports_run_on_spare_nodes_alongside_training(self):
        give_profiles(self.root, INDEPENDENT)  # no searches take the spare nodes
        checkpoint(self.root, "2b_shared_16384", 20)
        checkpoint(self.root, "2b_shared_16384", 30)
        s = self.scheduler()
        s.tick()
        s.tick()
        kinds = sorted((t[1], t[3]) for t in self.of(LR) if t[2] == "2b_shared_16384")
        self.assertEqual(kinds, [("export", 20), ("train", None)])

    def test_yarn_export_and_cumulative_unblock(self):
        for step in core.milestones(self.yarn, STAGES[INDEX["2b_shared_16384"]]):
            checkpoint(self.yarn, "2b_shared_16384", step)
            verify(self.yarn, "2b_shared_16384", step)
        yarn = par.Experiment("yarn", self.yarn)
        self.assertEqual(par.status(yarn, INDEX["2b_shared_16384"])["state"], "done")
        self.assertEqual(par.status(yarn, INDEX["2b_cumulative_32768"])["state"], "train")
        lr = par.Experiment("longrope", self.root)
        self.assertEqual(par.status(lr, INDEX["2b_cumulative_32768"])["state"], "blocked")

    def test_newest_checkpoint_of_live_training_is_not_exported(self):
        give_profiles(self.root, INDEPENDENT)  # no searches take the spare nodes
        s = self.scheduler()
        s.tick()
        checkpoint(self.root, "2b_shared_16384", 20)
        s.tick()
        self.assertFalse(self.of(LR, "export"))
        checkpoint(self.root, "2b_shared_16384", 30)
        s.tick()
        self.assertEqual([t[3] for t in self.of(LR, "export")], [20])

    # -- failures ------------------------------------------------------------
    def test_failed_training_halts_only_its_stage_and_dependents(self):
        give_profiles(self.root, REUSED)
        s = self.scheduler()
        s.tick()
        failed = next(t for t in self.of(LR, "train") if t[2] == "2b_shared_16384")
        failed[6].rc = 1
        s.reap()
        self.assertTrue((self.root / "runs/2b_shared_16384/HALT").exists())
        self.assertFalse((self.yarn / "runs/2b_shared_16384/HALT").exists())
        statuses = par.all_status(s.exps)
        gone = {core.tag(STAGES[i]) for i in par.dead(statuses[LR])}
        self.assertEqual(gone, {"2b_shared_16384", "2b_cumulative_32768",
                                "2b_cumulative_65536", "2b_cumulative_131072"})
        self.assertFalse(par.dead(statuses[YA]))

    def test_nan_retry_and_checkpoint_progress_resume(self):
        give_profiles(self.root, ["2b_shared_16384"])
        s = self.scheduler()
        s.tick()
        train = self.of(LR, "train")[0]
        checkpoint(self.root, "2b_shared_16384", 30)
        train[6].rc = 1
        s.reap()
        self.assertFalse((self.root / "runs/2b_shared_16384/HALT").exists())

    def test_stalled_training_without_progress_is_halted(self):
        give_profiles(self.root, ["2b_shared_16384"])
        s = self.scheduler()
        s.tick()
        train = next(t for t in self.of(LR, "train") if t[2] == "2b_shared_16384")
        log = s.task_log(LR, "train", INDEX["2b_shared_16384"], None)
        log.write_text("Training starts at step 1\n")
        old = time.time() - par.STALL_SECONDS - 60
        import os
        os.utime(log, (old, old))
        s.check_stalls()
        self.assertTrue(train[5]["stalled"])
        train[6].rc = -15
        s.reap()
        self.assertIn("stalled", (self.root / "runs/2b_shared_16384/HALT").read_text())

    def test_poisoned_nan_checkpoints_are_ignored(self):
        give_profiles(self.root, ["2b_shared_16384"])
        checkpoint(self.root, "2b_shared_16384", 50)
        poisoned = self.root / "runs/2b_shared_16384/poisoned/step-60.job9108483"
        poisoned.mkdir(parents=True)
        (poisoned / ".metadata").touch()
        st = par.status(par.Experiment("longrope", self.root), INDEX["2b_shared_16384"])
        self.assertEqual((st["state"], st["step"]), ("train", 50))

    def test_status_error_halts_only_that_stage(self):
        lr = par.Experiment("longrope", self.root)
        with patch.object(par, "status", side_effect=lambda exp, i:
                          (_ for _ in ()).throw(ValueError("bad")) if i == 0
                          else {"state": "blocked", "parent": 0}):
            statuses = par.all_status([lr])
        self.assertEqual(statuses[0][0]["state"], "halted")
        self.assertTrue((self.root / "runs/2b_shared_16384/HALT").exists())

    def test_export_timeouts_resume_then_halt_after_three(self):
        give_profiles(self.root, INDEPENDENT)  # no searches take the spare nodes
        for step in (20, 30):
            checkpoint(self.root, "2b_shared_16384", step)
        for attempt in range(par.MAX_EXPORT_ATTEMPTS):
            s = self.scheduler()
            s.tick()
            export = next(t for t in self.of(LR, "export") if t[6].rc is None)
            export[6].rc = 124
            s.reap()
            halted = (self.root / "runs/2b_shared_16384/HALT").exists()
            self.assertEqual(halted, attempt == par.MAX_EXPORT_ATTEMPTS - 1)
            for t in self.spawned:
                if t[6].rc is None:
                    t[6].rc = 0

    def test_deadline_submits_successor_once_and_stops_tasks(self):
        give_profiles(self.root, ["2b_shared_16384"])
        calls, signals = [], []
        s = self.scheduler()
        s.on_deadline = lambda statuses: calls.append(sorted(statuses))
        s.signal_tasks = lambda which: signals.append(which)
        times = iter([0, 3600 - par.MARGIN, 3600 - par.TERMINATE_AT, 3600 - par.KILL_AT])

        def sleep(_):
            try:
                self.clock.value = next(times)
            except StopIteration:
                for t in self.spawned:
                    t[6].rc = -9
        s.run(sleep=sleep)
        self.assertEqual(calls, [[LR, YA]])
        self.assertEqual(signals, [par.signal.SIGTERM, par.signal.SIGKILL])
        self.assertFalse((self.root / "runs/2b_shared_16384/HALT").exists())

    # -- chain ---------------------------------------------------------------
    def test_finish_submits_successor_when_work_remains(self):
        exps = par.experiments(self.root)
        with patch.object(par, "submit_job", return_value="2.server") as submit:
            statuses = par.all_status(exps)
            self.assertEqual(par.finish(self.root, statuses, exps), "2.server")
        submit.assert_called_once_with(self.root, "successor", statuses)

    def test_finish_writes_done_only_when_both_methods_are_done(self):
        exps = par.experiments(self.root)
        done = [{"state": "done"}] * len(STAGES)
        with patch.object(par, "submit_job", return_value="2.server") as submit:
            par.finish(self.root, {LR: done, YA: [{"state": "train"}] + done[1:]}, exps)
            submit.assert_called_once()
            self.assertFalse((self.root / "DONE").exists())
            par.finish(self.root, {LR: done, YA: done}, exps)
        self.assertIn("224 verified", (self.root / "DONE").read_text())

    def test_finish_halts_when_only_dead_stages_remain(self):
        exps = par.experiments(self.root)
        done = [{"state": "done"}] * len(STAGES)
        broken = list(done)
        broken[INDEX["20b_independent_65536"]] = {"state": "halted", "reason": "hang"}
        with patch.object(par, "submit_job") as submit:
            par.finish(self.root, {LR: broken, YA: done}, exps)
        submit.assert_not_called()
        self.assertIn("longrope:20b_independent_65536", (self.root / "HALT").read_text())

    def test_guard_only_covers_successor_after_normal_handoff(self):
        core.save(self.root / "state.json", {"job": "2.server"})
        with patch.object(par, "finish") as finish, \
                patch.object(par, "try_guard", return_value=True) as cover:
            par.guard(self.root, "1.server")
        finish.assert_not_called()
        cover.assert_called_once_with(self.root, "2.server")

    def test_guard_resubmits_and_guards_new_job_when_parent_was_killed(self):
        core.save(self.root / "state.json", {"job": "1.server"})
        with patch.object(par, "submit_job", return_value="3.server") as submit, \
                patch.object(par, "try_guard", return_value=True) as cover:
            par.guard(self.root, "1.server")
        submit.assert_called_once()
        cover.assert_called_once_with(self.root, "3.server")

    def test_rejected_guard_qsub_does_not_raise(self):
        with patch.object(par.subprocess, "run") as run, patch("builtins.print"):
            run.return_value.returncode = 38
            run.return_value.stderr = "would exceed queue debug's per-user limit"
            run.return_value.stdout = ""
            self.assertFalse(par.try_guard(self.root, "5.server"))

    def test_submit_and_guard_queues(self):
        with patch.object(par.subprocess, "run") as run, patch("builtins.print"):
            run.return_value.returncode = 0
            run.return_value.stdout = "5.server"
            par.submit_job(self.root)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-q") + 1], "debug-scaling")
            self.assertIn("select=64", command)
            self.assertIn("walltime=01:00:00", command)
            run.return_value.stdout = "6.server"
            par.reserve_guard(self.root, "5.server")
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-q") + 1], "debug")

    def test_signal_reaches_timeout_process_group_and_slot_drains(self):
        import subprocess
        script = Path(self.directory) / "launcher.sh"
        script.write_text("#!/bin/bash\ntimeout 300 sleep 299 &\nwait $!\n")
        proc = subprocess.Popen(["bash", str(script)], start_new_session=True)
        try:
            for _ in range(50):
                if len(par.session_processes(proc.pid)) >= 3:
                    break
                time.sleep(0.1)
            groups = {g for _, g in par.session_processes(proc.pid)}
            self.assertGreater(len(groups), 1, "timeout should be in its own process group")
            s = self.scheduler()
            task = par.Task(LR, "train", 0, None, s.slots[0], proc)
            s.tasks[task.key] = task
            s.busy.update(task.hosts)
            s._signal(task, par.signal.SIGTERM)
            for _ in range(50):
                if not par.session_processes(proc.pid):
                    break
                time.sleep(0.1)
            self.assertEqual(par.session_processes(proc.pid), [], "whole session must be stopped")
        finally:
            for pid, _ in par.session_processes(proc.pid):
                try:
                    import os
                    os.kill(pid, 9)
                except OSError:
                    pass

    def test_finished_launcher_with_live_children_keeps_hosts_busy(self):
        give_profiles(self.root, ["2b_shared_16384"])
        s = self.scheduler()
        s.tick()
        train = self.of(LR, "train")[0]
        train[6].rc = 0
        with patch.object(par, "session_processes", return_value=[(123, 123)]), \
                patch.object(s, "_signal") as sig:
            s.reap()
            self.assertIn(train[4][0], s.busy)
            sig.assert_called_once_with(next(iter(s.tasks.values())), par.signal.SIGTERM)
        s.reap()                                   # children gone now
        self.assertNotIn(train[4][0], s.busy)

    def test_yarn_core_uses_poison_safe_checkpoints(self):
        self.assertIs(par.yarn_core().checkpoints, core.checkpoints)

    def test_blocked_stages_do_not_hold_back_exports(self):
        give_profiles(self.root, INDEPENDENT)           # no searches compete for hosts
        checkpoint(self.root, "2b_shared_16384", 160)
        # A single slot, and too little time for any training (25 min < 25+7)
        # but enough for a 2B export (15+7): nothing trainable needs the slot.
        s = self.scheduler(minutes=25, hosts=HOSTS[:10])     # one 10-node slot, no spare
        s.tick()
        self.assertEqual([t[3] for t in self.of(LR, "export")], [160],
                         "cumulative stages are blocked on this export; it must run")

    def test_both_launchers_forward_term_to_training(self):
        for script in (par.LONGROPE_LAUNCHER, par.YARN_LAUNCHER):
            text = script.read_text()
            self.assertIn("kill -TERM $TRAIN_PID", text, script)
            self.assertLess(text.index("trap 'echo \"launcher: TERM received"),
                            text.index("wait $TRAIN_PID"), script)

    def _two_phase_plan(self):
        plan = json.loads((self.root / "plan.json").read_text())
        plan.update(job_nodes=154, cumulative_job_nodes=44)
        (self.root / "plan.json").write_text(json.dumps(plan))

    def test_big_jobs_until_only_cumulative_stages_remain(self):
        self._two_phase_plan()
        exps = par.experiments(self.root)
        self.assertEqual(par.job_nodes(self.root), 154)          # everything still to train
        done = {"state": "done"}
        cumulative = [i for i, s in enumerate(STAGES) if s[1] == "cumulative"]
        only_cumulative = {e: [{"state": "train", "step": 0, "exports": []} if i in cumulative
                               else done for i in range(len(STAGES))] for e in range(len(exps))}
        self.assertEqual(par.job_nodes(self.root, only_cumulative), 44)
        export_left = {e: list(sts) for e, sts in only_cumulative.items()}
        export_left[YA][0] = {"state": "export", "exports": [160], "step": 160}
        self.assertEqual(par.job_nodes(self.root, export_left), 44, "exports fit the small job")
        search_left = {e: list(sts) for e, sts in only_cumulative.items()}
        search_left[LR][INDEX["20b_independent_131072"]] = {"state": "search"}
        self.assertEqual(par.job_nodes(self.root, search_left), 154)
        dead_left = {e: list(sts) for e, sts in only_cumulative.items()}
        dead_left[LR][INDEX["20b_independent_65536"]] = {"state": "halted", "reason": "hang"}
        self.assertEqual(par.job_nodes(self.root, dead_left), 44, "a halted stage needs no big job")

    def test_successor_uses_phase_size(self):
        self._two_phase_plan()
        with patch.object(par.subprocess, "run") as run, patch("builtins.print"):
            run.return_value.stdout = "7.server"
            par.submit_job(self.root, "successor")
            self.assertIn("select=154", run.call_args.args[0])
        record = json.loads((self.root / "state.json").read_text())
        self.assertEqual(record["nodes"], 154)

    def test_yarn_schedule_env_for_10_node_layout(self):
        plan = par.load_plan(self.root)
        cp16 = par.schedule_env(self.yarn, STAGES[INDEX["20b_independent_65536"]], plan)
        self.assertEqual(cp16, {"AGPT_STEPS": "240", "AGPT_KEEP_EVERY": "30",
                                "AGPT_TP": "4", "AGPT_CP": "4",
                                "AGPT_PPN": "8", "AGPT_WARMUP_STEPS": "120"})
        cp2 = par.schedule_env(self.yarn, STAGES[INDEX["2b_independent_65536"]], plan)
        self.assertEqual(cp2, {"AGPT_STEPS": "160", "AGPT_KEEP_EVERY": "20",
                               "AGPT_TP": "4", "AGPT_CP": "2",
                               "AGPT_PPN": "12", "AGPT_WARMUP_STEPS": "80"})

    def test_yarn_launcher_honors_ppn_steps_and_warmup(self):
        text = par.YARN_LAUNCHER.read_text()
        self.assertIn("PPN=${AGPT_PPN:-12}", text)
        self.assertIn("STEPS=${AGPT_STEPS:-400}", text)
        self.assertIn('"${WARMUP_FLAG[@]}"', text)
        run_train = (par.YARN_HOME / "run_train.sh").read_text()
        self.assertIn('NPROC_PER_NODE="${NPROC_PER_NODE:-', run_train)

    def test_both_launchers_tag_logs_and_caches(self):
        for script in (par.LONGROPE_LAUNCHER, par.YARN_LAUNCHER):
            text = script.read_text()
            self.assertIn("JOB_SUFFIX=${AGPT_JOB_TAG:+_$AGPT_JOB_TAG}", text, script)
            self.assertIn("${STAMP}${JOB_SUFFIX}", text, script)
            self.assertIn("inductor_${PBS_JOBID:-local}${JOB_SUFFIX}", text, script)


if __name__ == "__main__":
    unittest.main()
