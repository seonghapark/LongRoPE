import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import prolong_wave as wave


class CapacityResumeTest(unittest.TestCase):
    _real_allocation_seconds = staticmethod(wave.allocation_seconds)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "logs").mkdir()
        (self.root / "CACHE_READY.json").touch()
        wave.core.save(self.root / "plan.json", {"input_tokens_per_step": wave.INPUT_TOKENS})
        nodefile = self.root / "nodes"
        nodefile.write_text("".join(f"node{i}\n" for i in range(16)))
        env = patch.dict(os.environ, PBS_JOBID="1.test", PBS_NODEFILE=str(nodefile))
        env.start()
        self.addCleanup(env.stop)
        # Tests patch subprocess; keep the qstat-based leg deadline out of their way.
        seconds = patch.object(wave, "allocation_seconds", side_effect=lambda job, default: default)
        seconds.start()
        self.addCleanup(seconds.stop)

    def test_only_pending_slots_run_in_successor(self):
        first = [Mock(poll=Mock(return_value=rc)) for rc in (0, wave.RESUME, 1, wave.RESUME)]
        second = [Mock(poll=Mock(return_value=0)) for _ in range(2)]
        with patch.object(wave.time, "sleep"), \
                patch.object(wave.subprocess, "Popen", side_effect=first + second) as spawn, \
                patch.object(wave, "submit_successor", return_value="2.test") as submit:
            self.assertEqual(wave.run(self.root, 0), 0)
            submit.assert_called_once_with(self.root, 0, "1.test")
            with patch.dict(os.environ, PBS_JOBID="2.test"):
                self.assertEqual(wave.run(self.root, 0), 1)
            self.assertEqual([call.args[0][4] for call in spawn.call_args_list],
                             ["0", "1", "2", "3", "1", "3"])
        summary = json.loads((self.root / "summary-group0.json").read_text())
        self.assertEqual(summary["failed_slots"], [2])
        self.assertEqual(summary["pending_slots"], [])

    def test_pg19_launch_uses_seeded_train_path_and_fixed_schedule(self):
        experiment = self.root / "pg19"
        stage = wave.serial.STAGES[0]
        method_root = experiment / "yarn"
        (method_root / "runs").mkdir(parents=True)
        wave.core.save(experiment / "plan.json", {
            "dataset": "PG19", "steps": wave.FIXED_STEPS,
            "input_tokens_per_step": wave.INPUT_TOKENS, "ranks_per_node": wave.RANKS_PER_NODE,
        })
        wave.core.save(method_root / "plan.json", {"steps": wave.FIXED_STEPS})
        hosts = self.root / "hosts"
        hosts.write_text("n0\nn1\nn2\nn3\n")
        schedule, budget = wave.wave_schedule(experiment, method_root, stage)
        command, env, _ = wave.serial.training_command(
            "yarn", 0, hosts, 31000, experiment, schedule=schedule, loss_budget=budget,
            dataset=wave.training_dataset(experiment))
        self.assertEqual(command[command.index("--dataloader.dataset") + 1], "pg19")
        self.assertEqual(command[command.index("--dataloader.dataset_path") + 1],
                         str(wave.serial.PG19_DATA))
        self.assertEqual(env["AGPT_DATA_SEED"], "811700880")
        self.assertNotIn("AGPT_LOSS_TOKEN_BUDGET", env)
        self.assertEqual(command[command.index("--training.steps") + 1], "400")
        # 2026-12-23: 15-step saves counted from each 50-step milestone (1 h legs).
        self.assertEqual(command[command.index("--checkpoint.interval") + 1], "15")

    def test_resume_pins_dcp_and_requeues_only_clean_progress(self):
        root, stage, run, _ = wave.serial.stage_paths("yarn", 0, self.root)
        checkpoint = run / "checkpoint/step-5"
        checkpoint.mkdir(parents=True)
        (checkpoint / ".metadata").touch()
        wave.core.save(root / "plan.json", {"steps": 400, "milestone_count": 8})
        for job, new_step, loss, expected in (
                ("2.test", 5, "1.5", wave.RESUME),  # no new DCP: resumable, stall 1
                ("3.test", 10, "nan", 1),
                ("4.test", 10, "1.5", wave.RESUME),
                ("5.test", 55, "1.5", 1)):
            with self.subTest(new_step=new_step, loss=loss):
                new_checkpoint = run / f"checkpoint/step-{new_step}"

                def execute(command, log, deadline, **kwargs):
                    self.assertEqual(kwargs["header"], "MPI_LAUNCH world_size=32 nodes=4 ranks_per_node=8")
                    first = (["--checkpoint.first_save_step", str(wave.serial.FIRST_SAVE_STEP)]
                             if wave.serial.FIRST_SAVE_STEP else [])
                    tail = ["--checkpoint.keep_every_n_steps", "50",
                            "--checkpoint.purge_before_milestone",
                            "--checkpoint.async_mode", "disabled",
                            "--checkpoint.interval_from_milestone", *first,
                            "--checkpoint.load_step", "5"]
                    self.assertEqual(command[-len(tail):], tail)
                    if new_step > 5:
                        new_checkpoint.mkdir()
                        (new_checkpoint / ".metadata").touch()
                    log.write_text(f"step: {new_step} loss: {loss} grad_norm: 0.8\n")
                    return 124

                wave.core.save(run / "result.json", {"status": "resume_pending", "checkpoint_step": 5})
                with patch.dict(os.environ, PBS_JOBID=job), \
                        patch.object(wave, "wave_schedule", return_value=(wave.fixed_schedule(stage), None)), \
                        patch.object(wave.serial, "training_command", return_value=([], {}, self.root)), \
                        patch.object(wave, "execute", side_effect=execute):
                    self.assertEqual(wave.train(self.root, "yarn", 0, None, 31000, 0, resume=True), expected)
                receipt = json.loads((run / "result.json").read_text())
                self.assertEqual(receipt["loaded_checkpoint_step"], 5)
                self.assertEqual(receipt["checkpoint_step"], new_step)
                self.assertEqual(receipt["launch_topology"],
                                 {"nodes": 4, "ranks_per_node": 8, "world_size": 32})
                if new_step > 5:
                    (new_checkpoint / ".metadata").unlink()
                    new_checkpoint.rmdir()

    def test_plan_overrides_the_save_schedule_per_root(self):
        _, stage, run, _ = wave.serial.stage_paths("yarn", 0, self.root)
        run.mkdir(parents=True)
        for overrides, interval, first in (
                ({}, wave.serial.CHECKPOINT_INTERVAL, wave.serial.FIRST_SAVE_STEP),
                ({"checkpoint_interval": 10, "first_save_step": 5}, 10, 5)):
            with self.subTest(overrides=overrides):
                wave.core.save(self.root / "plan.json",
                               {"input_tokens_per_step": wave.INPUT_TOKENS, **overrides})
                seen = {}

                def execute(command, log, deadline, **_):
                    seen["command"] = list(command)
                    log.write_text("")
                    return 1

                wave.core.save(run / "result.json", {"status": "resume_pending", "checkpoint_step": 0})
                with patch.object(wave, "wave_schedule", return_value=(wave.fixed_schedule(stage), None)), \
                        patch.object(wave.serial, "training_command",
                                     return_value=([], {}, self.root)) as build, \
                        patch.object(wave, "execute", side_effect=execute):
                    wave.train(self.root, "yarn", 0, None, 31000, 0, resume=True)
                self.assertEqual(build.call_args.kwargs["checkpoint_interval"], interval)
                command = seen["command"]
                self.assertEqual(command[command.index("--checkpoint.first_save_step") + 1], str(first))
        wave.core.save(self.root / "plan.json", {"checkpoint_interval": 0})
        with self.assertRaises(ValueError):
            wave.save_schedule(self.root)

    def _diag_envs(self, plan):
        seen = {}

        def execute(command, log, deadline, **kwargs):
            seen[log.parent.name, log.parent.parent.parent.name] = kwargs["env"]
            log.write_text("")
            return 1

        wave.core.save(self.root / "plan.json", {"input_tokens_per_step": wave.INPUT_TOKENS, **plan})
        for index in (0, 1):
            run = wave.serial.stage_paths("yarn", index, self.root)[2]
            run.mkdir(parents=True)
            wave.core.save(run / "result.json", {"status": "resume_pending", "checkpoint_step": 0})
            with patch.object(wave, "wave_schedule",
                              return_value=(wave.fixed_schedule(wave.serial.STAGES[index]), None)), \
                    patch.object(wave.serial, "training_command", return_value=([], {"A": "1"}, self.root)), \
                    patch.object(wave, "execute", side_effect=execute):
                wave.train(self.root, "yarn", index, None, 31000, 0, resume=True)
        return seen

    def test_grad_diag_env_only_for_listed_yarn_runs(self):
        seen = self._diag_envs({"grad_diag_runs": ["yarn/2b_shared_16384"]})
        traced = seen["2b_shared_16384", "yarn"]
        self.assertEqual(traced["AGPT_GRAD_DIAG"], "1")
        self.assertEqual(traced["AGPT_LOSS_DIAG"], "1")
        self.assertEqual(traced["AGPT_GRAD_DIAG_DIR"],
                         str(wave.serial.stage_paths("yarn", 0, self.root)[2] / "grad_diag-1.test"))
        self.assertEqual(traced["A"], "1")
        self.assertNotIn("AGPT_GRAD_DIAG", seen["2b_independent_32768", "yarn"])
        self.assertNotIn("AGPT_LOSS_DIAG", seen["2b_independent_32768", "yarn"])
        wave.core.save(self.root / "plan.json", {"grad_diag_runs": ["longrope/2b_shared_16384"]})
        with self.assertRaises(ValueError):
            wave.grad_diag_runs(self.root)

    def test_loss_diag_runs_get_loss_diag_without_grad_diag(self):
        seen = self._diag_envs({"loss_diag_runs": ["yarn/2b_shared_16384"]})
        traced = seen["2b_shared_16384", "yarn"]
        self.assertEqual(traced["AGPT_LOSS_DIAG"], "1")
        self.assertNotIn("AGPT_GRAD_DIAG", traced)
        self.assertNotIn("AGPT_GRAD_DIAG_DIR", traced)
        self.assertNotIn("AGPT_LOSS_DIAG", seen["2b_independent_32768", "yarn"])
        wave.core.save(self.root / "plan.json", {"loss_diag_runs": ["longrope/2b_shared_16384"]})
        with self.assertRaises(ValueError):
            wave.loss_diag_runs(self.root)

    # Crash resume and 50-step saves (user decision 2026-12-18) ---------------
    @staticmethod
    def _checkpoint(run, step):
        (run / f"checkpoint/step-{step}").mkdir(parents=True, exist_ok=True)
        (run / f"checkpoint/step-{step}/.metadata").touch()

    @staticmethod
    def _steps(*steps, loss="2.5"):
        return "".join(f"step: {n} loss: {loss} grad_norm: 0.8\n" for n in steps)

    def _attempt(self, previous, rc, log_text, new_steps=(), env=None, **kwargs):
        """One resumed train() attempt of yarn 2B 16K; returns (exit code, result.json, execute args)."""
        root, stage, run, _ = wave.serial.stage_paths("yarn", 0, self.root)
        run.mkdir(parents=True, exist_ok=True)
        wave.core.save(root / "plan.json", {"steps": 400, "milestone_count": 8})
        wave.core.save(run / "result.json", dict(previous, status="resume_pending"))
        seen = {}

        def execute(command, log, deadline, **_):
            seen.update(command=list(command), log=log)
            for step in new_steps:
                self._checkpoint(run, step)
            log.write_text(log_text)
            return rc

        with patch.dict(os.environ, env or {}), \
                patch.object(wave, "wave_schedule", return_value=(wave.fixed_schedule(stage), None)), \
                patch.object(wave.serial, "training_command", return_value=([], {}, self.root)), \
                patch.object(wave, "execute", side_effect=execute):
            code = wave.train(self.root, "yarn", 0, None, 31000, 0, resume=True, **kwargs)
        return code, json.loads((run / "result.json").read_text()), seen

    def test_crashes_resume_until_three_attempts_without_a_new_dcp(self):
        run = wave.serial.stage_paths("yarn", 0, self.root)[2]
        self._checkpoint(run, 50)
        # A crash between saves resumes from step 50 and counts as a stall.
        code, receipt, seen = self._attempt({"checkpoint_step": 50}, 143, self._steps(51, 70))
        self.assertEqual((code, receipt["status"], receipt["crashed"], receipt["stalls"]),
                         (wave.CRASHED, "resume_pending", True, 1))
        self.assertEqual(seen["command"][-2:], ["--checkpoint.load_step", "50"])
        self.assertEqual(seen["log"].name, "train-1.test.log")
        # The in-leg retry writes its own log and receipt.
        code, receipt, seen = self._attempt(receipt, 143, self._steps(51), env={"PROLONG_WAVE_RETRY": "1"})
        self.assertEqual((code, receipt["stalls"]), (wave.CRASHED, 2))
        self.assertEqual(seen["log"].name, "train-1.test-r1.log")
        self.assertTrue((run / "result-1.test-r1.json").is_file())
        # A leg end after new steps but before the next save (here timeout had to
        # SIGKILL the launcher: 137) loses those steps without a stall.
        code, receipt, _ = self._attempt(receipt, 137, self._steps(51, 80), env={"PBS_JOBID": "2.test"})
        self.assertEqual((code, receipt["status"], receipt["stalls"]), (wave.RESUME, "resume_pending", 2))
        self.assertNotIn("crashed", receipt)
        # The third attempt without a new DCP that crashes (or logs no step) fails the run.
        code, receipt, _ = self._attempt(receipt, 1, "", env={"PBS_JOBID": "3.test"})
        self.assertEqual((code, receipt["status"], receipt["stalled_out"]), (1, "failed", True))

    def test_hung_leg_counts_as_a_stall_and_progress_resets_it(self):
        run = wave.serial.stage_paths("yarn", 0, self.root)[2]
        self._checkpoint(run, 50)
        code, receipt, _ = self._attempt({"checkpoint_step": 50, "stalls": 1}, 124, "")
        self.assertEqual((code, receipt["stalls"]), (wave.RESUME, 2))
        code, receipt, _ = self._attempt(receipt, 139, self._steps(51, 100, 101), new_steps=(100,),
                                         env={"PBS_JOBID": "2.test"})
        self.assertEqual((code, receipt["checkpoint_step"], receipt["stalls"]), (wave.CRASHED, 100, 1))
        # Non-finite steps still fail the run at once, crash or not.
        code, receipt, _ = self._attempt(receipt, 139, self._steps(101, loss="nan"),
                                         env={"PBS_JOBID": "3.test"})
        self.assertEqual((code, receipt["status"]), (1, "failed"))

    def test_skipped_nonfinite_steps_do_not_fail_the_run(self):
        # AGPT_SKIP_NONFINITE=1 (2026-12-24): a NaN step whose update the trainer
        # skipped (NONFINITE_SKIP) is recorded but the run continues.
        run = wave.serial.stage_paths("yarn", 0, self.root)[2]
        self._checkpoint(run, 50)
        skip = "[titan] WARNING - NONFINITE_SKIP step=52 rank=0 grad_norm=nan -- optimizer step SKIPPED\n"
        log = self._steps(51) + skip * 2 + self._steps(52, loss="nan") + self._steps(53, 60)
        code, receipt, _ = self._attempt({"checkpoint_step": 50}, 124, log)
        self.assertEqual((code, receipt["status"], receipt["nonfinite_steps"],
                          receipt["skipped_nonfinite_steps"]), (wave.RESUME, "resume_pending", [], [52]))
        # A NaN step without a skip line still fails the run.
        code, receipt, _ = self._attempt(receipt, 124, self._steps(51) + self._steps(52, loss="nan"),
                                         env={"PBS_JOBID": "2.test"})
        self.assertEqual((code, receipt["status"], receipt["nonfinite_steps"]), (1, "failed", [52]))
        # More than MAX_NONFINITE_SKIPS skipped steps in one attempt fail it too.
        steps = range(51, 52 + wave.MAX_NONFINITE_SKIPS)
        log = "".join(skip.replace("52", str(n)) + self._steps(n, loss="nan") for n in steps)
        code, receipt, _ = self._attempt({"checkpoint_step": 50}, 124, log, env={"PBS_JOBID": "3.test"})
        self.assertEqual((code, receipt["status"], receipt["nonfinite_steps"]), (1, "failed", list(steps)))

    def test_exit_after_the_final_dcp_is_clean(self):
        run = wave.serial.stage_paths("yarn", 0, self.root)[2]
        for step in range(50, 400, 50):
            self._checkpoint(run, step)
        code, receipt, _ = self._attempt({"checkpoint_step": 350}, 139, self._steps(399, 400),
                                         new_steps=(400,))
        self.assertEqual((code, receipt["status"], receipt["clean_despite_exit_code"]), (0, "clean", True))

    def test_attempt_without_a_dcp_starts_over(self):
        run = wave.serial.stage_paths("yarn", 0, self.root)[2]
        code, receipt, seen = self._attempt({"checkpoint_step": 0}, 143, self._steps(1, 20))
        self.assertEqual((code, receipt["loaded_checkpoint_step"], receipt["stalls"]), (wave.CRASHED, 0, 1))
        self.assertNotIn("--checkpoint.load_step", seen["command"])
        # A chain stage keeps its seeded step-0 (no second seed from init_checkpoint).
        self._checkpoint(run, 0)
        code, receipt, seen = self._attempt(receipt, 124, self._steps(1), env={"PBS_JOBID": "2.test"},
                                            init_checkpoint=self.root / "missing-parent")
        self.assertEqual((code, receipt["checkpoint_step"]), (wave.RESUME, 0))
        self.assertNotIn("--checkpoint.load_step", seen["command"])

    def test_packed_leg_relaunches_a_crashed_slot_once_on_its_hosts(self):
        self._packed_plan([8, 9, 10], hosts=32)
        finish = {"8": [(1000, wave.CRASHED), (3000, 0)],
                  "9": [(1000, wave.CRASHED), (2000, wave.CRASHED)],
                  "10": (5000, wave.RESUME)}
        _, patches = self._fake_cluster(finish)
        with patch.dict(os.environ, PROLONG_WAVE_DRY_SUCCESSOR="1", PROLONG_WAVE_RETRY="7"), \
                patches[0], patches[1], patches[2] as spawn:
            self.assertEqual(wave.run_packed(self.root), 0)
        self.assertEqual([c.args[0][4] for c in spawn.call_args_list], ["8", "9", "8", "9", "10"])
        self.assertEqual([c.kwargs["env"]["PROLONG_WAVE_RETRY"] for c in spawn.call_args_list],
                         ["0", "0", "1", "1", "0"])
        self.assertTrue((self.root / "logs/slot08-1.test-r1.log").is_file())
        # Slot 10 backfills the hosts of slot 8 (clean after its retry), never
        # those of slot 9 (crashed twice: a node may be bad).
        self.assertEqual((self.root / "logs/slot10-1.test.hosts").read_text().split(),
                         [f"node{i}" for i in range(16)])
        summary = json.loads((self.root / "summary-packed.json").read_text())
        self.assertEqual(summary["retried_slots"], [8, 9])
        self.assertEqual(summary["slot_exit_codes"], [0, wave.CRASHED, wave.RESUME])
        self.assertEqual((summary["pending_slots"], summary["failed_slots"]), ([9, 10], []))

    def test_late_crash_is_not_relaunched_in_the_leg(self):
        self._packed_plan([8], hosts=16)
        _, patches = self._fake_cluster({"8": [(41000, wave.CRASHED), (42000, 0)]})
        with patch.dict(os.environ, PROLONG_WAVE_DRY_SUCCESSOR="1"), patches[0], patches[1], \
                patches[2] as spawn:
            self.assertEqual(wave.run_packed(self.root), 0)
        self.assertEqual(spawn.call_count, 1)  # 42600 - 41000 s left < RETRY_MIN_SECONDS
        summary = json.loads((self.root / "summary-packed.json").read_text())
        self.assertEqual((summary["retried_slots"], summary["pending_slots"]), ([], [8]))

    def test_prolong_waits_for_all_pg19_groups_and_cache(self):
        experiments = self.root / "experiments"
        target = experiments / "prolong"
        target.mkdir(parents=True)
        wave.core.save(target / "plan.json", {"dataset": "prolong"})
        wave.core.save(self.root / "plan.json", {"dataset": "PG19", "on_success": {
            "experiment": "prolong", "cache_job": "9.test",
        }})
        for i in range(4):
            wave.core.save(self.root / f"summary-group{i}.json", {
                "job": f"{i + 1}.test", "pending_slots": [15] if i == 3 else [],
                "failed_slots": [],
            })
        with patch.object(wave.serial, "HOME", self.root), \
                patch.object(wave, "submit_successor", side_effect=[f"{i}.test" for i in range(10, 14)]) as submit, \
                patch.object(wave.serial, "job_status", side_effect=lambda job: (
                    {"job_state": "R"} if job in ("4.test", "9.test") else
                    {"job_state": "F", "Exit_status": 0})):
            wave.handoff(self.root, "4.test")
            submit.assert_not_called()
            wave.core.save(self.root / "summary-group3.json", {
                "job": "4.test", "pending_slots": [], "failed_slots": [],
            })
            wave.handoff(self.root, "4.test")
            wave.handoff(self.root, "4.test")
            self.assertEqual([call.args for call in submit.call_args_list],
                             [(target, i, "4.test", "9.test") for i in range(4)])

    def _purged_handoff(self, marker_job, purged=("9.test",), error="qstat: Unknown Job Id 9.test\n"):
        import subprocess
        experiments = self.root / "experiments"
        target = experiments / "prolong"
        target.mkdir(parents=True)
        wave.core.save(target / "plan.json", {"dataset": "prolong"})
        if marker_job is not None:
            wave.core.save(target / "CACHE_READY.json", {"rows": 20100168, "job": marker_job})
        wave.core.save(self.root / "plan.json", {"dataset": "PG19", "on_success": {
            "experiment": "prolong", "cache_job": "9.test",
        }})
        for i in range(4):
            wave.core.save(self.root / f"summary-group{i}.json", {
                "job": f"{i + 1}.test", "pending_slots": [], "failed_slots": []})

        def status(job):
            if job in purged:
                raise subprocess.CalledProcessError(153, ["qstat"], stderr=error)
            return {"job_state": "R"} if job == "4.test" else {"job_state": "F", "Exit_status": 0}

        submit = patch.object(wave, "submit_successor",
                              side_effect=[f"{i}.test" for i in range(10, 14)])
        with patch.object(wave.serial, "HOME", self.root), submit as submitted, \
                patch.object(wave.serial, "job_status", side_effect=status):
            try:
                wave.handoff(self.root, "4.test")
            finally:
                self.receipt = json.loads((self.root / "handoff.json").read_text()) \
                    if (self.root / "handoff.json").exists() else None
            return target, submitted

    def test_purged_cache_job_with_its_marker_hands_off(self):
        target, submitted = self._purged_handoff("9.test", purged=("9.test", "1.test"))
        self.assertEqual([call.args for call in submitted.call_args_list],
                         [(target, i, "4.test") for i in range(4)])
        self.assertNotIn("error", self.receipt)

    def test_purged_cache_job_needs_matching_marker(self):
        for marker in (None, "8.test"):
            with self.subTest(marker=marker):
                for path in ("handoff.json",):
                    (self.root / path).unlink(missing_ok=True)
                import shutil
                shutil.rmtree(self.root / "experiments", ignore_errors=True)
                with self.assertRaisesRegex(RuntimeError, "purged from PBS"):
                    self._purged_handoff(marker)
                self.assertIn("purged from PBS", self.receipt["error"])
                self.assertEqual(self.receipt["jobs"], [])

    def test_other_qstat_errors_still_fail_handoff(self):
        import subprocess
        with self.assertRaises(subprocess.CalledProcessError):
            self._purged_handoff("9.test", error="qstat: cannot connect to server\n")
        self.assertIn("cannot connect", self.receipt["error"])

    def test_eight_node_group_submits_paired_group(self):
        plan = {"dataset": "PG19", "input_tokens_per_step": wave.INPUT_TOKENS,
                "groups": [list(range(i, i + 2)) for i in range(0, 16, 2)]}
        wave.core.save(self.root / "plan.json", plan)
        Path(os.environ["PBS_NODEFILE"]).write_text("".join(f"node{i}\n" for i in range(8)))
        ok = Mock(poll=Mock(return_value=0))
        qsub = Mock(stdout="2.test\n")
        with patch.object(wave.time, "sleep"), \
                patch.object(wave.subprocess, "Popen", return_value=ok) as spawn, \
                patch.object(wave.subprocess, "run", return_value=qsub) as submit:
            self.assertEqual(wave.run(self.root, 0), 0)
            self.assertEqual([call.args[0][4] for call in spawn.call_args_list], ["0", "1"])
            command = submit.call_args.args[0]
            self.assertIn("select=8", command)
            self.assertIn("depend=afterok:1.test", command)
            self.assertTrue(any(arg.endswith("PROLONG_WAVE_GROUP=4") for arg in command))


    def _qsub_error(self, text):
        import subprocess
        return subprocess.CalledProcessError(1, ["qsub"], stderr=text)

    def test_successor_qsub_retries_per_user_queue_limit(self):
        wave.core.save(self.root / "plan.json", {"dataset": "PG19",
                       "groups": [list(range(i, i + 2)) for i in range(0, 16, 2)]})
        limit = "qsub: Maximum number of jobs for user seonghapark already in queue capacity\n"
        with patch.object(wave.time, "sleep") as sleep, \
                patch.object(wave.subprocess, "run", side_effect=[
                    self._qsub_error(limit), self._qsub_error(limit), Mock(stdout="5.test\n")]) as run:
            self.assertEqual(wave.submit_successor(self.root, 1, "1.test"), "5.test")
        self.assertEqual(run.call_count, 3)
        self.assertEqual([c.args for c in sleep.call_args_list], [(wave.QSUB_RETRY_SECONDS,)] * 2)

    def test_successor_qsub_other_errors_and_exhaustion_raise(self):
        import subprocess
        wave.core.save(self.root / "plan.json", {"dataset": "PG19"})
        with patch.object(wave.time, "sleep"), patch.object(
                wave.subprocess, "run", side_effect=self._qsub_error("qsub: Unknown resource\n")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                wave.submit_successor(self.root, 0, "1.test")
        self.assertEqual(run.call_count, 1)
        with patch.object(wave.time, "sleep"), patch.object(
                wave.subprocess, "run", side_effect=self._qsub_error("Maximum number of jobs\n")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                wave.submit_successor(self.root, 0, "1.test")
        self.assertEqual(run.call_count, wave.QSUB_ATTEMPTS)

    def test_failed_handoff_is_retried_for_missing_groups_only(self):
        import subprocess
        target = self.root / "experiments" / "prolong"
        target.mkdir(parents=True)
        wave.core.save(target / "plan.json", {"dataset": "prolong"})
        wave.core.save(target / "CACHE_READY.json", {"job": "9.test"})
        wave.core.save(self.root / "plan.json", {"dataset": "PG19", "on_success": {
            "experiment": "prolong", "cache_job": "9.test"}})
        for i in range(4):
            wave.core.save(self.root / f"summary-group{i}.json", {
                "job": f"{i + 1}.test", "pending_slots": [], "failed_slots": []})
        status = {"4.test": {"job_state": "R"}}
        fail = subprocess.CalledProcessError(1, ["qsub"], stderr="qsub: would exceed limit\n")
        with patch.object(wave.serial, "HOME", self.root), \
                patch.object(wave.serial, "job_status", side_effect=lambda job: status.get(
                    job, {"job_state": "F", "Exit_status": 0})), \
                patch.object(wave, "submit_successor",
                             side_effect=["10.test", "11.test", "12.test", fail, "13.test"]) as submit:
            with self.assertRaises(subprocess.CalledProcessError):
                wave.handoff(self.root, "4.test")
            receipt = json.loads((self.root / "handoff.json").read_text())
            self.assertEqual((receipt["jobs"], receipt["error"]),
                             (["10.test", "11.test", "12.test"], "qsub: would exceed limit\n"))
            status["4.test"] = {"job_state": "F", "Exit_status": 0}  # caller exited 0
            wave.handoff(self.root, "4.test")
            wave.handoff(self.root, "4.test")  # complete receipt: no-op
        self.assertEqual([c.args for c in submit.call_args_list],
                         [*[(target, i, "4.test") for i in range(4)], (target, 3)])
        receipt = json.loads((self.root / "handoff.json").read_text())
        self.assertEqual(receipt["jobs"], ["10.test", "11.test", "12.test", "13.test"])
        self.assertNotIn("error", receipt)
        self.assertEqual(receipt["previous_errors"], ["qsub: would exceed limit\n"])

    def test_clean_group_exits_zero_when_handoff_fails(self):
        plan = {"dataset": "PG19", "input_tokens_per_step": wave.INPUT_TOKENS,
                "groups": [list(range(i, i + 2)) for i in range(0, 16, 2)]}
        wave.core.save(self.root / "plan.json", plan)
        Path(os.environ["PBS_NODEFILE"]).write_text("".join(f"node{i}\n" for i in range(8)))
        ok = Mock(poll=Mock(return_value=0))
        with patch.object(wave.time, "sleep"), \
                patch.object(wave.subprocess, "Popen", return_value=ok), \
                patch.object(wave.subprocess, "run", return_value=Mock(stdout="2.test\n")), \
                patch.object(wave, "handoff", side_effect=RuntimeError("qsub rejected")):
            self.assertEqual(wave.run(self.root, 0), 0)
        summary = json.loads((self.root / "summary-group0.json").read_text())
        self.assertEqual(summary["handoff_error"], "RuntimeError: qsub rejected")
        self.assertEqual(summary["next_group_job"], "2.test")


    def _cumulative_slot(self, execute_rcs, remaining, resume=True):
        slot_id = wave.SLOTS.index(("longrope", 0))
        (self.root / "longrope" / "logs").mkdir(parents=True, exist_ok=True)
        suffix = "-1.test" if resume else ""
        (self.root / "logs" / f"slot{slot_id:02}{suffix}.hosts").write_text("h0\nh1\nh2\nh3\n")
        now = 1000.0
        with patch.object(wave, "train", return_value=0) as train, \
                patch.object(wave, "execute", side_effect=execute_rcs) as execute, \
                patch.object(wave.time, "sleep"), \
                patch.object(wave.time, "monotonic", return_value=now):
            rc = wave.slot(self.root, slot_id, now + remaining, now, resume=resume)
        receipt = json.loads((self.root / "longrope/logs/cumulative-32k.json").read_text())
        return rc, receipt, train, execute

    def test_search_budget_exhaustion_resumes_next_leg(self):
        rc, receipt, train, execute = self._cumulative_slot([0, 124], 8000)
        self.assertEqual(rc, wave.RESUME)
        self.assertEqual((receipt["phase"], receipt["reason"]), ("search", "walltime"))
        self.assertEqual(train.call_count, 1)  # cumulative training not started
        rc, receipt, *_ = self._cumulative_slot([0, 1], 8000)  # real search failure
        self.assertEqual(rc, 1)
        self.assertNotIn("reason", receipt)

    def test_search_budget_exhaustion_without_resume_still_fails(self):
        rc, receipt, *_ = self._cumulative_slot([0, 124], 8000, resume=False)
        self.assertEqual(rc, 1)

    def test_cumulative_training_needs_time_for_a_checkpoint(self):
        rc, receipt, train, _ = self._cumulative_slot([0, 0], wave.TRAIN_PHASE_SECONDS - 1)
        self.assertEqual((rc, receipt["phase"], receipt["reason"]), (wave.RESUME, "train", "walltime"))
        self.assertEqual(train.call_count, 1)
        rc, receipt, train, _ = self._cumulative_slot([0, 0], wave.TRAIN_PHASE_SECONDS + 1)
        self.assertEqual((rc, receipt["status"]), (0, "started"))
        self.assertEqual(train.call_args.args[2], wave.SECOND)


    def test_allocation_seconds_uses_job_walltime_and_start(self):
        import time as _time
        func = type(self)._real_allocation_seconds
        started = _time.strftime("%a %b %d %H:%M:%S %Y", _time.localtime(_time.time() - 120))
        with patch.object(wave.serial, "job_status", return_value={
                "Resource_List": {"walltime": "24:00:00"}, "stime": started}):
            left = func("1.test", 999)
        self.assertAlmostEqual(left, 24 * 3600 - 120 - wave.LEG_END_MARGIN, delta=5)
        with patch.object(wave.serial, "job_status", return_value={
                "Resource_List": {"walltime": "03:00:00"}, "stime": started}):
            self.assertAlmostEqual(func("1.test", 999), 3 * 3600 - 120 - wave.LEG_END_MARGIN, delta=5)
        for status in ({"Resource_List": {"walltime": "24:00:00"}, "stime": "garbage"},
                       {"Resource_List": {}, "stime": started},
                       {"Resource_List": {"walltime": "00:05:00"}, "stime": started}):
            with patch.object(wave.serial, "job_status", return_value=status):
                self.assertEqual(func("1.test", 999), 999)
        with patch.object(wave.serial, "job_status", side_effect=RuntimeError("qstat down")):
            self.assertEqual(func("1.test", 999), 999)

    def test_partition_and_slot_nodes_by_model_size(self):
        nodefile = Path(os.environ["PBS_NODEFILE"])
        nodefile.write_text("".join(f"node{i}\n" for i in range(16)))
        self.assertEqual(wave.partition(nodefile, (8, 8)),
                         (tuple(f"node{i}" for i in range(8)), tuple(f"node{i}" for i in range(8, 16))))
        self.assertEqual(len(wave.partition(nodefile, 4)), 4)
        with self.assertRaises(ValueError):
            wave.partition(nodefile, (8, 4))
        plan = {"groups": [list(range(i, i + 2)) for i in range(0, 16, 2)],
                "slot_nodes": {"2b": 4, "20b": 8}, "walltime": "24:00:00"}
        wave.core.save(self.root / "plan.json", plan)
        sizes = [wave.group_nodes(self.root, g) for g in range(8)]
        self.assertEqual(sizes, [[4, 4]] * 4 + [[8, 8]] * 4)
        stage = wave.serial.STAGES[wave.SLOTS[14][1]]
        self.assertEqual((stage[0], stage[2]), ("20b", 131072))
        config, _ = wave.fixed_schedule(stage, 8)
        self.assertEqual((config["nodes"], config["world_size"], config["gbs"],
                          config["gradient_accumulation"]), (8, 64, 32, 8))
        with patch.object(wave.subprocess, "run", return_value=Mock(stdout="7.test\n")) as run:
            self.assertEqual(wave.submit_successor(self.root, 7, "3.test"), "7.test")
            self.assertEqual(wave.submit_successor(self.root, 3, "3.test"), "7.test")
        first, second = (c.args[0] for c in run.call_args_list)
        self.assertIn("select=16", first)
        self.assertIn("walltime=24:00:00", first)
        self.assertIn("select=8", second)
        plan["slot_nodes"] = {"20b": 16}
        wave.core.save(self.root / "plan.json", plan)
        with self.assertRaises(ValueError):
            wave.submit_successor(self.root, 7, "3.test")
        plan["slot_nodes"] = {"20b": 6}
        wave.core.save(self.root / "plan.json", plan)
        with self.assertRaises(ValueError):
            wave.group_nodes(self.root, 7)

    def test_twenty_b_group_partitions_sixteen_hosts(self):
        plan = {"dataset": "PG19", "input_tokens_per_step": wave.INPUT_TOKENS,
                "groups": [list(range(i, i + 2)) for i in range(0, 16, 2)],
                "slot_nodes": {"2b": 4, "20b": 8}}
        wave.core.save(self.root / "plan.json", plan)
        Path(os.environ["PBS_NODEFILE"]).write_text("".join(f"node{i}\n" for i in range(16)))
        ok = Mock(poll=Mock(return_value=0))
        with patch.object(wave.time, "sleep"), \
                patch.object(wave.subprocess, "Popen", return_value=ok) as spawn, \
                patch.object(wave, "handoff"):
            self.assertEqual(wave.run(self.root, 7), 0)
        self.assertEqual([call.args[0][4] for call in spawn.call_args_list], ["14", "15"])
        self.assertEqual((self.root / "logs/slot14-1.test.hosts").read_text().split(),
                         [f"node{i}" for i in range(8)])
        self.assertEqual((self.root / "logs/slot15-1.test.hosts").read_text().split(),
                         [f"node{i}" for i in range(8, 16)])

    def test_handoff_to_eight_group_target_starts_groups_zero_to_three(self):
        target = self.root / "experiments" / "prolong"
        target.mkdir(parents=True)
        wave.core.save(target / "plan.json", {"dataset": "prolong",
                       "groups": [list(range(i, i + 2)) for i in range(0, 16, 2)]})
        wave.core.save(target / "CACHE_READY.json", {"job": "9.test"})
        wave.core.save(self.root / "plan.json", {"dataset": "PG19", "on_success": {
            "experiment": "prolong", "cache_job": "9.test"}})
        for i in range(4):
            wave.core.save(self.root / f"summary-group{i}.json", {
                "job": f"{i + 1}.test", "pending_slots": [], "failed_slots": []})
        with patch.object(wave.serial, "HOME", self.root), \
                patch.object(wave.serial, "job_status", side_effect=lambda job: (
                    {"job_state": "R"} if job == "4.test" else {"job_state": "F", "Exit_status": 0})), \
                patch.object(wave, "submit_successor", side_effect=[f"{i}.test" for i in range(10, 14)]) as submit:
            wave.handoff(self.root, "4.test")
        self.assertEqual([c.args[1] for c in submit.call_args_list], [0, 1, 2, 3])

    # --- packed prod jobs (2026-12-16) ---

    def _packed_plan(self, slots, hosts=256):
        plan = {"dataset": "PG19", "input_tokens_per_step": wave.INPUT_TOKENS,
                "groups": [list(range(i, i + 2)) for i in range(0, 16, 2)],
                "slot_nodes": {"2b": 4, "20b": 8},
                "stage_nodes": {"20b_shared_16384": 16, "20b_independent_32768": 16,
                                "20b_independent_65536": 32, "20b_independent_131072": 64},
                "packed": {"queue": "prod", "nodes": 256, "walltime": "12:00:00", "slots": slots}}
        wave.core.save(self.root / "plan.json", plan)
        Path(os.environ["PBS_NODEFILE"]).write_text("".join(f"node{i}\n" for i in range(hosts)))
        return plan

    def _mark(self, slot, *statuses):
        """Create a slot's run dirs; a status also writes result.json (None: dir only)."""
        for run, status in zip(wave.slot_runs(self.root, slot), statuses):
            run.mkdir(parents=True, exist_ok=True)
            if status is not None:
                wave.core.save(run / "result.json", {"status": status})

    def _fake_cluster(self, finish):
        """Fake clock plus Popen whose slot workers exit at absolute times: finish[slot] = (t, rc)."""
        clock, launches = [0.0], {}

        def popen(command, **kwargs):
            spec = finish[command[4]]
            if isinstance(spec, list):  # one (t, rc) per launch of the slot (in-leg retries)
                count = launches[command[4]] = launches.get(command[4], 0) + 1
                spec = spec[count - 1]
            at, rc = spec
            return Mock(poll=lambda: rc if clock[0] >= at else None, returncode=rc)

        def sleep(seconds):
            clock[0] += max(seconds, 0)

        return clock, (patch.object(wave.time, "monotonic", side_effect=lambda: clock[0]),
                       patch.object(wave.time, "sleep", side_effect=sleep),
                       patch.object(wave.subprocess, "Popen", side_effect=popen))

    def test_stage_nodes_override_and_sixty_four_node_layout(self):
        self._packed_plan([14])
        stage = wave.serial.STAGES[wave.SLOTS[14][1]]
        self.assertEqual(wave.planned_nodes(self.root, stage), 64)
        self.assertEqual(wave.planned_nodes(self.root, wave.serial.STAGES[0]), 4)
        config, _ = wave.fixed_schedule(stage, 64)
        self.assertEqual((config["world_size"], config["fsdp"], config["gbs"],
                          config["gradient_accumulation"]), (512, 32, 32, 1))
        with self.assertRaises(ValueError):
            wave.fixed_schedule(stage, 128)  # FSDP 64 does not divide GBS 32
        # Up to 32 nodes the layout equals the previous topology-based one.
        for each in wave.serial.STAGES:
            for nodes in (4, 8, 16, 32):
                old = wave.serial.layout(each, nodes)[0]
                try:
                    new = wave.fixed_schedule(each, nodes)[0]
                except ValueError:
                    continue
                self.assertEqual({k: new[k] for k in ("nodes", "tp", "cp", "pp", "lbs")},
                                 {k: old[k] for k in ("nodes", "tp", "cp", "pp", "lbs")})
        plan = json.loads((self.root / "plan.json").read_text())
        plan["stage_nodes"]["20b_independent_131072"] = 48
        wave.core.save(self.root / "plan.json", plan)
        with self.assertRaises(ValueError):
            wave.planned_nodes(self.root, stage)

    def test_resume_refuses_a_different_world_size(self):
        root, stage, run, _ = wave.serial.stage_paths("yarn", 0, self.root)
        (run / "checkpoint/step-5").mkdir(parents=True)
        (run / "checkpoint/step-5/.metadata").touch()
        wave.core.save(root / "plan.json", {"steps": 400, "milestone_count": 8})
        wave.core.save(run / "result.json", {
            "status": "resume_pending", "checkpoint_step": 5,
            "launch_topology": {"nodes": 4, "ranks_per_node": 8, "world_size": 32}})
        with patch.object(wave, "wave_schedule", return_value=(wave.fixed_schedule(stage, 8), None)), \
                patch.object(wave, "execute") as execute:
            with self.assertRaisesRegex(RuntimeError, "world size"):
                wave.train(self.root, "yarn", 0, None, 31000, 0, resume=True)
        execute.assert_not_called()

    def test_capacity_group_refuses_packed_slots(self):
        self._packed_plan([0, 1, 14, 15])
        with self.assertRaisesRegex(RuntimeError, "packed"):
            wave.run(self.root, 0)
        with patch.object(wave, "run_allocation", return_value=0):
            self.assertEqual(wave.run(self.root, 1), 0)  # group 1 is not packed

    def test_select_packed_resumes_started_slots_first(self):
        self._packed_plan([8, 14, 15])
        self._mark(15, "resume_pending")
        # Started 15 (64) goes first; new 14 (64) no longer fits in 100, new 8 (16) does.
        self.assertEqual(wave.select_packed(self.root, (8, 14, 15), 100), (8, 15))
        with self.assertRaisesRegex(RuntimeError, "No packed slot fits"):
            self._packed_plan([14], hosts=16)
            wave.run_packed(self.root)

    def test_packed_legs_backfill_and_continue_in_prod(self):
        order = [0, 1, 4, 5, 6, 7, 14, 15, 12, 13, 10, 11, 8, 9]
        self._packed_plan(order)
        self._mark(0, "clean", "resume_pending")
        self._mark(1, "clean", "resume_pending")
        for i in (4, 5, 6, 7):
            self._mark(i, "resume_pending")
        finish = {str(i): (5000, wave.RESUME) for i in order}
        finish.update({"0": (1000, 0), "4": (1000, 0), "6": (2000, 1)})
        _, patches = self._fake_cluster(finish)
        with patches[0], patches[1], patches[2] as spawn, \
                patch.object(wave.subprocess, "run", return_value=Mock(stdout="2.test\n")) as run:
            self.assertEqual(wave.run_packed(self.root), 0)
        # 2B (24) + 128K (128) + 64K (64) + 32K (32) = 248 of 256 hosts; 16K slots wait.
        launched = [c.args[0][4] for c in spawn.call_args_list]
        self.assertEqual(launched, [str(i) for i in order[:12]] + ["8"])
        # Slot 8 backfills the 8 idle hosts plus those of clean slots 0 and 4 (failed 6 is not reused).
        self.assertEqual((self.root / "logs/slot08-1.test.hosts").read_text().split(),
                         [f"node{i}" for i in [*range(248, 256), *range(0, 4), *range(8, 12)]])
        self.assertEqual(len((self.root / "logs/slot14-1.test.hosts").read_text().split()), 64)
        summary = json.loads((self.root / "summary-packed.json").read_text())
        self.assertEqual(summary["failed_slots"], [6])
        self.assertEqual(summary["backfilled_slots"], [8])
        self.assertEqual(summary["deferred_slots"], [9])
        self.assertEqual(summary["pending_slots"], [1, 5, 7, 14, 15, 12, 13, 10, 11, 8, 9])
        self.assertEqual(summary["next_job"], "2.test")
        command = run.call_args.args[0]
        for part in ("prod", "select=256", "walltime=12:00:00", "depend=afterok:1.test"):
            self.assertIn(part, command)
        self.assertTrue(command[command.index("-v") + 1].endswith("PROLONG_WAVE_PACKED=1"))

        # Leg 2: 0 and 4 are done, 6 failed; the started slots fill 252 hosts, 9 backfills later.
        self._mark(0, "clean", "clean")
        self._mark(4, "clean")
        for i in (14, 15, 12, 13, 10, 11, 8):
            self._mark(i, "resume_pending")
        finish = {str(i): (3000, 0) for i in order}
        finish.update({"1": (1000, 0), "5": (1000, 0), "7": (1000, 0)})
        _, patches = self._fake_cluster(finish)
        with patch.dict(os.environ, PBS_JOBID="2.test"), patches[0], patches[1], patches[2] as spawn, \
                patch.object(wave.subprocess, "run") as run:
            self.assertEqual(wave.run_packed(self.root), 1)  # slot 6 stays failed
            run.assert_not_called()
        self.assertEqual([c.args[0][4] for c in spawn.call_args_list],
                         ["1", "5", "7", "14", "15", "12", "13", "10", "11", "8", "9"])
        summary = json.loads((self.root / "summary-packed.json").read_text())
        self.assertEqual((summary["pending_slots"], summary["failed_slots"]), ([], [6]))
        with patch.dict(os.environ, PBS_JOBID="3.test"), \
                self.assertRaisesRegex(RuntimeError, "unexpected packed allocation"):
            wave.run_packed(self.root)

    def test_packed_dry_run_records_the_successor_without_qsub(self):
        self._packed_plan([8, 9], hosts=16)
        _, patches = self._fake_cluster({"8": (100, wave.RESUME)})
        with patch.dict(os.environ, PROLONG_WAVE_DRY_SUCCESSOR="1"), patches[0], patches[1], patches[2], \
                patch.object(wave.subprocess, "run") as run:
            self.assertEqual(wave.run_packed(self.root), 0)
            run.assert_not_called()
        summary = json.loads((self.root / "summary-packed.json").read_text())
        self.assertEqual(summary["pending_slots"], [8, 9])
        self.assertIsNone(summary["next_job"])
        self.assertIn("select=256", summary["successor_command"])

    def _converted(self, source, **record):
        converted = self.root / f"dcp-{source.name}"
        (converted / "step-0").mkdir(parents=True)
        (converted / "step-0" / ".metadata").touch()
        wave.core.save(converted / "CONVERTED.json",
                       dict(dict(source=str(source), reload_bitwise_equal=True), **record))
        return converted

    def test_base_runs_start_from_the_verified_base_dcp(self):
        # 2026-12-23: new base runs load a step-0 DCP of the HF base, never the HF files.
        index = wave.serial.STAGES.index(("20b", "independent", 65536))
        source = wave.core.source(self.root, wave.serial.STAGES[index])
        converted = self._converted(source)
        with patch.dict(wave.BASE_DCP, {source.name: converted}):
            self.assertEqual(wave.base_checkpoint(self.root, "yarn", index), converted / "step-0")
            self.assertIsNone(wave.base_checkpoint(self.root, "yarn", wave.SECOND))
            # 2026-12-23: 20B 32K (CP 2) keeps the HF start after the step-2 segfaults.
            self.assertIsNone(wave.base_checkpoint(
                self.root, "yarn", wave.serial.STAGES.index(("20b", "independent", 32768))))
            wave.core.save(converted / "CONVERTED.json", dict(source="/elsewhere", reload_bitwise_equal=True))
            with self.assertRaises(RuntimeError):
                wave.base_checkpoint(self.root, "yarn", index)
        with patch.dict(wave.BASE_DCP, {source.name: self.root / "missing"}), self.assertRaises(FileNotFoundError):
            wave.base_checkpoint(self.root, "yarn", index)

    def test_slot_seeds_only_new_base_runs(self):
        slot_id = wave.SLOTS.index(("yarn", wave.serial.STAGES.index(("20b", "independent", 65536))))
        method, index = wave.SLOTS[slot_id]
        source = wave.core.source(self.root, wave.serial.STAGES[index])
        converted = self._converted(source)
        with patch.dict(wave.BASE_DCP, {source.name: converted}), \
                patch.object(wave, "train", return_value=0) as train:
            self.assertEqual(wave.slot(self.root, slot_id, 0, 0), 0)
            self.assertEqual(train.call_args.kwargs["init_checkpoint"], converted / "step-0")
            run = wave.serial.stage_paths(method, index, self.root)[2]
            run.mkdir(parents=True)
            wave.core.save(run / "result.json", dict(status="resume_pending", checkpoint_step=15))
            self.assertEqual(wave.slot(self.root, slot_id, 0, 0, resume=True), 0)
            self.assertIsNone(train.call_args.kwargs["init_checkpoint"])


if __name__ == "__main__":
    unittest.main()
