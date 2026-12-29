"""Cumulative chains and the combined packed prod job (2026-12-17)."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import prolong_wave as wave
import search

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "runtime"))
import post50  # noqa: E402
from longrope_profile import save  # noqa: E402

STAGES = wave.serial.STAGES
STAGE_NODES = {"20b_shared_16384": 16, "20b_independent_32768": 16, "20b_independent_65536": 32,
               "20b_independent_131072": 64, "2b_cumulative_65536": 64, "2b_cumulative_131072": 64,
               "20b_cumulative_32768": 64, "20b_cumulative_65536": 64, "20b_cumulative_131072": 64}
CHAIN_ORDER = [[name, i] for i in (19, 18, 17, 16) for name in ("pg19", "prolong")]


def index(size, mode, length):
    return STAGES.index((size, mode, length))


class ChainBase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        experiments = self.home / "experiments"
        self.roots = {}
        for name, dataset in (("pg19", "PG19"), ("prolong", "prolong")):
            root = experiments / name
            (root / "logs").mkdir(parents=True)
            for method in wave.serial.METHODS:
                (root / method / "logs").mkdir(parents=True)
                (root / method / "profiles").mkdir()
                wave.core.save(root / method / "plan.json", {"steps": 400, "milestone_count": 8})
            wave.core.save(root / "plan.json", {
                "dataset": dataset, "input_tokens_per_step": wave.INPUT_TOKENS,
                "ranks_per_node": wave.RANKS_PER_NODE, "steps": wave.FIXED_STEPS,
                "stage_nodes": STAGE_NODES, "combined": "coord"})
            (root / "CACHE_READY.json").write_text("{}")
            self.roots[name] = root
        self.coordinator = experiments / "coord"
        (self.coordinator / "logs").mkdir(parents=True)
        wave.core.save(self.coordinator / "plan.json", {
            "kind": "combined_cumulative", "roots": {"pg19": "pg19", "prolong": "prolong"},
            "queue": "prod", "nodes": 256, "walltime": "12:00:00", "slots": CHAIN_ORDER})
        self.nodefile = self.home / "nodes"
        self.nodefile.write_text("".join(f"node{i}\n" for i in range(256)))
        for patcher in (patch.dict(os.environ, PBS_JOBID="1.test", PBS_NODEFILE=str(self.nodefile)),
                        patch.object(wave.serial, "HOME", self.home),
                        patch.object(wave, "allocation_seconds", side_effect=lambda job, default: default)):
            patcher.start()
            self.addCleanup(patcher.stop)

    # helpers
    def _result(self, root, method, stage_index, status, dcp=False):
        run = wave.serial.stage_paths(method, stage_index, root)[2]
        run.mkdir(parents=True, exist_ok=True)
        wave.core.save(run / "result.json", {"status": status})
        if dcp:  # final DCP, the initial weights of the next cumulative stage
            (run / "checkpoint/step-400").mkdir(parents=True, exist_ok=True)
            (run / "checkpoint/step-400/.metadata").write_text("m")

    def _parents_clean(self, roots=("pg19", "prolong"), methods=wave.serial.METHODS):
        for name in roots:
            for method in methods:
                self._result(self.roots[name], method, wave.SECOND, "clean", dcp=True)
                self._result(self.roots[name], method, index("20b", "shared", 16384), "clean", dcp=True)

    def _summary(self, name, pending):
        wave.core.save(self.roots[name] / "summary-packed.json", {"pending_slots": pending})

    def _fake_cluster(self, finish):
        """Chain workers exit at absolute fake times: finish[(root name, slot)] = (t, rc)."""
        clock, launches = [0.0], {}

        def popen(command, **kwargs):
            key = (Path(command[2]).name, int(command[4]))
            spec = finish[key]
            if isinstance(spec, list):  # one (t, rc) per launch (in-leg retries)
                count = launches[key] = launches.get(key, 0) + 1
                spec = spec[count - 1]
            at, rc = spec
            return Mock(poll=lambda: rc if clock[0] >= at else None, returncode=rc)

        def sleep(seconds):
            clock[0] += max(seconds, 0)

        return (patch.object(wave.time, "monotonic", side_effect=lambda: clock[0]),
                patch.object(wave.time, "sleep", side_effect=sleep),
                patch.object(wave.subprocess, "Popen", side_effect=popen))



class ChainTest(ChainBase):
    def test_chain_slot_table_and_parents(self):
        self.assertEqual(wave.slot_spec(16), ("yarn", (index("2b", "cumulative", 65536),
                                                       index("2b", "cumulative", 131072))))
        self.assertEqual(wave.slot_spec(19), ("longrope", tuple(index("20b", "cumulative", n)
                                                                for n in (32768, 65536, 131072))))
        self.assertEqual(wave.slot_spec(0)[1], (0, wave.SECOND))  # base slots unchanged
        with self.assertRaises(ValueError):
            wave.slot_spec(20)
        root = self.roots["pg19"]
        self.assertEqual([wave.slot_size(root, i) for i in (16, 17, 18, 19)], [64, 64, 64, 64])
        self.assertEqual(wave.parent_stage(("20b", "cumulative", 32768)), ("20b", "shared", 16384))
        self.assertEqual(wave.parent_stage(("2b", "cumulative", 131072)), ("2b", "cumulative", 65536))
        self.assertEqual(wave.child_stage(("2b", "shared", 16384)), STAGES[wave.SECOND])
        self.assertEqual(wave.child_stage(("20b", "cumulative", 65536)), ("20b", "cumulative", 131072))
        self.assertIsNone(wave.child_stage(("20b", "cumulative", 131072)))
        self.assertIsNone(wave.child_stage(("2b", "independent", 32768)))
        for i in (16, 17, 18, 19):  # every chain layout is valid at its node count
            for stage_index in wave.slot_stages(i):
                wave.fixed_schedule(STAGES[stage_index], wave.slot_size(root, i))
        self.assertEqual(wave.lease_nodes("prod", 256, [32, 32]), 256)
        self.assertEqual(wave.lease_nodes("prod", 288, [64] * 4 + [8, 8]), 272)
        self.assertEqual(wave.lease_nodes("prod", 256, [64] * 6), 256)
        self.assertEqual(wave.lease_nodes("capacity", 16, [8]), 8)

    def test_combined_plan_requires_one_node_count_per_chain(self):
        self.assertEqual(len(wave.combined_plan(self.coordinator)["slots"]), 8)
        plan = json.loads((self.roots["prolong"] / "plan.json").read_text())
        plan["stage_nodes"]["20b_cumulative_65536"] = 32
        wave.core.save(self.roots["prolong"] / "plan.json", plan)
        with self.assertRaisesRegex(ValueError, "one node count"):
            wave.combined_plan(self.coordinator)

    def test_kickoff_waits_for_every_root_then_submits_once(self):
        self._parents_clean()
        self._summary("pg19", [])
        self._summary("prolong", [8])
        with patch.object(wave.subprocess, "run", return_value=Mock(stdout="9.test\n")) as run:
            self.assertIsNone(wave.maybe_kickoff_combined(self.roots["pg19"], "1.test"))
            run.assert_not_called()
            self._summary("prolong", [])
            self.assertEqual(wave.maybe_kickoff_combined(self.roots["prolong"], "2.test"), "9.test")
            self.assertIsNone(wave.maybe_kickoff_combined(self.roots["pg19"], "3.test"))
            run.assert_called_once()
        command = run.call_args.args[0]
        for part in ("prod", "select=256", "walltime=12:00:00"):
            self.assertIn(part, command)
        self.assertNotIn("-W", command)
        self.assertTrue(command[command.index("-v") + 1].endswith("PROLONG_WAVE_ACTION=combined"))
        receipt = json.loads((self.coordinator / "kickoff.json").read_text())
        self.assertEqual((receipt["job"], receipt["by"], len(receipt["slots"])), ("9.test", "2.test", 8))

    def test_kickoff_leaves_out_chains_whose_parent_failed(self):
        self._parents_clean(methods=("yarn",))
        self._result(self.roots["pg19"], "longrope", wave.SECOND, "clean")
        self._summary("pg19", [])
        self._summary("prolong", [])
        with patch.object(wave.subprocess, "run", return_value=Mock(stdout="9.test\n")):
            wave.kickoff_combined(self.coordinator, "manual")
        receipt = json.loads((self.coordinator / "kickoff.json").read_text())
        self.assertEqual(receipt["slots"], ["pg19:18", "prolong:18", "pg19:17", "pg19:16", "prolong:16"])
        self.assertEqual(receipt["blocked"], ["pg19:19", "prolong:19", "prolong:17"])
        self.assertEqual(receipt["nodes"], 256)  # 5 x 64 = 320 -> capped at plan nodes

    def test_combined_leg_fills_the_lease_and_backfills_2b_chains(self):
        self._parents_clean()
        finish = {(name, i): (30000, wave.RESUME) for name, i in CHAIN_ORDER}
        finish.update({("pg19", 18): (1000, 0), ("prolong", 18): (2000, 0)})
        patches = self._fake_cluster(finish)
        with patches[0], patches[1], patches[2] as spawn, \
                patch.object(wave.subprocess, "run", return_value=Mock(stdout="2.test\n")) as run:
            self.assertEqual(wave.run_combined(self.coordinator), 0)
        launched = [(Path(c.args[0][2]).name, int(c.args[0][4])) for c in spawn.call_args_list]
        # Four 20B chains fill all 256 hosts; each finished YaRN chain frees 64
        # hosts for one leftover 2B chain, in plan order.
        self.assertEqual(launched, [("pg19", 19), ("prolong", 19), ("pg19", 18), ("prolong", 18),
                                    ("pg19", 17), ("prolong", 17)])
        self.assertEqual((self.roots["pg19"] / "logs/slot17-1.test.hosts").read_text().split(),
                         [f"node{i}" for i in range(128, 192)])
        summary = json.loads((self.coordinator / "summary-combined.json").read_text())
        self.assertEqual(summary["backfilled_slots"], ["pg19:17", "prolong:17"])
        self.assertEqual(summary["deferred_slots"], ["pg19:16", "prolong:16"])
        self.assertEqual(summary["pending_slots"], ["pg19:19", "prolong:19", "pg19:17", "prolong:17",
                                                    "pg19:16", "prolong:16"])
        self.assertEqual((summary["failed_slots"], summary["next_job"]), ([], "2.test"))
        command = run.call_args.args[0]
        for part in ("select=256", "depend=afterok:1.test"):
            self.assertIn(part, command)

        # Leg 2 resumes only the pending chains; an unexpected job is refused.
        for name, i in [("pg19", 18), ("prolong", 18)]:
            for stage_index in wave.slot_stages(i):
                self._result(self.roots[name], "yarn", stage_index, "clean")
        for name, i in [("pg19", 19), ("prolong", 19), ("pg19", 17), ("prolong", 17),
                        ("pg19", 16), ("prolong", 16)]:
            method, stages = wave.slot_spec(i)
            self._result(self.roots[name], method, stages[0], "resume_pending")
        finish = {key: (1000, 0) for key in finish}
        patches = self._fake_cluster(finish)
        with patch.dict(os.environ, PBS_JOBID="2.test"), patches[0], patches[1], patches[2] as spawn, \
                patch.object(wave.subprocess, "run") as run:
            self.assertEqual(wave.run_combined(self.coordinator), 0)
            run.assert_not_called()
        # 20B first (plan order), then 2B chains as hosts allow: 2 x 64 + 2 x 64.
        self.assertEqual([(Path(c.args[0][2]).name, int(c.args[0][4])) for c in spawn.call_args_list],
                         [("pg19", 19), ("prolong", 19), ("pg19", 17), ("prolong", 17),
                          ("pg19", 16), ("prolong", 16)])
        with patch.dict(os.environ, PBS_JOBID="3.test"), \
                self.assertRaisesRegex(RuntimeError, "unexpected combined allocation"):
            wave.run_combined(self.coordinator)

    def test_combined_leg_relaunches_a_crashed_chain_once(self):
        self._parents_clean()
        finish = {(name, i): (30000, wave.RESUME) for name, i in CHAIN_ORDER}
        finish[("pg19", 19)] = [(1000, wave.CRASHED), (30000, wave.RESUME)]
        patches = self._fake_cluster(finish)
        with patch.dict(os.environ, PROLONG_WAVE_DRY_SUCCESSOR="1"), patches[0], patches[1], \
                patches[2] as spawn:
            self.assertEqual(wave.run_combined(self.coordinator), 0)
        launched = [(Path(c.args[0][2]).name, int(c.args[0][4])) for c in spawn.call_args_list]
        self.assertEqual(launched, [("pg19", 19), ("prolong", 19), ("pg19", 18), ("prolong", 18),
                                    ("pg19", 19)])
        self.assertEqual(spawn.call_args_list[-1].kwargs["env"]["PROLONG_WAVE_RETRY"], "1")
        self.assertTrue((self.roots["pg19"] / "logs/slot19-1.test-r1.log").is_file())
        summary = json.loads((self.coordinator / "summary-combined.json").read_text())
        self.assertEqual((summary["retried_slots"], summary["failed_slots"]), (["pg19:19"], []))
        self.assertIn("pg19:19", summary["pending_slots"])

    def test_chain_phase_logs_are_per_attempt(self):
        self._parents_clean()
        with patch.dict(os.environ, PROLONG_WAVE_RETRY="1"):
            rc, execute, _ = self._chain(19)
        self.assertEqual(rc, 0)
        self.assertTrue(all(c.args[1].name.endswith("-1.test-r1.log") for c in execute.call_args_list))

    def _chain(self, slot_id, remaining=40000, execute_rc=0, train_rc=0):
        """Run chain_slot with fake export/search/train; returns (rc, execute mock, train mock)."""
        root = self.roots["pg19"]
        hosts = [f"node{i}" for i in range(wave.slot_size(root, slot_id))]
        (root / "logs" / f"slot{slot_id}-1.test.hosts").write_text("\n".join(hosts) + "\n")
        method = wave.slot_spec(slot_id)[0]
        method_root = root / method

        def execute(command, log, deadline, **kwargs):
            if execute_rc:
                return execute_rc
            stage = STAGES[int(command[-3])]
            if command[-2] == "export":
                model = wave.core.model(method_root, stage)
                model.mkdir(parents=True)
                (model / "VERIFIED.json").write_text("{}")
            else:
                (method_root / "profiles" / f"{wave.core.tag(stage)}.json").write_text("{}")
            return 0

        def train(experiment, method, stage_index, hostfile, port, deadline, *, resume, init_checkpoint):
            if not train_rc:
                self._result(experiment, method, stage_index, "clean", dcp=True)
            return train_rc

        with patch.object(wave, "execute", side_effect=execute) as fake_execute, \
                patch.object(wave, "train", side_effect=train) as fake_train, \
                patch.object(wave.time, "monotonic", return_value=0.0):
            rc = wave.chain_slot(root, slot_id, remaining)
        return rc, fake_execute, fake_train

    def test_longrope_chain_exports_searches_and_trains_every_stage(self):
        self._parents_clean(roots=("pg19",))
        rc, execute, train = self._chain(19)
        self.assertEqual(rc, 0)
        calls = [(c.args[0][-2], STAGES[int(c.args[0][-3])]) for c in execute.call_args_list]
        self.assertEqual(calls, [("export", ("20b", "shared", 16384)), ("search", ("20b", "cumulative", 32768)),
                                 ("export", ("20b", "cumulative", 32768)), ("search", ("20b", "cumulative", 65536)),
                                 ("export", ("20b", "cumulative", 65536)), ("search", ("20b", "cumulative", 131072))])
        export, search_call = execute.call_args_list[:2]
        self.assertEqual(export.args[0][:8], ["mpiexec", "-n", "1", "--ppn", "1", "--hosts", "node0", "--envall"])
        self.assertEqual(search_call.args[0][0], str(wave.pg.EVAL_PYTHON))
        self.assertEqual(search_call.kwargs["env"]["PROLONG_SEARCH_HOSTS"],
                         ",".join(f"node{i}" for i in range(8)))
        self.assertEqual([STAGES[c.args[2]] for c in train.call_args_list],
                         [("20b", "cumulative", n) for n in (32768, 65536, 131072)])
        self.assertTrue(all(c.kwargs["resume"] and c.args[4] == 31219 for c in train.call_args_list))
        # Each stage starts from its parent's final DCP (16K, then the previous chain stage).
        runs = self.roots["pg19"] / "longrope/runs"
        self.assertEqual([c.kwargs["init_checkpoint"] for c in train.call_args_list],
                         [runs / f"{tag}/checkpoint/step-400" for tag in
                          ("20b_shared_16384", "20b_cumulative_32768", "20b_cumulative_65536")])
        # A finished chain is a no-op on the next call.
        rc, execute, train = self._chain(19)
        self.assertEqual((rc, execute.call_count, train.call_count), (0, 0, 0))

    def test_yarn_chain_does_not_search(self):
        self._parents_clean(roots=("pg19",))
        rc, execute, train = self._chain(16)
        self.assertEqual(rc, 0)
        self.assertEqual([c.args[0][-2] for c in execute.call_args_list], ["export", "export"])
        self.assertEqual(train.call_count, 2)

    def test_chain_phases_resume_next_leg_when_they_do_not_fit(self):
        self._parents_clean(roots=("pg19",))
        rc, execute, train = self._chain(19, remaining=wave.EXPORT_PHASE_SECONDS["20b"] - 1)
        receipt = json.loads((self.roots["pg19"] / "longrope/logs/chain-20b_cumulative_32768.json").read_text())
        self.assertEqual((rc, receipt["phase"], receipt["reason"]), (wave.RESUME, "export", "walltime"))
        self.assertEqual((execute.call_count, train.call_count), (0, 0))
        rc, execute, train = self._chain(19, execute_rc=124)
        self.assertEqual((rc, train.call_count), (wave.RESUME, 0))
        rc, execute, train = self._chain(19, execute_rc=1)
        self.assertEqual(rc, 1)
        rc, _, train = self._chain(19, remaining=wave.CHAIN_TRAIN_SECONDS["20b"] - 1)
        self.assertEqual(rc, wave.RESUME)  # the export phase fits but not training
        rc, _, train = self._chain(19, train_rc=wave.RESUME)
        self.assertEqual((rc, train.call_count), (wave.RESUME, 1))

    def test_chain_without_the_final_parent_dcp_fails(self):
        self._result(self.roots["pg19"], "yarn", index("20b", "shared", 16384), "clean")  # no DCP
        rc, execute, train = self._chain(18)
        receipt = json.loads((self.roots["pg19"] / "yarn/logs/chain-20b_cumulative_32768.json").read_text())
        self.assertEqual((rc, receipt["reason"]), (1, "final parent DCP missing"))
        self.assertEqual((execute.call_count, train.call_count), (0, 0))

    def test_train_seeds_step0_from_the_parent_dcp_only_when_fresh(self):
        root = self.roots["pg19"]
        stage_index = wave.slot_stages(18)[0]
        source = self.home / "parent/checkpoint/step-400"
        source.mkdir(parents=True)
        for name in (".metadata", "__0_0.distcp", "__1_0.distcp"):
            (source / name).write_text(name)

        class Stop(Exception):
            pass

        run = wave.serial.stage_paths("yarn", stage_index, root)[2]
        seen = {}

        def command(method, index, hosts, port, experiment, **kwargs):
            # The real training_command seeds SAMPLING.json, which stage_seed()
            # refuses once a checkpoint exists: step-0 must come afterwards.
            from prolong_data import stage_seed
            seen["seed"] = stage_seed(run, dataset="PG19")
            return ["true"], {}, None

        def execute(*args, **kwargs):
            seen["step0"] = (run / "checkpoint/step-0/.metadata").is_file()
            raise Stop

        with patch.object(wave.serial, "training_command", side_effect=command), \
                patch.object(wave, "execute", side_effect=execute):
            with self.assertRaises(Stop):
                wave.train(root, "yarn", stage_index, None, 1, 0, resume=True, init_checkpoint=source)
        self.assertEqual(seen, {"seed": 811700880, "step0": True})
        step0 = run / "checkpoint/step-0"
        self.assertEqual(sorted(p.name for p in step0.iterdir()), [".metadata", "__0_0.distcp", "__1_0.distcp"])
        self.assertTrue(all(p.is_symlink() and p.resolve().parent == source.resolve() for p in step0.iterdir()))
        self.assertEqual(wave.core.checkpoints(run), {0: step0})
        # Resume: step-0 is kept as is and the newest DCP is loaded (no second seeding).
        (run / "checkpoint/step-5").mkdir()
        (run / "checkpoint/step-5/.metadata").touch()
        wave.core.save(run / "result.json", {"status": "resume_pending", "checkpoint_step": 5,
                                             "launch_topology": {"nodes": 64, "ranks_per_node": 8,
                                                                 "world_size": 512}})
        with patch.object(wave.serial, "training_command", side_effect=Stop):
            with self.assertRaises(Stop):
                wave.train(root, "yarn", stage_index, None, 1, 0, resume=True, init_checkpoint=source)
        with self.assertRaises(FileNotFoundError):  # a source without DCP metadata is refused
            wave.seed_initial_checkpoint(self.home / "other", self.home / "parent")

    def test_training_env_raises_the_mpi_progress_timeout(self):
        import inspect
        self.assertIn('MPIR_CVAR_PROGRESS_TIMEOUT="1800"', inspect.getsource(wave.serial.training_command))

    def test_chain_without_a_clean_parent_fails(self):
        rc, execute, train = self._chain(18)
        receipt = json.loads((self.roots["pg19"] / "yarn/logs/chain-20b_cumulative_32768.json").read_text())
        self.assertEqual((rc, receipt["phase"]), (1, "parent"))
        self.assertEqual((execute.call_count, train.call_count), (0, 0))

    def test_finished_packed_root_kicks_off_combined(self):
        root = self.roots["pg19"]
        plan = json.loads((root / "plan.json").read_text())
        plan.update(groups=[list(range(i, i + 2)) for i in range(0, 16, 2)], slot_nodes={"2b": 4, "20b": 8},
                    packed={"queue": "prod", "nodes": 256, "walltime": "12:00:00", "slots": [8, 9]})
        wave.core.save(root / "plan.json", plan)
        self.nodefile.write_text("".join(f"node{i}\n" for i in range(32)))
        clock = [0.0]
        for rcs, expected in (((wave.RESUME, 0), 0), ((0, 0), 0)):
            procs = iter([Mock(poll=Mock(return_value=rc), returncode=rc) for rc in rcs])
            job = f"{expected}{len(rcs)}{rcs[0]}.test"
            with patch.dict(os.environ, PBS_JOBID=job), \
                    patch.object(wave.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(wave.time, "sleep"), \
                    patch.object(wave.subprocess, "Popen", side_effect=lambda *a, **k: next(procs)), \
                    patch.object(wave, "submit_packed_successor", return_value=(job, [])), \
                    patch.object(wave, "maybe_kickoff_combined", return_value="7.test") as kickoff:
                if rcs[0] == 0:
                    summary = json.loads((root / "summary-packed.json").read_text())
                    summary["next_job"] = job
                    wave.core.save(root / "summary-packed.json", summary)
                self.assertEqual(wave.run_packed(root), expected)
            summary = json.loads((root / "summary-packed.json").read_text())
            if rcs[0] == wave.RESUME:
                kickoff.assert_not_called()  # slot 8 continues in a successor
            else:
                kickoff.assert_called_once_with(root, job)
                self.assertEqual(summary["combined_job"], "7.test")


class MainLegChainTest(ChainBase):
    """2B chains (slots 16/17) backfill idle hosts of a root's packed legs (2026-12-17)."""

    def _main_plan(self, slots, hosts):
        root = self.roots["pg19"]
        plan = json.loads((root / "plan.json").read_text())
        plan.update(groups=[list(range(i, i + 2)) for i in range(0, 16, 2)], slot_nodes={"2b": 4, "20b": 8},
                    packed={"queue": "prod", "nodes": 256, "walltime": "12:00:00", "slots": slots})
        wave.core.save(root / "plan.json", plan)
        self.nodefile.write_text("".join(f"node{i}\n" for i in range(hosts)))
        return root

    def _cluster(self, root, finish, on_finish=None):
        """finish[slot] = (t, rc); on_finish[slot] runs once when that worker exits."""
        clock, on_finish, done = [0.0], on_finish or {}, set()

        def popen(command, **kwargs):
            slot = int(command[4])
            at, rc = finish[slot]

            def poll():
                if clock[0] < at:
                    return None
                if slot not in done:
                    done.add(slot)
                    on_finish.get(slot, lambda: None)()
                return rc

            return Mock(poll=poll, returncode=rc)

        def sleep(seconds):
            clock[0] += max(seconds, 0)

        return (patch.object(wave.time, "monotonic", side_effect=lambda: clock[0]),
                patch.object(wave.time, "sleep", side_effect=sleep),
                patch.object(wave.subprocess, "Popen", side_effect=popen))

    def test_ready_2b_chain_backfills_hosts_freed_by_base_slots(self):
        root = self._main_plan([0, 1, 14, 15, 16, 17], hosts=136)
        for i in (0, 1):
            self._result(root, wave.slot_spec(i)[0], 0, "clean")  # 16K done, cum 32K pending
        finish = {0: (1000, 0), 1: (5000, wave.RESUME), 14: (2000, 0), 15: (5000, wave.RESUME),
                  16: (5000, wave.RESUME), 17: (5000, 0)}
        on_finish = {0: lambda: self._result(root, "yarn", wave.SECOND, "clean")}
        patches = self._cluster(root, finish, on_finish)
        with patches[0], patches[1], patches[2] as spawn, \
                patch.object(wave.subprocess, "run", return_value=Mock(stdout="2.test\n")) as run, \
                patch.object(wave, "maybe_kickoff_combined") as kickoff:
            self.assertEqual(wave.run_packed(root), 0)
        # Base slots start; chain 16 waits for slot 0's cum 32K, then takes the 64
        # hosts of 20B slot 14 (slot 0's 4 hosts alone are too few). Chain 17's
        # parent (slot 1) never finishes in this leg.
        self.assertEqual([int(c.args[0][4]) for c in spawn.call_args_list], [0, 1, 14, 15, 16])
        self.assertEqual(len((root / "logs/slot16-1.test.hosts").read_text().split()), 64)
        summary = json.loads((root / "summary-packed.json").read_text())
        self.assertEqual((summary["pending_slots"], summary["chain_pending_slots"]), ([1, 15], [16, 17]))
        self.assertEqual(summary["backfilled_slots"], [16])
        command = run.call_args.args[0]
        self.assertIn("select=256", command)  # lease of base slots 1 and 15 only (prod minimum)
        kickoff.assert_not_called()

    def test_started_chain_never_displaces_base_slots(self):
        root = self._main_plan([14, 15, 16], hosts=128)
        self._result(root, "yarn", wave.slot_stages(16)[0], "resume_pending")
        self.assertEqual(wave.select_packed(root, (14, 15, 16), 128), (14, 15))
        self.assertEqual(wave.select_packed(root, (14, 16), 128), (14, 16))

    def test_only_chains_left_means_no_successor_and_kickoff(self):
        root = self._main_plan([14, 16, 17], hosts=192)
        self._parents_clean(roots=("pg19",))
        patches = self._cluster(root, {14: (1000, 0), 16: (2000, wave.RESUME), 17: (2000, 0)})
        with patches[0], patches[1], patches[2] as spawn, \
                patch.object(wave.subprocess, "run") as run, \
                patch.object(wave, "maybe_kickoff_combined", return_value="7.test") as kickoff:
            self.assertEqual(wave.run_packed(root), 0)
            run.assert_not_called()
        self.assertEqual([int(c.args[0][4]) for c in spawn.call_args_list], [14, 16, 17])
        summary = json.loads((root / "summary-packed.json").read_text())
        self.assertEqual((summary["pending_slots"], summary["chain_pending_slots"]), ([], [16]))
        kickoff.assert_called_once_with(root, "1.test")
        self.assertEqual(summary["combined_job"], "7.test")

    def test_chain_whose_parent_failed_is_dropped(self):
        root = self._main_plan([14, 16], hosts=128)
        self._result(root, "yarn", wave.SECOND, "failed")
        self.assertTrue(wave.chain_blocked(root, 16))
        patches = self._cluster(root, {14: (1000, 0)})
        with patches[0], patches[1], patches[2] as spawn, \
                patch.object(wave, "maybe_kickoff_combined", return_value=None):
            self.assertEqual(wave.run_packed(root), 0)
        self.assertEqual([int(c.args[0][4]) for c in spawn.call_args_list], [14])
        summary = json.loads((root / "summary-packed.json").read_text())
        self.assertEqual((summary["pending_slots"], summary["chain_pending_slots"]), ([], []))
        # The combined job leaves it out too.
        self._summary("prolong", [])
        eligible, blocked = wave.combined_candidates(wave.combined_plan(self.coordinator), [])
        self.assertNotIn(("pg19", 16), eligible + blocked)


class ParallelSearchTest(unittest.TestCase):
    def _search(self, home, hosts):
        root = home / "experiments/post50"
        (root / "search").mkdir(parents=True)
        (root / "profiles").mkdir()
        source = home / "original"
        source.mkdir()
        save(source / "config.json", {
            "model_type": "llama", "hidden_size": 2048, "num_attention_heads": 16,
            "num_key_value_heads": 4, "num_hidden_layers": 24, "intermediate_size": 8192,
            "max_position_embeddings": 131072, "rope_theta": 50000})
        (source / "model.safetensors").touch()
        (source / "tokenizer.json").write_text("{}")

        def prepare_calibration(source, length, path, samples):
            save(path, {"split": "validation", "target_length": length,
                        "tokenizer_sha256": hashlib.sha256((source / "tokenizer.json").read_bytes()).hexdigest(),
                        "samples": [{"document": i, "tokens": [0] * (length - 2)} for i in range(samples)]})

        def write_score(score_command):
            candidate = json.loads(Path(score_command[3]).read_text())
            data = Path(score_command[4])
            length = json.loads(data.read_text())["target_length"]
            save(Path(score_command[5]), {"nll": sum(candidate["long_factor"]) / 64,
                                          "scored_tokens": 2 * (length - 2),
                                          "calibration_sha256": hashlib.sha256(data.read_bytes()).hexdigest()})

        running, peak, launched = set(), [0], []

        def popen(command, env, **kwargs):
            start = command.index("none") + 1
            proc = Mock(args=command, pid=len(launched) + 10_000)
            launched.append((command[command.index("--hosts") + 1], env["VLLM_CACHE_ROOT"]))
            assert env["VLLM_RPC_BASE_PATH"] == "/tmp"
            running.add(id(proc))
            peak[0] = max(peak[0], len(running))

            def poll():
                write_score(command[start:])
                running.discard(id(proc))
                return 0

            proc.poll = poll
            return proc

        args = SimpleNamespace(root=root, stage=0, budget_seconds=1000, population=4,
                               generations=2, samples=2, seed=1234, hosts=hosts)
        with patch.object(search, "HOME", home), \
                patch.object(post50, "source", return_value=source), \
                patch.object(search, "calibration", side_effect=prepare_calibration), \
                patch.object(search.time, "sleep"), \
                patch.object(search.subprocess, "Popen", side_effect=popen), \
                patch.object(search.subprocess, "run",
                             side_effect=lambda command, **kwargs: write_score(command)) as sequential:
            self.assertEqual(search.run(args), 0)
        (profile_path,) = (root / "profiles").glob("*.json")
        profile = json.loads(profile_path.read_text())
        return profile, peak[0], launched, sequential.call_count

    def test_parallel_generation_gives_the_sequential_profile(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            sequential, _, launched, calls = self._search(Path(a), None)
            self.assertEqual((launched, calls), ([], 6))
            parallel, peak, launched, calls = self._search(Path(b), ["h0", "h1", "h2"])
        self.assertEqual(calls, 0)
        self.assertEqual(len(launched), 6)
        self.assertEqual(peak, 3)
        self.assertEqual({host for host, _ in launched}, {"h0", "h1", "h2"})
        self.assertTrue(all(cache.endswith(f"vllm_search_lane{int(host[1])}") for host, cache in launched))
        for key in ("long_factor", "retained_tokens", "validation_nll", "generation", "candidate"):
            self.assertEqual(parallel[key], sequential[key])

    def test_parallel_budget_end_kills_running_scores_and_counts_stalls(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            tasks = [{"path": path, "result": path / f"score{i}.json", "command": ["python", "score.py"]}
                     for i in range(2)]
            state_path = path / "state.json"
            state = {}
            proc = Mock(args=["mpiexec"], pid=12345, poll=Mock(return_value=None))
            clock = iter([0, 500, 2000, 2000])
            with patch.object(search.subprocess, "Popen", return_value=proc), \
                    patch.object(search.time, "monotonic", side_effect=lambda: next(clock)), \
                    patch.object(search.time, "sleep"), \
                    patch.object(search.os, "killpg") as killpg:
                rc = search.score_parallel(tasks, ["h0", "h1"], 1000, state, state_path, path, ("2b",))
            self.assertEqual((rc, state["stalled"]), (124, 1))
            self.assertEqual(killpg.call_count, 1)  # one Popen mock stands for both hosts
            proc.wait.assert_called()

    def test_failed_candidate_score_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            tasks = [{"path": path, "result": path / "score.json", "command": ["python", "score.py"]}]
            proc = Mock(args=["mpiexec"], pid=1, poll=Mock(return_value=3))
            with patch.object(search.subprocess, "Popen", return_value=proc), \
                    patch.object(search.time, "sleep"), \
                    self.assertRaises(subprocess.CalledProcessError):
                search.score_parallel(tasks, ["h0"], 10 ** 9, {}, path / "state.json", path, ("2b",))


if __name__ == "__main__":
    unittest.main()
