import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pg19_post50 as pg


class PG19Tests(unittest.TestCase):
    def test_longrope_and_yarn_launch_fixed_training_rng_seed(self):
        import shlex

        for path in (pg.HOME / "runtime/job_agpt_post.sh",
                     pg.HOME.parent / "xpu_launcher/job_agpt_post.sh"):
            script = path.read_text()
            command = script[script.index("timeout $TRAIN_TIMEOUT ./run_train_agpt.sh"):
                             script.index("TRAIN_PID=$!")]
            args = shlex.split(command.replace("\\\n", ""))
            self.assertEqual(args.count("--debug.seed"), 1)
            self.assertEqual(args[args.index("--debug.seed") + 1], "1234")
            self.assertGreater(args.index("--debug.seed"), args.index("--"))

    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("prolong_data.SHARED_SEED_PATH",
                                Path(temporary) / "shared.json"))

    def test_48_hour_plan_controls_submission_and_internal_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pg.core.save(root / "plan.json", {"training_walltime": "48:00:00"})
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("2b", "shared", 16384))
            self.assertEqual(values["AGPT_WALLTIME_S"], "172800")
            self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "172200")
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "123.server"
                pg.submit(root, {"index": 0, "action": "train"})
                self.assertIn("walltime=48:00:00", run.call_args.args[0])
            pg.core.save(root / "plan.json", {"training_walltime": "invalid"})
            with self.assertRaises(ValueError):
                pg.training_walltime(root)

    def test_half_hour_plan_controls_submission_and_internal_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pg.core.save(root / "plan.json", {
                "training_nodes": 16, "training_walltime": "00:30:00",
            })
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("20b", "independent", 65536))
            self.assertEqual(values["AGPT_WALLTIME_S"], "1800")
            self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "1200")
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "123.server"
                pg.submit(root, {"index": 9, "action": "train"})
                self.assertIn("select=16", run.call_args.args[0])
                self.assertIn("walltime=00:30:00", run.call_args.args[0])

    def test_sixteen_node_two_hour_plan_restores_data_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "runs/2b_shared_16384/agpt-2b-AdamW-pg19-n16-gbs96"
            (folder / "step-30").mkdir(parents=True)
            (folder / "step-30/.metadata").touch()
            pg.core.save(root / "plan.json", {
                "training_nodes": 16, "training_walltime": "02:00:00",
            })
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("2b", "shared", 16384))
            self.assertEqual(values["AGPT_WALLTIME_S"], "7200")
            self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "6600")
            self.assertEqual(values["AGPT_PPN"], "12")
            self.assertEqual(values["AGPT_CHECKPOINT_FOLDER"], str(folder))
            self.assertNotIn("AGPT_RESET_DATALOADER", values)
            self.assertNotIn("AGPT_DATA_SEED", values)
            self.assertEqual(pg.topology(("2b", "shared", 16384), 16)["gbs"], 96)
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "123.server"
                pg.submit(root, {"index": 0, "action": "train"})
                self.assertIn("select=16", run.call_args.args[0])
                self.assertIn("walltime=02:00:00", run.call_args.args[0])

    def test_export_resources_are_independent_of_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pg.core.save(root / "plan.json", {
                "training_nodes": 16, "training_walltime": "02:00:00",
                "export_nodes": 1, "export_walltime": "00:15:00",
            })
            for action, select, walltime in (
                ("export", "select=1", "walltime=00:15:00"),
                ("train", "select=16", "walltime=02:00:00"),
                ("search", "select=1", "walltime=01:00:00"),
            ):
                with patch.object(pg.subprocess, "run") as run:
                    run.return_value.stdout = "123.server"
                    pg.submit(root, {"index": 0, "action": action})
                    self.assertIn(select, run.call_args.args[0])
                    self.assertIn(walltime, run.call_args.args[0])

    def test_stage_node_override_controls_submission_and_resume_topology(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = ("20b", "independent", 65536)
            plan = {
                "training_nodes": 16, "training_walltime": "02:00:00",
                "training_node_overrides": {"20b_independent_65536": 12},
                "cp_rotate_overrides": {"20b_independent_65536": "allgather"},
            }
            pg.core.save(root / "plan.json", plan)
            layout = pg.planned_topology(stage, plan)
            self.assertEqual((layout["nodes"], layout["ranks_per_node"],
                              layout["world_size"], layout["gbs"]), (12, 12, 144, 9))
            self.assertEqual(pg.planned_topology(
                ("20b", "independent", 131072), plan)["nodes"], 16)
            with patch("longrope_profile.load"):
                values = pg.parameters(root, stage)
            self.assertEqual(values["AGPT_PPN"], "12")
            self.assertEqual(values["AGPT_CP_ROTATE_METHOD"], "allgather")
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "123.server"
                pg.submit(root, {"index": 9, "action": "train"})
                self.assertIn("select=12", run.call_args.args[0])
                self.assertIn("walltime=02:00:00", run.call_args.args[0])
            folder = root / "runs/20b_independent_65536/checkpoints/step-10"
            folder.mkdir(parents=True)
            (folder / ".metadata").touch()
            plan["dataloader_reset"] = {
                "stage": list(stage), "checkpoint": str(folder),
                "step": 10, "from_dp": 12, "to_dp": 9,
            }
            pg.core.save(root / "plan.json", plan)
            with patch("longrope_profile.load"):
                values = pg.parameters(root, stage)
            self.assertEqual(values["AGPT_RESET_DATALOADER"], "1")

    def test_cp_rotation_override_is_stage_specific_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method in ("allgather", "alltoall", "invalid"):
                pg.core.save(root / "plan.json", {
                    "cp_rotate_overrides": {"20b_independent_65536": method},
                })
                with patch("longrope_profile.load"):
                    if method == "invalid":
                        with self.assertRaisesRegex(ValueError, "CP rotation"):
                            pg.parameters(root, ("20b", "independent", 65536))
                        continue
                    values = pg.parameters(root, ("20b", "independent", 65536))
                    self.assertEqual(values["AGPT_CP_ROTATE_METHOD"], method)
                    other = pg.parameters(root, ("20b", "independent", 131072))
                    self.assertEqual(other["AGPT_CP_ROTATE_METHOD"], "alltoall")
                    small = pg.parameters(root, ("2b", "independent", 65536))
                    self.assertNotIn("AGPT_CP_ROTATE_METHOD", small)

    def test_thirty_two_node_stage_override_preserves_other_allocations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = ("20b", "independent", 65536)
            plan = {
                "training_nodes": 16, "training_walltime": "02:00:00",
                "training_node_overrides": {"20b_independent_65536": 32},
                "export_nodes": 1, "export_walltime": "00:15:00",
            }
            pg.core.save(root / "plan.json", plan)
            layout = pg.planned_topology(stage, plan)
            self.assertEqual((layout["nodes"], layout["world_size"],
                              layout["fsdp"], layout["gbs"]), (32, 384, 24, 24))
            self.assertEqual(layout["tokens_per_stage"], 629145600)
            self.assertEqual(pg.planned_topology(
                ("20b", "independent", 131072), plan)["nodes"], 16)
            with patch("longrope_profile.load"):
                values = pg.parameters(root, stage)
            self.assertEqual(values["AGPT_PPN"], "12")
            self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "6600")
            for action, select, walltime in (
                ("train", "select=32", "walltime=02:00:00"),
                ("export", "select=1", "walltime=00:15:00"),
            ):
                with patch.object(pg.subprocess, "run") as run:
                    run.return_value.stdout = "123.server"
                    pg.submit(root, {"index": 9, "action": action})
                    self.assertIn(select, run.call_args.args[0])
                    self.assertIn(walltime, run.call_args.args[0])
            with self.assertRaises(ValueError):
                pg.topology(stage, 33)

    def test_four_hour_plan_controls_submission_and_internal_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pg.core.save(root / "plan.json", {
                "training_nodes": 6, "training_walltime": "04:00:00",
            })
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("2b", "shared", 16384))
            self.assertEqual(values["AGPT_WALLTIME_S"], "14400")
            self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "13800")
            self.assertEqual(values["AGPT_PPN"], "12")
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "123.server"
                pg.submit(root, {"index": 0, "action": "train"})
                self.assertIn("select=6", run.call_args.args[0])
                self.assertIn("walltime=04:00:00", run.call_args.args[0])

    def test_six_node_six_hour_plan_and_one_time_data_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = ("2b", "shared", 16384)
            folder = root / "runs/2b_shared_16384/agpt-2b-AdamW-pg19-n16-gbs96"
            checkpoint = folder / "step-30"
            checkpoint.mkdir(parents=True)
            (checkpoint / ".metadata").touch()
            pg.core.save(root / "plan.json", {
                "training_nodes": 6, "training_walltime": "06:00:00",
                "dataloader_reset": {
                    "stage": list(stage), "checkpoint": str(checkpoint),
                    "step": 30, "from_dp": 96, "to_dp": 36,
                },
            })
            with patch("longrope_profile.load"):
                values = pg.parameters(root, stage)
                self.assertEqual(values["AGPT_PPN"], "12")
                self.assertEqual(values["AGPT_WALLTIME_S"], "21600")
                self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "21000")
                self.assertEqual(values["AGPT_RESET_DATALOADER"], "1")
                self.assertEqual(values["AGPT_CHECKPOINT_FOLDER"], str(folder))
                (folder / "step-40").mkdir()
                (folder / "step-40/.metadata").touch()
                resumed = pg.parameters(root, stage)
                self.assertNotIn("AGPT_RESET_DATALOADER", resumed)
                self.assertEqual(resumed["AGPT_CHECKPOINT_FOLDER"], str(folder))
                long = pg.parameters(root, ("20b", "independent", 131072))
                self.assertEqual(long["AGPT_PPN"], "8")
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "123.server"
                pg.submit(root, {"index": 0, "action": "train"})
                self.assertIn("select=6", run.call_args.args[0])
                self.assertIn("walltime=06:00:00", run.call_args.args[0])

    def test_launcher_wires_rank_count_and_checkpoint_reset(self):
        script = (pg.HOME / "runtime/job_agpt_post.sh").read_text()
        block = script[script.index("PPN=${AGPT_PPN"):script.index("STEPS=${AGPT_STEPS:-400}")]
        for ppn in (8, 12):
            result = subprocess.run(
                ["bash", "-c", f"AGPT_PPN={ppn}\n" + block
                 + '\nprintf "%s %s" "$DEVICES_PER_NODE" "$NPROC_PER_NODE"'],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(result.stdout.strip(), f"{ppn} {ppn}")
        flags = script[script.index("CHECKPOINT_FLAG=()"):
                       script.index("# --- NaN watchdog")]
        result = subprocess.run(
            ["bash", "-c", "AGPT_RESET_DATALOADER=1\n" + flags
             + '\nprintf "%s\\n" "${CHECKPOINT_FLAG[@]}"'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("--checkpoint.exclude_from_loading\ndataloader", result.stdout)
        command = script[script.index("timeout $TRAIN_TIMEOUT ./run_train_agpt.sh"):
                         script.index("TRAIN_PID=$!")]
        self.assertIn('"${CHECKPOINT_FLAG[@]}"', command)
        wrapper = (pg.HOME / "runtime/xpu_torchtitan/run_train_agpt.sh").read_text()
        self.assertIn('export CKPT_FOLDER="${CKPT_FOLDER:-$AGPT_CKPT_DIR}"', wrapper)

    def test_training_preflight_respects_dataset_layout(self):
        script = (pg.HOME / "runtime/job_agpt_post.sh").read_text()
        preflight = script[script.index("PARQUET_PATTERN="):script.index("# -I:")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset, relative in (("PG19", "train-000.parquet"),
                                      ("prolong", "subset/train-000.parquet")):
                data = root / dataset
                shard = data / relative
                shard.parent.mkdir(parents=True)
                shard.touch()
                command = ["bash", "-c", 'DATASET_NAME=$1; DATASET_DIR=$2\n' + preflight,
                           "preflight", dataset, str(data)]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                shard.unlink()
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("FATAL: no parquet shards", result.stderr)

    def test_continuation_reservation_is_idempotent_and_afterany(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "456.server"
                self.assertEqual(pg.reserve_continuation(root, "123.server"), "456.server")
                self.assertEqual(pg.reserve_continuation(root, "123.server"), "456.server")
                self.assertEqual(run.call_count, 1)
                self.assertIn("depend=afterany:123.server", run.call_args.args[0])

    def test_continuation_avoids_duplicates_and_respects_halt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pg.core.save(root / "state.json", {"job": "new.server", "index": 0})
            with patch.object(pg, "submit") as submit:
                pg.continue_after(root, "old.server")
                submit.assert_not_called()
                (root / "HALT").write_text("NaN protection")
                with self.assertRaisesRegex(RuntimeError, "NaN"):
                    pg.continue_after(root, "old.server")

    def test_continuation_recomputes_action_after_killed_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pg.core.save(root / "state.json", {"job": "old.server", "index": 0})
            action = {"index": 0, "action": "train"}
            with patch.object(pg.core, "next_action", return_value=action), \
                    patch.object(pg, "submit") as submit:
                pg.continue_after(root, "old.server")
                submit.assert_called_once_with(root, action)

    def test_all_topologies_and_token_budgets(self):
        self.assertEqual(len(pg.STAGES), 14)
        for stage in pg.STAGES:
            t = pg.topology(stage)
            self.assertEqual(t["tp"] * t["cp"] * t["pp"] * t["fsdp"],
                             t["world_size"])
            self.assertEqual(t["world_size"], 6 * t["ranks_per_node"])
            self.assertEqual(t["ranks_per_node"], 8 if t["cp"] == 4 else 12)
            self.assertEqual(t["gbs"], t["fsdp"])
            self.assertEqual(t["tokens_per_stage"], t["gbs"] * stage[2] * 400)
        self.assertEqual(pg.topology(("2b", "shared", 16384))["fsdp"], 36)
        self.assertEqual(pg.topology(("20b", "cumulative", 131072))["fsdp"], 3)
        self.assertEqual(pg.topology(("2b", "shared", 16384), 16)["fsdp"], 96)
        with self.assertRaises(ValueError):
            pg.topology(("2b", "shared", 16384), 0)

    def test_preparation_does_not_submit_or_touch_prolong(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "pg19"
            with patch.object(pg.subprocess, "run") as submit:
                pg.prepare(root)
                submit.assert_not_called()
            plan = json.loads((root / "plan.json").read_text())
            self.assertEqual(plan["exports"], 112)
            self.assertEqual(plan["training_nodes"], 6)
            self.assertFalse((root / "data/prolong").exists())

    def test_cumulative_parent_and_direct_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = pg.core.model(root, ("2b", "shared", 16384))
            parent.mkdir(parents=True)
            (parent / "VERIFIED.json").write_text("{}")
            self.assertEqual(pg.core.source(root, ("2b", "cumulative", 32768)), parent)
            self.assertEqual(pg.core.source(root, ("2b", "independent", 32768)),
                             pg.core.BASE / "agpt-2b-v2-256n-step-92859-safetensors")

    def test_pg19_fresh_stage_records_the_shared_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("20b", "independent", 65536))
            record = json.loads((root / "runs/20b_independent_65536/SAMPLING.json").read_text())
            self.assertEqual(values["AGPT_DATA_SEED"], str(record["seed"]))
            self.assertEqual(record["dataset"], "PG19")

    def test_pg19_legacy_unseeded_checkpoint_keeps_its_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs/20b_independent_32768"
            (run / "agpt-20b/step-10").mkdir(parents=True)
            (run / "agpt-20b/step-10/.metadata").touch()
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("20b", "independent", 32768))
            self.assertNotIn("AGPT_DATA_SEED", values)
            self.assertFalse((run / "SAMPLING.json").exists())

    def test_pg19_parameters_use_seed_without_validating_prolong(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("longrope_profile.load"), \
                    patch("prolong_data.validate_data") as validate, \
                    patch("prolong_data.stage_seed", return_value=123) as seed:
                values = pg.parameters(root, ("20b", "independent", 131072))
            validate.assert_not_called()
            seed.assert_called_once_with(root / "runs/20b_independent_131072", dataset="PG19")
            self.assertEqual(values["AGPT_DATA_SEED"], "123")
            self.assertEqual(values["AGPT_DATASET_NAME"], "PG19")
            self.assertNotIn("AGPT_TRAIN_TOKENS", values)
            self.assertEqual(values["AGPT_CP"], "4")
            self.assertEqual(values["AGPT_COMPILE"], "0")
            self.assertEqual(values["AGPT_WALLTIME_S"], "21600")
            self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "21000")

    def test_submit_selects_capacity_six_training_one_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for action, expected in (("search", "select=1"), ("train", "select=6"),
                                     ("export", "select=6")):
                with patch.object(pg.subprocess, "run") as run:
                    run.return_value.stdout = "123.server"
                    pg.submit(root, {"index": 0, "action": action})
                    command = run.call_args.args[0]
                    self.assertIn(expected, command)
                    self.assertEqual(command[command.index("-q") + 1], "capacity")
                    self.assertIn("walltime=06:00:00" if action == "train"
                                  else "walltime=01:00:00", command)

    def _short_plan(self, root):
        pg.core.save(root / "plan.json", {
            "steps": 50, "milestones": [50], "warmup_steps": 25,
            "training_queue": "debug-scaling", "training_nodes": 32,
            "training_walltime": "01:00:00",
            "export_nodes": 1, "export_walltime": "00:15:00",
        })

    def test_short_plan_matches_requested_token_volumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._short_plan(root)
            plan = json.loads((root / "plan.json").read_text())
            for stage in pg.STAGES:
                expected = (157286400 if stage[0] == "2b" or stage[2] == 131072
                            else 78643200)
                layout = pg.planned_topology(stage, plan)
                self.assertEqual(layout["world_size"], 384)
                self.assertEqual(layout["tokens_per_stage"], expected, stage)

    def test_short_plan_forwards_steps_warmup_and_keep_every(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._short_plan(root)
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("20b", "independent", 65536))
            self.assertEqual(values["AGPT_STEPS"], "50")
            self.assertEqual(values["AGPT_WARMUP_STEPS"], "25")
            self.assertEqual(values["AGPT_KEEP_EVERY"], "50")
            self.assertEqual(values["AGPT_TRAIN_TIMEOUT"], "3000")
            self.assertEqual(values["AGPT_PPN"], "12")
            self.assertIn("AGPT_DATA_SEED", values)          # fresh stage: shared seed
            self.assertTrue(values["AGPT_FINAL_OUT"].endswith("/step-50"))

    def test_default_plan_keeps_400_steps_without_warmup_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("longrope_profile.load"):
                values = pg.parameters(root, ("2b", "shared", 16384))
            self.assertEqual(values["AGPT_STEPS"], "400")
            self.assertEqual(values["AGPT_KEEP_EVERY"], "50")
            self.assertNotIn("AGPT_WARMUP_STEPS", values)
            self.assertEqual(pg.core.milestones(root), tuple(range(50, 401, 50)))

    def test_short_plan_next_action_exports_then_advances_at_step_50(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._short_plan(root)
            stage = pg.STAGES[0]
            (root / "profiles").mkdir()
            (root / "profiles" / f"{pg.core.tag(stage)}.json").write_text("{}")
            (root / "profiles" / f"{pg.core.tag(pg.STAGES[1])}.json").write_text("{}")
            step = root / "runs" / pg.core.tag(stage) / "ckpt/step-50"
            step.mkdir(parents=True)
            (step / ".metadata").touch()
            with patch("longrope_profile.load"):
                self.assertEqual(pg.core.next_action(root, 0),
                                 {"index": 0, "action": "export", "step": 50})
                exported = pg.core.model(root, stage)
                exported.mkdir(parents=True)
                (exported / "VERIFIED.json").write_text("{}")
                self.assertEqual(pg.core.next_action(root, 0),
                                 {"index": 1, "action": "train"})

    def test_milestones_must_end_at_final_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pg.core.save(root / "plan.json", {"steps": 50})
            with self.assertRaises(ValueError):
                pg.core.milestones(root)

    def test_short_plan_trains_on_debug_scaling_and_exports_on_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._short_plan(root)
            for action, nodes, queue, walltime in (
                    ("train", "select=32", "debug-scaling", "walltime=01:00:00"),
                    ("export", "select=1", "capacity", "walltime=00:15:00"),
                    ("search", "select=1", "capacity", "walltime=01:00:00")):
                with patch.object(pg.subprocess, "run") as run:
                    run.return_value.stdout = "123.server"
                    pg.submit(root, {"index": 0, "action": action, "step": 50})
                    command = run.call_args.args[0]
                    self.assertEqual(command[command.index("-q") + 1], queue)
                    self.assertIn(nodes, command)
                    self.assertIn(walltime, command)

    def test_aux_queue_moves_search_export_and_guard_off_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._short_plan(root)
            plan = json.loads((root / "plan.json").read_text())
            plan["aux_queue"] = "debug-scaling"
            pg.core.save(root / "plan.json", plan)
            (root / "logs").mkdir()
            for action in ("train", "export", "search"):
                with patch.object(pg.subprocess, "run") as run:
                    run.return_value.stdout = "123.server"
                    pg.submit(root, {"index": 0, "action": action, "step": 50})
                    command = run.call_args.args[0]
                    self.assertEqual(command[command.index("-q") + 1], "debug-scaling")
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "124.server"
                pg.reserve_continuation(root, "123.server")
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("-q") + 1], "debug-scaling")
            plan["guard_queue"] = "debug"
            pg.core.save(root / "plan.json", plan)
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "125.server"
                pg.reserve_continuation(root, "124.server")
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("-q") + 1], "debug")
            with patch.object(pg.subprocess, "run") as run:
                run.return_value.stdout = "126.server"
                pg.submit(root, {"index": 0, "action": "export", "step": 50})
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("-q") + 1], "debug-scaling")

    def test_debug_scaling_rejects_walltime_over_one_hour(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._short_plan(root)
            plan = json.loads((root / "plan.json").read_text())
            plan["training_walltime"] = "02:00:00"
            pg.core.save(root / "plan.json", plan)
            with patch.object(pg.subprocess, "run") as run, self.assertRaises(ValueError):
                pg.submit(root, {"index": 0, "action": "train"})
            run.assert_not_called()

    def test_launcher_forwards_steps_and_optional_warmup(self):
        script = (pg.HOME / "runtime/job_agpt_post.sh").read_text()
        self.assertIn('STEPS=${AGPT_STEPS:-400}', script)
        self.assertIn('WARMUP_FLAG=(--lr_scheduler.warmup_steps "$AGPT_WARMUP_STEPS")', script)
        self.assertIn('"${WARMUP_FLAG[@]}"', script)
        self.assertIn("AGPT_STEPS AGPT_WARMUP_STEPS; do", script)


if __name__ == "__main__":
    unittest.main()
