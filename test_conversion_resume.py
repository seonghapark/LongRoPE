import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chain_convert
import prepare_data
from runtime.prolong_data import document_key, is_heldout


class Tokenizer:
    bos_token_id = 128000
    eos_token_id = 128001
    all_special_ids = [128000, 128001]

    def __len__(self):
        return 128256

    def decode(self, ids, **kwargs):
        return " ".join(f"token{i}" for i in ids if i not in self.all_special_ids)

    def encode(self, text, **kwargs):
        return list(range(len(text.split())))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "SOURCE.json").write_text(json.dumps({
            "repo": prepare_data.REPO, "revision": prepare_data.REVISION,
            "metadata_only": False,
        }))
        self.tokenizer = self.root / "tokenizer"
        self.tokenizer.mkdir()
        (self.tokenizer / "tokenizer.json").write_text("{}")
        self.subsets = ("one", "two")
        for name in self.subsets:
            (self.source / name).mkdir()
            (self.source / name / "index.json").write_text('{"shards": []}')
        heldout = next(i for i in range(1000, 10000)
                       if is_heldout(document_key(f"token{i} token{i}")))
        self.rows = [{"input_ids": [1, 2, heldout, heldout], "indices": [(0, 2), (2, 4)]}] * 3
        self.enterContext(patch.object(prepare_data, "HOME", self.root))
        self.enterContext(patch.object(prepare_data, "SUBSETS", self.subsets))
        self.enterContext(patch("transformers.AutoTokenizer.from_pretrained",
                                return_value=Tokenizer()))

    def convert(self, output, **kwargs):
        return prepare_data.convert(
            self.source, self.tokenizer, {"2b": self.tokenizer, "20b": self.tokenizer},
            self.root / output, dataset_factory=lambda **unused: self.rows, **kwargs)

    def test_bad_boundary_records_are_atomic_audited_and_resume_identically(self):
        from concurrent.futures import ThreadPoolExecutor

        import parallel_convert
        import pyarrow.parquet as pq

        self.rows = [
            self.rows[0],
            {"input_ids": [1, 2, 3, 4], "indices": [(0, 3), (2, 4)]},
            {"input_ids": [1, 2, 3, 4], "indices": [(0, 2)]},
            self.rows[0],
        ]
        baseline = self.convert("baseline")
        for parallel in (False, True):
            output = "parallel" if parallel else "serial"
            cache = {str(self.tokenizer): Tokenizer(),
                     **{str(self.source / subset): self.rows for subset in self.subsets}}
            with patch.dict(parallel_convert._CACHE, cache, clear=True), \
                    ThreadPoolExecutor(max_workers=2) as executor:
                result = None
                for _ in range(10):
                    result = self.convert(
                        output, resume=True, budget_seconds=1e-12,
                        executor=executor if parallel else None, workers=2)
                    if result is not None:
                        break
                self.assertIsNotNone(result)
            for subset in self.subsets:
                stats = result["subsets"][subset]
                self.assertEqual(stats["records"], 4)
                self.assertEqual([x["record"] for x in stats["excluded_boundary_records"]], [1, 2])
                self.assertEqual(sum(x["source_tokens"] for x in
                                     stats["excluded_boundary_records"]), 8)
                for field in ("records", "tokens", "documents", "excluded_boundary_records"):
                    self.assertEqual(stats[field], baseline["subsets"][subset][field])
                rows = [row for item in stats["files"]
                        for row in pq.read_table(self.root / output / item["path"]).to_pylist()]
                self.assertEqual({row["record"] for row in rows}, {0, 3})
            self.assertEqual(result["heldout"]["tokens"], baseline["heldout"]["tokens"])
            heldout = [row for item in result["heldout"]["files"]
                       for row in pq.read_table(self.root / output / item["path"]).to_pylist()]
            self.assertTrue(all(row["record"] in (0, 3) for row in heldout))

    def test_boundary_validation_precedes_decode_and_migrates_strict_state(self):
        invalid = {"input_ids": [1, 2, 3, 4], "indices": [(0, 3), (2, 4)]}
        tokenizer = MagicMock()
        iterator = prepare_data.documents(invalid, tokenizer)
        with self.assertRaisesRegex(ValueError, "boundaries"):
            next(iterator)
        tokenizer.decode.assert_not_called()
        self.convert("resumed", resume=True, budget_seconds=1e-12)
        path = self.root / "resumed.pending/CONVERSION_STATE.json"
        state = json.loads(path.read_text())
        state["binding"].pop("boundary_policy")
        state["manifest"].pop("boundary_policy")
        for stats in state["manifest"]["subsets"].values():
            stats.pop("excluded_boundary_records")
        path.write_text(json.dumps(state))
        result = self.convert("resumed", resume=True)
        self.assertEqual(result["boundary_policy"], prepare_data.BOUNDARY_POLICY)
        self.assertTrue(all(not s["excluded_boundary_records"]
                            for s in result["subsets"].values()))

    def test_parallel_resume_matches_serial_including_heldout_and_exclusions(self):
        from concurrent.futures import ThreadPoolExecutor

        import parallel_convert
        import pyarrow.parquet as pq

        self.rows = [
            {"input_ids": [128001, 1, 2], "indices": [(0, 1), (1, 3)]},
            *self.rows,
        ]
        cache = {str(self.tokenizer): Tokenizer(),
                 **{str(self.source / subset): self.rows for subset in self.subsets}}
        baseline = self.convert("baseline")
        with patch.dict(parallel_convert._CACHE, cache, clear=True), \
                ThreadPoolExecutor(max_workers=2) as executor:
            result = None
            for _ in range(12):
                result = self.convert("parallel", resume=True, budget_seconds=1e-12,
                                      executor=executor, workers=2)
                if result is not None:
                    break
        self.assertIsNotNone(result)
        for group in ("heldout", *self.subsets):
            left = baseline["heldout"] if group == "heldout" else baseline["subsets"][group]
            right = result["heldout"] if group == "heldout" else result["subsets"][group]
            for field in ("documents", "tokens"):
                self.assertEqual(left[field], right[field])
            if group != "heldout":
                self.assertEqual(left["excluded_empty_documents"], right["excluded_empty_documents"])
            def rows(output, stats):
                return [row for item in stats["files"]
                        for row in pq.read_table(self.root / output / item["path"]).to_pylist()]
            self.assertEqual(rows("baseline", left), rows("parallel", right))

    def test_parallel_failure_leaves_checkpoint_replayable(self):
        from concurrent.futures import ThreadPoolExecutor

        import parallel_convert

        with patch.object(parallel_convert, "decode_record",
                          side_effect=RuntimeError("worker failed")), \
                ThreadPoolExecutor(max_workers=2) as executor:
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                self.convert("parallel", resume=True, executor=executor, workers=2)
        state = json.loads((self.root / "parallel.pending/CONVERSION_STATE.json").read_text())
        self.assertEqual(state["manifest"]["subsets"]["one"]["records"], 0)
        resumed = self.convert("parallel", resume=True)
        self.assertEqual(resumed["subsets"]["one"]["records"], len(self.rows))

    def test_repeated_resume_matches_uninterrupted_rows_counts_and_partition(self):
        import pyarrow.parquet as pq

        baseline = self.convert("baseline")
        result = None
        for attempt in range(10):
            result = self.convert("resumed", resume=True, budget_seconds=1e-12)
            if result is not None:
                break
            if attempt == 0:
                pending = self.root / "resumed.pending"
                (pending / "one/train-99999.parquet").write_bytes(b"uncommitted")
                (pending / "one/train-99998.parquet.tmp").write_bytes(b"partial")
        self.assertIsNotNone(result)
        self.assertEqual(result["heldout"]["documents"], 1)
        for size in ("2b", "20b"):
            self.assertEqual(result["heldout"]["tokens"][size], baseline["heldout"]["tokens"][size])
        for subset in self.subsets:
            for key in ("records", "documents", "tokens"):
                self.assertEqual(result["subsets"][subset][key],
                                 baseline["subsets"][subset][key])

        def rows(output, manifest):
            return [row for stats in [manifest["heldout"], *manifest["subsets"].values()]
                    for item in stats["files"]
                    for row in pq.read_table(self.root / output / item["path"]).to_pylist()]

        def key(row):
            return row["subset"], row["record"], row["document"]

        self.assertEqual(sorted(rows("baseline", baseline), key=key),
                         sorted(rows("resumed", result), key=key))
        for stats in [result["heldout"], *result["subsets"].values()]:
            for item in stats["files"]:
                self.assertEqual(prepare_data.digest(self.root / "resumed" / item["path"]),
                                 item["sha256"])

    def test_changed_inputs_and_corrupt_committed_files_refuse_resume(self):
        self.convert("resumed", resume=True, budget_seconds=1e-12)
        (self.tokenizer / "tokenizer.json").write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, "inputs/policy changed"):
            self.convert("resumed", resume=True)
        (self.tokenizer / "tokenizer.json").write_text("{}")
        state = json.loads((self.root / "resumed.pending/CONVERSION_STATE.json").read_text())
        file = self.root / "resumed.pending" / state["manifest"]["subsets"]["one"]["files"][0]["path"]
        file.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "missing/corrupt"):
            self.convert("resumed", resume=True)

    def test_legacy_partial_and_unapproved_overwrite_refused(self):
        (self.root / "legacy.pending").mkdir()
        with self.assertRaisesRegex(ValueError, "No resumable state"):
            self.convert("legacy", resume=True)
        with self.assertRaises(FileExistsError):
            self.convert("legacy")

    def test_special_only_exclusion_preserves_indices_and_resume_counts(self):
        import pyarrow.parquet as pq

        self.rows = [{"input_ids": [128001, 1, 2], "indices": [(0, 1), (1, 3)]},
                     self.rows[0]]
        self.assertIsNone(self.convert("resumed", resume=True, budget_seconds=1e-12))
        path = self.root / "resumed.pending/CONVERSION_STATE.json"
        state = json.loads(path.read_text())
        state["binding"].pop("empty_document_policy")
        path.write_text(json.dumps(state))
        result = self.convert("resumed", resume=True)
        baseline = self.convert("baseline")
        for subset in self.subsets:
            stats = result["subsets"][subset]
            self.assertEqual(stats["excluded_special_only_documents"], 1)
            self.assertEqual(stats["tokens"], baseline["subsets"][subset]["tokens"])
            rows = [row for item in stats["files"]
                    for row in pq.read_table(
                        self.root / "resumed" / item["path"]).to_pylist()]
            self.assertEqual(next(row for row in rows if row["record"] == 0)["document"], 1)

    def test_empty_exclusion_does_not_hide_corrupt_boundaries_or_non_special_empty(self):
        tokenizer = Tokenizer()
        with self.assertRaisesRegex(ValueError, "boundaries"):
            list(prepare_data.documents(
                {"input_ids": [128001, 1], "indices": [(0, 1), (0, 2)]},
                tokenizer, allow_special_only=True))
        with patch.object(tokenizer, "decode", return_value=""):
            with self.assertRaisesRegex(ValueError, "Empty decoded"):
                list(prepare_data.documents(
                    {"input_ids": [1], "indices": [(0, 1)]},
                    tokenizer, allow_special_only=True))

    def test_empty_types_are_audited_and_resume_matches_full_conversion(self):
        class EmptyTokenizer(Tokenizer):
            def decode(self, ids, **kwargs):
                if ids == [128001, 3]:
                    return ""
                if ids == [4]:
                    return " \n\t"
                return super().decode(ids, **kwargs)

        with patch("transformers.AutoTokenizer.from_pretrained", return_value=EmptyTokenizer()):
            self.rows = [{"input_ids": [128001, 128001, 3, 4, 1, 2],
                          "indices": [(0, 1), (1, 3), (3, 4), (4, 6)]}, self.rows[0]]
            self.assertIsNone(self.convert("resumed", resume=True, budget_seconds=1e-12))
            state_path = self.root / "resumed.pending/CONVERSION_STATE.json"
            state = json.loads(state_path.read_text())
            state["binding"]["empty_document_policy"] = prepare_data.LEGACY_EMPTY_DOCUMENT_POLICY
            state_path.write_text(json.dumps(state))
            resumed = self.convert("resumed", resume=True)
            baseline = self.convert("baseline")
            for subset in self.subsets:
                stats = resumed["subsets"][subset]
                self.assertEqual(stats["excluded_empty_documents"],
                                 {"special_only": 1, "empty_decoded": 1, "whitespace_only": 1})
                self.assertEqual(stats["excluded_empty_documents"],
                                 baseline["subsets"][subset]["excluded_empty_documents"])
                self.assertEqual(stats["tokens"], baseline["subsets"][subset]["tokens"])

    def test_empty_callback_does_not_bypass_invalid_ids_or_trailing_gaps(self):
        handler = MagicMock()
        for row in [
                {"input_ids": [128256], "indices": [(0, 1)]},
                {"input_ids": [128001, 1], "indices": [(0, 1)]}]:
            with self.assertRaises(ValueError):
                list(prepare_data.documents(row, Tokenizer(), empty_handler=handler))

    def test_mid_record_failure_replays_without_duplicate_rows(self):
        values = [i for i in range(1, 1000)
                  if not is_heldout(document_key(f"token{i} token{i}"))][:70]
        ids = [i for i in values for unused in range(2)]
        self.rows = [self.rows[0], {
            "input_ids": ids, "indices": [(i, i + 2) for i in range(0, len(ids), 2)],
        }]
        self.convert("resumed", resume=True, budget_seconds=1e-12)

        class FailingTokenizer(Tokenizer):
            calls = 0

            def encode(self, text, **kwargs):
                self.calls += 1
                if self.calls == 65:
                    raise RuntimeError("simulated interruption after uncommitted parquet")
                return super().encode(text, **kwargs)

        with patch("transformers.AutoTokenizer.from_pretrained", return_value=FailingTokenizer()):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                self.convert("resumed", resume=True)
        state = json.loads((self.root / "resumed.pending/CONVERSION_STATE.json").read_text())
        self.assertEqual(state["manifest"]["subsets"]["one"]["records"], 1)
        resumed = self.convert("resumed", resume=True)
        baseline = self.convert("baseline")
        for subset in self.subsets:
            for field in ("records", "tokens", "documents"):
                self.assertEqual(resumed["subsets"][subset][field],
                                 baseline["subsets"][subset][field])
        self.assertEqual(resumed["heldout"]["documents"], baseline["heldout"]["documents"])


class ChainTests(unittest.TestCase):
    def test_capacity_launch_and_continuation_use_six_nodes_6h(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            process = MagicMock()
            process.wait.return_value = 124
            process.poll.return_value = 124
            with patch.object(chain_convert, "ROOT", root), \
                    patch.dict(os.environ, {"PBS_JOBID": "123", "PROLONG_CONVERT_QUEUE": "capacity"}), \
                    patch.object(chain_convert.subprocess, "Popen", return_value=process) as popen, \
                    patch.object(chain_convert.subprocess, "run",
                                 return_value=subprocess.CompletedProcess([], 0, "456.server\n")) as run:
                chain_convert.main()
                command = run.call_args.args[0]
                self.assertIn("capacity", command)
                self.assertIn("select=6", command)
                self.assertIn("walltime=06:00:00", command)
                launch = popen.call_args.args[0]
                self.assertEqual(launch[:5], ["mpiexec", "-n", "6", "-ppn", "1"])
                self.assertIn("mpi4py.futures", launch)
                self.assertEqual(launch[-2:], ["--mpi-workers", "5"])
                self.assertEqual(process.wait.call_args.kwargs["timeout"], 21000)
                self.assertEqual(launch[launch.index("--budget-seconds") + 1], "20400")

    def test_lock_handover_waits_then_acquires(self):
        lock = MagicMock()
        with patch.object(chain_convert.fcntl, "flock",
                          side_effect=[BlockingIOError(), None]) as flock, \
                patch.object(chain_convert.time, "sleep") as sleep:
            chain_convert.acquire_lock(lock)
            self.assertEqual(flock.call_count, 2)
            sleep.assert_called_once()

    def test_lock_wait_is_bounded(self):
        with patch.object(chain_convert.fcntl, "flock", side_effect=BlockingIOError()), \
                patch.object(chain_convert.time, "monotonic", side_effect=[0, 301]):
            with self.assertRaisesRegex(TimeoutError, "bounded handover"):
                chain_convert.acquire_lock(MagicMock())

    def test_success_and_checkpoint_continuation(self):
        for rc in (0, 124, 1):
            with self.subTest(rc=rc), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data = root / "data"
                (data / "prolong").mkdir(parents=True)
                stats = {"documents": 1, "tokens": {"2b": 2, "20b": 2}}
                (data / "prolong/manifest.json").write_text(json.dumps({
                    "complete": True, "subsets": {"one": stats}, "heldout": stats,
                }))
                process = MagicMock()
                process.wait.return_value = rc
                process.poll.return_value = rc
                with patch.object(chain_convert, "ROOT", root), \
                        patch.dict(os.environ, {"PBS_JOBID": "123"}), \
                        patch.object(chain_convert.subprocess, "Popen", return_value=process), \
                        patch.object(chain_convert.subprocess, "run",
                                     return_value=subprocess.CompletedProcess([], 0, "456.server\n")) as run:
                    if rc == 1:
                        with self.assertRaisesRegex(RuntimeError, "failed rc=1"):
                            chain_convert.main()
                    else:
                        self.assertEqual(chain_convert.main(), 0)
                    self.assertIn("depend=afterany:123", run.call_args_list[0].args[0])
                    self.assertEqual(run.call_count, 1 if rc == 124 else 2)
                    self.assertEqual((data / "PREPARED.json").exists(), rc == 0)
                    self.assertEqual((data / "CONVERSION_HALT").exists(), rc == 1)

    def test_lock_released_after_checkpoint_continuation(self):
        import fcntl

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            process = MagicMock()
            process.wait.return_value = 124
            process.poll.return_value = 124
            actual_flock = fcntl.flock
            with patch.object(chain_convert, "ROOT", root), \
                    patch.dict(os.environ, {"PBS_JOBID": "123"}), \
                    patch.object(chain_convert.fcntl, "flock", wraps=actual_flock) as flock, \
                    patch.object(chain_convert.subprocess, "Popen", return_value=process), \
                    patch.object(chain_convert.subprocess, "run",
                                 return_value=subprocess.CompletedProcess([], 0, "456.server\n")):
                chain_convert.main()
                self.assertEqual(flock.call_args.args[1], fcntl.LOCK_UN)


if __name__ == "__main__":
    unittest.main()
