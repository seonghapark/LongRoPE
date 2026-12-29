import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chain_download
import download_data


class DownloadTests(unittest.TestCase):
    def run_attempt(self, wait_result, completed_after):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/source").mkdir(parents=True)
            process = MagicMock()
            process.wait.side_effect = wait_result
            process.poll.return_value = 0
            submit_result = MagicMock(stdout="456.server\n")
            with patch.object(chain_download, "ROOT", root), \
                    patch.dict(os.environ, {"PBS_JOBID": "123"}), \
                    patch.object(chain_download, "completed",
                                 side_effect=[False, completed_after]), \
                    patch.object(chain_download, "verify_snapshot",
                                 return_value={"shards": 2560, "bytes": 100}), \
                    patch.object(chain_download.subprocess, "Popen", return_value=process), \
                    patch.object(chain_download.subprocess, "run",
                                 return_value=submit_result) as submit:
                if wait_result == [1]:
                    with self.assertRaisesRegex(RuntimeError, "failed rc=1"):
                        chain_download.main()
                    self.assertTrue((root / "data/DOWNLOAD_HALT").exists())
                else:
                    self.assertEqual(chain_download.main(), 0)
                commands = [call.args[0] for call in submit.call_args_list]
                self.assertIn("depend=afterany:123", commands[0])
                return commands, (root / "data/DOWNLOAD_DONE.json").exists()

    def test_success_cancels_successor(self):
        commands, done = self.run_attempt([0], True)
        self.assertEqual(commands[1], ["qdel", "456.server"])
        self.assertTrue(done)

    def test_time_slice_retains_successor(self):
        commands, done = self.run_attempt(
            [subprocess.TimeoutExpired("download", 3000), -15], False)
        self.assertEqual(len(commands), 1)
        self.assertFalse(done)

    def test_downloader_error_cancels_successor(self):
        commands, done = self.run_attempt([1], False)
        self.assertEqual(commands[1], ["qdel", "456.server"])
        self.assertFalse(done)

    def test_full_snapshot_requires_every_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "subset").mkdir()
            (root / "subset/index.json").write_text(json.dumps({
                "shards": [{"raw_data": {"basename": "one.mds", "bytes": 3}}],
            }))
            with patch.object(download_data, "SUBSETS", ("subset",)):
                with self.assertRaises(ValueError):
                    download_data.verify_snapshot(root)
                (root / "subset/one.mds").write_bytes(b"123")
                self.assertEqual(download_data.verify_snapshot(root), {"shards": 1, "bytes": 3})

    def test_progress_includes_partial_downloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.mds").write_bytes(b"123")
            (root / "two.incomplete").write_bytes(b"12")
            self.assertEqual(chain_download.progress(root), 5)

    def test_completed_download_never_submits_successor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            with patch.object(chain_download, "ROOT", root), \
                    patch.dict(os.environ, {"PBS_JOBID": "123"}), \
                    patch.object(chain_download, "completed", return_value=True), \
                    patch.object(chain_download, "verify_snapshot",
                                 return_value={"shards": 2560, "bytes": 100}), \
                    patch.object(chain_download.subprocess, "run") as submit:
                self.assertEqual(chain_download.main(), 0)
                submit.assert_not_called()
                self.assertTrue((root / "data/DOWNLOAD_DONE.json").is_file())

    def test_stalled_download_halts_before_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/source").mkdir(parents=True)
            (root / "data/DOWNLOAD_CHAIN.json").write_text(
                json.dumps({"bytes": 0, "stalled": 2}))
            with patch.object(chain_download, "ROOT", root), \
                    patch.dict(os.environ, {"PBS_JOBID": "123"}), \
                    patch.object(chain_download.subprocess, "run") as submit:
                with self.assertRaisesRegex(RuntimeError, "without download growth"):
                    chain_download.main()
                submit.assert_not_called()
                self.assertTrue((root / "data/DOWNLOAD_HALT").is_file())


if __name__ == "__main__":
    unittest.main()
