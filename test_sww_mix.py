"""sww ProLong 64K+512K mix (2026-12-17): conversion rules, manifest validation, data path."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "runtime"))
sys.path.insert(0, str(HOME))

import prepare_sww_mix as mix  # noqa: E402
from prolong_data import SPLIT_POLICY, is_heldout, load_text, validate_data  # noqa: E402


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def heldout_text(prefix, want=True):
    """A deterministic text whose sha256 does (or does not) satisfy the 1% rule."""
    for i in range(100000):
        text = f"{prefix} {i}"
        if is_heldout(sha(text)) == want:
            return text
    raise AssertionError("no text found")


class FakeEncoding:
    def __init__(self, text):
        self.ids = text.split()


class FakeTokenizer:
    def encode_batch(self, texts, add_special_tokens):
        assert add_special_tokens is False
        return [FakeEncoding(t) for t in texts]


def write_parquet(path, rows, tulu=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = {
        "release": [r["release"] for r in rows], "subset": [r["subset"] for r in rows],
        "source_shard": ["proc00-64/shard.00000.mds"] * len(rows),
        "source_record": list(range(len(rows))),
        "token_start": [0] * len(rows), "token_end": [len(r["text"].split()) + 1 for r in rows],
        "recovered_indices": [False] * len(rows), "text": [r["text"] for r in rows],
    }
    if tulu:
        columns["messages"] = [r["messages"] for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns).replace_schema_metadata(
        {"prolong": json.dumps({"version": "conv", "revision": "rev", "rows": len(rows)})})
    pq.write_table(table, path)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.source, self.train, self.test = root / "src", root / "train", root / "test"
        self.old_text = heldout_text("old held-out document")
        self.old_spaced = "  ".join(self.old_text.split()) + "\n"  # same words, other whitespace
        mix._STATE.clear()
        mix._STATE.update(train=self.train, test=self.test, old={sha(self.old_text)},
                          stripped={mix.stripped_key(self.old_text)}, tokenizer=FakeTokenizer())

    def tearDown(self):
        mix._STATE.clear()
        self.tmp.cleanup()

    def convert(self, task, rows, tulu=False):
        write_parquet(self.source / mix.relpath(task), rows, tulu=tulu)
        with patch.object(mix, "SOURCE", self.source):
            return mix.process(task)

    def test_rules_empty_rows_and_outputs(self):
        import pyarrow.parquet as pq

        keep = heldout_text("training document", want=False)
        rule = heldout_text("rule document")
        task = ("64K", "arxiv", 3)
        rows = [dict(release="64K", subset="arxiv", text=t)
                for t in (keep, "   \n", rule, self.old_text, self.old_spaced)]
        result = self.convert(task, rows)
        self.assertEqual((result["rows"], result["empty_rows"]), (5, 1))
        self.assertEqual(result["train"]["documents"], 1)
        self.assertEqual(result["test"]["documents"], 3)
        self.assertEqual(result["test"]["reasons"]["stripped_only"], 1 - is_heldout(sha(self.old_spaced)))
        train = pq.read_table(self.train / mix.relpath(task)).to_pylist()
        self.assertEqual([(r["text"], r["document_id"], r["token_count"]) for r in train],
                         [(keep, sha(keep), len(keep.split()))])
        self.assertEqual(list(pq.read_table(self.train / mix.relpath(task)).column_names), list(mix.COLUMNS))
        test = pq.read_table(self.test / mix.relpath(task)).to_pylist()
        self.assertEqual({r["text"] for r in test}, {rule, self.old_text, self.old_spaced})
        self.assertTrue(all(r["heldout_rule"] or r["old_heldout"] or r["stripped_match"] for r in test))
        self.assertTrue(mix.receipt_path(self.train, task).is_file())
        # A finished file is skipped (receipt reused, outputs untouched).
        with patch.object(mix, "SOURCE", self.source / "missing"):
            self.assertEqual(mix.process(task), result)

    def test_tulu_is_rebuilt_from_messages(self):
        import pyarrow.parquet as pq

        messages = [{"role": "user", "content": "Question?", "partial": False},
                    {"role": "assistant", "content": "Answer.", "partial": False}]
        legacy = "user\n\nQuestion?assistant\n\nAnswer."
        self.assertEqual(mix.legacy_tulu(messages), legacy)
        if is_heldout(sha(legacy)):
            self.skipTest("fixture text happens to be held out")
        task = ("512K", "tuluv2", 0)
        rows = [dict(release="512K", subset="tuluv2", text="user\n\nQuestion?\nassistant\n\nAnswer.\n",
                     messages=messages),
                dict(release="512K", subset="tuluv2", text="", messages=[])]
        result = self.convert(task, rows, tulu=True)
        self.assertEqual((result["train"]["documents"], result["empty_rows"]), (1, 1))
        row = pq.read_table(self.train / mix.relpath(task)).to_pylist()[0]
        self.assertEqual((row["text"], row["document_id"]), (legacy, sha(legacy)))

    def test_whitespace_variant_of_a_test_row_moves_to_test(self):
        import pyarrow.parquet as pq

        test_row = heldout_text("new test document")
        variant = next(v for v in (test_row + "\n", test_row + "\n\n", " " + test_row)
                       if not is_heldout(sha(v)))
        keep = heldout_text("unrelated training document", want=False)
        a, b = ("64K", "arxiv", 0), ("512K", "arxiv", 0)
        receipts = {a: self.convert(a, [dict(release="64K", subset="arxiv", text=test_row)]),
                    b: self.convert(b, [dict(release="512K", subset="arxiv", text=t) for t in (variant, keep)])}
        self.assertEqual(receipts[b]["train"]["documents"], 2)  # the variant passed every rule
        with patch.object(mix, "SOURCE", self.source):
            exact, moved, ids = mix.close_whitespace_duplicates(self.train, self.test, receipts, 2)
        self.assertEqual((exact, moved), (0, 1))
        self.assertIn(sha(variant), ids)
        rel = mix.relpath(b)
        self.assertEqual(pq.read_table(self.train / rel).column("text").to_pylist(), [keep])
        moved_rows = pq.read_table(self.test / "_moved" / rel).to_pylist()
        self.assertEqual([(r["text"], r["stripped_match"]) for r in moved_rows], [(variant, True)])
        receipt = json.loads(mix.receipt_path(self.train, b).read_text())
        self.assertEqual((receipt["train"]["documents"], receipt["train"]["tokens"],
                          receipt["train"]["llama_tokens"]), (1, len(keep.split()), len(keep.split()) + 1))
        self.assertEqual(receipt["train"]["sha256"], mix.file_sha256(self.train / rel))
        self.assertEqual(receipt["moved_to_test"]["llama_tokens"], len(variant.split()) + 1)
        # Rerun (e.g. finalize retried): nothing left to move, files verified against receipts.
        again = {t: json.loads(mix.receipt_path(self.train, t).read_text()) for t in (a, b)}
        with patch.object(mix, "SOURCE", self.source):
            self.assertEqual(mix.close_whitespace_duplicates(self.train, self.test, again, 2)[:2], (0, 0))
        (self.train / rel).write_bytes((self.test / "_moved" / rel).read_bytes())  # tamper
        with patch.object(mix, "SOURCE", self.source), self.assertRaisesRegex(ValueError, "differs from its receipt"):
            mix.close_whitespace_duplicates(self.train, self.test, again, 2)

    def test_path_subset_mismatch_fails(self):
        with self.assertRaises(ValueError):
            self.convert(("64K", "arxiv", 0), [dict(release="512K", subset="arxiv", text="x y")])

    def test_dclm_is_not_a_task(self):
        names = {f"{r}/{s}" for r, s, _ in mix.tasks()}
        self.assertNotIn("64K/dclm-baseline", names)
        self.assertEqual(len(names), 22)
        self.assertEqual(len(mix.tasks()), 22 * 64)


def sww_manifest(train, test, tokenizer_sha="tok"):
    files = {}
    for name in ("64K/arxiv", "512K/arxiv"):
        path = train / name / "proc00-64.parquet"
        write_parquet(path, [dict(release=name.split("/")[0], subset="arxiv", text=f"{name} train text")])
        files[name] = {"documents": 1, "tokens": {"2b": 3, "20b": 3}, "files": [
            {"path": f"{name}/proc00-64.parquet", "sha256": mix.file_sha256(path)}]}
    held = test / "64K/arxiv/proc00-64.parquet"
    write_parquet(held, [dict(release="64K", subset="arxiv", text="held out text")])
    return {
        "kind": "sww_prolong_mix", "version": 1, "split": "train", "complete": True,
        "check_failures": [], "partition": SPLIT_POLICY,
        "policy": {"releases": {"64K": ["arxiv"], "512K": ["arxiv"]}, "excluded_subsets": ["64K/dclm-baseline"]},
        "target_tokenizer_sha256": {"2b": tokenizer_sha, "20b": tokenizer_sha},
        "heldout": {"root": str(test), "documents": 1, "tokens": {"2b": 3, "20b": 3},
                    "files": [{"path": "64K/arxiv/proc00-64.parquet", "sha256": mix.file_sha256(held)}]},
        "subsets": files,
    }


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.train, self.test = root / "train", root / "elsewhere/test"
        self.manifest = sww_manifest(self.train, self.test)
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        (self.train / "manifest.json").write_text(json.dumps(self.manifest))

    def test_valid_mix_and_tokenizer_check(self):
        self.assertEqual(validate_data(self.train, verify_hashes=True)["kind"], "sww_prolong_mix")
        model = Path(self.tmp.name) / "model"
        model.mkdir()
        (model / "tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            validate_data(self.train, model=model, size="2b")
        self.manifest["target_tokenizer_sha256"]["2b"] = mix.file_sha256(model / "tokenizer.json")
        self.save()
        validate_data(self.train, model=model, size="2b")

    def test_rejections(self):
        cases = [
            ("check_failures", ["512K_textbooks_tokens"]),
            ("complete", False),
            ("partition", {"version": 0}),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                saved = self.manifest[key]
                self.manifest[key] = value
                self.save()
                with self.assertRaises(ValueError):
                    validate_data(self.train)
                self.manifest[key] = saved
        self.manifest["policy"]["releases"]["64K"].append("dclm-baseline")
        self.save()
        with self.assertRaises(ValueError):  # subsets no longer match the policy
            validate_data(self.train)

    def test_missing_or_relative_test_set(self):
        self.manifest["heldout"]["root"] = "relative/test"
        self.save()
        with self.assertRaises(ValueError):
            validate_data(self.train)
        self.manifest["heldout"]["root"] = str(self.test)
        self.save()
        (self.test / "64K/arxiv/proc00-64.parquet").unlink()
        with self.assertRaises(FileNotFoundError):
            validate_data(self.train)

    def test_load_text_reads_training_files_only(self):
        with patch.dict(os.environ, {"AGPT_DATA_SEED": "811700880",
                                     "HF_DATASETS_CACHE": str(Path(self.tmp.name) / "cache")}):
            texts = sorted(load_text(self.train)["text"])
        self.assertEqual(texts, ["512K/arxiv train text", "64K/arxiv train text"])


class DataPathTests(unittest.TestCase):
    def test_plan_data_path_else_default(self):
        import prolong_serial as serial

        with tempfile.TemporaryDirectory() as name:
            experiment = Path(name)
            self.assertEqual(serial.prolong_data(experiment), serial.DATA)  # no plan.json
            (experiment / "plan.json").write_text(json.dumps({"dataset": "prolong"}))
            self.assertEqual(serial.prolong_data(experiment), serial.DATA)
            target = experiment / "data"
            target.mkdir()
            (experiment / "plan.json").write_text(json.dumps({"data_path": str(target)}))
            self.assertEqual(serial.prolong_data(experiment), target.resolve())
        self.assertEqual(serial.prolong_data(None), serial.DATA)


class PackedCacheGuardTests(unittest.TestCase):
    def test_packed_prolong_requires_matching_cache(self):
        import prolong_wave as wave

        with tempfile.TemporaryDirectory() as name:
            experiment = Path(name)
            data = experiment / "data"
            data.mkdir()
            (experiment / "plan.json").write_text(json.dumps({
                "dataset": "prolong", "data_path": str(data), "input_tokens_per_step": 4194304,
                "groups": [[2 * g, 2 * g + 1] for g in range(8)],
                "packed": {"queue": "prod", "nodes": 288, "walltime": "12:00:00", "slots": [0, 1]}}))
            with self.assertRaisesRegex(RuntimeError, "verified shared cache"):
                wave.run_packed(experiment)
            (experiment / "CACHE_READY.json").write_text(json.dumps({"rows": 1, "data": "/elsewhere"}))
            with self.assertRaisesRegex(RuntimeError, "was built for"):
                wave.run_packed(experiment)
            (experiment / "CACHE_READY.json").write_text(json.dumps({"rows": 1, "data": str(data.resolve())}))
            wave.require_cache(experiment)  # matching cache passes
            (experiment / "CACHE_READY.json").write_text(json.dumps({"rows": 1}))
            wave.require_cache(experiment)  # pre-2026-12-17 markers carry no data path


if __name__ == "__main__":
    unittest.main()
