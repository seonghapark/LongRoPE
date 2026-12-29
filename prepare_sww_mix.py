"""Build the sww ProLong 64K+512K training mix and its separate test set (2026-12-17).

Source: /flare/AuroraGPT/sww/Prolong_Datasets/text/{64K,512K}/<subset>/procNN-64.parquet
(one row = one Princeton `indices` span = one document; owned by another user, so
every file is read once into memory, hashed, and copied).

Decisions (user, 2026-12-17):
  * dclm-baseline (64K only) is excluded; 64K (10 subsets) + 512K (12 subsets) are
    concatenated as is, which gives ~50:50 by tokens.
  * Held-out: the old 201,161-document PPL set stays. A row leaves training (and goes
    to the test set) if (a) int(sha256(text), 16) % 100 == 0, (b) sha256(text) is an
    old held-out id, or (c) sha256 of the text with all whitespace removed matches an
    old held-out document. All rules apply to both releases.
  * Cross-release duplicates are kept.
  * tuluv2 text is rebuilt from `messages` in the old conversion's form:
    ''.join((role + '\n\n' if role else '') + content).

Outputs:
  TRAIN/<release>/<subset>/procNN-64.parquet   training rows (manifest.json last)
  TEST/<release>/<subset>/procNN-64.parquet    rows excluded from training
  TRAIN/_work/                                 per-file receipts, old held-out keys

Steps: keys -> convert (any number of nodes; resumable per file) -> finalize.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "runtime"))
from prolong_data import SPLIT_POLICY, file_sha256, is_heldout  # noqa: E402

SOURCE = Path("/flare/AuroraGPT/sww/Prolong_Datasets/text")
OLD = HOME / "experiments/prolong128k/data/prolong"
TRAIN = HOME / "experiments/data_prolong_swwmix_20261217"
TEST = Path("/flare/AuroraGPT/seonghapark/prolong_swwmix_test_20261217")
MODELS = {"2b": Path("/lus/flare/projects/datascience/seonghapark/agpt-2b-v2-256n-step-92859-safetensors"),
          "20b": Path("/lus/flare/projects/datascience/seonghapark/agpt-20b-v2-512n-step-4000-safetensors")}
RELEASES = {
    "64K": ("arxiv", "book-65536", "dolmawiki", "fineweb-2023-50", "fineweb-edu", "openwebmath",
            "stackexchange", "textbooks", "thestackv1_concat_by_repo-65536", "tuluv2"),
    "512K": ("arxiv", "book-524288", "book-65536", "dolmawiki", "fineweb-2023-50", "fineweb-edu",
             "openwebmath", "stackexchange", "textbooks", "thestackv1_concat_by_repo-524288",
             "thestackv1_concat_by_repo-65536", "tuluv2"),
}
EXCLUDED_SUBSETS = ("64K/dclm-baseline",)
FILES_PER_SUBSET = 64
KIND = "sww_prolong_mix"
VERSION = 1
TOKENIZE_CHARS = 32_000_000  # per encode_batch call, bounds Encoding memory
COLUMNS = ("text", "document_id", "release", "subset", "source_shard", "source_record",
           "token_start", "token_count")
# Old conversion (experiments/prolong128k/data/prolong) facts used as end-to-end checks.
OLD_TEXTBOOKS = {"documents": 464, "tokens": 217_943_157}
OLD_HELDOUT_DOCUMENTS = 201_161
POLICY = {
    "kind": KIND, "version": VERSION,
    "unit": "one sww row (one Princeton indices span) = one document; rows are never merged",
    "releases": {name: list(subsets) for name, subsets in RELEASES.items()},
    "excluded_subsets": list(EXCLUDED_SUBSETS),
    "mixing": "plain concatenation of both releases, one global shuffle at load (~50:50 by tokens)",
    "duplicates": "kept (sww: repeated content across releases is retained)",
    "tuluv2_text": "rebuilt from messages: ''.join((role + '\\n\\n' if role else '') + content)",
    "empty": "rows whose text is empty or whitespace-only are dropped",
    "heldout_exclusion": [
        "int(sha256(text), 16) % 100 == 0 (SPLIT_POLICY)",
        "sha256(text) in the old 201,161-document held-out set",
        "sha256(text without any whitespace) matches an old held-out document",
    ],
    "ppl_corpus": "unchanged: old held-out of experiments/prolong128k/data/prolong (201,161 docs)",
}


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stripped_key(text):
    return sha256_text("".join(text.split()))


def legacy_tulu(messages):
    return "".join(((m["role"] + "\n\n") if m["role"] else "") + m["content"] for m in messages or ())


def tasks():
    return [(release, subset, index) for release, subsets in RELEASES.items()
            for subset in subsets for index in range(FILES_PER_SUBSET)]


def relpath(task):
    release, subset, index = task
    return f"{release}/{subset}/proc{index:02d}-64.parquet"


def receipt_path(train, task):
    return train / "_work/files" / (relpath(task).replace("/", "__") + ".json")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


# ----------------------------------------------------------------------------- keys
def _old_keys(item):
    import pyarrow.parquet as pq

    table = pq.read_table(OLD / item["path"], columns=["document_id", "text"])
    out = []
    for key, text in zip(table.column("document_id").to_pylist(), table.column("text").to_pylist()):
        if sha256_text(text) != key or not is_heldout(key):
            raise ValueError(f"Bad old held-out row in {item['path']}")
        out.append((key, stripped_key(text)))
    return out


def build_keys(train, workers):
    import multiprocessing

    import pyarrow as pa
    import pyarrow.parquet as pq

    path = train / "_work/old_heldout_keys.parquet"
    if path.is_file():
        return path
    manifest = json.loads((OLD / "manifest.json").read_text())
    with multiprocessing.Pool(workers) as pool:
        pairs = [pair for chunk in pool.imap(_old_keys, manifest["heldout"]["files"], chunksize=8)
                 for pair in chunk]
    unique = dict(pairs)
    if len(unique) != OLD_HELDOUT_DOCUMENTS or len(unique) != manifest["heldout"]["documents"]:
        raise ValueError(f"Old held-out has {len(unique)} unique documents")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(pa.table({"document_id": list(unique), "stripped_id": list(unique.values())}),
                   temporary, compression="zstd")
    temporary.replace(path)
    print(f"[KEYS] {len(unique)} old held-out documents -> {path}", flush=True)
    return path


# -------------------------------------------------------------------------- convert
_STATE = {}


def _init_worker(train, test, threads):
    import pyarrow.parquet as pq

    os.environ["RAYON_NUM_THREADS"] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    from transformers import AutoTokenizer

    keys = pq.read_table(train / "_work/old_heldout_keys.parquet")
    _STATE.update(
        train=train, test=test,
        old=set(keys.column("document_id").to_pylist()),
        stripped=set(keys.column("stripped_id").to_pylist()),
        tokenizer=AutoTokenizer.from_pretrained(str(MODELS["2b"]), local_files_only=True).backend_tokenizer,
    )


def _token_counts(texts):
    tokenizer = _STATE["tokenizer"]
    counts, start = [], 0
    while start < len(texts):
        end, chars = start, 0
        while end < len(texts) and (end == start or chars + len(texts[end]) <= TOKENIZE_CHARS):
            chars += len(texts[end])
            end += 1
        counts.extend(len(e.ids) for e in tokenizer.encode_batch(texts[start:end], add_special_tokens=False))
        start = end
    if any(c <= 0 for c in counts):
        raise ValueError("Empty aGPT-tokenized document")
    return counts


def _write(path, columns, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp{os.getpid()}")
    pq.write_table(pa.table(columns, schema=schema), temporary, compression="zstd")
    temporary.replace(path)
    return file_sha256(path)


def process(task):
    import pyarrow as pa
    import pyarrow.parquet as pq

    started = time.monotonic()
    train, test = _STATE["train"], _STATE["test"]
    receipt = receipt_path(train, task)
    if receipt.is_file():
        return json.loads(receipt.read_text())
    release, subset, _ = task
    rel = relpath(task)
    source = SOURCE / rel
    stat = source.stat()
    data = source.read_bytes()  # hash exactly the bytes that are converted
    if len(data) != stat.st_size:
        raise ValueError(f"Short read: {source}")
    source_sha256 = hashlib.sha256(data).hexdigest()
    parquet = pq.ParquetFile(pa.BufferReader(data))
    footer = json.loads(parquet.metadata.metadata[b"prolong"])
    tulu = subset == "tuluv2"
    columns = ["text", "source_shard", "source_record", "token_start", "token_end", "recovered_indices",
               "release", "subset"] + (["messages"] if tulu else [])
    table = parquet.read(columns=columns)
    if set(table.column("release").to_pylist()) != {release} or set(table.column("subset").to_pylist()) != {subset}:
        raise ValueError(f"Release/subset columns disagree with the path: {source}")
    raw = table.column("text").to_pylist()
    messages = table.column("messages").to_pylist() if tulu else None
    shard = table.column("source_shard").to_pylist()
    record = table.column("source_record").to_pylist()
    start = table.column("token_start").to_pylist()
    end = table.column("token_end").to_pylist()
    recovered = table.column("recovered_indices").to_pylist()
    del table, parquet, data
    keep = {"train": [], "test": []}
    flags = []
    empty = tulu_without_messages = recovered_rows = 0
    for i, original in enumerate(raw):
        text = legacy_tulu(messages[i]) if tulu else original
        if not text or not text.strip():
            empty += 1
            if tulu and not messages[i] and original and original.strip():
                tulu_without_messages += 1
            continue
        key = sha256_text(text)
        rule, old, stripped = is_heldout(key), key in _STATE["old"], stripped_key(text) in _STATE["stripped"]
        recovered_rows += bool(recovered[i])
        if rule or old or stripped:
            keep["test"].append((i, text, key))
            flags.append((rule, old, stripped))
        else:
            keep["train"].append((i, text, key))
    result = {"task": list(task), "path": rel, "rows": len(raw), "empty_rows": empty,
              "tulu_rows_without_messages": tulu_without_messages, "recovered_rows": recovered_rows,
              "source": {"path": str(source), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                         "sha256": source_sha256, "footer": footer}}
    schema = pa.schema([("text", pa.string()), ("document_id", pa.string()), ("release", pa.string()),
                        ("subset", pa.string()), ("source_shard", pa.string()), ("source_record", pa.int32()),
                        ("token_start", pa.int32()), ("token_count", pa.int32())])
    for split, root in (("train", train), ("test", test)):
        rows = keep[split]
        stats = {"documents": len(rows), "tokens": 0, "llama_tokens": 0, "path": None, "sha256": None}
        if rows:
            counts = _token_counts([text for _, text, _ in rows])
            index = [i for i, _, _ in rows]
            cols = {"text": [t for _, t, _ in rows], "document_id": [k for _, _, k in rows],
                    "release": [release] * len(rows), "subset": [subset] * len(rows),
                    "source_shard": [shard[i] for i in index], "source_record": [record[i] for i in index],
                    "token_start": [start[i] for i in index], "token_count": counts}
            split_schema = schema
            if split == "test":
                cols.update(heldout_rule=[f[0] for f in flags], old_heldout=[f[1] for f in flags],
                            stripped_match=[f[2] for f in flags])
                split_schema = schema.append(pa.field("heldout_rule", pa.bool_())).append(
                    pa.field("old_heldout", pa.bool_())).append(pa.field("stripped_match", pa.bool_()))
                stats["reasons"] = {"heldout_rule": sum(f[0] for f in flags),
                                    "old_heldout": sum(f[1] for f in flags),
                                    "stripped_match": sum(f[2] for f in flags),
                                    "stripped_only": sum(f[2] and not f[0] and not f[1] for f in flags)}
            stats.update(tokens=sum(counts), llama_tokens=sum(end[i] - start[i] for i in index),
                         path=rel, sha256=_write(root / rel, cols, split_schema))
        result[split] = stats
    result["seconds"] = round(time.monotonic() - started, 1)
    atomic_json(receipt, result)
    return result


def convert(train, test, workers, threads, rank, world, budget):
    import multiprocessing

    if not (train / "_work/old_heldout_keys.parquet").is_file():
        raise FileNotFoundError("Run the 'keys' step first")
    deadline = time.monotonic() + budget if budget else None
    # Deal the full, fixed task list (largest files first, LPT-style) before skipping
    # finished files, so ranks never disagree about who owns a file.
    order = sorted(tasks(), key=lambda t: (-(SOURCE / relpath(t)).stat().st_size, t))
    mine = [t for t in order[rank::world] if not receipt_path(train, t).is_file()]
    print(f"[CONVERT] rank {rank}/{world}: {len(mine)} pending of {len(order[rank::world])} owned files, "
          f"{workers} workers x {threads} threads", flush=True)
    done = failed = 0
    with multiprocessing.get_context("fork").Pool(workers, _init_worker, (train, test, threads)) as pool:
        queue, pending = list(mine), []
        while queue or pending:
            while queue and len(pending) < 2 * workers and (deadline is None or time.monotonic() < deadline):
                task = queue.pop(0)
                pending.append((task, pool.apply_async(process, (task,))))
            if not pending:
                break
            still = []
            for task, result in pending:
                if result.ready():
                    try:
                        value = result.get()
                        done += 1
                        print(f"[DONE] {relpath(task)} train {value['train']['documents']} "
                              f"test {value['test']['documents']} {value['seconds']} s", flush=True)
                    except Exception as error:  # noqa: BLE001
                        failed += 1
                        print(f"[FAIL] {relpath(task)}: {type(error).__name__}: {error}", flush=True)
                else:
                    still.append((task, result))
            pending = still
            time.sleep(1)
    left = len(mine) - done - failed
    print(f"[CONVERT] rank {rank}: done {done}, failed {failed}, not started {left}", flush=True)
    return 1 if failed else (124 if left else 0)


# ------------------------------------------------------------------- train/test overlap
_SCAN = {}


def _test_keys(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["document_id", "text"])
    return table.column("document_id").to_pylist(), [stripped_key(t) for t in table.column("text").to_pylist()]


def _scan_train(rel):
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = (_SCAN["train"] / rel).read_bytes()
    table = pq.read_table(pa.BufferReader(data), columns=["document_id", "text"])
    exact, rows = 0, []
    for i, (key, text) in enumerate(zip(table.column("document_id").to_pylist(), table.column("text").to_pylist())):
        exact += key in _SCAN["ids"]
        if stripped_key(text) in _SCAN["stripped"]:
            rows.append(i)
    return rel, hashlib.sha256(data).hexdigest(), exact, rows


def test_files(test, receipts):
    files = [test / v["test"]["path"] for v in receipts.values() if v["test"]["path"]]
    return files + [test / v["moved_to_test"]["path"] for v in receipts.values() if v.get("moved_to_test")]


def close_whitespace_duplicates(train, test, receipts, workers):
    """Leave no training row whose text, exactly or up to whitespace, is also a test row.

    Exact duplicates cannot straddle the split (every rule is a function of the text),
    but a whitespace variant of a test row that is not an old held-out document can.
    Such training rows move to TEST/_moved/<file>, and the rewritten file is scanned
    again. Every training file is re-read and its sha256 checked against its receipt.
    Returns (exact_overlap, moved_rows, test_ids); exact_overlap must be 0.
    """
    import multiprocessing

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    context = multiprocessing.get_context("fork")
    ids, stripped = set(), set()
    with context.Pool(workers) as pool:
        for keys, skeys in pool.imap_unordered(_test_keys, test_files(test, receipts), chunksize=4):
            ids.update(keys)
            stripped.update(skeys)
    _SCAN.update(train=train, ids=ids, stripped=stripped)
    owner = {v["train"]["path"]: task for task, v in receipts.items() if v["train"]["path"]}
    with context.Pool(workers) as pool:
        scans = pool.map(_scan_train, list(owner), chunksize=2)
    exact = moved = 0
    for rel, digest, count, rows in scans:
        task = owner[rel]
        value = receipts[task]
        if digest != value["train"]["sha256"]:
            raise ValueError(f"Training file differs from its receipt: {train / rel}")
        exact += count
        if not rows:
            continue
        if value.get("moved_to_test"):
            raise ValueError(f"Whitespace duplicates left after an earlier move: {train / rel}")
        table = pq.read_table(train / rel)
        mask = pa.array([i in set(rows) for i in range(table.num_rows)])
        move, keep = table.filter(mask), table.filter(pc.invert(mask))
        if keep.num_rows == 0:
            raise ValueError(f"Every training row of {rel} duplicates a test row")
        source = (SOURCE / rel).read_bytes()
        if hashlib.sha256(source).hexdigest() != value["source"]["sha256"]:
            raise ValueError(f"Source changed since conversion: {SOURCE / rel}")
        spans = pq.read_table(pa.BufferReader(source), columns=["source_shard", "source_record", "token_start", "token_end"])
        end = {(a, b, c): d for a, b, c, d in zip(*(spans.column(n).to_pylist() for n in spans.column_names))}
        llama = sum(end[(a, b, c)] - c for a, b, c in zip(move.column("source_shard").to_pylist(),
                                                         move.column("source_record").to_pylist(),
                                                         move.column("token_start").to_pylist()))
        tokens = sum(move.column("token_count").to_pylist())
        flags = {"heldout_rule": pa.array([False] * move.num_rows), "old_heldout": pa.array([False] * move.num_rows),
                 "stripped_match": pa.array([True] * move.num_rows)}
        for name, column in flags.items():
            move = move.append_column(name, column)
        moved_rel = f"_moved/{rel}"
        moved_path = test / moved_rel
        moved_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = moved_path.with_name(moved_path.name + ".tmp")
        pq.write_table(move, temporary, compression="zstd")
        temporary.replace(moved_path)
        temporary = (train / rel).with_name(Path(rel).name + ".tmp")
        pq.write_table(keep, temporary, compression="zstd")
        value["moved_to_test"] = {"documents": move.num_rows, "tokens": tokens, "llama_tokens": llama,
                                  "path": moved_rel, "sha256": file_sha256(moved_path),
                                  "reason": "whitespace-free text equals a test row's"}
        value["train"].update(documents=value["train"]["documents"] - move.num_rows,
                              tokens=value["train"]["tokens"] - tokens,
                              llama_tokens=value["train"]["llama_tokens"] - llama,
                              sha256=file_sha256(temporary))
        temporary.replace(train / rel)
        atomic_json(receipt_path(train, task), value)
        ids.update(move.column("document_id").to_pylist())
        moved += move.num_rows
        _, digest, count, left = _scan_train(rel)  # re-check the rewritten file
        if digest != value["train"]["sha256"] or count or left:
            raise ValueError(f"Overlap remains after moving whitespace duplicates: {train / rel}")
        print(f"[MOVED] {move.num_rows} whitespace duplicates of test rows: {rel}", flush=True)
    return exact, moved, ids


# ------------------------------------------------------------------------- finalize
def finalize(train, test, workers=48):
    import pyarrow.parquet as pq

    receipts = {}
    for task in tasks():
        path = receipt_path(train, task)
        if not path.is_file():
            raise FileNotFoundError(f"Missing conversion receipt: {path}")
        receipts[task] = json.loads(path.read_text())
    exact_overlap, moved, test_ids = close_whitespace_duplicates(train, test, receipts, workers)
    footers = {release: {"revision": set(), "converter": set()} for release in RELEASES}
    subsets, heldout_files = {}, []
    test_totals = {"documents": 0, "tokens": 0, "llama_tokens": 0,
                   "reasons": {"heldout_rule": 0, "old_heldout": 0, "stripped_match": 0, "stripped_only": 0}}
    for task, value in receipts.items():
        release, subset, _ = task
        footer = value["source"]["footer"]
        footers[release]["revision"].add(footer.get("revision") or footer.get("hf_revision"))
        footers[release]["converter"].add(footer.get("converter_version") or footer.get("version"))
        name = f"{release}/{subset}"
        stats = subsets.setdefault(name, {"documents": 0, "tokens": {"2b": 0, "20b": 0}, "llama_tokens": 0,
                                          "source_rows": 0, "empty_rows": 0, "tulu_rows_without_messages": 0,
                                          "recovered_rows": 0, "heldout_documents": 0, "files": []})
        for key in ("empty_rows", "tulu_rows_without_messages", "recovered_rows"):
            stats[key] += value[key]
        stats["source_rows"] += value["rows"]
        stats["documents"] += value["train"]["documents"]
        stats["llama_tokens"] += value["train"]["llama_tokens"]
        stats["heldout_documents"] += value["test"]["documents"]
        for size in ("2b", "20b"):
            stats["tokens"][size] += value["train"]["tokens"]
        if value["train"]["path"]:
            stats["files"].append({"path": value["train"]["path"], "sha256": value["train"]["sha256"],
                                   "source": {k: value["source"][k] for k in ("path", "bytes", "sha256")}})
        if value["test"]["path"]:
            heldout_files.append({"path": value["test"]["path"], "sha256": value["test"]["sha256"]})
            for key in ("documents", "tokens", "llama_tokens"):
                test_totals[key] += value["test"][key]
            for key, count in value["test"]["reasons"].items():
                test_totals["reasons"][key] += count
        if value.get("moved_to_test"):
            extra = value["moved_to_test"]
            heldout_files.append({"path": extra["path"], "sha256": extra["sha256"]})
            stats["heldout_documents"] += extra["documents"]
            for key in ("documents", "tokens", "llama_tokens"):
                test_totals[key] += extra[key]
            test_totals["reasons"]["whitespace_duplicates_moved"] = (
                test_totals["reasons"].get("whitespace_duplicates_moved", 0) + extra["documents"])
    # Coverage of the old PPL set (test_ids: unique test documents incl. moved rows).
    old_ids = set(pq.read_table(train / "_work/old_heldout_keys.parquet", columns=["document_id"]).column(0).to_pylist())
    covered = len(old_ids & test_ids)
    # End-to-end check against the old conversion: identical text and tokenization.
    books = subsets["512K/textbooks"]
    checks = {
        "512K_textbooks_documents": [books["documents"], OLD_TEXTBOOKS["documents"]],
        "512K_textbooks_tokens": [books["tokens"]["2b"], OLD_TEXTBOOKS["tokens"]],
        "old_heldout_found_in_test": [covered, len(old_ids)],
        "train_test_exact_overlap": [exact_overlap, 0],
    }
    problems = [name for name, (got, want) in checks.items()
                if (got < 0.999 * want if name == "old_heldout_found_in_test" else got != want)]
    llama = {r: sum(s["llama_tokens"] for n, s in subsets.items() if n.startswith(r + "/")) for r in RELEASES}
    agpt = {r: sum(s["tokens"]["2b"] for n, s in subsets.items() if n.startswith(r + "/")) for r in RELEASES}
    tokenizer = {size: file_sha256(model / "tokenizer.json") for size, model in MODELS.items()}
    manifest = {
        "kind": KIND, "version": VERSION,
        "repo": "sww/Prolong_Datasets text: princeton-nlp/prolong-data-64K + prolong-data-512K",
        "source": str(SOURCE),
        "revision": {r: sorted(map(str, footers[r]["revision"])) for r in RELEASES},
        "sww_converter": {r: sorted(map(str, footers[r]["converter"])) for r in RELEASES},
        "split": "train", "complete": True, "partition": SPLIT_POLICY, "policy": POLICY,
        "target_tokenizer_sha256": tokenizer,
        "mixture": {"llama_tokens": llama, "agpt_tokens": agpt,
                    "llama_share_64K": round(llama["64K"] / sum(llama.values()), 5),
                    "agpt_share_64K": round(agpt["64K"] / sum(agpt.values()), 5)},
        "checks": checks, "check_failures": problems,
        "heldout": {"root": str(test), "documents": test_totals["documents"], "unique_documents": len(test_ids),
                    "tokens": {"2b": test_totals["tokens"], "20b": test_totals["tokens"]},
                    "llama_tokens": test_totals["llama_tokens"], "reasons": test_totals["reasons"],
                    "files": heldout_files},
        "subsets": subsets,
        "conversion": "sww text (tuluv2 rebuilt from messages); aGPT tokenization occurs at training load",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pbs_job": os.environ.get("PBS_JOBID"),
    }
    atomic_json(test / "manifest.json", {
        "kind": KIND + "_test", "version": VERSION, "training_manifest": str(train / "manifest.json"),
        "policy": POLICY, "partition": SPLIT_POLICY, "target_tokenizer_sha256": tokenizer,
        **{k: manifest["heldout"][k] for k in ("documents", "unique_documents", "tokens", "llama_tokens",
                                               "reasons", "files")},
        "old_ppl_documents_found": covered,
        "note": ("rows excluded from training; duplicates across releases are listed once per row. "
                 "No training row equals a test row, exactly or up to whitespace; whitespace variants "
                 "found after conversion are in _moved/ (stripped_match=True)"),
    })
    if problems:
        atomic_json(train / "_work/manifest.rejected.json", manifest)
        raise ValueError(f"Finalize checks failed: {problems}: {checks}")
    atomic_json(train / "manifest.json", manifest)
    print("[FINAL] " + json.dumps({"checks": checks, "mixture": manifest["mixture"],
                                   "train_documents": sum(s["documents"] for s in subsets.values()),
                                   "test_documents": test_totals["documents"],
                                   "test_unique": len(test_ids), "whitespace_duplicates_moved": moved}),
          flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("keys", "convert", "finalize", "one"))
    parser.add_argument("--train", type=Path, default=TRAIN)
    parser.add_argument("--test", type=Path, default=TEST)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=0)
    parser.add_argument("--task", nargs=3, metavar=("RELEASE", "SUBSET", "INDEX"), help="'one' step only")
    args = parser.parse_args()
    if args.step == "keys":
        build_keys(args.train, args.workers)
    elif args.step == "convert":
        rank = int(os.environ.get("PALS_RANKID", os.environ.get("PMI_RANK", "0")))
        sys.exit(convert(args.train, args.test, args.workers, args.threads, rank, args.world,
                         args.budget_seconds))
    elif args.step == "one":
        _init_worker(args.train, args.test, args.threads)
        release, subset, index = args.task
        print(json.dumps(process((release, subset, int(index))), indent=1)[:3000])
    else:
        finalize(args.train, args.test, args.workers)


if __name__ == "__main__":
    main()
