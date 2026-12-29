"""Convert local ProLong-512K MDS to document text; never reuse Llama-3 IDs as aGPT IDs."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from runtime.prolong_data import SPLIT_POLICY, document_key, is_heldout

HOME = Path(__file__).resolve().parent
REPO = "princeton-nlp/prolong-data-512K"
REVISION = "0bb2becdbb958cf29804da01ae615eb838170aa4"
SUBSETS = (
    "thestackv1_concat_by_repo-524288", "thestackv1_concat_by_repo-65536",
    "book-524288", "book-65536", "fineweb-edu", "fineweb-2023-50",
    "stackexchange", "dolmawiki", "tuluv2", "arxiv", "openwebmath", "textbooks",
)
LEGACY_EMPTY_DOCUMENT_POLICY = "exclude special-token-only documents; count and log coordinates"
EMPTY_DOCUMENT_POLICY = "exclude all decoded empty/whitespace documents; audit reason and coordinates"
BOUNDARY_POLICY = "exclude whole records with invalid document boundaries; audit without repair"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def handle_empty_document(text, values, tokenizer, stats, *, subset, record, document):
    if text.strip():
        raise ValueError("Empty-document handler received nonempty text")
    special_only = all(token in tokenizer.all_special_ids for token in values)
    reason = "special_only" if special_only else "whitespace_only" if text else "empty_decoded"
    counts = stats["excluded_empty_documents"]
    counts[reason] += 1
    if special_only:
        stats["excluded_special_only_documents"] += 1
    print(f"[EXCLUDE] {reason} document: subset={subset} record={record} "
          f"document={document} source_tokens={len(values)} decoded_chars={len(text)}", flush=True)


def boundary_issue(row):
    length = len(row["input_ids"])
    previous = 0
    for document, pair in enumerate(row["indices"]):
        if len(pair) != 2:
            return {"reason": "invalid pair shape", "document": document,
                    "source_tokens": length}
        start, end = map(int, pair)
        if start != previous or end <= start or end > length:
            return {"reason": "gapped/overlapping/invalid document boundaries",
                    "document": document, "previous_end": previous,
                    "start": start, "end": end, "source_tokens": length}
        previous = end
    if previous != length:
        return {"reason": "incomplete packed-record coverage", "final_end": previous,
                "source_tokens": length}
    return None


def audit_boundary_exclusion(stats, issue, *, subset, record):
    entry = {"record": record, **issue}
    stats["excluded_boundary_records"].append(entry)
    print("[EXCLUDE_BOUNDARY] " + json.dumps({"subset": subset, **entry}), flush=True)


def documents(row, tokenizer, *, allow_special_only=False, empty_handler=None):
    issue = boundary_issue(row)
    if issue is not None:
        raise ValueError(f"Invalid ProLong document boundaries: {json.dumps(issue)}")
    ids = row["input_ids"]
    vocabulary_size = len(tokenizer)
    for document, pair in enumerate(row["indices"]):
        start, end = map(int, pair)
        values = [int(token) for token in ids[start:end]]
        if any(token < 0 or token >= vocabulary_size for token in values):
            raise ValueError("ProLong token ID is outside the source tokenizer vocabulary")
        text = tokenizer.decode(values, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
        if not text.strip():
            if empty_handler is not None:
                empty_handler(text, values, document)
            elif not (allow_special_only and values
                      and all(token in tokenizer.all_special_ids for token in values)):
                raise ValueError("Empty decoded ProLong document")
        yield text


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def tokenizer_identity(path):
    return {p.name: digest(p) for p in sorted(Path(path).iterdir())
            if p.is_file() and (p.name.startswith("tokenizer") or
                                p.name == "special_tokens_map.json")}


def convert(source, source_tokenizer, models, output, max_records=None, dataset_factory=None,
            *, resume=False, budget_seconds=None, executor=None, workers=1):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if dataset_factory is None:
        from streaming import LocalDataset

        dataset_factory = LocalDataset
    output = output.resolve()
    output.relative_to(HOME)
    if max_records is not None and max_records < 1:
        raise ValueError("max_records must be positive")
    tokenizer = AutoTokenizer.from_pretrained(str(source_tokenizer), local_files_only=True)
    if (tokenizer.bos_token_id != 128000 or tokenizer.eos_token_id not in (128001, 128009)
            or len(tokenizer) != 128256):
        raise ValueError("Expected the ProLong/Llama-3 128256-token source tokenizer")
    started = time.monotonic()
    if budget_seconds is not None and budget_seconds <= 0:
        raise ValueError("budget_seconds must be positive")
    identities = {size: tokenizer_identity(model) for size, model in models.items()}
    unique_targets = {}
    target_keys = {}
    for size, model in models.items():
        key = json.dumps(identities[size], sort_keys=True)
        target_keys[size] = key
        if key not in unique_targets:
            unique_targets[key] = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    provenance = json.loads((source / "SOURCE.json").read_text())
    if (provenance["repo"] != REPO or provenance["revision"] != REVISION
            or provenance["metadata_only"] is not False):
        raise ValueError("A full pinned download_data.py snapshot is required")
    pending = output.with_name(output.name + ".pending")
    if output.exists() or (pending.exists() and not resume):
        raise FileExistsError(f"Refusing to overwrite conversion: {output} or {pending}")
    binding = {
        "version": 1, "source": str(source.resolve()), "provenance": provenance,
        "source_tokenizer": tokenizer_identity(source_tokenizer),
        "targets": identities, "max_records": max_records, "partition": SPLIT_POLICY,
        "indices": {subset: digest(source / subset / "index.json") for subset in SUBSETS},
        "empty_document_policy": EMPTY_DOCUMENT_POLICY,
        "boundary_policy": BOUNDARY_POLICY,
    }
    state_path = pending / "CONVERSION_STATE.json"
    if pending.exists() and not state_path.is_file():
        raise ValueError(f"No resumable state; preserve/archive legacy partial output: {pending}")
    pending.mkdir(parents=True, exist_ok=resume)
    manifest = {
        "repo": REPO, "revision": REVISION, "split": "train",
        "complete": max_records is None,
        "source_tokenizer_sha256": digest(source_tokenizer / "tokenizer.json"),
        "target_tokenizer_sha256": {size: digest(model / "tokenizer.json")
                                    for size, model in models.items()},
        "partition": SPLIT_POLICY,
        "heldout": {"documents": 0, "tokens": {size: 0 for size in models}, "files": []},
        "subsets": {}, "conversion": "decode each MDS indices slice, strip source special tokens; "
                                    "aGPT tokenization occurs at training load",
        "empty_document_policy": EMPTY_DOCUMENT_POLICY,
        "boundary_policy": BOUNDARY_POLICY,
    }
    heldout_directory = pending / "heldout"
    heldout_directory.mkdir(exist_ok=resume)
    heldout_batch = []
    heldout_seen = set()
    completed_subsets = []
    if state_path.exists():
        state = json.loads(state_path.read_text())
        old_binding = dict(state["binding"])
        if old_binding.get("empty_document_policy") in (None, LEGACY_EMPTY_DOCUMENT_POLICY):
            # Earlier policies could not commit a record containing other empty texts.
            old_binding["empty_document_policy"] = EMPTY_DOCUMENT_POLICY
            print("[MIGRATE] Legacy checkpoint: allow audited decoded-empty exclusion.",
                  flush=True)
        if "boundary_policy" not in old_binding:
            old_binding["boundary_policy"] = BOUNDARY_POLICY
            print("[MIGRATE] Strict-boundary checkpoint: audit and exclude malformed records.",
                  flush=True)
        if old_binding != binding:
            raise ValueError("Conversion inputs/policy changed; resume refused")
        manifest = state["manifest"]
        manifest["empty_document_policy"] = EMPTY_DOCUMENT_POLICY
        manifest["boundary_policy"] = BOUNDARY_POLICY
        for stats in manifest["subsets"].values():
            stats.setdefault("excluded_boundary_records", [])
            stats.setdefault("excluded_empty_documents", {
                "special_only": stats.get("excluded_special_only_documents", 0),
                "whitespace_only": 0, "empty_decoded": 0})
        completed_subsets = state["completed_subsets"]
        committed = {item["path"]: item for stats in
                     [manifest["heldout"], *manifest["subsets"].values()]
                     for item in stats["files"]}
        for name in committed:
            file = pending / name
            file.resolve().relative_to(pending.resolve())
            item = committed[name]
            if not file.is_file() or digest(file) != item["sha256"]:
                raise ValueError(f"Committed conversion file missing/corrupt: {file}")
        # Files written after the last atomic checkpoint must be replayed, not counted twice.
        for directory in [heldout_directory, *[pending / s for s in SUBSETS]]:
            if directory.exists():
                for file in directory.iterdir():
                    file.resolve().relative_to(pending.resolve())
                    if (file.name.endswith(".parquet") or file.name.endswith(".parquet.tmp")) \
                            and str(file.relative_to(pending)) not in committed:
                        file.unlink()
        for item in manifest["heldout"]["files"]:
            for batch in pq.ParquetFile(pending / item["path"]).iter_batches(
                    columns=["document_id"], batch_size=4096):
                heldout_seen.update(batch.column(0).to_pylist())
        if len(heldout_seen) != manifest["heldout"]["documents"]:
            raise ValueError("Held-out resume count mismatch")
        print(f"[RESUME] {sum(s['records'] for s in manifest['subsets'].values())} "
              "committed records", flush=True)

    def checkpoint():
        atomic_json(state_path, {"binding": binding, "manifest": manifest,
                                 "completed_subsets": completed_subsets})

    def write_parquet(path, rows):
        temporary = path.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
        temporary.replace(path)

    def flush_heldout():
        stats = manifest["heldout"]
        path = heldout_directory / f"test-{len(stats['files']):05d}.parquet"
        write_parquet(path, heldout_batch)
        stats["files"].append({"path": f"heldout/{path.name}", "sha256": digest(path)})
        heldout_batch.clear()

    for subset in SUBSETS:
        if subset in completed_subsets:
            continue
        local = source / subset
        index = local / "index.json"
        metadata = json.loads(index.read_text())
        for shard in metadata["shards"]:
            raw = local / shard["raw_data"]["basename"]
            if not raw.is_file() or raw.stat().st_size != shard["raw_data"]["bytes"]:
                raise ValueError(f"Missing/incomplete local MDS shard: {raw}")
        dataset = dataset_factory(local=str(local))
        directory = pending / subset
        directory.mkdir(exist_ok=resume)
        stats = manifest["subsets"].setdefault(subset, {
            "records": 0, "documents": 0, "tokens": {size: 0 for size in models},
            "index_sha256": digest(index), "files": []})
        stats.setdefault("excluded_special_only_documents", 0)
        stats.setdefault("excluded_boundary_records", [])
        stats.setdefault("excluded_empty_documents", {
            "special_only": stats["excluded_special_only_documents"],
            "whitespace_only": 0, "empty_decoded": 0})
        checkpoint()
        batch = []
        last_checkpoint = time.monotonic()

        def flush():
            path = directory / f"train-{len(stats['files']):05d}.parquet"
            write_parquet(path, batch)
            stats["files"].append({"path": f"{subset}/{path.name}", "sha256": digest(path)})
            batch.clear()

        count = len(dataset) if max_records is None else min(len(dataset), max_records)
        records = range(stats["records"], count)
        if executor is not None:
            from parallel_convert import ordered_records

            target_paths = {target_keys[size]: str(model) for size, model in models.items()}
            results = ordered_records(executor, (
                (str(local), record, str(source_tokenizer), target_paths)
                for record in records), window=workers * 2)
        else:
            results = ((record, None, None) for record in records)
        for record, decoded, excluded in results:
            def exclude_empty(text, values, document):
                handle_empty_document(text, values, tokenizer, stats,
                                      subset=subset, record=record, document=document)

            if decoded is None:
                source_row = dataset[record]
                issue = boundary_issue(source_row)
                if issue is not None:
                    audit_boundary_exclusion(stats, issue, subset=subset, record=record)
                    decoded = ()
                else:
                    decoded = ((document, text, None) for document, text in enumerate(documents(
                        source_row, tokenizer, empty_handler=exclude_empty)))
            else:
                if excluded.get("boundary_issue") is not None:
                    audit_boundary_exclusion(
                        stats, excluded["boundary_issue"], subset=subset, record=record)
                stats["excluded_special_only_documents"] += excluded["excluded_special_only_documents"]
                for reason, value in excluded["excluded_empty_documents"].items():
                    stats["excluded_empty_documents"][reason] += value
            for document, text, remote_counts in decoded:
                if not text.strip():
                    continue
                key = document_key(text)
                heldout = is_heldout(key)
                if heldout and key in heldout_seen:
                    continue
                unique_counts = remote_counts if remote_counts is not None else {
                    key: len(target.encode(text, add_special_tokens=False))
                    for key, target in unique_targets.items()}
                counts = {size: unique_counts[target_keys[size]] for size in models}
                if any(value <= 0 for value in counts.values()):
                    raise ValueError("Empty aGPT-tokenized document")
                row = {"text": text, "document_id": key, "subset": subset,
                       "record": record, "document": document}
                destination = manifest["heldout"] if heldout else stats
                destination["documents"] += 1
                for size, value in counts.items():
                    destination["tokens"][size] += value
                if heldout:
                    heldout_seen.add(key)
                    heldout_batch.append(row)
                    if len(heldout_batch) == 64:
                        flush_heldout()
                else:
                    batch.append(row)
                    if len(batch) == 64:
                        flush()
            stats["records"] += 1
            now = time.monotonic()
            expired = budget_seconds is not None and now - started >= budget_seconds
            if stats["records"] % 32 == 0 or now - last_checkpoint >= 120 or expired:
                if batch:
                    flush()
                if heldout_batch:
                    flush_heldout()
                checkpoint()
                last_checkpoint = now
                print(f"[CHECKPOINT] {subset}: {stats['records']}/{count} records; "
                      f"{stats['documents']} training documents", flush=True)
                if expired:
                    return None
        if batch:
            flush()
        if not stats["documents"]:
            raise ValueError(f"No documents in {subset}")
        if heldout_batch:
            flush_heldout()
        completed_subsets.append(subset)
        checkpoint()
    if heldout_batch:
        flush_heldout()
    if manifest["complete"] and not manifest["heldout"]["documents"]:
        raise ValueError("Full conversion has no held-out documents")
    atomic_json(pending / "manifest.json", manifest)
    pending.rename(output)
    print(f"Converted {'FULL' if manifest['complete'] else 'SMOKE ONLY'} corpus: {output}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local snapshot of all 12 MDS subsets")
    parser.add_argument("--source-tokenizer", type=Path, required=True, help="Local Llama-3 tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-records", type=int, help="Per subset; smoke-only and rejected for training")
    parser.add_argument("--resume", action="store_true", help="Resume atomic conversion checkpoints")
    parser.add_argument("--budget-seconds", type=float, help="Checkpoint and exit 124 after this time slice")
    parser.add_argument("--mpi-workers", type=int, default=0,
                        help="Use an already launched mpi4py.futures worker pool")
    args = parser.parse_args()
    import sys

    sys.path.insert(0, str(HOME / "runtime"))
    import post50

    models = {size: post50.source(HOME, (size, "independent", 131072))
              for size in ("2b", "20b")}
    if args.resume and args.output.exists():
        result = json.loads((args.output / "manifest.json").read_text())
    else:
        if args.mpi_workers:
            from mpi4py.futures import MPIPoolExecutor
            from parallel_convert import decode_record, ordered_records, worker_identity

            with MPIPoolExecutor(max_workers=args.mpi_workers) as executor:
                executor.bootup()
                identities = executor.starmap(worker_identity, [()] * args.mpi_workers,
                                             unordered=True)
                groups = list(identities)
                hosts = groups[0]
                import socket

                if (len(hosts) != args.mpi_workers
                        or len({host for _, host in hosts} | {socket.gethostname()})
                        != args.mpi_workers + 1):
                    raise RuntimeError(f"MPI ranks are not on distinct allocated nodes: {hosts}")
                print(f"[MPI] Verified coordinator + {len(hosts)} workers on distinct nodes: "
                      f"{hosts}", flush=True)
                target_paths = {}
                for size, model in models.items():
                    target_paths[json.dumps(tokenizer_identity(model), sort_keys=True)] = str(model)
                tasks = [
                    (str(args.source / subset), record, str(args.source_tokenizer), target_paths)
                    for record, subset in enumerate(
                        (SUBSETS * ((args.mpi_workers // len(SUBSETS)) + 1))[:args.mpi_workers])
                ]
                remote = list(ordered_records(executor, tasks, args.mpi_workers))
                for task, result in zip(tasks, remote):
                    if decode_record(task) != result:
                        raise RuntimeError(f"Parallel/serial decoding mismatch: {task[:2]}")
                atomic_json(args.output.parent / "PARALLEL_VALIDATED.json", {
                    "job": os.environ.get("PBS_JOBID"), "workers": hosts,
                    "records_compared": len(tasks), "source": str(args.source),
                    "validation": "exact ordered text, token counts, coordinates and empty counters",
                })
                print(f"[MPI VERIFIED] {len(tasks)} real records match serial conversion exactly.",
                      flush=True)
                result = convert(
                    args.source, args.source_tokenizer, models, args.output, args.max_records,
                    resume=args.resume, budget_seconds=args.budget_seconds,
                    executor=executor, workers=args.mpi_workers)
        else:
            result = convert(args.source, args.source_tokenizer, models, args.output, args.max_records,
                             resume=args.resume, budget_seconds=args.budget_seconds)
    if result is None:
        sys.exit(124)
    if args.resume:
        from runtime.prolong_data import validate_data

        counts = {}
        for size, model in models.items():
            manifest = validate_data(args.output, model, size, verify_hashes=True)
            counts[size] = {
                "training_tokens": sum(s["tokens"][size] for s in manifest["subsets"].values()),
                "training_documents": sum(s["documents"] for s in manifest["subsets"].values()),
                "heldout_tokens": manifest["heldout"]["tokens"][size],
                "heldout_documents": manifest["heldout"]["documents"],
            }
        print("[VERIFIED] Full train/held-out corpus for both aGPT tokenizers: "
              + json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
