"""Bounded, ordered MDS record decoding on MPI workers; coordinator owns output."""

import socket
from collections import deque

_CACHE = {}


def worker_identity():
    from mpi4py import MPI
    from mpi4py.futures import get_comm_workers

    return get_comm_workers().allgather((MPI.COMM_WORLD.Get_rank(), socket.gethostname()))


def decode_record(task):
    from streaming import LocalDataset
    from transformers import AutoTokenizer

    from prepare_data import boundary_issue, documents, handle_empty_document

    local, record, source_tokenizer, targets = task
    if local not in _CACHE:
        _CACHE[local] = LocalDataset(local=local)
    source_row = _CACHE[local][record]
    stats = {"excluded_special_only_documents": 0, "excluded_empty_documents": {
        "special_only": 0, "whitespace_only": 0, "empty_decoded": 0}}
    issue = boundary_issue(source_row)
    if issue is not None:
        stats["boundary_issue"] = issue
        return record, [], stats
    if source_tokenizer not in _CACHE:
        _CACHE[source_tokenizer] = AutoTokenizer.from_pretrained(
            source_tokenizer, local_files_only=True)
    tokenizer = _CACHE[source_tokenizer]
    target_tokenizers = {}
    for key, path in targets.items():
        if path not in _CACHE:
            _CACHE[path] = AutoTokenizer.from_pretrained(path, local_files_only=True)
        target_tokenizers[key] = _CACHE[path]

    def exclude(text, values, document):
        handle_empty_document(text, values, tokenizer, stats,
                              subset=local.rsplit("/", 1)[-1],
                              record=record, document=document)

    rows = []
    for document, text in enumerate(documents(
            source_row, tokenizer, empty_handler=exclude)):
        if not text.strip():
            continue
        counts = {key: len(target.encode(text, add_special_tokens=False))
                  for key, target in target_tokenizers.items()}
        if any(value <= 0 for value in counts.values()):
            raise ValueError(f"Empty aGPT-tokenized document: {local}:{record}:{document}")
        rows.append((document, text, counts))
    return record, rows, stats


def ordered_records(executor, tasks, window):
    """Bound memory/prefetch and propagate worker failures before committing a record."""
    if window < 1:
        raise ValueError("Positive prefetch window required")
    pending = deque()
    tasks = iter(tasks)
    try:
        for _ in range(window):
            task = next(tasks, None)
            if task is None:
                break
            pending.append(executor.submit(decode_record, task))
        while pending:
            yield pending.popleft().result()
            task = next(tasks, None)
            if task is not None:
                pending.append(executor.submit(decode_record, task))
    finally:
        for future in pending:
            future.cancel()
