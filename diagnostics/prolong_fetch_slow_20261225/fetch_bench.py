"""ProLong batch-fetch microbenchmark (2026-12-25, user: why are ProLong steps slow?).

Production evidence (torchtitan structured logs, global rank 0, fetching_batch per step):
  ProLong 2B 128K leg 9254638: 139-251 s fetch + ~106 s fwd_bwd; PG19 2B 128K: 4-10 s fetch.
  2-node debug 9254784 (20B 32K, 8 x 32K): fetch 9.2 s cold, 0.5 s warm (page cache).
Login-node probe (150 fresh rows each): all 8 columns 41-44 ms/row and 1.9 major
faults/row; text column only 26 ms/row and 0.9 faults/row; warm 0.11 ms/row.

The loader (prolong_data.load_text) is a map-style datasets.Dataset shuffled by an
index mapping, so iteration is one Dataset._getitem per row: a random read in the
247 GB memory-mapped Arrow cache on Lustre, serialized and holding the GIL. ProLong
rows average ~1.7K tokens (PG19 books ~70K), so a 128K sequence needs ~100 rows.

Each arm reads fresh rows (never read before) of one dp shard until it has
--seqs x (seq_len + 1) tokens, the per-rank fetch of one 2B 128K step, and records
read and tokenize time, major page faults and /proc/self/io. All arms keep the
production row order and text; arms P* only warm the page cache ahead of it.
"""

import argparse
import bisect
import ctypes
import json
import os
import resource
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARM_SPACING = 30_000  # rows between arm start offsets (an arm reads ~1-2K rows)
CHUNK = 4 << 20


def rank_info():
    rank = int(os.environ.get("PALS_RANKID", os.environ.get("PMI_RANK", "0")))
    return rank, int(os.environ.get("PALS_LOCAL_RANKID", "0"))


def proc_io():
    values = {}
    for line in Path("/proc/self/io").read_text().splitlines():
        key, value = line.split(":")
        values[key] = int(value)
    return values


def majflt():
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def barrier(directory, name, rank, nprocs, timeout=1800):
    path = Path(directory) / "barrier" / name
    path.mkdir(parents=True, exist_ok=True)
    (path / str(rank)).touch()
    deadline = time.time() + timeout
    while len(list(path.iterdir())) < nprocs:
        if time.time() > deadline:
            raise TimeoutError(f"barrier {name}")
        time.sleep(0.5)


class Prefetcher:
    """Fault in the text bytes of rows start.. ahead of the consumer, off the GIL.

    ctypes.memmove releases the GIL, so up to `threads` page faults on the
    memory-mapped Arrow files are in flight at once; the consumer's own
    Dataset._getitem then finds the pages in the page cache.
    """

    def __init__(self, shard, start, rows, threads, depth):
        import numpy as np

        self.rows = np.asarray(shard._indices.column(0).slice(start, rows).to_numpy())
        column = shard.data.column("text")
        self.chunks = column.chunks
        self.bounds = [0]
        for chunk in self.chunks:
            self.bounds.append(self.bounds[-1] + len(chunk))
        self.start, self.depth, self.next = start, depth, start
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(threads)

    def _buffer(self):
        buffer = getattr(self.local, "buffer", None)
        if buffer is None:
            buffer = self.local.buffer = ctypes.create_string_buffer(CHUNK)
        return buffer

    def touch(self, i):
        row = int(self.rows[i - self.start])
        k = bisect.bisect_right(self.bounds, row) - 1
        chunk = self.chunks[k]
        position = row - self.bounds[k] + chunk.offset
        _, offsets, data = chunk.buffers()
        buffer = self._buffer()
        width = 8 if str(chunk.type) == "large_string" else 4
        ctypes.memmove(buffer, offsets.address + width * position, 2 * width)
        begin, end = struct.unpack_from("<qq" if width == 8 else "<ii", buffer.raw[:2 * width])
        for offset in range(begin, end, CHUNK):
            ctypes.memmove(buffer, data.address + offset, min(CHUNK, end - offset))

    def ahead(self, i):
        limit = min(i + self.depth, self.start + len(self.rows) - 1)
        while self.next <= limit:
            self.pool.submit(self.touch, self.next)
            self.next += 1

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def consume(shard, tokenizer, start, need, prefetch=None):
    rows = chars = tokens = 0
    read = encode = 0.0
    io0, faults0, t0 = proc_io(), majflt(), time.perf_counter()
    i = start
    while tokens < need:
        if prefetch is not None:
            prefetch.ahead(i)
        a = time.perf_counter()
        text = shard[i]["text"]
        b = time.perf_counter()
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        c = time.perf_counter()
        read += b - a
        encode += c - b
        rows += 1
        chars += len(text)
        tokens += len(ids)
        i += 1
    total = time.perf_counter() - t0
    io1 = proc_io()
    return {"start": start, "rows": rows, "chars": chars, "tokens": tokens, "seconds": total,
            "read_s": read, "encode_s": encode, "majflt": majflt() - faults0,
            "read_bytes": io1["read_bytes"] - io0["read_bytes"], "rchar": io1["rchar"] - io0["rchar"],
            "ms_per_row": 1e3 * total / rows, "tokens_per_s": tokens / total}


def end_to_end(args, tokenizer, rank, start):
    """The production iterator itself (all columns, HuggingFaceTextDataset)."""
    from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataset

    t0 = time.perf_counter()
    dataset = HuggingFaceTextDataset(args.dataset, args.data, tokenizer, seq_len=args.seq_len,
                                     dp_rank=rank, dp_world_size=args.dp_world, infinite=True)
    built = time.perf_counter() - t0
    dataset._sample_idx = start
    faults0, t0 = majflt(), time.perf_counter()
    per_sequence = []
    iterator = iter(dataset)
    for _ in range(args.seqs):
        a = time.perf_counter()
        next(iterator)
        per_sequence.append(time.perf_counter() - a)
    total = time.perf_counter() - t0
    rows = dataset._sample_idx - start
    return {"start": start, "rows": rows, "tokens": args.seqs * (args.seq_len + 1),
            "seconds": total, "build_s": built, "majflt": majflt() - faults0,
            "per_sequence_s": per_sequence, "ms_per_row": 1e3 * total / max(rows, 1),
            "tokens_per_s": args.seqs * (args.seq_len + 1) / total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", choices=("prolong", "pg19"), required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--arms", required=True, help="comma list: S1,S,W,T,P16,P64,E or G")
    parser.add_argument("--nprocs", type=int, required=True)
    parser.add_argument("--dp-world", type=int, required=True)
    parser.add_argument("--seq-len", type=int, default=131072)
    parser.add_argument("--seqs", type=int, default=16)
    parser.add_argument("--base-offset", type=int, default=2_000_000)
    args = parser.parse_args()
    rank, local = rank_info()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / f"rank{rank:02d}.jsonl").open("a")

    def record(arm, **fields):
        fields.update(arm=arm, rank=rank, local=local, host=os.uname().nodename, time=time.time())
        log.write(json.dumps(fields) + "\n")
        log.flush()
        print(f"[rank {rank}] {arm}: " + json.dumps({k: v for k, v in fields.items()
                                                     if k not in ("per_sequence_s",)}), flush=True)

    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from datasets.distributed import split_dataset_by_node

    tokenizer = HuggingFaceTokenizer(tokenizer_path=args.tokenizer)
    t0 = time.perf_counter()
    if args.dataset == "prolong":
        from prolong_data import load_text

        dataset = load_text(args.data)
    else:
        from datasets import load_dataset
        from prolong_data import seed_from_environment

        # HuggingFaceTextDataset for seeded PG19: load map-style, shuffle(seed).
        dataset = load_dataset(args.data, split="train", streaming=False)
        dataset = dataset.shuffle(seed=seed_from_environment())
    full = split_dataset_by_node(dataset, rank, args.dp_world)
    text = split_dataset_by_node(dataset.select_columns(["text"]), rank, args.dp_world)
    record("load", seconds=time.perf_counter() - t0, shard_rows=len(full))
    need = args.seqs * (args.seq_len + 1)
    offsets = {}
    for n, arm in enumerate(args.arms.split(",")):
        start = args.base_offset + n * ARM_SPACING
        if start + ARM_SPACING > len(full):
            start = (n * ARM_SPACING) % max(len(full) - ARM_SPACING, 1)
        barrier(out, f"{n}-{arm}", rank, args.nprocs)
        if arm == "S1":
            if rank == 0:
                record(arm, **consume(full, tokenizer, start, need))
        elif arm in ("S", "G"):
            offsets["S"] = start
            record(arm, **consume(full, tokenizer, start, need))
        elif arm == "W":
            record(arm, **consume(full, tokenizer, offsets["S"], need))
        elif arm == "T":
            record(arm, **consume(text, tokenizer, start, need))
        elif arm.startswith("P"):
            threads = int(arm[1:])
            prefetch = Prefetcher(text, start, ARM_SPACING, threads, depth=16 * threads)
            try:
                record(arm, threads=threads, depth=prefetch.depth,
                       **consume(text, tokenizer, start, need, prefetch))
            finally:
                prefetch.close()
        elif arm == "E":
            record(arm, **end_to_end(args, tokenizer, rank, start))
        else:
            raise ValueError(arm)
    barrier(out, "done", rank, args.nprocs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
