"""Apply the ProLong fast-fetch patch to a torchtitan text_datasets.py copy (2026-12-25).

Usage: python patch_fastfetch.py SRC DST   (DST is written only if every anchor matches once)
"""

import py_compile
import sys

IMPORT_OLD = "import os\nfrom typing import Annotated, Any, cast, Literal\n\nimport torch\n"
IMPORT_NEW = ("import bisect\nimport ctypes\nimport os\nimport queue\nimport threading\n"
              "from typing import Annotated, Any, cast, Literal\n\nimport pyarrow as pa\nimport torch\n")

LOADER_OLD = '''def _load_prolong_dataset(dataset_path: str):
    from prolong_data import load_text

    return load_text(dataset_path)
'''
LOADER_NEW = '''# ProLong fetch (2026-12-25, LongRoPE/diagnostics/prolong_fetch_slow_20261225): the
# shuffled map-style dataset reads one random row at a time from the memory-mapped
# 247 GB Arrow cache on Lustre (~40 ms cold, GIL held), ~100 rows per 128K sequence,
# so 2B 128K spent 139-251 s/step fetching. The trainer now keeps only "text" (all 8
# columns doubled the cold reads) and daemon threads fault the next rows' text into
# the page cache. Same rows in the same order. AGPT_PROLONG_FAST_FETCH=0 restores
# the old path.
PROLONG_PREFETCH_THREADS = 16
PROLONG_PREFETCH_ROWS = 4096  # ~2.5 steps of 2B 128K (~1,500 rows per step)
_PREFETCH_CHUNK = 1 << 20


def _prolong_fast_fetch() -> bool:
    value = os.environ.get("AGPT_PROLONG_FAST_FETCH", "1")
    if value not in ("0", "1"):
        raise ValueError("AGPT_PROLONG_FAST_FETCH must be 0 or 1")
    return value == "1"


def _load_prolong_dataset(dataset_path: str):
    from prolong_data import load_text

    dataset = load_text(dataset_path)
    return dataset.select_columns(["text"]) if _prolong_fast_fetch() else dataset
'''

CLASS_OLD = "class HuggingFaceTextDataset(IterableDataset, Stateful):\n"
CLASS_NEW = '''class _RowPrefetcher:
    """Fault the text bytes of upcoming rows into the page cache from daemon threads.

    ctypes.memmove releases the GIL, so the page faults of up to `threads` rows are
    in flight at once and the iterator's own row reads hit the page cache. Only a
    hint: the iterator still reads every row itself, so data and order are unchanged.
    """

    def __init__(self, data: Dataset, threads: int, depth: int) -> None:
        chunks = data.data.column("text").chunks
        if not all(pa.types.is_string(c.type) or pa.types.is_large_string(c.type)
                   for c in chunks):
            raise TypeError("prefetch needs a string 'text' column")
        self._indices = None if data._indices is None else data._indices.column(0)
        self._chunks = chunks
        self._bounds = [0]
        for chunk in chunks:
            self._bounds.append(self._bounds[-1] + len(chunk))
        self._rows = len(data)
        self._depth = depth
        self._next = 0
        self._closed = False
        self._warned = False
        self._threads = threads
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        for _ in range(threads):
            threading.Thread(target=self._work, name="prolong-prefetch", daemon=True).start()

    def advance(self, index: int) -> None:
        """Queue rows index .. index + depth - 1 that are not queued yet."""
        self._next = max(self._next, index)
        limit = min(index + self._depth, self._rows)
        while self._next < limit:
            self._queue.put(self._next)
            self._next += 1

    def close(self) -> None:
        self._closed = True
        for _ in range(self._threads):
            self._queue.put(None)

    def text_range(self, index: int) -> tuple[int, int]:
        """(address, length) of the text bytes of row `index` in the Arrow buffers."""
        row = index if self._indices is None else self._indices[index].as_py()
        k = bisect.bisect_right(self._bounds, row) - 1
        chunk = self._chunks[k]
        position = chunk.offset + row - self._bounds[k]
        _, offsets, data = chunk.buffers()
        pair = (ctypes.c_int64 * 2)() if pa.types.is_large_string(chunk.type) else (ctypes.c_int32 * 2)()
        width = ctypes.sizeof(pair) // 2
        if offsets is None or (position + 2) * width > offsets.size:
            raise IndexError(f"text offsets of row {row}")
        ctypes.memmove(pair, offsets.address + position * width, 2 * width)
        begin, end = pair
        if begin == end:
            return 0, 0
        if data is None or not 0 <= begin < end <= data.size:
            raise IndexError(f"text bytes of row {row}")
        return data.address + begin, end - begin

    def _work(self) -> None:
        scratch = ctypes.create_string_buffer(_PREFETCH_CHUNK)
        while True:
            index = self._queue.get()
            if index is None:
                return
            if self._closed:
                continue
            try:
                address, length = self.text_range(index)
                for offset in range(0, length, _PREFETCH_CHUNK):
                    ctypes.memmove(scratch, address + offset, min(_PREFETCH_CHUNK, length - offset))
            except Exception as error:
                if not self._warned:
                    self._warned = True
                    logger.warning(f"ProLong prefetch skipped row {index}: {error!r}")


class HuggingFaceTextDataset(IterableDataset, Stateful):
'''

INIT_OLD = '''        self._positions_buffer: list[int] = []

    def _get_data_iter(self):
'''
INIT_NEW = '''        self._positions_buffer: list[int] = []
        self._prefetch: _RowPrefetcher | None = None

    def _start_prefetch(self) -> "_RowPrefetcher | None":
        if self._prefetch is not None:
            self._prefetch.close()
            self._prefetch = None
        if (self.dataset_name == "prolong" and isinstance(self._data, Dataset)
                and _prolong_fast_fetch()):
            try:
                self._prefetch = _RowPrefetcher(
                    self._data, PROLONG_PREFETCH_THREADS, PROLONG_PREFETCH_ROWS)
            except TypeError as error:
                logger.warning(f"ProLong prefetch disabled: {error}")
        return self._prefetch

    def _get_data_iter(self):
'''

ITER_OLD = '''        while True:
            for sample in self._get_data_iter():
                # Use the dataset-specific text processor
                sample_text = self._text_processor(sample)
                sample_tokens = self._tokenizer.encode(
                    sample_text, add_bos=True, add_eos=True
                )

                self._inputs_buffer.extend(sample_tokens)
                # Per-document positions reset'''
ITER_NEW = '''        while True:
            prefetch = self._start_prefetch()
            if prefetch is not None:
                prefetch.advance(self._sample_idx)
            for sample in self._get_data_iter():
                if prefetch is not None:
                    prefetch.advance(self._sample_idx + 1)
                # Use the dataset-specific text processor
                sample_text = self._text_processor(sample)
                sample_tokens = self._tokenizer.encode(
                    sample_text, add_bos=True, add_eos=True
                )

                self._inputs_buffer.extend(sample_tokens)
                # Per-document positions reset'''


def main(source, target):
    text = open(source).read()
    for old, new in ((IMPORT_OLD, IMPORT_NEW), (LOADER_OLD, LOADER_NEW), (CLASS_OLD, CLASS_NEW),
                     (INIT_OLD, INIT_NEW), (ITER_OLD, ITER_NEW)):
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"anchor found {count} times in {source}:\n{old[:120]}")
        text = text.replace(old, new)
    open(target, "w").write(text)
    py_compile.compile(target, doraise=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
