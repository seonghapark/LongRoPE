# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
import bisect
import ctypes
import os
import queue
import threading
from typing import Annotated, Any, cast, Literal

import pyarrow as pa
import torch
import tyro
from datasets import Dataset, load_dataset
from datasets.distributed import split_dataset_by_node
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset

from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.hf_datasets import DatasetConfig
from torchtitan.hf_datasets.interleaved import InterleavedDataset
from torchtitan.tools.logging import logger


def _load_c4_dataset(dataset_path: str, split: str):
    """Load C4 dataset with default configuration."""
    return load_dataset(dataset_path, name="en", split=split, streaming=True)


def _process_c4_text(sample: dict[str, Any]) -> str:
    """Process C4 dataset sample text."""
    return sample["text"]


def _load_pg19_dataset(dataset_path: str, split: str = "train"):
    streaming = "AGPT_DATA_SEED" not in os.environ
    try:
        return load_dataset(dataset_path, split=split, streaming=streaming)
    except RuntimeError:
        return load_dataset(
            dataset_path,
            revision="refs/convert/parquet",
            split=split,
            streaming=streaming,
        )


# ProLong fetch (2026-12-25, LongRoPE/diagnostics/prolong_fetch_slow_20261225): the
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


def _load_pg19_multinews(dataset_path: str, split: str = "train"):
    """Interleave PG19 (books) and MultiNews (news) streams.

    ``dataset_path`` may override as "pg19_id+multinews_id"; defaults to the
    canonical repos.
    """
    from datasets import interleave_datasets

    def _load_streaming(repo_id: str):
        try:
            return load_dataset(repo_id, split=split, streaming=True)
        except RuntimeError:
            # Script-based repo (datasets>=4 refuses); use HF's auto-generated
            # parquet conversion branch instead.
            return load_dataset(
                repo_id,
                revision="refs/convert/parquet",
                split=split,
                streaming=True,
            )

    pg19_id, _, multinews_id = (dataset_path or "").partition("+")
    pg19_id = pg19_id or "emozilla/pg19"
    multinews_id = multinews_id or "alexfabbri/multi_news"
    pg19 = _load_pg19_dataset(pg19_id, split)
    multinews = _load_streaming(multinews_id)
    return interleave_datasets(
        [pg19, multinews], stopping_strategy="all_exhausted"
    )


def _process_pg19_multinews_text(sample: dict[str, Any]) -> str:
    """PG19 has 'text'; MultiNews has 'document'/'summary'."""
    text = sample.get("text")
    if isinstance(text, str) and text.strip():
        return text
    parts = [sample.get("document"), sample.get("summary")]
    return "\n\n".join(p for p in parts if isinstance(p, str) and p.strip())


# Add your dataset here - more information at docs/datasets.md
DATASETS = {
    "prolong": DatasetConfig(
        path="PROLONG_PATH_REQUIRED",
        loader=_load_prolong_dataset,
        sample_processor=_process_c4_text,
    ),
    "c4": DatasetConfig(
        path="allenai/c4",
        loader=partial(_load_c4_dataset, split="train"),
        sample_processor=_process_c4_text,
    ),
    "c4_test": DatasetConfig(
        path="tests/assets/c4_test",
        loader=lambda path: load_dataset(path, split="train"),
        sample_processor=_process_c4_text,
    ),
    "c4_validation": DatasetConfig(
        path="allenai/c4",
        loader=partial(_load_c4_dataset, split="validation"),
        sample_processor=_process_c4_text,
    ),
    "pg19": DatasetConfig(
        path="emozilla/pg19",
        loader=partial(_load_pg19_dataset, split="train"),
        sample_processor=_process_c4_text,
    ),
    "pg19_multinews": DatasetConfig(
        path="emozilla/pg19+alexfabbri/multi_news",
        loader=partial(_load_pg19_multinews, split="train"),
        sample_processor=_process_pg19_multinews_text,
    ),
}


def _validate_dataset(
    dataset_name: str, dataset_path: str | None = None
) -> tuple[str, Callable, Callable]:
    """Validate dataset name and path."""
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Dataset {dataset_name} is not supported. "
            f"Supported datasets are: {list(DATASETS.keys())}"
        )

    config = DATASETS[dataset_name]
    path = dataset_path or config.path
    logger.info(f"Preparing {dataset_name} dataset from {path}")
    return path, config.loader, config.sample_processor


class _RowPrefetcher:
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
    def __init__(
        self,
        dataset_name: str,
        dataset_path: str | None,
        tokenizer: BaseTokenizer,
        seq_len: int = 2048,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        infinite: bool = False,
    ) -> None:
        # Force lowercase for consistent comparison
        dataset_name = dataset_name.lower()

        path, dataset_loader, text_processor = _validate_dataset(
            dataset_name, dataset_path
        )
        ds = dataset_loader(path)

        self.dataset_name = dataset_name
        self._shuffle_seed = 42
        self._seeded_pg19 = dataset_name == "pg19" and "AGPT_DATA_SEED" in os.environ
        if dataset_name == "prolong" or self._seeded_pg19:
            from prolong_data import seed_from_environment

            self._shuffle_seed = seed_from_environment()
        if self._seeded_pg19:
            if not isinstance(ds, Dataset):
                raise ValueError("Seeded PG19 requires map-style data for exact shuffle resume")
            ds = ds.shuffle(seed=self._shuffle_seed)
        # Keep an unshuffled reference so map-style datasets can be re-shuffled
        # deterministically on re-loop and on checkpoint resume.
        self._original_data = split_dataset_by_node(ds, dp_rank, dp_world_size)
        self._data = self._original_data
        self._tokenizer = tokenizer
        self.seq_len = seq_len
        self.infinite = infinite
        self._text_processor = text_processor

        # Variables for checkpointing
        self._sample_idx = 0
        self._epoch: int = 0
        self._inputs_buffer: list[int] = []
        self._positions_buffer: list[int] = []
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
        # For map-style datasets, resume by skipping to the correct index
        # For iterable-style datasets, the underlying iterator already points to the correct index
        if isinstance(self._data, Dataset):
            if self._sample_idx == len(self._data):
                return iter([])
            else:
                return iter(self._data.skip(self._sample_idx))

        return iter(self._data)

    def _normalize_positions(self, positions: list[int]) -> list[int]:
        offset = positions[0]
        if offset > 0:
            for i, p in enumerate(positions):
                if p == 0:
                    break
                positions[i] = p - offset
        return positions

    def __iter__(self):
        max_buffer_token_len = 1 + self.seq_len

        while True:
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
                # Per-document positions reset at document boundaries,
                # matching inference frameworks (e.g. vLLM) that start
                # positions at 0 per request.  Positions wrap at seq_len
                # to stay within the RoPE cache, effectively chunking
                # long documents into seq_len-sized segments.
                # TODO: make overflow policy configurable (chunk / truncate / drop).
                self._positions_buffer.extend(range(len(sample_tokens)))
                self._sample_idx += 1

                while len(self._inputs_buffer) >= max_buffer_token_len:
                    x = torch.LongTensor(self._inputs_buffer[:max_buffer_token_len])
                    pos = torch.LongTensor(
                        self._normalize_positions(
                            self._positions_buffer[:max_buffer_token_len]
                        )
                    )
                    # update buffers to the remaining tokens
                    self._inputs_buffer = self._inputs_buffer[max_buffer_token_len:]
                    self._positions_buffer = self._positions_buffer[
                        max_buffer_token_len:
                    ]

                    input = x[:-1]
                    label = x[1:]
                    positions = pos[:-1]
                    yield {"input": input, "positions": positions}, label

            if not self.infinite:
                logger.warning(f"Dataset {self.dataset_name} has run out of data")
                break
            self.reloop()

    def reloop(self) -> None:
        """Advance to the next epoch in place: reset the read position and
        reshuffle.
        """
        self._sample_idx = 0
        self._epoch += 1
        if isinstance(self._data, Dataset):
            self._data = cast(
                Dataset, self._original_data.shuffle(
                    seed=self._shuffle_seed + self._epoch)
            )
        elif hasattr(self._data, "set_epoch") and hasattr(self._data, "epoch"):
            self._data.set_epoch(self._data.epoch + 1)
        logger.warning(
            f"Dataset {self.dataset_name} is being re-looped (epoch {self._epoch})"
        )

    def load_state_dict(self, state_dict):
        if self.dataset_name == "prolong" and state_dict.get("shuffle_seed") != self._shuffle_seed:
            raise ValueError("ProLong checkpoint sampling seed differs from this stage")
        if self.dataset_name == "pg19" and state_dict.get("shuffle_seed") != (
                self._shuffle_seed if self._seeded_pg19 else None):
            raise ValueError("PG19 checkpoint sampling seed differs from this stage")
        self._inputs_buffer = state_dict["inputs_buffer"]
        if "positions_buffer" not in state_dict:
            logger.warning(
                "Checkpoint missing 'positions_buffer'. Falling back to empty buffer. "
                "RoPE positions may be incorrect with block_causal attention."
            )
        self._positions_buffer = state_dict.get("positions_buffer", [])
        # Older checkpoints predate per-epoch shuffle on re-loop; default to 0
        # so resuming those runs stays numerically identical (epoch 0 is never
        # shuffled).
        self._epoch = state_dict.get("epoch", 0)

        if isinstance(self._data, Dataset):
            self._sample_idx = state_dict["sample_idx"]
            # Replay the same per-epoch shuffle so _data matches the order
            # observed at checkpoint time. Epoch 0 stays unshuffled, which
            # preserves bit-identical resume for single-epoch training runs.
            if self._epoch > 0:
                self._data = cast(
                    Dataset, self._original_data.shuffle(
                        seed=self._shuffle_seed + self._epoch)
                )
        else:
            assert "data" in state_dict
            data_state = state_dict["data"]
            # HuggingFace IterableDataset sync epoch
            saved_epoch = data_state.get("epoch", 0)
            self._data.set_epoch(saved_epoch)
            self._data.load_state_dict(data_state)

    def state_dict(self):
        _state_dict: dict[str, Any] = {
            "inputs_buffer": self._inputs_buffer,
            "positions_buffer": self._positions_buffer,
        }
        if self.dataset_name == "prolong" or self._seeded_pg19:
            _state_dict["shuffle_seed"] = self._shuffle_seed

        if isinstance(self._data, Dataset):
            _state_dict["sample_idx"] = self._sample_idx
            _state_dict["epoch"] = self._epoch
        else:
            # Save the iterable dataset's state to later efficiently resume from it
            # https://huggingface.co/docs/datasets/v3.5.0/en/stream#save-a-dataset-checkpoint-and-resume-iteration
            _state_dict["data"] = self._data.state_dict()

        return _state_dict


class HuggingFaceTextDataLoader(ParallelAwareDataloader):
    """Configurable text dataloader that wraps HuggingFaceTextDataset.

    This dataloader can be used for both training and validation by
    configuring the appropriate dataset, seq_len, batch_size, etc.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        dataset: str = "c4_test"
        """Dataset to use"""

        infinite: bool = True
        """Whether to loop the dataset infinitely"""

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        seq_len: int,
        local_batch_size: int,
        snapshot_every_n_steps: int | None = 1,
        **kwargs,
    ):
        hf_ds = HuggingFaceTextDataset(
            dataset_name=config.dataset,
            dataset_path=config.dataset_path,
            tokenizer=tokenizer,
            seq_len=seq_len,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite,
        )

        dataloader_kwargs = {
            "num_workers": config.num_workers,
            "persistent_workers": config.persistent_workers,
            "pin_memory": config.pin_memory,
            "prefetch_factor": config.prefetch_factor,
            "snapshot_every_n_steps": snapshot_every_n_steps,
            "batch_size": local_batch_size,
        }

        super().__init__(
            hf_ds,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            **dataloader_kwargs,
        )


@dataclass(kw_only=True, slots=True)
class HFDataSource(HuggingFaceTextDataLoader.Config):
    """Represent one dataset source and its sampling weight"""

    weight: float = 1
    """Data Source sampling weight"""


class InterleavedHuggingFaceTextDataLoader(ParallelAwareDataloader):
    """Configurable text dataloader that wraps multiple HuggingFaceTextDataset."""

    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        sources: list[HFDataSource] = field(default_factory=lambda: [HFDataSource()])
        """List of datasources to interleave"""

        seed: int = 42
        """Interleaving seed"""

        stopping_strategy: Literal[
            "on_first_exhausted", "all_exhausted"
        ] = "on_first_exhausted"
        """When to stop iteration: 'on_first_exhausted' or 'all_exhausted'"""

        def __post_init__(self) -> None:
            if not self.sources:
                raise ValueError("At least one source should be defined.")
            infinite_values = [source.infinite for source in self.sources]
            if len(set(infinite_values)) > 1:
                raise ValueError(
                    f"All data sources must have the same 'infinite' setting, "
                    f"got: {[(s.dataset, s.infinite) for s in self.sources]}"
                )

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        seq_len: int,
        local_batch_size: int,
        snapshot_every_n_steps: int | None = 1,
        **kwargs,
    ):
        # output from each source is already packed
        # making interleaved weights a token mixture ratio
        ds = InterleavedDataset(
            datasets=[
                HuggingFaceTextDataset(
                    dataset_name=source.dataset,
                    dataset_path=source.dataset_path,
                    tokenizer=tokenizer,
                    seq_len=seq_len,
                    dp_rank=dp_rank,
                    dp_world_size=dp_world_size,
                    infinite=source.infinite,
                )
                for source in config.sources
            ],
            weights=[source.weight for source in config.sources],
            seed=config.seed,
            stopping_strategy=config.stopping_strategy,
        )

        dataloader_kwargs = {
            "num_workers": config.num_workers,
            "persistent_workers": config.persistent_workers,
            "pin_memory": config.pin_memory,
            "prefetch_factor": config.prefetch_factor,
            "snapshot_every_n_steps": snapshot_every_n_steps,
            "batch_size": local_batch_size,
        }

        super().__init__(
            ds,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            **dataloader_kwargs,
        )


class ChatDataset(IterableDataset, Stateful):
    """Dataset for single-turn chat/instruction-tuning.

    Tokenizes [user, assistant] message pairs, masks prompt tokens with
    IGNORE_INDEX in labels, and uses greedy sequence packing with
    per-document positions. Implements Stateful for checkpointing.
    """

    def __init__(
        self,
        dataset: Dataset,
        tokenizer: BaseTokenizer,
        sample_processor: Callable,
        seq_len: int = 2048,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        infinite: bool = False,
    ) -> None:
        if tokenizer.eos_id is None:
            raise ValueError(
                "Tokenizer does not have an eos_id set. "
                "ChatDataset requires a tokenizer with a valid EOS token."
            )

        # Shuffle the initial data to promote an even distribution across nodes. For map-style
        # datasets, split_dataset_by_node assigns contiguous data chunks to consecutive nodes, which
        # can lead to token imbalances, causing some nodes' epoch_idx to run ahead of others.
        self._original_data = split_dataset_by_node(
            cast(Dataset, dataset.shuffle(seed=42)), dp_rank, dp_world_size
        )
        self._data = self._original_data
        self._tokenizer = tokenizer
        self._eos_id = tokenizer.eos_id
        self.seq_len = seq_len
        self.infinite = infinite
        self._sample_processor = sample_processor

        self._dataset_id = f"{dataset.info.dataset_name}/{dataset.split}"

        # Variables for checkpointing
        self._sample_idx = 0
        self._epoch: int = 0
        self._inputs_buffer: list[int] = []
        self._labels_buffer: list[int] = []
        self._positions_buffer: list[int] = []
        self._pending_input_ids: list[int] = []
        self._pending_label_ids: list[int] = []

        self._logged_first_sample = False

    def _get_data_iter(self):
        if isinstance(self._data, Dataset):
            if self._sample_idx == len(self._data):
                return iter([])
            return iter(self._data.skip(self._sample_idx))

        return iter(self._data)

    @staticmethod
    def _validate_messages(messages: list[dict[str, str]]) -> None:
        """Validate that messages are a single-turn [user, assistant] pair."""
        # TODO: expand this to multi-turn
        if len(messages) != 2:
            raise ValueError(
                f"Expected single-turn [user, assistant], got {len(messages)} messages"
            )
        if messages[0]["role"] != "user":
            raise ValueError(
                f"First message must be 'user', got '{messages[0]['role']}'"
            )
        if messages[1]["role"] != "assistant":
            raise ValueError(
                f"Second message must be 'assistant', got '{messages[1]['role']}'"
            )

    def _tokenize_sample(
        self, sample: dict[str, Any]
    ) -> tuple[list[int], list[int]] | None:
        """Tokenize a single-turn sample and create input/label pairs.

        Returns (input_ids, label_ids) where input_ids = tokens[:-1] and
        label_ids = tokens[1:] with prompt tokens masked as IGNORE_INDEX.
        Returns None if the sample exceeds seq_len (dropped to avoid
        training on truncated responses).

        Uses incremental prefix re-tokenization to find the prompt/response
        token boundary, avoiding BPE merge errors.
        """
        messages = self._sample_processor(sample)
        self._validate_messages(messages)

        full_text = self._tokenizer.apply_chat_template(messages)
        # Strip extra newline and ensure the sequence ends with EOS without duplicates
        full_text = full_text.rstrip("\n")
        full_tokens = self._tokenizer.encode(full_text, add_bos=True, add_eos=False)
        if full_tokens[-1] != self._eos_id:
            full_tokens.append(self._eos_id)

        if not self._logged_first_sample:
            logger.info(f"[ChatDataset] First sample full:\n{full_text}")
            self._logged_first_sample = True

        # Drop examples exceeding seq_len rather than truncating.
        if len(full_tokens) - 1 > self.seq_len:
            logger.debug(
                f"Dropping sample {self._sample_idx}: "
                f"tokens exceeds seq_len {self.seq_len}"
            )
            return None

        input_ids = full_tokens[:-1]
        label_ids = full_tokens[1:]

        # Find prompt/response boundary by tokenizing just the user message
        # with add_generation_prompt=True.
        prompt_text = self._tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True
        )
        prompt_tokens = self._tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
        prompt_len = len(prompt_tokens)

        # Labels are shifted by one token, so the first assistant token is
        # predicted at index prompt_len - 1 and must remain unmasked.
        mask_end = min(max(prompt_len - 1, 0), len(label_ids))
        label_ids[:mask_end] = [IGNORE_INDEX] * mask_end

        return input_ids, label_ids

    def __iter__(self):
        yield from self._iter_greedy_packed()

    def _iter_greedy_packed(self):
        """Greedy packing: pack examples sequentially until seq_len is full.
        Document boundaries are marked by EOS tokens between packed examples.
        The model's flex/varlen attention mask uses these EOS positions to
        prevent cross-document attention.
        """
        # resume from ckpt edge case
        if self._pending_input_ids:
            input_ids = self._pending_input_ids
            label_ids = self._pending_label_ids
            self._pending_input_ids = []
            self._pending_label_ids = []
            self._inputs_buffer.extend(input_ids)
            self._labels_buffer.extend(label_ids)
            self._positions_buffer.extend(range(len(input_ids)))
            self._sample_idx += 1
            if len(self._inputs_buffer) == self.seq_len:
                yield self._flush_buffers()
        while True:
            for sample in self._get_data_iter():
                # pyrefly: ignore [bad-argument-type]
                result = self._tokenize_sample(sample)
                if result is None:
                    self._sample_idx += 1
                    continue

                input_ids, label_ids = result
                remaining = self.seq_len - len(self._inputs_buffer)

                # If the example doesn't fit, pad and yield current buffer
                if len(input_ids) > remaining and len(self._inputs_buffer) > 0:
                    pad_len = remaining
                    self._inputs_buffer.extend([self._eos_id] * pad_len)
                    self._labels_buffer.extend([IGNORE_INDEX] * pad_len)
                    self._positions_buffer.extend(range(pad_len))
                    self._pending_input_ids = input_ids
                    self._pending_label_ids = label_ids
                    yield self._flush_buffers()
                    # resumed generator continues here or fresh generator handles pending at top (resume path)
                    input_ids = self._pending_input_ids
                    label_ids = self._pending_label_ids
                    self._pending_input_ids = []
                    self._pending_label_ids = []

                # Add example to buffer with positions resetting to 0
                self._inputs_buffer.extend(input_ids)
                self._labels_buffer.extend(label_ids)
                self._positions_buffer.extend(range(len(input_ids)))
                self._sample_idx += 1

                if len(self._inputs_buffer) == self.seq_len:
                    yield self._flush_buffers()

            # Flush remaining buffer at end of data
            if len(self._inputs_buffer) > 0:
                pad_len = self.seq_len - len(self._inputs_buffer)
                if pad_len > 0:
                    self._inputs_buffer.extend([self._eos_id] * pad_len)
                    self._labels_buffer.extend([IGNORE_INDEX] * pad_len)
                    self._positions_buffer.extend(range(pad_len))

                yield self._flush_buffers()

            if not self.infinite:
                logger.warning(f"Chat dataset '{self._dataset_id}' has run out of data")
                break
            self.reloop()

    def reloop(self) -> None:
        """Advance to the next epoch in place: reset position and reshuffle."""
        self._sample_idx = 0
        self._epoch += 1
        if isinstance(self._data, Dataset):
            self._data = cast(
                Dataset,
                self._original_data.shuffle(seed=42 + self._epoch),
            )
        elif hasattr(self._data, "set_epoch"):
            self._data.set_epoch(self._epoch)
        logger.warning(
            f"Chat dataset '{self._dataset_id}' is being re-looped "
            f"(epoch {self._epoch})"
        )

    def _flush_buffers(self):
        """Convert buffers to tensors, clear them, and return the batch."""
        input_tensor = torch.tensor(self._inputs_buffer, dtype=torch.long)
        label_tensor = torch.tensor(self._labels_buffer, dtype=torch.long)
        positions_tensor = torch.tensor(self._positions_buffer, dtype=torch.long)
        self._inputs_buffer = []
        self._labels_buffer = []
        self._positions_buffer = []
        return {"input": input_tensor, "positions": positions_tensor}, label_tensor

    def state_dict(self):
        _state_dict: dict[str, Any] = {
            "epoch": self._epoch,
            "inputs_buffer": self._inputs_buffer,
            "labels_buffer": self._labels_buffer,
            "positions_buffer": self._positions_buffer,
            "pending_input_ids": self._pending_input_ids,
            "pending_label_ids": self._pending_label_ids,
        }

        if isinstance(self._data, Dataset):
            _state_dict["sample_idx"] = self._sample_idx
        else:
            _state_dict["data"] = self._data.state_dict()

        return _state_dict

    def load_state_dict(self, state_dict):
        self._epoch = state_dict["epoch"]
        self._inputs_buffer = state_dict["inputs_buffer"]
        self._labels_buffer = state_dict["labels_buffer"]
        self._positions_buffer = state_dict["positions_buffer"]
        self._pending_input_ids = state_dict["pending_input_ids"]
        self._pending_label_ids = state_dict["pending_label_ids"]

        if isinstance(self._data, Dataset):
            self._sample_idx = state_dict["sample_idx"]
            # Replay shuffles so _data matches the order at checkpoint time
            if self._epoch > 0:
                self._data = cast(
                    Dataset, self._original_data.shuffle(seed=42 + self._epoch)
                )
        else:
            assert "data" in state_dict
            data_state = state_dict["data"]
            # HuggingFace IterableDataset sync epoch
            saved_epoch = data_state.get("epoch", 0)
            self._data.set_epoch(saved_epoch)
            self._data.load_state_dict(data_state)


class ChatDataLoader(ParallelAwareDataloader):
    """Chat dataloader for instruction/conversation datasets."""

    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        dataset_path: str | None = None
        """HuggingFace dataset path (e.g., 'openai/gsm8k') or local path. Required."""

        load_dataset_kwargs: dict[str, Any] = field(default_factory=dict)
        """Extra kwargs passed to datasets.load_dataset()."""

        sample_processor: Annotated[Callable, tyro.conf.Suppress]
        """Callable(sample_dict) -> list[message_dict]. Set in config functions."""

        infinite: bool = True
        """Whether to loop the dataset infinitely. Might hang on multi-GPU."""

        def __post_init__(self) -> None:
            if not self.dataset_path:
                raise ValueError(
                    "Config requires dataset_path to be set "
                    "(e.g., 'openai/gsm8k' or 'json')."
                )

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        seq_len: int,
        local_batch_size: int,
        snapshot_every_n_steps: int | None = 1,
        **kwargs,
    ):
        dataset = load_dataset(config.dataset_path, **config.load_dataset_kwargs)  # type: ignore[arg-type]

        chat_ds = ChatDataset(
            dataset=dataset,
            tokenizer=tokenizer,
            sample_processor=config.sample_processor,
            seq_len=seq_len,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite,
        )

        dataloader_kwargs = {
            "num_workers": config.num_workers,
            "persistent_workers": config.persistent_workers,
            "pin_memory": config.pin_memory,
            "prefetch_factor": config.prefetch_factor,
            "snapshot_every_n_steps": snapshot_every_n_steps,
            "batch_size": local_batch_size,
        }

        super().__init__(
            chat_ds,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            **dataloader_kwargs,
        )


@dataclass(kw_only=True, slots=True)
class ChatDataSource(ChatDataLoader.Config):
    """Represent one chat dataset source and its sampling weight"""

    weight: float = 1
    """Data Source sampling weight"""


class InterleavedChatDataLoader(ParallelAwareDataloader):
    """Configurable chat dataloader that wraps multiple ChatDataset."""

    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        sources: list[ChatDataSource] = field(default_factory=list)
        """List of datasources to interleave"""

        seed: int = 42
        """Interleaving seed"""

        stopping_strategy: Literal[
            "on_first_exhausted", "all_exhausted"
        ] = "on_first_exhausted"
        """When to stop iteration: 'on_first_exhausted' or 'all_exhausted'"""

        def __post_init__(self) -> None:
            if not self.sources:
                raise ValueError("At least one source should be defined.")
            infinite_values = [source.infinite for source in self.sources]
            if len(set(infinite_values)) > 1:
                raise ValueError(
                    f"All data sources must have the same 'infinite' setting, "
                    f"got: {[(s.dataset_path, s.infinite) for s in self.sources]}"
                )

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        seq_len: int,
        local_batch_size: int,
        snapshot_every_n_steps: int | None = 1,
        **kwargs,
    ):
        # output from each source is already packed
        # making interleaved weights a token mixture ratio
        ds = InterleavedDataset(
            datasets=[
                ChatDataset(
                    dataset=load_dataset(  # type: ignore[arg-type]
                        source.dataset_path, **source.load_dataset_kwargs
                    ),
                    tokenizer=tokenizer,
                    sample_processor=source.sample_processor,
                    seq_len=seq_len,
                    dp_rank=dp_rank,
                    dp_world_size=dp_world_size,
                    infinite=source.infinite,
                )
                for source in config.sources
            ],
            weights=[source.weight for source in config.sources],
            seed=config.seed,
            stopping_strategy=config.stopping_strategy,
        )

        dataloader_kwargs = {
            "num_workers": config.num_workers,
            "persistent_workers": config.persistent_workers,
            "pin_memory": config.pin_memory,
            "prefetch_factor": config.prefetch_factor,
            "snapshot_every_n_steps": snapshot_every_n_steps,
            "batch_size": local_batch_size,
        }

        super().__init__(
            ds,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            **dataloader_kwargs,
        )
