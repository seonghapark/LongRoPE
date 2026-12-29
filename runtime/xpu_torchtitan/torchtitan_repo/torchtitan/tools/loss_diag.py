"""Per-rank cross-entropy diagnostics (AGPT_LOSS_DIAG=1).

Separates a hardware/communication fault from numerical overflow at the
vocab-parallel cross-entropy (components/loss.py _LossParallelCrossEntropy).
That forward runs three TP all-reduces: row max, sum of exp(shifted logits),
and the gather of the target log-probability. For every call this records,
for the rank's OWN vocab shard, the values before and after each all-reduce:

  logits      max / min over the local shard, row index of the largest logit,
              rows whose local max or min is non-finite (NaN or +-Inf)
  max         rows non-finite after the MAX all-reduce, and rows where the
              all-reduced max is SMALLER than this rank's own max (impossible
              unless the collective returned a wrong value)
  sumexp      local sum of exp(logits - global max): non-finite rows, rows
              <= 0 (log -> -Inf), min/max; same after the SUM all-reduce
  gather      target log-prob rows non-finite before/after the SUM all-reduce
  loss        per-token NLL non-finite count and max, the rank's loss sum
              (identical on the 4 TP ranks of a group = per-TP-group local
              loss) and its valid-token count

Reading: finite local stages followed by a non-finite or inconsistent
all-reduce result points at communication; non-finite or huge local logits
point at overflow or a compute fault upstream (lm_head) on that rank.

Only existing tensors are read; the loss and gradients are unchanged. One
host sync per call. Output: one JSON line per call in
<dump_folder>/loss_diag/rank_<global rank>.jsonl, plus a 'LOSSDIAG' warning
in the log whenever any stage is non-finite or inconsistent.
"""

from __future__ import annotations

import json
import os
import socket
import time

import torch

_STATE = {"step": None, "dir": None, "call": 0, "file": None, "path": None}

_FIELDS = (
    "rows", "local_vocab",
    "logit_max", "logit_min", "logit_max_row", "logit_rows_nonfinite", "logit_first_bad_row",
    "max_post_nonfinite", "max_post_below_local",
    "sumexp_pre_nonfinite", "sumexp_pre_le0", "sumexp_pre_min", "sumexp_pre_max",
    "sumexp_post_nonfinite", "sumexp_post_le0", "sumexp_post_min", "sumexp_post_max",
    "gather_pre_nonfinite", "gather_post_nonfinite",
    "nll_nonfinite", "nll_max", "loss_sum", "valid_tokens",
)
_INT_FIELDS = {"rows", "local_vocab", "logit_max_row", "logit_rows_nonfinite", "logit_first_bad_row",
               "max_post_nonfinite", "max_post_below_local", "sumexp_pre_nonfinite", "sumexp_pre_le0",
               "sumexp_post_nonfinite", "sumexp_post_le0", "gather_pre_nonfinite",
               "gather_post_nonfinite", "nll_nonfinite", "valid_tokens"}
_ALERT_FIELDS = ("logit_rows_nonfinite", "max_post_nonfinite", "max_post_below_local",
                 "sumexp_pre_nonfinite", "sumexp_pre_le0", "sumexp_post_nonfinite",
                 "sumexp_post_le0", "gather_pre_nonfinite", "gather_post_nonfinite", "nll_nonfinite")


def enabled() -> bool:
    return os.environ.get("AGPT_LOSS_DIAG", "0") == "1"


def set_step(step, dump_folder) -> None:
    """Called by the trainer at the start of every train step."""
    if _STATE["step"] != step:
        _STATE["call"] = 0
    _STATE["step"] = step
    _STATE["dir"] = dump_folder


def nonfinite(t: torch.Tensor) -> torch.Tensor:
    return (~torch.isfinite(t)).sum()


def first_nonfinite(t: torch.Tensor) -> torch.Tensor:
    bad = ~torch.isfinite(t.flatten())
    idx = bad.to(torch.int8).argmax()
    return torch.where(bad.any(), idx, torch.full_like(idx, -1))


def _open(rank: int):
    base = _STATE["dir"] or os.environ.get("AGPT_LOSS_DIAG_DIR") or "."
    path = os.path.join(base, "loss_diag", f"rank_{rank:05d}.jsonl")
    if _STATE["path"] != path:
        if _STATE["file"] is not None:
            _STATE["file"].close()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _STATE["file"] = open(path, "a", buffering=1)
        _STATE["path"] = path
    return _STATE["file"]


def emit(stats: dict, *, rank: int, tp_rank: int, logger=None) -> None:
    """Sync the device scalars once and write one JSON line for this call."""
    try:
        values = torch.stack([torch.as_tensor(stats[k]).to(torch.float64).reshape(())
                              .to(stats["loss_sum"].device) for k in _FIELDS]).tolist()
        record = {"step": _STATE["step"], "call": _STATE["call"], "time": round(time.time(), 3),
                  "rank": rank, "tp_rank": tp_rank, "host": socket.gethostname().split(".")[0]}
        for key, value in zip(_FIELDS, values):
            if key in _INT_FIELDS and value == value:
                record[key] = int(value)
            else:
                record[key] = value if value == value and abs(value) != float("inf") else str(value)
        _STATE["call"] += 1
        _open(rank).write(json.dumps(record) + "\n")
        bad = {k: record[k] for k in _ALERT_FIELDS if record[k]}
        if bad and logger is not None:
            logger.warning(
                f"LOSSDIAG step={record['step']} call={record['call']} rank={rank} "
                f"host={record['host']} tp_rank={tp_rank} {bad} "
                f"logit_max={record['logit_max']} logit_min={record['logit_min']} "
                f"sumexp_post_min={record['sumexp_post_min']} loss_sum={record['loss_sum']}")
    except Exception as error:  # diagnostics must never break training
        if logger is not None:
            logger.warning(f"LOSSDIAG write failed on rank {rank}: {type(error).__name__}: {error}")
