"""AGPT_FSDP_TP_SYNC: test / harden FSDP2's in-post-backward TP all-reduce.

With SP, TP-Replicate params (the RMSNorm weights) get TP-Partial grads.
FSDP2 turns them into Replicate inside ``post_backward`` via
``FSDPParam._get_grad_inner_tensor`` -> ``grad.redistribute(...)`` (an async
funcol all_reduce over the 2-rank TP group) and feeds the resulting
``AsyncCollectiveTensor`` straight into ``fsdp.chunk_cat`` (reduce-scatter
copy-in). Suspect (2026-12-12, rate job 9195783): on XPU/XCCL that copy-in
can read the all-reduce output before it is written -> garbage words in
layers.11.attention_norm.weight grads (first FSDP unit in backward) and
~1% TP-partner divergence of attention_norm grads in other layers.

Modes (env AGPT_FSDP_TP_SYNC):
  wait   after redistribute: ACT.wait() + torch.xpu.synchronize()  (fix candidate)
  pre    torch.xpu.synchronize() before redistribute               (input-side test)
  pre_stream  torch.xpu.current_stream().synchronize() before redistribute.
         2026-12-24: same ordering for the grad (produced on the current
         stream) without the device-wide wait. "pre" waits on every queue of the
         device 1032x per step at GAS 8; with CP 2 on 16 nodes that triggers a
         use-after-free of a Unified Runtime queue handle in SYCL submit_barrier
         (SIGSEGV, diagnostics/segv_cp2_20261223 rounds 3-4). pre_stream: no
         crash on 16 nodes (round 4 arm PS) and no TP-partner divergence
         (diagnostics/tpsync_stream_20261224, 0/10 vs 5/5 without a sync).
  check  ACT.wait(), clone A right away (stream-ordered after the wait),
         torch.xpu.synchronize(), clone B; A != B proves the wait does not
         order the stream. Writes counts to $AGPT_FSDP_TP_SYNC_DIR/rank_*.jsonl
Only params whose grad has a Partial placement on a non-DP mesh dim (i.e.
the ones FSDP actually redistributes) are touched.
"""

from __future__ import annotations

import json
import os

import torch

_MODE = os.environ.get("AGPT_FSDP_TP_SYNC", "").strip().lower()
_installed = False
stats = {"mode": _MODE, "touched": 0, "act": 0, "check_calls": 0, "check_diff_calls": 0}


def enabled() -> bool:
    return _MODE in ("wait", "pre", "pre_stream", "check")


def _needs(fsdp_param, grad) -> bool:
    from torch.distributed.tensor import DTensor

    if not (fsdp_param.is_dtensor and isinstance(grad, DTensor)):
        return False
    dp = frozenset()
    if getattr(fsdp_param.mesh_info, "is_spmd_mesh", False):
        dp = getattr(fsdp_param, "_dp_dim_indices", frozenset())
    return any(p.is_partial() for i, p in enumerate(grad.placements) if i not in dp)


def install() -> str:
    global _installed
    if _installed or not enabled():
        return f"fsdp_tp_sync mode={_MODE!r} installed={_installed}"
    from torch.distributed._functional_collectives import AsyncCollectiveTensor
    from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

    orig = FSDPParam._get_grad_inner_tensor
    import torch.distributed as dist

    out_dir = os.environ.get("AGPT_FSDP_TP_SYNC_DIR")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    rank = dist.get_rank() if dist.is_initialized() else 0
    path = os.path.join(out_dir, f"rank_{rank:05d}.jsonl") if out_dir else None

    def patched(self, grad):
        g = grad.wait() if isinstance(grad, AsyncCollectiveTensor) else grad
        if not _needs(self, g):
            return orig(self, grad)
        stats["touched"] += 1
        if _MODE == "pre":
            torch.xpu.synchronize()
        elif _MODE == "pre_stream":
            torch.xpu.current_stream().synchronize()
        out = orig(self, grad)
        if isinstance(out, AsyncCollectiveTensor):
            stats["act"] += 1
            out = out.wait()
        if _MODE == "wait":
            torch.xpu.synchronize()
        elif _MODE == "check":
            a = out.clone()
            torch.xpu.synchronize()
            b = out.clone()
            torch.xpu.synchronize()
            n = int((a.reshape(-1).view(torch.uint8) != b.reshape(-1).view(torch.uint8)).sum().item())
            stats["check_calls"] += 1
            if n:
                stats["check_diff_calls"] += 1
            if path and (n or stats["check_calls"] <= 4):
                with open(path, "a") as f:
                    f.write(json.dumps({"call": stats["check_calls"],
                                        "fqn": getattr(self, "_param_fqn", None),
                                        "numel": out.numel(), "dtype": str(out.dtype),
                                        "diff_bytes": n}) + "\n")
        return out

    FSDPParam._get_grad_inner_tensor = patched
    _installed = True
    return f"fsdp_tp_sync mode={_MODE!r} installed (FSDPParam._get_grad_inner_tensor patched)"


def summary() -> str:
    return json.dumps(stats)
