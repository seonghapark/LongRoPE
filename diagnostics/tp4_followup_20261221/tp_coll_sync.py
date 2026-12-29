"""AGPT_TP_COLL_SYNC (diagnostic, test jobs only): device sync around every DTensor collective.

Installed by titan_train_collsync.py before titan_train.py runs; production code
is not modified. Wraps the functional collectives DTensor issues for TP / SP /
loss-parallel redistribution, forward and backward:
  torch.distributed._functional_collectives.{all_gather_single, reduce_scatter_single,
  all_reduce, all_to_all_single, all_reduce_coalesced, all_gather_single_coalesced,
  reduce_scatter_single_coalesced, broadcast}
  torch.distributed.tensor placement_types / _collective_utils .shard_dim_alltoall
Modes (env AGPT_TP_COLL_SYNC):
  pre      torch.xpu.synchronize() before the collective is issued, so every kernel
           that writes its input has finished (input-side race test)
  post     wait for the collective's work and torch.xpu.synchronize() right after
           it (output-side test). The returned AsyncCollectiveTensor is left as is
           (autograd unchanged); its later wait() finds no pending work.
  prepost  pre + post
AGPT_TP_COLL_SYNC_OPS: comma list of the wrapped function names to sync (default:
all). Every wrapped call is still counted; unsynced ones as "<name>/gN nosync".
FSDP2's own parameter all-gather / gradient reduce-scatter use c10d directly and
are not touched (AGPT_FSDP_TP_SYNC still covers its TP all-reduce, which goes
through funcol.all_reduce and is therefore also wrapped here).
Per-rank call counts by function and group size are written to
$AGPT_TP_COLL_SYNC_DIR/rank_NNNNN.json at interpreter exit.
"""

from __future__ import annotations

import atexit
import collections
import inspect
import json
import os

MODE = os.environ.get("AGPT_TP_COLL_SYNC", "").strip().lower()
_OPS_ENV = os.environ.get("AGPT_TP_COLL_SYNC_OPS", "").strip()
FUNCOL_NAMES = (
    "all_gather_single", "reduce_scatter_single", "all_reduce", "all_to_all_single",
    "all_reduce_coalesced", "all_gather_single_coalesced", "reduce_scatter_single_coalesced",
    "broadcast",
)
counts: collections.Counter = collections.Counter()
_installed = False


def enabled() -> bool:
    return MODE in ("pre", "post", "prepost")


def _sync():
    import torch

    if torch.xpu.is_available():
        torch.xpu.synchronize()


def _write_counts():
    out_dir = os.environ.get("AGPT_TP_COLL_SYNC_DIR")
    if not out_dir:
        return
    rank = int(os.environ.get("RANK", "0"))
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"rank_{rank:05d}.json"), "w") as stream:
            json.dump({"mode": MODE, "ops": _OPS_ENV or "all", "counts": dict(counts)}, stream)
    except OSError:
        pass


def install() -> str:
    global _installed
    if _installed or not enabled():
        return f"tp_coll_sync mode={MODE!r} installed={_installed}"
    import torch.distributed._functional_collectives as funcol
    import torch.distributed.distributed_c10d as c10d
    import torch.distributed.tensor._collective_utils as collective_utils
    import torch.distributed.tensor.placement_types as placement_types

    def funcol_size(signature):
        def size_of(args, kwargs):
            try:
                group = signature.bind(*args, **kwargs).arguments.get("group")
                return c10d._get_group_size_by_name(funcol._resolve_group_name(group))
            except Exception:  # noqa: BLE001 - counting only
                return -1
        return size_of

    def alltoall_size(args, kwargs):
        try:
            bound = inspect.signature(collective_utils.shard_dim_alltoall.__wrapped__).bind(*args, **kwargs)
            return bound.arguments["mesh"].size(bound.arguments["mesh_dim"])
        except Exception:  # noqa: BLE001
            return -1

    all_names = FUNCOL_NAMES + ("shard_dim_alltoall",)
    ops = set(all_names) if not _OPS_ENV else {o.strip() for o in _OPS_ENV.split(",") if o.strip()}
    unknown = ops - set(all_names)
    if unknown:
        raise ValueError(f"AGPT_TP_COLL_SYNC_OPS: unknown {sorted(unknown)}; known {all_names}")
    pre, post = MODE in ("pre", "prepost"), MODE in ("post", "prepost")

    def wrap(name, fn, size_of):
        synced = name in ops

        def wrapped(*args, **kwargs):
            if funcol._are_we_tracing():
                return fn(*args, **kwargs)
            if synced and pre:
                _sync()
            out = fn(*args, **kwargs)
            if synced and post:
                for tensor in out if isinstance(out, (list, tuple)) else (out,):
                    if isinstance(tensor, funcol.AsyncCollectiveTensor) and not tensor.completed:
                        funcol.wait_tensor(tensor.elem)
                _sync()
            counts[f"{name}/g{size_of(args, kwargs)}" + ("" if synced else " nosync")] += 1
            return out

        wrapped.__wrapped__ = fn
        wrapped.__name__ = getattr(fn, "__name__", name)
        return wrapped

    for name in FUNCOL_NAMES:
        fn = getattr(funcol, name)
        setattr(funcol, name, wrap(name, fn, funcol_size(inspect.signature(fn))))
    alltoall = wrap("shard_dim_alltoall", collective_utils.shard_dim_alltoall, alltoall_size)
    collective_utils.shard_dim_alltoall = alltoall
    placement_types.shard_dim_alltoall = alltoall
    atexit.register(_write_counts)
    _installed = True
    return (f"tp_coll_sync mode={MODE!r} ops={','.join(sorted(ops)) if _OPS_ENV else 'all'} installed "
            f"({len(FUNCOL_NAMES)} funcol functions + shard_dim_alltoall wrapped)")
