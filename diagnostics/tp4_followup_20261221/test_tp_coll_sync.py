"""CPU/gloo check of tp_coll_sync: identical values and grads with and without the
patch for SP-style DTensor redistributions (Shard<->Replicate, Partial->Shard,
Partial->Replicate, Shard(0)->Shard(1)) under autograd, and non-zero counts.
Run: python -I test_tp_coll_sync.py   (spawns 4 CPU ranks)
"""

import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))


def body():
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
    tp = mesh["tp"]
    torch.manual_seed(1234 + dist.get_rank())
    x = torch.randn(8, 6, dtype=torch.float64, requires_grad=True)
    w = torch.randn(6, 6, dtype=torch.float64, requires_grad=True)
    d = DTensor.from_local(x, tp, [Shard(0)])
    full = d.redistribute(tp, [Replicate()])                  # SP all-gather
    y = DTensor.from_local(full.to_local() @ w, tp, [Partial()])
    out = y.redistribute(tp, [Shard(0)])                       # SP reduce-scatter
    rep = DTensor.from_local(out.to_local() * 2, tp, [Partial()]).redistribute(tp, [Replicate()])
    s1 = DTensor.from_local(rep.to_local().contiguous(), tp, [Shard(0)]).redistribute(tp, [Shard(1)])
    loss = out.to_local().pow(2).sum() + rep.to_local().sum() + s1.to_local().sum()
    loss.backward()
    return [out.to_local().detach(), rep.to_local().detach(), s1.to_local().detach(), x.grad, w.grad]


def worker(rank, world, port, result_dir, mode):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      WORLD_SIZE=str(world))
    label = mode.replace(":", "-")
    if mode:
        sync_mode, _, ops = mode.partition(":")
        os.environ["AGPT_TP_COLL_SYNC"] = sync_mode
        if ops:
            os.environ["AGPT_TP_COLL_SYNC_OPS"] = ops
        os.environ["AGPT_TP_COLL_SYNC_DIR"] = os.path.join(result_dir, f"counts_{label}")
        sys.path.insert(0, HERE)
        import tp_coll_sync

        print(rank, tp_coll_sync.install(), flush=True) if rank == 0 else tp_coll_sync.install()
    dist.init_process_group("gloo", rank=rank, world_size=world)
    tensors = body()
    torch.save(tensors, os.path.join(result_dir, f"{label or 'off'}_{rank}.pt"))
    if mode:
        import tp_coll_sync

        torch.save(dict(tp_coll_sync.counts), os.path.join(result_dir, f"counts_{label}_{rank}.pt"))
    dist.destroy_process_group()


def main():
    world = 4
    with tempfile.TemporaryDirectory() as tmp:
        modes = ("pre", "post", "prepost", "prepost:all_gather_single", "post:reduce_scatter_single,all_reduce")
        for i, mode in enumerate(("",) + modes):
            mp.spawn(worker, args=(world, 29811 + i, tmp, mode), nprocs=world, join=True)
        ok = True
        for mode in (m.replace(":", "-") for m in modes):
            for rank in range(world):
                ref = torch.load(os.path.join(tmp, f"off_{rank}.pt"))
                got = torch.load(os.path.join(tmp, f"{mode}_{rank}.pt"))
                same = all(torch.equal(a, b) for a, b in zip(ref, got))
                counts = torch.load(os.path.join(tmp, f"counts_{mode}_{rank}.pt"))
                files = os.listdir(os.path.join(tmp, f"counts_{mode}"))
                synced = sum(v for k, v in counts.items() if not k.endswith("nosync"))
                if mode == "prepost-all_gather_single":
                    synced_ok = synced > 0 and all(k.startswith("all_gather_single") == (not k.endswith("nosync"))
                                                   for k in counts)
                elif mode.startswith("post-"):
                    synced_ok = synced > 0 and any(k.endswith("nosync") for k in counts)
                else:
                    synced_ok = synced == sum(counts.values()) > 0
                ok &= same and synced_ok
                print(f"{mode:8s} rank {rank}: identical={same} counts={counts} atexit_files={len(files)}")
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
