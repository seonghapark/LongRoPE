"""XCCL TP-group collective repeatability on one node, 8 ranks (8 ppn as in training).

TP groups as in training: size 4 = tiles {0-3},{4-7}; size 2 = {0,1},{2,3},...
Shapes follow 2B at 16K (S=16384, hidden 2048) with funcol, as DTensor issues them:
  AG  all_gather_single  bf16 [S/g, 2048] -> [S, 2048]   (SP all-gather)
  RS  reduce_scatter_single bf16 [S, 2048]   -> [S/g, 2048] (SP reduce-scatter, sum)
  AR  all_reduce         fp32 [16384] and [2048]         (loss-parallel / norm-grad, sum)
Input modes (REPS repetitions each, output compared bitwise with repetition 0):
  fixed       input written once and synchronized; only the collective repeats
              -> differences = nondeterministic reduction inside XCCL
  fresh       input buffer filled with NaN, then written by a GEMM, collective issued
              right away without a host sync (as in training)
              -> differences that 'fresh+sync' lacks = collective read the input early
  fresh+sync  as fresh with torch.xpu.synchronize() between the GEMM and the collective
'xmember' counts repetitions where AG/AR outputs differ between members of a group
(they must be identical). The producer GEMM's own repeatability is reported as 'gemm'.
Launch: mpiexec -n 8 --ppn 8 --hosts H python -I coll_determinism.py (MASTER_ADDR/PORT set).
"""

import os
import sys
import time

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

REPS = int(os.environ.get("COLL_REPS", "12"))
S, H, K = (int(v) for v in os.environ.get("COLL_SHAPE", "16384,2048,2752").split(","))
DEV = os.environ.get("COLL_DEV", "xpu")  # "cpu" = gloo smoke test on a login node


def sync():
    if DEV == "xpu":
        torch.xpu.synchronize()


def checksum(t):
    v = t.contiguous().view(-1).view(torch.int16 if t.element_size() == 2 else torch.int32).to(torch.int64)
    w = torch.arange(v.numel(), device=v.device, dtype=torch.int64) % 1000003 + 1
    return torch.stack([v.sum(), (v * w).sum()])


def wait(t):
    return t.wait() if isinstance(t, funcol.AsyncCollectiveTensor) else t


def main():
    rank = int(os.environ.get("PALS_RANKID", os.environ.get("RANK", "0")))
    local = int(os.environ.get("PALS_LOCAL_RANKID", rank))
    world = int(sys.argv[1])
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local))
    if DEV == "xpu":
        device = torch.device("xpu", local)
        torch.xpu.set_device(device)
        dist.init_process_group("xccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    groups = {}
    for g in (4, 2):
        for start in range(0, world, g):
            members = list(range(start, start + g))
            pg = dist.new_group(members)
            if rank in members:
                groups[g] = pg
    gen = torch.Generator(device=device).manual_seed(1000 + rank)

    def rnd(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen)

    rows = []
    for g in (4, 2):
        group = groups[g]
        a_rs, a_ag, a_ar = rnd(S, K), rnd(S // g, K), rnd(S, K)
        b = rnd(K, H) * 0.02
        specs = {
            "AG bf16": (torch.empty(S // g, H, device=device, dtype=torch.bfloat16), a_ag,
                        lambda x: funcol.all_gather_single(x, 0, group), True),
            "RS bf16": (torch.empty(S, H, device=device, dtype=torch.bfloat16), a_rs,
                        lambda x: funcol.reduce_scatter_single(x, "sum", 0, group), False),
            "AR fp32 16384": (torch.empty(S, device=device, dtype=torch.float32), a_ar,
                              lambda x: funcol.all_reduce(x, "sum", group), True),
            "AR fp32 2048": (torch.empty(H, device=device, dtype=torch.float32), a_ar[:H],
                             lambda x: funcol.all_reduce(x, "sum", group), True),
        }
        for name, (buf, a, op, replicated) in specs.items():
            def produce():
                if buf.dim() == 2:
                    torch.mm(a, b, out=buf)
                else:
                    torch.sum(torch.mm(a, b).float(), dim=1, out=buf)
            for mode in ("fixed", "fresh", "fresh+sync"):
                ref = ref_in = None
                n_diff = max_elems = xmember = gemm_diff = 0
                if mode == "fixed":
                    produce()
                    sync()
                for _ in range(REPS):
                    if mode != "fixed":
                        buf.fill_(float("nan"))
                        produce()
                        if mode == "fresh+sync":
                            sync()
                    out = wait(op(buf))
                    sync()
                    if ref is None:
                        ref, ref_in = out.clone(), buf.clone()
                    else:
                        elems = int((out.view(-1).view(torch.uint8) != ref.view(-1).view(torch.uint8)).sum())
                        n_diff += elems > 0
                        max_elems = max(max_elems, elems)
                        gemm_diff += int(not torch.equal(buf.view(torch.uint8), ref_in.view(torch.uint8)))
                    if replicated:
                        sums = funcol.all_gather_single(checksum(out), 0, group)
                        sums = wait(sums).view(g, 2)
                        sync()
                        xmember += int(not bool((sums == sums[0]).all()))
                stat = torch.tensor([n_diff, max_elems, xmember, gemm_diff], device=device, dtype=torch.int64)
                sync()
                dist.all_reduce(stat, op=dist.ReduceOp.MAX)
                sync()
                rows.append((g, name, mode, stat.tolist()))
    if rank == 0:
        print(f"torch {torch.__version__}; {world} ranks on one node; {REPS} repetitions; "
              f"values = max over ranks", flush=True)
        print(f"{'TP':>3s} {'op':15s} {'mode':11s} {'reps!=rep0':>10s} {'max elems':>10s} "
              f"{'xmember':>8s} {'gemm':>5s}")
        for g, name, mode, (n_diff, max_elems, xmember, gemm_diff) in rows:
            print(f"{g:3d} {name:15s} {mode:11s} {n_diff:10d} {max_elems:10d} {xmember:8d} {gemm_diff:5d}")
        bad = [r for r in rows if r[3][0] or r[3][2]]
        print("COLL_DETERMINISM: " + ("all bit-identical" if not bad else
              "DIFFERENCES in " + ", ".join(f"TP{g} {n} {m}" for g, n, m, _ in bad)), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    t0 = time.time()
    main()
    if os.environ.get("RANK") == "0":
        print(f"({time.time() - t0:.0f} s)")
