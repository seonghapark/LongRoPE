"""Single-XPU bitwise repeatability of the 2B *forward* kernels per TP rank.

Job 9243386 found 16K TP4 step-1 loss nondeterministic in 4/16 runs (never in
32K TP4 or 16K TP2); its kernel test covered only SDPA and weight-grad GEMMs.
Here: F.linear forward at the per-rank TP shapes (colwise wq/wk/wv/w1/w3/lm_head
on the full sequence after the SP all-gather, rowwise wo/w2 producing the
partial sums that are reduce-scattered), plus the fp32 reductions of the loss
(logsumexp over the vocab shard) and RMSNorm (mean of squares over hidden).
YaRN 2B: hidden 2048, 16 q / 4 kv heads x 128, FFN 11008, vocab 32000; bf16.
Run with ZE_AFFINITY_MASK=<idle tile>.
"""

import sys
import time

import torch
import torch.nn.functional as F

DEV = "xpu"
REPS = 5


def randn(*shape, seed, scale=1.0, dtype=torch.bfloat16):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, device=DEV, dtype=torch.float32, generator=g) * scale).to(dtype)


def check(label, fn):
    try:
        results = []
        for _ in range(REPS):
            out = fn()
            torch.xpu.synchronize()
            results.append(out.clone())
        worst = (0, 0.0)
        for r in results[1:]:
            a, b = results[0].float(), r.float()
            n = int((a.view(-1).view(torch.int32) != b.view(-1).view(torch.int32)).sum().item())
            rel = ((a - b).abs().max() / (a.abs().max() + 1e-30)).item()
            worst = max(worst, (n, rel))
        print(f"  {label:44s} {worst[0]} diff (max rel {worst[1]:.1e})", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"  {label:44s} ERROR {type(error).__name__}: {str(error)[:120]}", flush=True)
    finally:
        torch.xpu.empty_cache()


def main():
    print(f"torch {torch.__version__}, device {torch.xpu.get_device_name()}", flush=True)
    for seq, tp in ((16384, 2), (16384, 4), (32768, 4)):
        t0 = time.time()
        hq, hkv, ffn, vocab = 16 // tp, 4 // tp, 11008 // tp, 32000 // tp
        print(f"\n== seq {seq}, TP{tp}: q {hq * 128}, kv {hkv * 128}, ffn {ffn}, vocab {vocab} per rank", flush=True)
        x = randn(seq, 2048, seed=1)
        attn = randn(seq, hq * 128, seed=2)
        h = randn(seq, ffn, seed=3)
        for name, inp, out_features in (("wq", x, hq * 128), ("wk/wv", x, hkv * 128), ("w1/w3", x, ffn),
                                        ("lm_head", x, vocab), ("wo (rowwise)", attn, 2048),
                                        ("w2 (rowwise)", h, 2048)):
            w = randn(out_features, inp.shape[1], seed=10 + out_features, scale=0.02)
            check(f"fwd {name:12s} [{seq}x{inp.shape[1]}]@[{inp.shape[1]}x{out_features}]",
                  lambda inp=inp, w=w: F.linear(inp, w))
            del w
        logits = randn(seq, vocab, seed=4, scale=3.0)
        check(f"logsumexp fp32 [{seq}x{vocab}]", lambda: torch.logsumexp(logits.float(), dim=-1))
        check(f"rmsnorm mean(x^2) fp32 [{seq}x2048]", lambda: x.float().pow(2).mean(-1, keepdim=True))
        check(f"rmsnorm full bf16 [{seq}x2048]",
              lambda: F.rms_norm(x, (2048,), torch.ones(2048, device=DEV, dtype=torch.bfloat16), 1e-5))
        del x, attn, h, logits
        print(f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
