"""Single-XPU bitwise determinism of the 2B attention / weight-grad kernels.

Repeats each op on identical inputs and reports, against the first repetition,
the number of differing elements and the max relative difference. Shapes follow
YaRN 2B (hidden 2048, 16 q / 4 kv heads, head dim 128, FFN 11008) per TP rank,
bf16 inputs as under FSDP mixed precision.
  sdpa[backends]  F.scaled_dot_product_attention causal fwd+bwd (out, dq, dk, dv)
  wgrad <name>    grad_weight = grad_out.T @ input (K = sequence length)
Run with ZE_AFFINITY_MASK=<idle tile>.
"""

import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

DEV = "xpu"
REPS = 4
PRODUCTION = [SDPBackend.OVERRIDEABLE, SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]


def diff(a, b):
    a, b = a.float(), b.float()
    n = int((a != b).sum().item())
    rel = ((a - b).abs().max() / (a.abs().max() + 1e-30)).item()
    return n, rel


def report(label, results):
    names = list(results[0])
    cells = []
    for name in names:
        worst = max((diff(results[0][name], r[name]) for r in results[1:]), key=lambda x: (x[0], x[1]))
        cells.append(f"{name}: {worst[0]} diff (max rel {worst[1]:.1e})")
    print(f"  {label:38s} " + "; ".join(cells), flush=True)


def randn(*shape, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=g)


def sdpa(seq, hq, hkv, backends, label):
    q, k, v = randn(1, hq, seq, 128, seed=1), randn(1, hkv, seq, 128, seed=2), randn(1, hkv, seq, 128, seed=3)
    go = randn(1, hq, seq, 128, seed=4)
    results = []
    try:
        for _ in range(REPS):
            qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
            with sdpa_kernel(backends):
                out = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True, enable_gqa=hkv != hq)
            out.backward(go)
            torch.xpu.synchronize()
            results.append({"out": out.detach(), "dq": qq.grad, "dk": kk.grad, "dv": vv.grad})
        report(label, results)
    except Exception as error:  # noqa: BLE001 - e.g. MATH out of memory at 32K
        print(f"  {label:38s} ERROR {type(error).__name__}: {str(error)[:120]}", flush=True)
    finally:
        del results
        torch.xpu.empty_cache()


def wgrad(seq, out_features, in_features, label):
    go, x = randn(seq, out_features, seed=5), randn(seq, in_features, seed=6)
    results = []
    for _ in range(REPS):
        w = torch.mm(go.t(), x)
        torch.xpu.synchronize()
        results.append({"grad_w": w})
    report(label, results)


def main():
    print(f"torch {torch.__version__}, device {torch.xpu.get_device_name()}", flush=True)
    for seq, tp in ((16384, 2), (16384, 4), (32768, 4), (32768, 2)):
        hq, hkv = 16 // tp, 4 // tp
        t0 = time.time()
        print(f"\n== seq {seq}, TP{tp}: {hq} q heads / {hkv} kv heads per rank", flush=True)
        sdpa(seq, hq, hkv, PRODUCTION, "sdpa[production backend list]")
        sdpa(seq, hq, hkv, [SDPBackend.MATH], "sdpa[MATH]")
        wgrad(seq, 2048, hq * 128, f"wgrad wo  (2048 x {hq * 128})")
        wgrad(seq, hq * 128, 2048, f"wgrad wq  ({hq * 128} x 2048)")
        wgrad(seq, 2048, 11008 // tp, f"wgrad w2  (2048 x {11008 // tp})")
        wgrad(seq, 11008 // tp, 2048, f"wgrad w1  ({11008 // tp} x 2048)")
        print(f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
