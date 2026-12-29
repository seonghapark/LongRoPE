"""Run titan_train.py with a stream-level TP-sync instead of the device-wide one (diagnostic).

Round 3 (job 9254794, 16 nodes): with AGPT_FSDP_TP_SYNC=pre the 20B 32K run
crashed after step 1 (use-after-free, RIP = libc main_arena+1024 during the SYCL
submit_barrier on the FSDP all-gather stream); with the hook unset it ran 6 steps
without a crash. The hook calls torch.xpu.synchronize() (every queue on the
device, 1032 times per step at GAS 8) before FSDP2 redistributes the TP-Partial
norm grads. Hypothesis: the device-wide wait races with oneCCL's use of the
all-gather/collective queues and frees a runtime object still in use.

This wrapper keeps the TP-race fix's intent (the grad producer kernel must finish
before the 2-rank all-reduce reads it) but only synchronizes the CURRENT stream,
where the grad is produced. Use with AGPT_FSDP_TP_SYNC unset (the production hook
off). Production code is not modified.

Usage (in place of .../titan_train.py in the production mpiexec command):
  python titan_train_tpsync_stream.py /path/to/titan_train.py <titan_train args...>
"""

import os
import runpy
import sys

titan = os.path.abspath(sys.argv[1])
sys.argv = [titan] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(titan))
sys.path.insert(0, os.environ["TORCHTITAN_ROOT"])

import torch  # noqa: E402
from torch.distributed._functional_collectives import AsyncCollectiveTensor  # noqa: E402
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam  # noqa: E402
from torchtitan.tools import fsdp_tp_sync as tps  # noqa: E402

if tps.enabled():
    raise SystemExit("titan_train_tpsync_stream.py needs AGPT_FSDP_TP_SYNC unset")

_orig = FSDPParam._get_grad_inner_tensor
_count = [0]


def _patched(self, grad):
    g = grad.wait() if isinstance(grad, AsyncCollectiveTensor) else grad
    if not tps._needs(self, g):
        return _orig(self, grad)
    _count[0] += 1
    torch.xpu.current_stream().synchronize()
    out = _orig(self, grad)
    if isinstance(out, AsyncCollectiveTensor):
        out = out.wait()
    return out


FSDPParam._get_grad_inner_tensor = _patched
if os.environ.get("PALS_RANKID", os.environ.get("RANK", "0")) == "0":
    print("TPSYNC_STREAM: current-stream synchronize before the TP redistribute "
          "(device-wide AGPT_FSDP_TP_SYNC hook off)", flush=True)
runpy.run_path(titan, run_name="__main__")
