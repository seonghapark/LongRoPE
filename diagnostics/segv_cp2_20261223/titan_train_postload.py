"""Run titan_train.py with a device sync + cache release after the checkpoint load (diagnostic).

Arm C of job_segv.sh: tests whether the step-2 XPU segfault after a base-DCP init
(20B 32K, CP 2; PG19 leg 9253619) goes away when every rank synchronizes its XPU,
empties the allocator cache and passes a device-bound barrier right after
CheckpointManager.load(). Production code is not modified.

Usage (in place of .../titan_train.py in the production mpiexec command):
  python titan_train_postload.py /path/to/titan_train.py <titan_train args...>
"""

import os
import runpy
import sys

titan = os.path.abspath(sys.argv[1])
sys.argv = [titan] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(titan))
sys.path.insert(0, os.environ["TORCHTITAN_ROOT"])

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torchtitan.components import checkpoint as ckpt  # noqa: E402

_load = ckpt.CheckpointManager.load


def load(self, *args, **kwargs):
    result = _load(self, *args, **kwargs)
    torch.xpu.synchronize()
    torch.xpu.empty_cache()
    if dist.is_initialized():
        dist.barrier(device_ids=[torch.xpu.current_device()])
    if os.environ.get("RANK", "0") == "0":
        print("POSTLOAD: xpu.synchronize + empty_cache + barrier after checkpoint load", flush=True)
    return result


ckpt.CheckpointManager.load = load
runpy.run_path(titan, run_name="__main__")
