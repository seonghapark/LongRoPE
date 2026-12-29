"""CPU check of fsdp_tp_sync modes (2026-12-24): which sync the patched
FSDPParam._get_grad_inner_tensor calls. Usage: AGPT_FSDP_TP_SYNC=<mode>
python check_prestream_mode.py <torchtitan_repo>. Prints one JSON line."""
import json, sys
sys.path.insert(0, sys.argv[1])
import torch
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
calls = []
class _Stream:
    def synchronize(self): calls.append("current_stream.synchronize")
torch.xpu.synchronize = lambda *a, **k: calls.append("xpu.synchronize")
torch.xpu.current_stream = lambda *a, **k: _Stream()
FSDPParam._get_grad_inner_tensor = lambda self, grad: ("orig", grad)
from torchtitan.tools import fsdp_tp_sync as t
t._needs = lambda self, g: g == "needs"
msg = t.install()
out_needs = FSDPParam._get_grad_inner_tensor(None, "needs")
needs_calls = list(calls); calls.clear()
out_skip = FSDPParam._get_grad_inner_tensor(None, "other")
print(json.dumps({"mode": t._MODE, "enabled": t.enabled(), "install": msg,
                  "needs_calls": needs_calls, "skip_calls": calls,
                  "outputs_pass_through": out_needs == ("orig", "needs") and out_skip == ("orig", "other"),
                  "touched": t.stats["touched"]}))
