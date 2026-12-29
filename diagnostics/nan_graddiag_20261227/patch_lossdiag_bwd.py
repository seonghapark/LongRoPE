"""Patch the YaRN trainer's loss diagnostics with a backward check (2026-12-28).

Usage: python patch_lossdiag_bwd.py <torchtitan package dir> <output dir>
Writes patched copies of tools/loss_diag.py and components/loss.py into <output dir>
(same relative paths) only if every anchor matches exactly once, and compiles them.
"""

import py_compile
import sys
from pathlib import Path

DIAG_APPEND = '''

# Backward check (2026-12-28, LongRoPE/diagnostics/nan_graddiag_20261227): two NaN traces
# put the origin at the logits gradient of one TP group (4 ranks) while the forward loss
# was finite. The fused CE backward has no collectives: it reads the saved log_probs and
# grad_output. forward_tag() fingerprints log_probs when they are saved; emit_backward()
# re-reads them, so a change in between (memory overwritten) shows as saved_changed.
_BWD_FIELDS = ("saved_changed", "checksum_diff", "fwd_nonfinite", "bwd_nonfinite",
               "grad_output_nonfinite", "grad_output_absmax", "grad_nonfinite",
               "grad_rows_nonfinite", "grad_first_bad_row", "ignore_rows")
_BWD_ALERT = ("saved_changed", "fwd_nonfinite", "bwd_nonfinite", "grad_output_nonfinite",
              "grad_nonfinite")


def checksum(t: torch.Tensor) -> torch.Tensor:
    """Order-independent fingerprint: the integer sum of the elements' bit patterns."""
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.detach().contiguous().view(bits).sum(dtype=torch.int64)


def forward_tag(log_probs: torch.Tensor, *, rank: int, tp_rank: int, logger=None):
    """Device-side fingerprint of the saved log_probs (no host sync); None on failure."""
    try:
        return {"step": _STATE["step"], "call": _STATE["call"] - 1, "rank": rank,
                "tp_rank": tp_rank, "checksum": checksum(log_probs),
                "nonfinite": nonfinite(log_probs)}
    except Exception as error:  # diagnostics must never break training
        if logger is not None:
            logger.warning(f"LOSSDIAG_BWD tag failed on rank {rank}: {type(error).__name__}: {error}")
        return None


def emit_backward(tag: dict, *, log_probs: torch.Tensor, grad_output: torch.Tensor,
                  grad_logits: torch.Tensor, ignore_rows: torch.Tensor, logger=None) -> None:
    """One host sync; one JSON line (phase 'bwd') next to the forward record."""
    try:
        now = checksum(log_probs)
        bad_rows = (~torch.isfinite(grad_logits)).any(dim=-1)
        first = bad_rows.to(torch.int8).argmax()
        stats = {
            "saved_changed": now != tag["checksum"],
            "checksum_diff": now - tag["checksum"],
            "fwd_nonfinite": tag["nonfinite"],
            "bwd_nonfinite": nonfinite(log_probs),
            "grad_output_nonfinite": nonfinite(grad_output),
            "grad_output_absmax": grad_output.detach().abs().max(),
            "grad_nonfinite": nonfinite(grad_logits),
            "grad_rows_nonfinite": bad_rows.sum(),
            "grad_first_bad_row": torch.where(bad_rows.any(), first, torch.full_like(first, -1)),
            "ignore_rows": ignore_rows,
        }
        device = grad_logits.device
        values = torch.stack([torch.as_tensor(stats[k], device=device).to(torch.float64).reshape(())
                              for k in _BWD_FIELDS]).tolist()
        record = {"phase": "bwd", "step": tag["step"], "fwd_call": tag["call"],
                  "time": round(time.time(), 3), "rank": tag["rank"], "tp_rank": tag["tp_rank"],
                  "host": socket.gethostname().split(".")[0]}
        for key, value in zip(_BWD_FIELDS, values):
            if value != value or abs(value) == float("inf"):
                record[key] = str(value)
            elif key == "grad_output_absmax":
                record[key] = value
            else:
                record[key] = int(value)
        _open(tag["rank"]).write(json.dumps(record) + "\\n")
        bad = {k: record[k] for k in _BWD_ALERT if record[k]}
        if bad and logger is not None:
            logger.warning(
                f"LOSSDIAG_BWD step={record['step']} fwd_call={record['fwd_call']} "
                f"rank={record['rank']} host={record['host']} tp_rank={record['tp_rank']} {bad} "
                f"grad_output_absmax={record['grad_output_absmax']} "
                f"checksum_diff={record['checksum_diff']} grad_rows_nonfinite="
                f"{record['grad_rows_nonfinite']} first_bad_row={record['grad_first_bad_row']}")
    except Exception as error:  # diagnostics must never break training
        if logger is not None:
            logger.warning(f"LOSSDIAG_BWD write failed on rank {tag.get('rank')}: "
                           f"{type(error).__name__}: {error}")
'''

FWD_OLD = '''        ctx.save_for_backward(log_probs, labels_1d)
'''
FWD_NEW = '''        ctx.save_for_backward(log_probs, labels_1d)
        # AGPT_LOSS_DIAG (2026-12-28): fingerprint the saved log_probs for the backward check.
        ctx.diag = (loss_diag.forward_tag(log_probs, rank=dist.get_rank(), tp_rank=tp_rank,
                                          logger=logger) if diag else None)
'''
BWD_OLD = '''        grad_logits = (grad_input + torch.exp(log_probs)) * grad_output
        grad_logits = grad_logits.reshape(ctx.logits_shape).to(ctx.logits_dtype)
'''
BWD_NEW = '''        grad_logits = (grad_input + torch.exp(log_probs)) * grad_output
        if getattr(ctx, "diag", None) is not None:
            loss_diag.emit_backward(ctx.diag, log_probs=log_probs, grad_output=grad_output,
                                    grad_logits=grad_logits,
                                    ignore_rows=(labels_1d == IGNORE_INDEX).sum(), logger=logger)
        grad_logits = grad_logits.reshape(ctx.logits_shape).to(ctx.logits_dtype)
'''


def main(package, output):
    package, output = Path(package), Path(output)
    diag = (package / "tools/loss_diag.py").read_text()
    loss = (package / "components/loss.py").read_text()
    if "def emit_backward" in diag:
        raise SystemExit("loss_diag.py already patched")
    for text, old in ((loss, FWD_OLD), (loss, BWD_OLD)):
        if text.count(old) != 1:
            raise SystemExit(f"anchor found {text.count(old)} times:\\n{old}")
    loss = loss.replace(FWD_OLD, FWD_NEW).replace(BWD_OLD, BWD_NEW)
    for rel, text in (("tools/loss_diag.py", diag.rstrip("\n") + "\n" + DIAG_APPEND),
                      ("components/loss.py", loss)):
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        py_compile.compile(str(target), doraise=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
