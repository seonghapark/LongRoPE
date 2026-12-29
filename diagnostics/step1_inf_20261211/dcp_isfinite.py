"""Count non-finite values in every floating tensor of a torch DCP checkpoint.

CPU only, no process group. Loads the checkpoint in ~4 GiB batches of keys and
prints one JSON report: per-tensor shape/dtype/non-finite counts (with bad row
indices for 2-D tensors such as tok_embeddings and its AdamW moments), plus a
summary. A NaN/Inf written into a parameter or its AdamW state at step 1
persists, so a clean step-50 DCP rules out lasting damage from that step.

    python -I dcp_isfinite.py <checkpoint/step-N>
"""

import json
import sys

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

BATCH_BYTES = 4 << 30


def load(path, template):
    reader = dcp.FileSystemReader(path)
    try:
        dcp.load(template, storage_reader=reader, no_dist=True)
    except TypeError:  # newer torch infers no-dist when no process group exists
        dcp.load(template, storage_reader=reader)


def main(path):
    meta = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
    keys = sorted(k for k, m in meta.items() if isinstance(m, TensorStorageMetadata))
    report = {}

    def scan(batch):
        template = {k: torch.empty(tuple(meta[k].size), dtype=meta[k].properties.dtype)
                    for k in batch}
        load(path, template)
        for key, tensor in template.items():
            entry = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            if tensor.is_floating_point() and tensor.numel():
                bad = ~torch.isfinite(tensor)
                count = int(bad.sum())
                entry["nonfinite"] = count
                if count:
                    entry["nan"] = int(torch.isnan(tensor).sum())
                    entry["inf"] = int(torch.isinf(tensor).sum())
                    if tensor.dim() == 2:
                        rows = bad.any(dim=1)
                        entry["bad_row_count"] = int(rows.sum())
                        entry["bad_rows_first50"] = torch.nonzero(rows).flatten()[:50].tolist()
                else:
                    entry["absmax"] = float(tensor.abs().max())
            report[key] = entry

    batch, size = [], 0
    for key in keys:
        nbytes = torch.empty((), dtype=meta[key].properties.dtype).element_size()
        for dim in meta[key].size:
            nbytes *= dim
        if batch and size + nbytes > BATCH_BYTES:
            scan(batch)
            batch, size = [], 0
        batch.append(key)
        size += nbytes
    if batch:
        scan(batch)

    bad = {k: v for k, v in report.items() if v.get("nonfinite")}
    print(json.dumps({
        "checkpoint": path,
        "tensors": len(report),
        "floating_elements": sum(
            int(torch.Size(v["shape"]).numel()) for v in report.values() if "nonfinite" in v),
        "all_finite": not bad,
        "nonfinite_tensors": bad,
        "tensors_detail": report,
    }, indent=1))
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
