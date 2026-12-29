"""Convert a base HF safetensors model into a model-only torchtitan DCP (step-0).

User decision 2026-12-23: packed legs are 1 h debug-scaling jobs, and 20B runs
must not start from the HF model (six concurrent 20B HF loads took ~1,000 s in
pre-test 9218468, which leaves too little of a 1 h leg for the first save).
prolong_wave.slot() seeds every new base (non-cumulative) run with
<out>/step-0 through seed_initial_checkpoint(), and torchtitan loads MODEL only
from step-0 (CheckpointManager.load: model_only = step == 0).

The conversion repeats CheckpointManager.hf_load() exactly: read the HF
tensors with the model's HuggingFaceStorageReader, map them with the same
state dict adapter (sd_adapter.from_hf), and cast to the model's parameter
dtype (hf_load: loaded.to(target.dtype)). It then checks keys, shapes and dtype
against the model built on the meta device, saves with DCP, reloads the saved
DCP and compares every tensor bit for bit.

Usage (login node, module load frameworks/2026.1.0):
  venv/bin/python -I LongRoPE/convert_base_dcp.py convert --size 20b
  LONGROPE_PROFILE=<20b profile> venv/bin/python -I LongRoPE/convert_base_dcp.py verify --size 20b --repo <LongRoPE torchtitan_repo>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

BASE = Path("/lus/flare/projects/datascience/seonghapark")
# Convert with the YaRN trainer's repo: the LongRoPE repo's model build needs a
# LONGROPE_PROFILE. Both repos share the same Llama3StateDictAdapter and agpt
# spec (identical files, checked 2026-12-23); `verify` checks the LongRoPE model.
YARN_REPO = BASE / "xpu_launcher/xpu_torchtitan/torchtitan_repo"
LONGROPE_REPO = BASE / "LongRoPE/runtime/xpu_torchtitan/torchtitan_repo"
HF = {"2b": BASE / "agpt-2b-v2-256n-step-92859-safetensors",
      "20b": BASE / "agpt-20b-v2-512n-step-4000-safetensors"}
DCP = {"2b": BASE / "agpt-2b-v2-256n-step-92859-dcp",
       "20b": BASE / "agpt-20b-v2-512n-step-4000-dcp"}
WRITER_THREADS = 16


def build(repo, size):
    """(config, model state dict on meta, adapter) exactly as the trainer builds them."""
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(BASE / "LongRoPE/runtime"))
    import torch
    from torchtitan.config import TORCH_DTYPE_MAP
    from torchtitan.config.manager import ConfigManager
    from torchtitan.tools import utils

    cfg = ConfigManager().parse_args(["--module", "agpt", "--config", f"agpt_{size}_yarn",
                                      "--hf_assets_path", str(HF[size])])
    model_config = cfg.model_spec.model
    model_config.update_from_config(config=cfg)
    with torch.device("meta"), utils.set_default_dtype(TORCH_DTYPE_MAP[cfg.training.dtype]):
        model = model_config.build()
    state = model.state_dict()
    if set(state) != {name for name, _ in model.named_parameters()}:
        raise RuntimeError("model state dict has non-parameter entries; a weights-only DCP would not cover it")
    adapter = cfg.model_spec.state_dict_adapter(model_config, str(HF[size]))
    return cfg, state, adapter


def convert(size):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter

    out = DCP[size]
    step0 = out / "step-0"
    if step0.exists():
        raise FileExistsError(f"{step0} exists; remove it first to reconvert")
    cfg, meta, adapter = build(YARN_REPO, size)
    begin = time.monotonic()
    reader = adapter.get_hf_storage_reader(str(HF[size]), False)
    reader.reset()
    metadata = reader.read_metadata()
    hf_state = {name: torch.empty(tuple(md.size), dtype=md.properties.dtype)
                for name, md in metadata.state_dict_metadata.items()}
    dcp.load(hf_state, storage_reader=reader, no_dist=True)
    native = adapter.from_hf(hf_state)
    del hf_state
    loaded_s = time.monotonic() - begin
    if set(native) != set(meta):
        raise RuntimeError(f"key mismatch: missing {sorted(set(meta) - set(native))[:5]}, "
                           f"extra {sorted(set(native) - set(meta))[:5]}")
    for key, target in meta.items():
        if tuple(native[key].shape) != tuple(target.shape):
            raise RuntimeError(f"{key}: shape {tuple(native[key].shape)} != model {tuple(target.shape)}")
        native[key] = native[key].to(target.dtype).contiguous()
    out.mkdir(exist_ok=True)
    step0.mkdir()
    # Stripe the files so hundreds of ranks can read their shards in parallel.
    os.system(f"lfs setstripe -c 8 {step0} 2>/dev/null")
    begin = time.monotonic()
    dcp.save(native, storage_writer=FileSystemWriter(str(step0), thread_count=WRITER_THREADS), no_dist=True)
    saved_s = time.monotonic() - begin
    # Reload what was written and compare bit for bit.
    check = {key: torch.empty_like(value) for key, value in native.items()}
    dcp.load(check, storage_reader=FileSystemReader(str(step0)), no_dist=True)
    bad = [key for key in native if not torch.equal(native[key], check[key])]
    if bad:
        raise RuntimeError(f"reloaded DCP differs in {len(bad)} tensors, e.g. {bad[:5]}")
    digest = hashlib.sha256()
    for key in sorted(native):
        digest.update(key.encode())
        digest.update(native[key].view(torch.uint8).flatten()[:: max(1, native[key].numel() // 4096)].numpy().tobytes())
    record = dict(source=str(HF[size]), checkpoint=str(step0), repo=str(YARN_REPO),
                  config=f"agpt_{size}_yarn", dtype=str(next(iter(meta.values())).dtype),
                  tensors=len(native), parameters=sum(v.numel() for v in native.values()),
                  bytes=sum(v.numel() * v.element_size() for v in native.values()),
                  files=sorted(p.name for p in step0.iterdir()), hf_load_seconds=round(loaded_s, 1),
                  save_seconds=round(saved_s, 1), reload_bitwise_equal=True,
                  sampled_sha256=digest.hexdigest(), torch=torch.__version__,
                  created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (out / "CONVERTED.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "files"}, indent=1))


def verify(size, repo):
    """The other trainer's model must request exactly the keys/shapes/dtypes stored in the DCP."""
    from torch.distributed.checkpoint import FileSystemReader

    _, meta, _ = build(Path(repo), size)
    stored = FileSystemReader(str(DCP[size] / "step-0")).read_metadata().state_dict_metadata
    if set(stored) != set(meta):
        raise RuntimeError(f"{repo}: key mismatch with the DCP")
    for key, target in meta.items():
        md = stored[key]
        if tuple(md.size) != tuple(target.shape) or md.properties.dtype != target.dtype:
            raise RuntimeError(f"{repo}: {key} {tuple(md.size)}/{md.properties.dtype} "
                               f"!= model {tuple(target.shape)}/{target.dtype}")
    record_path = DCP[size] / "CONVERTED.json"
    record = json.loads(record_path.read_text())
    record.setdefault("verified_repos", [])
    if str(repo) not in record["verified_repos"]:
        record["verified_repos"].append(str(repo))
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{repo}: {len(meta)} tensors match the DCP metadata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("convert", "verify"))
    parser.add_argument("--size", choices=tuple(HF), required=True)
    parser.add_argument("--repo", default=str(YARN_REPO))
    args = parser.parse_args()
    if args.action == "convert":
        convert(args.size)
    else:
        verify(args.size, args.repo)
