# Historical 14-stage LongRoPE preparation (superseded)

Archived description of the earlier, unsubmitted preparation. Its commands and
implementation claims do not describe the current runtime; see [README.md](README.md)
for the approved two-model ProLong-128k scope and the current setup. The paths below
are from when this tree lived at `xpu_launcher/longRoPE/` (now `../LongRoPE/`), and
`VALIDATION.json` no longer exists.

## Status and scope

Prepared for **2B and 20B**, with the same 14 training stages as the YaRN
sweep: shared 16k, independent 32k/64k/128k, cumulative 32k/64k/128k,
for each model size. Every stage targets 400 optimizer steps, with
permanent DCP and verified HF exports at steps 50, 100, ..., 400:
**112 exports**. Recovery checkpoints remain every 10 steps, retaining the
latest three plus permanent 50-step milestones.

**No LongRoPE PBS job has been submitted. No searched factor vector,
LongRoPE-trained model, or measured model PPL/accuracy exists yet.**
The original YaRN code, checkpoints, exports, MMLU and PPL jobs are untouched.
CPU-only numerical tests use synthetic profiles, not claimed research results.

All new code, profiles, logs, caches and results live beneath this directory.
Original model weights, PG19 files, installed environments and the evaluation
harness are read-only inputs/dependencies; large model weights are referenced,
not duplicated. `SOURCE_SNAPSHOT.json` records the working launcher snapshot
before the LongRoPE-specific edits, including existing recovery fixes.
The TorchTitan license is preserved in the runtime checkout.

## Which LongRoPE implementation?

This is the **HF/Phi-3/vLLM-compatible LongRoPE variant**, not LongRoPE2 and
not a claim to reproduce every part of the original 2M-token paper.
It replaces YaRN's frequency ramp and logarithmic temperature with:

```
inverse_frequency[i] = 1 / (factor_vector[i] * theta ** (2*i / head_dim))
attention_amplitude = sqrt(1 + log(target_length / 8192) / log(8192))
```

The amplitude scales both Q and K. The original theta is retained:
2B = 50000, 20B = 500000. Both models have head dimension 128, so each
`long_factor` / `short_factor` vector contains **64 entries**.
The extension ratios are 2, 4, 8, 16 for 16k, 32k, 64k, 128k.

- `long_factor` is selected by validation-NLL evolutionary search.
- `short_factor` is fixed at all ones, not searched.
- `retained_tokens=0`: the paper's additional unscaled-prefix-token search is
  **not implemented**. Native HF/vLLM LongRoPE does not encode that parameter.
- Short-context factor readjustment and the paper's 256k -> 2M extension
  are **not implemented**. The requested 16k -> 128k cumulative experiment
  reuses the preceding LongRoPE-trained checkpoint instead.
- A uniform vector is a legitimate candidate, not an accepted result until
  evaluated. Training refuses missing or unsearched profiles.

HF chooses the short/long vector from the requested sequence length.
The installed vLLM chooses from the **serving cap**: caps <=8192 use short
factors, larger caps use long factors even for short prompts. This avoids
changing the positional basis of cached keys mid-generation. Both branches
and amplitudes were checked against the actual installed implementations.
Comparisons must record this serving-cap distinction.

## Parameter search and data separation

`search.py` uses **PG19 validation only**, never PG19 test, for optimization.
Default settings: seed 1234, population 8, generations 8, two elites,
four distinct validation books, and monotone dimension-wise factors bounded
between 1 and `target_length/8192`. Initial candidates include uniform
interpolation, no interpolation, and random non-uniform vectors. Later
generations use crossover and multiplicative mutation. In cumulative stages,
the inherited LongRoPE vector is rescaled for the new target as an initializer.

Each calibration sample is the first `target_length-2` original tokens of
a sufficiently long book, preceded by one BOS/EOS likelihood-prefix token.
One generation slot is reserved for vLLM prompt-logprob execution, matching
the evaluation harness's rolling-window convention.
All target tokens are scored exactly once. The metric is corpus-weighted
mean token NLL; books are not concatenated. Default four-book sampling was
chosen after checking the actual validation set: at 128k, only seven books
were long enough for the 2B tokenizer, so the initial eight-book setting was
infeasible. A larger requested sample count fails explicitly, never shrinks
silently or falls back to test data.

Calibration files for the eight original-model stages have been prepared.
Cumulative-stage calibration is prepared after its verified parent exists.
Exact token IDs and tokenizer hashes are saved in
`experiments/post50/search/STAGE/calibration.json`;
`CALIBRATION_PREPARED.json` records actual counts. Tokenizer regex warnings
from the existing assets are not silently "fixed": the frozen tokenizer
is used consistently for comparison with existing experiments.

Candidate evaluation uses a separate vLLM subprocess, BF16, TP=1 for 2B
and TP=4 for 20B, 4096-token chunked prefill, batch size 1, and an isolated
model-config view. Parent weights/configs are never edited.
Each completed document's NLL is checkpointed. Search resumes after a
2700-second budget and halts after three timed-out allocations without
document progress. Resuming with changed settings, tokenizer, source
checkpoint or calibration fails explicitly.

Accepted profiles bind the stage, geometry, target, original source path,
source config/weight-file metadata and validation score. The source binding
is a metadata fingerprint, not a bytewise hash of all weight tensors.
Search state, candidate configs, scores, partial progress and logs remain
under `experiments/post50/search/`.

## Training, export and recovery

- `runtime/post50.py`: serial search -> training -> milestone export controller.
- `runtime/job_agpt_post.sh`: isolated copy of the tested training launcher.
- `runtime/.../models/common/longrope.py`: actual training RoPE implementation.
- `runtime/.../models/agpt/model.py`: swaps every layer to LongRoPE **after**
  sequence-length overrides. The existing `_yarn` flavor names are retained
  only to reuse architecture/optimizer/parallelism settings; the runtime
  RoPE class is `LongRoPE`, not YaRN.
- `runtime/dcp_to_hf.py`: uses the same LongRoPE config subclass; HF/Meta Q/K
  weight permutation is preserved.
- `runtime/longrope_profile.py`: schema, source validation and HF metadata.
- `verify.py`: actual TorchTitan cache vs HF long/short frequency/amplitude check.

Independent stages start from original weights. Cumulative stages start
from the preceding **verified LongRoPE step-400 HF export**. Within a stage,
the existing DCP mechanism restores optimizer/dataloader/training state.
The existing NaN watchdog, quarantine, HALT and standard retry policy remain;
there is no unlimited-NaN-retry marker. 20B compile remains disabled.
Memory behavior and XPU convergence have not been verified for LongRoPE.

Training/export: `debug-scaling`, four nodes, one hour.
Search: `debug`, one node, one hour; up to four XPU tiles for 20B.
No capacity queue is used. All stages remain serial.

Only after explicit authorization to execute, the starting command is:

```bash
module load frameworks/2026.1.0
export LONGROPE_ROOT=/lus/flare/projects/datascience/seonghapark/xpu_launcher/longRoPE/experiments/post50
export PYTHONPATH=/lus/flare/projects/datascience/seonghapark/xpu_launcher/longRoPE/runtime
/lus/flare/projects/datascience/seonghapark/venv/bin/python \
  /lus/flare/projects/datascience/seonghapark/xpu_launcher/longRoPE/runtime/post50.py start
```

**This command submits PBS jobs; it has not been run.**
Do not rerun `prepare.py`: it is a one-time snapshot creator, not a runtime
reset command, and refuses to overwrite a completed source snapshot.
Use a new experiment root rather than overwriting accepted profiles.
For failure investigation, inspect the experiment's root/run HALT,
`state.json`, `submissions.jsonl`, search state and candidate logs.
Do not clear HALT or NAN_HISTORY without diagnosing and authorizing a retry.

## Evaluation

`evaluation/` is separate from the live YaRN evaluator. After all 112 HF
milestones have been verified, its preparation command (no submission) is:

```bash
module load frameworks/2026.1.0
export PYTHONPATH=/lus/flare/projects/datascience/seonghapark/llm_evaluation/lm-evaluation-harness
/lus/flare/projects/datascience/seonghapark/llm_evaluation/.venv-post2b/bin/python \
  /lus/flare/projects/datascience/seonghapark/xpu_launcher/longRoPE/evaluation/prepare.py \
  /lus/flare/projects/datascience/seonghapark/xpu_launcher/longRoPE/experiments/post50
```

This creates 102 hourly-chain plans, **9582 shards**: two model sizes, 17 model-series
selections each (baseline once, eight steps x direct/accumulated), and three
evaluation suites. Shared 16k is evaluated once per step.

1. Standard eight tasks, LongBench four tasks and RULER 13 tasks, including NIAH.
2. MMLU: all 57 subjects, 5-shot; 114 model-level shards.
3. PG19/WikiText full-test rolling **token perplexity**, 4k/8k/16k/32k/64k/128k,
   capped by each model's trained length; 1080 model/corpus/window shards.

Baselines use the **unchanged original configs**, including the pre-existing
20B YaRN metadata warnings. They are references, not LongRoPE checkpoints.
Interpret that baseline caveat rather than silently repairing an input model.
All trained LongRoPE checkpoints must match their saved profiles.
PPL resets at document boundaries, scores each token once in rolling windows
of `serving_cap-2`, and uses `exp(total_NLL / total_target_tokens)`, not the
average of document perplexities. WikiText is too short to establish true
32k-128k retrieval/retention, so PG19 carries the long-PPL evidence.

Evaluation uses `debug`, one node, TP=1/4 for 2B/20B. It is not automatically
submitted by training completion: execution requires separate authorization.
Each job's results, CSV and PNG/PDF plots stay inside the sweep tree.
`evaluation/report.py SWEEP_ROOT` collects a joint CSV retaining model size,
mode, step, task and input-window columns; DONE requires every plan complete.

## Validation and sources

Training-venv tests:
`python -I -m unittest discover -s . -p 'test_longrope.py'`.
Evaluation-venv tests:
`python -I -m unittest discover -s . -p 'test_vllm_longrope.py'`.
Run both from this directory after loading `frameworks/2026.1.0`.
The evaluation venv does not include TorchTitan's `tyro`/`spmd_types`; use the
existing training venv for TorchTitan tests rather than installing into it.
See `VALIDATION.json` for the recorded verification and execution status.
No GPU search, distributed training, GPU inference or measured quality
validation has been performed.

References (implementations inspected, not vendored from Microsoft):

- [LongRoPE official repository](https://github.com/microsoft/LongRoPE)
- [LongRoPE paper, ICML 2024](https://arxiv.org/abs/2402.13753)
- [HF RoPE parameter documentation](https://huggingface.co/docs/transformers/main/en/internal/rope_utils)
- [LongRoPE2, a separate algorithm not implemented here](https://arxiv.org/abs/2502.20082)
