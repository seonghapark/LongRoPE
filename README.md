# aGPT long-context training: YaRN and LongRoPE, 2B/20B to 128K

Continued pretraining of the original aGPT 2B and 20B models on Aurora (XPU, PBS)
with two RoPE extensions: **YaRN** and **LongRoPE**. LongRoPE here means
per-frequency factors plus a retained original-RoPE prefix; it is not LongRoPE2.
Training runs on PG19 first, then on ProLong.

- YaRN trainer: `../xpu_launcher/xpu_torchtitan/` (forked torchtitan). LongRoPE
  trainer: `runtime/xpu_torchtitan/`. Every trainer fix must go into both copies.
- [HISTORY.md](HISTORY.md) holds the detailed log, evidence and backups behind every
  decision below. [LEGACY_POST50.md](LEGACY_POST50.md) describes the superseded
  14-stage preparation.
- Backups follow `<file>.bak_YYYYMMDD_<reason>`. The full history up to 2026-12-16
  (per-experiment details, trace formats, conversion incidents) is in
  `README.md.bak_20261216_condense`; this file before its 2026-12-29 reorganization is
  `README.md.bak_20261229_docs`.
- Times are UTC. "User" marks a decision made by the user.

## Contents

- [Current setup](#current-setup-2026-12-29)
- [Key outcomes since 2026-12-23](#key-outcomes-since-2026-12-23)
- [Operations](#operations)
- Controller (`prolong_wave.py`): [capacity chain](#capacity-chain),
  [packed jobs](#packed-jobs-prolong_wavepy-root-run---packed),
  [cumulative chains and the combined job](#cumulative-chains-and-the-combined-job)
- [Required trainer fixes](#required-trainer-fixes-both-trainers),
  [20B measurements](#20b-measurements-2026-12-1317)
- [LongRoPE method](#longrope-method), [Data](#data),
  [Environment, tests, evaluation](#environment-tests-evaluation),
  [Earlier experiments](#earlier-experiments-superseded-details-in-the-backup),
  [Sources](#sources)

## Current setup (2026-12-29)

| Item | Setting |
|---|---|
| Roots | PG19 `experiments/pg19_capacity_4x16_400_20261213`: all 18 base runs `clean` at step 400 (2026-12-26). ProLong `experiments/prolong_swwmix_4x16_400_20261217`: base runs in progress. Cumulative chains: coordinator `experiments/cumulative_pg19_prolong_20261217`, started once both roots have no pending base slot. |
| Schedule | 400 optimizer steps x 4,194,304 input-token positions per stage, 8 ranks/node with gradient accumulation; slot 2g is YaRN, 2g+1 LongRoPE. |
| Legs | `debug-scaling`, 1 h, chained with `afterok`; `packed.nodes` 256, each lease = the pending slots' total. One running + one queued job per user, so one root's chain runs at a time. |
| Initial weights | Base runs: model-only base DCP (`step-0` symlinks). 20B 32K: HF (`HF_INIT_STAGES`). Chain stages: the parent's step-400 DCP. |
| Saves | Permanent 50-step milestones; between them a save every `checkpoint_interval` steps counted from the last milestone. PG19 15 (first save 10), ProLong 10 (first save 5). |
| Trainer env (`prolong_serial.training_command`) | `AGPT_FSDP_TP_SYNC=pre_stream`, `AGPT_SKIP_NONFINITE=1`, `MPIR_CVAR_PROGRESS_TIMEOUT=1800`, `AGPT_CP_ROTATE_METHOD` `alltoall` for 20B (`allgather` for 2B). |
| ProLong data path | `text` column only plus row prefetch (`AGPT_PROLONG_FAST_FETCH=0` restores the old path). |
| Failures | A crashed slot is relaunched once in the leg if >= 40 min remain. A run fails after 3 consecutive attempts without a new DCP that crashed or never logged a step (`stalls`), after a non-finite step without a skip line, or after more than `MAX_NONFINITE_SKIPS` (5) NaN skips in one attempt. |
| NaN tracing | `plan.json` `grad_diag_runs` (grad + loss diag) and `loss_diag_runs` (loss diag only, CP2 stages); YaRN runs only. See [Operations](#operations). |

## Key outcomes since 2026-12-23

Details, evidence and backups: [HISTORY.md](HISTORY.md#since-2026-12-23).

- **Legs.** On 12-23 the prod legs (~144 h waiting in `small`) were replaced by 1 h
  `debug-scaling` legs. ProLong went first from 12-23 20:20Z, was held for the SIGSEGV
  work, and resumed on 12-26 19:15Z after the PG19 base sweep finished (12-26 19:07Z).
  A 96-node PG19 lease was tried and reverted on 12-25.
- **20B CP2 SIGSEGV fixed with `pre_stream`.** `fsdp_tp_sync` "pre" called the
  device-wide `torch.xpu.synchronize()` before each TP-Partial norm-grad redistribute;
  with CP 2 (20B 32K, cumulative 32K) this caused a use-after-free of a Unified Runtime
  queue handle in SYCL `submit_barrier` on the FSDP all-gather stream (8/9 production
  attempts and 3/3 16-node repros crashed at the first step boundary). `pre_stream`
  synchronizes only the current stream, which still fixes the TP race (0/10 divergent
  runs vs 5/5 without a sync) and has run in production since 12-24.
- **Initial weights and saves.** Base runs load a model-only base DCP
  (`convert_base_dcp.py`, checked bit for bit; loads 129-195 s versus 787-946 s for HF),
  except 20B 32K, which loads HF. Saves restart their interval at every 50-step
  milestone, and an early first save lets a slow first leg still leave a DCP.
- **NaN steps.** 20B TP4 runs get sudden NaN steps (~0.8% of steps at CP4, ~0.1% at
  CP1/CP2, rare for 2B). Replays of the same data are finite: not data, not divergence,
  not one bad node. `AGPT_SKIP_NONFINITE=1` skips such updates since 12-24. Two traced
  events started in one TP group at the very start of backward (loss -> `lm_head`); the
  second, traced with `lm_head` watched, first appeared in the logits gradient of the
  fused cross-entropy backward while forward and loss were finite. The suspects are the
  saved `log_probs` (overwritten before backward) or `grad_output`; the backward loss
  check (`saved_changed`) is armed to tell them apart on the next capture.
- **ProLong speed.** The slow first ProLong leg was Lustre contention on the base-DCP
  load (~1,241 s at 192 nodes; addressed by the early first save). Slow steps were
  random, GIL-held Arrow row reads; the fast fetch cut the 2B 128K fetch from 61.5 s to
  4.0 s per step.

## Operations

- **Restart a stopped chain:** set `next_job` in the root's `summary-packed.json` to the
  new job id (a leg refuses any other id), then submit its `successor_command` without
  `-W depend` (or hold, qsub, set `next_job`, release). A successor qsub is refused while
  another job of the user is queued (`submission_error`, after 8 retries 15 s apart).
- **NaN tracing:** list YaRN runs (`yarn/<stage>`) in a root's `plan.json`.
  `grad_diag_runs` sets `AGPT_GRAD_DIAG=1`, `AGPT_GRAD_DIAG_DIR=<run>/grad_diag<attempt
  suffix>` and `AGPT_LOSS_DIAG=1` (`<run>/loss_diag/`). `loss_diag_runs` sets only
  `AGPT_LOSS_DIAG=1`; use it for CP2 stages, because `GradDiag.flush()` calls the
  device-wide `torch.xpu.synchronize()` once per step. LongRoPE runs cannot be traced
  (no `tools/grad_diag.py` and no backward loss check in its trainer). Chain stages are
  covered because `chain_slot()` trains through `train()` with its own root's plan.
  Analysis: `diagnostics/nan_graddiag_20261227/find_nan_origin.py <grad_diag dir> [step]`
  or `find_nan_origin.py <run>/loss_diag [step]`. Cost: tps within 1-2%, ~0.75 GB of
  `grad_diag` per 256-rank leg.
- **Where to look:** per leg `summary-packed[-JOB].json` (exit codes,
  backfilled/deferred/pending/failed slots, `next_job`), `allocation-packed-JOB.json`,
  `logs/slot{NN}-JOB.{log,hosts}`, `submissions-packed.tsv`; per run
  `train-<jobid>.log` (resumed legs) or `train.log`, and `result.json`.

## Controller (`prolong_wave.py`)

### Capacity chain

The original mode: 8 groups of 2 slots in capacity jobs. Not used for these roots since
2026-12-17 (unfinished slots moved to packed jobs).

- **Preparing a root:** `prolong_wave.py ROOT prepare --capacity --dataset PG19`; set
  `milestone_count: 8` in each method's `plan.json` (permanent DCPs at steps 50..400);
  in the root plan set 8x2 `groups` and `on_success` (ProLong experiment and
  `cache_job`). The launcher refuses existing runs, so a failed root cannot be
  resubmitted: prepare a fresh one.
- **Save interval history:** every 5 steps until 2026-12-18; then only at the
  milestones (`prolong_serial.CHECKPOINT_INTERVAL = 50`, user); 15 from each milestone
  since 12-23; per-root `checkpoint_interval` / `first_save_step` since 12-25
  ([Current setup](#current-setup-2026-12-29)).
- **Submitting:** `qsub job_prolong_wave.sh` with `PROLONG_WAVE_ROOT=ROOT
  PROLONG_WAVE_GROUP=g`, groups 0-3 first; each group that finishes clean releases group
  g+4. When all 8 are clean, `handoff()` submits ProLong and records it in
  `handoff.json` (unused since 2026-12-17: ProLong has its own root, see [Data](#data)).
- **Plan fields:** `slot_nodes` `{"2b": 4, "20b": 8}` (a 20B group is a 16-node job);
  `walltime` `11:00:00`, used by `submit_successor`. The leg deadline is the job's stime
  + walltime - 300 s (`allocation_seconds()`).
- **End of a leg:** at the deadline `timeout` stops the trainer; exit code 124 gives
  status `deadline`, which can resume. A successor with the same topology loads the
  latest DCP; its qsub is retried 8 times, 15 s apart. Progress after the last DCP is
  lost (up to 50 steps with the 12-18 schedule). Since 2026-12-18 a leg that ends without
  a new DCP, or a trainer crash, keeps the run `resume_pending` (from its last DCP, or
  from scratch if it has none); it fails after 3 consecutive attempts without a new DCP
  that crashed or never logged a step (`stalls` in `result.json`). A non-finite step
  failed it at once until the 12-24 NaN skip. A LongRoPE search that runs out of budget
  resumes in the next leg; a cumulative stage starts only if at least 1200 s remain.
- **Where to look (groups):** `logs/group{g}-*.pbs.log`, `summary-group{g}[-JOB].json`
  (pending and failed slots, successor) and `submissions-*.tsv`.
- **Queue limits:** capacity: at most 16 nodes per job, walltime <= 168 h,
  `max_queued=5` and `max_run=2` per user (held jobs count); prod: at least 256 nodes per
  job; debug-scaling: up to 256 nodes and 1 h, 1 running plus 1 queued job. A site hook
  refuses `qalter` of walltime or size. While 5 jobs are queued, an automatic successor
  qsub is rejected.
- **World size is fixed per stage:** dataloader resharding is unsupported, so a stage
  keeps its world size until it finishes; `train()` refuses to resume a run on a world
  size other than its `launch_topology`.

### Packed jobs (`prolong_wave.py ROOT run --packed`)

Since 2026-12-16 one large PBS job runs many slots of a fixed-schedule root at once.

- **Plan fields:** `stage_nodes` sets nodes per slot by stage tag (4/8/16/32/64; 32 and
  64 only in packed jobs) and falls back to `slot_nodes`. `packed` is `{"queue",
  "nodes", "walltime", "slots": [priority order]}`. Tokens/step are unchanged; only GAS
  changes (20B 128K at 64 nodes: FSDP 32, GAS 1).
- **Submitting:** `qsub -q prod -l select=256 -l walltime=12:00:00 -v
  PROLONG_WAVE_ROOT=ROOT,PROLONG_WAVE_PACKED=1 job_prolong_wave.sh` (now `debug-scaling`
  and 1 h, from `packed`). `PROLONG_WAVE_DRY_SUCCESSOR=1` records the successor qsub
  instead of running it.
- **Slot selection:** slot state comes from each run's `result.json`. A leg launches the
  started slots first, then new slots in plan order while hosts remain; the rest are
  deferred.
- **Backfill:** when a slot finishes clean, its hosts start deferred slots if at least
  40 min remain. Hosts of failed slots stay idle for the rest of the leg.
- **Crash resume (2026-12-18):** a slot whose trainer crashed exits 76 (`CRASHED`). If at
  least 40 min remain it is relaunched once on the same hosts from its last DCP
  (`logs/slot{NN}-JOB-r1.log`, `train-JOB-r1.log`, `retried_slots` in the summary); after
  a second crash its hosts stay idle and it continues in the next leg. A run killed or
  crashed after its final DCP counts as clean (`clean_despite_exit_code`). To simulate a
  dead rank use SIGKILL: a SIGSEGV sent with `kill` is caught by a runtime handler.
- **Continuation:** pending slots continue in one `afterok` successor with the same
  queue and walltime. Since 2026-12-17 its lease is only what the pending slots need
  (`lease_nodes`: their total, at most `packed.nodes`, at least 256 in prod).
- **Exclusivity:** the packed job holds `logs/packed.lock` and the locks of the groups
  it covers; a capacity group job refuses slots listed in `packed`. Packed jobs never
  hand off to ProLong.
- **ProLong cache guard (2026-12-17):** for a ProLong root, `run --packed` refuses to
  start without `CACHE_READY.json`, or when that file names a different data path than
  the plan's `data_path`.
- **Receipts:** `allocation-packed-JOB.json`, `summary-packed[-JOB].json`,
  `logs/slot{NN}-JOB.{log,hosts}` ([Operations](#operations)).
- Pre-tests: [HISTORY.md](HISTORY.md#controller-validation-pre-tests-and-checks).

### Cumulative chains and the combined job

User decision 2026-12-17: add the cumulative stages to both PG19
(`pg19_capacity_4x16_400_20261213`) and ProLong (`prolong_swwmix_4x16_400_20261217`) and
run them in one job sized at the minimum lease (256 nodes) with all nodes used.

- **Chain slots** (`prolong_wave.CHAIN_SLOTS`, ids after the 16 base slots; capacity
  groups never own them):

  | Slot | Method | Stages (each starts from the previous one) | Nodes |
  |---|---|---|---|
  | 16 | YaRN | 2B cum 64K -> cum 128K (parent: 2B cum 32K of slot 0) | 64 |
  | 17 | LongRoPE | same (parent: slot 1) | 64 |
  | 18 | YaRN | 20B cum 32K -> 64K -> 128K (parent: 20B 16K of slot 8) | 64 |
  | 19 | LongRoPE | same (parent: slot 9) | 64 |

  Node counts are plan `stage_nodes` (`2b_cumulative_*` 64, `20b_cumulative_*` 64); a
  chain uses one node count for all its stages and keeps its hosts.
- **2B chains in the packed legs** (user 2026-12-17): slots 16/17 are at the end of each
  root's `packed.slots`. They start only once their parent (2B cum 32K) is clean,
  possibly later in the same leg, and only on hosts the base slots leave idle (base
  slots are placed first; backfill gives a chain hosts only when no base slot is
  waiting). Successors and their lease depend on base slots only (`pending_slots`);
  unfinished chains are listed in `chain_pending_slots` and continue in a base successor
  if there is one, else in the combined job. A chain whose parent failed is dropped. A
  running chain keeps the leg alive until it ends. (12 h-leg plan: both chains fit the
  128 hosts freed when 20B 128K ends, ~3.6 h into leg 2, and end before the last 20B
  slot, ~9.3 h.)
- **Scheduler loop fix (2026-12-17):** packed and combined legs release and backfill
  before checking for running workers, so deferred slots still start when the last
  running ones finish together.
- **Per stage** (`chain_slot`): export the parent at step 400 on one host (aux; skipped
  if `VERIFIED.json` exists); for LongRoPE, search the stage profile; train 400 steps. A
  phase that does not fit the rest of the leg returns RESUME (export needs 15 min for
  2B / 40 min for 20B, search 10 min, training 20 min for 2B / 40 min for 20B). Receipts:
  `<root>/<method>/logs/chain-<stage>.json` and `chain-<stage>-{export,search}-JOB.log`.
  A per-slot lock prevents double runs.
- **Initial weights from the parent DCP (user 2026-12-17):** `seed_initial_checkpoint`
  fills `<run>/checkpoint/step-0` with symlinks to the parent's step-400 DCP files, and
  torchtitan loads only the model from a step-0 checkpoint, each rank reading its own
  shard. Reason: combined pre-test 9223681 loaded the fp32 HF export (78 GB) on every one
  of 512 ranks in 22.5 min, one rank never finished, and the others hit the MPI progress
  timeout. `step-0` is created after `training_command`, because its `stage_seed()`
  refuses a new sampling seed once a checkpoint exists (found by equivalence test
  9225176). The export is still made (config, tokenizer, LongRoPE search source,
  evaluation). `step-0` is never purged and only holds links. Receipt:
  `<run>/INIT_CHECKPOINT.json`.
- **MPI progress timeout (user 2026-12-17):** training sets
  `MPIR_CVAR_PROGRESS_TIMEOUT=1800` (site module default 600 s), so one rank that
  finishes loading late does not abort its slot; it applies to every slot launched after
  2026-12-17 ~21:10Z.
- **Parallel LongRoPE search:** chain slots pass their first 8 hosts
  (`PROLONG_SEARCH_HOSTS`). The driver stays on the mom node and starts each candidate's
  `score.py` with `mpiexec` on its own host (same TP/affinity as before). Candidates in a
  generation are independent, so the profile equals the sequential loop's; a generation
  of 6-8 candidates takes one round instead of 6-8 (20B 128K: ~8.4 h sequential before).
  The 2B cum 32K search inside slots 0/1 stays sequential.
- **Combined job:** coordinator `experiments/cumulative_pg19_prolong_20261217`
  (`plan.json`: roots, queue, nodes 256, walltime, slot priority 20B LongRoPE, 20B YaRN,
  2B LongRoPE, 2B YaRN; prod 12 h until 2026-12-23, now `debug-scaling` 1 h).
  `prolong_wave.py COORD combined` (job env `PROLONG_WAVE_ACTION=combined`) runs the
  chain slots of all roots in plan priority while hosts remain (20B first even if a 2B
  chain started in a packed leg): the four 20B chains fill all 256 nodes, and a leftover
  2B chain backfills a freed 64-host block. A chain is eligible once its first parent
  trained clean. Successors are `afterok` with lease `lease_nodes` of the pending chains
  (prod: 256). Receipts: `allocation-combined-JOB.json`, `summary-combined[-JOB].json`.
- **Kickoff:** each root's plan has `"combined": "cumulative_pg19_prolong_20261217"`.
  When a root's packed leg ends with nothing pending, `kickoff_combined` submits the
  combined job once every root's `summary-packed.json` has no pending slots (receipt
  `kickoff.json`; a failure is recorded as `combined_kickoff_error` in the root summary
  and does not change the leg's exit code). Manual: `prolong_wave.py COORD kickoff`.
- Estimates, checks and backups: [HISTORY.md](HISTORY.md#controller-validation-pre-tests-and-checks).

## Required trainer fixes (both trainers)

1. **8 ppn barrier (2026-12-11).** The rank-0-first tokenizer load uses
   `torch.distributed.barrier(device_ids=[self.device.index])`. A bare barrier picked
   `xpu:(rank % 12)`, which is wrong at 8 ppn: it created an extra communicator, and the
   DCP HF-load all_gather hung.
2. **TP-Partial grad race (2026-12-12/13).** `AGPT_FSDP_TP_SYNC`
   (`torchtitan/tools/fsdp_tp_sync.py`, set by `prolong_serial.training_command`)
   synchronizes before FSDP2 redistributes the TP-Partial norm grads. Without it, the
   2-rank XCCL all-reduce can read the partner's grad before its kernel finishes: that
   left garbage in `attention_norm` grads at steps 1-2 (15/36 runs), and every earlier
   TP2+SP run had ~1% TP-partner divergence afterwards. The first mode, `pre`
   (`torch.xpu.synchronize()`, +0.4 s/step), crashed 20B CP2 runs; since 2026-12-24
   production uses `pre_stream` (current stream only). Evidence:
   `diagnostics/step1_inf_20261211/`, `diagnostics/tpsync_stream_20261224/`.
3. **No trainer time limit (2026-12-16).** `training.max_duration_hours` is removed from
   `configs.py` and `trainer.py`. Its default of 4.0 was never overridden: it stopped
   g0's 11 h leg at 4.01 h, and both slots ended failed. Legs now end only at the PBS
   deadline, through `timeout`; passing `--training.max_duration_hours` is an argument
   error. Backups: `*.bak_20261216_maxduration`.
4. **Handoff with a purged cache job (2026-12-13).** `finished_job_status()` treats
   `qstat: Unknown Job Id` as finished. A purged cache job is accepted only if
   `CACHE_READY.json` names that exact job.

Diagnostic switches stay off in production: `AGPT_GRAD_PROBE`, `AGPT_GRAD_DIAG`,
`AGPT_LOSS_DIAG`, `AGPT_NAN_DIAG`, `AGPT_DIAGNOSTIC_STOP_STEP`,
`AGPT_DIAGNOSTIC_SAVE_INITIAL_DCP`. Exception: runs listed in a root's `plan.json`
`grad_diag_runs` get `AGPT_GRAD_DIAG=1` and `AGPT_LOSS_DIAG=1`, and runs in
`loss_diag_runs` get `AGPT_LOSS_DIAG=1` only (backward NaN trace).

Known XPU noise, not fixed: see
[TP4 run-to-run differences](HISTORY.md#tp4-run-to-run-differences-2026-12-2122-closed-without-a-fix).

## 20B measurements (2026-12-13..17)

- **Packed pre-test** (job 9218468, 8 ppn, median s/step; with interval-5 saves in
  parentheses): 128K on 64 nodes (GAS 1) 117 (133), memory 53.3 GiB (83%); 64K on 32
  nodes (GAS 4) 166 (179); 32K on 16 nodes (GAS 8) 177 (185); 16K on 16 nodes (GAS 8,
  LongRoPE) 166 (179), memory ~30 GiB (47%). HF load ~1000 s with four concurrent 20B
  loads. DCP save 31-40 s on 16 nodes, 67-103 s on 32-64 nodes. All are slower than
  linear scaling from 4/8 nodes, mostly because of the saves.
- **Step time on 4 nodes x 8 ppn** (job 9198653): 550 / 680 / 1206 / ~1755 s per step
  at 16K / 32K / 64K / 128K. A DCP save takes 15-35 s (~232 GB each); HF load 7-9 min;
  peak memory 34-36 GiB at 16K-64K.
- **128K memory:** out of memory in step 2 on 4 nodes; fits on 8 nodes with the default
  CE (job 9199036): 53.8 GiB (84%), ~890 s/step. Chunked CE (`agpt_20b_yarn_chunkedce`)
  gives NaN loss and grads from step 1, so do not use it.
- **HF loading:** concurrent 20B HF loads are slow: 451 s, against 128 s for a load
  running alone (job 9214224). Stripe count has not been shown to matter.
- **Bad node:** `x4615c2s6b0n0` (GPU tiles 0-3) produced a NaN in November (job
  9110261); avoid it.

## LongRoPE method

- **Frequencies:** non-retained positions use
  `inv_freq[i] = 1 / (factor[i] * theta^(2i/head_dim))`. theta is 50000 for 2B and
  500000 for 20B; head_dim is 128, with 64 factors. At 128K the extension ratio is 16
  and the amplitude is `sqrt(1 + log 16 / log 8192)`.
- **Retained prefix:** positions `p < retained_tokens` use the original RoPE frequency
  and amplitude. The prefix length (0, 1, 4, 16, 64 or 256) is searched jointly with
  monotone factors in [1, 16]: population 8, 8 generations, seed 1234, 2 elites. Short
  factors stay 1. This is a bounded search, not the paper's full recipe.
- **Search calibration:** PG19 validation, four long books re-tokenized for each source
  model. Each profile is bound to the source fingerprint and the search settings. The
  search runs on one node.
- **Runtime compatibility:** stock HF/vLLM LongRoPE ignores retained tokens. Load
  exports only with `runtime/modeling_longrope.py` (`trust_remote_code=True`) or with
  vLLM `worker_cls=longrope_vllm.RetainedXPUWorker`; never with plain
  `LlamaForCausalLM` or the default vLLM worker. `verify.py` checks the training caches
  against the HF implementation. vLLM uses short factors for serving caps <= 8192.

## Data

- **PG19:** the local train split, as flat `data/train-*.parquet`; a disk-backed
  map-style dataset, so resume restores the exact position.
- **ProLong sww 64K+512K mix (the ProLong stage since 2026-12-17):**
  - **Source:** `/flare/AuroraGPT/sww/Prolong_Datasets/text/{64K,512K}/<subset>/procNN-64.parquet`,
    sww's decoded copy of `princeton-nlp/prolong-data-64K` (rev `1447128c`) and `-512K`
    (rev `0bb2becd`). One row is one Princeton `indices` span, i.e. one document; rows
    are never merged.
  - **Conversion:** `prepare_sww_mix.py` (steps `keys`, `convert`, `finalize`), run by
    `job_prepare_sww_mix.sh` (debug, 2 nodes; resumable per source file; resubmits
    itself up to 4 times). Training copy: `experiments/data_prolong_swwmix_20261217`
    (`manifest.json` kind `sww_prolong_mix`, 22 subsets; `_work/` holds per-file
    receipts and the old held-out keys). **Test set** (rows excluded from training, with
    release, source position and the excluding rule):
    `/flare/AuroraGPT/seonghapark/prolong_swwmix_test_20261217`, with its own
    `manifest.json`; only the test set is there because the AuroraGPT project quota had
    ~4 TB left. Each source file is read once into memory and its sha256 recorded,
    because another user owns these files.
  - **Decisions (2026-12-17):**
    - dclm-baseline (64K only; 6.44B Llama tokens; not in the 64K README recipe) is
      excluded. 64K (10 subsets, 30.58B tokens) and 512K (12 subsets, 30.55B) are
      concatenated as is (~50:50 by tokens) with one global shuffle.
    - The PPL corpus stays the old 201,161 held-out documents. A row of either release
      goes to the test set if sha256(text) % 100 == 0, if sha256(text) is an old
      held-out id, or if its sha256 with all whitespace removed matches an old held-out
      document.
    - Cross-release duplicates are kept (tulu ~97%, dolmawiki ~30%, fineweb-edu ~10%).
    - tuluv2 text is rebuilt from `messages` in the old form,
      `''.join((role + '\n\n' if role else '') + content)` (99.99% equal to the old
      conversion); sww's `text` adds a newline at every end of turn.
    - Empty and whitespace-only rows are dropped. The 39 records that sww repaired
      (`recovered_indices`) are kept; the old conversion dropped them.
  - **Checks:**
    - A smoke run matched the old 512K textbooks exactly: 464 documents, 217,943,157
      aGPT tokens, same ids.
    - `finalize` writes the training manifest only if that still holds, at least 99.9%
      of the old PPL documents are in the test set, and no training row equals a test
      row; otherwise it leaves `_work/manifest.rejected.json`.
    - **Train/test overlap:** exact duplicates cannot straddle the split, because every
      rule is a function of the text. A whitespace variant of a test row that is not an
      old held-out document could, so `finalize` re-reads every training file and moves
      such rows to `TEST/_moved/` (`stripped_match` true); it also checks each file's
      sha256 against its receipt.
    - **Not covered (accepted by the user 2026-12-17):** a long held-out document can
      appear in the other release cut at different boundaries (e.g. a 64K window of a
      512K test book). Those fragments have different text and can be in training
      (textbooks: 6/6 held-out documents have such fragments); removing them would need
      n-gram decontamination.
    - First full run (job 9223000, before the overlap step): 40,210,107 training
      documents, 406,096 test rows (381,591 unique), all 201,161 old PPL documents in
      the test set, 64K share 50.02% (Llama tokens) / 50.04% (aGPT). After the overlap
      step (job 9223103): 36 whitespace duplicates moved, exact overlap 0; final
      40,210,071 training documents, 63.88B aGPT tokens, 406,132 test rows.
  - **Code** (backups `*.bak_20261217_swwmix`): `validate_data` accepts kind
    `sww_prolong_mix`; test files are resolved against `heldout.root`. The data root is
    set per experiment in plan.json `data_path`, written by `prolong_wave.py ROOT prepare
    --data-path DATA`; `prolong_serial.prolong_data()` reads it for the training command
    and the cache job (without it, the old 512K conversion is used). The trainer is
    unchanged. Tests: `test_sww_mix.py`.
  - **Composition shift:** the share of tokens in documents of 128K or more drops from
    ~18% to ~9%. The 64K release has no document longer than 65,536 tokens.
  - **HF cache job:** every rank loads the data, so without the cache a leg would first
    build ~250 GB of Arrow while all its nodes wait. `setup_prolong_swwmix.sh` submits a
    1-node cache job (ID in `cache-job`) to **debug, 1 node, 1 h** (user 2026-12-17);
    the build takes ~13 min (~53k rows/s, 1,408 large files; the old 314,796-file
    conversion took 2 h 36 min). The fast fetch is in
    [Key outcomes](#key-outcomes-since-2026-12-23).
- **ProLong-512K (previous conversion; source of the PPL corpus):** upstream is MDS of
  Llama-3 token IDs (~31B tokens), revision `0bb2becd`. `prepare_data.py` decodes the
  documents with the Llama-3 tokenizer and writes text parquet; training re-encodes that
  text with the aGPT tokenizer (never feed source IDs directly). Held-out is a fixed ~1%
  of documents: SHA256(text) % 100 == 0, deduplicated, never used in training. Malformed
  records and empty documents are excluded and logged. All 12 subsets are required.
  `.venv-data` (Transformers < 5) is for data work only.
- **Data order:** one shared seed (`experiments/SHARED_DATA_SEED.json`) for every
  method, model and stage; each run records it in `SAMPLING.json` and passes it as
  `AGPT_DATA_SEED`. The order is a global permutation without replacement, with a
  per-rank reshuffle at each epoch; resume restores the position and checks the seed.
  The model RNG is `--debug.seed 1234`. Legacy unseeded PG19 runs keep their original
  order.
- **Exact loss-token budget:** `AGPT_LOSS_TOKEN_BUDGET` works only with PP1 and GAS1;
  the fixed 400-step schedule does not use it.
- **Attention across documents:** positions reset at document boundaries. This is not
  ProLong's block-diagonal attention recipe.

## Environment, tests, evaluation

```bash
module load frameworks/2026.1.0
P=/lus/flare/projects/datascience/seonghapark/venv/bin/python
PYTHONPATH=$PWD/runtime $P -m pytest -q test_prolong_wave.py
PYTHONPATH=$PWD/runtime $P -m unittest test_sww_mix test_cumulative_chain
PYTHONPATH="$PWD/runtime:$PWD/runtime/xpu_torchtitan/torchtitan_repo" \
  $P -m unittest test_longrope test_retained_prolong
/lus/flare/projects/datascience/seonghapark/llm_evaluation/.venv-post2b/bin/python \
  -m unittest test_vllm_longrope
```

- Running `test_pg19_post50` before `test_longrope` in one process gives two failures;
  each passes on its own. Known unrelated failures: `test_conversion_resume` (no
  `streaming` module) and `xpu_launcher/test_post50` (its fake lacks
  `purge_before_milestone`).
- `evaluation/prepare.py EXPERIMENT_ROOT` prepares the evaluation plans without
  submitting them: the standard 8 tasks, LongBench 4, RULER 13, MMLU 5-shot, and ProLong
  held-out token PPL at 4K-128K (`exp(total NLL / total target tokens)`). Submitting
  evaluation requires approval. Still to prepare: DCP->HF export of the milestones, the
  held-out ProLong PPL corpus (`../llm_evaluation/job_prolong_ppl_corpus.sh`), and eval
  script updates for the new roots and for 20B.

## Earlier experiments (superseded; details in the backup)

| Date | Root (controller) | Outcome |
|---|---|---|
| 2026-11-09 | `pg19_post50` (`pg19_post50.py`) | Serial 14-stage LongRoPE PG19 sweep on 16-node capacity; kept (training DCPs in `runs/` deleted 2026-12-26; exported `models/` and logs kept) |
| 2026-11-20 | `pg19_post50_unseeded`, `pg19_post50_parallel400` | Stopped; checkpoints deleted |
| 2026-11-20 | `pg19_longrope_seeded`, `pg19_yarn_seeded` (`pg19_parallel.py`) | debug-scaling, 10- then 16-node slots. 20B 64K reduce-scatter hang (traces in `diagnostics/rs_*`). Training DCPs in `runs/` deleted 2026-12-26; exported `models/` and logs kept |
| 2026-11-24 | `pg19_longrope_seeded_restart32_20261124` | 20B restart on 32-node slots; validated only |
| 2026-11-25 | `pg19_capacity_4x16_400_20261125` | Failed 8/8 before step 1 (fix 1) |
| 2026-12-11..12 | `pg19_verify_2b16k_20261211`, `pg19_verify_2b16k_tpsync_20261212` | Single-slot verification of fixes 1-2 |
| never submitted | `prolong128k` (`runtime/post50.py`), `yarn_prolong_post50` (`yarn_post50.py`), `post50` | Prepared only |

## Sources

- [LongRoPE paper (ICML 2024)](https://arxiv.org/abs/2402.13753)
- [Official retained-token implementation, pinned](https://github.com/microsoft/LongRoPE/blob/3bf9249acd651fab055903e43aa5bb4f6514c4c7/rope/longrope.py)
- [ProLong-512K dataset](https://huggingface.co/datasets/princeton-nlp/prolong-data-512K)
- [ProLong document indices / training loader, pinned](https://github.com/princeton-nlp/ProLong/blob/499fa2994fa727b4c8b53b706ccd5c23f77d7f89/training/dataset.py)
- [ProLong paper](https://arxiv.org/abs/2410.02660)

Algorithms were implemented locally; Microsoft code was inspected, not copied. The
TorchTitan snapshot keeps its license.
